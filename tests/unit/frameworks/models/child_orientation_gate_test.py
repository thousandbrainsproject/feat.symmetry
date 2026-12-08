# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

import unittest
from typing import Any

import numpy as np
import numpy.typing as npt
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from tbp.monty.cmp import Message
from tbp.monty.experiment.primary_target import PrimaryTarget
from tbp.monty.frameworks.models.child_orientation_gate import (
    ChildOrientationGate,
    closest_orientation,
)
from tbp.monty.frameworks.utils.spatial_arithmetics import (
    apply_rf_transform_to_points,
)
from tbp.monty.geometry import OrientationMatrix, Rotation
from tbp.monty.math import DEFAULT_TOLERANCE

PARENT_OBJECT = "parent_object"


@st.composite
def rotations(draw: st.DrawFn) -> Rotation:
    """Strategy for rotations, over the full range of Euler angles.

    Returns:
        A rotation.
    """
    return Rotation.from_euler("xyz", draw(euler_angles()), degrees=True)


def euler_angles() -> st.SearchStrategy[npt.NDArray[np.float64]]:
    return arrays(
        dtype=np.float64,
        shape=3,
        elements=st.floats(min_value=-180, max_value=180),
    )


class FakeChildLM:
    """Child LM that offers a fixed set of candidate orientations."""

    def __init__(self, candidates: npt.NDArray[np.float64]) -> None:
        self.candidates = candidates
        self.requested_pool_percent: float | None = None

    def get_output_candidates(self, pool_percent: float) -> npt.NDArray[np.float64]:
        self.requested_pool_percent = pool_percent
        return self.candidates


class FakeParentLM:
    """Parent LM with a fixed most likely hypothesis and known objects."""

    def __init__(
        self, mlh_rotation: Rotation | None = None, known_objects: tuple[str, ...] = ()
    ) -> None:
        self.current_mlh: dict[str, Any] = {
            "mlh_id": None if mlh_rotation is None else 0,
            "rotation": mlh_rotation,
        }
        self.known_objects = list(known_objects)

    def get_all_known_object_ids(self) -> list[str]:
        return self.known_objects


def child_message(pose: npt.NDArray[np.float64]) -> Message:
    return Message(
        location=None,
        morphological_features={
            "pose_vectors": OrientationMatrix(pose),
            "pose_fully_defined": False,
        },
        non_morphological_features={"object_id": 1},
        confidence=1.0,
        pass_message=True,
        process_features_in_lm=True,
        sender_id="learning_module_0",
        sender_type="LM",
    )


def target(euler_rotation: npt.NDArray[np.float64]) -> PrimaryTarget:
    return PrimaryTarget(
        euler_rotation=euler_rotation,
        object_name=PARENT_OBJECT,
        position=np.zeros(3),
        rotation=np.array([1.0, 0.0, 0.0, 0.0]),
        scale=np.ones(3),
    )


def stored_by_parent(
    pose_vectors: OrientationMatrix, euler_rotation: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """What a supervised parent stores for a child orientation it received.

    Mirrors `GraphLM._update_memory` for an object the parent already knows: the
    label rotation is passed as `object_rotation`.

    Returns:
        The stored child orientation, shape (3, 3).
    """
    _, stored = apply_rf_transform_to_points(
        locations=np.zeros((1, 3)),
        features={"pose_vectors": pose_vectors.value.reshape(1, 9)},
        location_rel_model=np.zeros(3),
        object_location_rel_body=np.zeros(3),
        object_rotation=Rotation.from_euler("xyz", euler_rotation, degrees=True),
    )
    return stored["pose_vectors"].reshape(3, 3)


class ClosestOrientationTest(unittest.TestCase):
    @given(reference=rotations(), others=st.lists(rotations(), max_size=5))
    def test_a_candidate_equal_to_the_reference_is_chosen(
        self, reference: Rotation, others: list[Rotation]
    ) -> None:
        candidates = np.array([r.as_matrix() for r in others] + [reference.as_matrix()])

        chosen = closest_orientation(candidates, reference.as_matrix())

        np.testing.assert_allclose(
            candidates[chosen],
            reference.as_matrix(),
            rtol=0,
            atol=DEFAULT_TOLERANCE,
            err_msg="Should choose the candidate equal to the reference.",
        )

    def test_the_candidate_with_the_smallest_angle_is_chosen(self) -> None:
        candidates = np.array(
            [
                Rotation.from_euler("z", angle, degrees=True).as_matrix()
                for angle in (90, 25, -40, 170)
            ]
        )

        self.assertEqual(closest_orientation(candidates, np.eye(3)), 1)


class ChildOrientationGateTest(unittest.TestCase):
    def test_unknown_reference_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            ChildOrientationGate(reference="world")  # type: ignore[arg-type]

    @given(euler_rotation=euler_angles(), others=st.lists(rotations(), max_size=5))
    def test_label_reference_makes_the_parent_store_identity(
        self, euler_rotation: npt.NDArray[np.float64], others: list[Rotation]
    ) -> None:
        """A child at the parent's orientation is stored as identity.

        The candidate that says "the child is rotated like the parent" is the
        inverse of the label rotation. The gate should pass that one, and the
        parent's storage transform should then turn it into identity.
        """
        aligned = Rotation.from_euler("xyz", euler_rotation, degrees=True).inv()
        candidates = np.array([r.as_matrix() for r in others] + [aligned.as_matrix()])
        gate = ChildOrientationGate(reference="label")

        gated = gate.apply(
            child_message(candidates[0]),
            child_lm=FakeChildLM(candidates),  # type: ignore[arg-type]
            parent_lm=FakeParentLM(known_objects=(PARENT_OBJECT,)),  # type: ignore[arg-type]
            primary_target=target(euler_rotation),
        )

        np.testing.assert_allclose(
            stored_by_parent(
                gated.morphological_features["pose_vectors"], euler_rotation
            ),
            np.eye(3),
            rtol=0,
            atol=DEFAULT_TOLERANCE,
            err_msg="The parent should store identity for the gated orientation.",
        )

    def test_label_reference_is_identity_for_an_object_the_parent_does_not_know(
        self,
    ) -> None:
        """The first episode of an object is stored unrotated."""
        euler_rotation = np.array([0.0, 90.0, 0.0])
        candidates = np.array(
            [
                Rotation.from_euler("xyz", euler_rotation, degrees=True)
                .inv()
                .as_matrix(),
                np.eye(3),
            ]
        )
        gate = ChildOrientationGate(reference="label")

        gated = gate.apply(
            child_message(candidates[0]),
            child_lm=FakeChildLM(candidates),  # type: ignore[arg-type]
            parent_lm=FakeParentLM(),  # type: ignore[arg-type]
            primary_target=target(euler_rotation),
        )

        np.testing.assert_array_equal(
            gated.morphological_features["pose_vectors"].value, np.eye(3)
        )

    @given(parent_pose=rotations(), others=st.lists(rotations(), max_size=5))
    def test_parent_mlh_reference_passes_the_candidate_at_the_parent_pose(
        self, parent_pose: Rotation, others: list[Rotation]
    ) -> None:
        candidates = np.array(
            [r.as_matrix() for r in others] + [parent_pose.as_matrix()]
        )
        gate = ChildOrientationGate(reference="parent_mlh")

        gated = gate.apply(
            child_message(candidates[0]),
            child_lm=FakeChildLM(candidates),  # type: ignore[arg-type]
            parent_lm=FakeParentLM(mlh_rotation=parent_pose),  # type: ignore[arg-type]
            primary_target=None,
        )

        np.testing.assert_allclose(
            gated.morphological_features["pose_vectors"].value,
            parent_pose.as_matrix(),
            rtol=0,
            atol=DEFAULT_TOLERANCE,
        )

    def test_parent_mlh_reference_is_identity_without_a_parent_hypothesis(
        self,
    ) -> None:
        candidates = np.array(
            [Rotation.from_euler("z", 90, degrees=True).as_matrix(), np.eye(3)]
        )
        gate = ChildOrientationGate(reference="parent_mlh")

        gated = gate.apply(
            child_message(candidates[0]),
            child_lm=FakeChildLM(candidates),  # type: ignore[arg-type]
            parent_lm=FakeParentLM(),  # type: ignore[arg-type]
            primary_target=None,
        )

        np.testing.assert_array_equal(
            gated.morphological_features["pose_vectors"].value, np.eye(3)
        )

    def test_the_child_message_is_not_modified(self) -> None:
        sent = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        message = child_message(sent)
        gate = ChildOrientationGate(reference="parent_mlh", pool_percent=7.0)
        child_lm = FakeChildLM(np.array([sent, np.eye(3)]))

        gated = gate.apply(
            message,
            child_lm=child_lm,  # type: ignore[arg-type]
            parent_lm=FakeParentLM(),  # type: ignore[arg-type]
            primary_target=None,
        )

        self.assertIsNot(gated, message)
        np.testing.assert_array_equal(
            message.morphological_features["pose_vectors"].value, sent
        )
        self.assertEqual(gated.non_morphological_features, {"object_id": 1})
        self.assertEqual(child_lm.requested_pool_percent, 7.0)

    def test_a_child_without_candidates_passes_its_message_unchanged(self) -> None:
        message = child_message(np.eye(3))
        gate = ChildOrientationGate()

        gated = gate.apply(
            message,
            child_lm=FakeChildLM(np.empty((0, 3, 3))),  # type: ignore[arg-type]
            parent_lm=FakeParentLM(),  # type: ignore[arg-type]
            primary_target=None,
        )

        self.assertIs(gated, message)
