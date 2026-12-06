# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Gate on which child orientation reaches a parent learning module.

Prototype for sc-8850. A child LM on a symmetric object holds many orientation
hypotheses with near-equal evidence, and the one it sends is arbitrary. The gate
sits on the connection from a child LM to a parent LM. It looks at all the child's
plausible orientations, expresses each relative to the parent's orientation, and
passes the one that needs the least rotation, i.e. the one closest to identity
relative to the parent.

Conventions: a hypothesis pose matrix (``Hypotheses.poses``) is the inverse of the
object's detected rotation. With ``X_h`` a child hypothesis pose and ``P`` the
parent's, the parent stores ``X_h P^-1`` as the child's orientation relative to
itself, so the candidate closest to identity relative to the parent is the one
closest to ``P``.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Literal

import numpy as np

from tbp.monty.geometry import OrientationMatrix, Rotation

if TYPE_CHECKING:
    import numpy.typing as npt

    from tbp.monty.cmp import Message
    from tbp.monty.experiment.primary_target import PrimaryTarget
    from tbp.monty.frameworks.models.evidence_matching.learning_module import (
        EvidenceGraphLM,
    )

__all__ = ["ChildOrientationGate", "closest_orientation"]

Reference = Literal["label", "parent_mlh"]


def closest_orientation(
    candidates: npt.NDArray[np.float64], reference: npt.NDArray[np.float64]
) -> int:
    """Return the index of the candidate rotation closest to a reference.

    Args:
        candidates: Rotation matrices, shape (N, 3, 3).
        reference: Rotation matrix, shape (3, 3).

    Returns:
        Index of the candidate with the smallest rotation angle to `reference`.
    """
    # trace(R_ref^T R_h) = 1 + 2 cos(angle), so the largest trace is the
    # smallest angle.
    traces = np.einsum("ij,nij->n", reference, candidates)
    return int(np.argmax(traces))


class ChildOrientationGate:
    """Passes the child orientation closest to the parent's orientation.

    Attributes:
        reference: Where the parent's orientation comes from. "label" uses the
            ground-truth rotation of the primary target, as given to a supervised
            parent LM. "parent_mlh" uses the parent's own most likely hypothesis
            from the end of the previous step.
        pool_percent: A child hypothesis is a candidate when its evidence is within
            this percentage of the child's highest evidence.
    """

    def __init__(
        self, reference: Reference = "parent_mlh", pool_percent: float = 20.0
    ) -> None:
        """Initialize the gate.

        Args:
            reference: Where the parent's orientation comes from, "label" or
                "parent_mlh".
            pool_percent: Evidence window, in percent of the child's highest
                evidence, that makes a child hypothesis a candidate.

        Raises:
            ValueError: If `reference` is not "label" or "parent_mlh".
        """
        if reference not in {"label", "parent_mlh"}:
            raise ValueError(f"Unknown reference {reference!r}")
        self.reference = reference
        self.pool_percent = pool_percent

    def apply(
        self,
        message: Message,
        child_lm: EvidenceGraphLM,
        parent_lm: EvidenceGraphLM,
        primary_target: PrimaryTarget | None,
    ) -> Message:
        """Return the child's message with the gated orientation.

        The child's own message is not modified.

        Args:
            message: The child LM's output.
            child_lm: The LM that sent `message`.
            parent_lm: The LM the message is delivered to.
            primary_target: Ground truth of the current episode, if any.

        Returns:
            A copy of `message` whose pose vectors are the candidate orientation
            closest to the parent's orientation, or `message` itself when the
            child has no candidates.
        """
        candidates = child_lm.get_output_candidates(self.pool_percent)
        if len(candidates) == 0:
            return message
        reference = self._parent_pose(parent_lm, primary_target)
        chosen = candidates[closest_orientation(candidates, reference)]
        gated = copy.copy(message)
        gated.morphological_features = {
            **message.morphological_features,
            # Same as EvidenceGraphLM._object_pose_to_features(rotation.inv()).
            "pose_vectors": OrientationMatrix(np.array(chosen)),
        }
        return gated

    def _parent_pose(
        self, parent_lm: EvidenceGraphLM, primary_target: PrimaryTarget | None
    ) -> npt.NDArray[np.float64]:
        """Return the parent's orientation as a hypothesis pose matrix.

        A parent that has no model of the object yet, or no hypothesis, is taken to
        be at identity: the first episode of an object defines its model frame and
        is stored unrotated.

        Args:
            parent_lm: The parent LM.
            primary_target: Ground truth of the current episode, if any.

        Returns:
            Rotation matrix of shape (3, 3).
        """
        if self.reference == "label":
            if (
                primary_target is None
                or primary_target.object_name
                not in parent_lm.get_all_known_object_ids()
            ):
                return np.eye(3)
            # quat_rotation is scalar-first; build from the euler angles like the
            # object init sampler does.
            target = Rotation.from_euler(
                "xyz", primary_target.euler_rotation, degrees=True
            )
            return target.inv().as_matrix()

        mlh = parent_lm.current_mlh
        if mlh.get("mlh_id") is None or mlh.get("rotation") is None:
            return np.eye(3)
        return mlh["rotation"].as_matrix()
