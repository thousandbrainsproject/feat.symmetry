# Copyright 2025-2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch, sentinel

import numpy as np
import numpy.typing as npt
from hypothesis import given
from hypothesis import strategies as st
from scipy.spatial import KDTree

from tbp.monty.frameworks.models.evidence_matching.feature_evidence.scorer import (
    DefaultFeatureEvidenceScorer,
)
from tbp.monty.frameworks.models.evidence_matching.hypotheses import Hypotheses
from tbp.monty.frameworks.models.evidence_matching.hypotheses_displacer import (
    DefaultHypothesesDisplacer,
)
from tbp.monty.frameworks.utils.spatial_arithmetics import batch_rotate_pose_vectors
from tbp.monty.geometry import OrientationMatrix, Rotation, SurfacePoseVectors
from tbp.monty.math import DEFAULT_TOLERANCE
from tests.strategies.geometry import rotation_matrices
from tests.unit.frameworks.utils.spatial_arithmetics_test import unit_vectors


class DefaultHypothesesDisplacerTest(TestCase):
    def setUp(self) -> None:
        self.mock_graph_memory = Mock()
        self.mock_graph_memory.get_input_channels_in_graph = Mock(
            return_value=["channel_a", "channel_b"]
        )

        self.feature_weights = {
            "channel_a": {"pose_vectors": [1, 1]},
            "channel_b": {"pose_vectors": [1, 1]},
        }
        self.tolerances = {
            "channel_a": {},
            "channel_b": {},
        }
        self.feature_for_matching_selector = Mock(
            select=Mock(return_value={"channel_a": False, "channel_b": False})
        )
        self.feature_evidence_scorer = DefaultFeatureEvidenceScorer(
            graph_memory=self.mock_graph_memory,
            feature_weights=self.feature_weights,
            tolerances=self.tolerances,
            features_for_matching_selector=self.feature_for_matching_selector,
        )
        self.displacer = DefaultHypothesesDisplacer(
            feature_weights=self.feature_weights,
            graph_memory=self.mock_graph_memory,
            max_match_distance=0.01,
            feature_evidence_scorer=self.feature_evidence_scorer,
            past_weight=1,
            present_weight=1,
        )

    def test_clamps_neighbors_to_channel_node_count(self) -> None:
        channel_locations = np.zeros((1, 3))
        location_tree = KDTree(channel_locations)
        graph = Mock()
        graph.find_nearest_neighbors = Mock(
            side_effect=lambda search_locations, num_neighbors: location_tree.query(
                search_locations,
                k=num_neighbors,
            )[1]
        )
        self.mock_graph_memory.get_graph.return_value = graph
        self.mock_graph_memory.get_locations_in_graph.return_value = channel_locations
        self.mock_graph_memory.get_feature_array.return_value = {
            "channel_a": np.empty((1, 0))
        }
        self.mock_graph_memory.get_features_at_node.return_value = {
            "pose_vectors": np.eye(3).reshape(1, 1, 9),
            "pose_fully_defined": np.ones((1, 1, 1)),
        }

        evidence = self.displacer._calculate_evidence_for_new_locations(
            graph_id="test_object",
            input_channel="channel_a",
            search_locations=np.zeros((1, 3)),
            channel_possible_poses=np.eye(3).reshape(1, 3, 3),
            channel_features={
                "pose_vectors": SurfacePoseVectors(np.eye(3)),
                "pose_fully_defined": True,
            },
        )

        self.assertEqual(
            graph.find_nearest_neighbors.call_args.kwargs["num_neighbors"],
            1,
            "a one-node graph[channel] should request for one nearest neighbor",
        )
        self.assertEqual(
            evidence.shape,
            (1,),
            "a single search location should produce exactly one evidence value",
        )

    def test_multi_channel_evidence_sums(self) -> None:
        """Test that evidence from two channels is summed and added to hypotheses.

        Sets up two channels each returning known evidence arrays, and verifies
        the total evidence is the sum of per-channel contributions.
        """
        num_hyps = 3
        hypotheses = Hypotheses(
            evidence=np.array([1.0, 2.0, 3.0]),
            locations=np.zeros((num_hyps, 3)),
            poses=np.tile(np.eye(3), (num_hyps, 1, 1)),
            possible=np.ones(num_hyps, dtype=bool),
        )

        # Channel A returns evidence [0.5, 0.5, 0.5]
        # Channel B returns evidence [1.0, 0.0, -1.0]
        evidence_by_channel = {
            "channel_a": np.array([0.5, 0.5, 0.5]),
            "channel_b": np.array([1.0, 0.0, -1.0]),
        }
        with patch.object(
            self.displacer,
            "_calculate_evidence_for_new_locations",
            side_effect=lambda **kw: evidence_by_channel[kw["input_channel"]],
        ):
            displaced = self.displacer.displace_hypotheses(
                displacement=np.zeros(3),
                hypotheses=hypotheses,
            )
            result, _telemetry = self.displacer.compute_evidence(
                features={
                    "channel_a": {"pose_fully_defined": True},
                    "channel_b": {"pose_fully_defined": True},
                },
                evidence_update_threshold=-np.inf,
                graph_id="test_object",
                hypotheses=displaced,
            )

        # Expected: past_weight * old_evidence + present_weight * summed_new
        # summed_new = [0.5+1.0, 0.5+0.0, 0.5+(-1.0)] = [1.5, 0.5, -0.5]
        # result = 1 * [1.0, 2.0, 3.0] + 1 * [1.5, 0.5, -0.5] = [2.5, 2.5, 2.5]
        np.testing.assert_array_almost_equal(result.evidence, [2.5, 2.5, 2.5])

    def test_prediction_error_computed_from_summed_evidence(self) -> None:
        num_hyps = 2
        hypotheses = Hypotheses(
            evidence=np.array([5.0, 1.0]),  # hyp 0 is MLH
            locations=np.zeros((num_hyps, 3)),
            poses=np.tile(np.eye(3), (num_hyps, 1, 1)),
            possible=np.ones(num_hyps, dtype=bool),
        )

        evidence_by_channel = {
            "channel_a": np.array([1.5, 0.5]),
            "channel_b": np.array([0.5, -0.5]),
        }

        with patch.object(
            self.displacer,
            "_calculate_evidence_for_new_locations",
            side_effect=lambda **kw: evidence_by_channel[kw["input_channel"]],
        ):
            displaced = self.displacer.displace_hypotheses(
                displacement=np.zeros(3),
                hypotheses=hypotheses,
            )
            _, telemetry = self.displacer.compute_evidence(
                features={
                    "channel_a": {"pose_fully_defined": True},
                    "channel_b": {"pose_fully_defined": True},
                },
                evidence_update_threshold=-np.inf,
                graph_id="test_object",
                hypotheses=displaced,
            )

        # MLH is index 0 (evidence 5.0), summed evidence at MLH = 1.5 + 0.5 = 2.0
        # With 2 channels (C=2), range is [-C, 2C] = [-2, 4], mapped to [0, 1]:
        # prediction_error = (-2.0 + 2*2) / (3*2) = 1/3
        self.assertAlmostEqual(telemetry.mlh_prediction_error, 1 / 3)

    @patch(
        "tbp.monty.frameworks.models.evidence_matching.hypotheses_displacer.get_relevant_curvature"
    )
    @patch(
        "tbp.monty.frameworks.models.evidence_matching.hypotheses_displacer.batch_rotate_pose_vectors"
    )
    @patch(
        "tbp.monty.frameworks.models.evidence_matching.hypotheses_displacer.custom_distances"
    )
    @patch(
        "tbp.monty.frameworks.models.evidence_matching.hypotheses_displacer.euclidean_distances"
    )
    def test_calculate_evidence_for_new_locations_invoke_custom_distances_for_surface_pose_vectors(  # noqa: E501
        self,
        euclidean_distances_mock: MagicMock,
        custom_distances_mock: MagicMock,
        batch_rotate_pose_vectors_mock: MagicMock,
        get_relevant_curvature_mock: MagicMock,
    ) -> None:
        custom_distances_mock.return_value = sentinel.nearest_node_dists
        rotated_pose_vectors_mock = MagicMock()
        rotated_pose_vectors_mock.__getitem__.return_value = sentinel.surface_normals
        batch_rotate_pose_vectors_mock.return_value = rotated_pose_vectors_mock
        get_relevant_curvature_mock.return_value = sentinel.curvature
        channel_locations_mock = MagicMock()
        channel_locations_mock.shape.__getitem__.return_value = 0
        channel_locations_mock.__getitem__.return_value = sentinel.nearest_node_locs
        graph_memory_mock = MagicMock()
        graph_memory_mock.get_locations_in_graph.return_value = channel_locations_mock
        displacer = DefaultHypothesesDisplacer(
            feature_weights=MagicMock(),
            graph_memory=graph_memory_mock,
            max_match_distance=MagicMock(),
            feature_evidence_scorer=MagicMock(),
        )

        displacer._get_node_distance_weights = MagicMock()
        displacer._get_node_distance_weights.return_value = np.array([])
        displacer._sensory_pose_evidence = MagicMock()

        displacer._calculate_evidence_for_new_locations(
            graph_id=MagicMock(),
            input_channel=MagicMock(),
            search_locations=sentinel.search_locations,
            channel_possible_poses=MagicMock(),
            channel_features={
                "pose_vectors": SurfacePoseVectors(np.identity(3)),
                "pose_fully_defined": True,
            },
        )

        custom_distances_mock.assert_called_once_with(
            predicted_locations=sentinel.search_locations,
            nearest_node_locations=sentinel.nearest_node_locs,
            surface_normals=sentinel.surface_normals,
            curvature=sentinel.curvature,
        )
        euclidean_distances_mock.assert_not_called()
        displacer._get_node_distance_weights.assert_called_once_with(
            sentinel.nearest_node_dists
        )

    @patch(
        "tbp.monty.frameworks.models.evidence_matching.hypotheses_displacer.custom_distances"
    )
    @patch(
        "tbp.monty.frameworks.models.evidence_matching.hypotheses_displacer.euclidean_distances"
    )
    def test_calculate_evidence_for_new_locations_invoke_euclidean_distances_for_orientation_matrix_pose_vectors(  # noqa: E501
        self,
        euclidean_distances_mock: MagicMock,
        custom_distances_mock: MagicMock,
    ) -> None:
        euclidean_distances_mock.return_value = sentinel.nearest_node_dists
        channel_locations_mock = MagicMock()
        channel_locations_mock.shape.__getitem__.return_value = 0
        channel_locations_mock.__getitem__.return_value = sentinel.nearest_node_locs
        graph_memory_mock = MagicMock()
        graph_memory_mock.get_locations_in_graph.return_value = channel_locations_mock
        displacer = DefaultHypothesesDisplacer(
            feature_weights=MagicMock(),
            graph_memory=graph_memory_mock,
            max_match_distance=MagicMock(),
            feature_evidence_scorer=MagicMock(),
        )
        displacer._get_node_distance_weights = MagicMock()
        displacer._get_node_distance_weights.return_value = np.array([])
        displacer._object_pose_evidence = MagicMock()

        displacer._calculate_evidence_for_new_locations(
            graph_id=MagicMock(),
            input_channel=MagicMock(),
            search_locations=sentinel.search_locations,
            channel_possible_poses=MagicMock(),
            channel_features={"pose_vectors": OrientationMatrix(np.identity(3))},
        )

        euclidean_distances_mock.assert_called_once_with(
            predicted_locations=sentinel.search_locations,
            nearest_node_locations=sentinel.nearest_node_locs,
        )
        custom_distances_mock.assert_not_called()
        displacer._get_node_distance_weights.assert_called_once_with(
            sentinel.nearest_node_dists
        )

    @given(
        rotated_pose_vectors=rotation_matrices(),
    )
    @patch(
        "tbp.monty.frameworks.models.evidence_matching.hypotheses_displacer.DefaultHypothesesDisplacer._object_pose_evidence"
    )
    @patch(
        "tbp.monty.frameworks.models.evidence_matching.hypotheses_displacer.batch_rotate_pose_vectors"
    )
    def test_calculate_evidence_for_new_locations_invokes_object_pose_evidence_for_orientation_matrix_pose_vectors(  # noqa: E501
        self,
        batch_rotate_pose_vectors_mock: MagicMock,
        object_pose_evidence_mock: MagicMock,
        rotated_pose_vectors: npt.NDArray[np.float64],
    ) -> None:
        batch_rotate_pose_vectors_mock.return_value = rotated_pose_vectors
        radius_evidence_mock = MagicMock()
        object_pose_evidence_mock.return_value = radius_evidence_mock
        channel_locations = np.zeros((1, 3))
        location_tree = KDTree(channel_locations)
        graph = Mock()
        graph.find_nearest_neighbors = Mock(
            side_effect=lambda search_locations, num_neighbors: location_tree.query(
                search_locations,
                k=num_neighbors,
            )[1]
        )
        self.mock_graph_memory.get_graph.return_value = graph
        self.mock_graph_memory.get_locations_in_graph.return_value = channel_locations
        self.mock_graph_memory.get_feature_array.return_value = {
            "channel_a": np.empty((1, 0))
        }
        get_features_at_node_return_value = {
            "pose_vectors": np.eye(3).reshape(1, 1, 9),
            "pose_fully_defined": np.ones((1, 1, 1)),
        }
        self.mock_graph_memory.get_features_at_node.return_value = (
            get_features_at_node_return_value
        )
        feature_evidence_scorer_mock = MagicMock()
        displacer = DefaultHypothesesDisplacer(
            feature_weights=self.feature_weights,
            graph_memory=self.mock_graph_memory,
            max_match_distance=0.01,
            feature_evidence_scorer=feature_evidence_scorer_mock,
            past_weight=1,
            present_weight=1,
        )
        sensor_pose_evidence_mock = MagicMock()
        displacer._sensory_pose_evidence = sensor_pose_evidence_mock  # type: ignore[method-assign]

        displacer._calculate_evidence_for_new_locations(
            graph_id="test_object",
            input_channel="channel_a",
            search_locations=np.zeros((1, 3)),
            channel_possible_poses=np.eye(3).reshape(1, 3, 3),
            channel_features={
                "pose_vectors": OrientationMatrix(np.eye(3)),
                "pose_fully_defined": True,
            },
        )

        object_pose_evidence_mock.assert_called_once_with(
            rotated_pose_vectors,
            get_features_at_node_return_value,
        )
        sensor_pose_evidence_mock.assert_not_called()
        # Not the best way, but compromising due to complexity of the method
        radius_evidence_mock.__setitem__.assert_called()


class ObjectPoseEvidenceTest(TestCase):
    @given(
        query_poses=rotation_matrices(),
        axis_of_rotation=unit_vectors,
        rotation_angle=st.floats(min_value=0, max_value=np.pi),
    )
    def test_object_orientations_map_0_to_pi_onto_1_to_neg1_interval_respectively(
        self,
        query_poses: npt.NDArray[np.float64],
        axis_of_rotation: npt.NDArray[np.float32],
        rotation_angle: float,
    ) -> None:
        rotvec = rotation_angle * axis_of_rotation / np.linalg.norm(axis_of_rotation)
        rotation = Rotation.from_rotvec(rotvec).as_matrix()
        rotated_by_angle = np.matmul(query_poses, rotation)
        rotated_by_angle = rotated_by_angle.reshape(rotated_by_angle.shape[0], 1, 9)

        result = DefaultHypothesesDisplacer._object_pose_evidence(
            query_pose_vectors=query_poses,
            node_features={"pose_vectors": rotated_by_angle},
        )

        expected_evidence = 1 - 2 * rotation_angle / np.pi
        np.testing.assert_allclose(
            result, expected_evidence, atol=DEFAULT_TOLERANCE, rtol=DEFAULT_TOLERANCE
        )


class PoseCandidatesTest(TestCase):
    """Each parent hypothesis chooses among the child's candidate orientations."""

    def pose_evidence(
        self,
        hypothesis_poses: npt.NDArray[np.float64],
        stored_pose: npt.NDArray[np.float64],
        channel_features: dict,
    ) -> npt.NDArray[np.float64]:
        """Evidence for hypotheses that all sit on a node storing `stored_pose`.

        Returns:
            Pose evidence of each hypothesis, shape (H,). In range [-1, 1].
        """
        num_hypotheses = len(hypothesis_poses)
        graph_memory = Mock()
        graph_memory.get_locations_in_graph.return_value = np.zeros((1, 3))
        graph_memory.get_graph.return_value.find_nearest_neighbors.return_value = (
            np.zeros(num_hypotheses, dtype=int)
        )
        graph_memory.get_features_at_node.return_value = {
            "pose_vectors": np.tile(stored_pose.reshape(9), (num_hypotheses, 1, 1)),
        }
        displacer = DefaultHypothesesDisplacer(
            feature_weights={},
            graph_memory=graph_memory,
            max_match_distance=0.01,
            feature_evidence_scorer=Mock(return_value=np.zeros(1)),
        )
        return displacer._calculate_evidence_for_new_locations(
            graph_id="parent_object",
            input_channel="learning_module_0",
            search_locations=np.zeros((num_hypotheses, 3)),
            channel_possible_poses=hypothesis_poses,
            channel_features=channel_features,
        )

    @given(hypothesis_poses=rotation_matrices())
    def test_every_hypothesis_matches_a_fully_symmetric_child_stored_at_identity(
        self, hypothesis_poses: npt.NDArray[np.float64]
    ) -> None:
        # A child that fits at any orientation offers one that suits each hypothesis.
        evidence = self.pose_evidence(
            hypothesis_poses=hypothesis_poses,
            stored_pose=np.eye(3),
            channel_features={
                "pose_vectors": OrientationMatrix(Rotation.random().as_matrix()),
                "pose_candidates": hypothesis_poses[::-1],
            },
        )

        # arccos is steep near 1, so rounding errors in the trace are magnified.
        np.testing.assert_allclose(evidence, 1, rtol=0, atol=1e-6)

    @given(hypothesis_poses=rotation_matrices(), candidates=rotation_matrices())
    def test_each_hypothesis_takes_the_candidate_closest_to_identity_in_its_frame(
        self,
        hypothesis_poses: npt.NDArray[np.float64],
        candidates: npt.NDArray[np.float64],
    ) -> None:
        hypothesis_poses, candidates = hypothesis_poses[:20], candidates[:20]

        chosen = DefaultHypothesesDisplacer._rotate_closest_candidates(
            candidates, hypothesis_poses
        )

        for pose, result in zip(hypothesis_poses, chosen, strict=True):
            # What batch_rotate_pose_vectors gives for every candidate.
            in_frame = np.array(
                [
                    batch_rotate_pose_vectors(OrientationMatrix(c), pose[np.newaxis])[0]
                    for c in candidates
                ]
            )
            angles = Rotation.from_matrix(in_frame).magnitude()
            np.testing.assert_allclose(
                result, in_frame[np.argmin(angles)], rtol=0, atol=DEFAULT_TOLERANCE
            )

    @given(hypothesis_poses=rotation_matrices())
    def test_one_candidate_gives_the_same_evidence_as_sending_only_that_pose(
        self, hypothesis_poses: npt.NDArray[np.float64]
    ) -> None:
        sensed, stored = Rotation.random(2).as_matrix()
        only_pose = {"pose_vectors": OrientationMatrix(sensed)}

        np.testing.assert_allclose(
            self.pose_evidence(
                hypothesis_poses,
                stored,
                {**only_pose, "pose_candidates": sensed[np.newaxis]},
            ),
            self.pose_evidence(hypothesis_poses, stored, only_pose),
            rtol=0,
            atol=1e-6,
        )

    def test_a_child_with_a_known_pose_still_tells_hypotheses_apart(self) -> None:
        # The candidates of an asymmetric child all sit near its true pose, so only
        # the hypothesis that agrees with them gets high evidence.
        hypothesis_poses = Rotation.from_euler(
            "z", [[0], [90], [180]], degrees=True
        ).as_matrix()
        candidates = Rotation.from_euler(
            "z", [[85], [90], [95]], degrees=True
        ).as_matrix()

        evidence = self.pose_evidence(
            hypothesis_poses=hypothesis_poses,
            stored_pose=np.eye(3),
            channel_features={
                "pose_vectors": OrientationMatrix(candidates[0]),
                "pose_candidates": candidates,
            },
        )

        # Evidence falls linearly from 1 at 0 degrees to -1 at 180 degrees; the
        # wrong hypotheses are 85 degrees away from their closest candidate.
        np.testing.assert_allclose(
            evidence, [1 - 2 * 85 / 180, 1, 1 - 2 * 85 / 180], rtol=0, atol=1e-6
        )
