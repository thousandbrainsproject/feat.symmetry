# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Log a child LM's hypotheses at every step where it sends a message.

A child LM sends its most likely hypothesis (MLH) to the parent LM only while it
has reached a "match". On a symmetric object many hypotheses can be tied, and the
one that is sent is the first of them. This step hook records the full hypothesis
space behind every sent message so the evidence distribution and the ties can be
inspected.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from scipy.spatial.transform import Rotation

from tbp.monty.frameworks.utils.spatial_arithmetics import (
    rotate_multiple_pose_vectors,
)
from tbp.monty.runtime import is_location_only_step

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy.typing as npt

    from tbp.monty.context import RuntimeContext
    from tbp.monty.frameworks.actions.actions import Action
    from tbp.monty.frameworks.models.abstract_monty_classes import Monty, Observations

__all__ = ["ChildHypothesesStepHook"]

logger = logging.getLogger(__name__)

SUMMARY_FILE = "messages_{object}.csv"
HYPOTHESES_FILE = "hypotheses_{object}_episode_{episode:03d}_rot_{rotation}.npz"


@dataclass
class _HypothesesSnapshot:
    """A copy of one graph's hypotheses at the end of a step."""

    evidence: npt.NDArray[np.float64]
    locations: npt.NDArray[np.float64]
    poses: npt.NDArray[np.float64]


class ChildHypothesesStepHook:
    """Logs the child LM's hypotheses behind every message it sends.

    By default Monty collects LM outputs at the start of a step, before the LMs
    step. So the message the child LM sends at step ``t`` was computed from its
    hypotheses at the end of step ``t - 1``, and the hook pairs it with a copy of
    the hypotheses taken at the end of the previous step. With
    ``same_step_lm_outputs`` enabled, Monty refreshes the child's output right
    after it steps, and the hook pairs the message with the current hypotheses.

    Writes to ``output_dir``, with file names tagged by the parent object:

    - ``messages_<object>.csv``: one row per sent message (summary of the
      hypotheses).
    - ``hypotheses_<object>_episode_XXX_rot_<x>_<y>_<z>.npz``: one row per
      hypothesis per sent message, in long format (``message`` indexes the rows of
      ``messages_<object>.csv`` for that episode).

    One set of files per object keeps the output intact under ``run_parallel.py``,
    which trains each object in its own process; there ``episode`` counts that
    object's rotations. Point ``output_dir`` outside the per-object job folders,
    because ``run_parallel.py`` deletes those after merging the models.

    Child orientations are given as sent (``q*``, the hypothesis pose) and in the
    parent model's reference frame (``model_q*``), i.e. rotated the same way the
    parent LM rotates them before storing. The parent stores the first episode of
    an object without rotating it.

    ``sent_q*`` is the orientation that reaches the parent, in the same form as
    ``q*``. With a child orientation gate (``gated`` is true) it is the gate's
    choice, which can differ from the MLH; otherwise it is the MLH's.
    """

    def __init__(
        self,
        output_dir: str,
        child_lm_id: int = 0,
        parent_lm_id: int = 2,
        graph_ids: Iterable[str] = ("016_sphere",),
        tie_tolerance: float = 0.01,
    ) -> None:
        """Initialize the hook.

        Args:
            output_dir: Directory to write the files to.
            child_lm_id: Index of the child LM in ``Monty.learning_modules``.
            parent_lm_id: Index of the parent LM in ``Monty.learning_modules``.
            graph_ids: Child LM graphs (objects) whose hypotheses to log. A message
                is logged when its MLH belongs to one of these graphs.
            tie_tolerance: Hypotheses whose evidence is within this fraction of the
                maximum evidence count as tied with the MLH.
        """
        self.output_dir = Path(output_dir)
        self.child_lm_id = child_lm_id
        self.parent_lm_id = parent_lm_id
        self.graph_ids = set(graph_ids)
        self.tie_tolerance = tie_tolerance
        self.episode = -1
        self._snapshots: dict[str, _HypothesesSnapshot] = {}
        self._mlh: dict[str, Any] = {}
        self._parent_knows_object = False
        self._summaries_started: set[str] = set()
        self._episode_rows: list[dict[str, Any]] = []
        self._episode_hypotheses: list[dict[str, npt.NDArray]] = []

    def __call__(
        self: Self,
        ctx: RuntimeContext,  # noqa: ARG002
        monty: Monty,
        supervised_lm_ids: list[str],  # noqa: ARG002
        step: int,
        observations: Observations,  # noqa: ARG002
        actions: list[Action],
    ) -> list[Action]:
        if step == 0:
            self._write_episode()
            self.episode += 1
            self._snapshots = {}
            self._mlh = {}
            target = monty.primary_target
            parent = monty.learning_modules[self.parent_lm_id]
            self._parent_knows_object = (
                target is not None
                and target.object_name in parent.graph_memory.get_memory_ids()
            )

        child_lm = monty.learning_modules[self.child_lm_id]
        same_step = getattr(monty, "same_step_lm_outputs", False)
        if same_step:
            # The output was refreshed right after the child LM stepped, so it
            # comes from the hypotheses as they are now.
            self._take_snapshot(child_lm)

        message = monty.learning_module_outputs[self.child_lm_id]
        if message.pass_message and self._mlh.get("graph_id") in self._snapshots:
            self._log_message(monty, step, message)

        if not same_step:
            # The next step's output is computed from the hypotheses as they are
            # at the end of this step.
            self._take_snapshot(child_lm)
        return actions

    def close(self) -> None:
        self._write_episode()

    def _take_snapshot(self, child_lm) -> None:
        """Copy the logged graphs' hypotheses and the MLH at the end of a step."""
        self._snapshots = {}
        for graph_id in self.graph_ids:
            hyps = child_lm._hypotheses.get(graph_id)
            if hyps is None or len(hyps.evidence) == 0:
                continue
            self._snapshots[graph_id] = _HypothesesSnapshot(
                evidence=np.array(hyps.evidence, dtype=float),
                locations=np.array(hyps.locations, dtype=float),
                poses=np.array(hyps.poses, dtype=float),
            )
        mlh = child_lm.current_mlh
        self._mlh = {"graph_id": mlh.get("graph_id"), "mlh_id": mlh.get("mlh_id")}

    def _log_message(self, monty: Monty, step: int, message) -> None:
        graph_id = self._mlh["graph_id"]
        mlh_id = self._mlh["mlh_id"]
        snapshot = self._snapshots[graph_id]
        n = len(snapshot.evidence)
        if mlh_id is None or mlh_id >= n:
            logger.warning(f"Step {step}: MLH id {mlh_id} not in snapshot; skipping")
            return

        target = monty.primary_target
        # Same construction as the object init sampler. (target.quat_rotation is
        # scalar-first, which scipy's from_quat would misread.)
        target_rotation = Rotation.from_euler(
            "xyz", target.euler_rotation, degrees=True
        )
        poses = snapshot.poses.reshape(n, 9)
        model_poses = (
            rotate_multiple_pose_vectors(poses, target_rotation.inv())
            if self._parent_knows_object
            else poses
        )
        quats = Rotation.from_matrix(poses.reshape(n, 3, 3)).as_quat()
        model_quats = Rotation.from_matrix(model_poses.reshape(n, 3, 3)).as_quat()

        evidence = snapshot.evidence
        max_evidence = float(evidence.max())
        tied = evidence >= max_evidence - self.tie_tolerance * abs(max_evidence)
        # With a child orientation gate, the parent receives the gated copy of the
        # message, which MontyBase keeps from when the parent collected its inputs
        # this step. Read it before _collect_inputs_to_lm below gates it again.
        gated_message = getattr(monty, "gated_lm_messages", {}).get(
            (self.parent_lm_id, self.child_lm_id)
        )
        gated = gated_message is not None
        if gated:
            message = gated_message
        sent = np.asarray(
            message.morphological_features["pose_vectors"].value, dtype=float
        ).reshape(3, 3)
        sent_quat = Rotation.from_matrix(sent).as_quat()
        sent_vs_mlh = (
            Rotation.from_matrix(sent)
            * Rotation.from_matrix(snapshot.poses[mlh_id]).inv()
        )

        parent_inputs = monty._collect_inputs_to_lm(self.parent_lm_id)
        child_sender = monty.learning_modules[self.child_lm_id].learning_module_id
        parent_received = not is_location_only_step(parent_inputs) and any(
            p.sender_id == child_sender for p in parent_inputs
        )
        # When the parent received the message, it appended it to its buffer this
        # step. This index matches buffer_step in child_orientations.csv.
        parent_buffer = monty.learning_modules[self.parent_lm_id].buffer
        parent_buffer_step = len(parent_buffer) - 1 if parent_received else ""

        message_index = len(self._episode_rows)
        self._episode_rows.append(
            {
                "episode": self.episode,
                "object": target.object_name,
                "euler_rotation": "/".join(
                    format(float(a), "g") for a in target.euler_rotation
                ),
                "step": step,
                "message": message_index,
                "parent_received": parent_received,
                "parent_buffer_step": parent_buffer_step,
                "graph_id": graph_id,
                "mlh_id": int(mlh_id),
                "n_hypotheses": n,
                "max_evidence": max_evidence,
                "n_tied": int(tied.sum()),
                "n_exact_ties": int((evidence == max_evidence).sum()),
                "pose_fully_defined": bool(
                    message.morphological_features["pose_fully_defined"]
                ),
                "gated": gated,
                "sent_vs_mlh_deg": float(np.degrees(sent_vs_mlh.magnitude())),
                "sent_qx": sent_quat[0],
                "sent_qy": sent_quat[1],
                "sent_qz": sent_quat[2],
                "sent_qw": sent_quat[3],
                "qx": quats[mlh_id, 0],
                "qy": quats[mlh_id, 1],
                "qz": quats[mlh_id, 2],
                "qw": quats[mlh_id, 3],
                "model_qx": model_quats[mlh_id, 0],
                "model_qy": model_quats[mlh_id, 1],
                "model_qz": model_quats[mlh_id, 2],
                "model_qw": model_quats[mlh_id, 3],
            }
        )
        self._episode_hypotheses.append(
            {
                "message": np.full(n, message_index),
                "step": np.full(n, step),
                "hypothesis": np.arange(n),
                "evidence": evidence,
                "is_mlh": np.arange(n) == mlh_id,
                "tied": tied,
                "location": snapshot.locations,
                "quat": quats,
                "model_quat": model_quats,
            }
        )

    def _write_episode(self) -> None:
        if not self._episode_rows:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        first_row = self._episode_rows[0]
        object_name = first_row["object"]
        summary_path = self.output_dir / SUMMARY_FILE.format(object=object_name)
        started = str(summary_path) in self._summaries_started
        with summary_path.open("a" if started else "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(first_row.keys()))
            if not started:
                writer.writeheader()
            writer.writerows(self._episode_rows)
        self._summaries_started.add(str(summary_path))

        arrays = {
            key: np.concatenate([h[key] for h in self._episode_hypotheses])
            for key in self._episode_hypotheses[0]
        }
        hypotheses_path = self.output_dir / HYPOTHESES_FILE.format(
            object=object_name,
            episode=self.episode,
            rotation=first_row["euler_rotation"].replace("/", "_"),
        )
        np.savez_compressed(hypotheses_path, **arrays)
        self._episode_rows = []
        self._episode_hypotheses = []
