# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Log the child orientations a parent LM stores in its object models.

A parent LM receives child LM outputs on ``learning_module_*`` input channels and
stores each output's pose vectors (the child orientation) in a voxel grid. Several
observations that fall into the same voxel are merged into one node. This logger
records every observation that goes into the parent LM's grid, together with the
voxel it falls into, so the number of logged orientations can be matched against
the nodes of the stored model.
"""

from __future__ import annotations

import copy
import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, override

import numpy as np
from scipy.spatial.transform import Rotation

from tbp.monty.frameworks.loggers.exp_logger import BaseMontyLogger
from tbp.monty.frameworks.utils.spatial_arithmetics import (
    apply_rf_transform_to_points,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy.typing as npt

    from tbp.monty.frameworks.experiments.logger_args import LoggerArgs
    from tbp.monty.frameworks.models.abstract_monty_classes import Monty
    from tbp.monty.frameworks.models.object_model import GridObjectModel

__all__ = ["ChildOrientationLogger"]

logger = logging.getLogger(__name__)

OBSERVATIONS_FILE = "child_orientations_{object}.csv"
SNAPSHOTS_FILE = "parent_graph_snapshots_{object}.csv"


@dataclass
class _PendingUpdate:
    """Observations of one input channel waiting for the memory update."""

    epoch: int
    episode: int
    object_name: str
    euler_rotation: str
    input_channel: str
    buffer_steps: npt.NDArray[np.int_]
    locations: npt.NDArray[np.float64]
    pose_vectors: npt.NDArray[np.float64]
    object_ids: npt.NDArray[np.float64]


class ChildOrientationLogger(BaseMontyLogger):
    """Logs the child orientations that a parent LM stores, with their voxels.

    At ``post_episode`` (before Monty updates memory), the logger reads the parent
    LM's buffer and converts it into the locations and pose vectors that
    ``GraphMemory.update_memory`` will put into the grid: only steps where the
    channel received input, transformed into the model's reference frame unless
    the object is new. After the update (at the next ``pre_episode``, or at
    ``post_epoch``/``post_train`` for the last episode), it looks up each
    observation's voxel in the updated grid and writes two CSV files per object:

    - ``child_orientations_<object>.csv``: one row per stored observation.
    - ``parent_graph_snapshots_<object>.csv``: one row per node of the updated
      graph, for each logged channel after each episode.

    One file per object keeps the output intact under ``run_parallel.py``, which
    trains each object in its own process. Set ``output_dir`` to a folder outside
    the per-object job folders, because ``run_parallel.py`` deletes those after
    merging the models.

    The ``epoch`` and ``episode`` columns are the training counters, so the logger
    is meant for (supervised) training runs. Under ``run_parallel.py`` each object
    runs all its rotations as episodes of a single epoch, so ``epoch`` is 0 and
    ``episode`` counts that object's rotations.
    """

    def __init__(
        self,
        parent_lm_id: int = 2,
        input_channels: Iterable[str] | None = None,
        object_names: Iterable[str] | None = None,
        output_dir: str | None = None,
        handlers: list | None = None,
    ) -> None:
        """Initialize the logger.

        Args:
            parent_lm_id: Index of the parent LM in ``Monty.learning_modules``.
            input_channels: Input channels of the parent LM to log. If None, logs
                every channel whose name starts with ``learning_module_``.
            object_names: Objects (graph IDs) to log. If None, logs all objects.
            output_dir: Directory to write the CSV files to. If None, uses the
                experiment's output directory.
            handlers: Accepted because ``run_parallel.py`` reads the ``handlers``
                of every data logger config. This logger never calls handlers.
        """
        super().__init__(handlers=handlers if handlers is not None else [])
        self.output_dir = output_dir
        self.parent_lm_id = parent_lm_id
        self.input_channels = (
            set(input_channels) if input_channels is not None else None
        )
        self.object_names = set(object_names) if object_names is not None else None
        self._pending: list[_PendingUpdate] = []
        self._files_started: set[str] = set()

    @override
    def pre_episode(
        self, logger_args: LoggerArgs, output_dir: str, model: Monty
    ) -> None:
        self._write_pending(output_dir, model)

    @override
    def post_episode(
        self, logger_args: LoggerArgs, output_dir: str, model: Monty
    ) -> None:
        lm = model.learning_modules[self.parent_lm_id]
        graph_id = lm.detected_object
        if graph_id is None:
            return
        if self.object_names is not None and graph_id not in self.object_names:
            return
        target = logger_args.target
        euler = "" if target is None else _join(target.euler_rotation, "g")
        self._pending.extend(
            self._collect_updates(
                lm,
                graph_id,
                epoch=logger_args.train_epochs,
                episode=logger_args.train_episodes,
                euler_rotation=euler,
            )
        )

    @override
    def post_epoch(
        self, logger_args: LoggerArgs, output_dir: str, model: Monty
    ) -> None:
        self._write_pending(output_dir, model)

    @override
    def post_train(
        self, logger_args: LoggerArgs, output_dir: str, model: Monty
    ) -> None:
        self._write_pending(output_dir, model)

    @override
    def close(self, logger_args: LoggerArgs, output_dir: str, model: Monty) -> None:
        self._write_pending(output_dir, model)

    def _is_logged_channel(self, input_channel: str) -> bool:
        if self.input_channels is not None:
            return input_channel in self.input_channels
        return input_channel.startswith("learning_module_")

    def _collect_updates(
        self,
        lm,
        graph_id: str,
        epoch: int,
        episode: int,
        euler_rotation: str,
    ) -> list[_PendingUpdate]:
        """Compute what update_memory will add to each logged channel's grid.

        Mirrors the three cases of ``GraphMemory.update_memory``: points of a new
        object are stored as-is; points of a known object are transformed into the
        model's reference frame (inside ``update_model`` for a known channel, or
        before building the graph for a new channel).

        Returns:
            One pending update per logged channel that received input.
        """
        graph_memory = lm.graph_memory
        object_known = graph_id in graph_memory.get_memory_ids()
        object_rotation = lm.detected_rotation_r
        if object_rotation is not None:
            object_rotation = object_rotation.inv()

        # Same inputs GraphLM._update_memory passes to graph_memory.update_memory.
        infos = copy.deepcopy(
            {
                "locations": lm.buffer.get_all_locations_on_object(),
                "features": lm.buffer.get_all_features_on_object(),
                "object_location_rel_body": lm.buffer.stats[
                    "detected_location_rel_body"
                ],
                "location_rel_model": lm.buffer.stats["detected_location_on_model"],
            }
        )
        global_steps = lm.buffer._global_on_object_mask()

        updates = []
        for input_channel, channel_features in infos["features"].items():
            if not self._is_logged_channel(input_channel):
                continue
            missing = np.isnan(channel_features["pose_fully_defined"]).flatten()
            features, locations = graph_memory._extract_entries_with_content(
                channel_features, infos["locations"]
            )
            if len(locations) == 0:
                continue
            if object_known and object_rotation is not None:
                locations, features = apply_rf_transform_to_points(
                    locations=locations,
                    features=features,
                    location_rel_model=infos["location_rel_model"],
                    object_location_rel_body=infos["object_location_rel_body"],
                    object_rotation=object_rotation,
                )
            object_ids = features.get("object_id")
            updates.append(
                _PendingUpdate(
                    epoch=epoch,
                    episode=episode,
                    object_name=graph_id,
                    euler_rotation=euler_rotation,
                    input_channel=input_channel,
                    buffer_steps=global_steps[~missing],
                    locations=np.asarray(locations, dtype=float),
                    pose_vectors=np.asarray(features["pose_vectors"], dtype=float),
                    object_ids=(
                        np.full(len(locations), np.nan)
                        if object_ids is None
                        else np.asarray(object_ids, dtype=float).reshape(-1)
                    ),
                )
            )
        return updates

    def _write_pending(self, output_dir: str, model: Monty) -> None:
        """Look up the voxels of pending observations in the updated grids."""
        if not self._pending:
            return
        graph_memory = model.learning_modules[self.parent_lm_id].graph_memory
        observation_rows: list[dict[str, Any]] = []
        snapshot_rows: list[dict[str, Any]] = []
        for update in self._pending:
            grid = graph_memory.models_in_memory.get(update.object_name, {}).get(
                update.input_channel
            )
            if grid is None:
                # GridTooSmallError: nothing was stored for this channel.
                logger.warning(
                    f"No {update.input_channel} model for {update.object_name} "
                    "after the memory update; logging observations as not stored."
                )
            observation_rows.extend(_observation_rows(update, grid))
            if grid is not None:
                snapshot_rows.extend(_snapshot_rows(update, grid))
        self._pending = []
        directory = Path(self.output_dir if self.output_dir is not None else output_dir)
        for template, rows in (
            (OBSERVATIONS_FILE, observation_rows),
            (SNAPSHOTS_FILE, snapshot_rows),
        ):
            for object_name in dict.fromkeys(row["object"] for row in rows):
                self._append_rows(
                    directory / template.format(object=object_name),
                    [row for row in rows if row["object"] == object_name],
                )

    def _append_rows(self, path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        first_write = str(path) not in self._files_started
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w" if first_write else "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if first_write:
                writer.writeheader()
            writer.writerows(rows)
        self._files_started.add(str(path))


def _observation_rows(
    update: _PendingUpdate, grid: GridObjectModel | None
) -> list[dict[str, Any]]:
    """One row per observation that update_memory put into the grid.

    Returns:
        Rows for child_orientations.csv.
    """
    n = len(update.locations)
    if grid is None:
        voxels = np.full((n, 3), -1)
        in_bounds = np.zeros(n, dtype=bool)
        voxel_to_node: dict[tuple[int, int, int], int] = {}
        counts = None
    else:
        voxels = grid._locations_to_grid_ids(update.locations)
        size = grid._num_voxels_per_dim
        in_bounds = np.all((voxels >= 0) & (voxels < size), axis=1)
        voxel_to_node = _voxel_to_node(grid)
        counts = grid._observation_count.to_dense()

    rows = []
    for i in range(n):
        voxel = _voxel_tuple(voxels[i])
        node = voxel_to_node.get(voxel)
        count = (
            int(counts[voxel[0], voxel[1], voxel[2], 0])
            if counts is not None and in_bounds[i]
            else 0
        )
        rows.append(
            {
                "epoch": update.epoch,
                "episode": update.episode,
                "object": update.object_name,
                "euler_rotation": update.euler_rotation,
                "input_channel": update.input_channel,
                "buffer_step": int(update.buffer_steps[i]),
                "child_object_id": _format_id(update.object_ids[i]),
                **_location_columns(update.locations[i]),
                **_pose_columns(update.pose_vectors[i]),
                "voxel_i": voxel[0],
                "voxel_j": voxel[1],
                "voxel_k": voxel[2],
                "voxel_id": _voxel_id(voxel),
                "in_grid": bool(in_bounds[i]),
                "node_index": "" if node is None else node,
                "voxel_observation_count": count,
            }
        )
    return rows


def _snapshot_rows(
    update: _PendingUpdate, grid: GridObjectModel
) -> list[dict[str, Any]]:
    """One row per node of the graph after this episode's memory update.

    Returns:
        Rows for parent_graph_snapshots.csv.
    """
    positions = np.asarray(grid.pos, dtype=float)
    features = np.asarray(grid.x, dtype=float)
    mapping = grid.feature_mapping
    pv_ids = mapping["pose_vectors"]
    id_ids = mapping.get("object_id")
    voxels = grid._locations_to_grid_ids(positions)
    counts = grid._observation_count.to_dense()
    rows = []
    for node in range(len(positions)):
        voxel = _voxel_tuple(voxels[node])
        rows.append(
            {
                "epoch": update.epoch,
                "episode": update.episode,
                "object": update.object_name,
                "input_channel": update.input_channel,
                "node_index": node,
                "child_object_id": (
                    "" if id_ids is None else _format_id(features[node, id_ids[0]])
                ),
                **_location_columns(positions[node]),
                **_pose_columns(features[node, pv_ids[0] : pv_ids[1]]),
                "voxel_i": voxel[0],
                "voxel_j": voxel[1],
                "voxel_k": voxel[2],
                "voxel_id": _voxel_id(voxel),
                "voxel_observation_count": int(counts[voxel[0], voxel[1], voxel[2], 0]),
            }
        )
    return rows


def _voxel_to_node(grid: GridObjectModel) -> dict[tuple[int, int, int], int]:
    """Map each node's voxel to its node index.

    A node's location is the mean of the locations in its voxel, so it maps back
    to that voxel.

    Returns:
        Dictionary from voxel index (i, j, k) to node index.
    """
    voxels = grid._locations_to_grid_ids(np.asarray(grid.pos, dtype=float))
    return {_voxel_tuple(voxel): node for node, voxel in enumerate(voxels)}


def _voxel_tuple(voxel: npt.NDArray[np.int_]) -> tuple[int, int, int]:
    return int(voxel[0]), int(voxel[1]), int(voxel[2])


def _location_columns(location: npt.NDArray[np.float64]) -> dict[str, float]:
    return {"x": float(location[0]), "y": float(location[1]), "z": float(location[2])}


def _pose_columns(pose_vectors: npt.NDArray[np.float64]) -> dict[str, float]:
    """Raw pose vectors (rows: normal, cd1, cd2) and the matching quaternion.

    Returns:
        Columns pv_0 ... pv_8 and quaternion qx, qy, qz, qw (scalar last).
    """
    columns = {f"pv_{i}": float(v) for i, v in enumerate(pose_vectors)}
    quat = Rotation.from_matrix(pose_vectors.reshape(3, 3)).as_quat()
    columns.update({"qx": quat[0], "qy": quat[1], "qz": quat[2], "qw": quat[3]})
    return columns


def _voxel_id(voxel: tuple[int, int, int]) -> str:
    return "_".join(str(v) for v in voxel)


def _format_id(value: float) -> str:
    return "" if np.isnan(value) else str(int(value))


def _join(values, fmt: str) -> str:
    return "/".join(format(float(v), fmt) for v in values)
