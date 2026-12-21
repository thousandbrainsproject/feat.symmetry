# Copyright 2025-2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

import unittest
from collections.abc import Collection
from unittest.mock import MagicMock

from tbp.monty.cmp import Message
from tbp.monty.context import RuntimeContext
from tbp.monty.frameworks.agents import AgentID
from tbp.monty.frameworks.models.monty_base import MontyBase
from tests.unit.frameworks.models.fakes.learning_modules import FakeLearningModule


class RecordingLearningModule(FakeLearningModule):
    """Fake LM that records the LM percepts it receives and outputs a new one."""

    def __init__(self, learning_module_id: str) -> None:
        super().__init__()
        self.learning_module_id = learning_module_id
        self.received_lm_percepts: list[list[Message]] = []
        self.output: Message | None = None

    def get_output(self) -> Message | None:
        return self.output

    def receive(
        self,
        ctx: RuntimeContext,  # noqa: ARG002
        sm_percepts: Collection[Message] | None,  # noqa: ARG002
        lm_percepts: Collection[Message],
        lm_contexts: Collection[Message],  # noqa: ARG002
        lm_votes: Collection[Message],  # noqa: ARG002
        compute_possible_matches: bool = True,  # noqa: ARG002
    ) -> None:
        self.received_lm_percepts.append(list(lm_percepts))
        self.output = MagicMock(
            name=f"{self.learning_module_id}_output", pass_message=True
        )


class MontyBaseSameStepLMOutputsTest(unittest.TestCase):
    def make_monty_base(
        self,
        same_step_lm_outputs: bool,
        lm_to_lm_matrix: list[list[int]] | None = None,
    ) -> MontyBase:
        self.child = RecordingLearningModule("child")
        self.parent = RecordingLearningModule("parent")
        sm = MagicMock()
        sm.sensor_module_id = "sm"
        monty_base = MontyBase(
            sensor_modules=[sm],
            learning_modules=[self.child, self.parent],
            motor_system=MagicMock(),
            sm_to_agent_dict={"sm": AgentID("agent_id_0")},
            sm_to_lm_matrix=[[0], [0]],
            lm_to_lm_matrix=[[], [0]] if lm_to_lm_matrix is None else lm_to_lm_matrix,
            lm_to_lm_vote_matrix=None,
            same_step_lm_outputs=same_step_lm_outputs,
        )
        self.previous_child_output = MagicMock(
            name="previous_child_output", pass_message=True
        )
        monty_base._lm_percepts = {"child": self.previous_child_output}
        monty_base.semantic_id_to_label = None  # set by the experiment
        return monty_base

    def test_parent_gets_previous_step_output_by_default(self) -> None:
        monty_base = self.make_monty_base(same_step_lm_outputs=False)

        monty_base.learning_modules_receive(MagicMock())

        self.assertEqual(
            self.parent.received_lm_percepts, [[self.previous_child_output]]
        )

    def test_parent_gets_same_step_output_when_enabled(self) -> None:
        monty_base = self.make_monty_base(same_step_lm_outputs=True)

        monty_base.learning_modules_receive(MagicMock())

        self.assertEqual(self.parent.received_lm_percepts, [[self.child.output]])

    def test_parent_gets_nothing_when_the_child_now_passes_no_message(self) -> None:
        monty_base = self.make_monty_base(same_step_lm_outputs=True)
        self.child.receive = MagicMock()  # child keeps no output this step

        monty_base.learning_modules_receive(MagicMock())

        self.assertEqual(self.parent.received_lm_percepts, [[]])

    def test_rejects_a_child_indexed_after_its_parent(self) -> None:
        with self.assertRaises(ValueError):
            self.make_monty_base(same_step_lm_outputs=True, lm_to_lm_matrix=[[1], []])

    def test_allows_any_order_when_disabled(self) -> None:
        self.make_monty_base(same_step_lm_outputs=False, lm_to_lm_matrix=[[1], []])


if __name__ == "__main__":
    unittest.main()
