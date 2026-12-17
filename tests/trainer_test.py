import dataclasses
from typing import Any

import pytest

pytest.importorskip("beaker")

from olmo.train.trainer import BeakerLogger


@dataclasses.dataclass
class MockExperiment:
    description: str


@dataclasses.dataclass
class MockWorldLoadClient:
    experiment: MockExperiment


@dataclasses.dataclass
class MockWorkLoad:
    experiment: MockWorldLoadClient

    @staticmethod
    def set_description(ex, description: str):
        ex.description = description

    def get(self, experiment_id):
        return self.experiment

    def update(self, workload: MockWorldLoadClient, description):
        workload.experiment.description = description
        return workload


@dataclasses.dataclass
class MockBeaker:
    workload: MockWorkLoad
    experiment: Any = None


def test_beaker_logger():
    mock_url1 = "https://wandb.ai/prior-ai2/cockatoo/runs/xaj"
    mock_url2 = "https://wandb.ai/prior-ai2/cockatoo/runs/39f"
    ex = MockWorkLoad(MockWorldLoadClient(MockExperiment("Original")))
    logger = BeakerLogger(MockBeaker(ex), ex, 10)
    logger.log_init()
    assert ex.experiment.experiment.description == "[Init] Original"
    logger.add_wandb(mock_url1)
    assert ex.experiment.experiment.description == f"[Init] Original ({mock_url1})"

    logger.add_wandb(mock_url2)
    assert ex.experiment.experiment.description == f"[Init] Original ({mock_url2})"
