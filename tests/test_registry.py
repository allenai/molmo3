import numpy as np
import pytest

from olmo.data.dataset import Dataset, ListDatasetConfig
# Note: ordering does not matter here, we can call get_dataset_by_name before importing/populating registry
from olmo.data.get_dataset import get_dataset_by_name
from olmo.registry import registry


class TinyRegistryDatasetConfig(ListDatasetConfig, in_union=False):
    """A data-free dataset of random images"""
    n_examples: int = 4

    def build_data(self, split: str):
        return list(range(self.n_examples))

    def format_example(self, example, rng, split):
        return dict(image=rng.randint(0, 255, (8, 8, 3), dtype=np.uint8), message_list=[])


@pytest.fixture(scope="session", autouse=True)
def populate_registry():
    name = "test_registry"
    registry.register(f"dataset/{name}", lambda: TinyRegistryDatasetConfig(n_examples=4))
    return dict(name=name)


def test_compare_dataset(populate_registry):
    dataset1 = TinyRegistryDatasetConfig(n_examples=4).build("train")
    dataset2 = get_dataset_by_name(populate_registry["name"], split="train")
    assert len(dataset2) == 4
    assert np.all(
        dataset1.get(0, np.random.RandomState(132))["image"] ==
        dataset2.get(0, np.random.RandomState(132))["image"]
    )


def test_types_internal(populate_registry):
    """Datasets built through the registry are `Dataset`s, for type hints"""
    dataset2 = get_dataset_by_name(populate_registry["name"], split="train")
    assert isinstance(dataset2, Dataset)
