import dataclasses
import itertools
import time
from collections import Counter, defaultdict
import numpy as np

import pytest
import torch
from olmo.util import flatten_lists
from torch.utils.data._utils.worker import WorkerInfo

from olmo.data.iterable_dataset_mixture import IterableDatasetMixture, \
    IterableDataMixtureCheckpoint, ExamplePrefetcher, WorkerState


@dataclasses.dataclass
class MockWorkerInfo:
    id: int
    num_workers: int


@dataclasses.dataclass
class MockItem:
    dataset: str
    idx: int
    epoch: int


@dataclasses.dataclass
class MockDataset:
    name: str
    n: int

    def __len__(self):
        return self.n

    def get(self, item, epoch=0):
        assert 0 <= item < self.n
        return MockItem(self.name, item, epoch)


@dataclasses.dataclass
class SlowMockDataset(MockDataset):
    """Loads odd indices slowly, so out-of-order prefetching visibly re-orders examples"""

    def get(self, item, epoch=0):
        if item % 2:
            time.sleep(0.1)
        return super().get(item, epoch)


def test_single_dataset():
    ds = IterableDatasetMixture(
        [MockDataset("", 10)], global_batch_size=2)
    it = iter(ds)
    for epoch in range(10):
        epoch_data = [next(it) for _ in range(10)]
        assert set(x.idx for x in epoch_data) == set(range(10))
        assert all(x.epoch == epoch for x in epoch_data)


def test_mixture():
    ds = IterableDatasetMixture(
        [MockDataset("a", 10), MockDataset("b", 3)],
        mixture_rates=[0.9, 0.1],
        seed=32,
        global_batch_size=2
    )
    it = iter(ds)
    for_a = []
    for_b = []
    for _ in range(200):
        item: MockItem = next(it)
        if item.dataset == "a":
            for_a.append(item)
        else:
            for_b.append(item)
    assert len(for_a) > (len(for_b) * 0.2)
    for items, ds_len in [(for_a, 10), (for_b, 3)]:
        for epoch in range(len(items)//ds_len):
            epoch_items = items[epoch*ds_len:(epoch+1)*ds_len]
            assert all(x.epoch == epoch for x in epoch_items)
            assert set(x.idx for x in epoch_items) == set(range(ds_len))


def _get_device_batch(_worker_its, device_batch_size):
    while True:
        for it in _worker_its:
            batch = []
            for _ in range(device_batch_size):
                batch.append(next(it))
            yield batch


@pytest.mark.parametrize("world_size,num_workers,device_batch_size", [
    (1, 1, 2),
    (3, 1, 4),
    (2, 2, 2),
    (2, 2, 8),
    (3, 6, 4),
])
def test_distributed(world_size, num_workers, device_batch_size):
    start = 0
    global_batch_size = device_batch_size*world_size
    iterators = []
    datasets = [MockDataset("a", 5), MockDataset("b", 11)]
    mixture_rates = [0.8, 0.2]
    device_iterators = []
    bk = torch.utils.data.get_worker_info
    for rank in range(world_size):
        worker_iterators = []
        for worker_id in range(num_workers):
            worker_iterators.append(iter(IterableDatasetMixture(
                datasets, global_batch_size, mixture_rates=mixture_rates,
                rank=rank, world_size=world_size,
                worker_info=MockWorkerInfo(worker_id, num_workers),
                seed=32, start_index=start)))

        device_iterators.append(_get_device_batch(worker_iterators, device_batch_size))
    torch.utils.data.get_worker_info = bk

    grouped_by_dataset = defaultdict(list)
    for i in range(4):
        global_batch = []
        for it in device_iterators:
            global_batch += next(it)
        global_batch.sort(key=lambda x: x.epoch)
        for ex in global_batch:
            grouped_by_dataset[ex.dataset].append(ex)

    for dataset in datasets:
        items = grouped_by_dataset[dataset.name]
        ds_len = dataset.n
        for epoch in range(len(items)//ds_len):
            epoch_items = items[epoch*ds_len:(epoch+1)*ds_len]
            assert all(x.epoch == epoch for x in epoch_items)
            assert set(x.idx for x in epoch_items) == set(range(ds_len))


@pytest.mark.parametrize("ns,start_index,world_size,rank", [
     ([11], 16, 1, 0),
     ([8], 201, 1, 0),
     ([17, 27], 50, 1, 0),
     ([5, 7], 20, 2, 1),
     ([5, 7, 3], 27, 3, 0),
])
def test_dataset_start_at(ns, start_index, world_size, rank):
    datasets = [MockDataset("", n) for n in ns]
    global_batch_size = world_size
    ff_ds = IterableDatasetMixture(
        datasets, start_index=start_index,
        rank=rank, world_size=world_size,
        global_batch_size=global_batch_size,
    )
    ff_it = iter(ff_ds)
    ds = IterableDatasetMixture(
        datasets, start_index=0,
        rank=rank, world_size=world_size,
        global_batch_size=global_batch_size,
    )
    it = iter(ds)
    for _ in range(start_index // global_batch_size):
        for _ in range(global_batch_size//world_size):
            next(it)
    for _ in range(30):
        assert next(it) == next(ff_it)


class MockPacker:
    def __init__(self, buffer_size, verbose=False):
        self.buffer_size = buffer_size
        self.verbose = verbose
        self._buffer = []

    def get_buffered_example_ids(self):
        return [x[0] for x in self._buffer]

    def __call__(self, example_id, example):
        # We use RNG state based on `example_id` to make the packer be deterministic
        if np.random.RandomState(example_id * 37).random() < 0.1:
            if self.verbose:
                print(f"Yield {example_id} from {[x[0] for x in self._buffer]}")
            return dict(items=[example])
        if self.verbose:
            print(f"Add {example_id}")
        self._buffer.append((example_id, example))

        if len(self._buffer) == self.buffer_size:
            rng = np.random.RandomState(sum(x[0]*17 for x in self._buffer))
            n_to_pack = rng.randint(1, 4)
            to_pack = rng.choice(len(self._buffer), n_to_pack, replace=False)
            to_pack = sorted(to_pack, reverse=True)
            if self.verbose:
                print(f"Yield {[self._buffer[i][0] for i in to_pack]} from {[x[0] for x in self._buffer]}")
            return dict(items=[self._buffer.pop(i)[1] for i in to_pack])


def test_restore_packing_simple():
    datasets = [MockDataset("a", 17), MockDataset("b", 12)]
    ds = IterableDatasetMixture(
        datasets, mixture_rates=[0.8, 0.2], global_batch_size=2, packer=MockPacker(4),
        track_packing_state=True)
    checkpoint_at = 4
    after_checkpoint = 4
    it = iter(ds)
    for _ in range(checkpoint_at):
        batch = next(it)
    checkpoint = IterableDataMixtureCheckpoint([batch["data_worker_state"]], 1, 1)

    ds = IterableDatasetMixture(
        datasets, mixture_rates=[0.8, 0.2], global_batch_size=2, packer=MockPacker(4),
        track_packing_state=True)
    ds.resume_from = checkpoint
    ff_it = iter(ds)
    for i in range(after_checkpoint):
        actual = next(ff_it)["items"]
        expected = next(it)["items"]
        assert actual == expected


@pytest.mark.parametrize("world_size,num_workers,checkpoint_at", [
    (1, 1, 19),
    (1, 2, 4),
    (3, 1, 19),
    (4, 8, 19),
    (4, 7, 16),
    (5, 3, 29),
])
def test_restore_packing_global(world_size, num_workers, checkpoint_at):
    device_batch_size = 2
    global_batch_size = device_batch_size*world_size
    iterators = []
    datasets = [MockDataset("a", 23), MockDataset("b", 17)]
    mixture_rates = [0.8, 0.2]
    device_iterators = []

    def _build_iterator(_resume_from=None):
        rank_iterators = []
        all_workers = []
        for rank in range(world_size):
            worker_iterators = []
            for worker_id in range(num_workers):
                ds = IterableDatasetMixture(
                    datasets, global_batch_size, mixture_rates=mixture_rates,
                    rank=rank, world_size=world_size,
                    packer=MockPacker(5), track_packing_state=True,
                    worker_info=MockWorkerInfo(worker_id, num_workers),
                    seed=32, resume_from=_resume_from
                )
                all_workers.append(ds)
                worker_iterators.append(iter(ds))
            rank_iterators.append(_get_device_batch(worker_iterators, device_batch_size))

        def get_batch():
            while True:
                yield flatten_lists(next(r) for r in rank_iterators)
        return get_batch(), all_workers

    it, workers = _build_iterator(None)
    _data_worker_states = {}
    for ix in range(checkpoint_at):
        batch = next(it)
        for ex in batch:
            state = ex["data_worker_state"]
            if state.worker_global_id not in _data_worker_states:
                _data_worker_states[state.worker_global_id] = state
            else:
                cur_version = _data_worker_states[state.worker_global_id].version
                if cur_version < state.version:
                    _data_worker_states[state.worker_global_id] = state

    checkpoint = IterableDataMixtureCheckpoint(
        list(_data_worker_states.values()), world_size, num_workers,
        next_worker_id=checkpoint_at % num_workers)
    ff_it, ff_workers = _build_iterator(checkpoint)

    for _ in range(10):
        actual = [x["items"] for x in next(ff_it)]
        expected = [x["items"] for x in next(it)]
        assert actual == expected


def test_stratify():
    datasets = [MockDataset("a", 17), MockDataset("b", 12)]
    ds = IterableDatasetMixture(
        datasets, mixture_rates=[0.8, 0.2], stratify=True, global_batch_size=2)
    it = iter(ds)
    grouped_by_dataset = defaultdict(list)
    for _ in range(10):
        ex = next(it)
        grouped_by_dataset[ex.dataset].append(ex)
    assert len(grouped_by_dataset["a"]) == 8
    assert len(grouped_by_dataset["b"]) == 2

    for _ in range(90):
        ex = next(it)
        grouped_by_dataset[ex.dataset].append(ex)
    assert len(grouped_by_dataset["a"]) == 80
    assert len(grouped_by_dataset["b"]) == 20
    for dataset in datasets:
        items = grouped_by_dataset[dataset.name]
        ds_len = dataset.n
        for epoch in range(len(items)//ds_len):
            epoch_items = items[epoch*ds_len:(epoch+1)*ds_len]
            assert all(x.epoch == epoch for x in epoch_items)
            assert set(x.idx for x in epoch_items) == set(range(ds_len))


def _run_prefetcher(out_of_order, late_after=1.0):
    dataset = SlowMockDataset("a", 8)
    prefetcher = ExamplePrefetcher(4, out_of_order=out_of_order, late_after=late_after)
    try:
        tags = []
        for ix in range(8):
            ready = prefetcher(dataset, ix, 0, tag=ix)
            if ready is not None:
                item, tag = ready
                assert item == MockItem("a", tag, 0)
                tags.append(tag)
        return tags, prefetcher.pending_tags()
    finally:
        prefetcher.close()


def test_prefetcher_in_order():
    tags, pending = _run_prefetcher(False)
    assert tags == [0, 1, 2, 3]
    assert sorted(pending) == [4, 5, 6, 7]


def test_prefetcher_out_of_order():
    # The odd examples take longer than `late_after`, so they get moved to the back of the window
    tags, pending = _run_prefetcher(True, late_after=0.01)
    assert sorted(tags) == [0, 2, 4, 6]
    assert sorted(pending) == [1, 3, 5, 7]


def test_prefetcher_out_of_order_keeps_order_if_fast():
    # Nothing is slow enough to be moved to the back, so the order is the in-order one
    tags, pending = _run_prefetcher(True)
    assert tags == [0, 1, 2, 3]
    assert sorted(pending) == [4, 5, 6, 7]


def test_restore_packing_out_of_order():
    datasets = [SlowMockDataset("a", 23), SlowMockDataset("b", 17)]

    def _build(resume_from=None):
        ds = IterableDatasetMixture(
            datasets, global_batch_size=2, mixture_rates=[0.8, 0.2], seed=32,
            packer=MockPacker(5), track_packing_state=True,
            prefetch_threads=4, prefetch_out_of_order=True, resume_from=resume_from)
        return iter(ds)

    def _ids(examples):
        return [(x.dataset, x.idx, x.epoch) for x in examples]

    it = _build()
    seen = []
    for _ in range(20):
        batch = next(it)
        seen += _ids(batch["items"])
        state = batch["data_worker_state"]
    assert len(set(seen)) == len(seen)
    assert state.pending_example_ids, "Examples in flight should be checkpointed"

    checkpoint = IterableDataMixtureCheckpoint([state], 1, 1)
    resumed = []
    ff_it = _build(checkpoint)
    for _ in range(60):
        resumed += _ids(next(ff_it)["items"])

    # No example should be produced twice, and everything the un-checkpointed iterator goes on
    # to produce should still be produced after resuming
    assert len(set(resumed)) == len(resumed)
    assert set(seen).isdisjoint(resumed)
    expected = []
    for _ in range(20):
        expected += _ids(next(it)["items"])
    assert set(expected) <= set(resumed)


@pytest.mark.parametrize("checkpoint_at", [3, 8, 15])
def test_restore_packing_chained(checkpoint_at):
    datasets = [MockDataset("a", 23), MockDataset("b", 17)]

    def _build(resume_from=None, worker_id=0, num_workers=1):
        ds = IterableDatasetMixture(
            datasets, global_batch_size=2, mixture_rates=[0.8, 0.2], seed=32,
            packer=MockPacker(5), track_packing_state=True, resume_from=resume_from,
            world_size=1, rank=0, worker_info=MockWorkerInfo(worker_id, num_workers))
        return iter(ds)

    def _take(it, n):
        ids = []
        for _ in range(n):
            batch = next(it)
            ids += [(x.dataset, x.idx, x.epoch) for x in batch["items"]]
        return ids, batch["data_worker_state"]

    # Checkpoint with two workers, then resume with one so it can yield before catching up
    workers = [_build(worker_id=i, num_workers=2) for i in range(2)]
    seen, states = [], []
    for it in workers:
        ids, state = _take(it, checkpoint_at)
        seen += ids
        states.append(state)
    first = IterableDataMixtureCheckpoint(states, 1, 2)

    it = _build(first)
    resumed, state = _take(it, 1)
    seen += resumed
    assert state.on_example < max(x.on_example for x in first.worker_states)

    def _resume_from(checkpoint):
        return seen + _take(_build(checkpoint), 60)[0]

    # Without the chain, examples `first` saw are repeated
    unchained = _resume_from(IterableDataMixtureCheckpoint([state], 1, 1))
    assert len(set(unchained)) < len(unchained)

    second = IterableDataMixtureCheckpoint([state], 1, 1, previous=first)
    assert second.previous is not None
    chained = _resume_from(second)
    assert len(set(chained)) == len(chained)
    expected = itertools.islice(IterableDatasetMixture(
        datasets, global_batch_size=None, mixture_rates=[0.8, 0.2], seed=32), 60)
    assert {(x.dataset, x.idx, x.epoch) for x in expected} <= set(chained)

    # Once caught up the chain is dropped
    state = _take(it, 30)[1]
    assert IterableDataMixtureCheckpoint([state], 1, 1, previous=first).previous is None


def test_restore_checkpoint_missing_worker():
    first = IterableDataMixtureCheckpoint([WorkerState(0, 10, []), WorkerState(1, 11, [])], 1, 2)
    second = IterableDataMixtureCheckpoint([WorkerState(0, 14, [])], 1, 2, previous=first)
    assert second.worker_states[1].on_example == -1
    assert second.seen_example(11) and second.seen_example(12)
    assert not second.seen_example(13)


def test_restore_checkpoint_prune_keeps_chain():
    # `first` buffered 998, so the run after `second` re-submits it and stalls at a frontier
    # below 1000 even though `second` is behind it
    first = IterableDataMixtureCheckpoint([WorkerState(0, 1000, [998]), WorkerState(1, 991, [])], 1, 2)
    second = IterableDataMixtureCheckpoint([WorkerState(1, 995, [])], 1, 2, previous=first)
    third = IterableDataMixtureCheckpoint(
        [WorkerState(0, 998, []), WorkerState(1, 997, [])], 1, 2, previous=second)
    assert third.previous is not None
    assert third.seen_example(1000)
    assert not third.seen_example(999)

    # Past everything the chain started, it is dropped
    caught_up = IterableDataMixtureCheckpoint(
        [WorkerState(0, 1010, []), WorkerState(1, 1011, [])], 1, 2, previous=third)
    assert caught_up.previous is None
