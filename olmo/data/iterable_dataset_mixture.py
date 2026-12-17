import dataclasses
import logging
from concurrent import futures
from concurrent.futures import ThreadPoolExecutor, Future
from typing import List, Optional, Any, Dict, Tuple

import numpy as np
import torch

from olmo.data.dataset import DeterministicDataset
from olmo.torch_util import get_world_size, get_global_rank
from olmo.util import make_random_state, make_random_generator

log = logging.getLogger(__name__)


class ExamplePrefetcher:
    """Runs `dataset.get` on a small window of examples at a time.

    Video examples are dominated by file IO and decode, both of which release the GIL, so keeping
    a few in flight inside one worker recovers much of what extra workers would -- without another
    process, another copy of the datasets, or the memory that comes with them.

    By default the window is FIFO, so the example *order* is exactly what it would be without
    prefetching. With `out_of_order` an example that is not ready after `late_after` seconds is
    moved to the back of the window instead, and from then on is only returned once it is done, so
    one slow load no longer holds up the window. The order is therefore still the FIFO one apart
    from the slow examples. This prevents a single example with a long looad time blocking, but
    makes order non-deterministic. Users should use `pending_tags` to checkpoint which examples
    are in-flight in this mode to ensure clean restarts.
    """

    def __init__(self, window: int, out_of_order: bool = False, late_after: float = 1.0):
        assert window > 0
        self.window = window
        self.out_of_order = out_of_order
        self.late_after = late_after
        self.pool = ThreadPoolExecutor(max_workers=window, thread_name_prefix="example-prefetch")
        # future -> (dataset, ix, epoch, tag), in the order they should be returned
        self.pending: Dict[Future, Tuple] = {}
        # Futures that already got their turn at the front of the window
        self.late = set()

    def __call__(self, dataset, ix: int, epoch: int, tag=None):
        future = self.pool.submit(dataset.get, ix, epoch)
        self.pending[future] = (dataset, ix, epoch, tag)
        if len(self.pending) <= self.window:
            return None  # still filling the window
        return self._pop()

    def pending_tags(self) -> Tuple:
        """Tags of the examples that are still in flight"""
        return tuple(tag for *_, tag in self.pending.values())

    def _timeout(self, future) -> Optional[float]:
        if not self.out_of_order:
            return None  # block until the next example in order is done
        # A late future has already held up the window once, so now only take it if it is ready
        return 0 if future in self.late else self.late_after

    def _pop(self):
        while True:
            for future in list(self.pending):
                try:
                    result = future.result(self._timeout(future))
                except futures.TimeoutError:
                    # move to the back and try another example so we don't get blocked
                    self.pending[future] = self.pending.pop(future)
                    self.late.add(future)
                    continue
                except Exception as e:
                    dataset, ix, epoch, _ = self.pending.pop(future)
                    self.late.discard(future)
                    # The future has no idea which example it was, so re-attach that here --
                    # otherwise these become undebuggable.
                    e.add_note(f"Error getting example {ix}/{epoch} from {dataset.dataset}")
                    raise e
                self.late.discard(future)
                return result, self.pending.pop(future)[-1]
            # Everything is late and still loading, so wait for whatever finishes first
            futures.wait(self.pending, return_when=futures.FIRST_COMPLETED)

    def close(self):
        # Don't block on in-flight loads: the consumer is done with them, and waiting stalls
        # every epoch teardown for a full window of video decodes.
        for future in self.pending:
            future.cancel()
        self.pending.clear()
        self.late.clear()
        self.pool.shutdown(wait=False, cancel_futures=True)


@dataclasses.dataclass
class WorkerState:
    """State of a DataLoader worker that is using packing"""

    worker_global_id: int
    """Global id for the worker"""

    on_example: int
    """Last example the worker started loading"""

    skipped_example_ids: List[int]
    """Examples the packer is currently buffering"""

    pending_example_ids: Tuple[int, ...] = ()
    """Examples still in flight in the prefetcher, only set when prefetching out-of-order"""
    # An immutable default, so states checkpointed before this field existed still unpickle

    @property
    def version(self):
        return self.on_example


@dataclasses.dataclass
class IterableDataMixtureCheckpoint:
    """Light-weight checkpoint that stores the state of a `IterableDatasetMixture`"""
    worker_states: List[WorkerState]
    world_size: int
    num_workers: int
    next_worker_id: int = 0
    previous: Optional["IterableDataMixtureCheckpoint"] = None
    """Checkpoint the dataloader resumed from, covers examples `worker_states` do not yet"""

    def __post_init__(self):
        n_workers = self.world_size*self.num_workers
        if self.previous is not None:
            # Workers that have not produced anything since resuming can rely on `previous`
            have = {x.worker_global_id for x in self.worker_states}
            self.worker_states = list(self.worker_states) + [
                WorkerState(i, -1, []) for i in range(n_workers) if i not in have]
        assert len(self.worker_states) == n_workers
        self.worker_states = sorted(self.worker_states, key=lambda x: x.worker_global_id)
        assert [x.worker_global_id for x in self.worker_states] == list(range(len(self.worker_states)))
        self.previous = self._prune(self.previous, min(x.on_example for x in self.worker_states))

    @staticmethod
    def _prune(checkpoint, frontier):
        # A checkpoint is redundant once every worker is past the last example it started, and its
        # own chain is redundant too -- a short run can have a lower frontier than the run it
        # resumed from. We copy rather than edit, since the dataset might still be resuming from it
        if checkpoint is None:
            return None
        pruned = IterableDataMixtureCheckpoint._prune(checkpoint.previous, frontier)
        if pruned is None and frontier >= max(x.on_example for x in checkpoint.worker_states):
            return None
        if pruned is checkpoint.previous:
            return checkpoint
        return dataclasses.replace(checkpoint, previous=pruned)

    def seen_example(self, on_example: int) -> bool:
        """Whether the checkpointed dataloader already produced example number `on_example`"""
        if self.previous is not None and self.previous.seen_example(on_example):
            return True
        state = self.worker_states[on_example % len(self.worker_states)]
        if state.on_example < on_example:
            return False
        # Examples in the packer or the prefetcher were started but never produced, so they
        # need to be re-submitted rather than skipped
        return (on_example not in state.skipped_example_ids and
                on_example not in state.pending_example_ids)


class IterableDatasetMixture(torch.utils.data.IterableDataset[Dict[str, Any]]):
    """Infinitely iterates over a mixture of datasets"""

    def __init__(
        self,
        datasets: List[DeterministicDataset],
        global_batch_size: Optional[int],
        packer: Any = None,
        mixture_rates: List[float]=None,
        seed: int = 0,
        start_index: int = 0,
        shuffle: bool = True,
        world_size: Optional[int] = None,
        rank: Optional[int] = None,
        stratify: bool = False,
        worker_info=None,
        track_packing_state: bool = False,
        legacy_rng: bool = False,
        resume_from: Optional[IterableDataMixtureCheckpoint] = None,
        prefetch_threads: int = 0,
        prefetch_out_of_order: bool = False,
    ):
        self.prefetch_threads = prefetch_threads
        self.prefetch_out_of_order = prefetch_out_of_order
        if prefetch_out_of_order:
            assert prefetch_threads > 0, "Out-of-order prefetching needs prefetch threads"
            assert packer is not None, "Out-of-order prefetching is only supported with packing"
        self.datasets = list(datasets)
        self.track_packing_state = track_packing_state
        if mixture_rates:
            self.mixture_rates = np.array(mixture_rates, dtype=np.float32)
        else:
            self.mixture_rates = None

        self.seed = seed
        assert seed is not None
        self.shuffle = shuffle
        self.legacy_rng = legacy_rng

        self.resume_from = resume_from
        self.resume_from_index: int = start_index

        self.rank = rank if rank is not None else get_global_rank()
        self.world_size = world_size if world_size is not None else get_world_size()
        self.stratify = stratify
        self.worker_info = worker_info  # For testing
        self.packer = packer

        self.global_batch_size = global_batch_size

    def _get_next_source(self, rng, counts) -> int:
        if len(self.datasets) == 1:
            return 0
        if self.stratify:
            return np.argmax(self.mixture_rates - counts/counts.sum())
        else:
            return rng.choice(len(self.datasets), p=self.mixture_rates)

    def _get_order(self, dataset_ix, epoch):
        shuffled_order = np.arange(len(self.datasets[dataset_ix]), dtype=np.int32)
        if self.legacy_rng:
            make_random_state(self.seed, dataset_ix, epoch).shuffle(shuffled_order)
        else:
            make_random_generator(self.seed, dataset_ix, epoch).shuffle(shuffled_order)
        return shuffled_order

    def __iter__(self):
        worker_info = self.worker_info or torch.utils.data.get_worker_info()
        if worker_info:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
            if (
                self.resume_from is not None and
                self.resume_from.num_workers == num_workers and
                self.world_size == self.resume_from.world_size
            ):
                # Offset the worker ids so that the first batch will be yielded by worker_id
                # `resume_first_worker_id`
                # This is needed if resuming from stateful workers since, for example, if
                # worker 1 was the last worker used before checkpointing we should start
                # with worker 2, not worker 0
                worker_id = (worker_id + self.resume_from.next_worker_id) % worker_info.num_workers
        else:
            num_workers = 1
            worker_id = 0

        global_worker_id = self.rank * num_workers + worker_id
        num_global_workers = self.world_size * num_workers

        if self.legacy_rng:
            rng = np.random.RandomState(self.seed)
        else:
            rng = make_random_generator(self.seed)
        counts = np.zeros(len(self.datasets), dtype=np.int64)

        on_example = -1
        shuffled_ixs = [(None, None) for _ in self.datasets]
        prefetcher = (ExamplePrefetcher(self.prefetch_threads, self.prefetch_out_of_order)
                      if self.prefetch_threads else None)
        try:
            yield from self._iter(
                rng, counts, on_example, shuffled_ixs, prefetcher,
                num_workers, worker_id, global_worker_id, num_global_workers)
        finally:
            if prefetcher is not None:
                prefetcher.close()

    def _iter(self, rng, counts, on_example, shuffled_ixs, prefetcher,
              num_workers, worker_id, global_worker_id, num_global_workers):
        while True:
            # Get the next dataset to sample, we do this in every worker, and even if we
            # are fast-forwarding, so `rng` and `counts` are synced with `on_example`
            dataset_ix = self._get_next_source(rng, counts)
            count = int(counts[dataset_ix])
            counts[dataset_ix] += 1
            on_example += 1

            # Maybe fast-forwarding past this example
            if self.resume_from:
                if self.resume_from.seen_example(on_example):
                    continue
            elif on_example < self.resume_from_index:
                continue

            # Check if the worker is assigned this example
            if self.global_batch_size and self.packer is None:
                # `DataLoader` will collect full batches one-at-a-time for each worker
                # (so global batch 0 is produced by all worker 0s on each rank)
                # Therefore we all examples per a batch to one worker id, that way the global
                # batch will contain examples `on_example` to `on_example+global_batch_size`
                # This prevents data order changing w/num workers and edge cases where examples
                # from near the end of an epoch and the start of the next epoch get mixed together.
                on_batch = on_example // self.global_batch_size
                if on_batch % num_workers != worker_id:
                    continue
                batch_ix = on_example % self.global_batch_size
                if batch_ix % self.world_size != self.rank:
                    continue
            else:
                # if packing we can't make similar promises about the data order, or compute
                # what batch we are on in the same way, so we just keep it simple
                if on_example % num_global_workers != global_worker_id:
                    continue

            # Actually the load the example
            dataset = self.datasets[dataset_ix]
            epoch = count // len(dataset)
            if self.shuffle:
                shuffled_for, shuffled_order = shuffled_ixs[dataset_ix]
                if epoch != shuffled_for:
                    shuffled_order = self._get_order(dataset_ix, epoch)
                    shuffled_ixs[dataset_ix] = (epoch, shuffled_order)

                example_ix = int(shuffled_order[count % len(dataset)])
            else:
                example_ix = count % len(dataset)

            if prefetcher is None:
                try:
                    out = dataset.get(example_ix, epoch)
                except Exception as e:
                    e.add_note(f"Error getting example {example_ix}/{epoch} from {dataset.dataset}")
                    raise e
                out_example = on_example
            else:
                # Submits this example and hands back an earlier one (or None while the window
                # fills), so `on_example` travels with its example -- the packer is keyed by it and
                # must see the index that produced `out`.
                ready = prefetcher(dataset, example_ix, epoch, tag=on_example)
                if ready is None:
                    continue
                out, out_example = ready

            # Either yield it or add it to the packer
            if self.packer is None:
                yield out
            else:
                out = self.packer(out_example, out)
                if out is not None:
                    if self.track_packing_state:
                        # Snapshot the worker state to enable dataset checkpointing. `on_example` is
                        # the last example we started loading, so everything before it that has not
                        # been produced yet must be listed as buffered or in flight.
                        out["data_worker_state"] = WorkerState(
                            global_worker_id, on_example,
                            self.packer.get_buffered_example_ids(),
                            prefetcher.pending_tags() if prefetcher is not None else ())
                    yield out
