import dataclasses
import faulthandler
import logging
import os
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from os.path import join
from typing import ClassVar, Any, Dict, Union, Tuple, Generic, TypeVar, Optional

import datasets
import numpy as np

from olmo.config import BasePolymorphicConfig
from olmo.preprocessing.text_preprocessor import MessageWeight
from olmo.util import make_random_generator

if "MOLMO_DATA_DIR" in os.environ:
    DATA_HOME = join(os.environ["MOLMO_DATA_DIR"], "torch_datasets")
    VIDEO_DATA_HOME = join(os.environ["MOLMO_DATA_DIR"], "video_datasets")
    MULTI_IMG_DATA_HOME = join(os.environ["MOLMO_DATA_DIR"], "multi_image_datasets")
else:
    warnings.warn("MOLMO_DATA_DIR is not set, data loading might fail")
    DATA_HOME = os.environ.get('DATA_HOME', "")
    VIDEO_DATA_HOME = os.environ.get('VIDEO_DATA_HOME', "")
    MULTI_IMG_DATA_HOME = ""


PUBLIC_VIDEO_BASE_URL = "https://storage.googleapis.com/video-olmo-eval"


class Dataset:

    def __len__(self):
        raise NotImplementedError()

    def __getitem__(self, item):
        return self.get(item, np.random)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def get(self, item, rng):
        # `rng` is used to support deterministic data augmentation for tasks that require it.
        # Used to avoid the hazards of relying on the global rng state for determinism
        raise NotImplementedError()


# The `Slow example` warning below only prints once an example returns, so a fetch that never
# returns is invisible. A daemon thread per process reports what each fetch thread has had in
# flight past _WATCHDOG_REPORT_S and dumps the process's stacks once past _WATCHDOG_DUMP_S.
_WATCHDOG_PERIOD_S = 30.0
_WATCHDOG_REPORT_S = 120.0
_WATCHDOG_DUMP_S = 300.0
_in_flight: Dict[int, Dict[str, Any]] = {}
_in_flight_lock = threading.Lock()
_watchdog_pid: Optional[int] = None


def _report_in_flight(now: float) -> None:
    with _in_flight_lock:
        entries = list(_in_flight.values())
    for e in entries:
        elapsed = now - e["t0"]
        if elapsed < _WATCHDOG_REPORT_S or now - e.get("reported", -float("inf")) < _WATCHDOG_REPORT_S:
            continue
        e["reported"] = now
        logging.warning(f"Example in flight for {elapsed:.0f}s: {e['dataset']} idx={e['idx']} "
                        f"epoch={e['epoch']} stage={e['stage']} source={e['source']} pid={os.getpid()}")
        if elapsed >= _WATCHDOG_DUMP_S and not e.get("dumped"):
            e["dumped"] = True
            sys.stderr.write(f"Stacks of pid {os.getpid()} after {elapsed:.0f}s on "
                             f"{e['dataset']} idx={e['idx']}:\n")
            sys.stderr.flush()
            faulthandler.dump_traceback(all_threads=True)


def _watchdog_loop() -> None:
    while True:
        time.sleep(_WATCHDOG_PERIOD_S)
        _report_in_flight(time.monotonic())


def _start_watchdog() -> None:
    # per process: dataloader workers are forked and threads do not survive a fork
    global _watchdog_pid
    if _watchdog_pid == os.getpid():
        return
    _watchdog_pid = os.getpid()
    threading.Thread(target=_watchdog_loop, name="example-watchdog", daemon=True).start()


class DeterministicDataset:
    """Dataset wrapper that supports padding and controls the random seed based on the epoch
    and slow-example monitoring"""

    def __init__(self, dataset: Dataset, preprocessor, seed, n_pad=0, weighting=None,
                 preprocessor_kwargs=None, legacy_rng=True, prefetch_threads=0):
        self.dataset = dataset
        self.preprocessor = preprocessor
        self.legacy_rng = legacy_rng
        self.weighting = weighting
        self.seed = seed
        self.n_pad = n_pad
        self.preprocessor_kwargs = preprocessor_kwargs if preprocessor_kwargs else {}
        self.prefetch_threads = prefetch_threads
        self._pool = None
        if prefetch_threads <= 0:
            # `_MapDatasetFetcher.fetch` checks `hasattr(dataset, "__getitems__") and
            # dataset.__getitems__`, so a falsy instance attribute restores the serial fetch.
            self.__getitems__ = None

    def __len__(self):
        return len(self.dataset) + self.n_pad

    def __getitem__(self, idx):
        return self.get(idx, 0)

    def __getitems__(self, idxs):
        """Build a whole batch's examples with `prefetch_threads` of them in flight.

        Called by the map-style fetcher one batch at a time, so concurrency is capped at the batch
        size; it overlaps read latency, not CPU. `get` is a pure function of `(seed, idx, epoch)`
        and results keep their order, so `collate_fn` sees the same list as the serial path.
        """
        if self._pool is None:
            self._pool = ThreadPoolExecutor(
                max_workers=self.prefetch_threads, thread_name_prefix="example-fetch")
        return list(self._pool.map(self.__getitem__, idxs))

    def __getstate__(self):
        # A pool cannot be pickled into a `spawn` worker; each worker builds its own on first use.
        return dict(self.__dict__, _pool=None)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def get(self, idx, epoch=0):
        rng_idx = idx
        if idx < len(self.dataset) and hasattr(self.dataset, "get_rng_index"):
            rng_idx = self.dataset.get_rng_index(idx)
        if self.legacy_rng:
            seed = (self.seed * 195172 + rng_idx + len(self.dataset)*epoch) % (2 ** 32 - 1)
            rng = np.random.RandomState(seed)
        else:
            seed = (self.seed, rng_idx, epoch)
            rng = make_random_generator(*seed)


        t0 = time.monotonic()

        # Starts a watchdog thread to warn if there is an example that is very slow to low, we
        # have sometimes hit cases where a hiccup in filesystem IO can make long videos
        # very slow to load, this we at least flag the issue in the logs
        _start_watchdog()
        key = threading.get_ident()
        entry = {"t0": t0, "dataset": type(self.dataset).__name__, "idx": idx, "epoch": epoch,
                 "stage": "get", "source": None}
        with _in_flight_lock:
            _in_flight[key] = entry
        try:
            if idx >= len(self.dataset):
                # Padding example
                item = self.dataset.get(0, rng)
                metadata = dict(item.get("metadata", {}))
                metadata["valid"] = False
                # Dedicated padding marker: generation eval drops padding via this key, NOT `valid`
                # (SN abstention sets valid=False on real not-attainable rows it needs scored).
                metadata["_padding"] = True
            else:
                item = dict(self.dataset.get(idx, rng))
                metadata = dict(item.get("metadata", {}))
            metadata["_getter_seed"] = seed
            metadata["_idx"] = idx
            metadata["_epoch"] = epoch
            item["metadata"] = metadata
            source = item.get("video") or item.get("image")
            entry["source"], entry["stage"] = source, "preprocess"
            if self.weighting:
                own = item.get("weight")
                weighting = self.weighting
                if own is not None:
                    # an example's own scale (an MVP group's min(1, k / n)) multiplies the leg's weight
                    if not isinstance(own, (int, float)) or not isinstance(weighting, MessageWeight):
                        raise ValueError(f"cannot combine example weight {own!r} with leg weighting {weighting!r}")
                    weighting = dataclasses.replace(
                        weighting, weight=own * (1.0 if weighting.weight is None else weighting.weight))
                item["weight"] = weighting
            if self.preprocessor:
                item = self.preprocessor(item, rng, **self.preprocessor_kwargs)
        finally:
            with _in_flight_lock:
                _in_flight.pop(key, None)
        # a single slow example stalls its rank and, through the collectives, every other rank
        elapsed = time.monotonic() - t0
        if elapsed > 60:
            logging.warning(f"Slow example: {elapsed:.0f}s for {type(self.dataset).__name__} "
                            f"idx={idx} epoch={epoch} source={source}")
        return item


class BaseDatasetConfig(BasePolymorphicConfig):
    """Base config for all dataset configs"""
    subclass_type: ClassVar[Optional[str]] = "dataset"
    DEFAULT_MAX_TOKENS: ClassVar[int] = 2048
    HOLD_OUT_FLAGS: ClassVar[Tuple[str, ...]] = ("exclude_coco_val2017", "cap_split")
    """Eval hold-out filters, off for configs saved before they existed"""
    """Max tokens to use during generation
    
    This can be used to cut-off de-generate generations wasting a lot of GPU time during eval
    """

    @classmethod
    def update_legacy_settings(cls, config):
        for f in dataclasses.fields(cls):
            if f.name in cls.HOLD_OUT_FLAGS and f.name not in config:
                config[f.name] = False
        return config

    @classmethod
    def download(cls, n_procs=1):
        """Download the dataset to disk"""
        raise NotImplementedError()

    @classmethod
    def get_default_name(cls, n_to_log=None):
        """Get the name to use for this class when saving to disk"""
        name = cls.__name__
        if name.endswith("Config"):
            name = name[:-len("Config")]
        return name

    @property
    def name(self):
        """Returns a short name for this configuration

        This will be used for logging or when saving result files
        """
        return self._name

    def build(self, split: str) -> 'Dataset':
        """Build the dataset"""
        raise NotImplementedError()

    def get_default_evaluator(self, n_to_log=None):
        """Return the default evaluator for this dataset"""
        raise NotImplementedError(f"{self.__class__} does not implement a default evaluator")


ReturnType = TypeVar("ReturnType")


class IndexableContainer(Generic[ReturnType]):
    def __getitem__(self, key: int) -> ReturnType:
        ...


class ListDatasetConfig(BaseDatasetConfig, in_union=False):
    """Convenience class for data that is loaded as an indexable container"""
    def build_data(self, split: str) -> IndexableContainer:
        """Build the list of examples"""
        raise NotImplementedError()

    def format_example(self, example, rng, split) -> Dict[str, Any]:
        """Format an example from the list"""
        return example

    def build(self, split: str) -> 'FormattedData':
        return FormattedData(self.build_data(split), split, self)


class HfDatasetConfig(BaseDatasetConfig, in_union=False):
    """Convenience class for data the is loaded from a HF dataset"""
    PATH: ClassVar[str]
    keep_in_memory: bool = dataclasses.field(default=False, repr=False)
    trust_remote_code: bool = dataclasses.field(default=False, repr=False)

    @classmethod
    def download(cls, n_procs=None):
        datasets.load_dataset_builder(cls.PATH).download_and_prepare()

    def build(self, split: str) -> 'FormattedData':
        hf_dataset = datasets.load_dataset(
            self.PATH,
            split=split,
            keep_in_memory=self.keep_in_memory,
            trust_remote_code=self.trust_remote_code,
        )
        return FormattedData(self.prepare_dataset(hf_dataset, split), split, self)

    def prepare_dataset(self, hf_dataset, split: str) -> 'IndexableContainer':
        """Preprocess the HF dataset"""
        return hf_dataset

    def format_example(self, example, rng, split) -> Dict[str, Any]:
        """Format an example from the hf data"""
        return example


@dataclasses.dataclass
class FormattedData(Dataset):
    """Container class with an indexable set of data and a formatter"""
    data: IndexableContainer = dataclasses.field(repr=False)
    split: str
    cfg: Union[HfDatasetConfig, ListDatasetConfig]

    def __len__(self):
        return len(self.data)

    def get(self, item, rng):
        return self.cfg.format_example(self.data[item], rng, self.split)


class FlattenableHfDatasetConfig(BaseDatasetConfig, in_union=False):
    """Convenience class for HF data that might need to be flattened

    This class uses a hierarchical index instead of manually flattening the dataset so that, for
    memory-mapped data, the data does not have to be all read into RAM
    """
    keep_in_memory: bool = dataclasses.field(default=False, repr=False)
    trust_remote_code: bool = dataclasses.field(default=False, repr=False)

    def build_data(self, split) -> Tuple[IndexableContainer, IndexableContainer[Tuple[int, Any]]]:
        raise NotImplementedError()

    def format_example(self, example, rng, split, sub_ix=None) -> Dict[str, Any]:
        return example

    def build(self, split: str) -> 'SubIndexedData':
        data, subindex = self.build_data(split)
        if subindex is None:
            return FormattedData(data, split, self)
        else:
            return SubIndexedData(data, subindex, split, self)


@dataclasses.dataclass
class SubIndexedData(Dataset):
    """Container class with indexable data, an optional subindex, and a formatter"""
    data: IndexableContainer = dataclasses.field(repr=False)
    subindex: IndexableContainer = dataclasses.field(repr=False)
    split: str
    cfg: FlattenableHfDatasetConfig

    def __len__(self):
        return len(self.subindex)

    def get(self, item, rng):
        item, sub_ix = self.subindex[item]
        return self.cfg.format_example(self.data[item], rng, self.split, sub_ix)

