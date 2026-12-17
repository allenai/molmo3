from __future__ import annotations

import dataclasses
import itertools
import logging
import time
from copy import copy, deepcopy
from typing import Optional, List, Tuple

import numpy as np
import omegaconf
from omegaconf import DictConfig
from torch.utils.data import DataLoader, DistributedSampler, IterableDataset, Sampler

from olmo.config import BaseConfig, REGISTRY
from olmo.data.dataset import DeterministicDataset, Dataset, BaseDatasetConfig
from olmo.data.dynamic_packer import PackingConfig
from olmo.data.iterable_dataset_mixture import IterableDatasetMixture
from olmo.io import add_cached_path_clients
from olmo.models.molmo.molmo import MolmoConfig
from olmo.preprocessing.preprocessor_utils import DYNAMIC_CROP_KEYS, TOKEN_POOLING_KEYS, \
    TensorSpec, VariablePaddingSpec
from olmo.preprocessing.text_preprocessor import MessageWeight
from olmo.torch_util import get_global_rank, get_world_size

log = logging.getLogger(__name__)


def _init_fn(worker_id):
    add_cached_path_clients()


class _SkipSampler(Sampler):
    """`sampler` minus its first `n_skip` indices"""

    def __init__(self, sampler, n_skip: int):
        self.sampler = sampler
        self.n_skip = n_skip

    def __iter__(self):
        return itertools.islice(iter(self.sampler), self.n_skip, None)

    def __len__(self):
        return max(len(self.sampler) - self.n_skip, 0)


def skip_eval_batches(loader: DataLoader, n_batches: int):
    """Make `loader` start at this rank's batch `n_batches`, so the skipped examples are never
    loaded or preprocessed. For the sampler-driven eval loaders of `build_eval_dataloader`."""
    if n_batches <= 0:
        return
    if isinstance(loader.dataset, IterableDataset) or loader.batch_sampler is None:
        raise ValueError("Can only skip batches of a sampler-driven (map-style) eval loader")
    batch_sampler = loader.batch_sampler
    batch_sampler.sampler = _SkipSampler(batch_sampler.sampler, n_batches * batch_sampler.batch_size)


class MultiViewResizePreprocessor:
    """Use `resized` for multi-image examples and `preprocessor` for everything else"""

    def __init__(self, preprocessor, resized):
        self.preprocessor = preprocessor
        self.resized = resized

    def get_output_shapes(self):
        return self.preprocessor.get_output_shapes()

    def __call__(self, example, rng, **kwargs):
        images = example.get("image")
        multi_image = isinstance(images, (list, tuple)) and len(images) > 1
        return (self.resized if multi_image else self.preprocessor)(example, rng, **kwargs)


class SubMixture(BaseConfig):
    rate: float
    datasets: List[DatasetWithArgs]
    name: Optional[str] = None  # Name, used only for logging


class DatasetWithArgs(BaseConfig):
    dataset: BaseDatasetConfig
    """Data source to use"""

    sampling_rate: Optional[float] = None
    """Flat sampling rate, will be normalized"""

    root_size_factor: Optional[float] = None
    """How to calculate the sampling rate based on the dataset size"""

    size_weighted: Optional[float] = 0
    """How to calculate the sampling rate based on the dataset size; None means off, like 0"""

    message_weight: Optional[MessageWeight] = None
    """Weighting for examples in this dataset"""

    override_p_high_res: Optional[float] = None
    """Override p_high_res in the preprocessor for this dataset"""

    multiview_resize: bool = False
    """Resize each view of multi-image examples to one crop, up to the dataset's `max_images`"""

    override_max_crops: Optional[int] = None
    """Override the image preprocessor's `max_crops` for this dataset (training only)"""

    override_high_res_max_crops: Optional[int] = None
    """Override the image preprocessor's `high_res_max_crops` for this dataset (training only); the
    high-res choice is then drawn once per example, so all of its images share one crop budget"""

    override_max_images: Optional[int] = None
    """Override the data formatter's `max_images` for this dataset (training only)"""


class DataLoaderConfig(BaseConfig):
    """Configuration for a torch `DataLoader`"""

    dataset: Optional[BaseDatasetConfig] = None
    """Dataset to trian on"""

    mixture: Optional[List[DatasetWithArgs]] = None
    """Mixture of dataset to train on"""

    multi_level_mixture: Optional[List[SubMixture]] = None
    """mixture-of-mixtures of datasets to train"""

    split: str = omegaconf.MISSING
    """Dataset split to load"""

    seed: int = omegaconf.MISSING
    """Dataset seed for shuffling and augmentation"""

    legacy_rng: bool = True
    """Use legacy RandomState instead of `Generator` for randomness"""

    pad: Optional[str] = "to_max"
    """How to pad in the collator"""

    sequence_length: Optional[int] = None
    """Max sequence length to truncate examples to in the Collator"""

    max_text_seq_len: Optional[int] = None
    """Max sequence length excluding MM tokens
    
    If set, the sequence_length is computed as `max_text_seq_len` + the max length of the MM tokens
    """

    max_images: Optional[int] = None
    """Crop budget for a packed row. Multi-crop only: there `images` is [n_crops, ...]."""

    max_patches: Optional[int] = None
    """Patch budget for a packed row, the `crop_mode="dynamic"` counterpart of `max_images`:
    there `images` is [n_patches, ...], with no crop axis."""

    shuffle: Optional[bool] = True
    """Should the data be shuffled"""

    start_index: int = 0
    """Example index to start at"""

    packing: Optional[PackingConfig] = None

    enable_variable_sized_token_pooling: bool = True

    override_max_crops: Optional[int] = None

    override_max_images: Optional[int] = None
    """Eval only: override the data formatter's `max_images`, for data whose examples carry more
    images than the model's default"""

    # DataLoader args
    num_workers: int = 0
    drop_last: bool = False
    pin_memory: bool = True
    prefetch_factor: Optional[int] = None
    persistent_workers: bool = False
    timeout: int = 0

    prefetch_threads: int = 0
    """Number of threads to use within each worker"""

    prefetch_out_of_order: bool = False
    """Yield prefetched examples as soon as they are ready instead of in order

    Avoids stalling on one slow example, but makes the data order non-deterministic. Requires
    packing, resuming is still exact since the in-flight examples are checkpointed.
    """

    @staticmethod
    def _convert_dataset_str(dataset):
        if not isinstance(dataset, str):
            return dataset
        from olmo.data.get_dataset import get_dataset_config_by_name
        cfg = get_dataset_config_by_name(dataset)
        logging.info(f"Converting {dataset} to {cfg} through get_dataset_config_by_name")
        return cfg

    def __post_init__(self):
        assert self.max_images is None or self.max_patches is None, \
            "max_images and max_patches bound the same axis in different units; set at most one"
        # For old scripts that build this config with a string
        self.dataset = self._convert_dataset_str(self.dataset)
        if self.mixture:
            for item in self.mixture:
                item.dataset = self._convert_dataset_str(item.dataset)
        if self.multi_level_mixture:
            for mix in self.multi_level_mixture:
                for item in mix.datasets:
                    item.dataset = self._convert_dataset_str(item.dataset)

    @classmethod
    def update_legacy_settings(cls, config: DictConfig) -> DictConfig:
        assert config.pop("spatial_representation", "images") == "images", "spatial_representation is no longer supported"
        config.pop("benchmark_max_frames", None)
        if "multi_level_mixture" not in config and "kwargs_mixture" in config:
            config["multi_level_mixture"] = config.pop("kwargs_mixture")
        legs = [config] + list(config.get("mixture") or [])
        for mix in config.get("multi_level_mixture") or []:
            legs += list(mix.get("datasets") or [])
        for leg in legs:
            dataset = leg.get("dataset")
            if isinstance(dataset, DictConfig) and dataset.get("_name") in REGISTRY:
                leg["dataset"] = REGISTRY[dataset["_name"]].update_legacy_settings(dataset)
        return config

    def build_eval_dataloader(
        self,
        model_config: MolmoConfig,
        batch_size: int,
        for_inference: bool,
        include_metadata: bool = None,
        pad_batches: bool = False,
        max_steps_for_padding=None,
        include_image=False,
    ) -> DataLoader:
        log.info(f"Loading eval dataset: {self.dataset} split={self.split}")
        if include_metadata is None:
            include_metadata = for_inference

        if self.pad:
            if not (self.max_text_seq_len or self.sequence_length):
                raise ValueError("Cannot pad without a sequence length set")

        preprocessor = model_config.build_preprocessor(
            for_inference=for_inference,
            is_training=False,
            text_seq_len=self.max_text_seq_len,
            max_seq_len=self.sequence_length,
            include_image=include_image
        )
        if self.override_max_crops:
            if hasattr(preprocessor, "preprocessor"):
                img_preprocessor = preprocessor.preprocessor.image_preprocessor
            else:
                img_preprocessor = preprocessor.image_preprocessor
            img_preprocessor.max_crops = self.override_max_crops
        if self.override_max_images:
            inner = getattr(preprocessor, "preprocessor", preprocessor)
            # a copy: the formatter is shared with the model config
            inner.formatter = dataclasses.replace(inner.formatter, max_images=self.override_max_images)
            inner.max_images = self.override_max_images

        dataset = self.dataset.build(self.split)
        n_pad = 0
        dp_world_size = get_world_size()

        if pad_batches and not self.drop_last:
            global_batch_size = batch_size * dp_world_size
            n_steps = (len(dataset) + global_batch_size - 1) // global_batch_size
            if max_steps_for_padding:
                n_steps = min(n_steps, max_steps_for_padding)
            if n_steps*global_batch_size > len(dataset):
                # Pad the dataset so that it can produce enough batches of `global_batch_size` size
                # to cover the entire dataset without dropping any examples
                # We need this if evaluating FSDP models since they will need all devices to get
                # exactly the same number of batches
                n_pad = (n_steps*global_batch_size) - len(dataset)

        dataset = DeterministicDataset(
            dataset=dataset,
            seed=self.seed,
            preprocessor=preprocessor,
            n_pad=n_pad,
            legacy_rng=self.legacy_rng,
            # The packing branch below hands this same budget to `IterableDatasetMixture`, which
            # keeps its own window of examples in flight; spending it in both places would give
            # one worker `prefetch_threads` squared.
            prefetch_threads=0 if self.packing is not None else self.prefetch_threads,
        )
        output_shapes = preprocessor.get_output_shapes()
        if self.pad:
            output_shape_str = ", ".join(f"{k}={v.shape}" for k, v in output_shapes.items())
            log.info(f"Building eval dataset with output shapes: {output_shape_str}")
        collator = model_config.build_collator(
            output_shapes, self.pad, include_metadata=include_metadata)

        if self.packing is not None:
            dataset = IterableDatasetMixture(
                start_index=self.start_index,
                datasets=[dataset],
                mixture_rates=[1.0],
                seed=self.seed,
                shuffle=self.shuffle,
                packer=self.packing,
                global_batch_size=None,
                track_packing_state=self.packing is not None and self.packing.track_packing_state,
                prefetch_threads=self.prefetch_threads,
                prefetch_out_of_order=self.prefetch_out_of_order,
            )
            sampler = None
        else:
            sampler = DistributedSampler(
                dataset,
                drop_last=self.drop_last,
                shuffle=self.shuffle,
                num_replicas=dp_world_size,
                rank=get_global_rank(),
                seed=self.seed,
            )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            collate_fn=collator,
            num_workers=self.num_workers,
            worker_init_fn=_init_fn,
            sampler=sampler,
            pin_memory=self.pin_memory,
            prefetch_factor=None if self.num_workers == 0 else self.prefetch_factor,
            persistent_workers=False if self.num_workers == 0 else self.persistent_workers,
            timeout=self.timeout,
        )
        return loader

    def _kwargs_mixture(self) -> List[SubMixture]:
        if self.multi_level_mixture:
            return self.multi_level_mixture
        if self.mixture:
            return [SubMixture(rate=1, datasets=self.mixture)]
        if self.dataset:
            return [SubMixture(rate=1, datasets=[DatasetWithArgs(dataset=self.dataset)])]
        raise NotImplementedError(f"Must provide a dataset, mixture, or multi_level_mixture")

    def _multiview_resize_preprocessor(self, model_config):
        """The resize-per-view preprocessor for `multiview_resize` legs, or None without any."""
        legs = [t for g in self._kwargs_mixture() for t in g.datasets if t.multiview_resize]
        if not legs:
            return None
        cfg = deepcopy(model_config)
        cfg.mm_preprocessor.image.crop_mode = "resize"
        n_views = max(getattr(t.dataset, "max_images", None) or 0 for t in legs)
        if n_views:
            cfg.data_formatter.max_images = n_views
            cfg.mm_preprocessor.image.max_images = n_views
        return cfg.build_preprocessor(for_inference=False, is_training=True,
                                      text_seq_len=self.max_text_seq_len, max_seq_len=self.sequence_length)

    def _build_mixture(self, preprocessor, resized_preprocessor=None):
        kwargs_mixture = self._kwargs_mixture()

        mixture: List[Tuple[Dataset, float, BaseDatasetConfig]] = []
        total_rate = {}
        for group in kwargs_mixture:
            group_datasets = []
            for task in group.datasets:
                t0 = time.perf_counter()
                log.info(f"Loading train dataset {task.dataset} {self.split}")
                dataset = task.dataset.build(self.split)
                delta = time.perf_counter() - t0
                if delta > 1:
                    log.info(f"Dataset {task.dataset} {self.split} took {delta:0.1f} seconds")
                if task.size_weighted:
                    size = len(dataset) * task.size_weighted                    
                elif task.root_size_factor == 0:
                    size = 1
                elif task.root_size_factor is None:
                    size = np.sqrt(len(dataset))
                elif task.root_size_factor < 1:
                    size = np.sqrt(len(dataset) * task.root_size_factor)
                else:
                    size = np.sqrt(task.root_size_factor)
                if task.sampling_rate is not None:
                    size = size * task.sampling_rate
                group_datasets.append((dataset, size, task))
            total_rate = sum(x[1] for x in group_datasets)
            mixture += [(ds, r/total_rate*group.rate, task)
                        for (ds, r, task) in group_datasets]

        total_rate = sum(x[1] for x in mixture)
        mixture = sorted(mixture, key=lambda x: str(x[2].asdict()))
        rates = [rate/total_rate for (_, rate, _) in mixture]
        datasets = []
        for dataset, _, task in mixture:
            if task is not None:
                task_preprocessor = deepcopy(preprocessor)
                inner = getattr(task_preprocessor, "preprocessor", task_preprocessor)
                if task.override_p_high_res:
                    inner.image_preprocessor.p_high_res = task.override_p_high_res
                if task.override_max_crops is not None:
                    inner.image_preprocessor.max_crops = task.override_max_crops
                if task.override_high_res_max_crops is not None:
                    inner.image_preprocessor.high_res_max_crops = task.override_high_res_max_crops
                    inner.image_preprocessor.high_res_per_example = True
                if task.override_max_images is not None:
                    inner.formatter.max_images = task.override_max_images
                if task.multiview_resize:
                    task_preprocessor = MultiViewResizePreprocessor(
                        task_preprocessor, deepcopy(resized_preprocessor))
                datasets.append(DeterministicDataset(
                    dataset, task_preprocessor, self.seed, weighting=task.message_weight, legacy_rng=self.legacy_rng))
            else:
                datasets.append(DeterministicDataset(dataset, preprocessor, self.seed, legacy_rng=self.legacy_rng))
        log.info("Sampling rates:")
        for ix in np.argsort(rates)[::-1]:
            log.info(f"{100*rates[ix]:0.2f} (n={len(datasets[ix])}): {mixture[ix][2].dataset}")
        return datasets, rates

    def build_train_dataloader(
        self,
        model_config: MolmoConfig,
        global_batch_size: int,
    ) -> DataLoader:
        if self.pad:
            if not (self.max_text_seq_len or self.sequence_length):
                raise ValueError("Cannot pad without a sequence length set")
        preprocessor = model_config.build_preprocessor(
            for_inference=False, is_training=True,
            text_seq_len=self.max_text_seq_len, max_seq_len=self.sequence_length)
        resized = self._multiview_resize_preprocessor(model_config)
        datasets, rates = self._build_mixture(preprocessor, resized)
        output_shapes = preprocessor.get_output_shapes()
        if resized is not None:
            resized_shapes = copy(resized)
            resized_shapes.max_sequence_len = None
            for key, spec in resized_shapes.get_output_shapes().items():
                if key in output_shapes and key != "tokens" and not isinstance(spec, VariablePaddingSpec):
                    output_shapes[key] = TensorSpec.max(output_shapes[key], spec)
        # `images` is [n_crops, n_patches, dim] for the multi-crop modes and [n_patches, dim] for
        # `dynamic`, so shape[0] counts crops in one and patches in the other; each budget applies
        # to its own layout.
        for name, budget, want_ndim in [
            ("max_images", self.max_images, 3), ("max_patches", self.max_patches, 2)]:
            if not budget:
                continue
            spec = output_shapes["images"]
            if len(spec.shape) != want_ndim:
                raise ValueError(
                    f"{name} needs {'multi-crop' if want_ndim == 3 else 'crop_mode=dynamic'} images, "
                    f"but this model's `images` is {len(spec.shape)}-D; use "
                    f"{'max_patches' if want_ndim == 3 else 'max_images'} instead")
            if budget < spec.shape[0]:
                raise ValueError(f"{name} set to {budget}, but model requires {spec.shape[0]}")
            spec.shape[0] = budget
            depth_spec = output_shapes.get("depth_patches")
            if depth_spec is not None:
                output_shapes["depth_patches"] = TensorSpec(
                    (budget,) + tuple(depth_spec.shape[1:]), depth_spec.dtype)
            if name == "max_images":
                for key in ("image_masks", "patch_pos_ids"):
                    associated_spec = output_shapes.get(key)
                    if associated_spec is not None:
                        associated_spec.shape[0] = budget

        if self.enable_variable_sized_token_pooling:
            # Tell the collator these keys can have a variable shape after padding
            # This save memory at the cost of making the connector inputs non-static
            for k in TOKEN_POOLING_KEYS:
                spec = output_shapes.get(k)
                if spec is not None:
                    output_shapes[k] = VariablePaddingSpec([1]*len(spec.shape), spec.dtype)
            if (hasattr(model_config, "vision_backbone") and
                model_config.vision_backbone and not
                model_config.vision_backbone.pooling_attention_mask):
                log.warning("Variable token pooling should be used with models with "
                            "pooling_attention_mask=True to avoid unexpected test-time behavior")

        if self.packing:
            assert self.enable_variable_sized_token_pooling
            max_text_len = output_shapes["tokens"].shape[0]
            max_image_len = output_shapes["images"].shape[0]
            # 3-D `images` is the multi-crop layout, so `shape[0]` counts crops -- a handful, which
            # the knapsack can budget one crop at a time. `crop_mode="dynamic"` drops the crop axis,
            # so `shape[0]` counts *patches*, and `len(example["images"])` follows the same units.
            # Patches are the right budget, but there are thousands of them, and the DP table is
            # `(buffer, max_text/text_factor, max_image/image_factor)` -- so it has to be quantized.
            dynamic_images = len(output_shapes["images"].shape) == 2
            if not dynamic_images:
                image_factor = 1
            elif max_image_len < 10000:
                image_factor = 128
            elif max_image_len < 30000:
                image_factor = 256
            else:
                image_factor = 512
            if dynamic_images:
                # A packed row holds several images, so these per-image keys outgrow the
                # per-example spec and have to be padded to the batch max instead
                for k in DYNAMIC_CROP_KEYS:
                    spec = output_shapes.get(k)
                    if spec is not None:
                        output_shapes[k] = VariablePaddingSpec([1]*len(spec.shape), spec.dtype)
            log.info(
                f"Packing with text={max_text_len}, images={max_image_len} "
                f"({'patches' if dynamic_images else 'crops'}, granularity={image_factor})")
            packer = self.packing.bulid(
                max_text_len, max_image_len, model_config.build_packer(), image_factor)
        else:
            packer = None

        output_shape_str = ", ".join(f"{k}={v.shape}" for k, v in output_shapes.items())
        log.info(f"Building train dataset with output shapes: {output_shape_str}")
        collator = model_config.build_collator(output_shapes, self.pad, include_metadata=False)

        dataset = IterableDatasetMixture(
            start_index=self.start_index,
            datasets=datasets,
            mixture_rates=rates,
            legacy_rng=self.legacy_rng,
            seed=self.seed,
            shuffle=self.shuffle,
            packer=packer,
            track_packing_state=self.packing is not None and self.packing.track_packing_state,
            global_batch_size=global_batch_size,
            prefetch_threads=self.prefetch_threads,
            prefetch_out_of_order=self.prefetch_out_of_order,
        )

        rank = get_global_rank()
        world_size = get_world_size()
        assert global_batch_size % world_size == 0, \
            f"Global batch size {global_batch_size} not divisible by world size {world_size}"
        device_batch_size = global_batch_size // world_size

        return DataLoader(
            dataset,
            batch_size=device_batch_size,
            drop_last=self.drop_last,
            collate_fn=collator,
            worker_init_fn=_init_fn,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            prefetch_factor=None if self.num_workers == 0 else self.prefetch_factor,
            persistent_workers=self.persistent_workers,
            timeout=self.timeout,
        )

