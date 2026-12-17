"""
From https://github.com/allenai/OLMo-core/blob/main/src/olmo_core/distributed/checkpoint/__init__.py

A high-level distributed checkpointing module with a unified API for saving and
loading both local and remote checkpoints.

Features
--------

- Save with one distributed topology, seamlessly load with a different one. For example,
  with FSDP/FSDP2 you can save/load checkpoints with different world sizes or sharding strategies.
- Save/load directly to/from a remote object store like S3 or GCS. When loading from a remote object
  store each rank only downloads the fraction of the data it needs for its local
  (potentially sharded) tensors.

Overview
--------

Use :func:`save_model_and_optim_state()` to write a checkpoint with your model and optimizer's state,
then use :func:`load_model_and_optim_state()` to load the checkpoint in-place.

API Reference
-------------
"""

from __future__ import annotations

import logging
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dist_cp
import torch.distributed.checkpoint.state_dict as dist_cp_sd
import torch.nn as nn
from torch.distributed.checkpoint.default_planner import DefaultSavePlanner

from olmo.io import PathOrStr, normalize_path, clear_directory, dir_is_empty, is_url
from olmo.torch_util import barrier, get_fs_local_rank, gc_cuda
from olmo.train.remote_filesystem import RemoteFileSystemWriter, RemoteFileSystemReader
from olmo.util import wait_for

log = logging.getLogger(__name__)


@torch.no_grad()
def save_model_and_optim_state(
    dir: PathOrStr,
    model: nn.Module,
    optim: Optional[torch.optim.Optimizer] = None,
    *,
    process_group: Optional[dist.ProcessGroup] = None,
    save_overwrite: bool = False,
    thread_count: Optional[int] = None,
    throttle_uploads: bool = False,
) -> None:
    """
    Save model and optimizer state dictionaries. The model state can be a sharded model, in which
    case this method will correctly handle the optimizer state to ensure it can be loaded again with
    a different distributed topology through :func:`load_model_and_optim_state()`.

    .. seealso::
        - :func:`load_model_and_optim_state()`
        - :func:`async_save_model_and_optim_state()`

    .. tip::
        With :class:`~torch.distributed.fsdp.FullyShardedDataParallel` models it's not necessary
        to set the state dict type before calling this (or :func:`load_model_and_optim_state()`) via
        :meth:`~torch.distributed.fsdp.FullyShardedDataParallel.state_dict_type()` or other methods.
        This function handles that internally.

    :param dir: Path/URL to save to.
    :param model: The model to save state from.
    :param optim: The optimizer to save state from.
    :param process_group: The process group to use for distributed collectives.
    :param save_overwrite: Overwrite existing files.
    :param thread_count: Set this to override the number of threads used while writing data.
    :param throttle_uploads: If this is set to ``True`` and ``dir`` is a URL then only one
        rank from each node will upload data at a time.

    :raises FileExistsError: If the checkpoint dir exists and is non-empty unless ``save_overwrite=True``.
    """
    dir = _prepare_env_for_save(dir, process_group=process_group, save_overwrite=save_overwrite)
    state_dict = _prepare_state_dict(model, optim=optim, process_group=process_group)
    planner = DefaultSavePlanner(dedup_save_to_lowest_rank=True)
    dist_cp.state_dict_saver.save(
        state_dict,
        storage_writer=RemoteFileSystemWriter(
            dir,
            thread_count=thread_count,
            process_group=process_group,
            throttle_uploads=throttle_uploads,
        ),
        process_group=process_group,
        planner=planner,
    )


@torch.no_grad()
def async_save_model_and_optim_state(
    dir: PathOrStr,
    model: nn.Module,
    optim: Optional[torch.optim.Optimizer] = None,
    *,
    process_group: Optional[dist.ProcessGroup] = None,
    save_overwrite: bool = False,
    thread_count: Optional[int] = None,
    throttle_uploads: bool = False,
) -> Future[None]:
    """
    An async version of :func:`save_model_and_optim_state()`.

    This code first de-stages the state dict on the CPU, then writes it in a separate thread.
    """
    dir = _prepare_env_for_save(dir, process_group=process_group, save_overwrite=save_overwrite)
    state_dict = _prepare_state_dict(model, optim=optim, process_group=process_group)
    planner = DefaultSavePlanner(dedup_save_to_lowest_rank=True)
    return dist_cp.state_dict_saver.async_save(
        state_dict,
        storage_writer=RemoteFileSystemWriter(
            dir,
            thread_count=thread_count,
            process_group=process_group,
            throttle_uploads=throttle_uploads,
        ),
        process_group=process_group,
        planner=planner,
    )


@torch.no_grad()
def load_model_and_optim_state(
    dir: PathOrStr,
    model: nn.Module,
    optim: Optional[torch.optim.Optimizer] = None,
    *,
    process_group: Optional[dist.ProcessGroup] = None,
    key_mapping: Optional[Dict[str, str]] = None,
    pre_download: bool = False,
    work_dir: Optional[PathOrStr] = None,
    thread_count: Optional[int] = None,
    allow_missing_keys: bool = False,
    allow_shape_mismatch: bool = False,
    skip_keys: Optional[List[str]] = None,
):
    """
    Load model and optimizer state in-place from a checkpoint saved via :func:`save_model_and_optim_state()`.
    This method is agnostic to the distributed topology in that it can load checkpoints saved with a different
    distributed topology (e.g. FSDP/FSDP2, DDP).

    .. seealso::
        - :func:`save_model_and_optim_state()`

    .. tip::
        With :class:`~torch.distributed.fsdp.FullyShardedDataParallel` models it's not necessary
        to set the state dict type before calling this (or :func:`save_model_and_optim_state()`) via
        :meth:`~torch.distributed.fsdp.FullyShardedDataParallel.state_dict_type()` or other methods.
        This function handles that internally.

    .. warning::
        Due to the way :mod:`torch.distributed.checkpoint` works, if you have keys in the checkpoint
        dict that are not present in the current state of the model or optimizer, those keys won't
        be loaded.

        For example, if you added a custom field to one of your optimizer's param groups
        before saving the checkpoint, but don't have that field in the param group of the optimizer
        you're loading into, it won't be added.

        This can cause unexpected behavior if you're not careful. In this case the best thing to do
        is to ensure all keys are in present param groups when you initialize the optimizer, before saving
        or loading a checkpoint.

    :param dir: Path/URL to the checkpoint saved via :func:`save_model_and_optim_state()`.
    :param model: The model to load the state into.
    :param optim: The optimizer to load the state into.
    :param process_group: The process group to use for distributed collectives.
    :param key_mapping: Can be used to load a checkpoint where certain parameter have different names.
        This dictionary should map current keys to keys in the checkpoint to be loaded.
    :param pre_download: Download and cache relevant remote checkpoint files before trying to read from them.
    :param work_dir: A working directory for caching files/directories.
    :param thread_count: Set the number of threads used for certain operations.
    """
    dir = normalize_path(dir)
    state_dict = _prepare_state_dict(model, optim, process_group=process_group)
    reader = RemoteFileSystemReader(
        dir, thread_count=thread_count, pre_download=pre_download, work_dir=work_dir
    )
    metadata = reader.read_metadata()

    model_key_list = list(state_dict['model'].keys())
    frame_selection_needs_init = False
    subpatch_pos_needs_init = False
    for model_key in model_key_list:
        if f"model.{model_key}" not in metadata.state_dict_metadata:
            if "frame_selection_scorer" in model_key or "frame_selection_score_scaler" in model_key:
                frame_selection_needs_init=True
            if "subpatch_pos_embed" in model_key:
                subpatch_pos_needs_init = True

    if frame_selection_needs_init:
        if model.frame_selection_scorer is not None:
            model.frame_selection_scorer.reset_parameters()
        if model.frame_selection_score_scaler is not None:
            model.frame_selection_score_scaler.reset_parameters()
        state_dict = _prepare_state_dict(model, optim, process_group=process_group)

    if subpatch_pos_needs_init:
        embed = getattr(model, "subpatch_pos_embed", None)
        if embed is not None:
            torch.nn.init.zeros_(embed.proj.weight)
            torch.nn.init.zeros_(embed.proj.bias)
        state_dict = _prepare_state_dict(model, optim, process_group=process_group)

    if key_mapping is None:
        key_mapping = model.get_legacy_key_mapping()
    if key_mapping is not None:
        for current_key, original_key in key_mapping.items():
            if f"model.{original_key}" not in metadata.state_dict_metadata:
                continue

            log.info(f"Mapping current param '{current_key}' to '{original_key}' in checkpoint")
            state_dict["model"][original_key] = state_dict["model"].pop(current_key)

            if optim is None:
                continue

            state_dict["optim"]["state"][original_key] = state_dict["optim"]["state"].pop(
                current_key
            )
            for group in state_dict["optim"]["param_groups"]:
                if current_key in group["params"]:
                    idx = group["params"].index(current_key)
                    group["params"][idx] = original_key
                    break

    model_key_list = list(state_dict['model'].keys())

    skipped_modules = {}
    for model_key in model_key_list:
        saved_meta = metadata.state_dict_metadata.get(f"model.{model_key}")
        if saved_meta is None:
            # Key is absent from the checkpoint (e.g. a head added by a newer
            # model class); keep the freshly-initialized value.
            if allow_missing_keys or "subpatch_pos_embed" in model_key:
                skipped_modules[model_key] = state_dict['model'].pop(model_key)
            continue
        if not allow_shape_mismatch:
            # NOT `allow_missing_keys`: a wrong-shaped key is usually a config error, so torch
            # should keep raising for it unless a caller opts in.
            continue
        saved_size = getattr(saved_meta, "size", None)
        if saved_size is not None:
            current_shape = tuple(state_dict['model'][model_key].shape)
            if tuple(saved_size) != current_shape:
                # Key exists but with an incompatible shape (e.g. a head
                # redefined by a different model class); keep the
                # freshly-initialized value instead of erroring.
                log.warning(
                    f"Shape mismatch for '{model_key}': checkpoint "
                    f"{tuple(saved_size)} vs model {current_shape}; "
                    f"using initialized value"
                )
                skipped_modules[model_key] = state_dict['model'].pop(model_key)

    if skip_keys is not None:
        for key in skip_keys:
            skipped_modules[key] = state_dict["model"].pop(key)

    dist_cp.load(
        state_dict,
        checkpoint_id=dir,
        storage_reader=reader,
        process_group=process_group,
    )

    for key in list(skipped_modules):
        log.info(f"Using initialized value for '{key}' (skipped during load)")
        state_dict['model'][key] = skipped_modules.pop(key)

    if key_mapping is not None:
        for current_key, original_key in key_mapping.items():
            if f"model.{original_key}" not in metadata.state_dict_metadata:
                continue

            state_dict["model"][current_key] = state_dict["model"].pop(original_key)

            if optim is None:
                continue

            state_dict["optim"]["state"][current_key] = state_dict["optim"]["state"].pop(
                original_key
            )
            for group in state_dict["optim"]["param_groups"]:
                if original_key in group["params"]:
                    idx = group["params"].index(original_key)
                    group["params"][idx] = current_key
                    break

    dist_cp_sd.set_model_state_dict(
        model, state_dict["model"], options=dist_cp_sd.StateDictOptions(strict=True)
    )
    gc_cuda()

    if optim is not None:
        dist_cp_sd.set_optimizer_state_dict(
            model, optim, state_dict["optim"], options=dist_cp_sd.StateDictOptions(strict=True)
        )
        gc_cuda()


def _prepare_env_for_save(
    dir: PathOrStr,
    process_group: Optional[dist.ProcessGroup] = None,
    save_overwrite: bool = False,
) -> str:
    dir = normalize_path(dir)

    # Prepare checkpoint folder.
    if save_overwrite:
        if get_fs_local_rank() == 0:
            clear_directory(dir)
    elif not dir_is_empty(dir):
        raise FileExistsError(dir)

    barrier()

    if not is_url(dir):
        if get_fs_local_rank() == 0:
            Path(dir).mkdir(exist_ok=True, parents=True)
        # Ensure the dir exists for all ranks before continuing. This might take a second if we're
        # saving to an NFS drive or something like that.
        wait_for(Path(dir).exists, description=f"Waiting on '{dir}' to be created...")
        barrier()

    return dir


def _prepare_state_dict(
    model: nn.Module,
    optim: Optional[torch.optim.Optimizer] = None,
    process_group: Optional[dist.ProcessGroup] = None,
) -> Dict[str, Any]:
    del process_group  # I feel like these torch functions should take a process group argument.
    sd_options = dist_cp_sd.StateDictOptions(full_state_dict=False, cpu_offload=False)
    state_dict: Dict[str, Any] = {
        "model": dist_cp_sd.get_model_state_dict(model, options=sd_options)
    }
    if optim is not None:
        state_dict["optim"] = dist_cp_sd.get_optimizer_state_dict(model, optim, options=sd_options)

    return state_dict


def _set_key(state_dict: Dict[str, Any], key: str, value: Any):
    if "." not in key or all(["." in k for k in state_dict.keys()]):
        state_dict[key] = value
        return

    root, key = key.split(".", 1)
    if root not in state_dict:
        raise KeyError(root)

    return _set_key(state_dict[root], key, value=value)
