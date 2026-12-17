from __future__ import annotations
from torch.nn import functional as F
import gc
import logging
import os
from contextlib import contextmanager
from datetime import timedelta
from typing import Optional, TypeVar, List, MutableMapping, Any

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor
from torch.nn.attention.flex_attention import create_block_mask
from torch.nn.parallel import DistributedDataParallel

T = TypeVar("T")
OLMO_NUM_NODES_ENV_VAR = "NUM_NODES"


log = logging.getLogger(__name__)


def seed_all(seed: int):
    """Seed all rng objects."""
    import random

    import numpy as np

    if seed < 0 or seed > 2**32 - 1:
        raise ValueError(f"Seed {seed} is invalid. It must be on [0; 2^32 - 1]")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # torch.manual_seed may call manual_seed_all but calling it again here
    # to make sure it gets called at least once
    torch.cuda.manual_seed_all(seed)



def init_process_group() -> bool:
    dist.init_process_group(
        backend="nccl",
        timeout=timedelta(minutes=int(os.environ.get("NCCL_TIMEOUT_MINUTES", 10))),
        device_id=torch.device(f"cuda:{get_local_rank()}")
    )

    # The math backend is very slow, make sure we don't use it accidentally
    torch.backends.cuda.enable_math_sdp(False)

    log.info("Process group initialized, math SDP disabled")


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_node_rank() -> int:
    return int(os.environ.get("NODE_RANK") or (get_global_rank() - get_local_rank()) // get_local_world_size())


def get_world_size(group: Optional[dist.ProcessGroup] = None) -> int:
    """
    Get the world size of the given process group.

    .. warning::
        This will always return 1 if a distributed group has not been initialized.
    """
    if is_distributed():
        return dist.get_world_size(group)
    else:
        return 1


def get_local_world_size() -> int:
    return int(os.environ.get("LOCAL_WORLD_SIZE") or 1)


def get_global_rank() -> int:
    if is_distributed():
        return int(os.environ.get("RANK") or dist.get_rank())
    else:
        return 0

    
def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK") or 0)


def get_rank(group: Optional[dist.ProcessGroup] = None) -> int:
    """
    Get the rank within the process group.
    """
    if is_distributed():
        return dist.get_rank(group)
    else:
        return 0

def get_num_nodes() -> int:
    """
    Get the number of nodes in the default distributed process group.

    .. warning::
        This relies on either the 'NUM_NODES' or 'LOCAL_WORLD_SIZE' env var, but will always
        return 1 if a distributed process group has not been initialized.

    :returns: The number of nodes.
    """
    if not is_distributed():
        return 1
    elif OLMO_NUM_NODES_ENV_VAR in os.environ:
        return int(os.environ[OLMO_NUM_NODES_ENV_VAR])
    else:
        return get_world_size() // get_local_world_size()


def get_fs_local_rank() -> int:
    """Get the local rank per filesystem, meaning that, regardless of the number of nodes,
    if all ranks share the same filesystem then `get_fs_local_rank()` will be equivalent to `get_global_rank()`,
    but if nodes do not share the same filesystem then `get_fs_local_rank()` will be equivalent to `get_local_rank()`.
    """
    if os.environ.get("OLMO_SHARED_FS"):
        return int(os.environ.get("FS_LOCAL_RANK") or get_global_rank())
    else:
        return int(os.environ.get("FS_LOCAL_RANK") or get_local_rank())


def move_to_device(o: T, device: torch.device, non_blocking=False) -> T:
    if isinstance(o, torch.Tensor):
        if o.device == device:
            return o  # type: ignore[return-value]
        return o.to(device, non_blocking=non_blocking)  # type: ignore[return-value]
    elif isinstance(o, dict):
        return {k: move_to_device(v, device) for k, v in o.items()}  # type: ignore[return-value]
    elif isinstance(o, list):
        return [move_to_device(x, device) for x in o]  # type: ignore[return-value]
    elif isinstance(o, tuple):
        return tuple((move_to_device(x, device) for x in o))  # type: ignore[return-value]
    else:
        return o


def ensure_finite_(x: torch.Tensor, check_neg_inf: bool = True, check_pos_inf: bool = False):
    """
    Modify ``x`` in place to replace ``float("-inf")`` with the minimum value of the dtype when ``check_neg_inf``
    is ``True`` and to replace ``float("inf")`` with the maximum value of the dtype when ``check_pos_inf`` is ``True``.
    """
    if check_neg_inf:
        x.masked_fill_(x == float("-inf"), torch.finfo(x.dtype).min)
    if check_pos_inf:
        x.masked_fill_(x == float("inf"), torch.finfo(x.dtype).max)


def get_default_device() -> torch.device:
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def barrier() -> None:
    if is_distributed():
        dist.barrier()


@contextmanager
def main_process_first():
    """Run the body on the rank that owns the filesystem first, the other ranks after.

    For work that writes a file the other ranks can then read, like an HF datasets cache.
    """
    if get_fs_local_rank() != 0:
        barrier()
    try:
        yield
    finally:
        if get_fs_local_rank() == 0:
            barrier()


def host_telemetry(reduce: bool = True) -> dict:
    """Host-side health, MAX over ranks so rank 0 reports the worst node (`reduce=False` returns
    this host's own values without a collective, for use off the main thread). Memory: this cgroup's
    usage and limit (MB), /dev/shm in use, RSS of this process plus its dataloader workers. CPU:
    1-minute load average, the cgroup's CPU quota and cumulative throttled seconds, and the
    workers' cumulative CPU seconds plus how many sit in D state (blocked on I/O) or are running.
    I/O: milliseconds to read 1 MiB at a random offset of `$OLMO_IO_PROBE_FILE`, when set.
    Keys that could not be read anywhere are dropped."""
    import os
    import random
    import shutil
    import time

    keys = ("cgroup_used", "cgroup_limit", "shm_used", "worker_rss", "load_1m", "cpu_quota",
            "cpu_throttled_s", "worker_cpu_s", "workers_dstate", "workers_running", "io_probe_ms",
            "compact_stall", "thp_fault_fallback", "main_rss", "main_anon", "worker_anon")
    vals = dict.fromkeys(keys, -1.0)
    # Cumulative since boot, so read the growth between two lines, not the absolute value. These
    # separate the two candidate causes of a worker stalling inside a large numpy allocation:
    # `compact_stall` counts direct compaction (the caller waited for the kernel to assemble a huge
    # page) and `thp_fault_fallback` counts faults that gave up on one.
    try:
        wanted = {"compact_stall", "thp_fault_fallback"}
        for line in open("/proc/vmstat"):
            name, _, value = line.partition(" ")
            if name in wanted:
                vals[name] = float(value)
    except (OSError, ValueError):
        pass
    try:
        vals["cgroup_used"] = int(open("/sys/fs/cgroup/memory.current").read()) / 1e6
        lim = open("/sys/fs/cgroup/memory.max").read().strip()
        if lim != "max":
            vals["cgroup_limit"] = int(lim) / 1e6
    except (OSError, ValueError):
        pass
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            vals["cpu_quota"] = int(quota) / int(period)
        for line in open("/sys/fs/cgroup/cpu.stat"):
            if line.startswith("throttled_usec"):
                vals["cpu_throttled_s"] = int(line.split()[1]) / 1e6
    except (OSError, ValueError):
        pass
    try:
        vals["load_1m"] = os.getloadavg()[0]
        vals["shm_used"] = shutil.disk_usage("/dev/shm").used / 1e6
    except OSError:
        pass
    def _rss_anon(pid) -> int:
        """Anonymous RSS in bytes, so a real leak is told apart from mapped file pages."""
        try:
            for line in open(f"/proc/{pid}/status"):
                if line.startswith("RssAnon:"):
                    return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
        return 0

    try:
        import psutil
        me = psutil.Process()
        rss, cpu_s, dstate, running = me.memory_info().rss, 0.0, 0, 0
        # `worker_rss` covers the rank *and* its workers, so split it: the trainer and the loader
        # workers grow for different reasons and need different fixes.
        main_rss, anon = rss, _rss_anon(me.pid)
        main_anon = anon
        for child in me.children(recursive=True):
            try:
                rss += child.memory_info().rss
                anon += _rss_anon(child.pid)
                t = child.cpu_times()
                cpu_s += t.user + t.system
                status = child.status()
                dstate += status == psutil.STATUS_DISK_SLEEP
                running += status == psutil.STATUS_RUNNING
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        vals.update(worker_rss=rss / 1e6, worker_cpu_s=cpu_s, workers_dstate=dstate, workers_running=running,
                    main_rss=main_rss / 1e6, main_anon=main_anon / 1e6, worker_anon=anon / 1e6)
    except ImportError:
        pass
    probe = os.environ.get("OLMO_IO_PROBE_FILE")
    if probe:
        try:
            size = os.path.getsize(probe)
            offset = random.randrange(max(1, size // 2**20)) * 2**20
            t0 = time.monotonic()
            with open(probe, "rb", buffering=0) as f:
                f.seek(offset)
                f.read(2**20)
            vals["io_probe_ms"] = (time.monotonic() - t0) * 1e3
        except OSError:
            pass
    if reduce and is_distributed() and torch.cuda.is_available():
        t = torch.tensor([vals[k] for k in keys], device=torch.device("cuda"))
        dist.reduce(t, 0, dist.ReduceOp.MAX)
        vals = dict(zip(keys, t.tolist()))
    return {k: v for k, v in vals.items() if v >= 0}


def peak_gpu_memory(reset: bool = False) -> Optional[float]:
    """
    Get the peak GPU memory usage in MB across all ranks.
    Only rank 0 will get the final result.
    """
    if not torch.cuda.is_available():
        return None

    device = torch.device("cuda")
    peak_mb = torch.cuda.max_memory_allocated(device) / 1000000
    if is_distributed():
        peak_mb_tensor = torch.tensor(peak_mb, device=device)
        dist.reduce(peak_mb_tensor, 0, dist.ReduceOp.MAX)
        peak_mb = peak_mb_tensor.item()

    if reset:
        # Reset peak stats.
        torch.cuda.reset_max_memory_allocated(device)

    return peak_mb


V = TypeVar("V", bool, int, float)


def synchronize_value(value: V, device: torch.device) -> V:
    if dist.is_available() and dist.is_initialized():
        value_tensor = torch.tensor(value, device=device)
        dist.broadcast(value_tensor, 0)
        return value_tensor.item()  # type: ignore
    else:
        return value


def synchronize_flag(flag: bool, device: torch.device) -> bool:
    return synchronize_value(flag, device)


def gc_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def listinstr(lst, s, delimiter=None):
    assert isinstance(lst, list)
    for item in lst:
        if delimiter:
            if all(x in s for x in item.split(delimiter)):
                return True
        else:
            if item in s:
                return True
    return False


def freeze_module(module: torch.nn.Module, exclude_params: Optional[List[str]] = None):
    for name, param in module.named_parameters():
        if exclude_params is not None and listinstr(exclude_params, name):
            continue
        param.requires_grad = False


class BufferCache(dict, MutableMapping[str, torch.Tensor]):
    """
    Cache for attention biases and other things that would normally be stored as buffers.
    We avoid using buffers because we've run into various issues doing so with FSDP.
    In general it appears the way FSDP handles buffers is not well-defined.
    It doesn't shard them but apparently it does synchronize them across processes, which we want to avoid
    since (A) it isn't necessary, and (B) we sometimes have `-inf` in these biases which might get turned into
    NaNs when they're synchronized due to casting or some other issue.
    """


def get_element_size(dtype: torch.dtype) -> int:
    """
    Get the size in bytes of element of the given PyTorch dtype.
    """
    return torch._utils._element_size(dtype)  # type: ignore


def clip_grad_norm(parameters, max_grad_norm: float, norm_type: float = 2.0, foreach: Optional[bool] = None):
    # Adapted from https://github.com/pytorch/torchtitan/blob/2a4437014e66bcf88a3f0419b816266e6326d539/torchtitan/utils.py#L348

    grads = [p.grad for p in parameters if p.grad is not None]
    total_norm = nn.utils.get_total_norm(
        grads, norm_type=norm_type, error_if_nonfinite=False, foreach=foreach
    )
    # If total_norm is a DTensor, the placements must be `torch.distributed._tensor.ops.math_ops._NormPartial`.
    # We can simply reduce the DTensor to get the total norm in this tensor's process group
    # and then convert it to a local tensor.
    # NOTE: It has two purposes:
    #       1. to make sure the total norm is computed correctly when PP is used (see below)
    #       2. to return a reduced total_norm tensor whose .item() would return the correct value
    if isinstance(total_norm, DTensor):
        # Will reach here if any non-PP parallelism is used.
        # If only using PP, total_norm will be a local tensor.
        total_norm = total_norm.full_tensor()

    torch.nn.utils.clip_grads_with_norm_(parameters, max_grad_norm, total_norm, foreach=foreach)
    return total_norm


def gather_object(obj: Any) -> List[Any]:
    if not is_distributed():
        return [obj]
    else:
        world_size = get_world_size()
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, obj)
        return gathered


def build_dense(mask, values, val=0):
    """Builds a dense tensor from a mask of non-zero values and a tensor of those values"""
    *D, = values.shape[1:]
    out = torch.full((*mask.shape, *D), val, dtype=values.dtype, device=values.device)
    out.view(-1, *D)[mask.view(-1)] = values
    return out


def fill_and_forward_propagate(values, mask):
    """
    values: [n_values, value_dim] values to fill
    mask [dim0, dim1] mask where to fill values

    @return [dim0, dim1, values_dim] output with the entries matching `masks`
    filled with `values` and the forward propagating along the second dimemnsion the next masked entry
    """
    dim = values.shape[1]
    masked_padded = mask.clone()
    masked_padded[:, 0] = True
    masked_padded = masked_padded.view(-1)

    is_original_value = mask.view(-1)[masked_padded.view(-1)]
    values_padded = torch.zeros(masked_padded.sum(), dim,
                                device=values.device, dtype=values.dtype)
    values_padded.view(-1, dim)[is_original_value.view(-1)] = values

    idx = masked_padded.nonzero(as_tuple=True)[0]
    next_idx = F.pad(idx[1:], [0, 1], value=masked_padded.shape[0])
    counts = next_idx - idx
    out = torch.repeat_interleave(values_padded, counts, dim=0)
    return out.reshape(tuple(mask.shape) + (dim,))


class DDPWrapper(DistributedDataParallel):
    """DDP subclass that delegates unknown attribute lookups to the wrapped module,
    mirroring FSDP2's in-place behaviour so call sites need no `.module` indirection."""

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.module, name)


class _SegmentMean(torch.autograd.Function):
    """segment_reduce_mean with a fast repeat_interleave backward.

    The default backwards for `segment_reduce` is poorly optimized, but for the special case of
    mean/sum we can just use repeat_interleave
    """

    @staticmethod
    def forward(ctx, x, counts, unsafe=False):
        ctx.save_for_backward(counts)
        return torch.segment_reduce(x, "mean", lengths=counts, unsafe=unsafe)

    @staticmethod
    def backward(ctx, grad_output):
        (counts,) = ctx.saved_tensors
        return torch.repeat_interleave(grad_output / counts.float(), counts, dim=0), None, None


class _SegmentSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, counts, unsafe=False):
        ctx.save_for_backward(counts)
        return torch.segment_reduce(x, "sum", lengths=counts, unsafe=unsafe)

    @staticmethod
    def backward(ctx, grad_output):
        (counts,) = ctx.saved_tensors
        return torch.repeat_interleave(grad_output, counts, dim=0), None, None


def segment_mean(x: torch.Tensor, counts: torch.Tensor, unsafe=False) -> torch.Tensor:
    """Mean-reduce x into segments defined by counts, with a fast backward."""
    return _SegmentMean.apply(x, counts, unsafe)


def segment_sum(x: torch.Tensor, counts: torch.Tensor, unsafe=False) -> torch.Tensor:
    """Sum-reduce x into segments defined by counts, with a fast backward."""
    return _SegmentSum.apply(x, counts, unsafe)


def build_block_mask(mask, device):
    # mask: [B, q_len, kv_len]
    B, q_len, kv_len = mask.shape
    def mask_mod(b, h, q, k):
        # FlexAttention supplies int32 indices. Promote before address arithmetic:
        # a long dense mask can exceed 2**31 elements even with batch size one.
        return mask[b.long(), q.long(), k.long()]
    return create_block_mask(mask_mod, B=B, H=None, Q_LEN=q_len, KV_LEN=kv_len, device=device)
