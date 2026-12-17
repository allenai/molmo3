"""Allocator settings for processes that build large short-lived arrays.

Video examples are assembled by concatenating frame crops into one array per example, tens to
hundreds of MB at a time, then throwing it away. Two allocator behaviours turn that pattern into
multi-minute stalls on a host with idle CPUs and no I/O wait:

* Transparent hugepages. First touch of a fresh large mapping can block in direct compaction while
  the kernel assembles a 2 MB page, and the cost grows as memory fragments.
* glibc's dynamic mmap threshold. Freeing an mmap'd block raises the threshold, so later
  allocations of the same size come from the heap instead, which fragments and slows down.

`disable_thp()` covers the first. The second is set through the `MALLOC_MMAP_THRESHOLD_` and
`MALLOC_ARENA_MAX` environment variables, which glibc reads at startup, so it belongs in the job
spec rather than here.
"""

import ctypes
import logging
import os

log = logging.getLogger(__name__)

PR_SET_THP_DISABLE = 41


def disable_thp() -> bool:
    """Ask the kernel not to back this process's anonymous memory with transparent hugepages.

    The setting is per-process and is inherited by children across both fork and exec, so calling
    this once in a launcher covers the dataloader workers it later spawns. Returns True when the
    kernel accepted it.
    """
    if os.environ.get("OLMO_KEEP_THP"):
        log.info("OLMO_KEEP_THP is set, leaving transparent hugepages alone")
        return False
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        rc = libc.prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0)
    except (OSError, AttributeError) as e:
        log.warning("Could not disable transparent hugepages: %s", e)
        return False
    if rc != 0:
        log.warning("Could not disable transparent hugepages: prctl returned %d (errno %d)",
                    rc, ctypes.get_errno())
        return False
    log.info("Transparent hugepages disabled for this process and its children")
    return True


def thp_is_disabled() -> bool:
    """Whether PR_SET_THP_DISABLE is in effect for this process."""
    PR_GET_THP_DISABLE = 42
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        return libc.prctl(PR_GET_THP_DISABLE, 0, 0, 0, 0) == 1
    except (OSError, AttributeError):
        return False
