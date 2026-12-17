import multiprocessing as mp
import sys

import pytest

from olmo.data.worker_alloc import disable_thp, thp_is_disabled
from olmo.torch_util import host_telemetry

# THP and /proc/vmstat are Linux-only
pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux")


def test_disable_thp_takes_effect_and_is_inherited():
    """The setting must survive into a child, since that is how the dataloader workers get it."""
    ctx = mp.get_context("fork")
    parent, child = ctx.Pipe()

    def report(conn):
        conn.send(thp_is_disabled())
        conn.close()

    before = thp_is_disabled()
    assert disable_thp() is True
    assert thp_is_disabled() is True

    proc = ctx.Process(target=report, args=(child,))
    proc.start()
    inherited = parent.recv()
    proc.join(timeout=30)
    assert inherited is True, "workers would not inherit the setting"
    assert before is False, "the fixture process started with THP already disabled"


def test_disable_thp_respects_the_escape_hatch(monkeypatch):
    monkeypatch.setenv("OLMO_KEEP_THP", "1")
    assert disable_thp() is False


@pytest.mark.parametrize("key", ["compact_stall", "thp_fault_fallback"])
def test_host_telemetry_reports_the_compaction_counters(key):
    vals = host_telemetry(reduce=False)
    assert key in vals, f"{key} missing; /proc/vmstat should provide it on Linux"
    assert vals[key] >= 0


@pytest.mark.parametrize("key", ["main_rss", "main_anon", "worker_anon"])
def test_host_telemetry_splits_the_rank_from_its_workers(key):
    vals = host_telemetry(reduce=False)
    assert key in vals, f"{key} missing; psutil and /proc/<pid>/status should provide it"
    assert vals[key] > 0
    # The rank is part of its own process tree, so its totals bound the per-rank figures.
    assert vals["worker_rss"] >= vals["main_rss"]
    assert vals["worker_anon"] >= vals["main_anon"]


def test_every_telemetry_key_has_a_trainer_label():
    """A key with no label is silently dropped from the System metrics, so guard the mapping."""
    import inspect
    import re

    from olmo.train import trainer

    source = inspect.getsource(trainer.Trainer.get_metrics if hasattr(trainer.Trainer, "get_metrics")
                               else trainer.Trainer)
    labelled = set(re.findall(r'\("([a-z_0-9]+)", "[^"]+"\)', source))
    missing = set(host_telemetry(reduce=False)) - labelled
    assert not missing, f"host_telemetry keys with no trainer label: {sorted(missing)}"
