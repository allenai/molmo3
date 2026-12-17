import time

from olmo.train.stall_monitor import StallMonitor


def test_reports_only_after_idle_and_at_most_every_log_interval():
    m = StallMonitor(idle_s=10, log_every_s=5)
    now = time.monotonic()
    assert m.check(now) is None
    assert m.check(now + 9) is None
    line = m.check(now + 11)
    assert line is not None and line.startswith("No batch for 11s on ")
    assert "load_1m=" in line  # host telemetry, taken without a collective
    assert m.check(now + 12) is None  # inside log_every_s
    assert m.check(now + 17) is not None


def test_touch_resets_idle():
    m = StallMonitor(idle_s=1, log_every_s=0)
    now = time.monotonic()
    assert m.check(now + 2) is not None
    m.touch()
    assert m.check(time.monotonic()) is None


def test_thread_starts_and_stops():
    m = StallMonitor(idle_s=1000, period_s=0.05)
    m.start()
    assert m._thread is not None and m._thread.is_alive()
    m.stop()
    m._thread.join(timeout=2)
    assert not m._thread.is_alive()
