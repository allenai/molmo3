"""Host telemetry while the training loop is waiting on a batch."""
import logging
import socket
import threading
import time
from typing import Optional

from olmo.torch_util import host_telemetry

log = logging.getLogger(__name__)


class StallMonitor:
    """Daemon thread that, once no batch has arrived for `idle_s`, logs this host's telemetry
    every `log_every_s`. The step-time telemetry only prints when steps complete, so during a
    stall this is the only host sample there is. Run one per node."""

    def __init__(self, idle_s: float = 180.0, log_every_s: float = 60.0, period_s: float = 30.0):
        self.idle_s = idle_s
        self.log_every_s = log_every_s
        self.period_s = period_s
        self._last_batch = time.monotonic()
        self._last_log = -float("inf")
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def touch(self) -> None:
        """Call whenever a batch arrives."""
        self._last_batch = time.monotonic()

    def check(self, now: Optional[float] = None) -> Optional[str]:
        """The line to log at `now`, or None while batches keep arriving."""
        now = time.monotonic() if now is None else now
        idle = now - self._last_batch
        if idle < self.idle_s or now - self._last_log < self.log_every_s:
            return None
        self._last_log = now
        host = host_telemetry(reduce=False)
        stats = ", ".join(f"{k}={v:.1f}" for k, v in host.items())
        return f"No batch for {idle:.0f}s on {socket.gethostname()}: {stats}"

    def _run(self) -> None:
        while not self._stop.wait(self.period_s):
            line = self.check()
            if line:
                log.warning(line)

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="stall-monitor", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
