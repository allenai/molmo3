import logging

from olmo.data import dataset as ds_mod
from olmo.data.dataset import DeterministicDataset


class _FakeDataset:
    """Records what the watchdog sees while `get` is running."""

    def __init__(self):
        self.seen = None

    def __len__(self):
        return 3

    def get(self, idx, rng):
        self.seen = [dict(e) for e in ds_mod._in_flight.values()]
        return {"image": f"/data/img_{idx}.jpg", "metadata": {}}


def test_get_registers_the_example_while_in_flight_and_clears_it():
    fake = _FakeDataset()
    wrapped = DeterministicDataset(fake, preprocessor=None, seed=0)
    item = wrapped.get(2)
    assert item["image"] == "/data/img_2.jpg"
    assert len(fake.seen) == 1
    entry = fake.seen[0]
    assert entry["dataset"] == "_FakeDataset" and entry["idx"] == 2 and entry["stage"] == "get"
    assert entry["source"] is None  # not known until `get` returns
    assert ds_mod._in_flight == {}


def test_get_clears_the_example_when_it_raises():
    class Boom(_FakeDataset):
        def get(self, idx, rng):
            raise ValueError("bad example")

    wrapped = DeterministicDataset(Boom(), preprocessor=None, seed=0)
    try:
        wrapped.get(0)
    except ValueError:
        pass
    assert ds_mod._in_flight == {}


def test_watchdog_reports_then_dumps_stacks(monkeypatch, caplog, capfd):
    monkeypatch.setattr(ds_mod, "_WATCHDOG_REPORT_S", 10.0)
    monkeypatch.setattr(ds_mod, "_WATCHDOG_DUMP_S", 25.0)
    entry = {"t0": 0.0, "dataset": "FakeVideo", "idx": 7, "epoch": 1, "stage": "preprocess",
             "source": "/videos/x.mp4"}
    ds_mod._in_flight[99] = entry
    try:
        with caplog.at_level(logging.WARNING):
            ds_mod._report_in_flight(5.0)
            assert not caplog.records
            ds_mod._report_in_flight(12.0)
            assert len(caplog.records) == 1
            msg = caplog.records[0].getMessage()
            assert "Example in flight for 12s: FakeVideo idx=7 epoch=1 stage=preprocess source=/videos/x.mp4" in msg
            assert not entry.get("dumped")
            ds_mod._report_in_flight(15.0)  # inside the report interval
            assert len(caplog.records) == 1
            ds_mod._report_in_flight(30.0)
            assert len(caplog.records) == 2 and entry["dumped"]
            ds_mod._report_in_flight(45.0)
            assert len(caplog.records) == 3  # keeps reporting, dumps only once
    finally:
        ds_mod._in_flight.pop(99, None)
    err = capfd.readouterr().err
    assert err.count("Stacks of pid") == 1
    assert "test_example_watchdog.py" in err  # faulthandler wrote this thread's stack
