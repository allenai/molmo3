import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from olmo.eval.molmo_prediction_evaluators import VSIBenchEval
from olmo.eval.vsi_bench_utils import VSI_SCORER_VERSION, normalize_vsi_number, vsi_bench_na_score


@pytest.mark.parametrize("prediction,task,value", [
    ("24.7m", "object_abs_distance", 24.7),
    ("24.7 m", "object_abs_distance", 24.7),
    ("2470cm", "object_abs_distance", 24.7),
    ("24.7", "object_abs_distance", 24.7),
    ("Answer: 1.27 metres.", "object_size_estimation", 127),
    ("127 CM", "object_size_estimation", 127),
    ("  +1.27e2  ", "object_size_estimation", 127),
    (".5 m", "object_size_estimation", 50),
    ("14.7m²", "room_size_estimation", 14.7),
    ("14.7 m^2", "room_size_estimation", 14.7),
    ("14.7 square meters", "room_size_estimation", 14.7),
    ("147000cm2", "room_size_estimation", 14.7),
    ("2.", "object_counting", 2),
])
def test_equivalent_quantities(prediction, task, value):
    assert normalize_vsi_number(prediction, task) == pytest.approx(value)
    assert vsi_bench_na_score(prediction, str(value), question_type=task) == 1


@pytest.mark.parametrize("prediction,task", [
    ("2m", "object_counting"), ("2 m", "room_size_estimation"),
    ("2m²", "object_abs_distance"), ("2 feet", "object_abs_distance"),
    ("2 or 3", "object_counting"), ("2–3", "object_counting"),
    ("2\n3", "object_counting"), ("2\nAnswer: 3", "object_counting"),
    ("Answer: 2\nAnswer: 3", "object_counting"),
    ("The answer is 2", "object_counting"), ("", "object_counting"),
    ("NaN", "object_counting"), ("inf", "object_counting"),
    ("1e999 m", "object_abs_distance"), ("-2", "object_counting"),
])
def test_ambiguous_or_incompatible_answers(prediction, task):
    assert normalize_vsi_number(prediction, task) is None
    assert vsi_bench_na_score(prediction, "2", question_type=task) == 0


def test_bare_numbers_and_mra_thresholds():
    # Independent statement of the legacy thresholds, including the strictest boundary.
    thresholds = np.linspace(.5, .95, int((.95 - .5) / .05 + 2))
    for value in (0, 49, 50, 51, 94, 95, 96, 100, 105, 149, 150, 151):
        expected = np.mean(abs(value - 100) / 100 <= 1 - thresholds)
        assert vsi_bench_na_score(str(value), "100") == expected
        assert vsi_bench_na_score(f"{value / 100}m", "100",
                                 question_type="object_size_estimation") == expected
    # No task context: do not guess the requested unit from the GT magnitude.
    assert vsi_bench_na_score("2m", "2") == 0
    assert vsi_bench_na_score("2", "nan") == 0


def examples():
    rows = [dict(example_id=i, question_type=task, answer="A", options=["left", "right"],
                 prediction="A. left") for i, task in enumerate(VSIBenchEval.MCA_QUESTION_TYPES)]
    rows += [dict(example_id=len(rows) + i, question_type=task, answer=answer, prediction=pred)
             for i, (task, answer, pred) in enumerate([
                 ("object_counting", "2", "2"),
                 ("object_abs_distance", "24.7", "24.7m"),
                 ("object_size_estimation", "127", "1.27m"),
                 ("room_size_estimation", "14.7", "14.7m²"),
             ])]
    return rows


def evaluate(rows):
    return VSIBenchEval()(rows, dict(predictions_text=[r["prediction"] for r in rows]), None)


def test_primary_metrics_and_token_text_parity():
    rows = examples()
    text = evaluate(rows)
    tokenizer = SimpleNamespace(decode=lambda ids: rows[int(ids[0])]["prediction"])
    tokens = VSIBenchEval()(rows, dict(predictions=np.array([[i, -1] for i in range(len(rows))])), tokenizer)
    assert tokens == text
    assert text["overall"] == 1
    assert text["vsi_scorer_version"] == VSI_SCORER_VERSION
    assert not any("unit_normalized" in key for key in text)
    rows[-1]["prediction"] = "14.7m²\n24.7m²"
    assert evaluate(rows)["overall"] == 7/8


def _distributed_worker(rank, init_path):
    import olmo.eval.predictions_evaluator as pe
    pe.get_default_device = lambda: torch.device("cpu")
    dist.init_process_group("gloo", init_method=f"file://{init_path}", rank=rank,
                            world_size=2, timeout=timedelta(seconds=60))
    try:
        rows = examples()
        # Rank 1 has two errors in one category; all other categories only occur on rank 0.
        local = rows if rank == 0 else [dict(rows[-1], prediction="1000m²")] * 2
        metrics = evaluate(local)
        if rank == 0:
            assert metrics["room_size_estimation_MRA"] == pytest.approx(1/3)
            assert metrics["overall"] == pytest.approx((7 + 1/3) / 8)
    finally:
        dist.destroy_process_group()


def test_distributed_unequal_counts_and_missing_categories(tmp_path):
    mp.spawn(_distributed_worker, args=(str(tmp_path / "init"),), nprocs=2, join=True)


@pytest.mark.parametrize("version", [None, 1, VSI_SCORER_VERSION])
def test_native_metric_cache_version(tmp_path, monkeypatch, version):
    from olmo.data.data_loader import DataLoaderConfig
    from olmo.data.video_datasets import VSIBenchConfig
    from olmo.eval.model_evaluator import ModelEvaluatorConfig, TaskEvaluatorConfig
    task = TaskEvaluatorConfig(label="vsi", data=DataLoaderConfig(dataset=VSIBenchConfig(), split="test"))
    runner = ModelEvaluatorConfig(evaluations=[task], save_dir=str(tmp_path), load_path="/checkpoint").build()
    monkeypatch.setattr(runner, "initialize_and_load_model", lambda: pytest.fail("Cache test loaded a model"))
    path = Path(runner.get_metric_file(task))
    path.parent.mkdir(parents=True)
    metrics = dict(overall=.5)
    if version is not None:
        metrics["vsi_scorer_version"] = version
    path.write_text(json.dumps(dict(metrics=metrics)))
    if version == VSI_SCORER_VERSION:
        assert runner.run()["vsi/overall"] == .5
    else:
        with pytest.raises(ValueError, match="Cached VSI metrics"):
            runner.run()
