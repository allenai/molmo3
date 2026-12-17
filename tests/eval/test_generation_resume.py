"""Partial generation resumes keep the original evaluation batch limit."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader

from olmo.eval.generation_evaluator import GenerationEvaluator


@pytest.mark.parametrize("start_step", [0, 6, 8])
def test_resume_respects_subset_limit(tmp_path, monkeypatch, start_step):
    loaded = []

    def collate(indices):
        loaded.extend(indices)
        return dict(input_ids=torch.tensor(indices), metadata=[dict(idx=i) for i in indices])

    def score(predictions, metadata, *args):
        assert predictions["predictions"] == list(range(8))
        assert [m["idx"] for m in metadata] == list(range(8))
        return dict(count=len(metadata))

    model = SimpleNamespace(
        config=SimpleNamespace(
            build_tokenizer=lambda: None,
            post_process=lambda batch, output, metadata: dict(predictions=output.tolist()),
        ),
        generate=lambda batch, **kwargs: batch["input_ids"],
    )
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: nullcontext())
    evaluator = GenerationEvaluator(
        label="subset", dataloader=DataLoader(range(10), batch_size=1, collate_fn=collate),
        evaluator=score, n_steps=8, checkpoint_interval=2, barrier_interval=2,
    )
    output_dir = str(tmp_path)
    if start_step:
        evaluator._save_partial(
            evaluator._partial_file(output_dir), start_step,
            dict(predictions=list(range(start_step))),
            [dict(idx=i) for i in range(start_step)],
        )

    result = evaluator.run(model, "cpu", torch.float32, False, output_dir=output_dir)

    assert result == dict(count=8)
    assert loaded == list(range(start_step, 8))
    assert not list(tmp_path.glob("partial-*.pkl"))
