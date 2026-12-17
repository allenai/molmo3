"""VixMo timestamp and stopping defaults, without loading model weights."""

import sys
from dataclasses import fields, replace
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from launch_scripts import eval_molmo3
from olmo.data.data_loader import DataLoaderConfig
from olmo.data.vixmo_datasets import VixMoPointsEvalConfig
from olmo.eval.model_evaluator import (
    ModelEvaluator,
    ModelEvaluatorConfig,
    TaskEvaluatorConfig,
)
from olmo.models.molmo2.molmo2 import Molmo2Config
from olmo.models.molmo3.molmo3 import Molmo3, Molmo3Config, MolmoPointDev2Output


def _evaluation() -> TaskEvaluatorConfig:
    return TaskEvaluatorConfig(
        label="vixmo_points_point_eval:val",
        data=DataLoaderConfig(dataset=VixMoPointsEvalConfig(), split="val", seed=6198),
        max_new_tokens=2048,
    )


@pytest.mark.parametrize("max_frames", [128, 384])
def test_corrected_protocol_is_scoped_and_serializable(max_frames: int) -> None:
    model = Molmo3Config()
    model.mm_preprocessor.video.max_frames = max_frames
    model.llm.max_sequence_length = 49152
    original = _evaluation()

    fixed = eval_molmo3.vixmo_point_eval_fixes(original, model)
    restored = OmegaConf.to_object(OmegaConf.structured(fixed))

    assert restored.model_config_override.keep_pointing_bias == 0
    assert restored.model_config_override.continuation_stop_argmax is True
    assert (
        restored.model_config_override.mm_preprocessor.video.use_frame_timestamps
        is True
    )
    assert restored.model_config_override.mm_preprocessor.video.max_frames == max_frames
    assert restored.model_config_override.llm.max_sequence_length == 49152
    assert restored.max_new_tokens == 2048
    assert restored.data == original.data
    assert fixed.eval_name == f"frames{max_frames}-frame-pts-hybrid-v2"
    assert model.keep_pointing_bias == 0
    assert model.mm_preprocessor.video.use_frame_timestamps is False
    assert original.model_config_override is None
    assert original.eval_name is None


def test_existing_task_model_override_and_name_are_preserved() -> None:
    base = Molmo3Config()
    override = Molmo3Config()
    override.mm_preprocessor.video.max_frames = 384
    override.mm_preprocessor.video.frame_sample_mode = "uniform_last_frame"
    original = replace(
        _evaluation(), model_config_override=override, eval_name="custom"
    )

    fixed = eval_molmo3.vixmo_point_eval_fixes(original, base, eval_name="run-name")

    assert fixed.model_config_override.mm_preprocessor.video.max_frames == 384
    assert (
        fixed.model_config_override.mm_preprocessor.video.frame_sample_mode
        == "uniform_last_frame"
    )
    assert fixed.eval_name == "custom-frames384-frame-pts-hybrid-v2"
    assert override.keep_pointing_bias == 0


def test_legacy_dataset_name_is_recognized() -> None:
    original = _evaluation()
    original.data.dataset = "vixmo_points_point_eval"

    fixed = eval_molmo3.vixmo_point_eval_fixes(
        original, Molmo3Config(), eval_name="check"
    )

    assert fixed.model_config_override.keep_pointing_bias == 0
    assert fixed.eval_name.startswith("check-frames")


@pytest.mark.parametrize(
    "dataset", ["chart_qa", VixMoPointsEvalConfig(as_3d_detection=True)]
)
def test_other_tasks_are_unchanged(dataset: object) -> None:
    original = _evaluation()
    original.data.dataset = dataset

    assert eval_molmo3.vixmo_point_eval_fixes(original, Molmo3Config()) is original


def test_molmo2_reference_is_unchanged() -> None:
    original = _evaluation()

    assert eval_molmo3.vixmo_point_eval_fixes(original, Molmo2Config()) is original


def test_corrected_frame_budgets_and_old_outputs_have_distinct_paths() -> None:
    evaluator = ModelEvaluator(
        ModelEvaluatorConfig(
            load_path="/runs/model/step30000", save_to_checkpoint_dir=True
        )
    )
    original = _evaluation()
    paths = {evaluator.get_save_dir(original)}
    for max_frames in [128, 384]:
        model = Molmo3Config()
        model.mm_preprocessor.video.max_frames = max_frames
        fixed = eval_molmo3.vixmo_point_eval_fixes(original, model)
        paths.add(evaluator.get_save_dir(fixed))

    assert len(paths) == 3


@pytest.mark.parametrize(
    "flag,enabled",
    [
        (None, True),
        ("--vixmo-point-eval-fixes", True),
        ("--no-vixmo-point-eval-fixes", False),
    ],
)
def test_cli_defaults_and_opt_out_preserve_frame_overrides(
    monkeypatch: pytest.MonkeyPatch,
    flag: str | None,
    enabled: bool,
) -> None:
    captured: list[ModelEvaluatorConfig] = []
    monkeypatch.setattr(eval_molmo3, "prepare_torchrun_environment", lambda: None)
    monkeypatch.setattr(eval_molmo3, "select_checkpoint", lambda path: path)
    monkeypatch.setattr(eval_molmo3, "resource_path", lambda *args: "unused")
    monkeypatch.setattr(
        eval_molmo3.BaseModelConfig, "load", lambda *args, **kwargs: Molmo3Config()
    )
    monkeypatch.setattr(eval_molmo3, "get_evaluation", lambda **kwargs: _evaluation())
    monkeypatch.setattr(
        ModelEvaluatorConfig,
        "build",
        lambda config: SimpleNamespace(run=lambda: captured.append(config)),
    )
    argv = [
        "eval_molmo3",
        "/runs/model/step30000",
        "--keep_model_config",
        "--tasks",
        "vixmo_points_point_eval:val",
        "--max_new_tokens",
        "2048",
        "model.mm_preprocessor.video.max_frames=384",
        "model.mm_preprocessor.video.frame_sample_mode=uniform_last_frame",
        "model.llm.max_sequence_length=49152",
    ]
    if flag is not None:
        argv.append(flag)
    monkeypatch.setattr(sys, "argv", argv)

    eval_molmo3.main()

    config = captured[0]
    task = config.evaluations[0]
    assert config.model.keep_pointing_bias == 0
    if enabled:
        assert task.eval_name == "frames384-frame-pts-hybrid-v2"
        assert task.model_config_override.keep_pointing_bias == 0
        assert task.model_config_override.continuation_stop_argmax is True
        assert task.model_config_override.mm_preprocessor.video.max_frames == 384
        assert (
            task.model_config_override.mm_preprocessor.video.frame_sample_mode
            == "uniform_last_frame"
        )
        assert task.model_config_override.llm.max_sequence_length == 49152
        assert (
            task.model_config_override.mm_preprocessor.video.use_frame_timestamps
            is True
        )
    else:
        assert task.model_config_override is None
        assert task.eval_name is None


class _PointDecoder:
    """Run the real generation loop with fixed logits and no transformer or tokenizer I/O."""

    point_patch_id = 1
    point_subpatch_id = 2
    point_loc_id = 3
    seg_mask_id = 5
    center_point_id = 6
    corresponding_patch_id = 7
    n_locations = 1

    def __init__(self, max_frames: int, keep_pointing_bias: float | None,
                 continuation_stop_argmax: bool = True) -> None:
        self.n_patches = max_frames * 81
        self.patch_calls = 0
        defaults = Molmo3Config()
        self.config = SimpleNamespace(**{
            f.name: getattr(defaults, f.name) for f in fields(Molmo3Config)})
        grounding = defaults.mm_preprocessor.grounding
        self.config.__dict__.update(
            llm=SimpleNamespace(
                use_position_ids=False,
                n_layers=0,
                build_tokenizer=lambda: SimpleNamespace(eos_token_id=4),
            ),
            mm_preprocessor=SimpleNamespace(
                grounding=replace(
                    grounding,
                    input_points_eop=False,
                )
            ),
            keep_pointing_bias=keep_pointing_bias,
            continuation_stop_argmax=continuation_stop_argmax,
            force_first_point=False,
        )

    def _grounding_token_mask(self, device: torch.device) -> torch.Tensor:
        return torch.tensor(
            [False, True, True, True, False, True, True, True], device=device
        )

    def __call__(
        self, input_ids: torch.Tensor, **kwargs: object
    ) -> MolmoPointDev2Output:
        token = input_ids[0, 0].item()
        logits = torch.full((1, 1, 8), -100.0)
        patch_logits = torch.empty((0, self.n_patches + 1))
        if token in [0, self.point_loc_id]:
            logits[0, 0, self.point_patch_id] = 10.0
        elif token == self.point_patch_id:
            self.patch_calls += 1
            patch_logits = torch.full((1, self.n_patches + 1), -10.0)
            patch_logits[0, -1] = 0.0
            if self.patch_calls == 1:
                patch_logits[0, 0] = 2.0
            logits[0, 0, 4] = 10.0
            logits[0, 0, self.point_subpatch_id] = 9.0
        return MolmoPointDev2Output(
            logits=logits,
            attn_key_values=[],
            hidden_states=None,
            patch_logits=patch_logits,
            point_subpatch_logits=torch.zeros((1, 1)),
            point_loc_logits=torch.zeros((1, 1)),
        )


@pytest.mark.parametrize("max_frames", [128, 384])
def test_argmax_stops_after_confident_point_despite_more_weak_candidates(
    max_frames: int,
) -> None:
    model = _PointDecoder(max_frames, keep_pointing_bias=None)
    batch = {
        "input_ids": torch.tensor([[0]]),
        "token_pooling": torch.zeros((1, model.n_patches, 1)),
    }

    output = Molmo3.generate(model, batch, max_steps=12)

    assert output.token_ids[0, 0].tolist() == [1, 2, 3, 1, 4]
    assert len(output.token_target_ids[0]) == 1
    assert output.first_no_point_probs[0] == pytest.approx(
        torch.sigmoid(torch.tensor(-2.0)).item()
    )


@pytest.mark.parametrize("max_frames,unfinished", [(128, False), (384, True)])
def test_legacy_mass_rule_reproduces_frame_count_failure(
    max_frames: int, unfinished: bool
) -> None:
    model = _PointDecoder(max_frames, keep_pointing_bias=0, continuation_stop_argmax=False)
    batch = {
        "input_ids": torch.tensor([[0]]),
        "token_pooling": torch.zeros((1, model.n_patches, 1)),
    }

    output = Molmo3.generate(model, batch, max_steps=12)

    assert (4 not in output.token_ids[0, 0].tolist()) is unfinished


@pytest.mark.parametrize("max_frames", [128, 384])
def test_hybrid_rule_finishes_at_every_frame_count(max_frames: int) -> None:
    """The mass rule for the first point, argmax after it, stops where the mass rule alone does not."""
    model = _PointDecoder(max_frames, keep_pointing_bias=0, continuation_stop_argmax=True)
    batch = {
        "input_ids": torch.tensor([[0]]),
        "token_pooling": torch.zeros((1, model.n_patches, 1)),
    }

    output = Molmo3.generate(model, batch, max_steps=12)

    assert 4 in output.token_ids[0, 0].tolist()
