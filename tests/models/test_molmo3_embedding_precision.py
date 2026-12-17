"""Historical inference can preserve FP32 embeddings without changing weights."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from olmo.models.molmo3.molmo3 import Molmo3Config
from olmo.nn.llm import AttentionType

from .test_dynamic_resolution_molmo3 import build_batch, small_model_config


@pytest.mark.parametrize("enabled", [True, False])
def test_embedding_precision_config_roundtrip(enabled: bool, tmp_path: Path) -> None:
    config = replace(small_model_config(), autocast_embeddings=enabled)
    path = tmp_path / "config.yaml"
    config.save(path)
    loaded = Molmo3Config.load(path)
    assert loaded.autocast_embeddings is enabled


def test_legacy_config_default_and_eval_override_preserve_weight_schema() -> None:
    config = small_model_config("overlap-and-resize-c2")
    config.vit.attention_type = AttentionType.sdpa
    legacy = OmegaConf.create(OmegaConf.to_container(OmegaConf.create(config)))
    del legacy["autocast_embeddings"]
    default = Molmo3Config.load(legacy)
    historical = Molmo3Config.load(legacy, overrides=["autocast_embeddings=false"])
    assert default.autocast_embeddings is True
    assert historical.autocast_embeddings is False
    with torch.device("meta"):
        default_model = default.build_model()
        historical_model = historical.build_model()
    assert {k: v.shape for k, v in default_model.state_dict().items()} == {
        k: v.shape for k, v in historical_model.state_dict().items()
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs CUDA autocast")
@pytest.mark.parametrize("enabled", [True, False])
def test_cuda_autocast_preserves_requested_residual_dtype(enabled: bool) -> None:
    torch.manual_seed(0)
    config = replace(
        small_model_config("overlap-and-resize-c2"), autocast_embeddings=enabled
    )
    config.vit.attention_type = AttentionType.sdpa
    model = config.build_model().to("cuda")
    model.reset_parameters()
    model.eval()
    _, batch = build_batch(config)
    batch = {k: v.to("cuda") for k, v in batch.items()}
    observed: list[torch.dtype] = []

    def record_dtype(module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        observed.append(args[0].dtype)

    hooks = [
        block.register_forward_pre_hook(record_dtype)
        for block in model.transformer.blocks
    ]
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(**batch)
        assert torch.isfinite(output.logits).all()
    finally:
        for hook in hooks:
            hook.remove()
    expected = torch.bfloat16 if enabled else torch.float32
    assert observed == [expected] * config.llm.n_layers
    assert model.transformer.wte.embedding.dtype == torch.float32
