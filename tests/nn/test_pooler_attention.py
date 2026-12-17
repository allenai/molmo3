"""Tests for the connector's pooling attention (`MultiHeadDotProductAttention`).

CPU-only. These lock in the three properties the `attention_vit` -> `attention` switch relies on:
the hand-rolled attention matches SDPA, the fused and unfused kv layouts are interchangeable, and a
config written before `pooling` existed migrates onto the implementation rather than the old one.
"""
import pytest
import torch
from omegaconf import OmegaConf

from olmo.models.molmo3.modules import MultiHeadDotProductAttention
from olmo.models.molmo3.connector import ConnectorConfig, MolmoPointConnector
from olmo.nn.llm import LlmConfig
from olmo.nn.image_vit import VitConfig, ViTMultiHeadDotProductAttention

POOL_DIM = 64      # the connector feeds image_emb_dim * len(vit_layers)
HEADS = 4
HEAD_DIM = 8
HIDDEN = HEADS * HEAD_DIM
POOL = 9           # patches per pooled visual token, i.e. the kv length


def vit_config(kv_heads=HEADS, float32_attention=True):
    return VitConfig(
        image_emb_dim=HIDDEN, image_num_heads=HEADS, image_num_key_value_heads=kv_heads,
        image_head_dim=HEAD_DIM, float32_attention=float32_attention,
        attention_dropout=0.0, residual_dropout=0.0)


def pooler(attention="sdpa", merged_kv=False, out_dim=None, kv_heads=HEADS,
           float32_attention=True):
    cfg = vit_config(kv_heads, float32_attention)
    kwargs = dict(
        input_dim=POOL_DIM, hidden_dim=HIDDEN, out_dim=out_dim, num_heads=HEADS,
        use_bias=True, merged_kv=merged_kv, float32_attention=float32_attention,
        initializer_range=cfg.initializer_range, attention=attention)
    if not merged_kv:
        kwargs.update(query_dim=POOL_DIM, num_key_value_heads=kv_heads)
    torch.manual_seed(0)
    m = MultiHeadDotProductAttention(**kwargs)
    m.reset_parameters()
    return m.eval()


def pooled_batch(n=12, seed=0):
    """Query/keys shaped as `apply_connector` builds them, including a partially-masked group."""
    torch.manual_seed(seed)
    to_pool = torch.randn(n, POOL, POOL_DIM)
    valid = torch.ones(n, 1, 1, POOL, dtype=torch.bool)
    valid[1, ..., POOL // 2:] = False
    valid[2, ..., 1:] = False                    # a single valid key
    denom = valid.view(n, POOL).float().sum(-1).clamp(min=1)
    query = (to_pool * valid.view(n, POOL, 1)).sum(-2, keepdim=True) / denom[:, None, None]
    return query, to_pool, valid


@pytest.mark.parametrize("merged_kv", [False, True])
@pytest.mark.parametrize("float32_attention", [True, False])
def test_direct_matches_sdpa(merged_kv, float32_attention):
    ref = pooler("sdpa", merged_kv=merged_kv, float32_attention=float32_attention)
    got = pooler("direct", merged_kv=merged_kv, float32_attention=float32_attention)
    got.load_state_dict(ref.state_dict(), strict=True)
    query, to_pool, valid = pooled_batch()
    with torch.no_grad():
        a = ref(query, to_pool, attn_mask=valid)
        b = got(query, to_pool, attn_mask=valid)
    assert a.shape == b.shape
    assert torch.isfinite(b).all()
    torch.testing.assert_close(a, b, rtol=0, atol=1e-5)


def test_direct_handles_a_fully_masked_group():
    """A pooling group with no valid patches must not produce NaN, which would poison gradients."""
    m = pooler("direct")
    query, to_pool, valid = pooled_batch()
    valid[3] = False
    to_pool = to_pool.detach().requires_grad_(True)
    out = m(query, to_pool, attn_mask=valid)
    assert torch.isfinite(out).all()
    keep = torch.ones_like(out)
    keep[3] = 0                                   # the caller discards fully-masked groups
    (out * keep).sum().backward()
    assert torch.isfinite(to_pool.grad).all()


@pytest.mark.parametrize("attention", ["sdpa", "direct"])
def test_unfused_kv_loads_into_fused(attention):
    """`wkv` is `[wk; wv]` stacked on the output axis, so the layouts are interchangeable."""
    unmerged = pooler(attention, merged_kv=False)
    merged = pooler(attention, merged_kv=True)
    sd = unmerged.state_dict()
    assert set(sd) == {"wq.weight", "wq.bias", "wk.weight", "wk.bias", "wv.weight", "wv.bias"}
    assert set(merged.state_dict()) == {"wq.weight", "wq.bias", "wkv.weight", "wkv.bias"}
    merged.load_state_dict({
        "wq.weight": sd["wq.weight"], "wq.bias": sd["wq.bias"],
        "wkv.weight": torch.cat([sd["wk.weight"], sd["wv.weight"]], 0),
        "wkv.bias": torch.cat([sd["wk.bias"], sd["wv.bias"]], 0),
    }, strict=True)
    query, to_pool, valid = pooled_batch()
    with torch.no_grad():
        torch.testing.assert_close(unmerged(query, to_pool, attn_mask=valid),
                                   merged(query, to_pool, attn_mask=valid), rtol=0, atol=0)


def test_fused_kv_rejects_grouped_query_attention():
    with pytest.raises(ValueError, match="grouped-query"):
        MultiHeadDotProductAttention(
            input_dim=POOL_DIM, hidden_dim=HIDDEN, out_dim=None, num_heads=HEADS,
            num_key_value_heads=HEADS // 2, merged_kv=True)


@pytest.mark.parametrize("kv_heads,out_dim", [(HEADS, None), (HEADS, HIDDEN), (HEADS // 2, None)])
def test_checkpoint_compatible_with_the_vit_pooler(kv_heads, out_dim):
    """Weights written by `ViTMultiHeadDotProductAttention` must load unchanged and agree."""
    cfg = vit_config(kv_heads)
    vit = ViTMultiHeadDotProductAttention(
        cfg, input_dim=POOL_DIM, query_dim=POOL_DIM, out_dim=-1 if out_dim is None else out_dim)
    ours = pooler("direct", merged_kv=False, out_dim=out_dim, kv_heads=kv_heads)
    ours.load_state_dict(vit.state_dict(), strict=True)
    query, to_pool, valid = pooled_batch()
    vit.eval()
    with torch.no_grad():
        torch.testing.assert_close(vit(query, to_pool, attn_mask=valid),
                                   ours(query, to_pool, attn_mask=valid), rtol=0, atol=1e-5)


def test_legacy_config_without_pooling_migrates_to_the_direct_implementation():
    legacy = OmegaConf.create(dict(
        image_projector="mlp", pooling_out_layer=False, vit_layers=[-3, -9],
        positional_embeddings=9, connector_dim=None, connector_heads=16))
    assert "pooling" not in legacy
    assert ConnectorConfig.update_legacy_settings(legacy).pooling == "attention_direct"


@pytest.mark.parametrize("retired", ["attention_vit", "attention"])
def test_retired_pooling_names_fail_loudly(retired):
    """These are deliberately not migrated, so they must raise rather than pick a pooler."""
    cfg = ConnectorConfig(**OmegaConf.to_object(ConnectorConfig.update_legacy_settings(
        OmegaConf.create(dict(pooling=retired, positional_embeddings=9, connector_dim=None,
                              pooling_out_layer=False, vit_layers=[-1])))))
    with pytest.raises(ValueError, match=retired):
        MolmoPointConnector(cfg, LlmConfig(), vit_config(), device="cpu")


@pytest.mark.parametrize("pooling", ["attention_direct", "attention_sdpa"])
def test_current_pooling_names_are_left_alone(pooling):
    cfg = OmegaConf.create(dict(pooling=pooling, positional_embeddings=9, connector_dim=None))
    assert ConnectorConfig.update_legacy_settings(cfg).pooling == pooling


@pytest.mark.parametrize("before", [
    dict(positional_embeddings=9),                          # no `compile_connector` key
    dict(positional_embeddings=9, compile_connector=None),  # wrote it explicitly, as v3 does
])
def test_configs_predating_pooling_get_compiled(before):
    """float32_attention is only free once the cast is fused, so turn compilation on."""
    cfg = ConnectorConfig.update_legacy_settings(OmegaConf.create(dict(before)))
    assert cfg.pooling == "attention_direct"
    assert cfg.compile_connector == "dynamic"


@pytest.mark.parametrize("existing", ["default", "dynamic"])
def test_an_explicit_compile_setting_is_never_overridden(existing):
    cfg = OmegaConf.create(dict(positional_embeddings=9, compile_connector=existing))
    assert ConnectorConfig.update_legacy_settings(cfg).compile_connector == existing


@pytest.mark.parametrize("pooling", ["attention_direct", "attention_sdpa"])
def test_a_config_that_named_its_pooling_keeps_its_compile_setting(pooling):
    """Only configs predating `pooling` are touched; one that named it said what it wanted."""
    cfg = OmegaConf.create(dict(pooling=pooling, positional_embeddings=9,
                                compile_connector=None))
    assert ConnectorConfig.update_legacy_settings(cfg).compile_connector is None


def test_new_configs_default_to_the_direct_implementation():
    assert ConnectorConfig().pooling == "attention_direct"
