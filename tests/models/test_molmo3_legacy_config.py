import pytest
from omegaconf import OmegaConf

from olmo.models.molmo3.molmo3 import Molmo3Config

from .test_dynamic_resolution_molmo3 import small_model_config


def _saved(**extra):
    cfg = OmegaConf.create(OmegaConf.to_container(
        OmegaConf.structured(small_model_config("overlap-and-resize-c2")), resolve=True))
    for k, v in extra.items():
        cfg[k] = v
    return cfg


def test_checkpoints_saved_with_the_mask_diffusion_gate_off_still_load():
    cfg = Molmo3Config.update_legacy_settings(_saved(mask_diffusion_gate=False))
    assert "mask_diffusion_gate" not in cfg
    OmegaConf.merge(OmegaConf.structured(Molmo3Config), cfg)


def test_checkpoints_that_used_the_mask_diffusion_gate_are_refused():
    with pytest.raises(AssertionError):
        Molmo3Config.update_legacy_settings(_saved(mask_diffusion_gate=True))


def test_building_the_preprocessor_leaves_the_config_unchanged():
    """A resumed run compares its config to the saved one, which is written after this build."""
    cfg = small_model_config("overlap-and-resize-c2")
    cfg.mm_preprocessor.grounding.patch_location = 0
    cfg.data_formatter.zero_points_as_empty_list = False
    cfg = Molmo3Config.load(OmegaConf.create(OmegaConf.to_container(OmegaConf.structured(cfg))))
    fresh = OmegaConf.to_yaml(OmegaConf.structured(cfg))
    cfg.build_preprocessor(for_inference=False, is_training=True, max_seq_len=256)
    assert OmegaConf.to_yaml(OmegaConf.structured(cfg)) == fresh
