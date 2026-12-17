"""DataFormatter.prompt_version, the Molmo2 legacy default, and 3D-points article stripping"""
import pytest
from omegaconf import OmegaConf

from olmo.data.data_formatter import GENERAL_PROMPTS_V1, DataFormatter
from olmo.data.molmo2_prompts import GENERAL_PROMPTS_MOLMO2
from olmo.models.molmo2.molmo2 import Molmo2Config

TRACK = "video_point_track_per_frame"


def test_prompt_versions():
    assert DataFormatter().prompts is GENERAL_PROMPTS_V1
    molmo2 = DataFormatter(prompt_version="molmo2").prompts
    assert molmo2[TRACK] == GENERAL_PROMPTS_MOLMO2[TRACK]
    assert any("t id x y" in t for t in molmo2[TRACK])
    assert not any("t id x y" in t for t in GENERAL_PROMPTS_V1[TRACK])
    # styles Molmo2 never had fall back to the current templates
    missing = next(k for k in GENERAL_PROMPTS_V1 if k not in GENERAL_PROMPTS_MOLMO2)
    assert molmo2[missing] == GENERAL_PROMPTS_V1[missing]
    with pytest.raises(ValueError):
        DataFormatter(prompt_version="nope").prompts


@pytest.mark.parametrize("saved,expected", [(None, "molmo2"), ("molmo3", "molmo3")])
def test_molmo2_legacy_configs_use_molmo2_prompts(saved, expected):
    # a saved config loads as a plain DictConfig
    config = OmegaConf.create(OmegaConf.to_yaml(OmegaConf.structured(Molmo2Config())))
    if saved is None:
        del config.data_formatter["prompt_version"]
    else:
        config.data_formatter.prompt_version = saved
    assert Molmo2Config.update_legacy_settings(config).data_formatter.prompt_version == expected


