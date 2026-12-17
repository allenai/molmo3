"""GUI click evals can render under the "pointing" style the GUI-synthetic training rows use."""
import numpy as np
import pytest

from olmo.data.data_formatter import DataFormatter
from olmo.data.get_dataset import get_dataset_config_by_name

V2_RAW = dict(instruction="the OK button", img_filename="a.png", kind="web", bbox=[0, 0, 1, 1],
              data_type="text", data_source="x")


def _rendered_prompt(cfg) -> str:
    ex = cfg.format_example(dict(V2_RAW), np.random.RandomState(0), "validation")
    ex.pop("image")
    formatter = DataFormatter(prompt_templates="none", system_prompt="style_and_length_v3")
    msgs, _ = formatter._format_example(None, ex, False, True, np.random.RandomState(0))
    return msgs[0].content.text


@pytest.mark.parametrize("task,style,prefix", [
    ("screen_spot_v2_click", "user_qa", "user_qa: Click the OK button"),
    ("screen_spot_v2_click_pointing", "pointing", "pointing: Click the OK button"),
])
def test_screen_spot_v2_prefix(task, style, prefix):
    cfg = get_dataset_config_by_name(task)
    assert cfg.style == style and cfg.prompt == "click"
    assert _rendered_prompt(cfg) == prefix


@pytest.mark.parametrize("task", [
    "screen_spot_v2_click_pointing", "screen_spot_pro_click_pointing", "screen_spot_pro_pointing",
    "os_worldg_none_pointing",
])
def test_pointing_task_names_round_trip(task):
    cfg = get_dataset_config_by_name(task)
    assert cfg.style == "pointing"
    assert get_dataset_config_by_name(cfg.name) == cfg


@pytest.mark.parametrize("task,name", [
    ("screen_spot_v2_click", "screen_spot_v2"), ("screen_spot_pro_click", "screen_spot_pro_click"),
    ("os_worldg", "os_worldg"),
])
def test_default_names_unchanged(task, name):
    cfg = get_dataset_config_by_name(task)
    assert cfg.style == "user_qa" and cfg.name == name
