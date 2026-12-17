from dataclasses import field
from enum import StrEnum
from io import StringIO
from typing import Optional, ClassVar

import pytest
import yaml
from omegaconf import OmegaConf

from olmo.config import BaseConfig, BasePolymorphicConfig, DType, REGISTRY, _resolve_children
from olmo.data.academic_datasets_manual import ChartQaConfig
from olmo.data.data_loader import DataLoaderConfig, SubMixture, DatasetWithArgs
from olmo.eval.generation_evaluator import GenerationEvaluatorConfig
from olmo.eval.model_evaluator import ModelEvaluatorConfig, TaskEvaluatorConfig
from olmo.eval.predictions_evaluator import SavePredictions
from olmo.models.molmo.molmo import MolmoConfig
from olmo.train.trainer_config import TrainConfig
from olmo.util import import_configs


# ── Minimal configs used across tests ────────────────────────────────────────

class Color(StrEnum):
    red = "red"
    green = "green"
    blue = "blue"


class SimpleConfig(BaseConfig):
    x: int = 0
    label: str = "default"
    color: Color = Color.red
    dtype: DType = DType.float32
    optional_val: Optional[int] = None


class NestedConfig(BaseConfig):
    inner: SimpleConfig = field(default_factory=SimpleConfig)
    count: int = 5


# ── Polymorphic hierarchy ─────────────────────────────────────────────────────

class ShapeConfig(BasePolymorphicConfig):
    subclass_type: ClassVar[str] = "shape"
    area: float = 0.0


class CircleConfig(ShapeConfig):
    radius: float = 1.0


class RectangleConfig(ShapeConfig):
    width: float = 2.0
    height: float = 3.0


class SquareConfig(ShapeConfig):
    side: float = 1.0

    def __post_init__(self):
        assert self.side > 0


# ── BaseConfig tests ──────────────────────────────────────────────────────────

class TestBaseConfig:
    def test_save_load_roundtrip(self, tmp_path):
        cfg = SimpleConfig(x=42, label="test", color=Color.green)
        path = tmp_path / "cfg.yaml"
        cfg.save(path)
        loaded = SimpleConfig.load(path)
        assert loaded.x == 42
        assert loaded.label == "test"
        assert loaded.color == Color.green

    def test_load_with_overrides(self, tmp_path):
        cfg = SimpleConfig(x=1)
        path = tmp_path / "cfg.yaml"
        cfg.save(path)
        loaded = SimpleConfig.load(path, overrides=["x=99"])
        assert loaded.x == 99

    def test_load_with_enum_override(self, tmp_path):
        cfg = SimpleConfig(dtype=DType.float32)
        path = tmp_path / "cfg.yaml"
        cfg.save(path)
        loaded = SimpleConfig.load(path, overrides=["dtype=bfloat16"])
        assert loaded.dtype == DType.bfloat16

    def test_nested_roundtrip(self, tmp_path):
        inner = SimpleConfig(x=10, label="inner", color=Color.green)
        cfg = NestedConfig(inner=inner, count=3)
        path = tmp_path / "nested.yaml"
        cfg.save(path)
        loaded = NestedConfig.load(path)
        assert loaded.inner.x == 10
        assert loaded.inner.label == "inner"
        assert loaded.inner.color == Color.green
        assert loaded.count == 3

    def test_saved_yaml_is_readable_by_pyyaml(self, tmp_path):
        """yaml.safe_load should parse saved configs without error."""
        cfg = SimpleConfig(x=5, dtype=DType.bfloat16)
        path = tmp_path / "cfg.yaml"
        cfg.save(path)
        with open(path) as f:
            data = yaml.safe_load(f)
        assert data["x"] == 5
        assert data["dtype"] == "bfloat16"


# ── BasePolymorphicConfig tests ───────────────────────────────────────────────

class TestBasePolymorphicConfig:
    def test_subclasses_registered(self):
        assert "shape/CircleConfig" in REGISTRY
        assert "shape/RectangleConfig" in REGISTRY

    def test_name_set_on_instantiation(self):
        cfg = CircleConfig()
        assert cfg._name == "shape/CircleConfig"

    def test_name_set_when_post_init_skips_super(self, tmp_path):
        cfg = SquareConfig(side=2.0)
        assert cfg._name == "shape/SquareConfig"
        path = tmp_path / "square.yaml"
        cfg.save(path)
        assert isinstance(ShapeConfig.load(path), SquareConfig)

    def test_name_not_an_init_field(self):
        """A second `@dataclass` pass on a registered class makes `_name` an init field
        missing from `__init__`, which breaks `OmegaConf.to_object`"""
        import dataclasses
        from olmo.data.academic_datasets import MMSIBenchConfig
        import_configs()
        bad = [k for k, c in REGISTRY.items()
               if dataclasses.is_dataclass(c) and c.__dataclass_fields__["_name"].init]
        assert bad == []

        cfg = MMSIBenchConfig(format="short_answer")
        restored = OmegaConf.to_object(OmegaConf.create(DatasetWithArgs(dataset=cfg)))
        assert restored.dataset == cfg

    def test_circle_save_load_roundtrip(self, tmp_path):
        cfg = CircleConfig(radius=5.0)
        path = tmp_path / "circle.yaml"
        cfg.save(path)
        loaded = ShapeConfig.load(path)
        assert isinstance(loaded, CircleConfig)
        assert loaded.radius == 5.0

    def test_rectangle_save_load_roundtrip(self, tmp_path):
        cfg = RectangleConfig(width=4.0, height=7.0)
        path = tmp_path / "rect.yaml"
        cfg.save(path)
        loaded = ShapeConfig.load(path)
        assert isinstance(loaded, RectangleConfig)
        assert loaded.width == 4.0
        assert loaded.height == 7.0

    def test_load_resolves_to_correct_subclass(self, tmp_path):
        circle = CircleConfig(radius=2.0)
        path = tmp_path / "shape.yaml"
        circle.save(path)
        loaded = ShapeConfig.load(path)
        assert type(loaded) is CircleConfig

    def test_shared_field_preserved(self, tmp_path):
        cfg = CircleConfig(area=31.4, radius=10.0)
        path = tmp_path / "circle.yaml"
        cfg.save(path)
        loaded = ShapeConfig.load(path)
        assert loaded.area == pytest.approx(31.4)

    def test_save_no_python_tags(self, tmp_path):
        cfg = CircleConfig(radius=3.0)
        path = tmp_path / "circle.yaml"
        cfg.save(path)
        content = path.read_text()
        assert "!!python" not in content

    def test_name_field_written_to_yaml(self, tmp_path):
        cfg = CircleConfig()
        path = tmp_path / "circle.yaml"
        cfg.save(path)
        with open(path) as f:
            data = yaml.safe_load(f)
        assert data["_name"] == "shape/CircleConfig"

    def test_load_unknown_name_raises(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text("_name: shape/UnknownShape\narea: 1.0\n")
        with pytest.raises(ValueError, match="Unknown subclass name"):
            ShapeConfig.load(bad)

    def test_load_with_overrides(self, tmp_path):
        cfg = CircleConfig(radius=1.0)
        path = tmp_path / "circle.yaml"
        cfg.save(path)
        loaded = ShapeConfig.load(path, overrides=["radius=99.0"])
        assert loaded.radius == pytest.approx(99.0)


class TestEndToEnd:

    def test_task_evaluator(self):
        cfg = ModelEvaluatorConfig(
            evaluations=[GenerationEvaluatorConfig(
                max_examples=1000,
                device_batch_size=12,
                evaluators=[SavePredictions()],
                use_default_evaluator=True,
                label="",
                data=DataLoaderConfig(dataset="", seed=42),
                console_log_interval=4,
                include_image=True,
            )],
            load_path="",
            console_log_interval=5,
            beaker_log_interval=5,
            precision="amp_bf16",
            pbar=False,
            fsdp=None,
            skip_if_metrics_cached=True,
            save_dir=None,
            save_to_checkpoint_dir=True,
        )
        assert isinstance(cfg.evaluations[0], TaskEvaluatorConfig)

    def test_load_train_config(self):
        schema = OmegaConf.structured(TrainConfig)
        expected = TrainConfig(
            model=MolmoConfig(),
            data=DataLoaderConfig(multi_level_mixture=[
                SubMixture(1, [DatasetWithArgs(ChartQaConfig())]),
                SubMixture(1, [DatasetWithArgs(ChartQaConfig())])
            ], seed=4, split="train"),
            eval_on=()
        )
        import_configs()
        yaml = OmegaConf.to_yaml(OmegaConf.structured(expected))
        raw2 = OmegaConf.load(StringIO(yaml))
        cfg = TrainConfig.load(raw2)
        # Compare with `structured` so things list/tuple mis-matches get accepted
        assert OmegaConf.structured(expected) == OmegaConf.structured(cfg)

    def test_load_legacy_train_config(self):
        """Configs saved with the removed parallelism/CP/dead fields still load"""
        from olmo.models.molmo2.molmo2 import Molmo2Config
        import_configs()
        expected = TrainConfig(
            model=Molmo2Config(),
            data=DataLoaderConfig(dataset="chart_qa", seed=4, split="train"),
            eval_on=()
        )
        raw = OmegaConf.load(StringIO(OmegaConf.to_yaml(OmegaConf.structured(expected))))
        raw.parallelism = dict(
            context_parallel_config=dict(degree=1, load_balancer="ulysses", attention_type="ulysses"),
            tensor_parallel_config=dict(degree=1),
            data_parallel_config=dict(subset="fsdp"),
        )
        raw.multi_component_grad_norm = True
        raw.saliency_score_loss_wt = None
        raw.frame_score_loss_wt = None
        raw.frame_score_loss_type = "mse"
        raw.frame_score_loss_target = 0.7
        raw.fsdp = dict(raw.fsdp, use_orig_params=True, wrapping_strategy=None,
                        sharding_strategy="FULL_SHARD", hybrid_sharding_num_model_replicas=None)
        raw.wandb = dict(project="p", log_artifacts=False)
        raw.model.cp_enabled = False
        raw.model.apply_cp_to_vision_backbone = False
        cfg = TrainConfig.load(raw)
        expected.wandb = cfg.wandb
        assert OmegaConf.structured(expected) == OmegaConf.structured(cfg)


@pytest.mark.parametrize("aux,expected", [(True, 2e-4), (False, 0.0)])
def test_legacy_loss_settings_keep_the_z_loss(aux, expected):
    raw = OmegaConf.create(dict(softmax_auxiliary_loss=aux, softmax_auxiliary_loss_scale=2e-4,
                                fused_loss=None, compile_loss=True))
    loss = TrainConfig.update_legacy_settings(raw)["default_loss_fn"]
    assert loss.z_loss == expected and loss.fused_loss is False and loss.compile is True
    assert "softmax_auxiliary_loss" not in raw
