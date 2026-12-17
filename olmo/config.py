from __future__ import annotations

import dataclasses
from enum import StrEnum
from typing import List, Optional, Iterable, Dict, Any, TypeVar, ClassVar, Union

try:
    from typing import dataclass_transform
except ImportError:
    from typing_extensions import dataclass_transform

import torch
import yaml
from olmo.io import PathOrStr
from omegaconf import DictConfig, OmegaConf, ListConfig

D = TypeVar("D")


REGISTRY: dict[str, type] = {}
"""Stores short names -> class types for subclass resolution"""


def resolve_dataset(dataset_name):
    if dataset_name in REGISTRY:
        return REGISTRY["dataset/" + dataset_name]()
    else:
        from olmo.data.get_dataset import get_dataset_config_by_name
        return get_dataset_config_by_name(dataset_name)


OmegaConf.register_new_resolver("get_dataset", resolve_dataset)


@dataclass_transform()
class BaseConfig:
    """Base for all our configurations"""

    def __init_subclass__(cls, **kwargs):
        return dataclasses.dataclass(cls)

    @classmethod
    def update_legacy_settings(cls, config: DictConfig) -> DictConfig:
        """Update legacy config settings with backwards-incompatible schema changes."""
        return config

    @classmethod
    def load(
        cls,
        path: PathOrStr,
        overrides: Optional[List[str]] = None,
        key: Optional[str] = None,
        validate_paths: bool = True,
    ) -> "BaseConfig":
        """Load from a YAML file, resolve registered subclasses, apply overrides."""
        schema = OmegaConf.structured(cls)
        if isinstance(path, DictConfig):
            raw = path
        else:
            raw = OmegaConf.load(str(path))
        if key is not None:
            raw = raw[key]

        raw = cls.update_legacy_settings(raw)
        _resolve_node(raw)
        conf = OmegaConf.merge(schema, raw)

        if overrides:
            conf = OmegaConf.merge(conf, OmegaConf.from_dotlist(overrides))

        return OmegaConf.to_object(conf)

    def save(self, path: PathOrStr) -> None:
        """Save to a YAML file."""
        cfg = OmegaConf.structured(self)
        with open(path, "w") as f:
            yaml.dump(OmegaConf.to_container(cfg, resolve=True, enum_to_str=True), f, sort_keys=False)

    def asdict(self, exclude: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        cfg = OmegaConf.structured(self)
        container = OmegaConf.to_container(cfg, resolve=True)
        if exclude:
            for key in exclude:
                container.pop(key, None)
        return container

    def __setattr__(self, key, value):
        # Make it impossible to add new attributes on accident, such as by mistyping a field name
        if any(key == f.name for f in dataclasses.fields(self)):
            super().__setattr__(key, value)
        else:
            raise AttributeError(f"Cannot add new attribute '{key}'")


class BasePolymorphicConfig(BaseConfig):
    """Base config for configs that can be polymorphic

    OmegaConf does not support polymorphism so we have our own registry/loader for it
    """

    subclass_type: ClassVar[Optional[str]] = None
    """Prefix to use for all subclass names"""

    _name: Optional[str] = dataclasses.field(init=False, default=None, repr=False)
    "name to use in class-resolution"

    @classmethod
    def get_default_name(cls):
        return cls.__name__

    def __init_subclass__(cls, name=None, **kwargs):
        if cls.subclass_type is not None:
            if name is None:
                name = cls.get_default_name()
            REGISTRY[cls.subclass_type + "/" + name] = cls
            cls._registry_name = cls.subclass_type + "/" + name
            # Default `_name` per subclass so it is set even if a `__post_init__` skips super()
            if "__annotations__" not in cls.__dict__:
                cls.__annotations__ = {}
            cls.__annotations__["_name"] = Optional[str]
            cls._name = dataclasses.field(init=False, default=cls._registry_name, repr=False)
        return dataclasses.dataclass(cls)

    def __post_init__(self):
        if not hasattr(self, "_registry_name"):
            raise ValueError("subclass_type not set")
        self._name = self._registry_name

    @classmethod
    def load(
        cls,
        path: PathOrStr,
        overrides: Optional[List[str]] = None,
        key: Optional[str] = None,
        validate_paths: bool = True,
        override_name: Optional[str] = None,
    ) -> "BaseConfig":
        """Load from a YAML file, resolve registered subclasses, apply overrides."""
        if isinstance(path, DictConfig):
            raw = path
        else:
            raw = OmegaConf.load(str(path))
        if key is not None:
            raw = raw[key]

        # For backwards compatibility with old model files
        if "model_name" in raw:
            raw["_name"] = cls.subclass_type + "/" + raw.pop("model_name")

        if override_name is not None:
            raw["_name"] = override_name
        name = raw["_name"]
        if name not in REGISTRY:
            raise ValueError(f"Unknown subclass name '{name}', make sure the class has been imported")
        resolved_class = REGISTRY[name]
        raw = resolved_class.update_legacy_settings(raw)
        _resolve_node(raw)
        schema = OmegaConf.structured(resolved_class)
        conf = OmegaConf.merge(schema, raw)

        if overrides:
            conf = OmegaConf.merge(conf, OmegaConf.from_dotlist(overrides))

        return OmegaConf.to_object(conf)


def _resolve_node(value, skip_keys=None):
    """Recursively resolve registered config nodes in `cfg` or `cfg` itself"""
    skip_keys = skip_keys or set()
    if isinstance(value, DictConfig):
        name = value.get("_name", None)
        if name is not None and name in REGISTRY:
            return OmegaConf.merge(OmegaConf.structured(REGISTRY[name]), value)
        elif name is not None:
            raise ValueError(f"Unknown subclass name '{name}', make sure the class has been imported")
        else:
            _resolve_children(value, skip_keys)
    elif isinstance(value, ListConfig):
        _resolve_children(value, skip_keys)
    return value


def _resolve_children(cfg, skip_keys: set[str] = None):
    """Recursively resolve any registered config nodes contained by `cfg`"""
    skip_keys = skip_keys or set()
    if isinstance(cfg, ListConfig):
        for i, value in enumerate(cfg):
            cfg[i] = _resolve_node(value, skip_keys)
    elif isinstance(cfg, DictConfig):
        for key in cfg:
            if key not in skip_keys:
                cfg[key] = _resolve_node(cfg[key], skip_keys)
    return cfg


class DType(StrEnum):
    """
    An enumeration of supported PyTorch data types.
    """

    float32 = "float32"
    bfloat16 = "bfloat16"
    float16 = "float16"

    @classmethod
    def from_pt(cls, dtype: torch.dtype) -> "DType":
        if dtype == torch.float32:
            return DType.float32
        elif dtype == torch.bfloat16:
            return DType.bfloat16
        elif dtype == torch.float16:
            return DType.float16
        else:
            raise NotImplementedError(dtype)

    def as_pt(self) -> torch.dtype:
        return getattr(torch, self)


