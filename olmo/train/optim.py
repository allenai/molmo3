import dataclasses
import logging
from abc import ABCMeta, abstractmethod
from dataclasses import dataclass, field
from math import cos, pi, sqrt
from typing import Any, Dict, List, Optional, Tuple, Union, ClassVar

import torch
import torch.nn as nn
from torch.optim import Optimizer

from olmo.config import BaseConfig, StrEnum, BasePolymorphicConfig
from olmo.torch_util import get_default_device

__all__ = [
    "Scheduler",
    "CosWithWarmup",
    "LinearWithWarmup",
    "InvSqrtWithWarmup",
    "WSDScheduler",
    "ConstantScheduler",
    "BoltOnWarmupScheduler",
]


log = logging.getLogger(__name__)


class OptimizerType(StrEnum):
    adamw = "adamw"


def _clean_param_name(name: str) -> str:
    return name.replace("_fsdp_wrapped_module.", "")


class OptimizerGroupConfig(BaseConfig):
    learning_rate: Optional[float] = None
    weight_decay: Optional[float] = None
    betas: Optional[Tuple[float, float]] = None
    eps: Optional[float] = None

    def params(self):
        return {k: v for k, v in dataclasses.asdict(self).items() if v is not None}


class OptimizerConfig(BaseConfig):
    PARAM_GROUP_FIELDS: ClassVar = ("sharded", "max_grad_norm", "param_names", "group_name")
    name: OptimizerType = OptimizerType.adamw
    default_group_config: OptimizerGroupConfig = field(default_factory=lambda: OptimizerGroupConfig(1e-4, 0.0, (0.9, 0.95), 1.0e-6))
    optimizer_group_configs: Dict[str, OptimizerGroupConfig] = field(default_factory=dict)
    metrics_log_interval: Optional[int] = -1
    """
    The interval with which to collect and log detailed parameter-specific metrics.
    This only applies when logging to W&B, since these metrics won't be logged to the console.
    If not set, defaults to the wandb `log_interval`
    """

    @classmethod
    def build_legacy(
        cls,
        name: OptimizerType = OptimizerType.adamw,
        learning_rate: float = 1.0e-4,
        weight_decay: float = 0.0,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1.0e-5,
        connector_learning_rate: Optional[float] = 1.0e-4,
        vit_learning_rate: Optional[float] = 1.0e-4,
        llm_learning_rate: Optional[float] = 1.0e-4,
        frame_selector_learning_rate: Optional[float] = 1.0e-4,
        connector_weight_decay: Optional[float] = 0.0,
        vit_weight_decay: Optional[float] = 0.0,
        llm_weight_decay: Optional[float] = 0.0,
        frame_selector_weight_decay: Optional[float] = 0.0,
        connector_betas: Tuple[float, float] = (0.9, 0.95),
        vit_betas: Tuple[float, float] = (0.9, 0.95),
        llm_betas: Tuple[float, float] = (0.9, 0.95),
        frame_selector_betas: Tuple[float, float] = (0.9, 0.95),
        connector_eps: Optional[float] = 1.0e-6,
        vit_eps: Optional[float] = 1.0e-6,
        llm_eps: Optional[float] = 1.0e-6,
        frame_selector_eps: Optional[float] = 1.0e-6,
        metrics_log_interval: Optional[int] = -1,
    ):
        """Alternative constructor that matches the old __init__ method"""
        return OptimizerConfig(
            name=name,
            optimizer_group_configs=dict(
                llm=OptimizerGroupConfig(
                    learning_rate=llm_learning_rate,
                    weight_decay=llm_weight_decay,
                    betas=llm_betas,
                    eps=llm_eps,
                ),
                connector=OptimizerGroupConfig(
                    learning_rate=connector_learning_rate,
                    weight_decay=connector_weight_decay,
                    betas=connector_betas,
                    eps=connector_eps,
                ),
                vit=OptimizerGroupConfig(
                    learning_rate=vit_learning_rate,
                    weight_decay=vit_weight_decay,
                    betas=vit_betas,
                    eps=vit_eps,
                ),
                frame_selector=OptimizerGroupConfig(
                    learning_rate=frame_selector_learning_rate,
                    weight_decay=frame_selector_weight_decay,
                    betas=frame_selector_betas,
                    eps=frame_selector_eps,
                )
            )
        )

    def get_initial_learning_rate(self, group_name) -> float:
        initial_lr = None
        if group_name in self.optimizer_group_configs:
            initial_lr = self.optimizer_group_configs[group_name].learning_rate
        if initial_lr is None:
            initial_lr = self.default_group_config.learning_rate
        return initial_lr

    def get_param_groups(self, model: nn.Module) -> List[Dict[str, Any]]:
        """
        Separate parameters into connector/vit/llm weight decay and non weight decay groups.
        """
        group_configs = []
        model_groups = model.get_parameter_groups()
        for name, parameters in model_groups.items():
            parameters = [p for p in parameters if p.requires_grad]
            if parameters:
                if name not in self.optimizer_group_configs:
                    raise ValueError(f"No optimizer setting for {name}")
                group_configs.append({
                    "group_name": name,
                    "params": parameters,
                    **self.optimizer_group_configs[name].params()
                })
        for k in self.optimizer_group_configs:
            if k not in model_groups and k not in ["frame_selector"]:
                log.warning(f"Give optimizer setting for {k}, but no parameters group for {k}")

        # Sanity check to make sure the parameters all covered
        param_names = {p: np for np, p in model.named_parameters() if p.requires_grad}
        params_found = set()
        for group_cfg in group_configs:
            if any(x in params_found for x in group_cfg["params"]):
                raise RuntimeError("A parameter appeared in multiple groups!")
            params_found.update(group_cfg["params"])
        for model_param, name in param_names.items():
            if model_param not in params_found:
                raise RuntimeError(f"model param {name} was not in any group")

        # Maybe split up groups if we are using weight decay on some of its params
        # Note its important to avoid creating empty optimizer groups since that will
        # trip up torch's distributed checkpointer
        non_weight_decay_params = set(model.get_non_weight_decay_params())
        param_groups = []
        for param_group in group_configs:
            params = param_group["params"]
            params.sort(key=lambda x: _clean_param_name(param_names[x]))
            if param_group.get("weight_decay", self.default_group_config.weight_decay) == 0:
                if len(params) > 0:
                    param_groups.append(param_group)
            else:
                no_wd_params = [p for p in params if p in non_weight_decay_params]
                wd_params = [p for p in params if p not in non_weight_decay_params]
                if len(wd_params) > 0:
                    param_groups.append(dict(param_group, params=wd_params))
                if len(no_wd_params) > 0:
                    param_groups.append(dict(param_group, params=no_wd_params, weight_decay=0))
        return param_groups

    def build_optimizer(self, model: nn.Module) -> Optimizer:
        param_groups = self.get_param_groups(model)

        log.info(f"Constructing optimizer with {len(param_groups)} param groups")
        if self.name == OptimizerType.adamw:
            return torch.optim.AdamW(
                param_groups,
                lr=self.default_group_config.learning_rate,
                betas=self.default_group_config.betas,
                weight_decay=self.default_group_config.weight_decay,
                eps=self.default_group_config.eps,
            )
        else:
            raise NotImplementedError


class SchedulerUnits(StrEnum):
    steps = "steps"
    tokens = "tokens"


class Scheduler(BasePolymorphicConfig):
    subclass_type: ClassVar[str] = "scheduler"

    # NOTE: these fields are not given default values because otherwise dataclasses complains
    # about how the scheduler subclasses are defined.
    units: SchedulerUnits = SchedulerUnits.steps
    warmup_min_lr: Optional[float] = None

    @abstractmethod
    def get_lr(self, initial_lr: float, step: int, max_steps: int) -> float:
        raise NotImplementedError

    def _linear_warmup(self, initial_lr: float, step: int, warmup_steps: int = 2000) -> float:
        warmup_min_lr = self.warmup_min_lr if self.warmup_min_lr is not None else initial_lr * 0.10
        assert 0 <= warmup_min_lr < initial_lr
        return warmup_min_lr + (initial_lr - warmup_min_lr) * min(step, warmup_steps) / warmup_steps


class CosWithWarmup(Scheduler):
    warmup_steps: int = 0
    alpha_f: float = 0.1
    t_max: Optional[int] = None

    def get_lr(self, initial_lr: float, step: int, max_steps: int) -> float:
        max_steps = max_steps if self.t_max is None else self.t_max
        eta_min = initial_lr * self.alpha_f
        if step < self.warmup_steps:
            return self._linear_warmup(initial_lr, step, self.warmup_steps)
        elif step >= max_steps:
            return eta_min
        else:
            step = step - self.warmup_steps
            max_steps = max_steps - self.warmup_steps
            return eta_min + (initial_lr - eta_min) * (1 + cos(pi * step / max_steps)) / 2


class LinearWithWarmup(Scheduler):
    warmup_steps: int = 0
    alpha_f: float = 0.1
    t_max: Optional[int] = None

    def get_lr(self, initial_lr: float, step: int, max_steps: int) -> float:
        max_steps = max_steps if self.t_max is None else self.t_max
        eta_min = initial_lr * self.alpha_f
        if step < self.warmup_steps:
            return self._linear_warmup(initial_lr, step, self.warmup_steps)
        elif step >= max_steps:
            return eta_min
        else:
            step = step - self.warmup_steps
            max_steps = max_steps - self.warmup_steps
            return initial_lr - (initial_lr - eta_min) * (step / max_steps)


class InvSqrtWithWarmup(Scheduler):
    warmup_steps: int = 0

    def get_lr(self, initial_lr: float, step: int, max_steps: int) -> float:
        if step < self.warmup_steps:
            return self._linear_warmup(initial_lr, step, self.warmup_steps)
        del max_steps
        return initial_lr * sqrt(self.warmup_steps / max(self.warmup_steps, step))


class WSDScheduler(Scheduler):
    """Warmup-Stable-Decay scheduler.

    Linearly warms up to `initial_lr`, holds constant, then decays with a
    cosine curve to `alpha_f * initial_lr` over the final `decay_steps` steps.
    """
    warmup_steps: int = 0
    decay_steps: int = 1000
    alpha_f: float = 0.1

    def get_lr(self, initial_lr: float, step: int, max_steps: int) -> float:
        eta_min = initial_lr * self.alpha_f
        decay_start = max_steps - self.decay_steps
        if step < self.warmup_steps:
            return self._linear_warmup(initial_lr, step, self.warmup_steps)
        elif step < decay_start:
            return initial_lr
        elif step >= max_steps:
            return eta_min
        else:
            t = step - decay_start
            return eta_min + (initial_lr - eta_min) * (1 + cos(pi * t / self.decay_steps)) / 2


class ConstantScheduler(Scheduler):
    def get_lr(self, initial_lr: float, step: int, max_steps: int) -> float:
        del step, max_steps
        return initial_lr


class BoltOnWarmupScheduler(Scheduler):
    inner: Scheduler = field(default_factory=ConstantScheduler)
    warmup_start: int = 0
    warmup_end: int = 0

    @classmethod
    def wrap(cls, scheduler: Scheduler, warmup_start: int, warmup_end: int) -> "BoltOnWarmupScheduler":
        return cls(
            inner=scheduler,
            warmup_start=warmup_start,
            warmup_end=warmup_end,
            warmup_min_lr=None,
        )

    def get_lr(self, initial_lr: float, step: int, max_steps: int) -> float:
        if step < self.warmup_start:
            return 0.0
        if step < self.warmup_end:
            lr_at_intercept = self.inner.get_lr(initial_lr, self.warmup_end, max_steps)
            return lr_at_intercept * (step - self.warmup_start) / (self.warmup_end - self.warmup_start)
        else:
            return self.inner.get_lr(initial_lr, step, max_steps)


def build_scheduler_legacy(
    t_warmup: Union[int, float] = 100,
    t_max: Optional[Union[int, float]] = None,
    alpha_f: float = 0.1,
    connector_t_warmup: Union[int, float] = 200,
    vit_t_warmup: Union[int, float] = 200,
    llm_t_warmup: Union[int, float] = 200,
    frame_selector_t_warmup: Union[int, float] = 200,
    temporal_token_scorer_t_warmup: Union[int, float] = 200,
    warmup_min_lr: Optional[float] = None,
):
    return dict(
        connector=CosWithWarmup(
            warmup_steps=int(connector_t_warmup),
            alpha_f=alpha_f,
            t_max=None if t_max is None else int(t_max),
            warmup_min_lr=warmup_min_lr,
        ),
        vit=CosWithWarmup(
            warmup_steps=int(vit_t_warmup),
            alpha_f=alpha_f,
            t_max=None if t_max is None else int(t_max),
            warmup_min_lr=warmup_min_lr,
        ),
        llm=CosWithWarmup(
            warmup_steps=int(llm_t_warmup),
            alpha_f=alpha_f,
            t_max=None if t_max is None else int(t_max),
            warmup_min_lr=warmup_min_lr,
        ),
        frame_selector=CosWithWarmup(
            warmup_steps=int(frame_selector_t_warmup),
            alpha_f=alpha_f,
            t_max=None if t_max is None else int(t_max),
            warmup_min_lr=warmup_min_lr,
        ),
        temporal_token_scorer=CosWithWarmup(
            warmup_steps=int(temporal_token_scorer_t_warmup),
            alpha_f=alpha_f,
            t_max=None if t_max is None else int(t_max),
            warmup_min_lr=warmup_min_lr,
        )
    )


# This method exists to be backwards compatible with the old config class that we used to use
def SchedulerConfig(name="cosine_with_warmup", units=SchedulerUnits.steps, **kwargs):
    assert name == "cosine_with_warmup"
    return build_scheduler_legacy(**kwargs)
