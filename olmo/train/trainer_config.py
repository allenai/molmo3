from __future__ import annotations

import logging
from dataclasses import field
from typing import (
    Dict,
    List,
    Optional,
    TypeVar,
    Union
)

import omegaconf
import torch
from omegaconf import DictConfig, ListConfig
from torch.distributed import init_device_mesh, DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy

from olmo.config import BaseConfig, StrEnum, REGISTRY
from olmo.data.data_loader import DataLoaderConfig
from olmo.eval.generation_evaluator import GenerationEvaluatorConfig
from olmo.eval.loss_evaluator import LossEvaluatorConfig
from olmo.exceptions import OLMoConfigurationError
from olmo.models.model_config import BaseModelConfig
from olmo.nn.cross_entropy_loss import CrossEntropyLossConfig
from olmo.torch_util import get_local_world_size, get_world_size
from olmo.train.checkpointer import CheckpointerConfig
from olmo.train.optim import OptimizerConfig, Scheduler

__all__ = [
    "SpeedMonitorConfig",
    "WandbConfig",
    "CompilerConfig",
    "WandbConfig",
    "FSDPPrecision",
    "FSDPConfig",
]

C = TypeVar("C", bound="BaseConfig")
D = TypeVar("D", bound="DictConfig|ListConfig")


log = logging.getLogger("trainer")


class WandbConfig(BaseConfig):
    project: Optional[str] = None
    entity: Optional[str] = "ai2-llm"
    group: Optional[str] = None
    name: Optional[str] = None
    tags: Optional[List[str]] = ("watching",)
    rank_zero_only: bool = True
    log_interval: int = 1
    allow_resume: bool = False
    allow_fork: bool = False
    finish_on_sigterm: bool = False


class SpeedMonitorConfig(BaseConfig):
    window_size: int = 100


class CompilerConfig(BaseConfig):
    mode: Optional[str] = "default"
    """
    The mode to compile the model in. At the moment this can be "default",
    "reduce-overhead" (useful for smaller models/batches), or "max-autotune"
    (the fastest for larger models, but takes a long time to compile).
    """

    dynamic: bool = False

    backend: str = "inductor"
    """
    The backend to use.
    """

    def compile_args(self):
        return self.asdict()


class ShardMode(StrEnum):
    """How one part of the model is distributed under FSDP2"""

    full = "full"
    """Shard across every rank. Least memory, an all-gather per step that crosses nodes."""

    node = "node"
    """Shard within a node, replicate across nodes (classic HSDP). All-gathers stay on NVLink and
    only the gradient all-reduce crosses nodes; costs one copy of the parameters per node."""

    ddp = "ddp"
    """Replicate everywhere (a shard group of one)."""


_SHARD_MESHES: Dict[tuple, DeviceMesh] = {}
"""Device meshes are process-global and each `init_device_mesh` builds fresh NCCL process groups,
so the LLM and ViT must share one object when they ask for the same mode rather than building two
equivalent meshes."""


class FSDPPrecision(StrEnum):
    pure = "pure"
    """
    Equivalent to :class:`torch.distributed.fsdp.MixedPrecision` with ``param_dtype``, ``reduce_dtype``,
    and ``buffer_dtype`` all set to the autocast precision data type.
    """

    mixed = "mixed"
    """
    Equivalent to :class:`torch.distributed.fsdp.MixedPrecision` with ``param_dtype``, and ``buffer_dtype``
    set to the autocast precision data type, while ``reduce_dtype`` is set to fp32.
    """

    float = "float"


class CheckpointType(StrEnum):
    sharded = "sharded"
    unsharded = "unsharded"
    sharded_ephemeral = "sharded_ephemeral"


class DDPConfig(BaseConfig):
    skip_all_reduce_unused_params: bool = True
    find_unused_parameters: bool = False
    static_graph: bool = True


class FSDPConfig(BaseConfig):
    fsdp2: bool = True

    precision: FSDPPrecision = FSDPPrecision.pure

    llm_sharding: ShardMode = ShardMode.full
    """how to shard the LLM. See `ShardMode`."""

    vit_sharding: ShardMode = ShardMode.full
    """how to shard the ViT and connector"""

    reshard_after_forward: Optional[Union[bool, int]] = None
    """reshard_after_forward FSDP2 arg"""

    def _shard_mesh(self, mode: "ShardMode") -> Optional[DeviceMesh]:
        """The device mesh for a sharding mode, or None to use `fully_shard`'s default.

        `full` returns None deliberately rather than an equivalent 1-D mesh, so runs that do not
        ask for anything take exactly the code path they took before.
        """
        world = get_world_size()
        if mode == ShardMode.full:
            return None
        key = (mode, world, get_local_world_size())
        if key in _SHARD_MESHES:
            return _SHARD_MESHES[key]
        if mode == ShardMode.ddp:
            # Shard over a group of one: parameters stay whole and gradients are all-reduced
            # across the replicate dim, which is DDP, but every parameter is still a DTensor.
            mesh = init_device_mesh("cuda", (world, 1), mesh_dim_names=("replicate", "shard"))
            _SHARD_MESHES[key] = mesh
            return mesh
        if mode == ShardMode.node:
            local = get_local_world_size()
            if world % local != 0:
                raise OLMoConfigurationError(
                    f"world size {world} is not a multiple of local world size {local}, "
                    f"so it cannot be split into whole nodes")
            mesh = init_device_mesh("cuda", (world // local, local),
                                    mesh_dim_names=("replicate", "shard"))
            _SHARD_MESHES[key] = mesh
            return mesh
        raise NotImplementedError(mode)

    def get_fsd2_args(self, autocast_precision) -> Dict:
        if self.precision == FSDPPrecision.pure:
            mp = MixedPrecisionPolicy(
                param_dtype=autocast_precision,
                reduce_dtype=autocast_precision,
            )
        elif self.precision == FSDPPrecision.mixed:
            mp = MixedPrecisionPolicy(
                param_dtype=autocast_precision,
                reduce_dtype=torch.float32,
            )
        elif self.precision == FSDPPrecision.float:
            mp = MixedPrecisionPolicy(
                param_dtype=torch.float32,
                reduce_dtype=torch.float32,
            )
        else:
            raise NotImplementedError(f"{self.precision}")
        args = dict(mp_policy=mp)
        if self.reshard_after_forward is not None:
            args["reshard_after_forward"] = self.reshard_after_forward
        if self.llm_sharding != ShardMode.full or self.vit_sharding != ShardMode.full:
            args["llm_mesh"] = self._shard_mesh(self.llm_sharding)
            args["vit_mesh"] = self._shard_mesh(self.vit_sharding)
        return args


class BatchDivisor(StrEnum):
    global_batch = "global_batch"
    global_batch_average = "global_batch_average"
    device_batch = "device_batch"


class RuntimeData(BaseConfig):
    args: str
    hostname: str
    date: str
    world_size: int
    resuming_from: Optional[str]
    beaker_experiment_id: Optional[str]
    beaker_experiment_url: Optional[str]
    wandb_id: Optional[str]
    wandb_url: Optional[str]


class InfEvalConfig(BaseConfig):
    distributed: bool = False
    offload_model: bool = False
    offload_optim: bool = False


class TrainConfig(BaseConfig):
    """
    OLMo training configuration.
    """

    run_name: Optional[str] = None
    """
    Run name, used when logging 
    """

    model: BaseModelConfig = omegaconf.MISSING
    """
    Model to train
    """

    seed: int = 6198
    """
    Used to seed all initial RNG states.
    """

    epoch: Optional[int] = None
    """
    Increment this when starting a new epoch.
    """

    dry_run: bool = False
    """
    If ``True``, don't actually train.
    """

    ft_llm: bool = True
    """
    Tune the LLM parameters
    """

    ft_vit: bool = True
    """
    Tune the image encoder parameters
    """

    ft_connector: bool = True
    """
    Tune the V/L connector parameters
    """

    # Do we fine-tune the input/output embeddings
    ft_embedding: str = "lm_head"
    """
    Tune the embedding layers
    """

    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    """
    Optimizer configuration.
    """

    scheduler: Optional[Dict[str, Scheduler]] = None
    """
    Learning rate scheduler configuration, in the form of optimizer group name -> scheduler
    """

    data: DataLoaderConfig = field(default_factory=DataLoaderConfig)
    """
    Training data configuration.
    """

    restore_dataloader: bool = True
    """
    When resuming, restore the data loader to where it left off.
    If you restarting in order to train on a different dataset, set this to ``False``.
    """

    fast_forward_batches: Optional[int] = None
    """
    When resuming, use this to fast-forward the dataloader beyond the last checkpoint.
    """

    evaluators: List[LossEvaluatorConfig] = field(default_factory=list)
    """
    Evaluation configurations.
    """

    eval_interval: int = 1000
    """
    How often (in terms of batches) to run evaluations.
    """

    inf_evaluators: List[GenerationEvaluatorConfig] = field(default_factory=list)
    """
    Inference Evaluation configurations.
    """

    inf_eval_interval: Optional[int] = -1
    """
    How often (in terms of batches) to run inference evaluations
    """

    save_inloop_predictions: bool = True
    """
    Save inloop prediction into a json file in the save_folder
    """

    eval_on_last_step: bool = True
    """Always run evaluations at the last step, if false never eval on the last step"""

    eval_on_load: bool = False
    """
    When resuming from a checkpoint, run the evaluation loop right away.
    """

    eval_on: List[int] = ()
    """
    Runs evals on these steps as well as every `eval_interval` steps
    """

    save_folder: Optional[str] = "./"
    """
    The directory to save checkpoints to.
    """

    reset_parameters: bool = False

    allow_shape_mismatch: bool = False
    """Keep the initialized value for checkpoint keys whose shape disagrees, instead of
    erroring. Only for an expected redefined head -- otherwise a real config error goes quiet."""

    checkpointer_config: CheckpointerConfig = field(default_factory=CheckpointerConfig)
    """Checkpointing configuration."""

    canceled_check_interval: int = 50
    """
    How often (in batches) to check if the run has been canceled or reached its time limit.
    """

    save_interval: int = 1000
    """
    How often (in terms of steps) to save sharded training state checkpoints.
    """

    save_at: Optional[int] = None

    save_final_optim: bool = True
    """
    Save the final optimizer state
    """

    save_num_checkpoints_to_keep: int = -1
    """
    How many sharded checkpoints to keep.
    """

    save_final_unsharded_checkpoint: bool = False
    """Save an unsharded checkpoint at the end of training"""

    save_interval_ephemeral: Optional[int] = None
    """
    How often (if at all) to save ephemeral sharded checkpoints. These checkpoints are the same
    as those saved every `save_interval` except that at most only the most recent one of these is kept.
    This is useful when you want to checkpoint often for restarts in case of failures, but don't
    want to keep the majority of these checkpoints.

    For example, suppose you want to keep your checkpoints at every 1000 steps, but you also want to save
    a temporary checkpoint every 100 steps in case your job fails. In that case you would
    set `save_interval=1000` and `save_interval_ephemeral=100`.
    """

    save_overwrite: bool = False
    """
    If ``True``, overwrite existing files
    """

    load_path: Optional[str] = None
    """
    The path to a sharded or unsharded checkpoint to start from.
    """

    reset_optimizer_state: bool = False
    """
    Don't load try and load optimizer state from `load_path`
    """

    reset_trainer_state: bool = False
    """
    Don't load and load train state from `load_path`
    """

    initial_model_checkpoint: Optional[str] = None
    """
    Path to a checkpoint to use to initialize the model from, overriden by `load_path`
    """

    allow_resume: bool = False
    """
    Try to resume training if a checkpoint already exists in the checkpoint directory
    """

    max_duration: Union[int, str] = 10000
    """
    How long to train for.

    If specified without a unit (the default), the units are assumed to be steps.
    You can also specify this in terms of tokens, for example: `max_duration="2e12T"` means train until
    2 trillion tokens.
    """

    global_train_batch_size: int = 512
    """
    The effective global batch size.
    """

    device_train_microbatch_size: int = 16
    """
    The number of instances passed to the model in a single forward-backward pass. You should set
    this as large as you can based on available GPU memory.
    """

    max_grad_norm: Optional[float] = None
    """
    Clip gradient norms to this value if set.
    """

    batch_divisor: Optional[BatchDivisor] = BatchDivisor.global_batch
    """
    How loss is normalized in distributed settings
    """

    precision: Optional[str] = None
    """
    Precision to train with (e.g. "amp_bf16", "amp_fp16", or "fp32").
    """

    wandb: Optional[WandbConfig] = None
    """
    Weights & Biases configuration.
    """

    beaker_log_interval: int = 50
    """
    How often to update beaker description with run progress 
    """

    speed_monitor: SpeedMonitorConfig = field(default_factory=SpeedMonitorConfig)
    """
    Speed monitor configuration.
    """

    console_log_interval: int = 1
    """
    How often to log to the console.
    """

    enable_stall_monitor: bool = False
    """"Enable monitor to log training stall"""

    enable_timing_logs: bool = False
    """
    Enable detailed timing logs for each part of the training process.
    When False, timing overhead is minimized.
    """

    gen1_gc_interval: Optional[int] = 1
    """
    How often (in steps) to run generation 1 garbage collection.
    Set to ``None`` to use automatic garbage collection (i.e. we don't mess with it).
    """

    compile: Optional[CompilerConfig] = None
    """
    Settings for compiling the model with ``torch.compile()``.
    """

    activation_checkpointing: bool = True
    """
    Enable activation checkpointing
    """

    fsdp: FSDPConfig = field(default_factory=FSDPConfig)
    """
    Fully sharded data parallel settings.
    """

    ddp: Optional[DDPConfig] = None
    """
    Use DistributedDataParallel instead of FSDP2
    """

    response_logits_only: bool = False

    time_limit: Optional[float] = None
    """
    The maximum amount of time to train for before saving a checkpoint and ending early.
    """

    extra_steps_after_cancel: int = 0
    """
    Under certain conditions when a run is canceled we train for a few extra steps after saving
    the final checkpoint so that when the run is restarted from the latest checkpoint we have some
    overlap in metrics.
    """

    python_profiling: bool = False
    """
    Whether to run the Python profiler on batches 6, 7, and 8.
    """

    torch_profiling: bool = False
    """
    Whether to run the PyTorch profiler on batches 6, 7, and 8.
    """

    stop_at: Optional[int] = None
    """
    Stop at a specific step.
    """

    stop_after: Optional[int] = None
    """
    Stop after a specific number of steps.
    """

    default_loss_fn: CrossEntropyLossConfig = field(default_factory=CrossEntropyLossConfig)

    runtime_data: Optional[RuntimeData] = None
    """
    Data about the current run, filled in automatically 
    """

    inf_eval_config: InfEvalConfig = field(default_factory=InfEvalConfig)
    """
    Run inference evaluation with a non-distributed model
    
    This will load a non-distributed model onto the GPU, so inference will require more memory as 
    and some initial setup time.
    
    However this can be much faster for inf. evals that require generating many tokens
    """

    @property
    def autocast_precision(self) -> torch.dtype:
        if self.precision == "amp_bf16":
            return torch.bfloat16
        elif self.precision == "amp_fp16":
            return torch.float16
        elif self.precision == "fp32":
            return torch.float32
        else:
            raise ValueError(f"Unexpected precision type '{self.precision}'")

    @classmethod
    def update_legacy_settings(cls, config: D) -> D:
        """Remove deprecated keys from old checkpoints."""
        # Remove deprecated keys that are no longer used
        deprecated_keys = ["strict_initialization", "catch_interrupts"]
        for key in deprecated_keys:
            if key in config:
                log.warning(f"Removing deprecated '{key}' key from {cls.__name__}.")
                del config[key]

        if "default_loss_fn" not in config:
            zloss = config.pop("softmax_auxiliary_loss_scale", 1e-4)
            if not config.pop("softmax_auxiliary_loss", False):
                zloss = 0
            config["default_loss_fn"] = CrossEntropyLossConfig(
                fused_loss=bool(config.pop("fused_loss", False)),
                compile=config.pop("compile_loss", False),
                z_loss=zloss,
            )

        if "data" in config:
            config.data = DataLoaderConfig.update_legacy_settings(config.data)
        for evaluator in list(config.get("evaluators") or []) + list(config.get("inf_evaluators") or []):
            if evaluator.get("data") is not None:
                evaluator.data = DataLoaderConfig.update_legacy_settings(evaluator.data)

        # Context/tensor parallelism and these fields were removed
        parallelism = config.pop("parallelism", None)
        if parallelism is not None:
            for key in ["context_parallel_config", "tensor_parallel_config"]:
                if (parallelism.get(key) or {}).get("degree", 1) > 1:
                    log.warning(f"Ignoring removed parallelism.{key} with degree > 1")
        for key in ["multi_component_grad_norm", "saliency_score_loss_wt", "frame_score_loss_wt",
                    "frame_score_loss_type", "frame_score_loss_target"]:
            config.pop(key, None)
        if config.get("fsdp") is not None:
            for key in ["use_orig_params", "wrapping_strategy", "sharding_strategy",
                        "hybrid_sharding_num_model_replicas"]:
                config.fsdp.pop(key, None)
        if config.get("wandb") is not None:
            config.wandb.pop("log_artifacts", None)
        if config.get("speed_monitor") is not None:
            config.speed_monitor.pop("gpu_flops_available", None)
        if config.get("compile") is not None:
            config.compile.pop("fullgraph", None)
        assert config.pop("max_grad_norm_ratio", None) is None, "max_grad_norm_ratio was removed"
        for scheduler in (config.get("scheduler") or {}).values():
            for key in ["grad_clip_warmup_steps", "grad_clip_warmup_factor"]:
                assert scheduler.pop(key, None) is None, f"{key} was removed"

        model = config.get("model")
        if isinstance(model, DictConfig):
            if "model_name" in model:
                model["_name"] = BaseModelConfig.subclass_type + "/" + model.pop("model_name")
            name = model.get("_name")
            if name in REGISTRY:
                config.model = REGISTRY[name].update_legacy_settings(model)

        return config
