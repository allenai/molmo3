"""Run this script with 'torchrun'."""
import dataclasses
import json
import logging
import os
import pickle
import re
import sys
from copy import deepcopy
from dataclasses import field
from datetime import datetime
from os.path import dirname, join
from typing import Optional, List

import omegaconf
import torch
from omegaconf import OmegaConf as om
from torch import distributed as dist

from olmo.config import BaseConfig
from olmo.data.data_loader import DataLoaderConfig
from olmo.eval.generation_evaluator import GenerationEvaluator, GenerationEvaluatorConfig
from olmo.eval.loss_evaluator import LossEvaluatorConfig, LossEvaluator, \
    SaveEvalDataConfig
from olmo.eval.predictions_evaluator import PredictionsEvaluator, HtmlPage
from olmo.exceptions import OLMoCliError
from olmo.io import file_exists, write_file, read_file
from olmo.model_configs import DEBUG_MODEL
from olmo.models.model_config import BaseModelConfig
from olmo.models.molmo.molmo import Molmo, MolmoConfig
from olmo.models.molmo.molmo_preprocessor import MolmoPreprocessorConfig
from olmo.models.molmo2.example_preprocessor import Molmo2PreprocessorConfig
from olmo.models.molmo2.molmo2 import Molmo2Config
from olmo.nn.beam_search import SamplingConfig
from olmo.nn.image_vit import VitConfig
from olmo.nn.llm import LlmConfig
from olmo.nn.vision_backbone import MolmoVisionBackboneConfig
from olmo.preprocessing.multicrop_preprocessor import MultiCropConfig
from olmo.preprocessing.video_preprocessor import VideoPreprocessorConfig
from olmo.tokenizer import TokenizerConfig
from olmo.torch_util import (
    barrier,
    get_global_rank,
    get_local_rank,
    peak_gpu_memory,
    seed_all, get_world_size, )
from olmo.train.checkpointer import load_model_state
from olmo.train.trainer import BeakerLogger
from olmo.train.trainer_config import FSDPConfig
from olmo.util import (
    resource_path, log_metrics_to_console, prepare_torchrun_environment, clean_opt, flatten_lists,
)

log = logging.getLogger(__name__)


def get_float_dtype_by_name(dtype):
    return {
        'bf16': torch.bfloat16,
        'bfloat16': torch.bfloat16,
        'fp16': torch.float16,
        'float16': torch.float16,
        'fp32': torch.float32,
        'float32': torch.float32,
        'fp64': torch.float64,
        'float64': torch.float64,
    }[dtype]


def get_gcs_url(output_file):
    assert output_file.startswith("gs://")
    return f"https://storage.cloud.google.com/{output_file[5:]}l"


class TaskEvaluatorConfig(BaseConfig):
    """Configuration for running either a loss or generative evaluation of a model on a dataset"""

    label: str = omegaconf.MISSING

    data: DataLoaderConfig = field(default_factory=DataLoaderConfig)
    """Data to evaluate on"""

    device_batch_size: Optional[int] = None
    """Batch size"""

    subset_num_batches: Optional[int] = None
    """Number of matches to run on, if None use the entire dataset"""

    max_examples: Optional[int] = None
    """Max number of examples to run on, overrides `subset_num_batches`"""

    max_new_tokens: Optional[int] = None
    """Max number of tokens to generate, 'None' uses the dataset's default"""

    sampling: SamplingConfig = field(default_factory=SamplingConfig)

    use_default_evaluator: bool = True
    """Whether to use the default evaluator for the dataset"""

    save_predictions: bool = True

    loss_evaluation: bool = False
    """Whether to evaluate the loss of the model instead of doing generation"""

    evaluators: List[PredictionsEvaluator] = ()
    """Evaluators to compute metrics from the generated outputs"""

    save_data: Optional[SaveEvalDataConfig] = None
    """
    Save low-level inputs/outputs, these can be used to make visualizations, but can also occupy 
    a lot of disk space
    """

    model_config_override: Optional[BaseModelConfig] = None
    """
    Override the model config the checkpoint
    """

    eval_name: Optional[str] = None
    """
    Name to use when saving the eval results
    """
    
    response_logits_only: bool = False
    """For loss evals, tell the model to only build logits for tokens with a loss"""

    checkpoint_interval: Optional[int] = None
    """Save partial predictions to the save dir every this many steps and resume from them; off if None"""

    @property
    def generative(self):
        return not self.loss_evaluation

    def build_evaluator(
            self, 
            model_config, 
            device, 
            console_log_interval,
            include_image=False,
            barrier_interval=None
        ):
        if self.generative:
            if self.save_data:
                raise NotImplementedError()
            cfg = GenerationEvaluatorConfig(
                self.label, self.data, self.use_default_evaluator,
                evaluators=self.evaluators,
                max_new_tokens=self.max_new_tokens,
                device_batch_size=self.device_batch_size,
                subset_num_batches=self.subset_num_batches,
                max_examples=self.max_examples,
                console_log_interval=console_log_interval,
                barrier_interval=barrier_interval,
                include_image=include_image,
                sampling=self.sampling,
                save_predictions=self.save_predictions,
                checkpoint_interval=self.checkpoint_interval,
            )
            return cfg.build_dataset_evaluator(
                model_config=model_config,
                device=device,
            )
        else:
            cfg = LossEvaluatorConfig(
                self.label, self.data,
                device_batch_size=self.device_batch_size,
                subset_num_batches=self.subset_num_batches,
                max_examples=self.max_examples,
                console_log_interval=console_log_interval,
                response_logits_only=self.response_logits_only,
            )
            return cfg.build_dataset_evaluator(model_config=model_config, device=device, save_data=self.save_data)


class ModelEvaluatorConfig(BaseConfig):
    """Configuration to run a set of offline evaluations on a model"""

    evaluations: List[TaskEvaluatorConfig] = field(default_factory=list)
    """Evaluations to do"""

    load_path: str = ""
    """The directory to load the model from"""

    model: Optional[BaseModelConfig] = None
    """Model config to use, load the one in the `load_path`` if None"""

    console_log_interval: int = 10
    """How often to log what step we are on to console"""

    barrier_interval: Optional[int] = None
    """How often to sync the ranks inside a generation eval, or never when None

    The generation loop has no collective of its own, so a per-rank throughput difference
    accumulates over the whole dataset and is paid in one wait at the end -- which the NCCL
    watchdog kills once it passes `NCCL_TIMEOUT_MINUTES`. Set this on a dataset long enough for
    that to happen.
    """

    fsdp: Optional[FSDPConfig] = None
    """Runs models with FSPD, needed for large models or large sequence lengths to reduce memory"""

    precision: Optional[str] = "amp_bf16"
    """Autocase precision"""

    pbar: bool = False
    """Whether to show a tqdm progress bar"""

    seed: int = 6198
    """Random seed for torch/numpy, typically will not effect results"""

    save_to_checkpoint_dir: Optional[bool] = False
    """Use the checkpoint directory as `self.save_dir`"""

    eval_name: Optional[str] = None
    """Name to post-fix the evaluation outputs with"""

    skip_if_metrics_cached: bool = True
    """Skip evaluations whose metrics file already exists"""

    save_dir: Optional[str] = None
    """Where to save prediction, metrics, and visualizations"""

    include_image: bool = False
    """Include the image in the evaluation outputs"""

    beaker_log_interval: Optional[int] = 10
    """How often to log progress by updating the beaker experiment name"""

    load_bf16: bool = False
    """Load the model in bfloat16 if possible, this is usually safe for eval"""

    def __post_init__(self):
        for i, eval_cfg in enumerate(self.evaluations):
            if isinstance(eval_cfg, GenerationEvaluatorConfig):
                # For convince allow initialization with GenerationEvaluatorConfig
                params = {f.name: getattr(eval_cfg, f.name) for f in dataclasses.fields(eval_cfg)
                          if f.name not in ["console_log_interval", "include_image",
                                            "barrier_interval"]}
                self.evaluations[i] = TaskEvaluatorConfig(**params, loss_evaluation=False)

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

    def build(self) -> 'ModelEvaluator':
        return ModelEvaluator(self)


@dataclasses.dataclass
class ModelEvaluator:
    """Evaluates a model on multiple datasets"""
    config: 'ModelEvaluatorConfig'

    def get_save_dir(self, cfg: 'TaskEvaluatorConfig') -> Optional[str]:
        """Get directory to save the eval results"""
        if not self.config.save_dir and not self.config.save_to_checkpoint_dir:
            return None

        if self.config.save_to_checkpoint_dir:
            base = dirname(self.config.load_path)
        else:
            base = self.config.save_dir

        # If the load path has a step indicator, use it in the save dir name
        step_match = re.match(".*/(?:step|bk)([0-9]+).*",  self.config.load_path)
        if step_match is not None:
            step = int(step_match.group(1))
        else:
            step = None
        split = cfg.data.split
        # Datasets are expected to return an identifying name to save their results -- its the
        # job of the dataset to ensure the name uniquely reflects the important
        # config settings of the dataset
        mixture_or_task_name = cfg.data.dataset.name
        if cfg.generative:
            name = f"predictions"
        else:
            name = f"loss"
        if step is not None:
            name = f"{name}-ck{step}-{mixture_or_task_name}-{split}"
        else:
            name = f"{name}-{mixture_or_task_name}-{split}"
        if cfg.eval_name:
            name += "-" + cfg.eval_name
        else:
            # `dataset.name` is shared by a dataset's RGB and depth-input evals
            if getattr(cfg.data.dataset, "depth_input", False):
                name += "-depthin"
            if self.config.eval_name:
                name += "-" + self.config.eval_name
        default_prediction_dir = join(base, name)
        return default_prediction_dir

    def get_metric_file(self, cfg: 'TaskEvaluatorConfig'):
        save_dir = self.get_save_dir(cfg)
        if save_dir:
            return join(save_dir, "metrics.json")
        else:
            return None

    def initialize_and_load_model(self) -> Molmo:
        cfg = self.config
        torch.cuda.set_device(f"cuda:{get_local_rank()}")
        device = torch.device("cuda")

        if cfg.load_path == "debug":
            assert not self.config.fsdp
            logging.warning("Loading debugging model")
            if (model_cfg := self.config.model) is None:
                model_cfg = MolmoConfig(
                    LlmConfig(
                        d_model=128,
                        n_heads=2,
                        n_layers=1,
                        max_sequence_length=4096,
                        additional_vocab_size=128,
                        vocab_size=50280,
                        embedding_size=50304,
                        rope=True,
                        weight_tying=False,
                        tokenizer=TokenizerConfig(
                            identifier='allenai/OLMoE-1B-7B-0924'
                        )
                    ),
                    vision_backbone=MolmoVisionBackboneConfig(
                        vit=VitConfig(
                            image_num_layers=1, image_emb_dim=128,
                            image_num_heads=2, image_head_dim=64,
                            image_num_key_value_heads=2
                        )
                    ),
                    mm_preprocessor=MolmoPreprocessorConfig(crop_mode="resize")
                )
            with torch.device("meta"):
                model = model_cfg.build_model()
            model.to_empty(device=device)
            model.reset_parameters()
        elif cfg.load_path == "debug_video":
            assert not self.config.fsdp
            logging.warning("Loading debugging model")
            model_cfg = Molmo2Config(
                llm=DEBUG_MODEL.llm,
                vision_backbone=MolmoVisionBackboneConfig(
                    vit=VitConfig(
                        image_num_layers=1,
                        image_model_type="siglip",
                        image_default_input_size=(378, 378),
                        image_emb_dim=1152,
                        image_num_heads=16,
                        image_num_key_value_heads=16,
                        image_head_dim=72,
                        image_mlp_dim=4304,
                        image_mlp_activations="gelu_pytorch_tanh",
                        image_num_pos=729,  # no CLS token
                        resize_mode="siglip",
                    )
                ),
                data_formatter=DEBUG_MODEL.data_formatter,
                mm_preprocessor=Molmo2PreprocessorConfig(
                    image=MultiCropConfig(),
                    video=VideoPreprocessorConfig(),
                )
            )
            with torch.device("meta"):
                model = model_cfg.build_model()
            model.to_empty(device=device)
            model.reset_parameters()
        else:
            if self.config.model:
                model_cfg = self.config.model
            else:
                model_cfg_path = resource_path(cfg.load_path, "config.yaml")
                model_cfg = MolmoConfig.load(model_cfg_path, key="model", validate_paths=False)
            with torch.device("meta"):
                model: Molmo = model_cfg.build_model()

            if self.config.fsdp:
                assert self.config.fsdp.fsdp2
                model.apply_fsdp2(**self.config.fsdp.get_fsd2_args(self.config.autocast_precision))

            model.to_empty(device=device)
            load_model_state(cfg.load_path, model)
            model.eval()
            if self.config.load_bf16:
                model.to(torch.bfloat16)
                logging.info("Converted model to bfloat16")
            torch.cuda.empty_cache()

        # Just in case the model is doing randomization even during eval
        seed_all(cfg.seed)
        model.warmup_cache(device=device)
        model.apply_compile(dynamic=True)

        dtype = model.transformer.wte.embedding.dtype
        log.info(f"Model weight dtype: {dtype}")
        log.info(f"Total number of parameters: {model.num_params():,d}")
        log.info(f"Number of non-embedding parameters: {model.num_params(include_embedding=False):,d}")
        log.info(f"Peak GPU Memory (MB) before FSDP: {int(peak_gpu_memory() or 0)}")
        barrier()
        return model, device

    def run(self):
        config = self.config
        assert len(config.evaluations) > 0

        cfg_to_metrics = {}
        if self.config.skip_if_metrics_cached:
            # Load any metrics that were cached
            for cfg in config.evaluations:
                metric_file = self.get_metric_file(cfg)
                if metric_file and file_exists(metric_file):
                    from olmo.eval.molmo_prediction_evaluators import VSIBenchEval
                    from olmo.eval.vsi_bench_utils import VSI_SCORER_VERSION
                    cached_metrics = json.loads(read_file(metric_file))["metrics"]
                    scorers = list(cfg.evaluators)
                    if cfg.generative and cfg.use_default_evaluator:
                        default = cfg.data.dataset.get_default_evaluator()
                        scorers.extend(default if isinstance(default, list) else [default])
                    if cfg.generative and any(isinstance(e, VSIBenchEval) for e in scorers):
                        if cached_metrics.get("vsi_scorer_version") != VSI_SCORER_VERSION:
                            raise ValueError(
                                "Cached VSI metrics use an older scorer. Rescore saved predictions with "
                                "the current scorer into a fresh output directory; "
                                "a scoring-only change does not require new inference.")
                    logging.info(f"Loading pre-computed metrics for {cfg.label} from {metric_file}")
                    if get_global_rank() == 0:
                        cfg_to_metrics[cfg.label] = json.loads(read_file(metric_file))["metrics"]
                    else:
                        # Still set with an empty dict to mark that this eval can be skipped
                        cfg_to_metrics[cfg.label] = {}

        # Possibly return early if everything was cached
        if all(x.label in cfg_to_metrics for x in config.evaluations):
            logging.info("All metrics cached, checkpoint will not be loaded")
            all_metrics = {}
            for name, metrics in cfg_to_metrics.items():
                all_metrics.update({f"{name}/{k}": v for k, v in metrics.items()})
            to_print = {k: v for k, v in all_metrics.items() if isinstance(v, (int, float, str))}
            log_metrics_to_console("all-metrics", to_print)
            return all_metrics

        # Initialize the model
        model, device = self.initialize_and_load_model()

        # Maybe initialize beaker progress tracker
        beaker_logger = None
        if self.config.beaker_log_interval > 0 and "BEAKER_EXPERIMENT_ID" in os.environ:
            if "BEAKER_TOKEN" in os.environ:
                if get_global_rank() == 0:
                    beaker_logger = BeakerLogger.from_env(self.config.beaker_log_interval)
                    beaker_logger.log_init()
            else:
                if "BEAKER_EXPERIMENT_ID" in os.environ:
                    logging.info(f"Beaker log interval set to {self.config.beaker_log_interval}, but beaker "
                                 f"token is missing, so beaker logging will be turned off")

        all_metrics = {}
        for eval_ix, evaluation in enumerate(config.evaluations):
            if evaluation.label in cfg_to_metrics:
                continue

            if evaluation.model_config_override:
                prev_config = deepcopy(model.config)
                model.config = evaluation.model_config_override

            if len(config.evaluations) == 1:
                logging.info(f"Starting inference {evaluation.label}")
            else:
                logging.info(f"Starting inference {evaluation.label} ({eval_ix+1}/{len(config.evaluations)})")

            metrics_file = self.get_metric_file(evaluation)
            if metrics_file and file_exists(metrics_file):
                if self.config.skip_if_metrics_cached:
                    raise ValueError(f"{metrics_file} exists but skip_if_metrics_cached is True")
                logging.warning(f"{metrics_file} already exists! File will be overwritten")

            save_dir = self.get_save_dir(evaluation)
            if evaluation.generative:
                evaluator: GenerationEvaluator = evaluation.build_evaluator(
                    model.config, device, self.config.console_log_interval,
                    self.config.include_image,
                    barrier_interval=self.config.barrier_interval)
                metrics = evaluator.run(
                    model, device,
                    autocast_precision=self.config.autocast_precision,
                    is_distributed=self.config.fsdp is not None,
                    pbar=self.config.pbar,
                    logger=beaker_logger,
                    output_dir=save_dir
                )
            else:
                evaluator: LossEvaluator = evaluation.build_evaluator(
                    model.config, device,
                    console_log_interval=config.console_log_interval
                )
                metrics = evaluator.run(
                    model, device,
                    autocast_precision=self.config.autocast_precision,
                    pbar=self.config.pbar,
                    logger=beaker_logger
                )

            if evaluation.save_data:
                metrics, saved_data = metrics
                if get_global_rank() == 0:
                    out = [None for _ in range(get_world_size())]
                    dist.gather_object(saved_data, out)
                    selection_data = flatten_lists(out)
                    if save_dir is not None:
                        logging.info(f"Saving eval data to {save_dir}")
                        os.makedirs(save_dir, exist_ok=True)
                        data = pickle.dumps(selection_data)
                        write_file(save_dir, "eval_data.pkl", data, True)
                else:
                    dist.gather_object(saved_data)
                    selection_data = None

            # Save HtmlPage metrics to disk and replace them with their paths
            if save_dir and get_global_rank() == 0:
                for k, v in list(metrics.items()):
                    if isinstance(v, HtmlPage):
                        filename = f"{evaluation.label}-{k}.html"
                        write_file(save_dir, filename, v.html, True)
                        if save_dir.startswith("gs://"):
                            metrics[k] = get_gcs_url(join(save_dir, filename))
                        else:
                            metrics[k] = join(save_dir, filename)

            to_print = {k: v for k, v in metrics.items() if isinstance(v, (int, float, str))}
            if metrics_file and get_global_rank() == 0:
                log.info(f"Saving metrics to {metrics_file}")
                to_save = dict(
                    metrics=metrics,
                    beaker_experiment_id=os.environ.get("BEAKER_EXPERIMENT_ID"),
                    date=datetime.now().strftime("%m/%d/%Y, %H:%M"),
                    eval_config=om.to_container(om.create(evaluation)),
                    model_config=om.to_container(om.create(model.config)),
                )
                write_file(save_dir, "metrics.json", json.dumps(to_save, indent=2), True)
            log_metrics_to_console(evaluation.label, to_print)
            cfg_to_metrics[evaluation.label] = metrics

            if evaluation.model_config_override:
                model.config = prev_config

        all_metrics = {}
        for name, metrics in cfg_to_metrics.items():
            all_metrics.update({f"{name}/{k}": v for k, v in metrics.items()})

        if len(config.evaluations) > 1:   # print aggregated metrics if doing multiple evaluations
            to_print = {k: v for k, v in all_metrics.items() if isinstance(v, (int, float, str))}
            log_metrics_to_console("all-metrics", to_print)
        return all_metrics


if __name__ == "__main__":
    prepare_torchrun_environment()

    try:
        yaml_path, args_list = sys.argv[1], sys.argv[2:]
    except IndexError:
        raise OLMoCliError(f"Usage: {sys.argv[0]} [CONFIG_PATH] [OPTIONS]")

    cfg = ModelEvaluatorConfig.load(yaml_path, [clean_opt(s) for s in args_list])
    cfg.build().run()
