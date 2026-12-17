"""Fine-tune a Molmo 3 checkpoint, here on RefCOCO/+/g referring expression segmentation.

    torchrun --nproc-per-node 8 launch_scripts/finetune_molmo3.py Molmo3-4B-Stage1/step32322 \
      --save_folder=/path/to/refexp_ft

To fine-tune on other data, change `get_train_data` and the evals.
"""
import argparse
import logging
from dataclasses import replace
from os.path import join

import torch
from omegaconf import OmegaConf, omegaconf

from launch_scripts.eval_molmo3 import REFCOCO_ALL
from olmo.data.data_loader import DataLoaderConfig
from olmo.data.get_dataset import get_dataset_config_by_name
from olmo.eval.eval_utils import get_evaluation
from olmo.eval.model_evaluator import ModelEvaluatorConfig
from olmo.model_configs import DEBUG_LLM
from olmo.models.model_config import BaseModelConfig
from olmo.models.molmo3.molmo3 import Molmo3Config
from olmo.nn.cross_entropy_loss import CrossEntropyLossConfig
from olmo.train.optim import CosWithWarmup, OptimizerConfig, OptimizerGroupConfig, OptimizerType
from olmo.train.run_trainer import run_trainer
from olmo.train.trainer_config import (BatchDivisor, CompilerConfig, FSDPConfig, InfEvalConfig,
                                       ShardMode, SpeedMonitorConfig, TrainConfig, WandbConfig)
from olmo.util import clean_opt, prepare_torchrun_environment, select_checkpoint

log = logging.getLogger("train")

# A COCO image is ~760 tokens and each referring expression ~45 more
SEQ_LEN = 2048
MAX_CROPS = 9
TOKENIZER = "Qwen/Qwen3-4B"  # both model sizes use the Qwen3 tokenizer
LEARNING_RATE = 2e-5
DURATION = 3000

# Run after training; nothing is evaluated during it
FINAL_EVALS = REFCOCO_ALL


def get_train_data():
    """RefCOCO/+/g and gRefCOCO train annotations, without images in their eval sets"""
    return get_dataset_config_by_name("refcoco_train")


def get_model(checkpoint, debug):
    """The checkpoint's model config, with the settings to fine-tune it."""
    model = BaseModelConfig.load(join(checkpoint, "config.yaml"), key="model")
    assert isinstance(model, Molmo3Config), type(model)
    model.llm.tokenizer.identifier = TOKENIZER
    model.llm.response_residual_dropout = 0.0
    model.mm_preprocessor.loss_token_weighting = None
    # Prompt as the released (stage 2) models are prompted; a stage 2 checkpoint already does
    formatter = model.data_formatter
    formatter.prompt_templates = "uber_model_v2"
    formatter.system_prompt = "demo_or_style_v3"
    formatter.p_multi_point_all_image = 0.5
    formatter.points_as_3d_fake_fov = 0.5
    formatter.template_unsupervised_detection_categories = True
    if debug:
        model.llm = replace(DEBUG_LLM, can_predict_extra_tokens=model.llm.can_predict_extra_tokens,
                            weight_tying=model.llm.weight_tying)
        model.vit.init_path = None
        model.vit.image_num_layers = 10
    else:
        model.vit.activation_checkpointing = False
        model.llm.activation_checkpoint = None
    return model


def get_trainer(model, model_init, args) -> TrainConfig:
    def scheduler():
        return CosWithWarmup(warmup_steps=200, alpha_f=0.1, warmup_min_lr=0)

    log_interval = 1 if args.debug else 20
    return TrainConfig(
        run_name="molmo3_refexp_ft",
        save_folder="debug_run" if args.debug else omegaconf.MISSING,
        seed=6198,
        initial_model_checkpoint=model_init,
        wandb=None if args.debug else WandbConfig(
            name="${run_name}",
            project="${oc.env:WANDB_PROJECT}",
            entity="${oc.env:WANDB_ENTITY}",
            log_interval=log_interval,
            allow_fork=False,
        ),
        compile=CompilerConfig(),
        model=model,
        data=DataLoaderConfig(
            dataset=get_train_data(),
            shuffle=True,
            split="train",
            drop_last=True,
            sequence_length=SEQ_LEN,
            max_images=MAX_CROPS,
            seed=95818,
            num_workers=args.num_workers,
            prefetch_factor=4,
            prefetch_threads=2,
            pad="to_max",
        ),
        ft_connector=True,
        ft_llm=True,
        ft_vit=True,
        optimizer=OptimizerConfig(
            name=OptimizerType.adamw,
            optimizer_group_configs=dict(
                connector=OptimizerGroupConfig(learning_rate=LEARNING_RATE),
                vit=OptimizerGroupConfig(learning_rate=LEARNING_RATE),
                llm=OptimizerGroupConfig(learning_rate=LEARNING_RATE),
                # The pointing and segmentation heads
                frame_selector=OptimizerGroupConfig(learning_rate=LEARNING_RATE),
            ),
        ),
        scheduler=dict(connector=scheduler(), vit=scheduler(), llm=scheduler(),
                       frame_selector=scheduler()),
        fsdp=FSDPConfig(fsdp2=True, llm_sharding=ShardMode.node, vit_sharding=ShardMode.node),
        load_path=None,
        allow_resume=True,
        save_overwrite=True,
        save_interval=1000,
        save_num_checkpoints_to_keep=1,
        global_train_batch_size=args.global_batch_size,
        device_train_microbatch_size=8,
        max_duration=20 if args.debug else DURATION,
        stop_at="${max_duration}",
        max_grad_norm=1,
        batch_divisor=BatchDivisor.global_batch,
        precision="amp_bf16",
        console_log_interval=log_interval,
        speed_monitor=SpeedMonitorConfig(window_size=20),
        default_loss_fn=CrossEntropyLossConfig(fused_loss=False, z_loss=1e-4, float32_logits=True),
        eval_interval=-1,
        inf_eval_interval=-1,
        response_logits_only=True,
        inf_eval_config=InfEvalConfig(False, True, True),
        reset_parameters=True,
    )


def main():
    prepare_torchrun_environment()

    parser = argparse.ArgumentParser(prog="Fine-tune Molmo 3")
    parser.add_argument("checkpoint", help="the Molmo 3 checkpoint to fine-tune")
    parser.add_argument("--debug", action="store_true",
                        help="Train a small randomly initialized LLM, saving to debug_run")
    parser.add_argument("--global_batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=2)
    args, other_args = parser.parse_known_args()

    checkpoint = select_checkpoint(args.checkpoint)
    model = get_model(checkpoint, args.debug)
    cfg = get_trainer(model, None if args.debug else checkpoint, args)

    # Any other TrainConfig field can be set with --key=value
    conf = OmegaConf.create(cfg)
    conf.merge_with_dotlist([clean_opt(arg) for arg in other_args])
    run_trainer(OmegaConf.to_object(conf))

    if args.debug:
        return
    evaluations = []
    for task in FINAL_EVALS:
        evaluation = get_evaluation(task, None, device_batch_size=4, max_examples=None,
                                    num_workers=args.num_workers)
        evaluation.console_log_interval = 5
        evaluations.append(evaluation)
    torch.cuda.empty_cache()
    ModelEvaluatorConfig(
        evaluations=evaluations,
        load_path=select_checkpoint(conf.save_folder),
        console_log_interval=5,
        precision="amp_bf16",
        pbar=False,
        fsdp=None,
        skip_if_metrics_cached=True,
        save_dir=None,
        save_to_checkpoint_dir=True,
    ).build().run()


if __name__ == "__main__":
    main()
