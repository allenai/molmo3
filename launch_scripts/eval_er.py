"""Evaluate a checkpoint on the embodied-reasoning (ER) benchmarks.

    torchrun --nproc-per-node 8 launch_scripts/eval_er.py <checkpoint> --tasks=er_vqa --save_dir=<out>

`--tasks` takes a comma-separated list of groups (`er_pointing`, `er_trace`, `er_vqa`, `all`)
or task names; any name `get_dataset_config_by_name` accepts
works. Results are written to the checkpoint directory unless `--save_dir` is given.
"""
import argparse
import logging
from dataclasses import replace
from typing import cast

import torch.cuda
from omegaconf import OmegaConf

import olmo.models.molmo3.molmo3  # noqa: F401, registers model/molmo3 for BaseModelConfig.load
from olmo.eval.eval_utils import get_evaluation
from olmo.eval.model_evaluator import ModelEvaluator, ModelEvaluatorConfig
from olmo.models.model_config import BaseModelConfig
from olmo.train.trainer_config import FSDPConfig
from olmo.util import clean_opt, prepare_torchrun_environment, resource_path, select_checkpoint

log = logging.getLogger(__name__)


ER_POINTING = [
    "refspatial_bench_location",
    "refspatial_bench_placement",
    "refspatial_bench_unseen",
    "where2place",
    "robospatial_home_context",
    "vabench_p",
    "point_it_out",  # or point_it_out_s1 / point_it_out_s2 individually
]

ER_TRACE = [
    "vabench_v",
    "sharerobot_v",
]

# Multiple-choice / VQA benchmarks (letter accuracy or yes-no)
ER_VQA = [
    "erqa",
    "embspatial",
    "sat",  # 150-example real-image test split; or sat_synthetic_val (4k)
    "cv_bench",
    "blink_relative_depth",
    "robospatial_home_configuration",
    "robospatial_home_compatibility",
]

TASK_GROUPS = {
    "er_pointing": ER_POINTING,
    "er_trace": ER_TRACE,
    "er_vqa": ER_VQA,
    "all": ER_POINTING + ER_TRACE + ER_VQA,
}


def resolve_tasks(spec):
    tasks = []
    for task_name in spec.split(","):
        if task_name:
            tasks += TASK_GROUPS.get(task_name, [task_name])
    # de-duplicate, preserving order (model_evaluator keys results by label)
    return list({k: None for k in tasks})


def main():
    prepare_torchrun_environment()

    parser = argparse.ArgumentParser(prog="Evaluate a model on ER benchmarks")
    parser.add_argument("checkpoint", nargs="+")
    parser.add_argument("--max_examples", type=int, default=-1)
    parser.add_argument("--seq_len", default=None, type=int)
    parser.add_argument("--fsdp", action="store_true")
    parser.add_argument("--device_batch_size", default=4, type=int)
    parser.add_argument("--eval_name", help="Name to use as a prefix when saving results")
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--tasks", default="er_vqa")
    parser.add_argument("--save_dir", default=None)
    parser.add_argument("--max_crops", default=24, type=int,
                        help="Floor for the preprocessor's max_crops")
    args, other_args = parser.parse_known_args()

    tasks = resolve_tasks(args.tasks)
    log.info(f"Evaluating {len(tasks)} task(s): {tasks}")

    inf_evaluators = []
    for task in tasks:
        base_config = get_evaluation(
            name=task, seq_len=args.seq_len, max_examples=args.max_examples,
            num_workers=args.num_workers)
        eval_config = replace(
            base_config,
            data=replace(base_config.data, pad=None),
            device_batch_size=args.device_batch_size,
            max_examples=args.max_examples,
            max_new_tokens=args.max_new_tokens or base_config.max_new_tokens,
            subset_num_batches=None,
        )
        inf_evaluators.append(eval_config)

    for checkpoint in args.checkpoint:
        log.info("*" * 40)
        log.info(f"Starting checkpoint {checkpoint}")
        log.info("*" * 40)
        checkpoint_dir = select_checkpoint(checkpoint)
        model_cfg_path = resource_path(checkpoint_dir, "config.yaml")

        model_cfg = BaseModelConfig.load(model_cfg_path, key="model", validate_paths=False)
        log.info(f"Loaded {type(model_cfg).__name__}")

        image_cfg = getattr(model_cfg.mm_preprocessor, "image", None)
        if image_cfg is not None:
            image_cfg.max_crops = max(image_cfg.max_crops, args.max_crops)
            image_cfg.max_images = 20
        else:
            model_cfg.mm_preprocessor.max_crops = args.max_crops
            model_cfg.mm_preprocessor.max_images = 20
        # The preprocessor's max_images does not bound the images per example for molmo3, the data
        # formatter does: a checkpoint saved with `data_formatter.max_images: 1` would otherwise be
        # evaluated on the first image of multi-image questions only (e.g. 16-image ERQA ones)
        formatter = getattr(model_cfg, "data_formatter", None)
        if formatter is not None and (formatter.max_images or 0) < 20:
            formatter.max_images = 20
        # Extend the RoPE cache past the training length, many-image examples exceed it
        model_cfg.llm.max_sequence_length = 64000

        cfg = ModelEvaluatorConfig(
            evaluations=inf_evaluators,
            load_path=checkpoint_dir,
            console_log_interval=5,
            beaker_log_interval=5,
            precision="amp_bf16",
            pbar=False,
            eval_name=args.eval_name,
            fsdp=FSDPConfig(fsdp2=True) if args.fsdp else None,
            skip_if_metrics_cached=True,
            save_dir=args.save_dir,
            model=model_cfg,
            save_to_checkpoint_dir=args.save_dir is None,
        )

        config = OmegaConf.create(cfg)
        config.merge_with_dotlist([clean_opt(arg) for arg in other_args])
        cfg = cast(ModelEvaluatorConfig, OmegaConf.to_object(config))
        ModelEvaluator(cfg).run()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
