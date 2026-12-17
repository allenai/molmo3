"""Evaluate a checkpoint on one task, run this script with `torchrun`."""
import argparse
import logging
from typing import cast

from omegaconf import OmegaConf

import olmo.models.molmo3.molmo3  # noqa: F401, registers model/molmo3 for BaseModelConfig.load
from olmo.data.data_loader import DataLoaderConfig
from olmo.eval.eval_utils import spatial_eval_fixes
from olmo.eval.model_evaluator import ModelEvaluator, ModelEvaluatorConfig, TaskEvaluatorConfig
from olmo.eval.predictions_evaluator import SavePredictions
from olmo.eval.save_eval_data_config import SaveEvalDataConfig
from olmo.models.model_config import BaseModelConfig
from olmo.train.trainer_config import FSDPConfig
from olmo.util import clean_opt, prepare_torchrun_environment, select_checkpoint, resource_path

log = logging.getLogger(__name__)


def main():
    prepare_torchrun_environment()

    parser = argparse.ArgumentParser(prog="Evaluate a checkpoint on one task")
    parser.add_argument("checkpoint")
    parser.add_argument("--task", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--seq_len", default=None, type=int)
    parser.add_argument("--num_workers", default=2, type=int)
    parser.add_argument("--max_examples", default=None, type=int)
    parser.add_argument("--device_batch_size", default=4, type=int)
    parser.add_argument("--save_dir", default=None,
                        help="Where to save results, defaults to the checkpoint directory")
    parser.add_argument("--save_eval_data", action="store_true",
                        help="Save detailed inputs/intermediate model data for use in visualizations")
    parser.add_argument("--loss", action="store_true",
                        help="Compute loss/accuracy metrics instead of doing inference")
    parser.add_argument("--fsdp", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=None,
                        help="Override max new tokens, otherwise use task-specific default")
    parser.add_argument("--response_logits_only", action="store_true")
    args, other_args = parser.parse_known_args()

    checkpoint_dir = select_checkpoint(args.checkpoint)
    if args.fsdp and args.seq_len is None:
        raise ValueError("Sequence length is required if using FSDP")

    eval_config = TaskEvaluatorConfig(
        data=DataLoaderConfig(
            args.task, split=args.split,
            sequence_length=args.seq_len,
            drop_last=False, seed=6198,
            shuffle=True if args.max_examples else False,
            pad=None,
            num_workers=args.num_workers,
            pin_memory=True,
        ),
        device_batch_size=args.device_batch_size,
        max_new_tokens=None if args.loss else args.max_new_tokens,
        use_default_evaluator=True,
        # Also save per-example predictions, the default evaluator only writes metrics.json
        evaluators=[SavePredictions()],
        loss_evaluation=args.loss,
        save_data=SaveEvalDataConfig() if args.save_eval_data else None,
        label=args.task,
        max_examples=args.max_examples,
        response_logits_only=args.response_logits_only,
    )

    # Explicitly set the model config so model settings can be overridden by CLI args
    model_cfg_path = resource_path(checkpoint_dir, "config.yaml")
    model_cfg = BaseModelConfig.load(model_cfg_path, key="model", validate_paths=False)

    cfg = ModelEvaluatorConfig(
        pbar=False,
        model=model_cfg,
        evaluations=[eval_config],
        load_path=checkpoint_dir,
        console_log_interval=10,
        fsdp=FSDPConfig(fsdp2=True) if args.fsdp else None,
        save_to_checkpoint_dir=args.save_dir is None,
        save_dir=args.save_dir,
    )

    config = OmegaConf.create(cfg)
    config.merge_with_dotlist([clean_opt(arg) for arg in other_args])
    cfg = cast(ModelEvaluatorConfig, OmegaConf.to_object(config))
    cfg.evaluations = [spatial_eval_fixes(e, cfg.model) for e in cfg.evaluations]
    ModelEvaluator(cfg).run()


if __name__ == '__main__':
    main()
