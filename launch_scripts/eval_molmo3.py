"""Evaluate checkpoints on downstream tasks, run this script with `torchrun`.

`--tasks` takes a comma-separated list of task groups (see `main`) or task names, as `name` or
`name:split`.
"""

import argparse
import logging
from copy import deepcopy
from os.path import basename, dirname, join
from dataclasses import replace
from typing import cast

import torch.cuda
from omegaconf import OmegaConf

from olmo.data.det3d_datasets import Omni3DConfig
from olmo.data.safety_datasets import MMSafetyBenchConfig, USBConfig, HoliSafeConfig
from olmo.data.vixmo_datasets import VixMoPointsEvalConfig
from olmo.eval.eval_utils import get_evaluation, spatial_eval_fixes
from olmo.eval.molmo3d_det_evaluator import OMNI3D50, omni3d_overall
from olmo.eval.model_evaluator import TaskEvaluatorConfig, ModelEvaluatorConfig, ModelEvaluator
from olmo.io import read_json, write_json
from olmo.message import PLACEHOLDER, BoundingBoxes3D, InterleavedText
from olmo.models.model_config import BaseModelConfig
from olmo.models.molmo3.molmo3 import Molmo3Config
from olmo.train.trainer_config import FSDPConfig
from olmo.torch_util import get_global_rank
from olmo.util import clean_opt, prepare_torchrun_environment, select_checkpoint, resource_path

log = logging.getLogger(__name__)


IMAGE_TASKS = [
    "coco_2017_vqa_8192",  # val2017 only; training excludes these images
    "text_vqa",
    "chart_qa",
    "doc_qa",
    "info_qa",
    "ai2_diagram_v2_mix_transparent",
    "mmmu_test",
    "real_world_qa_no_instruction:test",
    "math_vista_v2",
    "point_bench:test"
]

TEST_IMAGE_TASKS = [
    "info_qa:test",  # No metrics, submit to eval server
    "doc_qa:test",  # No metrics, submit to eval server
    "chart_qa:test",
    "text_vqa",  # test server is down, so just have to use val
    "ai2_diagram_v2_mix_transparent:test",
    "math_vista_v2",  # Just use val as is common in the literature
    "real_world_qa_no_instruction:test",
    "a_okvqa_mc",
    "a_okvqa_da",
    "mmmu_test",  # standard practice is to use val
    "a_okvqa_mc:test",
    "a_okvqa_da:test",
    "countbench_qa:huggingface",
    "pixmo_count_counting:test",
    "coco_2014_vqa:test",  # No metrics
]

VIDEO_POINTING = [
    "vixmo_points_count_clip_63s:val",
    "burst_count_clip_63s:val",
    "vixmo_points_point_eval:val",
]

TEST_VIDEO_DATASETS = [
    "mlvu_mc_test",
    "perception_test_test",
    "ego_schema_test",
    "motionbench_test",
    "long_video_bench_w_subtitle_test",
]

VIDEO_TRACK = [
    "molmo2_video_track_eval_person:validation",
    "molmo2_video_track_eval_dance:validation",
    "molmo2_video_track_eval_sports:validation",
    "molmo2_video_track_eval_misc:validation",
    "molmo2_video_track_eval_animal:validation",
    "mevis_point_track_per_frame_fps_6_sample_fps_1:validation",
    "ref-yt-vos_point_track_per_frame_fps_6_sample_fps_1:validation",
    "ref-davis17_point_track_per_frame_fps_6_sample_fps_1:validation",
    "reasonvos_point_track_per_frame_fps_6_sample_fps_1:validation",
]

LONG_VIDEO_SUBTITLES = [
    "video_mme_w_subtitle",
    "long_video_bench_w_subtitle",
    "lvbench",
]

LONG_VIDEO_NO_SUBTITLES = [
    "video_eval_pro_mc:test",
    "mlvu_mc",
    "video_mme",
    "long_video_bench_no_subtitle",
    "vixmo_caps_eval2:test",
]

LONG_VIDEO = [
    "video_eval_pro_mc:test",
    "lvbench",
    "video_mme_w_subtitle",
    "long_video_bench_w_subtitle",
    "mlvu_mc",
    "video_mme",
    "long_video_bench_no_subtitle",
]

TEST_VAL_LONG_VIDEO_SUBTITLE = LONG_VIDEO + ["long_video_bench_w_subtitle:test"]

SHORT_VIDEO = [
    "mvbench",
    "tomato:test",
    "motionbench:validation",
    "temp_compass_internal",
    "perception_test",
    "nextqa_mc:test",
]

MULTI_IMAGE_TASKS = [
    "muir_bench:test",
    "mmiu:test",
    "blink:validation",
]

IMAGE_POINTING = [
    "countbench_qa:huggingface",
    "pixmo_count_counting:validation",
    "pointing_eval_v2:test",
    "point_bench:test",
]

REFCOCO = [
    "refcoco_seg:val",
    "refcoco+_seg:val",
    "refcocog_seg:val",
]

REFCOCO_ALL = REFCOCO + [
    "refcoco_seg:testA",
    "refcoco_seg:testB",
    "refcoco+_seg:testA",
    "refcoco+_seg:testB",
    "refcocog_seg:test",
    "grefcoco_seg:val",
    "grefcoco_seg:testA",
    "grefcoco_seg:testB",
]

PRETRAIN = [
    "pixmo_count_counting:validation",
    "sa_co_gold_v5_point:test",
    "sa_co_gold_v5_seg:test",
]


TASK_GROUPS = {
    "pretrain": PRETRAIN,
    "single_image": IMAGE_TASKS + IMAGE_POINTING,
    "single_image_test": TEST_IMAGE_TASKS,
    "image_pointing": IMAGE_POINTING,
    "multi_image": MULTI_IMAGE_TASKS,
    "video": SHORT_VIDEO + LONG_VIDEO,
    "short_video": SHORT_VIDEO,
    "long_video": LONG_VIDEO,
    "video_no_subtitle": SHORT_VIDEO + LONG_VIDEO_NO_SUBTITLES,
    "video_subtitle": LONG_VIDEO_SUBTITLES,
    "test_video": TEST_VIDEO_DATASETS,
    "video_pointing": VIDEO_POINTING,
    "video_tracking": VIDEO_TRACK,
    "refcoco": REFCOCO,
    "refcoco_all": REFCOCO_ALL,
}

# Loss (not generation) evals run with the `single_image` group
LOSS_EVAL_GROUPS = {
    "single_image": ["pixmo_ask_model_anything", "pixmo_cap"],
}


def get_tasks(task_name):
    """Tasks for a group or task name, as `name[:split]` strings or (config, split) tuples"""
    if task_name in TASK_GROUPS:
        return list(TASK_GROUPS[task_name])
    if task_name == "safety":
        return ([(MMSafetyBenchConfig(image_type=k), "test") for k in ["sd", "sd_typo", "typo"]]
                + [(USBConfig(kind=k), "test") for k in ["base", "hard"]]
                + [(HoliSafeConfig(), "test")])
    if task_name == "omni3d_2k":
        return [(Omni3DConfig(k, sample=2000), "test") for k in Omni3DConfig.OMNI3D_SUBSETS]
    if task_name == "omni3d":
        return [(Omni3DConfig(k), "test") for k in Omni3DConfig.OMNI3D_SUBSETS]
    return [task_name]


def save_omni3d_overall(evaluator: ModelEvaluator, evaluations):
    """If all six Omni3D subsets were evaluated with the same settings, save their pooled Overall AP

    This is the tech report's Omni3D number (`omni3d50_inv/AP3D`), saved like a task named `omni3d_overall`.
    """
    runs = {e.data.dataset.dataset: e for e in evaluations
            if isinstance(e.data.dataset, Omni3DConfig) and e.data.dataset.dataset in OMNI3D50}
    if set(runs) != set(OMNI3D50):
        return
    settings = {(e.data.dataset.sample, e.data.dataset.fov, e.data.dataset.normalized, e.data.split)
                for e in runs.values()}
    if len(settings) != 1:
        log.warning("Omni3D subsets were evaluated with different settings, not computing Overall")
        return
    subsets = {}
    for subset, evaluation in runs.items():
        save_dir = evaluator.get_save_dir(evaluation)
        if save_dir is None:
            log.warning("Predictions are not saved, not computing the Omni3D Overall")
            return
        rows = {(int(r["image_id"]), r["category"]): r for r in read_json(join(save_dir, "predictions.json"))}
        examples = []
        for ex in evaluation.data.dataset.build(evaluation.data.split).data:
            meta = ex["metadata"]
            row = rows.get((int(meta["image_id"]), meta["category"]))
            if row is None:
                continue  # not evaluated, e.g. with --max_examples
            boxes = [el for el in (row.get("message") or {}).get("multi_modal", [])
                     if el.get("type") == "bounding_boxes_3d"]
            boxes = [BoundingBoxes3D.from_json_dict(boxes[0])] if boxes else []
            examples.append((meta, InterleavedText(PLACEHOLDER if boxes else "", multi_modal=boxes)))
        subsets[subset] = examples
    metrics = omni3d_overall(subsets)
    name = basename(save_dir).replace(f"omni3d_{subset}", "omni3d_overall")
    write_json(join(dirname(save_dir), name, "metrics.json"), dict(metrics=metrics), indent=2)
    log.info(f"Omni3D Overall: AP3D {metrics['omni3d50_inv/AP3D']:.4f}, saved to {join(dirname(save_dir), name)}")


def split_outside_parens(s):
    parts = []
    depth = 0
    current = []
    for char in s:
        if char == '(':
            depth += 1
            current.append(char)
        elif char == ')':
            depth = max(0, depth - 1)  # avoid going negative on malformed input
            current.append(char)
        elif char == ',' and depth == 0:
            parts.append(''.join(current))
            current = []
        else:
            current.append(char)
    parts.append(''.join(current))
    return parts


def vixmo_point_eval_fixes(
    evaluation: TaskEvaluatorConfig,
    model: BaseModelConfig,
    eval_name: str | None = None,
) -> TaskEvaluatorConfig:
    """Use decoded timestamps and the hybrid stop rule for Molmo3 VixMo evaluation."""
    dataset = evaluation.data.dataset
    is_vixmo = dataset == "vixmo_points_point_eval" or (
        isinstance(dataset, VixMoPointsEvalConfig) and not dataset.as_3d_detection
    )
    selected_model = evaluation.model_config_override or model
    if not is_vixmo or not isinstance(selected_model, Molmo3Config):
        return evaluation

    fixed_model = deepcopy(selected_model)
    fixed_model.mm_preprocessor.video.use_frame_timestamps = True
    # mass rule for the first point, argmax after it; pure argmax left 13% of answers empty
    fixed_model.keep_pointing_bias = 0
    fixed_model.continuation_stop_argmax = True
    suffix = (
        f"frames{fixed_model.mm_preprocessor.video.max_frames}"
        "-frame-pts-hybrid-v2"
    )
    prefix = evaluation.eval_name or eval_name
    return replace(
        evaluation,
        model_config_override=fixed_model,
        eval_name=f"{prefix}-{suffix}" if prefix else suffix,
    )


def main():
    prepare_torchrun_environment()

    parser = argparse.ArgumentParser(prog="Evaluate a model on downstream tasks")
    parser.add_argument("checkpoint", nargs="+",
                        help="Checkpoint directory to evaluate (sharded or unsharded), or a run directory to use its latest checkpoint")
    parser.add_argument("--max_examples", type=int, default=-1,
                        help="Maximum number of examples to evaluate")
    parser.add_argument("--seq_len", default=None, type=int,
                        help="Max sequence length to use")
    parser.add_argument("--override_name", default=None)
    parser.add_argument("--fsdp", action="store_true")
    parser.add_argument("--device_batch_size", default=None)
    parser.add_argument("--eval_name",
                        help="Name to use as a prefix when saving results")
    parser.add_argument("--max_new_tokens", type=int, default=None,
                        help="Override max new tokens, otherwise use task-specific default")
    parser.add_argument("--num_workers", default=None, type=int)
    parser.add_argument("--checkpoint_interval", type=int, default=None,
                        help="Save partial predictions every N steps and resume from them on rerun")
    parser.add_argument("--prefetch_threads", default=None, type=int,
                        help="Examples to build concurrently inside one dataloader worker. "
                             "0 restores the serial fetch. Buys nothing on a dataset whose files "
                             "are already cached, and a lot on one whose are not, since only the "
                             "read latency overlaps.")
    parser.add_argument("--barrier_interval", default=None, type=int,
                        help="Sync the ranks every this many generation steps. Off by default. "
                             "The loop is otherwise collective-free, so a per-rank throughput "
                             "difference accumulates across the whole dataset and is paid in one "
                             "wait at the end, which the NCCL watchdog kills past "
                             "NCCL_TIMEOUT_MINUTES.")
    parser.add_argument("--max_crops", default=None, type=int)
    parser.add_argument("--min_crops", default=None, type=int)
    parser.add_argument("--keep_model_config", action="store_true",
                        help="Skip the launcher's crop/seq-len/frame "
                             "overrides this script applies (--max_crops/--min_crops are ignored).")
    parser.add_argument("--tasks", default="video")
    parser.add_argument(
        "--vixmo-point-eval-fixes", "--vixmo_point_eval_fixes",
        action=argparse.BooleanOptionalAction, default=True,
        help="Use decoded timestamps and the hybrid stop rule for Molmo3 VixMo evaluation "
             "(enabled by default).",
    )

    parser.add_argument("--output_dir",
                        help="Save predictions and metrics here instead of in the checkpoint directory")
    args, other_args = parser.parse_known_args()
    args.device_batch_size = args.device_batch_size or "4b-default"
    args.num_workers = args.num_workers if args.num_workers is not None else 4
    args.prefetch_threads = args.prefetch_threads if args.prefetch_threads is not None else 4
    tasks = []
    loss_eval_tasks = []
    for task_name in split_outside_parens(args.tasks):
        tasks += get_tasks(task_name)
        loss_eval_tasks += LOSS_EVAL_GROUPS.get(task_name, [])
    if not tasks:
        raise ValueError("No tasks given")

    log.info(f"Evaluating:\n" + '\n'.join(str(x) for x in tasks))

    def build_inf_evaluator(task, split):
        base_config = get_evaluation(name=task, split=split, seq_len=args.seq_len, max_examples=args.max_examples,
                                     num_workers=args.num_workers)
        base_config.data.prefetch_threads = args.prefetch_threads
        base_config.data.prefetch_out_of_order = True
        if args.device_batch_size == "4b-default":
            # task-specific default
            if (isinstance(task, str) and task.startswith("vixmo_points_point_eval")) or task in VIDEO_TRACK:
                device_batch_size = 1
            elif task in IMAGE_TASKS+IMAGE_POINTING:
                device_batch_size = 4
            else:
                device_batch_size = 2
        elif args.device_batch_size == "8b-default":
            if task in TEST_VAL_LONG_VIDEO_SUBTITLE or task in VIDEO_POINTING or task in VIDEO_TRACK:
                device_batch_size = 1
            elif task in IMAGE_TASKS+IMAGE_POINTING:
                device_batch_size = 4
            else:
                device_batch_size = 2
        else:
            device_batch_size = int(args.device_batch_size)
        eval_config = TaskEvaluatorConfig(
            label=base_config.label,
            data=replace(base_config.data, pad=None),
            evaluators=base_config.evaluators,
            loss_evaluation=False,
            use_default_evaluator=base_config.use_default_evaluator,
            sampling=base_config.sampling,
            device_batch_size=device_batch_size,
            subset_num_batches=None,
            max_examples=args.max_examples,
            max_new_tokens=args.max_new_tokens or base_config.max_new_tokens,
        )
        return eval_config

    inf_evaluators = []
    for task in tasks:
        if isinstance(task, tuple):
            task, split = task
        else:
            split = None
        inf_evaluators.append(build_inf_evaluator(task, split))
    for task in loss_eval_tasks:
        base_config = get_evaluation(name=task, seq_len=args.seq_len, max_examples=args.max_examples,
                                     num_workers=args.num_workers, for_inference=False)
        eval_config = TaskEvaluatorConfig(
            label=base_config.label,
            data=replace(base_config.data, pad="to_max" if args.fsdp else None),
            loss_evaluation=True,
            device_batch_size=4,
            subset_num_batches=None,
            max_examples=args.max_examples,
        )
        inf_evaluators.append(eval_config)

    for checkpoint in args.checkpoint:
        log.info(f"*"*40)
        log.info(f"Starting checkpoint {checkpoint}")
        log.info(f"*"*40)
        checkpoint_dir = select_checkpoint(checkpoint)
        model_cfg_path = resource_path(checkpoint_dir, "config.yaml")

        model_cfg = BaseModelConfig.load(model_cfg_path, key="model", validate_paths=False,
                                         override_name=args.override_name)
        max_crops = args.max_crops if args.max_crops is not None else 24
        if args.keep_model_config:
            # None so the vixmo override below falls back to model_cfg.
            model_cfg_384_frames = None
        else:
            model_cfg.mm_preprocessor.image.max_crops = max_crops
            model_cfg.mm_preprocessor.image.max_images = 20
            model_cfg.mm_preprocessor.image.min_crops = args.min_crops
            model_cfg_384_frames = deepcopy(model_cfg)
            model_cfg_384_frames.mm_preprocessor.video.max_frames = 384
            model_cfg.llm.max_sequence_length = 64000

        inf_evaluators = list(inf_evaluators)
        for ix, inf_evaluator in enumerate(inf_evaluators):
            if inf_evaluator.data.dataset == "vixmo_points_point_eval":
                inf_evaluators[ix] = replace(inf_evaluator, model_config_override=model_cfg_384_frames)
        if args.checkpoint_interval:
            inf_evaluators = [replace(e, checkpoint_interval=args.checkpoint_interval) for e in inf_evaluators]

        cfg = ModelEvaluatorConfig(
            evaluations=inf_evaluators,
            load_path=checkpoint_dir,
            console_log_interval=5,
            beaker_log_interval=5,
            seed=6198,
            barrier_interval=args.barrier_interval,
            precision="amp_bf16",
            pbar=False,
            eval_name=args.eval_name,
            fsdp=FSDPConfig(fsdp2=True) if args.fsdp else None,
            skip_if_metrics_cached=True,
            save_dir=args.output_dir,
            model=model_cfg,
            save_to_checkpoint_dir=args.output_dir is None,
        )

        config = OmegaConf.create(cfg)
        config.merge_with_dotlist([clean_opt(arg) for arg in other_args])
        cfg = cast(ModelEvaluatorConfig, OmegaConf.to_object(config))
        if args.vixmo_point_eval_fixes:
            cfg.evaluations = [
                vixmo_point_eval_fixes(evaluation, cfg.model, cfg.eval_name)
                for evaluation in cfg.evaluations
            ]
        cfg.evaluations = [spatial_eval_fixes(evaluation, cfg.model) for evaluation in cfg.evaluations]
        evaluator = cfg.build()
        evaluator.run()
        if get_global_rank() == 0:
            save_omni3d_overall(evaluator, cfg.evaluations)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
