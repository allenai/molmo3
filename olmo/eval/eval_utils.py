import logging
from copy import deepcopy
from dataclasses import replace
from typing import Union

from olmo.data.academic_datasets import MMSIBenchConfig
from olmo.data.dataset import BaseDatasetConfig
from olmo.data.video_datasets import VSIBenchConfig

from olmo.data.data_loader import DataLoaderConfig
from olmo.data.get_dataset import get_dataset_config_by_name
from olmo.eval.generation_evaluator import GenerationEvaluatorConfig
from olmo.eval.loss_evaluator import LossEvaluatorConfig
from olmo.eval.predictions_evaluator import SavePredictions


def get_evaluation(
    name: Union[str, BaseDatasetConfig],
    seq_len,
    max_examples,
    split=None,
    label=None,
    for_inference=True,
    num_workers=2,
    device_batch_size=None,
    persistent_workers=False,
    include_image=False,
    num_wandb_examples=32,
    response_logits_only=False,
) -> GenerationEvaluatorConfig:
    """Gets the default evaluation config for task (or task:split string) `name`"""
    if isinstance(name, str):
        # Track whether the split was given explicitly (task "name:split"). If so, fold it into the
        # label below so running multiple splits/tasks of one dataset in a single eval command (e.g.
        # argoverse2 :validation + :test, or academic_3dpoints_<ds> + academic_point_to_depth_<ds>)
        # yields distinct labels -- model_evaluator dedups/caches evaluations by label, so a shared
        # label silently drops or reuses another task's result.
        if ":" in name:
            name, split = name.split(":")
            split_in_name = True
        else:
            split_in_name = False

        if name == "chart_qa_weighted":
            name = "chart_qa"
        if name == "coco_2014_vqa_multi":
            name = "coco_2014_vqa"

        eval_only_tasks = [
            "mmmu",
            "mme",
            "math_vista",
            "real_world_qa",
            "seed_bench",
            "mmbench",
            "sugar_crepe",
        ]
        eval_only_tasks += [task_name + "_test" for task_name in eval_only_tasks]
        if name == "tall_qa_count":
            task_name = "tally_qa"
        elif name in eval_only_tasks:
            task_name = name + "_test" if not name.endswith("_test") else name
        else:
            task_name = name
        test_eval_tasks = [
            "mme_test",
            "real_world_qa_test",
            "real_world_qa_test",
            "count_bench",
            "seed_bench_test",
            "sugar_crepe_test",
            "count_bench_from_caption",
            "pointing_test",
            "video_eval_mc",
            "nextqa_mc",
            "ego_schema_test",
            "perception_test_test",
            "mlvu_mc_test",
            "long_video_bench_w_subtitle_test",
            "motionbench_test",
        ]
        if split is None:
            split = "test" if task_name in test_eval_tasks else "validation"
        dataset = get_dataset_config_by_name(task_name, split)
        # The TASK name, not dataset.name: the latter is bare (e.g. "ibims1_v6") and is shared by every
        # task built on that dataset.
        label = label or (f"{task_name}_{split}" if split_in_name else task_name)
    else:
        dataset = name
        label = label or dataset.name

    ds = DataLoaderConfig(
        dataset=dataset,
        sequence_length=seq_len,
        split=split,
        shuffle=True,
        drop_last=max_examples is not None and max_examples >= 0,
        num_workers=num_workers,
        pad=None,
        pin_memory=True,
        seed=691203,
        persistent_workers=persistent_workers,
        override_max_images=getattr(dataset, "EVAL_MAX_IMAGES", None),
    )

    if for_inference:
        return GenerationEvaluatorConfig(
            max_examples=max_examples,
            device_batch_size=device_batch_size,
            evaluators=[SavePredictions()],
            use_default_evaluator=True,
            label=label,
            data=ds,
            console_log_interval="${console_log_interval}",
            include_image=include_image,
        )

    else:
        return LossEvaluatorConfig(
            max_examples=max_examples,
            device_batch_size=device_batch_size,
            label=label,
            data=ds,
            console_log_interval="${console_log_interval}",
            response_logits_only=response_logits_only,
        )


def spatial_eval_fixes(evaluation, model):
    """Override `evaluation`'s model config to use up to 32 images, or 32 uniformly sampled frames
    (always including the last), for VSI-Bench and MMSI-Bench, as our reported results do"""
    if not isinstance(evaluation.data.dataset, (VSIBenchConfig, MMSIBenchConfig)):
        return evaluation
    fixed_model = deepcopy(evaluation.model_config_override or model)
    fixed_model.data_formatter.max_images = 32
    fixed_model.mm_preprocessor.image.max_images = 32
    if isinstance(evaluation.data.dataset, VSIBenchConfig):
        video = fixed_model.mm_preprocessor.video
        video.max_frames = 32
        video.frame_sample_mode = "uniform_last_frame"
        video.time_sampling = False
        video.max_fps = None
    return replace(evaluation, model_config_override=fixed_model)
