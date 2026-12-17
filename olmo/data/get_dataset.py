import dataclasses
import itertools
import logging
import re

from olmo.data.academic_datasets import OkVqaConfig, TabWMPDirectAnswerConfig, AndroidControlConfig, AI2DConfig, CountBenchQaConfig, RealWorldQaConfig, MathVistaConfig, MMMUConfig, ClockBenchConfig, MuirBenchConfig, MantisEvalConfig, MMSIBenchConfig, MantisInstructConfig, MMIUConfig, Tulu4FilteredConfig, Ego3dBenchConfig, BLINKConfig, PlotQaConfig, FigureQaConfig, DvQaConfig, SACoGold, SACoGoldSubset, SACoGoldV5, CocoRefExpConfig, CocoTrain
from olmo.data.safety_datasets import SIUOConfig, USBConfig, MMSafetyBenchConfig, HoliSafeConfig
from olmo.data.academic_datasets_manual import (
    ChartQaConfig, InfoQaConfig, SceneTextQaConfig, DocQaConfig, ScienceQAImageOnlyConfig,
    TextVqaConfig, AOkVqaConfig, Vqa2Config, TallyQaConfig, MulSetConfig, PointBenchConfig,
    ScreenSpotV2Config, ScreenSpotProConfig,
    Molmo2SyntheticPointConfig, AriaUiDataConfig, OSWorldGConfig,
)
from olmo.data.dataset import Dataset, BaseDatasetConfig
from olmo.data.det3d_datasets import Omni3DConfig, WildDet3DConfig
from olmo.data.pixmo_datasets import PixMoDocsConfig, PixMoCountConfig, PixMoCapQaConfig, PixMoCapConfig, PixMoPointExplanationsConfig, PixMoAskModelAnythingConfig, PixMoPointsEvalConfig, CoSynConfig, CorrectionQaConfig, CoSynMultiDocsConfig
from olmo.data.video_datasets import LLaVAVideo178KConfig, MVBenchConfig, TempCompassConfig, VideoMMEConfig, EgoSchemaConfig, PerceptionTestConfig, MLVUConfig, LongVideoBenchConfig, NeXTQAConfig, LVBenchConfig, CLEVRERConfig, STARConfig, FunQAConfig, TGIFConfig, IntentQAConfig, VideoLocalizedNarrativesConfig, RoadTextVQAConfig, PaxionConfig, CinepileHfConfig, TVQAConfig, VideoEvalProMCConfig, SportsQAConfig, ActivityNetConfig, COINConfig, Youcook2Config, MomentsInTimeConfig, NewsVideoQAConfig, SUTDTrafficQAConfig, SocialIQ2Config, How2QAConfig, EpicKitchensConfig, VideoLocalizedNarrativesCaptionHfConfig, QVHighlightsConfig, TomatoConfig, MotionBenchConfig, Ego4dCachedClipsConfig, CountixConfig, Kinetics710Config, CharadesSTAConfig, MotionBenchCaptionConfig, CameraBenchTrainConfig, AcademicTrackingPointsConfig, VSIBenchConfig
from olmo.data.video_object_tracking_datasets import get_video_object_track_prompt_type, MevisConfig, BurstConfig, RefYoutubeVOSConfig, RefDavis17Config, LVVISConfig, YTVISConfig, ViCaSConfig, ReVOSConfig, MoCAConfig, ReasonVOSConfig, ProlificConfig, BboxSinglePointTrackConfig, Molmo2VideoTrackEval
from olmo.data.vixmo_datasets import VixMoCaptionsConfig, VixMoCaptionsEvalConfig, VixMoSynCaptionsQAConfig, VixMoSynCaptionsSubtitleQAConfig, VixMoPointsConfig, VixMoPointsEvalConfig, VixMoHumanQAConfig
from olmo.registry import registry
from olmo.data.er_registry import get_er_dataset_config

# Imported just so they can be used with `eval`
from olmo.data.det3d_datasets_hf import Molmo3DDetHfConfig, Molmo3DetHfAsVideo
from olmo.data.olmocr_datasets import OlmOcrMixConfig
from olmo.data.spatial_benchmarks import MindCubeBenchConfig


def get_dataset_by_name(dataset_name, split) -> Dataset:
    return get_dataset_config_by_name(dataset_name, split).build(split)


def get_dataset_config_by_name(dataset_name, split=None):
    if "(" in dataset_name:
        logging.info(f"Evaluating {dataset_name}")
        dataset = eval(dataset_name)
        assert isinstance(dataset, BaseDatasetConfig)
        return dataset

    # The public Molmo2 track benchmark, as `molmo2_video_track_eval_{config}[_sample_fps_{n}]`.
    # Byte-identical to the internal `prolific_molmo2_track_benchmark_121325_final_category_*`
    # entries below, so it must be matched before the generic tracking-name parser.
    match = re.fullmatch(r"molmo2_video_track_eval_(\w+?)(?:_sample_fps_(\d+))?", dataset_name)
    if match and match.group(1) in Molmo2VideoTrackEval.CONFIGS:
        kw = {} if match.group(2) is None else dict(sampling_fps=int(match.group(2)))
        return Molmo2VideoTrackEval(config=match.group(1), **kw)

    # Video Object Tracking Datasets
    # Supported format: {dataset}_{prompt_type}_fps_{fps}_sample_{sampling_type}_{value}
    video_object_track_prompt = get_video_object_track_prompt_type(dataset_name)
    if video_object_track_prompt:
        ''' Extract video object tracking parameters from dataset name'''
        dataset_class, rest = dataset_name.split("_", 1)
        video_object_track_kwargs = {"prompt_type": video_object_track_prompt}
        # fps_match = re.search(r"fps_(\d+)", dataset_name)
        fps_match = re.search(r"(?<!sample_)fps_(\d+)(?:_|$)", dataset_name) # ensure not sample_fps
        sample_fps_match = re.search(r"sample_fps_(\d+)", dataset_name)
        interval_seconds_match = re.search(r"interval_seconds_(\d+\.?\d*)", dataset_name)
        max_objects_match = re.search(r"max_objects_(\d+)", dataset_name)
        if fps_match:
            video_object_track_kwargs["video_fps"] = int(fps_match.group(1))
        if sample_fps_match:
            video_object_track_kwargs["sampling_fps"] = int(sample_fps_match.group(1))
        if interval_seconds_match:
            video_object_track_kwargs["interval_seconds"] = float(interval_seconds_match.group(1))
        if max_objects_match:
            video_object_track_kwargs["max_objects"] = int(max_objects_match.group(1))

        # Extract predicted points if applicable
        predicted_points_match = re.search(r"_predicted_points=(.+\.json)$", dataset_name)
        if predicted_points_match:
            video_object_track_kwargs["predicted_points_file"] = predicted_points_match.group(1)

        kw = video_object_track_kwargs
        if dataset_class == "mevis":
            return MevisConfig(**kw)
        elif dataset_class == "burst":
            return BurstConfig(**kw)
        elif dataset_class == "ref-yt-vos":
            return RefYoutubeVOSConfig(**kw)
        elif dataset_class == "ref-davis17":
            return RefDavis17Config(**kw)
        elif dataset_class == "lv-vis":
            return LVVISConfig(**kw)
        elif dataset_class == "yt-vis":
            return YTVISConfig(**kw)
        elif dataset_class == "vicas":
            return ViCaSConfig(**kw)
        elif dataset_class == "revos":
            return ReVOSConfig(**kw)
        elif dataset_class == "moca":
            return MoCAConfig(**kw)
        elif dataset_class == "reasonvos":
            return ReasonVOSConfig(**kw)
        elif dataset_class == "prolific":
            subset_name = rest.split(video_object_track_prompt)[0][:-1]  # strip trailing '_'
            return ProlificConfig(subset_name=subset_name, **kw)
        elif dataset_class == "bbox-single-point-track":
            subset_name = rest.split(video_object_track_prompt)[0][:-1]  # strip trailing '_'
            return BboxSinglePointTrackConfig(subset_name=subset_name, **kw)

    if dataset_name == "llava_video_178k_mc":
        return LLaVAVideo178KConfig(answer_type="multi_choice")
    if dataset_name == "llava_video_178k_mc_split":
        return LLaVAVideo178KConfig(answer_type="multi_choice", max_per_video=12)
    if dataset_name == "llava_video_178k_mc_flat":
        return LLaVAVideo178KConfig(answer_type="multi_choice", flat=True)
    if dataset_name == "llava_video_178k_oe":
        return LLaVAVideo178KConfig(answer_type="open_ended")
    if dataset_name == "llava_video_178k_oe_flat":
        return LLaVAVideo178KConfig(answer_type="open_ended", flat=True)
    if dataset_name == "llava_video_178k_cap":
        return LLaVAVideo178KConfig(answer_type="caption")
    if dataset_name == "llava_video_178k_cap_v2":
        return LLaVAVideo178KConfig(answer_type="caption", partition="default_with_2k_heldout")
    if dataset_name == "llava_video_178k_cap_frame_cap":
        return LLaVAVideo178KConfig(answer_type="caption", partition="default_with_2k_heldout", include_frame_captions=True)
    if dataset_name == "llava_video_178k_cap_v3":
        return LLaVAVideo178KConfig(answer_type="caption_no_question", partition="default_with_2k_heldout")
    if dataset_name == "llava_video_178k_cap_v3_dbg":
        return LLaVAVideo178KConfig(answer_type="none", partition="default_with_2k_heldout")
    if dataset_name == "llava_video_178k_cap_flat":
        return LLaVAVideo178KConfig(answer_type="caption", flat=True)
    if dataset_name == "llava_video_178k_cap_no_prompt":
        return LLaVAVideo178KConfig(answer_type="caption_no_prompt")
    if dataset_name == "llava_video_human_cap":
        return LLaVAVideo178KConfig(
            answer_type="caption",
            id_source=f"video_captions/video-captions-9k.parquet",
            cap_source="human",
        )
    if dataset_name == "llava_video_human_cap_id_lv":
        return LLaVAVideo178KConfig(
            answer_type="caption",
            id_source=f"video_captions/video-captions-9k.parquet",
            cap_source="lv",
        )
    if dataset_name == "llava_video_oe_academic":
        return LLaVAVideo178KConfig(
            answer_type="open_ended",
            subset="academic",
        )
    if dataset_name == "llava_video_mc_academic":
        return LLaVAVideo178KConfig(
            answer_type="multi_choice",
            subset="academic",
        )
    if dataset_name == "video_caps_human":
        return VixMoCaptionsConfig(subset="all", include_video_caption=True)
    if dataset_name == "video_caps_human_baseline":
        return LLaVAVideo178KConfig(
            answer_type="caption",
            id_source="video_datasets/video_captions/llava_baseline_caps_36k.parquet",
            cap_source="lv",
            cap_kw="llava_caption",
        )
    if dataset_name == "vixmo_merged_1frame":
        return VixMoCaptionsConfig(
            subset="all",
            n_frame_captions=1,
            include_merged_caption=True,
            include_video_image_merged_caption=True,
        )
    if dataset_name == "vixmo_merged_1frame_filtered":
        return VixMoCaptionsConfig(
            subset="all",
            n_frame_captions=1,
            include_merged_caption=True,
            include_video_image_merged_caption=True,
            version="v2_filtered",
        )
    if dataset_name == "vixmo_merged_1frame_v3":
        return VixMoCaptionsConfig(
            subset="all",
            n_frame_captions=1,
            include_merged_caption=True,
            include_video_image_merged_caption=True,
            version="v3",
        )
    if dataset_name == "vixmo_v3":
        return VixMoCaptionsConfig(
            subset="all",
            n_frame_captions=1,
            include_video_caption=True,
            include_merged_caption=True,
            # include_video_image_merged_caption=True,
            version="v3",
        )
    if dataset_name == "vixmo_image_merged":
        return VixMoCaptionsConfig(
            subset="all",
            include_video_image_merged_caption=True,
        )
    if dataset_name == "vixmo3_image_merged":
        return VixMoCaptionsConfig(
            subset="all",
            include_video_image_merged_caption=True,
            version="v3",
        )
    if dataset_name == "vixmo_top_leval_captions":
        return VixMoCaptionsConfig(
            subset="all",
            include_video_transcript=False,
            include_video_caption=True,
            include_merged_caption=True,
            include_video_image_merged_caption=True,
        )
    if dataset_name == "vixmo3_top_level_captions":
        return VixMoCaptionsConfig(
            subset="all",
            include_video_transcript=False,
            include_video_caption=True,
            include_merged_caption=True,
            include_video_image_merged_caption=True,
            version="v3",
        )
    if dataset_name == "vixmo3_top_level_captions_min_3":
        return VixMoCaptionsConfig(
            subset="all",
            include_video_transcript=False,
            include_video_caption=True,
            include_merged_caption=True,
            include_video_image_merged_caption=True,
            min_score=3,
            version="v3",
        )
    if dataset_name == "vixmo3_captions_min_3":
        return VixMoCaptionsConfig(
            subset="all",
            include_video_transcript=False,
            include_video_caption=False,
            include_merged_caption=False,
            include_video_image_merged_caption=True,
            min_score=3,
            version="v3",
        )
    if dataset_name == "vixmo3_short_captions_min_3":
        return VixMoCaptionsConfig(
            subset="all",
            include_video_transcript=False,
            include_video_caption=True,
            include_merged_caption=False,
            include_video_image_merged_caption=False,
            min_score=3,
            version="v3",
        )
    if dataset_name == "vixmo3_top_level_captions_min_3_1frame":
        return VixMoCaptionsConfig(
            subset="all",
            include_video_transcript=False,
            include_video_caption=True,
            include_merged_caption=True,
            include_video_image_merged_caption=True,
            n_frame_captions=1,
            min_score=3,
            version="v3",
        )
    if dataset_name == "vixmo3_top_level_no_merged":
        return VixMoCaptionsConfig(
            subset="all",
            include_video_transcript=False,
            include_video_caption=True,
            include_merged_caption=True,
            include_video_image_merged_caption=False,
            version="v3",
        )
    if dataset_name == "vixmo_clips":
        return VixMoCaptionsConfig(
            subset="all",
            n_clip_captions=4,
            version="v3",
        )

    if dataset_name == "vixmo_top_level_captions0.1":
        return VixMoCaptionsConfig(
            subset="all",
            include_video_transcript=False,
            include_video_caption=True,
            include_merged_caption=True,
            include_video_image_merged_caption=True,
            weight=0.1,
        )
    if dataset_name == "vixmo_with_clip_merged":
        return VixMoCaptionsConfig(
            subset="all",
            include_merged_caption=True,
            include_video_image_merged_caption=True,
        )
    if dataset_name == "vixmo_top_leval_captions_2clip":
        return VixMoCaptionsConfig(
            subset="all",
            include_video_caption=True,
            include_merged_caption=True,
            include_video_transcript=True,
            include_video_image_merged_caption=True,
            n_clip_captions=2,
        )
    if dataset_name == "vixmo_top_leval_captions_2frame":
        return VixMoCaptionsConfig(
            subset="all",
            include_video_caption=True,
            include_merged_caption=True,
            include_video_transcript=True,
            include_video_image_merged_caption=True,
            n_frame_captions=2,
            max_caption_per_video=10,
        )
    if dataset_name == "video_caps_human_expand_10":
        return VixMoCaptionsConfig(
            subset="all",
            include_video_caption=True,
            expanded_clip_captions=10,
        )
    if dataset_name == "video_caps_human_expand_10_merged":
        return VixMoCaptionsConfig(
            include_video_caption=True,
            expanded_clip_captions=10,
        )
    if dataset_name == "video_caps_human_expand_10_clip_video":
        return VixMoCaptionsConfig(
            include_video_caption=True,
            expanded_clip_captions=10,
            clip_video=True,
        )
    if dataset_name == "video_caps_human_all_video_keywords":
        return VixMoCaptionsConfig(
            include_merged_caption=True,
            include_video_caption=True,
            include_video_transcript=True,
        )
    if dataset_name == "vixmo2_top_level_no_trans":
        return VixMoCaptionsConfig(
            subset="all",
            include_video_caption=True,
            include_merged_caption=True,
            include_video_transcript=False,
            include_video_image_merged_caption=True,
        )
    if dataset_name == "video_caps_expand_10_plus_frame_captions":
        return VixMoCaptionsConfig(
            subset="all",
            include_video_image_merged_caption="video_image_merged_caption",
            include_video_caption=True,
            expanded_clip_captions=10,
            n_frame_captions=100,  # all frames captions
        )
    if dataset_name in ["video_caps_human_video_image_merged_caption", "vixmo_image_merged_caption"]:
        return VixMoCaptionsConfig(
            subset="all",
            include_video_image_merged_caption=True,
        )
    if dataset_name in ["vixmo_image_merged_caption_filtered"]:
        return VixMoCaptionsConfig(
            subset="all",
            include_video_image_merged_caption=True,
            version="v2_filtered",
        )

    if dataset_name == "vixmo_syn_video_capqa":
        return VixMoSynCaptionsQAConfig()
    if dataset_name == "vixmo_syn_video_capqa_v2":
        return VixMoSynCaptionsQAConfig(version='v2')
    if dataset_name == "vixmo_syn_video_capqa_v2_no_count":
        return VixMoSynCaptionsQAConfig(
            version='v2',
            exclude_counting=True,
        )
    if dataset_name == "vixmo_syn_video_capqa_v3":
        return VixMoSynCaptionsQAConfig(
            version='v3',
            exclude_counting=True,
        )
    if dataset_name == "vixmo_syn_video_capqa_long":
        return VixMoSynCaptionsQAConfig(
            version='long',
        )
    if dataset_name == "vixmo_syn_video_capqa_long2":
        return VixMoSynCaptionsQAConfig(
            version='long2',
        )
    if dataset_name == "vixmo_syn_video_capqa_long3":
        return VixMoSynCaptionsQAConfig(
            version='long3',
        )
    if dataset_name == 'vixmo_syn_video_capqa_with_sub_v2':
        return VixMoSynCaptionsSubtitleQAConfig(version='v2')
    if dataset_name == 'vixmo_human_qa':
        return VixMoHumanQAConfig()
    if dataset_name == 'vixmo_human_qa_flat':
        return VixMoHumanQAConfig()  # flat param not supported in config, dropped

    if dataset_name == "vixmo_caps_eval":
        return VixMoCaptionsEvalConfig()
    if dataset_name == "vixmo_caps_eval2":
        return VixMoCaptionsEvalConfig(version='v2')

    if dataset_name == "academic_points":
        return AcademicTrackingPointsConfig(max_points=60, flat=True)
    if dataset_name == "academic_points_point_then_count":
        return AcademicTrackingPointsConfig(max_points=60, mode=("point_count",), flat=True)
    if dataset_name == "academic_points_count":
        return AcademicTrackingPointsConfig(max_points=60, mode=["count"], flat=True)

    if dataset_name == "academic_points_count_clip_63s":
        return AcademicTrackingPointsConfig(max_points=60, max_seconds=63, mode=["count"], load_clip_times_from_metadata=True)
    if dataset_name == "lvvis_count_clip_63s":
        return AcademicTrackingPointsConfig(max_points=60, max_seconds=63, mode=["count"], subset="lvvis", load_clip_times_from_metadata=True)
    if dataset_name == "burst_count_clip_63s":
        return AcademicTrackingPointsConfig(max_points=60, max_seconds=63, mode=["count"], subset="burst", load_clip_times_from_metadata=True)

    if dataset_name == "academic_point_train_clip_63s_max100":
        return AcademicTrackingPointsConfig(max_points=100, max_seconds=63, mode=["point_count", "point"], load_clip_times_from_metadata=True)
    if dataset_name == "academic_point_train_clip_63s":
        return AcademicTrackingPointsConfig(max_seconds=63, mode=["point_count", "point"], load_clip_times_from_metadata=True)

    if dataset_name.startswith("academic_points_clip_63s"):
        parts = dataset_name.split("_")
        if parts[-1] in ["lvvis", "burst", "ovis", "refdavis17", "mevis", "refyoutube"]:
            fps, subset = parts[-2:]
        else:
            fps, subset = parts[-1], "all"
        fps = float(fps.replace("fps", ""))
        return AcademicTrackingPointsConfig(
            max_points=60, max_seconds=63, mode=["point_count", "point"],
            subset=subset,
            fake_timestamp_fps=fps,
            load_clip_times_from_metadata=True)

    if dataset_name.startswith("academic_points_mf384"):
        return AcademicTrackingPointsConfig(
            max_points=60,
            max_raw_duration=191,
            max_seconds=191,
            mode=["point_count", "point"],
            load_clip_times_from_metadata=False,
        )

    if dataset_name == "academic_points_rnd_fps":
        return AcademicTrackingPointsConfig(
            max_points=60,
            max_seconds=63,
            mode=["point_count"],
            load_clip_times_from_metadata=True,
            fake_fps_candidates=[0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0],
        )

    if dataset_name == "vixmo_points":
        return VixMoPointsConfig(max_points=60)

    if dataset_name == "vixmo_points_point_eval":
        return VixMoPointsEvalConfig()
    if dataset_name == "vixmo_points_count":
        assert split is not None
        if split in ["val", "test"]:
            return VixMoPointsConfig(flat=True, max_points=60, mode=["point_count"], capability="count")
        else:
            return VixMoPointsConfig(mode=["point_count"], max_points=60)

    if dataset_name == "vixmo_points_point_then_count":
        return VixMoPointsConfig(mode=["point_count"], max_points=60)

    if dataset_name == "vixmo_points_count_then_point":
        return VixMoPointsConfig(mode=["count_point"], max_points=60)

    if dataset_name in "vixmo_points_count_clip_63s":
        if split in ["val", "test"]:
            return VixMoPointsConfig(flat=True, max_points=60, max_seconds=63, mode=["count"], capability="count", load_clip_times_from_metadata=True)
        else:
            return VixMoPointsConfig(max_points=60, max_seconds=63, mode=["count"], load_clip_times_from_metadata=True)

    if dataset_name in "vixmo_points_train_clip_63s_max100":
        return VixMoPointsConfig(max_points=100, max_seconds=63, mode=["point", "point_count"], load_clip_times_from_metadata=True)

    if dataset_name.startswith("vixmo_points_clip_63s"):
        fps = float(dataset_name.split("_")[-1].replace("fps", ""))
        return VixMoPointsConfig(max_points=60, max_seconds=63, mode=["point_count"], fake_timestamp_fps=fps, load_clip_times_from_metadata=True)

    if dataset_name == "vixmo_points_rnd_fps":
        return VixMoPointsConfig(
            max_points=60,
            max_seconds=63,
            mode=["point_count"],
            load_clip_times_from_metadata=True,
            fake_fps_candidates=[0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0],
        )

    if dataset_name.startswith("vixmo_points_oversample_no_clip"):
        return VixMoPointsConfig(
            max_points=60,
            max_seconds=-1,
            mode=["point_count", "point"],
            load_clip_times_from_metadata=False,
            multi_message_short_clips=True,
            oversample=True,
            p_multi_turn=0.2,
        )

    if dataset_name.startswith("vixmo_points_oversample"):
        return VixMoPointsConfig(
            max_points=60,
            max_seconds=63,
            mode=["point_count", "point"],
            load_clip_times_from_metadata=True,
            multi_message_short_clips=True,
            oversample=True,
            p_multi_turn=0.2,
        )
    if dataset_name.startswith("vixmo_points_minmax"):
        min_points = int(dataset_name.split("_")[3])
        max_points = int(dataset_name.split("_")[4])
        clip = not "no_clip" in dataset_name
        flat = not clip
        count_only = "count_only" in dataset_name
        rnd_fps = "rnd_fps" in dataset_name
        include_unsure = "include_unsure" in dataset_name
        return VixMoPointsConfig(
            flat=flat,
            min_points=min_points,
            max_points=max_points,
            max_seconds=63 if clip else -1,
            mode=["count"] if count_only else ["point_count", "point"],
            load_clip_times_from_metadata=clip,
            fake_fps_candidates=[0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0] if rnd_fps else None,
            include_unsure=include_unsure,
            multi_message_short_clips=True,
        )

    if dataset_name.startswith("vixmo_points_mf384_minmax"):
        min_points = int(dataset_name.split("_")[4])
        max_points = int(dataset_name.split("_")[5])
        return VixMoPointsConfig(
            min_points=min_points,
            max_points=max_points,
            max_raw_duration=191,
            max_seconds=191,
            multi_message_short_clips=True,
        )

    if dataset_name == "vixmo_points_objects":
        return VixMoPointsConfig(
            max_points=60,
            max_seconds=63,
            subset="object",
            mode=["point_count"],
            fake_timestamp_fps=fps,
            load_clip_times_from_metadata=True,
            fake_fps_candidates=[0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0],
        )

    if dataset_name.startswith("video_eval_pro_mc"):
        return VideoEvalProMCConfig(use_resize="_use_resize" in dataset_name)
    if dataset_name == "motionbench_train":
        return MotionBenchCaptionConfig()
    if dataset_name.startswith("motionbench"):
        return MotionBenchConfig()
    if dataset_name == "mvbench_1k":
        return MVBenchConfig(sample=1000)
    if dataset_name.startswith("mvbench"):
        return MVBenchConfig()
    if dataset_name.startswith("temp_compass"):
        dataset_name = dataset_name.replace("_disable_api", "")
        task = '_'.join(dataset_name.split("_")[2:]) if len(dataset_name.split("_")) > 2 else "all"
        return TempCompassConfig(task=task)
    if dataset_name == "video_mme_w_subtitle":
        return VideoMMEConfig(duration="all", with_subtitle=True)
    if dataset_name.startswith("video_mme"):
        parts = dataset_name.split("_")
        duration = "all" if len(parts) <= 2 else parts[2]
        return VideoMMEConfig(duration=duration, with_subtitle=False)
    if dataset_name.startswith("perception_test"):
        return PerceptionTestConfig()
    if dataset_name.startswith("ego_schema"):
        return EgoSchemaConfig()
    if dataset_name.startswith("mlvu_mc"):
        if "use_resize" in dataset_name:
            return MLVUConfig(task="multiple-choice", use_resize=True)
        return MLVUConfig(task="multiple-choice")
    if dataset_name == "mlvu_gen":
        return MLVUConfig(task="generation")
    if dataset_name == "lvbench":
        return LVBenchConfig()
    if dataset_name.startswith("long_video_bench_no_subtitle"):
        parts = dataset_name.split("_")
        duration_group = "all" if len(parts) <= 5 else parts[5]
        return LongVideoBenchConfig(allow_subtitle=False, duration_group=duration_group)
    if dataset_name.startswith("long_video_bench_w_subtitle"):
        return LongVideoBenchConfig(with_subtitle=True)
    if dataset_name.startswith("long_video_bench") and not dataset_name.startswith("long_video_bench_no_subtitle") and not dataset_name.startswith("long_video_bench_caption"):  # Workaround since we don't have elif
        parts = dataset_name.split("_")
        duration_group = "all" if len(parts) <= 3 else parts[3]
        return LongVideoBenchConfig(allow_subtitle=True, duration_group=duration_group)
    if dataset_name.startswith("nextqa_mc"):
        return NeXTQAConfig(task="multiple-choice")
    if dataset_name == "clevrer":
        return CLEVRERConfig(max_per_video=10)
    if dataset_name == "clevrer_multi_correct":
        return CLEVRERConfig(max_per_video=10, include_multiple_correct=True)
    if dataset_name == "star":
        return STARConfig(max_per_video=10)
    if dataset_name == "star_mc":
        return STARConfig(max_per_video=10, answer_type="multi_choice")
    if dataset_name == "funqa":
        return FunQAConfig(max_per_video=10)
    if dataset_name == "tgif":
        return TGIFConfig()
    if dataset_name == "intent_qa":
        return IntentQAConfig()
    if dataset_name == "video_localized_narratives":
        return VideoLocalizedNarrativesConfig()
    if dataset_name == "video_localized_narratives_caption":
        return VideoLocalizedNarrativesCaptionHfConfig()
    if dataset_name == "road_text_vqa":
        return RoadTextVQAConfig()
    if dataset_name == "paxion":
        return PaxionConfig()
    if dataset_name == "cinepile":
        return CinepileHfConfig(with_subtitle=False)
    if dataset_name == "kinetics":
        return Kinetics710Config()
    if dataset_name == "kinetics_qa":
        return Kinetics710Config(qa_format=True)
    if dataset_name == "charades_sta":
        return CharadesSTAConfig()
    if dataset_name == "charades_sta_qa":
        return CharadesSTAConfig(qa_format=True)
    if dataset_name == "charades_sta_all":
        return CharadesSTAConfig(task="all")
    if dataset_name == "charades_sta_all_qa":
        return CharadesSTAConfig(task="all", qa_format=True)
    if dataset_name == "cinepile_with_sub":
        return CinepileHfConfig(with_subtitle=True)
    if dataset_name == "tvqa":
        return TVQAConfig()
    if dataset_name == "tvqa_with_sub":
        return TVQAConfig(with_subtitle=True)
    if dataset_name == "sportsqa_oe":
        return SportsQAConfig()
    if dataset_name == "camerabench_qa":
        return CameraBenchTrainConfig()
    if dataset_name == "countix_oe":
        return CountixConfig(answer_format='oe')
    if dataset_name == "countix_mc":
        return CountixConfig(answer_format='mc')
    if dataset_name == "activitynet_caption":
        return ActivityNetConfig(task="captioning")
    if dataset_name == "activitynet_qa":
        return ActivityNetConfig(task="qa")
    if dataset_name == "activitynet_all":
        return ActivityNetConfig(task="all")
    if dataset_name == "activitynet_all_qa":
        return ActivityNetConfig(task="all", qa_format=True)
    if dataset_name == "how2qa":
        return How2QAConfig()
    if dataset_name == "news_video_qa":
        return NewsVideoQAConfig()
    if dataset_name == "news_video_qa_filtered":
        return NewsVideoQAConfig(filter_empty_answers=True)
    if dataset_name == "sutd_trafficqa":
        return SUTDTrafficQAConfig()
    if dataset_name == "social_iq2":
        return SocialIQ2Config()
    if dataset_name == "epic_kitchens":
        return EpicKitchensConfig()
    if dataset_name == "epic_kitchens_qa":
        return EpicKitchensConfig(qa_format=True)
    if dataset_name == "ego4d_all":
        return Ego4dCachedClipsConfig(task="all")
    if dataset_name == "coin":
        return COINConfig()
    if dataset_name == "coin_qa":
        return COINConfig(qa_format=True)
    if dataset_name == "coin_all_qa":
        return COINConfig(task="all", qa_format=True)
    if dataset_name == "youcook2_caption_clip":
        return Youcook2Config(task="caption_clip")
    if dataset_name == "youcook2_caption_start_end":
        return Youcook2Config(task="caption_start_end")
    if dataset_name == "youcook2_all":
        return Youcook2Config(task="all")
    if dataset_name == "youcook2_qa":
        return Youcook2Config(task="caption_clip", qa_format=True)
    if dataset_name == "youcook2_all_qa":
        return Youcook2Config(task="all", qa_format=True)
    if dataset_name == "moments_in_time":
        return MomentsInTimeConfig()
    if dataset_name == 'moments_in_time_qa':
        return MomentsInTimeConfig(qa_format=True)
    if dataset_name.startswith("qv_highlights"):  # Allowed -> qv_highlights_min_0.7
        parts = dataset_name.split("_")
        if len(parts) == 4 and "min" == parts[2]:
            return QVHighlightsConfig(minimum=float(parts[3]))
        return QVHighlightsConfig()
    if dataset_name == "tomato":
        return TomatoConfig()

    if dataset_name in ["scifi_document_qa", "pixmo_docs_other"]:
        return PixMoDocsConfig(doc_type="other")
    elif dataset_name in ["scifi_table_qa", "pixmo_docs_tables"]:
        return PixMoDocsConfig(doc_type="tables")
    elif dataset_name in ["scifi_diagram_qa", "pixmo_docs_diagrams"]:
        return PixMoDocsConfig(doc_type="diagrams")
    elif dataset_name in ["scifi_charts_qa", "pixmo_docs_charts"]:
        return PixMoDocsConfig(doc_type="charts")

    elif dataset_name in ["pixmo_docs_other_flat"]:
        return PixMoDocsConfig(doc_type="other", flat=True)
    elif dataset_name in ["pixmo_docs_charts_flat"]:
        return PixMoDocsConfig(doc_type="charts", flat=True)
    elif dataset_name in ["pixmo_docs_tables_flat"]:
        return PixMoDocsConfig(doc_type="tables", flat=True)
    elif dataset_name in ["pixmo_docs_diagrams_flat"]:
        return PixMoDocsConfig(doc_type="diagrams", flat=True)

    # CoSyn-400K / CoSyn-point
    doc_types = [
        "chart", "chemical", "circuit", "diagram",
        "document", "graphic", "math", "music",
        "nutrition", "table"
    ]
    cosyn_dataset_names = [f"cosyn_{doc_type}{suffix}{flat}" for doc_type, suffix, flat in
                           itertools.product(doc_types, ["", "_exp"], ["", "_flat"])]
    if dataset_name in cosyn_dataset_names:
        doc_type = dataset_name.split("_")[1]
        flat = dataset_name.endswith("_flat")
        return CoSynConfig(doc_type=doc_type, use_exp=dataset_name.endswith("_exp"), flat=flat)
    elif dataset_name.startswith("cosyn_multidoc"):
        parts = dataset_name.split("_")
        if parts[-1] == "exp":
            exp = True
            doc_type = parts[-2]
        else:
            exp = False
            doc_type = parts[-1]
        return CoSynMultiDocsConfig(doc_type=doc_type, use_exp=exp, max_images=5)

    elif dataset_name in ["sa_co_gold_point_2k_mp"]:
        return SACoGold(segmentation=False, sample=2560, prompt_kind="model")
    elif dataset_name in ["sa_co_gold_point_4k_mp"]:
        return SACoGold(segmentation=False, sample=4096, prompt_kind="model")
    elif dataset_name in ["sa_co_gold_point_mp"]:
        return SACoGold(segmentation=False, sample=None, prompt_kind="model")
    elif dataset_name.startswith("sa_co_gold_v5_"):
        # sa_co_gold_v5_point / sa_co_gold_v5_seg, with an optional _k<N> negative cap
        parts = dataset_name[len("sa_co_gold_v5_"):].split("_")
        assert parts[0] in ("point", "seg"), f"Unknown sa_co_gold_v5 kind {parts[0]!r}"
        kwargs = dict(segmentation=parts[0] == "seg", prompt_kind="model")
        for part in parts[1:]:
            # p<N>/pall caps the positives, k<N> the negatives
            if part == "pall":
                kwargs["n_positive"] = None
            elif part.startswith("p"):
                kwargs["n_positive"] = int(part[1:])
            elif part.startswith("k"):
                kwargs["n_negative"] = int(part[1:])
            else:
                raise ValueError(f"Unknown sa_co_gold_v5 option {part!r} in {dataset_name}")
        return SACoGoldV5(**kwargs)
    elif dataset_name in ["sa_co_gold_subset"]:
        return SACoGoldSubset()
    elif dataset_name in ["sa_co_gold_subset_mp"]:
        return SACoGoldSubset(prompt_kind="model")
    elif dataset_name in ["sa_co_gold_subset_2k"]:
        return SACoGoldSubset(subsample=2048)
    elif dataset_name in ["sa_co_gold_subset_1k"]:
        return SACoGoldSubset(subsample=1024)
    # More than 60 points will start getting truncated anyway with a seq. len of 2304
    elif dataset_name in ["pixmo_count_train"]:
        return PixMoCountConfig(counting="both")

    # PixMo-Point-Explanations
    elif dataset_name in ["point_qa", "pixmo_pointing_explanations"]:
        return PixMoPointExplanationsConfig(split_groups=True)

    # PixMo-Count
    elif dataset_name in ["fast_flickr_count_qa_point_count", "pixmo_count_counting"]:
        return PixMoCountConfig(counting=True)
    elif dataset_name in ["fast_flickr_count_qa_pointing", "pixmo_count"]:
        return PixMoCountConfig(counting=False)

    # PixMo-AskModelAnything
    elif dataset_name in ["user_qa", "pixmo_ask_model_anything"]:
        return PixMoAskModelAnythingConfig()
    elif dataset_name in ["pixmo_ask_model_anything_flat"]:
        return PixMoAskModelAnythingConfig(flat=True)
    elif dataset_name in ["pixmo_ask_model_anything_flat_2k"]:
        return PixMoAskModelAnythingConfig(flat=True, sample=2048, skip_counting=True)

    # PixMo-CapQa
    elif dataset_name in ["synthetic_qa_v3", "pixmo_cap_qa"]:
        return PixMoCapQaConfig()
    elif dataset_name in ["synthetic_qa_v3_as_user_qa", "pixmo_cap_qa_as_user_qa"]:
        return PixMoCapQaConfig(style="user_qa")

    if dataset_name in ["cockatoo_and_transcript_712k_sept6", "pixmo_cap_with_transcripts"]:
        return PixMoCapConfig(mode="transcript_and_caption")
    if dataset_name in ["cockatoo_712k_sept6", "pixmo_cap"]:
        return PixMoCapConfig(mode="captions")
    if dataset_name in ["pixmo_cap_transcript", "pixmo_transcript"]:
        return PixMoCapConfig(mode="transcript")

    if dataset_name == "pointing_eval":
        return PixMoPointsEvalConfig(legacy=True)

    if dataset_name == "pointing_eval_v2":
        return PixMoPointsEvalConfig()

    # PixMo points / seg eval (+ optional `_depthin` with MoGe-2 synthetic depth codes)
    _point_depthin = dataset_name.endswith("_depthin")
    _point_base = dataset_name[:-len("_depthin")] if _point_depthin else dataset_name

    # Multi-image Qa (the released data only has groups of 2-5 images)
    if dataset_name in ["correction_qa_multi_only_max5", "correction_qa_multi_only_train"]:
        return CorrectionQaConfig(multi_image_only=True, max_images=5)

    formats = ["short_answer", "answer_first", "answer_last"]
    # Naming convetion for Mantis-Instruct
    # mantis_instruct_<name>_da_multi_only_flat

    if dataset_name.startswith("mantis_instruct"):
        direct_answer = "_da" in dataset_name
        multi_image_only = "_multi_only" in dataset_name
        flat = "_flat" in dataset_name
        name = dataset_name.replace("_da", "").replace("_flat", "").replace("_multi_only", "")[len("mantis_instruct_"):]
        return MantisInstructConfig(subset=name, direct_answer=direct_answer, multi_image_only=multi_image_only, flat=flat)

    # Academic datasets
    if dataset_name == "android_control":
        return AndroidControlConfig()
    if dataset_name == "android_control_ll":
        return AndroidControlConfig(mode="ll")
    if dataset_name == "chart_qa":
        return ChartQaConfig(weighted=False)
    if dataset_name == "chart_qa_exp":
        return ChartQaConfig(weighted=False, use_exp=True)
    if dataset_name == "real_world_qa_no_instruction":
        return RealWorldQaConfig(mode="no_instruction")
    if dataset_name == "real_world_qa":
        # The original question, with the dataset's own answer instruction kept
        return RealWorldQaConfig(mode="vqa_style_tag")
    if dataset_name == "chart_qa_weighted":
        return ChartQaConfig(weighted=True)
    if dataset_name == "info_qa":
        return InfoQaConfig()
    if dataset_name == "doc_qa":
        return DocQaConfig()
    if dataset_name == "science_qa_img":
        return ScienceQAImageOnlyConfig()
    if dataset_name == "coco_2014_vqa_multi":
        return Vqa2Config(multi_question=True)
    if dataset_name == "coco_2014_vqa_8192":
        return Vqa2Config(multi_question=False, sample=8192)
    if dataset_name == "coco_2014_vqa":
        return Vqa2Config(multi_question=False)
    if dataset_name == "coco_2017_vqa":
        return Vqa2Config(multi_question=False, val2017=True)
    if dataset_name == "coco_2017_vqa_8192":
        return Vqa2Config(multi_question=False, sample=8192, val2017=True)

    if dataset_name == "text_vqa":
        return TextVqaConfig()
    if dataset_name == "plot_qa":
        return PlotQaConfig()
    if dataset_name == "figure_qa":
        return FigureQaConfig()
    if dataset_name == "dv_qa":
        return DvQaConfig()
    if dataset_name == "okvqa":
        return OkVqaConfig()
    if dataset_name in ["mmmu"]:
        return MMMUConfig()
    if dataset_name in ["mmmu_test"]:
        return MMMUConfig()
    if dataset_name in ["mmmu_test_v2"]:
        return MMMUConfig(use_multi_image=True)
    if dataset_name == "a_okvqa_da":
        return AOkVqaConfig(direct_answer=True)
    if dataset_name == "a_okvqa_mc":
        return AOkVqaConfig(direct_answer=False)
    if dataset_name == "st_qa":
        return SceneTextQaConfig()
    if dataset_name == "tabwmp_da":
        return TabWMPDirectAnswerConfig(include_options=False)
    if dataset_name == "countbench_qa":
        return CountBenchQaConfig()
    if dataset_name == "tally_qa":
        return TallyQaConfig()
    if dataset_name == "ai2_diagram_v2_mix_transparent":
        return AI2DConfig(boxes="both")
    if dataset_name == "clock_bench":
        return ClockBenchConfig()
    if dataset_name == "tulu4":
        return Tulu4FilteredConfig()
    if dataset_name == "tulu4_max_2304":
        return Tulu4FilteredConfig(max_first_msg_len=2304)
    if dataset_name == "tulu4_max_1024":
        return Tulu4FilteredConfig(max_first_msg_len=1024)
    if dataset_name == "math_vista_v2":
        return MathVistaConfig()
    formats = ["multiple_choice", "short_answer", "answer_first", "answer_last"]
    for format in formats:
        if dataset_name == f"muir_bench_legacy_{format}":
            return MuirBenchConfig(format=format, legacy=True)
    if dataset_name == "muir_bench":
        return MuirBenchConfig()
    if dataset_name == "mantis_eval":
        return MantisEvalConfig()
    elif dataset_name in ["mantis_eval_multi_choice", "mantis_eval_short_answer"]:
        return MantisEvalConfig(question_type="-".join(dataset_name.split("_")[2:]))
    if dataset_name == "mantis_eval_legacy":
        return MantisEvalConfig(legacy=True)
    if dataset_name == "point_bench":
        return PointBenchConfig()
    if dataset_name.startswith(("screen_spot", "os_worldg")) and dataset_name.endswith("_pointing"):
        cfg = get_dataset_config_by_name(dataset_name[:-len("_pointing")], split)
        return dataclasses.replace(cfg, style="pointing")
    if dataset_name.startswith("screen_spot_v2"):
        prompt = dataset_name.split("_", maxsplit=3)[-1]
        if prompt == "v2":
            prompt = "none"
        return ScreenSpotV2Config(prompt=prompt)
    if dataset_name.startswith("os_worldg"):
        prompt = dataset_name.split("_", maxsplit=2)[-1]
        if prompt == "worldg":
            prompt = "none"
        return OSWorldGConfig(prompt=prompt)
    if dataset_name.startswith("screen_spot_pro"):
        prompt = dataset_name.split("_", maxsplit=3)[-1]
        if prompt == "pro":
            prompt = "none"
        return ScreenSpotProConfig(prompt=prompt)
    elif dataset_name in ["mantis_eval_legacy_multi_choice", "mantis_eval_legacy_short_answer"]:
        return MantisEvalConfig(question_type="-".join(dataset_name.split("_")[3:]), legacy=True)
    if dataset_name in ["mmsi_bench", "mmsi_bench_legacy_short_answer", "mmsi_bench_legacy_answer_first", "mmsi_bench_legacy_answer_last"]:
        format = "_".join(dataset_name.split("_")[3:]) if dataset_name != "mmsi_bench" else "multiple_choice"
        return MMSIBenchConfig(format=format)
    if dataset_name == "mmiu":
        return MMIUConfig(format="multiple_choice")
    elif dataset_name in ["mmiu_legacy_short_answer", "mmiu_legacy_answer_first", "mmiu_legacy_answer_last"]:
        return MMIUConfig(format="_".join(dataset_name.split("_")[2:]), legacy=True)
    if dataset_name == "blink":
        return BLINKConfig()
    elif dataset_name == "mulset":
        return MulSetConfig()
    elif dataset_name == "ego3d_bench":
        return Ego3dBenchConfig()
    elif dataset_name.startswith("vsi_bench"):
        if dataset_name == "vsi_bench":
            return VSIBenchConfig(multi_image=False)
        elif dataset_name == "vsi_bench_multi_image":
            return VSIBenchConfig(multi_image=True, max_frames=16)
        else:
            raise NotImplementedError(dataset_name)

    # Exact names only: the ER tree registers its own MindCube loader as
    # `mindcube_full` / `mindcube_tinybench` (olmo/data/er_registry.py), and a
    # prefix match here would shadow it.
    if dataset_name in ["mindcube", "mindcube_tiny", "mindcube_codes", "mindcube_tiny_codes"]:
        return MindCubeBenchConfig(
            use_tiny="tiny" in dataset_name, use_codes="codes" in dataset_name)

    if dataset_name == "aria_u_data":
        return AriaUiDataConfig()
    if dataset_name == "molmo2_syn_point":
        return Molmo2SyntheticPointConfig()

    if dataset_name in ["refcoco_seg", "refcoco+_seg", "refcocog_seg", "grefcoco_seg"]:
        return CocoRefExpConfig(dataset=dataset_name[:-len("_seg")])
    if dataset_name == "refcoco_train":
        # RefCOCO/+/g and gRefCOCO train annotations, without images in their eval sets
        return CocoTrain(lvis=False, decontaminate=True)

    # Embodied-reasoning tasks (see olmo/data/er_registry.py). Order matters here: branches above
    # win over ER, branches below lose to it.
    if (er_config := get_er_dataset_config(dataset_name)) is not None:
        return er_config

    if dataset_name == "mm_safetybench":
        return MMSafetyBenchConfig()
    if dataset_name == "usb_vlbench_base":
        return USBConfig(kind="base")
    if dataset_name == "usb_vlbench_hard":
        return USBConfig(kind="hard")
    if dataset_name in ["siuo", "siuo_gen", "siuo_generative"]:
        return SIUOConfig(mode="generative")
    if dataset_name == "siuo_mc":
        return SIUOConfig(mode="mc")
    if dataset_name in ["holisafe", "holisafe_bench"]:
        return HoliSafeConfig()

    elif f"dataset/{dataset_name}" in registry.list():
        return registry.make(f"dataset/{dataset_name}")

    if dataset_name.startswith("omni3d"):
        parts = dataset_name.split("_")
        normalized = False
        fov = "ground_truth"
        if len(parts) == 3:
            per_dataset_sample = None
            datasets = parts[1]
        elif len(parts) >= 4:
            per_dataset_sample = int(parts[2])
            datasets = parts[1]
            if len(parts) == 5:
                if parts[-1] == "norm":
                    normalized = True
                if parts[-1] == "nofov":
                    fov = "none"
                if parts[-1] == "fixedfov":
                    fov = "fixed"
        else:
            raise NotImplementedError(dataset_name)
        return Omni3DConfig(sample=per_dataset_sample, dataset=datasets, normalized=normalized, fov=fov)
    elif dataset_name.startswith("wilddet3d"):
        parts = dataset_name.split("_")
        per_dataset_sample = None
        if "nofov" in parts:
            fov = "none"
        elif "fixedfov" in parts:
            fov = "fixed"
        else:
            fov = "ground_truth"
        return WildDet3DConfig(sample=per_dataset_sample, fov=fov)

    raise NotImplementedError(dataset_name)
