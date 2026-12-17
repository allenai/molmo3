import dataclasses
import functools
import json
import logging
import os
import re
import shutil
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from glob import glob
from os.path import join, exists

from datasets import load_from_disk
from omegaconf import MISSING

from olmo.data.dataset import BaseDatasetConfig, Dataset, ListDatasetConfig, VIDEO_DATA_HOME
from olmo.eval.molmo_prediction_evaluators import VideoObjectTrackingEval
from olmo.io import (
    read_file,
    file_exists,
)
from olmo.torch_util import get_global_rank, main_process_first

log = logging.getLogger(__name__)

from typing import Any, ClassVar, Dict, List, Optional

MAX_VIDEO_FPS = 10

PROMPT_TYPES = [
    "point_track_per_frame",       # Track points across all frames
    "point_ground_start_end",      # Only first and last appearance of points
    "single_point_track_per_frame", # Given starting point, track object to end
]

TRAINING_VIDEO_OBJECT_TRACKING_DATASETS = [
    # Tracking tasks
    "mevis_point_track_per_frame_fps_6_sample_fps_2_max_objects_5",
    "mevis_single_point_track_per_frame_fps_6_interval_seconds_0.5",
    "burst_point_track_per_frame_fps_6_sample_fps_2_max_objects_3",
    "burst_single_point_track_per_frame_fps_6_interval_seconds_0.5",
    "ref-yt-vos_point_track_per_frame_fps_6_sample_fps_2",
    "ref-davis17_point_track_per_frame_fps_6_sample_fps_2",
    "lv-vis_point_track_per_frame_fps_4_sample_fps_1_max_objects_5",
    "lv-vis_single_point_track_per_frame_fps_4_interval_seconds_1.0",
    "vicas_point_track_per_frame_fps_6_sample_fps_2_max_objects_5",
    "vicas_single_point_track_per_frame_fps_6_interval_seconds_0.5",
    "revos_point_track_per_frame_fps_6_sample_fps_2_max_objects_5",
    "revos_single_point_track_per_frame_fps_6_interval_seconds_0.5",

    "prolific_video_text_queries_filtered_101925_point_track_per_frame_sample_fps_1_max_objects_7",
    "prolific_video_text_queries_filtered_101925_point_track_per_frame_sample_fps_2_max_objects_5",
    "prolific_video_text_queries_filtered_101925_single_point_track_per_frame_sample_fps_1",
    "prolific_video_text_queries_filtered_101925_single_point_track_per_frame_sample_fps_2",

    # Bbox single point tasks
    "bbox-single-point-track_lvos-v1_single_point_track_per_frame_sample_fps_1",
    "bbox-single-point-track_lvos-v1_single_point_track_per_frame_sample_fps_2",
    "bbox-single-point-track_lvos-v2_single_point_track_per_frame_sample_fps_1",
    "bbox-single-point-track_lvos-v2_single_point_track_per_frame_sample_fps_2",
    "bbox-single-point-track_tnl2k_single_point_track_per_frame_sample_fps_1",

    # Grounding tasks
    "mevis_point_ground_start_end_fps_6_sample_fps_2_max_objects_10",
    "burst_point_ground_start_end_fps_6_sample_fps_2_max_objects_10",
    "lv-vis_point_ground_start_end_fps_4_sample_fps_1",
    "vicas_point_ground_start_end_fps_6_sample_fps_2",
    "revos_point_ground_start_end_fps_6_sample_fps_2",

    "prolific_video_text_queries_filtered_101925_point_ground_start_end",

]

EVAL_VIDEO_OBJECT_TRACKING_DATASETS = [

    # Tracking tasks
    'mevis_point_track_per_frame_fps_6_sample_fps_1',
    'mevis_single_point_track_per_frame_fps_6_interval_seconds_1.0',

    'ref-yt-vos_point_track_per_frame_fps_6_sample_fps_1',
    'ref-davis17_point_track_per_frame_fps_6_sample_fps_1',

    'burst_point_track_per_frame_fps_6_sample_fps_1',
    'vpos_point_track_per_frame_fps_6_sample_fps_1',

    # Grounding tasks
    'mevis_point_ground_start_end_fps_6_sample_fps_6',

]


def get_video_object_track_prompt_type(dataset_name: str) -> str:
    """
    Resolve a prompt type by longest substring match.
    HACK: guarantees 'single_point_*' wins over 'point_*' without relying on a list order.
    """

    hits = [m for m in PROMPT_TYPES if m in dataset_name]
    if not hits:
        return None
    return max(hits, key=lambda m: len(m))  # HACK: longest value wins

def get_candidate_sampling_fps(video_fps: int, sampling_fps: int, max_fps=MAX_VIDEO_FPS) -> List[int]:
    """
    Return the subset of `video_fps` factors that remain multiples of `sampling_fps`.

    Examples:
        >>> get_candidate_sampling_fps(video_fps=6, sampling_fps=2)
        [2, 6]
        >>> get_candidate_sampling_fps(video_fps=5, sampling_fps=1)
        [1, 5]
        >>> get_candidate_sampling_fps(video_fps=2, sampling_fps=2)
        [2]
        >>> get_candidate_sampling_fps(video_fps=5, sampling_fps=2)
        Traceback (most recent call last):
            ...
        ValueError: sampling_fps=2 must divide video_fps=5 to produce consistent frame steps.
    """

    video_fps = round(video_fps)
    sampling_fps = int(sampling_fps)

    if sampling_fps is None:
        raise ValueError("sampling_fps must be provided")
    if video_fps <= 0 or sampling_fps <= 0:
        raise ValueError(f"video_fps and sampling_fps must be positive (got {video_fps}, {sampling_fps})")
    if video_fps % sampling_fps != 0:
        raise ValueError(f"sampling_fps={sampling_fps} must divide video_fps={video_fps}.")

    candidates = []
    for candidate in range(sampling_fps, video_fps + 1, sampling_fps):
        if candidate > max_fps:
            break
        if video_fps % candidate == 0:
            candidates.append(candidate)
    return candidates


# Molmo2's annotation configs (`allenai/molmo2-*` repos) for each prompt type
HF_TASKS = {
    "point_track_per_frame": "track",
    "point_ground_start_end": "ground",
    "single_point_track_per_frame": "single_point_track",
}


def image_files(folder: str) -> List[str]:
    return sorted(f for f in glob(join(folder, "*")) if f.lower().endswith((".jpg", ".jpeg", ".png")))


@functools.lru_cache(maxsize=1)
def h264_encoder() -> str:
    """Molmo2's encoder, libopenh264, or libx264 if this ffmpeg lacks it"""
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return "libopenh264" if "libopenh264" in out else "libx264"


def run_ffmpeg(args: List[str]):
    result = subprocess.run(["ffmpeg", "-y"] + args, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg {' '.join(args)[-300:]} failed: {result.stderr[-1000:]}")


def encode_frames(frames: List[str], output_path: str, fps: float):
    """Encode image files as an H.264 mp4 played at `fps`, as Molmo2 does"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    tmp = output_path + ".tmp.mp4"
    file_list = output_path + ".frames.txt"
    with open(file_list, "w") as f:
        f.writelines(f"file '{os.path.abspath(p)}'\n" for p in frames)
    try:
        run_ffmpeg(["-f", "concat", "-safe", "0", "-r", str(fps), "-i", file_list, "-c:v", h264_encoder(),
                    "-b:v", "4M", "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp])
        os.replace(tmp, output_path)
    finally:
        for p in [file_list, tmp]:
            if exists(p):
                os.remove(p)


def encode_videos(jobs: List[Dict], n_procs=1):
    """Run `encode_frames` for each `dict(frames_dir, output_path, fps, step=1)` whose output is missing,
    using every `step`th frame"""
    todo = [j for j in jobs if not exists(j["output_path"])]
    missing = [j["frames_dir"] for j in todo if not exists(j["frames_dir"])]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} frame folders, e.g. {missing[:3]}")
    log.info(f"Encoding {len(todo)} of {len(jobs)} videos")

    def _run(j):
        encode_frames(image_files(j["frames_dir"])[::j.get("step", 1)], j["output_path"], j["fps"])
    with ThreadPoolExecutor(max(n_procs, 1)) as pool:
        list(pool.map(_run, todo))


def extract_video_frames(video_path: str, out_dir: str):
    """Every frame of a video as `frame_%05d.jpg` files"""
    os.makedirs(out_dir, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-i", video_path, join(out_dir, "frame_%05d.jpg")],
                   check=True, capture_output=True)


def mask_rle(binary) -> Optional[Dict]:
    """COCO RLE of a binary mask, with `counts` as a string; None if it is empty"""
    import numpy as np
    from pycocotools import mask as mask_utils
    if not binary.any():
        return None
    rle = mask_utils.encode(np.asfortranarray(binary.astype(np.uint8)))
    return dict(size=[int(x) for x in rle["size"]], counts=rle["counts"].decode("utf-8"))


def read_mask(path: str, w: int, h: int, mode=None, pil_default=False):
    """A mask image as an array, resized to `w` x `h` if needed, with nearest neighbours or (if
    `pil_default`) PIL's default filter"""
    import numpy as np
    from PIL import Image
    img = Image.open(path)
    if mode:
        img = img.convert(mode)
    if img.size != (w, h):
        img = img.resize((w, h)) if pil_default else img.resize((w, h), Image.NEAREST)
    return np.array(img)


def fetch_drive(file_id: str, out_dir: str, name: str, expect: str):
    """Download a Google Drive zip into `out_dir` and extract it there; skipped if `out_dir/expect` exists"""
    import zipfile
    import requests
    from olmo.hf_datasets.google_drive import drive_url, check_drive_downloads
    if exists(join(out_dir, expect)):
        return
    os.makedirs(out_dir, exist_ok=True)
    tmp = join(out_dir, name + ".tmp")
    log.info(f"Downloading {name} from Google Drive")
    with requests.get(drive_url(file_id), stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    check_drive_downloads({name: tmp})
    with zipfile.ZipFile(tmp) as z:
        z.extractall(out_dir)
    os.remove(tmp)
    if not exists(join(out_dir, expect)):
        raise FileNotFoundError(f"{name} did not provide {join(out_dir, expect)}")


@functools.lru_cache(maxsize=4)
def _read_json(path: str):
    with open(path) as f:
        return json.load(f)


def save_segmentations(rows: List[Dict], out_dir: str):
    """Save eval masks (`id`, `mask_id`, `masks` {mask_id: [RLE per frame]}, `h`, `w`) where
    `ObjectTrackingConfig._load_segmentation_dataset` reads them"""
    import datasets
    tmp = out_dir + ".tmp"
    datasets.Dataset.from_list(rows).save_to_disk(tmp)
    if exists(out_dir):
        shutil.rmtree(out_dir)
    os.replace(tmp, out_dir)


@dataclasses.dataclass
class ObjectTrackingDataset(Dataset):
    data: Any
    cfg: 'ObjectTrackingConfig'
    split: str
    is_eval: bool
    split_dir: str
    video_dir: str
    task_name: str
    segmentation_dataset: Any
    example_id_to_index: Any
    data_lookup: dict

    def __len__(self):
        return len(self.data)

    def get(self, item, rng):
        ex = self.data[item]
        if isinstance(self.cfg, ObjectTrackingConfig) and self.cfg.HF_REPO and not getattr(self.cfg, "predicted_points_file", None):
            ex = self.cfg.from_hf_row(ex, self.split)
        ex = self.cfg.format_example(ex, rng, self)
        p_box3d = getattr(self.cfg, "render_as_box3d", 0)
        if p_box3d and rng.random() < p_box3d:
            from olmo.data.data_formatter import VIDEO_TRACK_BOX3D_STYLES
            to_box3d = {v: k for k, v in VIDEO_TRACK_BOX3D_STYLES.items()}
            messages = ex["message_list"]
            restyled = [dict(m, style=to_box3d[m["style"]]) for m in messages if m["style"] in to_box3d]
            if self.cfg.replicate:
                ex["message_list"] = messages + restyled
            else:
                ex["message_list"] = restyled + [m for m in messages if m["style"] not in to_box3d]
        return ex

    def get_segmentation_masks_for_example(self, example_id: str) -> Dict[str, Any]:
        """
        Retrieve segmentation masks and metadata for a specific example.

        Returns:
            Dictionary containing segmentation data or None if not found.
        """
        segmentation_dataset = self.segmentation_dataset
        example_id_to_index = self.example_id_to_index

        if segmentation_dataset is None:
            log.error("Segmentation dataset not loaded.")
            return None

        if example_id not in example_id_to_index:
            log.warning(f"Example ID '{example_id}' not found in segmentation dataset. Available: {len(example_id_to_index)} examples")
            return None

        dataset_index = example_id_to_index[example_id]
        dataset_item = segmentation_dataset[dataset_index]

        try:
            segmentation_data = {
                "mask_id": dataset_item["mask_id"],
                "masks": dataset_item["masks"],
                "h": dataset_item["h"],
                "w": dataset_item["w"],
            }

            if not isinstance(segmentation_data["mask_id"], list):
                log.warning(f"Invalid mask_id format for {example_id}: expected list, got {type(segmentation_data['mask_id'])}")
                return None

            return segmentation_data

        except KeyError as e:
            log.warning(f"Missing required field in dataset item for example '{example_id}': {e}")
            return None


class ObjectTrackingConfig(BaseDatasetConfig):
    """Base config for video object tracking datasets."""
    DATASET_NAME: ClassVar[str] = None  # must be set in subclasses
    DATA_PATH: ClassVar[str] = VIDEO_DATA_HOME  # may be overridden in subclasses
    HF_REPO: ClassVar[Optional[str]] = None
    """Molmo2's release of our annotations (one config per task, see `HF_TASKS`); if set, they are
    read from there instead of the `llava-v3` files under `DATA_PATH`"""
    HF_SPLITS: ClassVar[Dict[str, str]] = {"train": "train"}
    """Dataset split (`_get_dataset_split`) -> split of `HF_REPO`"""
    METADATA_TYPES: ClassVar[Dict[str, type]] = {}
    """Metadata keys whose type differs in `HF_REPO`, with the type of the `llava-v3` tables"""
    VIDEO_FPS: ClassVar[Optional[int]] = 6
    """The `video_fps` of the configs we use, which names their video folder"""

    video_dir: Optional[str] = None
    point_type: str = "largest_center"
    prompt_type: str = "point_track_per_frame"
    sampling_fps: Optional[int] = None
    interval_seconds: Optional[float] = None
    min_sampling_fps: int = 1
    use_fps_sampling: bool = True
    video_fps: Optional[int] = None
    max_objects: Optional[int] = None

    render_as_box3d: float = 0.0
    """Probability of asking for (and rendering) an example's tracks as 3D boxes instead of points."""
    replicate: bool = False
    """Add the box3d messages as copies of the point messages instead of replacing them"""

    @property
    def name(self):
        n = f"{self.DATASET_NAME}_{self.prompt_type}"
        if self.video_fps is not None:
            n += f"_fps_{self.video_fps}"
        if self.sampling_fps is not None:
            n += f"_sample_fps_{self.sampling_fps}"
        if self.max_objects is not None:
            n += f"_max_objects_{self.max_objects}"
        return n

    # ------------------------------------------------------------------ #
    # Helper methods (called in build / format_example)                   #
    # ------------------------------------------------------------------ #

    def get_default_evaluator(self, n_to_log=None):
        return VideoObjectTrackingEval(n_to_log)

    # ------------------------------------------------------------------ #
    # Download: Molmo2's annotations, the eval masks and the videos       #
    # ------------------------------------------------------------------ #

    @classmethod
    def _fetch_sources(cls, n_procs=1, videos=True):
        """Download the dataset's own files (frames, and masks for the eval splits)"""
        raise NotImplementedError()

    @classmethod
    def _frames_dir(cls, data_split: str, video: str) -> str:
        """Folder of the frames the video of `video` is encoded from"""
        raise NotImplementedError()

    @classmethod
    def _frame_step(cls, video: str, fps: int) -> int:
        """Use every `step`th frame of `_frames_dir` (for frames above the annotations' fps)"""
        return 1

    @classmethod
    def _eval_masks(cls, data_split: str, ex) -> Dict[str, List]:
        """{mask_id: [RLE mask per video frame]} of an eval example of `HF_REPO`"""
        raise NotImplementedError()

    @classmethod
    def _load_hf_table(cls, task: str, hf_split: str):
        import datasets
        return datasets.load_dataset(cls.HF_REPO, task, split=hf_split)

    @classmethod
    def _hf_annotations(cls):
        """{split: (dataset split, {task: annotations})} for the splits `HF_REPO` has"""
        import datasets
        out = {}
        for split in ["train", "validation"]:
            data_split = cls()._get_dataset_split(split)
            if data_split in cls.HF_SPLITS:
                hf_split = cls.HF_SPLITS[data_split]
                out[split] = (data_split, {
                    task: cls._load_hf_table(task, hf_split)
                    for task in datasets.get_dataset_config_names(cls.HF_REPO)
                    if hf_split in datasets.get_dataset_split_names(cls.HF_REPO, task)})
        return out

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """Molmo2's annotations, the masks of the eval splits rebuilt from the dataset's own, and
        (with `videos`) the videos, encoded from the dataset's frames as Molmo2 does"""
        annotations = cls._hf_annotations()
        cls._fetch_sources(n_procs, videos)
        for split, (data_split, tables) in annotations.items():
            if split == "train":
                continue
            cfg = cls(point_type="largest_center")
            rows = []
            for ex in tables["track"]:
                if ex["frame_trajectories"]:
                    rows.append(dict(id=cfg._example_id(ex), mask_id=ex["mask_id"], masks=cls._eval_masks(data_split, ex),
                                     h=ex["height"], w=ex["width"]))
            save_segmentations(rows, join(cfg._get_split_dir(split), "annotation", cfg.point_type))
        if not videos:
            return
        jobs = {}
        for split, (data_split, tables) in annotations.items():
            for table in tables.values():
                for video, fps in zip(table["video"], table["fps"]):
                    out = join(cls(video_fps=cls.VIDEO_FPS)._get_video_dir(split), video + ".mp4")
                    jobs[out] = dict(frames_dir=cls._frames_dir(data_split, video), output_path=out, fps=fps,
                                     step=cls._frame_step(video, fps))
        encode_videos(list(jobs.values()), n_procs)

    def _get_dataset_split(self, split: str) -> str:
        """Map generic split names to dataset-specific splits if needed."""
        return split

    def _get_split_dir(self, split: str) -> str:
        dataset_split = self._get_dataset_split(split)
        return join(self.DATA_PATH, dataset_split)

    def _get_video_dir(self, split: str) -> str:
        split_dir = self._get_split_dir(split)
        if self.video_fps is not None:
            return join(split_dir, f"videos_fps{self.video_fps}")
        else:
            return join(split_dir, "videos")

    def _resolve_video_dir(self, split: str) -> str:
        return self.video_dir if self.video_dir else self._get_video_dir(split)

    def _build_annotation_file_path(self) -> str:
        """Build the relative path to annotation file within split directory."""
        point_subdir = f"point-{self.point_type}"
        task_subdir = f"prompt_type-{self.prompt_type}"

        if self.sampling_fps is not None:
            filename = f"sample_fps-{self.sampling_fps}.json"
        elif self.interval_seconds is not None:
            filename = f"interval_seconds-{self.interval_seconds}.json"
        else:
            if self.prompt_type in ["point_track_per_frame", "single_point_track_per_frame"]:
                raise ValueError(f"For {self.prompt_type}, either `sampling_fps` or `interval_seconds` must be provided.")
            else:
                filename = f"sample_fps-None.json"

        if self.video_fps:
            filename = f"fps-{self.video_fps}-{filename}"

        if self.max_objects is not None:
            filename = filename.replace(".json", f"-max_objects-{self.max_objects}.json")

        return join(point_subdir, task_subdir, filename)

    def _get_full_annotation_file_path(self, split: str) -> str:
        """Get the complete absolute path to the annotation file."""
        split_dir = self._get_split_dir(split)
        annotation_relative_path = self._build_annotation_file_path()
        return join(split_dir, "llava-v3", annotation_relative_path)

    def get_candidate_sampling_fps(self, video_fps: int) -> List[int]:
        """Get candidate sampling fps values for current video fps and dataset sampling fps."""
        if self.sampling_fps:
            return get_candidate_sampling_fps(video_fps, self.sampling_fps)
        elif self.interval_seconds:
            sampling_fps = int(round(1.0 / self.interval_seconds))
            return get_candidate_sampling_fps(video_fps, sampling_fps)
        else:
            return get_candidate_sampling_fps(video_fps, self.min_sampling_fps)

    def _try_get_fps(self, video_fps):
        if video_fps is None:
            video_fps = self.video_fps
        try:
            self.get_candidate_sampling_fps(video_fps)
            return True
        except ValueError:
            return False

    def _load_segmentation_dataset(self, split_dir: str):
        """
        Load HuggingFace dataset containing segmentation masks for each frame.
        Used for evaluating if point is on object.

        Returns:
            segmentation_dataset: Loaded HF dataset object
            example_id_to_index (Dict[str, int]): Dict mapping example_id to HF dataset index for quick lookup
        """
        try:
            from datasets import load_from_disk

            hf_dataset_path = join(split_dir, "annotation", self.point_type)

            if not os.path.exists(hf_dataset_path):
                raise FileNotFoundError(
                    f"Segmentation dataset not found at: {hf_dataset_path}. "
                )

            log.info(f"Loading segmentation dataset from: {hf_dataset_path}")
            segmentation_dataset = load_from_disk(hf_dataset_path)

            if len(segmentation_dataset) == 0:
                raise ValueError(f"Empty dataset loaded from {hf_dataset_path}")

            first_item = segmentation_dataset[0]
            required_fields = ['id', 'masks', 'h', 'w']
            missing_fields = [field for field in required_fields if field not in first_item]
            if missing_fields:
                raise ValueError(f"Dataset missing required fields: {missing_fields}. Found fields: {list(first_item.keys())}")

            example_id_to_index: Dict[str, int] = {}
            for idx, item in enumerate(segmentation_dataset):
                example_id = item['id']
                if example_id in example_id_to_index:
                    log.warning(f"Duplicate example_id found: {example_id}")
                example_id_to_index[example_id] = idx

            log.info(f"Successfully loaded {len(segmentation_dataset)} examples, created lookup for {len(example_id_to_index)} unique IDs")

            return segmentation_dataset, example_id_to_index

        except (ImportError, ModuleNotFoundError) as e:
            raise ImportError(f"Failed to import required modules for dataset loading: {e}")

    def _create_message_list(self, ex):
        """
        Create message list for a single example, formatting point data based on prompt_type.
        """
        prompt_type = self.prompt_type.replace('per_frame_point', 'per_frame').replace('start_end_point', 'start_end')
        style = f"video_{prompt_type}"

        point_frames = []
        object_id_to_idx = {obj_id: idx for idx, obj_id in enumerate(ex['metadata']['mask_id'])}

        frame_trajectories = ex['frame_trajectories']
        for frame_data in frame_trajectories:
            frame_idx = frame_data['frame']
            time = frame_data['time']
            points = {k: v for k, v in frame_data['points'].items() if v is not None}

            point_frames.append({
                'frame': frame_idx,
                'time': time,
                'points': {
                    object_id_to_idx[obj_id]: {
                        'point': point_info['point'],
                        'occluded': point_info['occluded']
                    } for obj_id, point_info in points.items()
                }
            })

        point_frames.sort(key=lambda x: x['frame'])

        if not point_frames:
            point_frames = None

        return [{
            "style": style,
            "question": ex.get('prompt', None),
            "label": ex['expression'],
            "points": point_frames,
            "sampling_fps": self.sampling_fps,
            "width": ex['metadata']['w'],
            "height": ex['metadata']['h'],
        }]

    def _example_id(self, ex) -> str:
        """The id the `llava-v3` tables gave an example of `HF_REPO`"""
        if "qid" not in ex:
            return ex["id"]  # those ids used category ids Molmo2 did not keep
        ex_id = f"{ex['video']}_{ex['qid']}"
        return ex_id + f"_{ex['mask_id'][0]}" if ex["task"] == "single_point_track" else ex_id

    def _video_file(self, ex) -> str:
        return ex["video"] + ".mp4"

    def _metadata_types(self, split: str) -> Dict[str, type]:
        return self.METADATA_TYPES

    def from_hf_row(self, ex, split: str) -> Dict:
        """An example of `HF_REPO` in the format of the `llava-v3` tables (without their unused
        `prompt` field)"""
        metadata = dict(w=ex["width"], h=ex["height"])
        for key in ["qid", "obj_id", "anno_id", "n_frames", "mask_id"]:
            if key in ex:
                metadata[key] = ex[key]
        for key, fn in self._metadata_types(split).items():
            v = metadata[key]
            metadata[key] = [fn(x) for x in v] if isinstance(v, list) else fn(v)
        return dict(
            id=self._example_id(ex),
            video=self._video_file(ex),
            expression=ex["expression"],
            fps=ex["fps"],
            metadata=metadata,
            frame_trajectories=[
                dict(frame=f["frame"], time=f["time"], points={
                    str(p["id"]): dict(point=p["point"], occluded=p["occluded"]) for p in f["points"]})
                for f in ex["frame_trajectories"]
            ],
        )

    def _select_hf_rows(self, data):
        return data

    def _load_hf_data(self, split: str):
        if self.interval_seconds is not None:
            raise ValueError(f"{self.DATASET_NAME}: only `sampling_fps` annotations are released, not `interval_seconds`")
        data_split = self._get_dataset_split(split)
        if data_split not in self.HF_SPLITS:
            raise ValueError(f"{self.DATASET_NAME} has no released annotations for split {split}")
        data = self._load_hf_table(HF_TASKS[self.prompt_type], self.HF_SPLITS[data_split])
        if self.prompt_type != "point_ground_start_end":
            sampling_fps = self.sampling_fps
            data = data.filter(lambda x: x == sampling_fps, input_columns="sampling_fps")
        data = self._select_hf_rows(data)
        if self.video_fps is not None:
            video_fps = self.video_fps
            data = data.filter(lambda x: x == video_fps, input_columns="fps")
        if self.max_objects is not None:
            max_objects = self.max_objects
            data = data.filter(lambda x: len(x) <= max_objects, input_columns="mask_id")
        if split != "train":
            # The eval tables left out queries whose objects are never visible
            data = data.filter(lambda x: len(x) > 0, input_columns="frame_trajectories")
        n_pre_filter = len(data)
        data_lookup = {self._example_id(ex): i for i, ex in enumerate(
            data.remove_columns("frame_trajectories"))}
        data = data.filter(self._try_get_fps, input_columns="fps")
        if n_pre_filter != len(data) and get_global_rank() == 0:
            log.warning(f"Skipping {n_pre_filter - len(data)} because of FPS sampling mismatchs")
        return data, data_lookup

    def _load_data(self, split: str):
        """Load the annotation data from disk (HF dataset or JSON)."""
        if self.HF_REPO:
            return self._load_hf_data(split)
        annotation_file_path = self._get_full_annotation_file_path(split)
        assert annotation_file_path.endswith(".json")
        hf_path = annotation_file_path.replace(".json", "-hf")

        if file_exists(hf_path):
            log.info(f"Loading {self.DATASET_NAME} HF data from {hf_path}")
            data = load_from_disk(hf_path, keep_in_memory=True)
            n_pre_filter = len(data)
            data_lookup = {ex_id: i for i, ex_id in enumerate(data["id"])}
            # FIXME: this filter's cache fingerprint does not cover `get_candidate_sampling_fps`,
            # so migth need to be re-run if that changes
            data = data.filter(self._try_get_fps, input_columns="fps")
        else:
            log.info(f"Loading {self.DATASET_NAME} json data from {annotation_file_path}")
            data = json.loads(read_file(annotation_file_path))
            n_pre_filter = len(data)
            data_lookup = {ex["id"]: i for i, ex in enumerate(data)}
            data = [x for x in data if self._try_get_fps(x.get("fps"))]

        if n_pre_filter != len(data) and get_global_rank() == 0:
            log.warning(f"Skipping {n_pre_filter - len(data)} because of FPS sampling mismatchs")

        return data, data_lookup

    def build(self, split: str) -> ObjectTrackingDataset:
        assert split in ["train", "validation", "test"], f"Invalid split: {split}. Expected: train|validation|test"
        assert self.prompt_type in PROMPT_TYPES
        if self.prompt_type in ["point_track_per_frame", "single_point_track_per_frame"]:
            assert (self.sampling_fps is not None) or (self.interval_seconds is not None), \
                "Either `sampling_fps` or `interval_seconds` should be provided."

        is_eval = split != "train"
        split_dir = self._get_split_dir(split)

        if is_eval:
            segmentation_dataset, example_id_to_index = self._load_segmentation_dataset(split_dir)
        else:
            segmentation_dataset, example_id_to_index = None, None

        data, data_lookup = self._load_data(split)
        return ObjectTrackingDataset(
            data=data,
            cfg=self,
            split=split,
            is_eval=is_eval,
            split_dir=split_dir,
            video_dir=self._resolve_video_dir(split),
            task_name=self._build_task_name(),
            segmentation_dataset=segmentation_dataset,
            example_id_to_index=example_id_to_index,
            data_lookup=data_lookup,
        )

    def format_example(self, ex, rng, dataset: ObjectTrackingDataset):
        """Format a dataset item."""
        video = ex['video']
        example_id = ex['id']
        video_path = join(dataset.video_dir, video)
        dataset.data_lookup[example_id] = dataset.data_lookup.get(example_id, None)

        message_list = self._create_message_list(ex)
        video_fps = round(ex.get("fps", self.video_fps))

        metadata = ex.get('metadata', {})
        metadata.update({
            'example_id': example_id,
            'task': dataset.task_name,
            'expression': ex['expression'],
            'w': ex['metadata']['w'],
            'h': ex['metadata']['h'],
            'video_fps': self.video_fps,
            'video': video,
        })

        if self.use_fps_sampling:
            candidate_sampling_fps = self.get_candidate_sampling_fps(video_fps)
            metadata.update({
                'sampler_overrides': {
                    'frame_sample_mode': 'fps',
                    'candidate_sampling_fps': candidate_sampling_fps,
                    'min_fps': self.sampling_fps,
                }
            })

        if dataset.is_eval:
            metadata['points'] = message_list[0]['points']
            lookup_id = example_id
            if self.prompt_type == 'single_point_track_per_frame':
                lookup_id = example_id.rsplit('_', 1)[0]
            segmentation_data = dataset.get_segmentation_masks_for_example(lookup_id)
            metadata.update(segmentation_data)

        return {
            'video': video_path,
            'message_list': message_list,
            'sampling_fps': self.sampling_fps,
            'metadata': metadata
        }

    def _build_task_name(self) -> str:
        """Generate a concise task name based on configuration."""
        components = [
            self.DATASET_NAME,
            self.prompt_type,
        ]

        if self.video_fps is not None:
            components.append(f"fps_{self.video_fps}")

        if self.sampling_fps is not None:
            components.append(f"sample_fps_{self.sampling_fps}")
        elif self.interval_seconds is not None:
            components.append(f"interval_seconds_{self.interval_seconds}")

        if self.max_objects is not None:
            components.append(f"max_objects_{self.max_objects}")

        return "_".join(components)


class MevisConfig(ObjectTrackingConfig):
    DATASET_NAME: ClassVar[str] = "mevis"
    DATA_PATH: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "mevis", "MeViS_release")
    HF_REPO: ClassVar[str] = "allenai/molmo2-mevis"
    HF_SPLITS: ClassVar[Dict[str, str]] = {"train": "train", "valid_u": "valid_u"}

    def _metadata_types(self, split):
        # The tables have int `anno_id`s, but for the train single-point one
        if split == "train" and self.prompt_type == "single_point_track_per_frame":
            return {}
        return {"anno_id": int}

    @classmethod
    def _fetch_sources(cls, n_procs=1, videos=True):
        """FudanCVL/MeViS's MeViS_release.zip, with each split's frames in a JPEGImages.tar"""
        from olmo.data.video_datasets import hf_snapshot, extract_zips
        root = os.path.dirname(cls.DATA_PATH)
        if not exists(join(cls.DATA_PATH, "valid_u", "mask_dict.json")):
            hf_snapshot("FudanCVL/MeViS", root, n_procs)
            extract_zips(root)
        for split in ["train", "valid_u"] if videos else []:
            split_dir = join(cls.DATA_PATH, split)
            if not exists(join(split_dir, "JPEGImages")):
                subprocess.run(["tar", "-xf", join(split_dir, "JPEGImages.tar"), "-C", split_dir], check=True)

    @classmethod
    def _frames_dir(cls, data_split, video):
        return join(cls.DATA_PATH, data_split, "JPEGImages", video)

    @classmethod
    def _eval_masks(cls, data_split, ex):
        mask_dict = _read_json(join(cls.DATA_PATH, data_split, "mask_dict.json"))
        return {m: mask_dict[str(a)] for m, a in zip(ex["mask_id"], ex["anno_id"])}

    @property
    def name(self):
        n = f"mevis_{self.prompt_type}"
        if self.video_fps is not None:
            n += f"_fps_{self.video_fps}"
        if self.sampling_fps is not None:
            n += f"_sample_fps_{self.sampling_fps}"
        if self.max_objects is not None:
            n += f"_max_objects_{self.max_objects}"
        return n

    def _get_dataset_split(self, split):
        return 'train' if split == "train" else 'valid_u'


def fetch_tao_frames(split: str, sources: List[str], n_procs=1):
    """TAO-Amodal's frames of `split` for each of `sources` (a gated HF repo: request access to
    chengyenhsieh/TAO-Amodal first), in `TAO-Amodal/frames/<split>/<source>`"""
    import zipfile
    from olmo.data.video_datasets import hf_snapshot
    root = join(VIDEO_DATA_HOME, "TAO-Amodal")
    frames = join(root, "frames", split)
    todo = [src for src in sources if not exists(join(frames, src))]
    if todo:
        hf_snapshot("chengyenhsieh/TAO-Amodal", root, n_procs, [f"frames/{split}/{src}.zip" for src in todo])
    for src in todo:
        with zipfile.ZipFile(join(frames, src + ".zip")) as z:
            z.extractall(join(frames, src + ".tmp"))
        inner = join(frames, src + ".tmp", src)
        os.replace(inner if exists(inner) else join(frames, src + ".tmp"), join(frames, src))
        shutil.rmtree(join(frames, src + ".tmp"), ignore_errors=True)
        os.remove(join(frames, src + ".zip"))


class BurstConfig(ObjectTrackingConfig):
    """BURST's train split (Molmo2 released no eval split)"""
    DATASET_NAME: ClassVar[str] = "burst"
    DATA_PATH: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "TAO-Amodal", "BURST_annotations")
    HF_REPO: ClassVar[str] = "allenai/molmo2-burst"
    TAO_SOURCES: ClassVar[List[str]] = ["AVA", "ArgoVerse", "BDD", "Charades", "HACS", "LaSOT", "YFCC100M"]

    @classmethod
    def _fetch_sources(cls, n_procs=1, videos=True):
        """TAO-Amodal's train frames (a gated HF repo: request access to chengyenhsieh/TAO-Amodal
        first) and Molmo2's list of the videos' frame rates"""
        from huggingface_hub import hf_hub_download
        hf_hub_download(cls.HF_REPO, "video_original_fps.json", repo_type="dataset",
                        local_dir=join(VIDEO_DATA_HOME, "TAO-Amodal"))
        if videos:
            fetch_tao_frames("train", cls.TAO_SOURCES, n_procs)

    @classmethod
    def _frames_dir(cls, data_split, video):
        return join(VIDEO_DATA_HOME, "TAO-Amodal", "frames", data_split, video)

    @classmethod
    def _frame_step(cls, video, fps):
        native_fps = _read_json(join(VIDEO_DATA_HOME, "TAO-Amodal", "video_original_fps.json"))[video]
        return max(1, round(native_fps / fps))

    def _example_id(self, ex):
        return ex["id"]  # the tables' ids used a TAO field Molmo2 did not keep

    @property
    def name(self):
        n = f"burst_{self.prompt_type}"
        if self.video_fps is not None:
            n += f"_fps_{self.video_fps}"
        if self.sampling_fps is not None:
            n += f"_sample_fps_{self.sampling_fps}"
        if self.max_objects is not None:
            n += f"_max_objects_{self.max_objects}"
        return n

    def _get_dataset_split(self, split):
        return 'train' if split == "train" else 'test'

    def _get_video_dir(self, split):
        if self.video_fps is not None:
            return join(VIDEO_DATA_HOME, "TAO-Amodal", split, f"videos_fps{self.video_fps}")
        else:
            return join(VIDEO_DATA_HOME, "TAO-Amodal", split, f"videos")

    def get_segmentation_masks_for_example(self, example_id: str, dataset: ObjectTrackingDataset) -> Dict[str, Any]:
        """
        Burst test set only annotates masks at 1 fps instead of all frames,
        so we need to specify frame index in the masks.
        """
        segmentation_data = dataset.get_segmentation_masks_for_example(example_id)
        if segmentation_data is None:
            return None

        if dataset.split != 'train':
            ''' Adjust masks to include frame indices for evaluation '''
            dataset_index = dataset.example_id_to_index[example_id]
            dataset_item = dataset.segmentation_dataset[dataset_index]

            masks = segmentation_data["masks"]
            frame_step = dataset_item['fps'] / dataset_item['sampling_fps']
            if not frame_step.is_integer():
                log.warning(f"Non-integer frame step {frame_step} for example {example_id} with fps {dataset_item['fps']} and sampling_fps {dataset_item['sampling_fps']}")

            for mask_id, mask_list in masks.items():
                if mask_list is None:
                    continue

                mask_list_with_frame_index = []
                for frame_idx, mask in enumerate(mask_list):
                    mask_list_with_frame_index.append({
                        'frame': int(frame_idx * frame_step),
                        'mask': mask
                    })
                masks[mask_id] = mask_list_with_frame_index

        return segmentation_data


class RefYoutubeVOSConfig(ObjectTrackingConfig):
    DATASET_NAME: ClassVar[str] = "ref-yt-vos"
    DATA_PATH: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "Ref-YT-VOS")
    HF_REPO: ClassVar[str] = "allenai/molmo2-ref-yt-vos"
    HF_SPLITS: ClassVar[Dict[str, str]] = {"train": "train", "valid": "valid"}

    @classmethod
    def _fetch_sources(cls, n_procs=1, videos=True):
        from olmo.data.video_datasets import require_files
        require_files(
            [join(cls.DATA_PATH, "valid", "Annotations")] +
            ([join(cls.DATA_PATH, split, "JPEGImages") for split in ["train", "valid"]] if videos else []),
            "Join the Refer-YouTube-VOS competition (https://competitions.codalab.org/competitions/29139) "
            f"and extract its train.zip and valid.zip in {cls.DATA_PATH}")

    @classmethod
    def _frames_dir(cls, data_split, video):
        return join(cls.DATA_PATH, data_split, "JPEGImages", video)

    @classmethod
    def _eval_masks(cls, data_split, ex):
        assert len(ex["mask_id"]) == 1
        pngs = image_files(join(cls.DATA_PATH, data_split, "Annotations", ex["video"], str(ex["qid"])))
        assert pngs, f"No masks for {ex['video']} {ex['qid']}"
        # Resized as the masks were originally, with PIL's default filter
        return {ex["mask_id"][0]: [mask_rle(read_mask(p, ex["width"], ex["height"], pil_default=True) == 255)
                                   for p in pngs]}

    @property
    def name(self):
        n = f"ref-yt-vos_{self.prompt_type}"
        if self.video_fps is not None:
            n += f"_fps_{self.video_fps}"
        if self.sampling_fps is not None:
            n += f"_sample_fps_{self.sampling_fps}"
        if self.max_objects is not None:
            n += f"_max_objects_{self.max_objects}"
        return n

    def _get_dataset_split(self, split):
        return 'train' if split == "train" else 'valid'


class RefDavis17Config(ObjectTrackingConfig):
    DATASET_NAME: ClassVar[str] = "ref-davis17"
    DATA_PATH: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "Ref-DAVIS17")
    HF_REPO: ClassVar[str] = "allenai/molmo2-ref-davis17"
    HF_SPLITS: ClassVar[Dict[str, str]] = {"train": "train", "valid": "valid"}

    @classmethod
    def _fetch_sources(cls, n_procs=1, videos=True):
        from olmo.data.download_urls import fetch
        # The unsupervised annotations, as ReferFormer's conversion used
        fetch("https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-Unsupervised-trainval-480p.zip",
              cls.DATA_PATH, "DAVIS/Annotations_unsupervised/480p")

    @classmethod
    def _frames_dir(cls, data_split, video):
        return join(cls.DATA_PATH, "DAVIS", "JPEGImages", "480p", video)

    @classmethod
    def _eval_masks(cls, data_split, ex):
        pngs = image_files(join(cls.DATA_PATH, "DAVIS", "Annotations_unsupervised", "480p", ex["video"]))
        frames = [read_mask(p, ex["width"], ex["height"]) for p in pngs]
        return {m: [mask_rle(f == obj) for f in frames] for m, obj in zip(ex["mask_id"], ex["obj_id"])}

    @property
    def name(self):
        n = f"ref-davis17_{self.prompt_type}"
        if self.video_fps is not None:
            n += f"_fps_{self.video_fps}"
        if self.sampling_fps is not None:
            n += f"_sample_fps_{self.sampling_fps}"
        if self.max_objects is not None:
            n += f"_max_objects_{self.max_objects}"
        return n

    def _get_dataset_split(self, split):
        return 'train' if split == "train" else 'valid'


class LVVISConfig(ObjectTrackingConfig):
    DATASET_NAME: ClassVar[str] = "lv-vis"
    DATA_PATH: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "LV-VIS")
    HF_REPO: ClassVar[str] = "allenai/molmo2-lv-vis"
    VIDEO_FPS: ClassVar[int] = 4

    @classmethod
    def _fetch_sources(cls, n_procs=1, videos=True):
        if videos:
            fetch_drive("1er2lBQLF75TI5O4wzGyur0YYoohMK6C3", cls.DATA_PATH, "train.zip", "train/JPEGImages")

    @classmethod
    def _frames_dir(cls, data_split, video):
        return join(cls.DATA_PATH, data_split, "JPEGImages", video)

    @property
    def name(self):
        n = f"lv-vis_{self.prompt_type}"
        if self.video_fps is not None:
            n += f"_fps_{self.video_fps}"
        if self.sampling_fps is not None:
            n += f"_sample_fps_{self.sampling_fps}"
        if self.max_objects is not None:
            n += f"_max_objects_{self.max_objects}"
        return n


class YTVISConfig(ObjectTrackingConfig):
    DATASET_NAME: ClassVar[str] = "yt-vis"
    DATA_PATH: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "YT-VIS")
    HF_REPO: ClassVar[str] = "allenai/molmo2-yt-vis"
    VIDEO_FPS: ClassVar[Optional[int]] = None

    @classmethod
    def _fetch_sources(cls, n_procs=1, videos=True):
        from olmo.data.video_datasets import require_files
        if videos:
            require_files([join(cls.DATA_PATH, "train", "JPEGImages")],
                          "Join the YouTube-VIS competition (https://codalab.lisn.upsaclay.fr/competitions/3410) "
                          f"and extract its train.zip in {cls.DATA_PATH}")

    @classmethod
    def _frames_dir(cls, data_split, video):
        return join(cls.DATA_PATH, data_split, "JPEGImages", video)

    @property
    def name(self):
        return "yt-vis_point_track_per_frame_sample_fps_2"


class ViCaSConfig(ObjectTrackingConfig):
    DATASET_NAME: ClassVar[str] = "vicas"
    DATA_PATH: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "ViCaS")
    HF_REPO: ClassVar[str] = "allenai/molmo2-vicas"

    @classmethod
    def _fetch_sources(cls, n_procs=1, videos=True):
        """kumuji/ViCaS's videos, decoded to frames, and Molmo2's list of their frame rates"""
        from huggingface_hub import hf_hub_download
        from olmo.data.video_datasets import hf_snapshot
        hf_hub_download(cls.HF_REPO, "video_original_fps.json", repo_type="dataset", local_dir=cls.DATA_PATH)
        if not videos:
            return
        if not exists(join(cls.DATA_PATH, "videos")):
            hf_snapshot("kumuji/ViCaS", cls.DATA_PATH, n_procs, ["videos*/*.mp4"])
        jobs = []
        for folder in ["videos", "videos2", "videos3"]:
            for name in sorted(os.listdir(join(cls.DATA_PATH, folder))) if exists(join(cls.DATA_PATH, folder)) else []:
                out = join(cls.DATA_PATH, "JPEGImages", name.split("_")[0])
                if name.endswith(".mp4") and not exists(out):
                    jobs.append((join(cls.DATA_PATH, folder, name), out))
        with ThreadPoolExecutor(max(n_procs, 1)) as pool:
            list(pool.map(lambda job: extract_video_frames(*job), jobs))

    @classmethod
    def _frames_dir(cls, data_split, video):
        return join(cls.DATA_PATH, "JPEGImages", video)

    @classmethod
    def _frame_step(cls, video, fps):
        return max(1, round(_read_json(join(cls.DATA_PATH, "video_original_fps.json"))[video] / fps))

    def _example_id(self, ex):
        return ex["id"]  # the tables' ids used query ids Molmo2 did not keep

    @property
    def name(self):
        n = f"vicas_{self.prompt_type}"
        if self.video_fps is not None:
            n += f"_fps_{self.video_fps}"
        if self.sampling_fps is not None:
            n += f"_sample_fps_{self.sampling_fps}"
        if self.max_objects is not None:
            n += f"_max_objects_{self.max_objects}"
        return n

    def _get_video_dir(self, split):
        return join(VIDEO_DATA_HOME, "ViCaS", f"videos_fps{self.video_fps}")


class ReVOSConfig(ObjectTrackingConfig):
    DATASET_NAME: ClassVar[str] = "revos"
    DATA_PATH: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "ReVOS")
    HF_REPO: ClassVar[str] = "allenai/molmo2-revos"
    METADATA_TYPES: ClassVar[Dict[str, type]] = {"anno_id": int}

    @classmethod
    def _fetch_sources(cls, n_procs=1, videos=True):
        from olmo.data.video_datasets import require_files
        if videos:
            require_files([join(cls.DATA_PATH, "JPEGImages")],
                          "Request ReVOS on OneDrive (see https://github.com/cilinyan/ReVOS-api) and extract its "
                          f"JPEGImages.zip in {join(cls.DATA_PATH, 'JPEGImages')}")

    @classmethod
    def _frames_dir(cls, data_split, video):
        return join(cls.DATA_PATH, "JPEGImages", video)

    @property
    def name(self):
        n = f"revos_{self.prompt_type}"
        if self.video_fps is not None:
            n += f"_fps_{self.video_fps}"
        if self.sampling_fps is not None:
            n += f"_sample_fps_{self.sampling_fps}"
        if self.max_objects is not None:
            n += f"_max_objects_{self.max_objects}"
        return n


class ReasonVOSConfig(ObjectTrackingConfig):
    """ReasonVOS (from VideoLISA), with Molmo2's annotations; their points differ from ours in a few
    frames of most queries, the masks are the same"""
    DATASET_NAME: ClassVar[str] = "reasonvos"
    DATA_PATH: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "ReasonVOS")
    HF_REPO: ClassVar[str] = "allenai/molmo2-reasonvos"
    HF_SPLITS: ClassVar[Dict[str, str]] = {"validation": "test"}

    def _get_split_dir(self, split):
        return self.DATA_PATH

    def _get_video_dir(self, split):
        return join(VIDEO_DATA_HOME, "ReasonVOS", f"videos_fps{self.video_fps}")

    @classmethod
    def _fetch_sources(cls, n_procs=1, videos=True):
        # The authors' zip (the same file as Molmo2's Google Drive copy, which is gone)
        if not exists(join(cls.DATA_PATH, "meta_expressions.json")):
            import zipfile
            from huggingface_hub import hf_hub_download
            path = hf_hub_download("ZechenBai/ReasonVOS", "ReasonVOS.zip", repo_type="dataset")
            with zipfile.ZipFile(path) as z:
                z.extractall(VIDEO_DATA_HOME)

    @classmethod
    def _frames_dir(cls, data_split, video):
        return join(cls.DATA_PATH, "JPEGImages", video)

    @classmethod
    def _load_hf_table(cls, task, hf_split):
        # Our ids (`<video>_<our qid>_<Molmo2's qid>`) numbered the queries of each object of a video
        data = super()._load_hf_table(task, hf_split)
        counts, ids = {}, []
        for ex in data.select_columns(["video", "anno_id", "qid"]):
            key = (ex["video"], ex["anno_id"][0])
            ids.append(f"{ex['video']}_{counts.get(key, 0)}_{ex['qid']}")
            counts[key] = counts.get(key, 0) + 1
        return data.add_column("orig_id", ids)

    def _example_id(self, ex) -> str:
        return ex["orig_id"]

    def from_hf_row(self, ex, split: str) -> Dict:
        out = super().from_hf_row(ex, split)
        del out["metadata"]["anno_id"]  # not in our table
        out["metadata"]["qid"] = int(ex["orig_id"].rsplit("_", 2)[1])  # our qids, as in the ids
        return out

    @classmethod
    def _eval_masks(cls, data_split, ex):
        assert len(ex["mask_id"]) == 1
        mask_dir = join(cls.DATA_PATH, "Annotations", ex["anno_id"][0])
        frames = _read_json(join(cls.DATA_PATH, "meta_expressions.json"))["videos"][ex["video"]]["frames"]
        # Frames without a mask file have no mask
        return {ex["mask_id"][0]: [
            mask_rle(read_mask(join(mask_dir, f + ".png"), ex["width"], ex["height"], "L") >= 255)
            if exists(join(mask_dir, f + ".png")) else None for f in frames]}


class MoCAConfig(ObjectTrackingConfig):
    DATASET_NAME: ClassVar[str] = "moca"
    DATA_PATH: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "MoCA")
    HF_REPO: ClassVar[str] = "allenai/molmo2-moca"
    METADATA_TYPES: ClassVar[Dict[str, type]] = {"qid": int}
    VIDEO_FPS: ClassVar[Optional[int]] = None

    @classmethod
    def _fetch_sources(cls, n_procs=1, videos=True):
        from olmo.data.download_urls import fetch
        if videos:
            fetch("https://thor.robots.ox.ac.uk/datasets/MoCA/MoCA.zip", VIDEO_DATA_HOME, "MoCA/JPEGImages")

    @classmethod
    def _frames_dir(cls, data_split, video):
        return join(cls.DATA_PATH, "JPEGImages", video)

    @property
    def name(self):
        n = f"moca_{self.prompt_type}"
        if self.video_fps is not None:
            n += f"_fps_{self.video_fps}"
        if self.sampling_fps is not None:
            n += f"_sample_fps_{self.sampling_fps}"
        if self.max_objects is not None:
            n += f"_max_objects_{self.max_objects}"
        return n

    def _get_split_dir(self, split):
        return self.DATA_PATH

    def _get_video_dir(self, split):
        return join(VIDEO_DATA_HOME, "MoCA", f"videos")


# The rows of our Prolific subsets in the tables of `allenai/molmo2-track-instruction` (per task,
# and sampling fps but for `ground`), which hold them one after another. They lack 0.4% of the
# rows (up to 2% of a subset) and so are not identical to ours, otherwise their rows are the same
# apart from rounded fps (29.97 -> 30) and the `obj_id` / `anno_id` metadata.
_M = "video_text_queries_filtered_101925_mose_clean"
_A, _B, _C = "video_text_queries_filtered_103025", "video_text_queries_103125", "video_text_queries_filtered_120325"
_F24 = "video_text_queries_filtered_fps24_and_class_name_only_filtered"
PROLIFIC_ROWS = {
    ("track", 1): {_M: (0, 8062), _A: (8062, 12087), _B: (12087, 14941), _C: (14941, 27567)},
    ("track", 2): {_M: (0, 7910), _A: (7910, 10337), _B: (10337, 13043), _F24: (13043, 16505),
                   f"{_C}_and_fps24": (16505, 28333)},
    ("ground", None): {_M: (0, 8082), _A: (8082, 12148), _B: (12148, 15056),
                       "video_text_queries_filtered_111425_category_class_name_only_filtered": (15056, 17395),
                       _C: (17395, 30021)},
    ("single_point_track", 1): {_M: (0, 14733), _A: (14733, 25701), _B: (25701, 34361)},
    ("single_point_track", 2): {_M: (0, 14426), _A: (14426, 21552), _B: (21552, 29810), _F24: (29810, 47730),
                                f"{_C}_and_fps24": (47730, 105274)},
}


class ProlificConfig(ObjectTrackingConfig):
    """Our Prolific video text queries, from `allenai/molmo2-track-instruction` (see `PROLIFIC_ROWS`)"""
    DATASET_NAME: ClassVar[str] = "prolific"
    DATA_PATH: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "prolific")
    HF_REPO: ClassVar[str] = "allenai/molmo2-track-instruction"
    METADATA_TYPES: ClassVar[Dict[str, type]] = {"qid": int}

    subset_name: str = MISSING  # required

    predicted_points_file: Optional[str] = None

    def get_default_evaluator(self, n_to_log=None):
        return VideoObjectTrackingEval(n_to_log)

    @classmethod
    def download(cls, n_procs=1, videos=True, sources=None):
        """The annotations, and the clips of `sources` (all by default) unless not `videos`"""
        import datasets
        from olmo.data.video_track_sources import make_clips
        rows = []
        for task in HF_TASKS.values():
            data = datasets.load_dataset(cls.HF_REPO, task, split="train")
            if videos:
                rows += data.select_columns(["video_dataset", "video", "clip", "fps", "start_frame", "end_frame"]).to_list()
        if videos:
            make_clips(rows, "train", n_procs, sources)

    def _select_hf_rows(self, data):
        sfps = None if self.prompt_type == "point_ground_start_end" else self.sampling_fps
        rows = PROLIFIC_ROWS.get((HF_TASKS[self.prompt_type], sfps), {}).get(self.subset_name)
        if rows is None:
            raise ValueError(f"{self.name} is not in {self.HF_REPO}")
        return data.select(range(*rows))

    def _example_id(self, ex) -> str:
        ex_id = f"{ex['clip']}_{ex['qid']}"
        # Category-name queries had the category in their ids (VIPSeg's "animal" is "other animal"),
        # but not the free-form 24fps queries on SportsMOT, BFT and SoccerNet the `fps24` subsets add
        # (BFT's category queries there are all "bird")
        free_form = "fps24" in self.subset_name and (
            ex["video_dataset"] in ("sportsmot", "soccernet") or
            (ex["video_dataset"] == "bft" and ex["expression"] != "bird"))
        if "class_name_only" in self.subset_name and not free_form:
            category = ex["expression"]
            if ex["video_dataset"] == "vipseg" and category == "animal":
                category = "other animal"
            ex_id += f"_{category}"
        if ex["task"] == "single_point_track":
            ex_id += f"_{ex['mask_id'][0]}"
        return ex_id

    def from_hf_row(self, ex, split: str) -> Dict:
        from olmo.data.video_track_sources import SOURCES
        out = super().from_hf_row(ex, split)
        out["video"] = SOURCES[ex["video_dataset"]].clip_path("train", ex["clip"], ex["fps"])
        out["video_path"] = ""
        return out

    @property
    def name(self):
        n = f"prolific_{self.subset_name}_{self.prompt_type}"
        if self.sampling_fps is not None:
            n += f"_sample_fps_{self.sampling_fps}"
        if self.max_objects is not None:
            n += f"_max_objects_{self.max_objects}"
        return n

    def _get_split_dir(self, split):
        return self.DATA_PATH

    def _get_video_dir(self, split):
        return VIDEO_DATA_HOME

    def build(self, split: str) -> ObjectTrackingDataset:
        assert split in ["train", "validation", "test"], f"Invalid split: {split}. Expected: train|validation|test"
        assert self.prompt_type in PROMPT_TYPES
        if self.prompt_type in ["point_track_per_frame", "single_point_track_per_frame"]:
            assert (self.sampling_fps is not None) or (self.interval_seconds is not None), \
                "Either `sampling_fps` or `interval_seconds` should be provided."

        is_eval = split != "train"
        split_dir = join(self.DATA_PATH, self.subset_name)

        if is_eval:
            segmentation_dataset, example_id_to_index = self._load_segmentation_dataset(split_dir)
        else:
            segmentation_dataset, example_id_to_index = None, None

        data_lookup = {}
        if self.predicted_points_file:
            assert self.prompt_type == "single_point_track_per_frame", \
                "Predicted points can only be used with 'single_point_track_per_frame' prompt type."

            assert self.predicted_points_file.endswith(".json")
            hf_path = self.predicted_points_file.replace(".json", "-hf")
            if file_exists(hf_path):
                data = load_from_disk(hf_path, keep_in_memory=False)
                log.info(f"Loading {self.DATASET_NAME} HF data from {hf_path} for {len(data)} examples")
            else:
                with open(self.predicted_points_file, 'r') as f:
                    predicted_points = json.load(f)
                log.info(f"Loading predicted points from {self.predicted_points_file} for {len(predicted_points)} examples")
                data = predicted_points
        else:
            if is_eval:
                raise ValueError(f"{self.name}: only the train annotations are released")
            data, data_lookup = self._load_hf_data(split)

        return ObjectTrackingDataset(
            data=data,
            cfg=self,
            split=split,
            is_eval=is_eval,
            split_dir=split_dir,
            video_dir=self.video_dir if self.video_dir else VIDEO_DATA_HOME,
            task_name=self._build_task_name(),
            segmentation_dataset=segmentation_dataset,
            example_id_to_index=example_id_to_index,
            data_lookup=data_lookup,
        )

    def format_example(self, ex, rng, dataset: ObjectTrackingDataset):
        if self.predicted_points_file:
            video = ex['video']
            single_point_example_id = ex['id']
            video_path = join(dataset.video_dir, video)

            frame_idx = round(ex['start_time'] * self.video_fps)
            ex['frame_trajectories'] = [{
                'frame': frame_idx,
                'time': ex['start_time'],
                'points': {
                    '0': {
                        'point': ex['start_point_pixel'],
                        'occluded': False
                    }
                }
            }]
            message_list = self._create_message_list(ex)

            metadata = {
                'example_id': single_point_example_id,
                'task': dataset.task_name,
                'expression': ex['expression'],
                'w': ex['metadata']['w'],
                'h': ex['metadata']['h'],
                'video_fps': self.video_fps,
                'video': video,
            }

            if dataset.is_eval:
                metadata['points'] = message_list[0]['points']
                example_id = single_point_example_id.rsplit('_', 1)[0]
                segmentation_data = self.get_segmentation_masks_for_example(example_id, dataset)
                metadata.update(segmentation_data)

            return {
                'video': video_path,
                'message_list': message_list,
                'sampling_fps': self.sampling_fps,
                'metadata': metadata
            }
        else:
            video = ex['video']
            video = join(ex['video_path'], video)
            example_id = ex['id']
            video_path = join(dataset.video_dir, video)
            dataset.data_lookup[example_id] = dataset.data_lookup.get(example_id, None)

            message_list = self._create_message_list(ex)

            video_fps = round(ex.get("fps", self.video_fps))
            metadata = ex.get('metadata', {})
            metadata.update({
                'example_id': example_id,
                'task': dataset.task_name,
                'expression': ex['expression'],
                'w': ex['metadata']['w'],
                'h': ex['metadata']['h'],
                'video_fps': video_fps,
                'video': video,
            })
            if self.use_fps_sampling:
                candidate_sampling_fps = self.get_candidate_sampling_fps(video_fps)
                metadata.update({
                    'sampler_overrides': {
                        'frame_sample_mode': 'fps',
                        'candidate_sampling_fps': candidate_sampling_fps,
                        'min_fps': self.sampling_fps,
                    }
                })

            if dataset.is_eval:
                metadata['points'] = message_list[0]['points']
                lookup_id = example_id
                if self.prompt_type == 'single_point_track_per_frame':
                    lookup_id = example_id.rsplit('_', 1)[0]
                segmentation_data = dataset.get_segmentation_masks_for_example(lookup_id)
                metadata.update(segmentation_data)

            return {
                'video': video_path,
                'message_list': message_list,
                'sampling_fps': self.sampling_fps,
                'metadata': metadata
            }


def _bbox_frames(subset: str, video: str) -> str:
    """Path of the frames of a video of `allenai/molmo2-single-object-track` in its subset's frame
    folder, which our ids used"""
    if subset == "vasttrack":
        return f"{re.sub(r'-[0-9]+$', '', video)}/{video}"  # the frames are in a folder per class
    return video


def _manual(path: str, instructions: str):
    def _check(n_procs=1):
        from olmo.data.video_datasets import require_files
        require_files([path], instructions)
    return _check


def _drive_zip(file_id: str, out_dir: str, name: str, expect: str):
    return lambda n_procs=1: fetch_drive(file_id, out_dir, name, expect)


def _fetch_lasot(n_procs=1):
    """l-lt/LaSOT's per-class zips, extracted to LaSOT/annotation/<video>/img"""
    from olmo.data.video_datasets import hf_snapshot, extract_zips
    out = join(VIDEO_DATA_HOME, "LaSOT", "annotation")
    if not exists(join(out, "airplane-1")):
        hf_snapshot("l-lt/LaSOT", out, n_procs, ["*.zip"])
        extract_zips(out)


def _fetch_trackingnet(chunks: List[str], n_procs=1):
    """SilvioGiancola/TrackingNet's frames (a zip per video) of `chunks`, extracted to
    TrackingNet/<chunk>/frames/<video>"""
    import zipfile
    from olmo.data.video_datasets import hf_snapshot
    root = join(VIDEO_DATA_HOME, "TrackingNet")
    for chunk in chunks:
        frames = join(root, chunk, "frames")
        if exists(join(root, chunk, "frames.done")):
            continue
        hf_snapshot("SilvioGiancola/TrackingNet", root, n_procs, [f"{chunk}/zips/*.zip"])
        for name in sorted(os.listdir(join(root, chunk, "zips"))):
            if not exists(join(frames, name[:-len(".zip")])):
                with zipfile.ZipFile(join(root, chunk, "zips", name)) as z:
                    z.extractall(frames)
        open(join(root, chunk, "frames.done"), "w").close()


# Where the videos of each bbox-single-point-track subset come from: `fetch` downloads (or checks
# for) its files, and `frames(video)` is the frame folder a video is encoded from, if the subset's
# videos are not used as they are (Molmo2's sources)
BBOX_SOURCES = {
    "lvosv1": dict(
        fetch=_drive_zip("1pdA1Y7-VE4coj6yacya-kolZs6hKuQpS", join(VIDEO_DATA_HOME, "LVOSv1"), "train.zip", "train/JPEGImages"),
        frames=lambda v: join(VIDEO_DATA_HOME, "LVOSv1", "train", "JPEGImages", v)),
    "lvosv2": dict(
        fetch=_drive_zip("1-ehpl5s0Fd14WwtT-GmWtIWa_BxZl9D6", join(VIDEO_DATA_HOME, "LVOSv2"), "train.zip", "train/JPEGImages"),
        frames=lambda v: join(VIDEO_DATA_HOME, "LVOSv2", "train", "JPEGImages", v)),
    "lasot": dict(fetch=_fetch_lasot, frames=lambda v: join(VIDEO_DATA_HOME, "LaSOT", "annotation", v, "img")),
    "uwcot": dict(fetch=_drive_zip("1WlzOujduTPcoSSh8XujwMk-GGtMMTTx1", VIDEO_DATA_HOME, "UW-COT220.zip", "UW-COT220")),
    "webuot": dict(fetch=_drive_zip("1IFXUY04H6xyisBdwEqw-9CZ4MJ_cfX82", join(VIDEO_DATA_HOME, "webuot"), "Train.zip", "Train")),
    "webuav": dict(
        fetch=_manual(join(VIDEO_DATA_HOME, "WebUAV", "Train"),
                      "Request WebUAV-3M (https://github.com/983632847/WebUAV-3M), then in its Dataset folder run "
                      "`zip -s 0 zip/Train/Train.zip --out Train_Single.zip` and extract Train_Single.zip in "
                      f"{join(VIDEO_DATA_HOME, 'WebUAV', 'Train')}"),
        frames=lambda v: join(VIDEO_DATA_HOME, "WebUAV", "Train", v, "img")),
    "latot": dict(
        fetch=_manual(join(VIDEO_DATA_HOME, "LaTOT", "LaTOT"),
                      "Download both parts of LaTOT (https://drive.google.com/drive/folders/1eMKQnRPLTC9URhiW0eRQ1z6tqwh9YB-k, "
                      "https://drive.google.com/drive/folders/1u5PHyt20RmwvsgNsUf7TVFfwZ3Mc3pko) and unrar them "
                      f"in {join(VIDEO_DATA_HOME, 'LaTOT', 'LaTOT')}"),
        frames=lambda v: join(VIDEO_DATA_HOME, "LaTOT", "LaTOT", v, "img")),
    "got10k": dict(
        fetch=_manual(join(VIDEO_DATA_HOME, "GOT-10k", "train"),
                      "Register at http://got-10k.aitestunion.com/downloads, download full_data.zip and extract its "
                      f"train split in {join(VIDEO_DATA_HOME, 'GOT-10k', 'train')}"),
        frames=lambda v: join(VIDEO_DATA_HOME, "GOT-10k", "train", v)),
    "tnl2k": dict(
        fetch=_manual(join(VIDEO_DATA_HOME, "TNL2K", "train"),
                      "Download TNL2K's TNL2K_train_subset zips (see https://github.com/wangxiao5791509/TNL2K_evaluation_toolkit) "
                      f"and extract them so each video's frames are in {join(VIDEO_DATA_HOME, 'TNL2K', 'train')}/<video>/imgs"),
        frames=lambda v: join(VIDEO_DATA_HOME, "TNL2K", "train", v, "imgs")),
    "vasttrack": dict(
        fetch=_manual(join(VIDEO_DATA_HOME, "VastTrack", "train"),
                      "Download VastTrack's training zips (https://1drv.ms/f/s!AnWdA-LZ-BEt5W9kQtMU8nB19qpy?e=IYm3eF) and "
                      f"extract them in {join(VIDEO_DATA_HOME, 'VastTrack', 'train')}"),
        frames=lambda v: join(VIDEO_DATA_HOME, "VastTrack", "train", v, "imgs")),  # v is <class>/<video>
    "tnllt": dict(
        fetch=_manual(join(VIDEO_DATA_HOME, "TNLLT", "frames"),
                      "Download every part of TNLLT (https://www.dropbox.com/scl/fo/yr5avjhdvgn4btev5a2wg/AIAA3H31e_s8pWtGA7EK14M?rlkey=ny3tw5uttdzqrvs36mp1wc2j8), "
                      "then `cat TNLLT_part_* | tar xz` and put the videos' folders in "
                      f"{join(VIDEO_DATA_HOME, 'TNLLT', 'frames')}"),
        frames=lambda v: join(VIDEO_DATA_HOME, "TNLLT", "frames", v, "imgs")),
}


class BboxSinglePointTrackConfig(BaseDatasetConfig):
    DATASET_NAME: ClassVar[str] = "bbox-single-point-track"
    DATA_PATH: ClassVar[str] = VIDEO_DATA_HOME  # not used directly; subset_name determines paths

    DATA_PATHS: ClassVar[Dict[str, Dict[str, str]]] = {
        # 3741 videos, no expressions
        'mosev1': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "MOSEv1", 'train', 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "MOSEv1", "videos_fps5"),
        },
        # 7631 videos, no expressions
        'mosev2': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "MOSEv2", 'train', 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "MOSEv2", "videos_fps5"),
        },
        # 149 videos
        'lvosv1': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "LVOSv1", 'train', 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "LVOSv1", "videos_fps6"),
        },
        # 601 videos, no expressions
        'lvosv2': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "LVOSv2", 'train', 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "LVOSv2", "videos_fps6"),
        },
        # 2628 videos (dense); 7311 videos (annotation_full, partial expressions)
        'uvo': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "UVO", "annotation_full", "dense", ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "UVO", "videos", "uvo_videos_dense_clips"),
        },
        # 1105 videos
        'lasot': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "LaSOT", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "LaSOT", "videos"),
        },
        # 212 videos
        'uwcot': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "UW-COT220", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "UW-COT220"),
        },
        # 844 videos
        'webuot': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "webuot", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "webuot", "Train"),
        },
        # 3166 videos
        'webuav': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "WebUAV", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "WebUAV", "videos"),
        },
        # 223 videos
        'latot': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "LaTOT", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "LaTOT", "videos"),
        },
        # 9209 videos
        'got10k': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "GOT-10k", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "GOT-10k", "videos"),
        },
        # 877 videos
        'tnl2k': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "TNL2K", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "TNL2K", "videos"),
        },
        # 46500 videos
        'vasttrack': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "VastTrack", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "VastTrack", "videos"),
        },
        # 147 videos
        'tnllt': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "TNLLT", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "TNLLT", "videos"),
        },
        # 2445 videos, no expressions
        'trackingnet0': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_0", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_0", "videos"),
        },
        # 2423 videos, no expressions
        'trackingnet1': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_1", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_1", "videos"),
        },
        # 2440 videos, no expressions
        'trackingnet2': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_2", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_2", "videos"),
        },
        # 2441 videos, no expressions
        'trackingnet3': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_3", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_3", "videos"),
        },
        # 2432 videos, no expressions
        'trackingnet4': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_4", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_4", "videos"),
        },
        # 2442 videos, no expressions
        'trackingnet5': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_5", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_5", "videos"),
        },
        # 2442 videos, no expressions
        'trackingnet6': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_6", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_6", "videos"),
        },
        # 2432 videos, no expressions
        'trackingnet7': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_7", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_7", "videos"),
        },
        # 2428 videos, no expressions
        'trackingnet8': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_8", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_8", "videos"),
        },
        # 2436 videos, no expressions
        'trackingnet9': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_9", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_9", "videos"),
        },
        # 2429 videos, no expressions
        'trackingnet10': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_10", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_10", "videos"),
        },
        # 2424 videos, no expressions
        'trackingnet11': {
            'annotation': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_11", 'annotation', ),
            'video_dir': os.path.join(VIDEO_DATA_HOME, "TrackingNet", "TRAIN_11", "videos"),
        },
    }
    subset_name: str = MISSING  # required
    video_dir: Optional[str] = None
    point_type: str = "largest_center"
    prompt_type: str = "single_point_track_per_frame"
    video_fps: Optional[int] = None
    sampling_fps: Optional[int] = None
    interval_seconds: Optional[float] = None
    use_fps_sampling: bool = True
    min_sampling_fps: int=1

    render_as_box3d: float = 0.0
    """Probability of asking for (and rendering) an example's tracks as 3D boxes instead of points."""
    replicate: bool = False
    """Add the box3d messages as copies of the point messages instead of replacing them"""

    @property
    def name(self):
        return f"bbox-single-point-track_{self.subset_name}_{self.prompt_type}_sample_fps_{self.sampling_fps}"

    def _get_split_dir(self, split):
        return self.DATA_PATHS[self.subset_name]['annotation']

    def _get_video_dir(self, split):
        return self.DATA_PATHS[self.subset_name]['video_dir']

    def _get_full_annotation_file_path(self, split: str) -> str:
        return join(self._get_split_dir(split), f"{self.point_type}_20251031")

    def _build_task_name(self) -> str:
        """Generate a concise task name based on configuration."""
        components = [
            self.DATASET_NAME,
            self.prompt_type,
        ]

        if self.video_fps is not None:
            components.append(f"fps_{self.video_fps}")

        if self.sampling_fps is not None:
            components.append(f"sample_fps_{self.sampling_fps}")
        elif self.interval_seconds is not None:
            components.append(f"interval_seconds_{self.interval_seconds}")
        return "_".join(components)

    HF_REPO: ClassVar[str] = "allenai/molmo2-single-object-track"
    """Molmo2's release of these annotations (one config per subset; MOSE and UVO are not in it)"""

    def _hf_config(self) -> str:
        if self.subset_name.startswith("trackingnet"):
            return "trackingnet"
        if self.subset_name not in BBOX_SOURCES:
            raise ValueError(f"bbox-single-point-track subset {self.subset_name} is not released")
        return {"tnllt": "tnnlt"}.get(self.subset_name, self.subset_name)

    def build(self, split: str):
        import datasets
        if split != "train":
            raise ValueError("bbox-single-point-track only has a train split")
        dataset = datasets.load_dataset(self.HF_REPO, self._hf_config(), split="train")
        # Molmo2 repeats each example for sampling fps 1 and 2
        sampling_fps = self.sampling_fps or 1
        dataset = dataset.filter(lambda x: x == sampling_fps, input_columns="sampling_fps")
        if self.subset_name.startswith("trackingnet"):
            chunk = set(_read_json(join(VIDEO_DATA_HOME, "TrackingNet", "chunk_videos.json"))[
                f"TRAIN_{self.subset_name[len('trackingnet'):]}"])
            dataset = dataset.filter(lambda x: x in chunk, input_columns="video")
        if self.use_fps_sampling:
            def _try_get_fps(video_fps):
                if video_fps is None:
                    video_fps = self.video_fps
                try:
                    self.get_candidate_sampling_fps(video_fps)
                    return True
                except ValueError:
                    return False
            n = len(dataset)
            dataset = dataset.filter(_try_get_fps, input_columns="fps")
            n_skipped = n - len(dataset)
            if get_global_rank() == 0 and n_skipped > 0:
                log.warning(f"Skipping {n_skipped} because of FPS sampling mismatchs")
        video_dir = self.video_dir if self.video_dir else self.DATA_PATHS[self.subset_name]['video_dir']
        return ObjectTrackingDataset(
            dataset, self, split,
            False, self._get_split_dir(split), video_dir, self._build_task_name(),
            None, None, {}
        )

    def _preprocess_example(self, ex):
        """
        An example of `HF_REPO` in tracking data format (without the tables' unused `anno_id`).
        """
        video = ex["video"]
        frame_trajectories = []
        for frame in ex["frame_trajectories"]:
            assert [p["id"] for p in frame["points"]] == [0]
            frame_trajectories.append({
                'frame': frame["frame"],
                'time': frame["time"],
                'points': {
                    '0': {
                        'point': frame["points"][0]["point"],
                        'occluded': False
                    }
                }
            })

        # LVOS' tables had int qids
        qid = int(ex["qid"]) if self.subset_name in ("lvosv1", "lvosv2") else ex["qid"]
        metadata = dict(w=ex["width"], h=ex["height"], qid=qid, obj_id=ex["obj_id"],
                        n_frames=ex["n_frames"], mask_id=ex["mask_id"])

        result = {
            "id": f"{_bbox_frames(self.subset_name, video)}_{ex['obj_id'][0]}",
            "video": f"{video}.mp4",
            "prompt_type": self.prompt_type,
            "frame_trajectories": frame_trajectories,
            "expression": ex['expression'],
            "fps": ex.get("fps", None),
            "sampling_fps": self.sampling_fps,
            "metadata": metadata,
        }

        return result

    @classmethod
    def download(cls, n_procs=1, videos=True, subsets=None, trackingnet_chunks=None):
        """Molmo2's annotations and (with `videos`) the videos of `subsets` (default all), most
        encoded from the subsets' frames as Molmo2 does; TrackingNet (about 1TB) only for the chunks
        (0-11) in `trackingnet_chunks`, default all"""
        import datasets
        from huggingface_hub import HfApi
        tn_dir = join(VIDEO_DATA_HOME, "TrackingNet")
        if not exists(join(tn_dir, "chunk_videos.json")):
            chunks = {}
            for f in HfApi().list_repo_files("SilvioGiancola/TrackingNet", repo_type="dataset"):
                parts = f.split("/")
                if len(parts) == 3 and parts[0].startswith("TRAIN_") and parts[1] == "anno":
                    chunks.setdefault(parts[0], []).append(parts[2][:-len(".txt")])
            os.makedirs(tn_dir, exist_ok=True)
            with open(join(tn_dir, "chunk_videos.json"), "w") as f:
                json.dump({k: sorted(v) for k, v in chunks.items()}, f)
        tables = {name: datasets.load_dataset(cls.HF_REPO, config, split="train")
                  for name, config in [(n, {"tnllt": "tnnlt"}.get(n, n)) for n in list(BBOX_SOURCES) + ["trackingnet"]]}
        if not videos:
            return
        for name in subsets or list(BBOX_SOURCES) + ["trackingnet"]:
            table = tables[name]
            if name == "trackingnet":
                chunk_of = {v: k for k, vs in _read_json(join(tn_dir, "chunk_videos.json")).items() for v in vs}
                chunks = [f"TRAIN_{i}" for i in (range(12) if trackingnet_chunks is None else trackingnet_chunks)]
                _fetch_trackingnet(chunks, n_procs)
                jobs = [dict(frames_dir=join(tn_dir, chunk_of[v], "frames", v), fps=fps,
                             output_path=join(tn_dir, chunk_of[v], "videos", v + ".mp4"))
                        for v, fps in zip(table["video"], table["fps"]) if chunk_of[v] in chunks]
            else:
                source = BBOX_SOURCES[name]
                source["fetch"](n_procs)
                if "frames" not in source:
                    continue  # the subset's own videos are used as they are
                video_dir = cls.DATA_PATHS[name]["video_dir"]
                jobs = [dict(frames_dir=source["frames"](_bbox_frames(name, v)), fps=fps,
                             output_path=join(video_dir, v + ".mp4"))
                        for v, fps in zip(table["video"], table["fps"])]
            encode_videos(list({j["output_path"]: j for j in jobs}.values()), n_procs)

    def _create_message_list(self, ex):
        """
        Create message list for a single example, formatting point data based on prompt_type.

        Args:
            ex (dict): Dataset example with trajectories and metadata

        Returns:
            list: List of message dictionaries with style, prompt, points data
        """
        # style: video_per_frame_point or video_start_end_point
        prompt_type = self.prompt_type.replace('per_frame_point', 'per_frame').replace('start_end_point', 'start_end')
        style = f"video_{prompt_type}"

        point_frames = []
        object_id_to_idx = {obj_id: idx for idx, obj_id in enumerate(ex['metadata']['mask_id'])}

        # Extract trajectory data depending on format
        # if self.prompt_type == "point_track_per_frame":
        # Process all frames with their trajectory points
        frame_trajectories = ex['frame_trajectories']
        for frame_data in frame_trajectories:
            frame_idx = frame_data['frame']
            time = frame_data['time']
            points = {k: v for k, v in frame_data['points'].items() if v is not None}  # Object ID -> point location mapping

            # Format: {frame_idx: {time: time, points: {obj_id: point_data}}}
            point_frames.append({
                'frame': frame_idx,
                'time': time,
                'points': {
                    object_id_to_idx[obj_id]: {
                        'point': point_info['point'],
                        'occluded': point_info['occluded']
                    } for obj_id, point_info in points.items()
                }
            })

        point_frames.sort(key=lambda x: x['frame'])

        if not point_frames:
            point_frames = None

        return [{
            "style": style,
            "question": ex.get('prompt', None), # NOTE: label is used to create tracking prompt instead
            "label": ex['expression'],
            "points": point_frames,
            "sampling_fps": self.sampling_fps,
            "width": ex['metadata']['w'],
            "height": ex['metadata']['h'],
        }]

    def get_candidate_sampling_fps(self, video_fps: int) -> List[int]:
        """Get candidate sampling fps values for current video fps and dataset sampling fps."""
        if self.sampling_fps:
            return get_candidate_sampling_fps(video_fps, self.sampling_fps)
        elif self.interval_seconds:
            sampling_fps = int(round(1.0 / self.interval_seconds))
            return get_candidate_sampling_fps(video_fps, sampling_fps)
        else:
            return get_candidate_sampling_fps(video_fps, self.min_sampling_fps)
            # raise ValueError("Either `sampling_fps` or `interval_seconds` must be provided.")

    def _load_segmentation_dataset(self, split_dir: str):
        """
        Load HuggingFace dataset containing segmentation masks for each frame.
        Used for evaluating if point is on object.

        Returns:
            segmentation_dataset: Loaded HF dataset object
            example_id_to_index (Dict[str, int]): Dict mapping example_id to HF dataset index for quick lookup
        """
        try:
            from datasets import load_from_disk

            hf_dataset_path = join(split_dir, "annotation", self.point_type)

            if not os.path.exists(hf_dataset_path):
                raise FileNotFoundError(
                    f"Segmentation dataset not found at: {hf_dataset_path}. "
                )

            log.info(f"Loading segmentation dataset from: {hf_dataset_path}")
            segmentation_dataset = load_from_disk(hf_dataset_path)

            if len(segmentation_dataset) == 0:
                raise ValueError(f"Empty dataset loaded from {hf_dataset_path}")

            first_item = segmentation_dataset[0]
            required_fields = ['id', 'masks', 'h', 'w']
            missing_fields = [field for field in required_fields if field not in first_item]
            if missing_fields:
                raise ValueError(f"Dataset missing required fields: {missing_fields}. Found fields: {list(first_item.keys())}")

            example_id_to_index: Dict[str, int] = {}
            for idx, item in enumerate(segmentation_dataset):
                example_id = item['id']
                if example_id in example_id_to_index:
                    log.warning(f"Duplicate example_id found: {example_id}")
                example_id_to_index[example_id] = idx

            log.info(f"Successfully loaded {len(segmentation_dataset)} examples, created lookup for {len(example_id_to_index)} unique IDs")

            return segmentation_dataset, example_id_to_index

        except (ImportError, ModuleNotFoundError) as e:
            raise ImportError(f"Failed to import required modules for dataset loading: {e}")

    def format_example(self, ex, rng, dataset):
        ex = self._preprocess_example(ex)
        video = ex['video']
        example_id = ex['id']
        message_list = self._create_message_list(ex)
        video_fps = round(ex.get("fps", self.video_fps))
        metadata = ex.get('metadata', {})
        metadata.update({
            'example_id': example_id,
            'task': self._build_task_name(),
            'expression': ex['expression'],
            'w': ex['metadata']['w'],
            'h': ex['metadata']['h'],
            'video_fps': video_fps,
            'video': video,
        })
        if self.use_fps_sampling:
            candidate_sampling_fps = self.get_candidate_sampling_fps(video_fps)
            metadata.update({
                'sampler_overrides': {
                    'frame_sample_mode': 'fps',
                    'candidate_sampling_fps': candidate_sampling_fps,
                    'min_fps': self.sampling_fps,
                }
            })
        if dataset.is_eval:
            metadata['points'] = message_list[0]['points']
            lookup_id = example_id
            if self.prompt_type == 'single_point_track_per_frame':
                lookup_id = example_id.rsplit('_', 1)[0]
            segmentation_data = dataset.get_segmentation_masks_for_example(lookup_id)
            metadata.update(segmentation_data)
        return {
            'video': join(dataset.video_dir, video),
            'message_list': message_list,
            'sampling_fps': self.sampling_fps,
            'metadata': metadata
        }


class Molmo2VideoTrackEval(ListDatasetConfig):
    """`allenai/Molmo2-VideoTrackEval` in place of the internal prolific track benchmarks.

    One config per category, byte-identical to
    `prolific_molmo2_track_benchmark_121325_final_category_<category>_point_track_per_frame_sample_fps_1`
    apart from the message's dead `question` field (the release has no `prompt` column, and the
    formatter templates the prompt from `label` for this style anyway).

    `download` fetches the annotations and cuts the clips from their sources (see
    `olmo.data.video_track_sources`); `metadata["video"]` keeps the internal rows' relative path.
    """
    HF_SOURCE: ClassVar[str] = "allenai/Molmo2-VideoTrackEval"
    CONFIGS: ClassVar[Dict[str, str]] = {
        # public config -> the internal benchmark's category
        "animal": "animals", "dance": "dance", "misc": "misc", "person": "person",
        "sports": "sports",
    }
    N_MASK_SLOTS: ClassVar[int] = 10
    """`masks` is an HF struct with a field per object slot, so absent objects are present as
    None. Matching the internal dict means padding out to the same width."""

    config: str = "person"
    sampling_fps: int = 1
    use_fps_sampling: bool = True

    box3d: bool = False
    """Ask for the tracks as 3D boxes instead of points; the frames selected are the same."""

    @property
    def name(self):
        n = f"molmo2_video_track_eval_{self.config}_sample_fps_{self.sampling_fps}"
        return n + "_box3d" if self.box3d else n

    def get_default_evaluator(self, n_to_log=None):
        # No metric for 3D-box tracks yet, so those runs only produce predictions.
        if self.box3d:
            return None
        return VideoObjectTrackingEval(n_to_log)

    @classmethod
    def _cache_path(cls, config: str) -> str:
        return join(VIDEO_DATA_HOME, "public_tracking", "molmo2_video_track_eval", config, "test")

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """Fetch the annotations for every config, and create their clips unless not `videos`"""
        from datasets import load_dataset
        from olmo.data.video_track_sources import make_clips

        rows = []
        for config in cls.CONFIGS:
            cache = cls._cache_path(config)
            if not exists(cache):
                log.info("Fetching %s (%s)", cls.HF_SOURCE, config)
                data = load_dataset(cls.HF_SOURCE, config, split="test")
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                data.save_to_disk(cache)
            if videos:
                from datasets import load_from_disk
                rows += load_from_disk(cache).select_columns(
                    ["video_dataset", "video", "clip", "fps", "start_frame", "end_frame"]).to_list()
        if videos:
            make_clips(rows, "test", n_procs)

    def build_data(self, split: str):
        assert split in ["validation", "test"], f"Invalid split: {split}"
        assert self.config in self.CONFIGS, f"Unknown config {self.config}"
        from datasets import load_from_disk

        cache = self._cache_path(self.config)
        if not exists(cache):
            raise FileNotFoundError(
                f"{self.name} is not downloaded ({cache} is missing); run "
                f"{type(self).__name__}.download() first")
        data = load_from_disk(cache)
        n_all = len(data)
        with main_process_first():
            data = data.filter(self._fps_is_usable, input_columns="fps")
        if len(data) != n_all:
            log.info("%s: %d of %d rows", self.name, len(data), n_all)
        return data

    def _fps_is_usable(self, fps) -> bool:
        try:
            get_candidate_sampling_fps(fps, self.sampling_fps)
            return True
        except ValueError:
            return False

    def _point_frames(self, ex, mask_ids, step: int):
        """The release's per-frame points on the internal benchmark's sampling grid.

        A frame is kept for an object when it lands on the grid, and a run of frames the grid
        misses contributes nothing unless it is a single isolated frame, which is always kept.
        """
        fps = float(ex["fps"])
        idx_of = {m: i for i, m in enumerate(mask_ids)}
        frames = defaultdict(dict)
        for entry in ex["points"]:
            obj_idx = idx_of[str(entry["object_id"])]
            points, i, n = entry["points"], 0, len(entry["points"])
            while i < n:
                if points[i] is None:
                    i += 1
                    continue
                end = i
                while end + 1 < n and points[end + 1] is not None:
                    end += 1
                keep = [f for f in range(i, end + 1) if f % step == 0]
                if not keep and i == end:
                    keep = [i]
                for f in keep:
                    frames[f][obj_idx] = {"point": points[f], "occluded": False}
                i = end + 1
        if not frames:
            return None
        return [{"frame": f, "time": f / fps, "points": frames[f]} for f in sorted(frames)]

    def _masks(self, ex, mask_ids):
        idx_of = {m: i for i, m in enumerate(mask_ids)}
        by_idx = {idx_of[str(m["object_id"])]: m["masks"] for m in ex["masks"]}
        return {str(i): by_idx.get(i) for i in range(max(self.N_MASK_SLOTS, len(mask_ids)))}

    def format_example(self, ex, rng, split: str) -> Dict[str, Any]:
        video_fps = round(float(ex["fps"]))
        mask_ids = [str(m) for m in ex["mask_id"]]
        points = self._point_frames(ex, mask_ids, video_fps // self.sampling_fps)
        style = "video_point_track_per_frame"
        if self.box3d:
            from olmo.data.data_formatter import VIDEO_TRACK_BOX3D_STYLES
            style = {v: k for k, v in VIDEO_TRACK_BOX3D_STYLES.items()}[style]
        message = {
            "style": style,
            # The release has no prompt column; the formatter templates one from `label`.
            "question": None,
            "label": ex["exp"],
            "points": points,
            "sampling_fps": self.sampling_fps,
            "width": ex["w"],
            "height": ex["h"],
        }
        video = join(ex["video_source"], ex["clip"] + ".mp4")
        # Keys are in the internal loader's order: the annotation's own metadata first, then what
        # `format_example` adds, then the segmentation fields.
        metadata = {
            "w": ex["w"],
            "h": ex["h"],
            "qid": int(ex["id"].rsplit("_", 1)[1]),
            "obj_id": list(ex["obj_id"]),
            "anno_id": list(ex["obj_id"]),
            "n_frames": ex["n_frames"],
            "mask_id": mask_ids,
            "example_id": ex["id"],
            # The internal task name, which is what the benchmark's saved predictions carry.
            "task": f"prolific_point_track_per_frame_sample_fps_{self.sampling_fps}",
            "expression": ex["exp"],
            "video_fps": video_fps,
            "video": video,
        }
        if self.use_fps_sampling:
            metadata["sampler_overrides"] = {
                "frame_sample_mode": "fps",
                "candidate_sampling_fps": get_candidate_sampling_fps(video_fps, self.sampling_fps),
                "min_fps": self.sampling_fps,
            }
        metadata["points"] = points
        metadata["masks"] = self._masks(ex, mask_ids)
        from olmo.data.video_track_sources import SOURCES
        return {
            "video": SOURCES[ex["video_dataset"]].clip_path("test", ex["clip"], ex["fps"]),
            "message_list": [message],
            "sampling_fps": self.sampling_fps,
            "metadata": metadata,
        }
