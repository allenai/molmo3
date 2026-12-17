import glob
import json
import logging
import math
import os
import random
from collections import defaultdict
from functools import lru_cache
from os.path import join, exists, basename
from typing import ClassVar, Optional, Tuple, List

import datasets
import numpy as np
from pycocotools import mask as mask_utils

from olmo.data.dataset import ListDatasetConfig, VIDEO_DATA_HOME
from olmo.eval.molmo_prediction_evaluators import VixMoCaptionEval, VixMoPointCountEval, \
    VixMoPointEval, PointCloseEval
from olmo.util import split_into_groups, set_example_style, make_random_generator, \
    add_style_copies

log = logging.getLogger(__name__)


def seconds_to_timestamp(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = seconds % 60  # Keep decimal
    # keep two decimal places for seconds by default
    formatted = f"{hours:02}:{minutes:02}:{seconds:05.2f}"
    return formatted


VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".webm")

YOUTUBE_CC_SUBDIRS = ["youtube-cc-exist", "youtube-cc-kw", "youtube-cc-temporal"]

YOUTUBE_CC_INSTRUCTIONS = (
    "The videos are YouTube videos to download by `video_id` (see the README of the dataset's HF "
    f"repo), placed as {VIDEO_DATA_HOME}/youtube-cc/<subdir>/<video_id>/<video_id>.<ext> where "
    f"<subdir> is one of {YOUTUBE_CC_SUBDIRS}"
)


def find_youtube_cc_video(video_id: str) -> str:
    """Path of a Molmo2 YouTube video, laid out as Molmo2 does (the first of `YOUTUBE_CC_SUBDIRS`
    holding it: some ids were downloaded into several)"""
    for subdir in YOUTUBE_CC_SUBDIRS:
        folder = join(VIDEO_DATA_HOME, "youtube-cc", subdir, video_id)
        if os.path.isdir(folder):
            files = [f for f in os.listdir(folder) if f.endswith(VIDEO_EXTS)]
            if files:
                files.sort(key=lambda f: (VIDEO_EXTS.index(os.path.splitext(f)[1]), f))
                return join(folder, files[0])
    raise FileNotFoundError(f"No video for {video_id}. {YOUTUBE_CC_INSTRUCTIONS}")


def group_rows_by_video(ds, columns):
    """`[(video_id, [row, ...]), ...]` of a flat HF dataset with one row per question, in order of
    each video's first row"""
    groups = {}
    for row in ds.select_columns(["video_id"] + columns):
        groups.setdefault(row["video_id"], []).append(row)
    return list(groups.items())


@lru_cache(maxsize=None)
def _dir_listing(path: str) -> frozenset:
    return frozenset(os.listdir(path)) if os.path.isdir(path) else frozenset()


# (dir, file name prefix) searched for Molmo2-Cap's non-Koala videos, in an order that finds the
# file each was captioned on when an id was downloaded into several of these (it was for ~3%)
CAPTION_VIDEO_DIRS = [
    ("youtube_temporal/batch_1", ""), ("intern/batch_1", ""), ("kw_youtube/batch_1", ""),
] + [
    (f"LLaVA-Video-178K/{d}_youtube_v0_1/liwei_youtube_videos/videos/youtube_video_2024", "ytb_")
    for d in ["0_30_s", "30_60_s", "1_2_m", "2_3_m"]
] + [
    ("LLaVA-Video-178K/1_2_m_youtube_v0_1/liwei_youtube_videos/videos/hdvila", ""),
] + [
    (f"LLaVA-Video-178K/{d}_academic_v0_1/academic_source/activitynet{sub}", "v_")
    for d in ["0_30_s", "30_60_s", "1_2_m", "2_3_m"] for sub in ["", "/v1-3/train_val"]
]

# Molmo2-Cap ids truncated in the release
CAPTION_ID_FIXES = {"a_": "a_v_1fL2VyM"}

CAPTION_VIDEO_INSTRUCTIONS = (
    "Molmo2-Cap's videos must be downloaded by hand, see https://huggingface.co/datasets/allenai/Molmo2-Cap. "
    "Rows with a `video_start` are Koala-36M clips of the YouTube video, placed as "
    f"{VIDEO_DATA_HOME}/koala/batch_1/<clip>.mp4 (clip names from the repo's koala_meta.zip); the "
    f"others are found by `video_id` in {VIDEO_DATA_HOME}/<dir>/<prefix><video_id>.<ext>, for the "
    f"(dir, prefix) pairs {CAPTION_VIDEO_DIRS}, or else as YouTube videos laid out as "
    f"{VIDEO_DATA_HOME}/youtube-cc/<subdir>/<video_id>/<video_id>.<ext>"
)


def _koala_clips_file():
    return join(VIDEO_DATA_HOME, "video_captions", "molmo2_cap_koala_clips.json")


@lru_cache(maxsize=None)
def _koala_clips():
    """`"<YouTube id>|<start>|<end>" -> Koala-36M clip name`"""
    with open(_koala_clips_file()) as f:
        return json.load(f)


def find_caption_video(video_id, video_start=None, video_end=None) -> str:
    """Path of the video of a Molmo2-Cap row"""
    if video_start is not None:
        name = _koala_clips().get(f"{video_id}|{video_start}|{video_end}")
        if name is None:
            raise FileNotFoundError(f"No Koala-36M clip of {video_id} [{video_start}, {video_end}]")
        return join(VIDEO_DATA_HOME, "koala", "batch_1", f"{name}.mp4")
    video_id = CAPTION_ID_FIXES.get(video_id, video_id)
    for subdir, prefix in CAPTION_VIDEO_DIRS:
        names = _dir_listing(join(VIDEO_DATA_HOME, subdir))
        for ext in VIDEO_EXTS:
            if prefix + video_id + ext in names:
                return join(VIDEO_DATA_HOME, subdir, prefix + video_id + ext)
    try:
        return find_youtube_cc_video(video_id)
    except FileNotFoundError:
        raise FileNotFoundError(f"No video for {video_id}. {CAPTION_VIDEO_INSTRUCTIONS}")


def check_videos(find, keys, instructions):
    """Raise with `instructions` if `find(*key)` fails or names a missing file for any of `keys`"""
    missing = []
    for key in keys:
        try:
            path = find(*key)
        except FileNotFoundError:
            path = None
        if path is None or not os.path.exists(path):
            missing.append(key)
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(keys)} videos are missing (e.g. "
                                f"{missing[:5]}). {instructions}")


class _CaptionRows:
    """`(messages, HF row)` pairs, keeping only row indices in memory"""
    def __init__(self, ds, items):
        self.ds = ds
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        messages, row = self.items[i]
        return messages, self.ds[row]


class VixMoCaptionsConfig(ListDatasetConfig):
    """Captions from `allenai/Molmo2-Cap`, our v3 table minus 0.4% of its videos"""
    subset: str = "all"
    include_video_transcript: bool = False
    include_video_caption: bool = False
    include_merged_caption: bool = False
    include_video_image_merged_caption: bool = False
    n_clip_captions: int = 0
    n_clip_transcripts: int = 0
    n_frame_captions: int = 0
    expanded_clip_captions: int = 0
    included_expanded_clip_transcripts: bool = False
    min_score: int = 0
    clip_video: bool = False
    max_caption_per_video: int = 4
    weight: Optional[float] = None
    version: str = "v2"

    @property
    def name(self):
        return "vixmo3_top_level_captions_min_3"

    HF_REPO: ClassVar[str] = "allenai/Molmo2-Cap"
    version2style: ClassVar[dict] = {
        "merged_caption": "video_merged_caption",
        "video_caption": "video_short_caption",
        "video_transcript": "video_transcript",
        "video_image_merged_caption": "video_long_caption"
    }
    version2column: ClassVar[dict] = {
        "merged_caption": "merged_caption",
        "video_caption": "video_caption",
        "video_transcript": "video_transcript",
        "video_image_merged_caption": "video_frame_merged_caption",
    }
    # Of intern, youtube_temporal and LLaVA-Video-178K videos
    corrupt_video_ids: ClassVar[set] = {
        "-6xu3wJTRJk", "34cuCnucXhE", "iQ9Rww7IyAM", "kpYkcHQ1yxg", "qrgnGsVYwLM", "r_qmz7g0Bwc",
        "hHsqxtMdsLA", "m7FDcgPjd34", "BQD5d6XFG7M", "fe51NdK6ASI",
        "0OfUqrbRa2Y", "mTXBQzptWAg", "NyuA4FatDQk",
        "fwwo0GsYB7c", "2vJKcdVyjLk",
    }

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The captions and the Koala-36M clip names of `HF_REPO`; with `videos`, check the videos
        (downloaded by hand) are there"""
        from huggingface_hub import hf_hub_download
        import ast
        import zipfile
        datasets.load_dataset_builder(cls.HF_REPO).download_and_prepare(num_proc=n_procs)
        if not exists(_koala_clips_file()):
            clips = {}
            with zipfile.ZipFile(hf_hub_download(cls.HF_REPO, "koala_meta.zip", repo_type="dataset")) as z:
                for name in z.namelist():
                    if not name.endswith(".json"):
                        continue
                    meta = json.loads(z.read(name))
                    video_id = meta["url"].split("v=", 1)[1]
                    for start, end in ast.literal_eval(meta["clips"]):
                        clips[f"{video_id}|{start}|{end}"] = basename(name)[:-len(".json")]
            os.makedirs(os.path.dirname(_koala_clips_file()), exist_ok=True)
            with open(_koala_clips_file() + ".tmp", "w") as f:
                json.dump(clips, f)
            os.replace(_koala_clips_file() + ".tmp", _koala_clips_file())
        if videos:
            keys = []
            for split in ["train", "val"]:
                ds = datasets.load_dataset(cls.HF_REPO, split=split)
                keys += [(r["video_id"], r["video_start"], r["video_end"]) for r in
                         ds.select_columns(["video_id", "video_start", "video_end"])
                         if not (r["video_start"] is None and r["video_id"] in cls.corrupt_video_ids)]
            check_videos(find_caption_video, sorted(set(keys), key=str), CAPTION_VIDEO_INSTRUCTIONS)

    def build_data(self, split: str):
        """
        Each video will be annotated with:

        include_video_transcript: Include human transcript after seeing the full video
        include_video_caption: Include human re-written caption after seeing the full video
        include_merged_caption: Include caption build from all clip-captions
        include_video_image_merged_caption: Caption built from clip and frame captions
        n_clip_captions: Include n randomly selected clip captions
        n_clip_transcripts: Include n randomly selected clip transcripts
        n_frame_captions: Include n randomly selected frame captions
        expanded_clip_captions: Include concatenated captions for sequences of clips of length
                                `expanded_clip_captions`
        included_expanded_clip_transcripts: Include concatenated clips transcripts for sequences of
                                            clips of length `expanded_clip_captions`
        """
        assert split in ["train", "validation", "val"], f"Invalid split: {split}"
        assert self.subset == "all" and self.version == "v3", \
            f"Only the v3 captions of all videos are released, not {self.version}/{self.subset}"
        assert any([
            self.include_merged_caption,
            self.include_video_caption,
            self.include_video_image_merged_caption,
            self.n_clip_captions,
            self.n_frame_captions,
            self.expanded_clip_captions,
            self.include_video_transcript,
        ]), "No inputs were specified"

        # make a mutable copy of the class-level dict
        version2style = dict(self.version2style)
        if not self.include_video_image_merged_caption:
            version2style['merged_caption'] = "video_long_caption"

        cap_versions = []
        if self.include_merged_caption:
            cap_versions.append("merged_caption")
        if self.include_video_caption:
            cap_versions.append("video_caption")
        if self.include_video_transcript:
            cap_versions.append("video_transcript")
        if self.include_video_image_merged_caption:
            cap_versions.append("video_image_merged_caption")

        ds = datasets.load_dataset(self.HF_REPO, split="train" if split == "train" else "val")
        columns = ["video_id", "video_start", "annotation_score"] + [self.version2column[v] for v in cap_versions]
        if self.expanded_clip_captions:
            columns += ["clip_timestamps", "clip_captions", "clip_transcripts"]
        data_list_format = []
        for row_ix, example in enumerate(ds.select_columns(columns)):
            if example["video_start"] is None and example["video_id"] in self.corrupt_video_ids:
                continue
            if example["annotation_score"] < self.min_score:
                continue
            messages = []
            for version in cap_versions:
                caption = example[self.version2column[version]]
                if caption is None:
                    continue
                message = dict(
                    text=caption,
                    style=version2style[version],
                )
                messages.append(message)

            if self.expanded_clip_captions:
                # include clip-level captions with clip timestamps and captions
                for c in range(1, self.expanded_clip_captions + 1):
                    last_start = len(example["clip_timestamps"]) - c + 1
                    # if there are not enough clips to expand to c clips, skip
                    if last_start <= 0:
                        continue

                    for i in range(0, last_start, 1):
                        clip_start_time = example["clip_timestamps"][i][0]
                        # start of next clip (e.g. i+c) == end of previous clip (i+c-1)
                        clip_end_time = example["clip_timestamps"][i + c - 1][1]
                        if self.included_expanded_clip_transcripts:
                            clip_cap_versions = ["clip_captions", "clip_transcripts"]
                        else:
                            clip_cap_versions = ["clip_captions"]

                        for clip_cap_version in clip_cap_versions:
                            caption = "\n".join(example[clip_cap_version][i:i + c])
                            message = dict(
                                text=caption,
                                style="video_clip_caption_start_end" if clip_cap_version != "clip_transcripts" else "video_clip_transcript_start_end",
                                start_time=clip_start_time,
                                end_time=clip_end_time,
                            )
                            messages.append(message)

            # placeholder to indicate we should randomly sample some of these elements in `format_example`
            # We sample so we get different elements each epoch
            # Note we always merge these samples so we can ensure we always sample different
            # captions each epoch if sampling multiple captions
            if self.n_frame_captions:
                messages.append(dict(style="frame_captions"))
            if self.n_clip_captions:
                messages.append(dict(style="clip_captions"))
            if self.n_clip_transcripts:
                messages.append(dict(style="clip_transcripts"))

            if len(messages) == 0:
                # Might occur since some videos are missing `video_caption`/`video_transcript`
                continue

            if self.max_caption_per_video:
                for msg in split_into_groups(messages, self.max_caption_per_video):
                    data_list_format.append((msg, row_ix))
            else:
                data_list_format.append((messages, row_ix))

        return _CaptionRows(ds, data_list_format)

    def format_example(self, example, rng: np.random.RandomState, split: str):
        messages, example = example
        post_processed_messages = []
        for message in messages:
            if message["style"] == "frame_captions":
                n_captions = len(example["frame_captions"])
                for ix in rng.choice(n_captions, min(self.n_frame_captions, n_captions), replace=False):
                    post_processed_messages.append(dict(
                        text=example["frame_captions"][ix],
                        timestamp=example["frame_timestamps"][ix],
                        style="video_frame_caption_timestamp",
                    ))
            elif message["style"] in ["clip_captions", "clip_transcripts"]:
                n_captions = len(example["clip_timestamps"])
                if message["style"] == "clip_captions":
                    n = self.n_clip_captions
                    captions = example["clip_captions"]
                    style = "caption"
                else:
                    n = self.n_clip_transcripts
                    captions = example["clip_transcripts"]
                    style = "transcript"
                for ix in rng.choice(len(captions), min(n, len(captions)), replace=False):
                    post_processed_messages.append(dict(
                        text=captions[ix],
                        start_time=example["clip_timestamps"][ix][0],
                        end_time=example["clip_timestamps"][ix][1],
                        style=f"video_clip_{style}_start_end",
                    ))
            else:
                post_processed_messages.append(message)
        video_path = find_caption_video(example["video_id"], example["video_start"], example["video_end"])
        return {
            "video": video_path,
            "metadata": dict(video_path=video_path),
            "message_list": post_processed_messages,
            "weight": self.weight
        }


def _bounded_clip_name(video_id, start, end):
    """Molmo2's name of a clip cut from `video_id`, e.g. `<id>_bounded_decimal_2_0.17_141.7`"""
    def fmt(t):
        s = f"{t:.2f}".rstrip("0") or "0"
        return s + "0" if s.endswith(".") else s
    return f"{video_id}_bounded_decimal_2_{fmt(start)}_{fmt(end)}"


class VixMoCaptionsEvalConfig(ListDatasetConfig):
    """`allenai/Molmo2-CapEval`: its vimeo videos are downloaded, the ego4d and bdd100k ones are manual"""
    DEFAULT_MAX_TOKENS: ClassVar[int] = 2048
    version: str = "v1"

    HF_REPO: ClassVar[str] = "allenai/Molmo2-CapEval"
    data_path: ClassVar[str] = join(VIDEO_DATA_HOME, "video-caption-eval")
    MANUAL_DOWNLOAD_INSTRUCTIONS: ClassVar[str] = (
        f"The bdd100k and ego4d videos must be downloaded by hand into {data_path}: "
        "bdd100k/<video_id>.mov from BDD100K, and Ego4D clips cut from <video_id>.mp4 with "
        "`ffmpeg -ss <start> -to <end> -i <video_id>.mp4 -c copy <video_id>_bounded_decimal_2_<start>_<end>.mp4` "
        "(times with two decimals, trailing zeros stripped, e.g. 0.80 -> 0.8, 3.00 -> 3.0) into "
        "ego4d/; see https://huggingface.co/datasets/allenai/Molmo2-CapEval"
    )

    def get_default_evaluator(self, n_to_log=None):
        return VixMoCaptionEval(n_to_log=n_to_log, version=self.version)

    @classmethod
    def _video_path(cls, index, source, video_id, start=None, end=None):
        if source == "ego4d" and start is not None:
            return join(cls.data_path, "ego4d", _bounded_clip_name(video_id, start, end) + ".mp4")
        if source == "bdd100k":
            return join(cls.data_path, "bdd100k", video_id + ".mov")
        if source == "vimeo":
            # vimeo/<category>/vimeo_<id>.mp4
            return index.get(f"vimeo_{video_id}")
        return index.get(video_id)

    @staticmethod
    def _key(row):
        return row["source"], row["video_id"], row["video_start"], row["video_end"]

    @classmethod
    def _video_index(cls):
        index = {}
        for root, _, files in os.walk(cls.data_path, followlinks=True):
            for f in files:
                index.setdefault(os.path.splitext(f)[0], join(root, f))
        return index

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The annotations, and with `videos` the vimeo videos (the others are manual)"""
        datasets.load_dataset_builder(cls.HF_REPO).download_and_prepare(num_proc=n_procs)
        if videos:
            if not exists(join(cls.data_path, "vimeo")):
                from olmo.data.video_datasets import hf_snapshot, extract_zips
                hf_snapshot(cls.HF_REPO, cls.data_path, n_procs, ["vimeo_videos.zip"])
                extract_zips(cls.data_path)
            index = cls._video_index()
            ds = datasets.load_dataset(cls.HF_REPO, split="test")
            check_videos(lambda *key: cls._video_path(index, *key), [cls._key(row) for row in ds],
                         cls.MANUAL_DOWNLOAD_INSTRUCTIONS)

    def build_data(self, split: str):
        assert split in ["test"]
        assert self.version == "v2", "Only v2 (allenai/Molmo2-CapEval) is released"
        index = self._video_index()
        data = []
        for row in datasets.load_dataset(self.HF_REPO, split="test"):
            video_path = self._video_path(index, *self._key(row))
            if video_path is None:
                raise FileNotFoundError(f"No video for {row['source']} {row['video_id']}. {self.MANUAL_DOWNLOAD_INSTRUCTIONS}")
            data.append({
                "video": video_path,
                "style": "video_long_caption",
                "metadata": {
                    "data": {
                        "video": os.path.relpath(video_path, VIDEO_DATA_HOME),
                        "duration": row["duration"],
                        "atomic_statements": row["atomic_statements"],
                        "categories": row["statement_categories"],
                        "aggregated_annotations": row["aggregated_caption"],
                    },
                    "video_path": video_path,
                }
            })
        return data


class _VideoGroups:
    """A flat HF dataset with one row per question grouped by video: item i is `(video_id, rows)`"""
    def __init__(self, ds, columns):
        ids = ds["video_id"]
        self.starts = [i for i in range(len(ids)) if i == 0 or ids[i] != ids[i - 1]]
        self.ids = [ids[i] for i in self.starts]
        assert len(set(self.ids)) == len(self.ids), "a video's rows are not consecutive"
        self.ends = self.starts[1:] + [len(ids)]
        self.ds = ds.select_columns(columns)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        batch = self.ds[self.starts[i]:self.ends[i]]
        return self.ids[i], [dict(zip(batch, values)) for values in zip(*batch.values())]


def _download_youtube_cc_qa(repo, split, n_procs, videos):
    datasets.load_dataset_builder(repo).download_and_prepare(num_proc=n_procs)
    if videos:
        ids = dict.fromkeys(datasets.load_dataset(repo, split=split)["video_id"])
        check_videos(find_youtube_cc_video, [(v,) for v in ids], YOUTUBE_CC_INSTRUCTIONS)


class VixMoHumanQAConfig(ListDatasetConfig):
    """`allenai/Molmo2-AskModelAnything`, our QA minus 0.3% of its videos"""
    HF_REPO: ClassVar[str] = "allenai/Molmo2-AskModelAnything"
    HF_SPLIT: ClassVar[str] = "HumanQA"

    @property
    def name(self):
        return "vixmo_human_qa"

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The QA, and with `videos` check the YouTube videos (downloaded by hand) are there"""
        _download_youtube_cc_qa(cls.HF_REPO, cls.HF_SPLIT, n_procs, videos)

    def build_data(self, split: str):
        ds = datasets.load_dataset(self.HF_REPO, split=self.HF_SPLIT)
        data_list = []
        for video_id, rows in group_rows_by_video(ds, ["question", "answer"]):
            messages = []
            for ex in rows:
                question = ex["question"]
                answer = ex["answer"]
                if answer.strip():
                    messages.append(dict(question=question.strip(), answer=answer.strip(), style="user_qa"))
            if messages:
                data_list.append(dict(video_id=video_id, message_list=messages))
        return data_list

    def format_example(self, example, rng, split: str):
        return {
            "video": find_youtube_cc_video(example["video_id"]),
            "message_list": example["message_list"],
        }


class VixMoSynCaptionsQAConfig(ListDatasetConfig):
    """`allenai/Molmo2-VideoCapQA`, our v2 QA minus 0.2% of its videos (every split holds all of it,
    as the original's did)"""
    data_path: ClassVar[str] = join(VIDEO_DATA_HOME, "LLM-QA")
    version: str = "v1"
    exclude_counting: bool = False

    HF_REPO: ClassVar[str] = "allenai/Molmo2-VideoCapQA"
    HF_SPLIT: ClassVar[str] = "CapQA"

    @property
    def name(self):
        return f"vixmo_syn_video_capqa_{self.version}"

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The QA, and with `videos` check the YouTube videos (downloaded by hand) are there"""
        _download_youtube_cc_qa(cls.HF_REPO, cls.HF_SPLIT, n_procs, videos)

    def build(self, split: str) -> 'FormattedData':
        if split == "val":
            split = "validation"
        return super().build(split)

    def build_data(self, split: str):
        assert self.version == "v2", f"Only v2 is released, not {self.version}"
        assert not self.exclude_counting, "The release lacks the questions' `IsCount` flags"
        assert split in ["train", "validation", "test"], split
        ds = datasets.load_dataset(self.HF_REPO, split=self.HF_SPLIT)
        return _VideoGroups(ds, ["Question", "Answer", "NegativeAnswers"])

    def format_example(self, example, rng, split: str):
        video_id, qas = example
        message_list = []
        for ex in qas:
            question = ex["Question"]
            answer = ex["Answer"]
            neg_options = list(ex["NegativeAnswers"])
            answer_idx = rng.randint(0, len(neg_options) + 1)
            neg_options.insert(answer_idx, answer)
            message_list.append(dict(
                question=question,
                answer_idx=answer_idx,
                options=neg_options,
                style="video_multiple_choice",
            ))
        video = find_youtube_cc_video(video_id)
        return dict(video=video, message_list=message_list,
                    metadata=dict(example_id=f"vixmo_syn_qa_{basename(video)}"))


class VixMoSynCaptionsSubtitleQAConfig(ListDatasetConfig, name='vixmo_syn_video_capqa_with_sub'):
    """`allenai/Molmo2-VideoSubtitleQA`, our v2 QA minus 0.1% of its videos (every split holds all
    of it, as the original's did)"""
    data_path: ClassVar[str] = join(VIDEO_DATA_HOME, "LLM-QA")
    answer_type: str = "all"
    version: str = "v1"

    HF_REPO: ClassVar[str] = "allenai/Molmo2-VideoSubtitleQA"
    HF_SPLIT: ClassVar[str] = "SubtitleQA"

    @property
    def name(self):
        return "vixmo_syn_video_capqa_with_sub_v2"

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The QA, and with `videos` check the YouTube videos (downloaded by hand) are there"""
        _download_youtube_cc_qa(cls.HF_REPO, cls.HF_SPLIT, n_procs, videos)

    def build(self, split: str) -> 'FormattedData':
        if split == "val":
            split = "validation"
        return super().build(split)

    def build_data(self, split: str):
        assert self.version == "v2", f"Only v2 is released, not {self.version}"
        assert split in ["train", "validation", "test"], split
        ds = datasets.load_dataset(self.HF_REPO, split=self.HF_SPLIT)
        return _VideoGroups(ds, ["Question", "Answer", "NegativeAnswers", "subtitle"])

    def format_example(self, example, rng, split: str):
        video_id, qas = example
        message_list = []
        subtitle = {}
        # Every row of a video holds its subtitles
        for sub in qas[0]["subtitle"]:
            subtitle[(sub['start'], sub['end'])] = sub['text']

        for ex in qas:
            question = ex["Question"]
            answer = ex["Answer"]
            neg_options = list(ex["NegativeAnswers"])
            answer_idx = rng.randint(0, len(neg_options) + 1)
            neg_options.insert(answer_idx, answer)
            message_list.append(dict(
                question=question,
                answer_idx=answer_idx,
                options=neg_options,
                style="video_multiple_choice",
            ))
        video = find_youtube_cc_video(video_id)
        return dict(
            video=video,
            subtitle=subtitle,
            message_list=message_list,
            metadata=dict(example_id=f"vixmo_syn_qa_{basename(video)}")
        )


def generate_consecutive_options(correct, min_val=0):
    # pick an offset from -3 to 0, but clamp so that start >= min_val
    possible_offsets = [o for o in range(-3, 1) if correct + o >= min_val]
    start_offset = random.choice(possible_offsets)
    start = correct + start_offset
    return [start + i for i in range(4)]


def sample_random_clip(
    video_duration: float,
    start_time: float,
    end_time: float,
    min_seconds: float,
    max_seconds: float,
    timestamp_step: float = 0.5,
    seed: Optional[int] = None
) -> Tuple[float, float]:
    """
    Randomly choose a clip [clip_start, clip_end] such that:
      - 0 <= clip_start <= start_time <= end_time <= clip_end <= video_duration
      - min_seconds <= (clip_end - clip_start) <= max_seconds
      - clip_start is a multiple of timestamp_step (e.g., 0.5, 1/30, etc.)
      - Uniform randomness by default:
          * start is uniform over all feasible aligned starts
          * duration is uniform within the feasible range for that start

    Args:
      timestamp_step: grid step for clip_start alignment (must be > 0).
      seed: optional RNG seed for reproducibility.

    Raises:
      ValueError if inputs are invalid or constraints are impossible.
    """
    EPS = 1e-9

    # Validation
    if video_duration <= 0:
        raise ValueError("video_duration must be positive.")
    if min_seconds <= 0 or max_seconds <= 0:
        raise ValueError("min_seconds and max_seconds must be positive.")
    if timestamp_step <= 0:
        raise ValueError("timestamp_step must be positive.")
    if min_seconds - max_seconds > EPS:
        raise ValueError("min_seconds cannot exceed max_seconds.")
    if not (0 <= start_time <= end_time <= video_duration):
        raise ValueError(f"Require 0 <= start_time <= end_time <= video_duration but got {start_time, end_time, video_duration}.")

    seg_len = end_time - start_time
    if seg_len - max_seconds > EPS:
        raise ValueError(f"Required segment is longer than max_seconds. Got {start_time, end_time, max_seconds}")

    # Global feasible duration range
    W_min = max(seg_len, min_seconds)
    W_max = min(max_seconds, video_duration)
    if W_min - W_max > EPS:
        raise ValueError("No feasible clip length given the constraints and video length.")

    step = float(timestamp_step)

    # k range from lower bound (ensuring end_time can be included with max W)
    start_lower = max(0.0, end_time - W_max)
    # and upper bound (must not exceed start_time, and leave room for at least W_min)
    start_upper = min(start_time, video_duration - W_min)

    k_min = math.ceil((start_lower - EPS) / step)
    k_max = math.floor((start_upper + EPS) / step)

    if k_min > k_max:
        raise ValueError("No grid-aligned start can satisfy the constraints.")

    # Collect feasible k where the local W interval is non-empty
    feasible_k = []
    for k in range(k_min, k_max + 1):
        clip_start = k * step
        w_low = max(W_min, end_time - clip_start)
        w_high = min(W_max, video_duration - clip_start)
        if w_low <= w_high + EPS:
            feasible_k.append((k, w_low, w_high))

    if not feasible_k:
        raise ValueError("No grid-aligned start yields a feasible duration window.")

    rng = random.Random(seed) if seed is not None else random

    # Sample start index uniformly among feasible grid points
    k, w_low, w_high = rng.choice(feasible_k)
    clip_start = k * step

    # Sample duration uniformly within feasible window for this start
    W = w_low if abs(w_high - w_low) <= EPS else rng.uniform(w_low, w_high)
    clip_end = clip_start + W

    # Final safety checks (tolerant to float noise)
    assert -EPS <= clip_start <= start_time + EPS
    assert end_time - EPS <= clip_end <= video_duration + EPS
    assert min_seconds - EPS <= (clip_end - clip_start) <= max_seconds + EPS
    assert abs((clip_start / step) - round(clip_start / step)) <= 1e-6  # grid aligned

    return float(clip_start), float(clip_end)


VIDEO_POINT_REPO = "allenai/Molmo2-VideoPoint"
VIDEO_COUNT_EVAL_REPO = "allenai/Molmo2-VideoCountEval"

# 2fps re-encodes searched for each `video_source`, relative to `VixMoPointsConfig.video_root`, in
# Molmo2's order (it picks the table's file for all but ~0.1% of the ids held by several)
VIDEO_POINT_DIRS = {
    "youtube": ["youtube-cc-exist-2fps", "youtube-cc-kw-2fps", "youtube-cc-temporal-2fps"],
    "MammalNet": ["MammalNet/trimmed_video-2fps"],
}

VIDEO_POINT_INSTRUCTIONS = (
    f"The videos must be downloaded by hand (see https://huggingface.co/datasets/{VIDEO_POINT_REPO}) "
    "and re-encoded at 2fps as <video_id>_2fps.mp4, placed in "
    f"{VIDEO_DATA_HOME}/youtube-cc/<dir> for the dirs of {VIDEO_POINT_DIRS}, or for the generated "
    f"videos (`video_source` generated, ids <prefix>/<name>) as "
    f"{VIDEO_DATA_HOME}/defection_video/train/<prefix>-2fps/<name>_2fps.mp4"
)


def video_point_candidates(video_id, video_source):
    """Paths (relative to their root) of the files a Molmo2-VideoPoint video can be, in search order"""
    if video_source == "generated":
        prefix, name = video_id.rsplit("/", 1)
        subdirs = [join("train", f"{prefix}-2fps")]
        root = join(VIDEO_DATA_HOME, "defection_video")
    else:
        name = video_id
        subdirs = VIDEO_POINT_DIRS[video_source]
        root = join(VIDEO_DATA_HOME, "youtube-cc")
    return [join(d, f"{name}_2fps.mp4") for d in subdirs
            if f"{name}_2fps.mp4" in _dir_listing(join(root, d))]


def _file_duration(path):
    import av
    with av.open(path) as container:
        return container.duration / av.time_base


def _video_point_paths(video_ids, video_sources, durations):
    """The `2fps_video_path` (relative to its root) of each row's video, raising if any is missing.

    A few ids were annotated on several downloads of the video (with different durations); their
    rows get the file whose duration is closest to theirs, the others the first one found"""
    by_key = defaultdict(set)
    for key, duration in zip(zip(video_ids, video_sources), durations):
        by_key[key].add(duration)
    found, missing = {}, []
    for (video_id, source), key_durations in by_key.items():
        candidates = video_point_candidates(video_id, source)
        if not candidates:
            missing.append((video_id, source))
        elif len(key_durations) == 1 or len(candidates) == 1:
            for d in key_durations:
                found[(video_id, source, d)] = candidates[0]
        else:
            root = join(VIDEO_DATA_HOME, "defection_video" if source == "generated" else "youtube-cc")
            file_durations = [_file_duration(join(root, c)) for c in candidates]
            for d in key_durations:
                found[(video_id, source, d)] = candidates[int(np.argmin([abs(f - d) for f in file_durations]))]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(by_key)} videos are missing (e.g. "
                                f"{missing[:5]}). {VIDEO_POINT_INSTRUCTIONS}")
    return [found[k] for k in zip(video_ids, video_sources, durations)]


def load_video_points():
    """`allenai/Molmo2-VideoPoint` as our pointing table: its train split (all it has) minus 1.8% of
    the rows, whose videos had no duration or are not in the repo; its points are rounded to 2
    decimals and clip ends cut to 1. It lacks `capability`, `unanswerable` (rows that are and have
    a count were left out) and `explanation`"""
    df = datasets.load_dataset(VIDEO_POINT_REPO, "default", split="train").to_pandas()
    df = df.rename(columns=dict(label="query", two_fps_timestamps="timestamps",
                                annotator_unsure="unsure", category="subset"))
    df["subset"] = df["subset"].replace({"action_or_event": "action/event"})
    df["split"] = "train"
    df["unanswerable"] = False
    df["explanation"] = ""
    df["ann_start_timestamp"] = [min(ts) if len(ts) else np.nan for ts in df["timestamps"]]
    df["ann_end_timestamp"] = [max(ts) if len(ts) else np.nan for ts in df["timestamps"]]
    df["2fps_video_path"] = _video_point_paths(df["video_id"], df["video_source"], df["video_duration"])
    return df


class VixMoPointsConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 2048
    subset: str = "all"
    capability: str = "all"
    mode: List[str] = ("point", )
    include_unsure: bool = False
    include_zero: bool = True
    include_nonzero_unanswerable: bool = False
    flat: bool = False
    min_points: int = -1
    max_points: int = -1
    point_sort_by: Optional[str] = "xy"
    use_2fps_video: bool = True
    max_seconds: int = -1
    max_raw_duration: int = -1
    fake_timestamp_fps: Optional[int] = None
    load_clip_times_from_metadata: bool = False
    fake_fps_candidates: Optional[List[float]] = None
    multi_message_short_clips: bool = False
    p_multi_turn: float = 0.5
    oversample: bool = False
    render_as_box3d: float = 0.0
    """Probability of rendering a message's points as fake 3D boxes (`video_points_as_3d_det`)"""
    replicate: bool = False
    """Add the box3d messages as copies of the point messages instead of replacing them"""

    corrupt_videos: ClassVar[set] = {
        'youtube-cc-exist-2fps/5fvMsY0fdlA_2fps.mp4',
        'youtube-cc-exist-2fps/S4QRCBJHjcM_2fps.mp4',
        'youtube-cc-exist-2fps/bj9kuemDLy4_2fps.mp4',
        'youtube-cc-exist-2fps/53jDAb9lM3c_2fps.mp4',
        'youtube-cc-exist-2fps/fcCwR-EzZwU_2fps.mp4',
        'youtube-cc-exist-2fps/H_Jht3DKbsQ_2fps.mp4',
        'youtube-cc-exist-2fps/lkG7m3yjj2k_2fps.mp4',
        'youtube-cc-exist-2fps/pqcim7sQjyI_2fps.mp4',
        'youtube-cc-exist-2fps/5GLgBKdkbR0_2fps.mp4',
        'youtube-cc-exist-2fps/uTo5c47bZzk_2fps.mp4',
        'youtube-cc-exist-2fps/0LkJ_zcSDqs_2fps.mp4',
        'youtube-cc-exist-2fps/JwSfuxRm8WA_2fps.mp4',
        'youtube-cc-exist-2fps/8Sh7XpIW55o_2fps.mp4',
        'youtube-cc-exist-2fps/DpYxzINmX8w_2fps.mp4',
        'youtube-cc-exist-2fps/Ag1fW6GX0M8_2fps.mp4',
        'youtube-cc-exist-2fps/I2tZQUAnAPA_2fps.mp4',
        'youtube-cc-exist-2fps/8Cvz8k9MzW8_2fps.mp4',
        'youtube-cc-exist-2fps/FHUxcO6jH2Q_2fps.mp4',
        'youtube-cc-exist-2fps/bvRB-E9v6K8_2fps.mp4',
        'youtube-cc-exist-2fps/WzDnorAzWVU_2fps.mp4',
        'youtube-cc-exist-2fps/KlQGPlbtOE8_2fps.mp4',
        'youtube-cc-exist-2fps/KTrDXKnQRTM_2fps.mp4',
        'youtube-cc-exist-2fps/lfapRt3RId0_2fps.mp4',
        'youtube-cc-exist-2fps/XhOp91r3Ed4_2fps.mp4',
        'youtube-cc-exist-2fps/T0WudxReNwE_2fps.mp4',
        'youtube-cc-exist-2fps/UbBe3Dt7QaI_2fps.mp4',
        'youtube-cc-exist-2fps/mJKFIGUzA6A_2fps.mp4',
        'youtube-cc-exist-2fps/yQ9J10QMiDk_2fps.mp4',
        'youtube-cc-exist-2fps/wzAl3L83LmI_2fps.mp4',
        'youtube-cc-exist-2fps/YcAqdzsqESs_2fps.mp4'
    }
    data_path: ClassVar[str] = join(VIDEO_DATA_HOME, "video_points")
    video_root: ClassVar[str] = join(VIDEO_DATA_HOME, "youtube-cc")
    gen_video_root: ClassVar[str] = join(VIDEO_DATA_HOME, "defection_video")

    @property
    def name(self):
        return "vixmo_points_oversample_no_clip" if self.oversample else "vixmo_points_count_clip_63s"

    def get_default_evaluator(self, n_to_log=None):
        return VixMoPointCountEval(n_to_log=n_to_log)

    def _build_example(self, video_path, msg, fake_timestamp_fps, max_seconds):
        metadata = {
            "points": msg["points"],
            "timestamps": msg["timestamps"],
            "subset": msg["subset"],
            "count": msg["count"],
            "video_path": video_path,
            "example_id": msg["example_id"],
        }
        if fake_timestamp_fps is not None:
            metadata["fake_timestamp_fps"] = fake_timestamp_fps
        if max_seconds > 0:
            metadata["clip_start_time"] = msg["clip_start_time"]
            metadata["clip_end_time"] = msg["clip_end_time"]
        msg.update(
            {
                "video": video_path,
                "metadata": metadata,
            }
        )
        return msg

    def build_data(self, split: str):
        assert split in ["train", "val"], f"Invalid split: {split}"

        # Use per-call mutable copies of fake_timestamp_fps and timestamp_step
        fake_timestamp_fps = self.fake_timestamp_fps
        timestamp_step = 1 / fake_timestamp_fps if fake_timestamp_fps is not None else 0.5

        if split == "val":
            return self._build_count_eval()
        if self.capability != "all" or self.include_nonzero_unanswerable or not self.use_2fps_video:
            raise ValueError(f"{VIDEO_POINT_REPO} has no capability or unanswerable columns, nor "
                             f"the original videos' paths")
        if self.load_clip_times_from_metadata:
            assert self.max_seconds == 63, "the clips in the release are for max_seconds=63"

        assert fake_timestamp_fps is None or self.fake_fps_candidates is None, \
            "Only one of fake_timestamp_fps and fake_fps_candidates should be provided."
        if self.multi_message_short_clips:
            assert not self.flat

        random.seed(42)
        df = load_video_points()
        df = df[df["split"] == split]
        if self.subset != "all":
            df = df[df["subset"] == self.subset]
        if not self.include_unsure:
            df = df[~df["unsure"]]
        if not self.include_nonzero_unanswerable:
            df = df[~((df["unanswerable"]) & (df["count"] != 0))]
        if not self.include_zero:
            df = df[df["count"] != 0]
        if self.min_points >= 0:
            df = df[df["count"] >= self.min_points]
        if self.max_points >= 0:
            df = df[df["count"] <= self.max_points]
        if self.max_raw_duration > 0:
            df = df[df["video_duration"] <= self.max_raw_duration]
        video2msgs = defaultdict(list)
        video_durations = {}
        formatted_data = []
        invalid_cnt = 0
        not_found_cnt = 0
        long_ann_cnt = 0
        long_video_cnt = 0
        total_annotations = 0
        two_fps_index = list(df.columns).index("2fps_video_path")
        for row in df.itertuples(False):
            video_root_dir = (
                self.gen_video_root if row.subset == "anomaly" else self.video_root
            )
            if row[two_fps_index] in self.corrupt_videos:
                continue
            video_path = join(video_root_dir, row[two_fps_index])

            ann_start = row.ann_start_timestamp
            ann_end = row.ann_end_timestamp
            ann_seconds = ann_end - ann_start
            video_durations[video_path] = row.video_duration
            if self.max_seconds > 0 and ann_seconds > self.max_seconds:
                long_ann_cnt += 1
                continue
            if self.fake_fps_candidates is not None:
                # randomly assign a fake fps from the candidates for this example
                fake_fps = random.choice(self.fake_fps_candidates)
                fake_timestamp_fps = fake_fps
                timestamp_step = 1 / fake_fps

            if row.count > 0:
                # divide by 0.5 assuming we use 2fps annotations by default
                start_time = (
                    math.floor(ann_start / 0.5)
                    * timestamp_step
                )
                end_time = (
                    math.floor(ann_end / 0.5)
                    * timestamp_step
                )
            else:
                # for zero count, use the entire video duration, and set ann times to 0
                start_time = 0.0
                end_time = min(row.video_duration, self.max_seconds) if self.max_seconds > 0 else row.video_duration
                ann_start = 0.0
                ann_end = 0.0
            ann_seconds = ann_end - ann_start
            if self.max_seconds > 0 and ann_seconds > self.max_seconds:
                long_ann_cnt += 1
                continue

            msg = {
                "subset": row.subset,
                "example_id": f"{row[two_fps_index]}_{row.query}",
                "label": row.query,
                "answer": str(row.count),
                "count": row.count,
                "unanswerable": row.unanswerable,
                "explanation": row.explanation,
            }
            if self.subset == "action/event":
                if random.random() < 0.5:
                    # use gpt-generated action questions half of the time
                    msg["question"] = row.question
            # randomly sample a clip that covers the annotated timestamps
            if self.max_seconds > 0:
                if row.video_duration <= self.max_seconds:
                    msg["clip_start_time"] = 0.0
                    msg["clip_end_time"] = row.video_duration
                elif self.load_clip_times_from_metadata:
                    if np.isnan(row.clip_start):
                        not_found_cnt += 1
                        continue
                    msg["clip_start_time"] = row.clip_start
                    msg["clip_end_time"] = row.clip_end
                else:
                    rand_start, rand_end = sample_random_clip(
                        video_duration=row.video_duration,
                        start_time=start_time,
                        end_time=end_time,  # set min for long videos with zero count annotation
                        min_seconds=timestamp_step,  # at least one timestamp step
                        max_seconds=self.max_seconds,
                        timestamp_step=timestamp_step,
                        seed=42,
                    )
                    msg["clip_start_time"] = rand_start
                    msg["clip_end_time"] = rand_end
                try:
                    assert msg['clip_start_time'] >= 0, msg['clip_start_time']
                    assert msg['clip_end_time'] <= row.video_duration, (msg['clip_end_time'], row.video_duration)
                    assert msg['clip_start_time'] < msg['clip_end_time'], (msg['clip_start_time'], msg['clip_end_time'])
                    assert msg['clip_end_time'] - msg['clip_start_time'] <= self.max_seconds, (msg['clip_end_time'], msg['clip_start_time'], self.max_seconds)
                    assert msg['clip_start_time'] <= ann_start, (msg['clip_start_time'], ann_start)
                    assert msg['clip_end_time'] >= ann_end, (msg['clip_end_time'], ann_end)
                except AssertionError:
                    invalid_cnt += 1
                    continue

            all_sorted_points = []
            all_timestamps = []
            for i, ts in enumerate(row.timestamps):
                points = row.points[i]
                # assuming we use 2fps annotations by default
                assert ts / 0.5 == int(
                    ts / 0.5
                ), f"Original timestamp {ts} not aligned to 0.5s intervals"

                if self.point_sort_by == "xy":
                    # sort by x first and then by y
                    sorted_points = sorted(points, key=lambda p: (p["x"], p["y"]))
                elif self.point_sort_by == "yx":
                    sorted_points = sorted(points, key=lambda p: (p["y"], p["x"]))
                else:
                    sorted_points = points
                all_sorted_points.append(sorted_points)
                if "clip_start_time" in msg:
                    ts = ts - msg["clip_start_time"]
                # align timestamps to the specified fps intervals
                ts = math.floor(ts / 0.5) * timestamp_step
                all_timestamps.append(ts)

            msg["points"] = all_sorted_points
            msg["timestamps"] = all_timestamps
            total_annotations += 1

            if self.oversample:
                n_points = sum(len(x) for x in all_sorted_points)
                if n_points <= 5:
                    oversample = 1
                elif n_points <= 25:
                    oversample = 2
                else:
                    oversample = 4
                for k in range(oversample):
                    video2msgs[(video_path, k)].append(msg)
            else:
                video2msgs[(video_path, 0)].append(msg)

        if self.multi_message_short_clips:
            # long videos are flat, short videos are multiply annotated
            n_multi_turn = 0
            for (video_path, _), msgs in video2msgs.items():
                duration = video_durations[video_path]
                if (self.max_seconds == -1 or duration <= self.max_seconds) and len(msgs) > 1:
                    if "clip_start_time" in msgs[0]:
                        start, end = msgs[0]["clip_start_time"], msgs[0]["clip_end_time"]
                        assert all(msg["clip_start_time"] == start and msg["clip_end_time"] == end for msg in msgs)
                        metadata = dict(clip_start_time=start, clip_end_time=end)
                    else:
                        assert all("clip_start_time" not in msg for msg in msgs)
                        metadata = {}

                    n_multi_turn += 1
                    formatted_data.append(dict(
                        message_list=msgs,
                        video=video_path,
                        metadata=metadata
                    ))
                else:
                    for msg in msgs:
                        formatted_data.append(self._build_example(video_path, msg, fake_timestamp_fps, self.max_seconds))
            logging.info(f"Have {n_multi_turn} multi-turn video pointing messages from {total_annotations} messages")

        elif self.flat or self.max_seconds > 0:
            for (video_path, _), msgs in video2msgs.items():
                for msg in msgs:
                    formatted_data.append(self._build_example(video_path, msg, fake_timestamp_fps, self.max_seconds))
        else:
            for (video_path, _), msgs in video2msgs.items():
                example = {
                    "video": video_path,
                    "message_list": msgs,
                }
                formatted_data.append(example)
        return formatted_data

    def _build_count_eval(self):
        """The count eval from `allenai/Molmo2-VideoCountEval`: our 533 examples without their
        points, clip ends cut to 1 decimal"""
        assert self.flat and self.capability == "count" and self.max_seconds == 63 and \
            self.load_clip_times_from_metadata and self.max_points >= 60, \
            f"{VIDEO_COUNT_EVAL_REPO} is only the count eval (vixmo_points_count_clip_63s)"
        df = datasets.load_dataset(VIDEO_COUNT_EVAL_REPO, split="val").to_pandas()
        paths = _video_point_paths(df["video_id"], df["video_source"], df["video_duration"])
        data = []
        for row, video_file in zip(df.itertuples(index=False), paths):
            subset = row.category.replace("action_or_event", "action/event")
            if (self.subset != "all" and subset != self.subset) or row.count < self.min_points:
                continue
            video_path = join(self.video_root, video_file)
            example_id = f"{video_file}_{row.label}"
            metadata = dict(subset=subset, count=row.count, video_path=video_path, example_id=example_id,
                            clip_start_time=row.clip_start, clip_end_time=row.clip_end)
            if self.fake_timestamp_fps is not None:
                metadata["fake_timestamp_fps"] = self.fake_timestamp_fps
            data.append(dict(
                subset=subset, example_id=example_id, label=row.label, answer=str(row.count),
                count=row.count, unanswerable=False, explanation="",
                question=f"How many \"{row.label}\" are there in the video?",
                clip_start_time=row.clip_start, clip_end_time=row.clip_end,
                video=video_path, metadata=metadata,
            ))
        return data


    def _get_style(self, rng):
        """The message's style, and whether to also add a box3d copy of the message"""
        box3d = bool(self.render_as_box3d) and rng.random() < self.render_as_box3d
        if box3d and not self.replicate:
            return "video_points_as_3d_det", False
        if len(self.mode) == 1:
            style = self.mode[0]
        else:
            style = rng.choice(self.mode)
        return f"video_{style}", box3d

    def format_example(self, example, rng, split: str):
        example = dict(example)
        if "message_list" in example and len(example["message_list"]) > 1:
            with_style = []
            copies = []
            for message in example.pop("message_list"):
                style, copy = self._get_style(rng)
                if style in ("video_point", "video_points_as_3d_det") and "question" in message:
                    # Don't use the "how many" question template for point only style
                    del message["question"]
                with_style.append(dict(message, style=style))
                if copy:
                    copies.append({k: v for k, v in message.items() if k != "question"})
                    copies[-1]["style"] = "video_points_as_3d_det"
            assert len(with_style) > 0
            if rng.random() < self.p_multi_turn:
                # Treat as a multi-turn conversation, not a list of messages
                if copies:
                    # a separate conversation, so its system prompt matches its style
                    example["message_list"] = [dict(multi_turn_messages=with_style),
                                               dict(multi_turn_messages=copies)]
                else:
                    example["multi_turn_messages"] = with_style
            else:
                example["message_list"] = with_style + copies
            return example
        else:
            style, copy = self._get_style(rng)
            if style in ("video_point", "video_points_as_3d_det") and "question" in example:
                del example["question"]
            example = set_example_style(example, style)
            if copy:
                example = add_style_copies(example, "video_points_as_3d_det")
            return example

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The annotations, and with `videos` check the videos (downloaded by hand) are there"""
        datasets.load_dataset_builder(VIDEO_POINT_REPO, "default").download_and_prepare(num_proc=n_procs)
        datasets.load_dataset_builder(VIDEO_COUNT_EVAL_REPO).download_and_prepare()
        if videos:
            for repo, name, split in [(VIDEO_POINT_REPO, "default", "train"), (VIDEO_COUNT_EVAL_REPO, None, "val")]:
                ds = datasets.load_dataset(repo, name, split=split)
                _video_point_paths(ds["video_id"], ds["video_source"], ds["video_duration"])


class VixMoGroupedPointingConfig(ListDatasetConfig):
    """Video pointing with one example per video, using a random clip that fits as many queries as possible."""
    video_root: ClassVar[str] = join(VIDEO_DATA_HOME, "youtube-cc") if VIDEO_DATA_HOME else None
    gen_video_root: ClassVar[str] = join(VIDEO_DATA_HOME, "defection_video") if VIDEO_DATA_HOME else None

    subset: str = "all"
    mode: Tuple[str, ...] = ("video_point", "video_point_count")
    max_points: int = 60
    max_duration: float = 31.5
    max_annotations: Optional[int] = None
    """Cap on annotations per example, applied after selection."""

    oversample: bool = False
    """Repeat a video group 2x/4x for annotations with >5/>25 points, as in `VixMoPointsConfig`."""

    p_multi_turn: float = 0.5
    """Chance a multi-annotation example is a multi-turn conversation instead of a message list."""

    flatten: bool = False
    """Emit one example per annotation instead of per video, for eval."""

    render_as_box3d: float = 0.0
    """Probability of rendering an annotation's points as fake 3D boxes (`video_points_as_3d_det`)"""

    replicate: bool = False
    """Add the fake-box rendering as a copy of the annotation instead of replacing it"""

    FPS: ClassVar[float] = 2.0
    """The videos are 2fps re-encodes, so times live on a 0.5s grid."""

    @property
    def name(self):
        name = f"vixmo_grouped_pointing_{self.max_duration}"
        return name + "_oversample" if self.oversample else name

    def get_default_evaluator(self, n_to_log=None):
        return PointCloseEval(thresh_factor=6, time_factor=1.0)

    @staticmethod
    def _oversample_factor(rec):
        n_points = sum(len(x) for x in rec["points"]) if rec["points"] is not None else 0
        if n_points <= 5:
            return 1
        elif n_points <= 25:
            return 2
        else:
            return 4

    def build_data(self, split: str):
        assert split == "train", f"{VIDEO_POINT_REPO} only has train"
        df = load_video_points()
        if self.subset != "all":
            df = df[df["subset"] == self.subset]
        df = df[~df["unsure"]]
        df = df[~np.isnan(df["video_duration"])]
        if self.max_points:
            df = df[df["count"] <= self.max_points]
        df = df[(~(df["unanswerable"] & (df["count"] != 0)))]
        df = df[[x not in VixMoPointsConfig.corrupt_videos for x in df["2fps_video_path"]]]

        # Annotations wider than the clip budget can never be kept whole
        cols = ["2fps_video_path", "subset", "video_duration", "timestamps", "points",
                "query", "count"]
        groups, n_wide = defaultdict(list), 0
        for rec in df[cols].to_dict("records"):
            span = self._span(rec["timestamps"])
            if span is not None and (span[1] - span[0]) > self.max_duration + 1e-9:
                n_wide += 1
                continue
            groups[rec["2fps_video_path"]].append(rec)
        out = list(groups.values())
        if self.flatten:
            return [[x] for group in out for x in group]
        logging.info(
            "%s/%s: %d annotations over %d videos (%d annotations wider than %.1fs dropped)",
            self.name, split, sum(len(g) for g in out), len(out), n_wide, self.max_duration)

        if self.oversample:
            # Copy k of a video holds the annotations whose factor exceeds k
            oversampled = []
            for group in out:
                factors = [self._oversample_factor(r) for r in group]
                for k in range(max(factors)):
                    oversampled.append([r for r, f in zip(group, factors) if f > k])
            logging.info("%s/%s: oversampled %d video groups to %d",
                         self.name, split, len(out), len(oversampled))
            out = oversampled
        return out


    @classmethod
    def _span(cls, timestamps):
        """`(first, last)` annotated time in seconds, or None if the annotation has no points.

        Zero-count annotations stay true over any sub-clip, so they ride along with any window.
        """
        if timestamps is None or len(timestamps) == 0:
            return None
        ts = np.floor(np.asarray(timestamps, dtype=np.float64) * cls.FPS) / cls.FPS
        return float(ts.min()), float(ts.max())

    def _select(self, spans, window, rng):
        """Indices of the largest subset of `spans` that fits inside one `window`-long clip.

        Trying each annotation start as the window's left edge is exhaustive; ties are broken at random.
        """
        best = []
        order = sorted(range(len(spans)), key=lambda i: spans[i][0])
        for i in order:
            lo = spans[i][0]
            hit = [j for j in order
                   if spans[j][0] >= lo - 1e-9 and spans[j][1] <= lo + window + 1e-9]
            if not best or len(hit) > len(best[0]):
                best = [hit]
            elif len(hit) == len(best[0]):
                best.append(hit)
        if not best:
            return []
        return best[rng.randint(len(best))] if len(best) > 1 else best[0]

    def format_example(self, group, rng, split: str):
        row0 = group[0]
        video_file = row0["2fps_video_path"]
        video_root_dir = self.gen_video_root if row0["subset"] == "anomaly" else self.video_root
        video_path = join(video_root_dir, video_file)
        duration = float(row0["video_duration"])
        window = min(self.max_duration, duration)

        spans = [self._span(r["timestamps"]) for r in group]
        constrained = [i for i, s in enumerate(spans) if s is not None]
        free = [i for i, s in enumerate(spans) if s is None]

        if constrained:
            picked = self._select([spans[i] for i in constrained], window, rng)
            keep = [constrained[i] for i in picked] + free
            lo = min(spans[i][0] for i in keep if spans[i] is not None)
            hi = max(spans[i][1] for i in keep if spans[i] is not None)
        else:
            keep, lo, hi = free, 0.0, 0.0

        # Use the whole budget, with a random start that still covers [lo, hi]
        min_start = max(0.0, hi - window)
        max_start = min(lo, duration - window)
        if max_start < min_start:
            min_start = max_start = max(0.0, min(lo, duration - window))
        steps = int(round((max_start - min_start) * self.FPS))
        start = min_start + (rng.randint(steps + 1) / self.FPS if steps > 0 else 0.0)
        start = max(0.0, min(start, duration - window))
        clip = (start, start + window)

        keep.sort(key=lambda i: (spans[i][0] if spans[i] is not None else -1.0))
        if self.max_annotations is not None:
            keep = keep[: self.max_annotations]

        message_list = []
        copies = []
        gt = []
        for i in keep:
            row = group[i]
            raw = row["timestamps"]
            ts = ((np.floor(np.asarray(raw, dtype=np.float64) * self.FPS) / self.FPS - clip[0])
                  if raw is not None and len(raw) else np.zeros([0]))
            points = list(row["points"])
            message = dict(
                label=row["query"], points=points, timestamps=ts,
                style=self.mode if isinstance(self.mode, str) else rng.choice(self.mode),
            )
            if self.render_as_box3d and rng.random() < self.render_as_box3d:
                if self.replicate:
                    copies.append(dict(message, style="video_points_as_3d_det"))
                else:
                    message["style"] = "video_points_as_3d_det"
            message_list.append(message)
            gt = [[t, p["x"], p["y"]] for t, fp in zip(ts, points) for p in fp]
        metadata = dict(
            clip_start_time=clip[0],
            clip_end_time=clip[1],
            video_path=video_path,
            example_id=video_file,
            subset=row0["subset"],
            n_annotations=len(message_list),
            n_dropped=len(group) - len(message_list),
        )
        if self.flatten:
            # metadata["timestamps"] would be overwritten by the video's frame times
            metadata["points"] = message_list[0]["points"]
            metadata["gt_normalized_point_array"] = np.array(gt) if gt else []

        example = dict(video=video_path, metadata=metadata)
        if not self.flatten and len(message_list) > 1 and rng.random() < self.p_multi_turn:
            if copies:
                # a separate conversation, so its system prompt matches its style
                example["message_list"] = [dict(multi_turn_messages=message_list),
                                           dict(multi_turn_messages=copies)]
            else:
                example["multi_turn_messages"] = message_list
        else:
            example["message_list"] = message_list + copies
        return example

    @classmethod
    def download(cls, n_procs=1, videos=True):
        VixMoPointsConfig.download(n_procs, videos)


class VixMoPointsEvalConfig(ListDatasetConfig):
    """Built from the public `allenai/Molmo2-VideoPointEval` release.

    Verified byte-to-byte identical to the original version that used the internal parquet file
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 2048
    HF_PATH: ClassVar[str] = "allenai/Molmo2-VideoPointEval"
    LOCAL: ClassVar[str] = join(VIDEO_DATA_HOME, "video_points/molmo2_video_point_eval_hf")
    video_root: ClassVar[str] = join(VIDEO_DATA_HOME, "youtube-cc")

    max_clip_duration: Optional[float] = None
    """Clip videos to this length, videos with annotations that span wider then this length are dropped"""

    as_3d_detection: bool = False
    """Ask the pointing question in the `3d_detection_from_jitter` format instead"""

    FPS: ClassVar[float] = 2.0
    """The videos are 2fps re-encodes, so a clip has to land on the 0.5s grid."""

    @classmethod
    def _video_index(cls):
        """`video_id -> path relative to VIDEO_DATA_HOME` by walking the 2fps re-encodes.

        The release gives only `video_id`, so the local file has to be recovered from disk. Only
        the `*-2fps` dirs are walked: the full-rate originals can never match (the lookup strips
        `_2fps`) and are far larger -- `youtube-cc-kw` alone is 568k files. Depth 2 catches
        `MammalNet/trimmed_video-2fps`, which sits behind a symlink `os.walk` would not follow.
        """
        cc = join(VIDEO_DATA_HOME, "youtube-cc")
        roots = sorted(glob.glob(join(cc, "*-2fps")) + glob.glob(join(cc, "*", "*-2fps")))
        index = {}
        for root in roots:
            for dirpath, _, files in os.walk(root):
                for fn in files:
                    stem, ext = os.path.splitext(fn)
                    if ext.lower() not in (".mp4", ".mkv", ".webm"):
                        continue
                    vid = stem[:-5] if stem.endswith("_2fps") else stem
                    index.setdefault(vid, os.path.relpath(join(dirpath, fn), VIDEO_DATA_HOME))
        logging.info("indexed %d videos under %s", len(index), roots)
        return index

    @classmethod
    def download(cls, n_procs=None):
        """Fetch the HF annotations and resolve each row's local video, storing both."""
        ds = datasets.load_dataset(cls.HF_PATH, split="val")
        index = cls._video_index()
        paths = [index.get(v) for v in ds["video_id"]]
        missing = sum(p is None for p in paths)
        if missing:
            logging.warning("%d/%d rows have no local video file", missing, len(paths))
        ds = ds.add_column("video_path", [p or "" for p in paths])
        ds.save_to_disk(cls.LOCAL)
        logging.info("saved %d rows to %s (%d resolved)", len(ds), cls.LOCAL, len(paths) - missing)

    @property
    def name(self):
        name = "vixmo_points_box3d_eval" if self.as_3d_detection else "vixmo_points_point_eval"
        if self.max_clip_duration:
            name += f"_{self.max_clip_duration}"
        return name

    def get_default_evaluator(self, n_to_log=None):
        if self.as_3d_detection:
            from olmo.eval.vixmo_box3d_evaluator import VixMoBox3DProjectedEval
            return VixMoBox3DProjectedEval()
        return VixMoPointEval(n_to_log=n_to_log)

    def build_data(self, split: str):
        rng = make_random_generator(5123432)
        assert split in ["val"], f"Invalid split: {split}"
        if not exists(self.LOCAL):
            raise FileNotFoundError(
                f"{self.LOCAL} not found; run {type(self).__name__}.download()")
        formatted_data = []
        n_too_long = 0
        for row in datasets.load_from_disk(self.LOCAL, keep_in_memory=False):
            height, width = int(row["height"]), int(row["width"])
            video_duration = float(row["video_duration"])

            # Snap to the 2fps grid the videos are encoded on and work in frames, so the clip and
            # the budget share units -- `max_clip_duration` is seconds, timestamps are seconds.
            ts_frames = np.floor(
                np.asarray(row["two_fps_timestamps"], dtype=np.float64) * self.FPS).astype(np.int64)
            clip = None
            if (self.max_clip_duration is not None and len(ts_frames)
                    and video_duration > self.max_clip_duration):
                budget = int(round(self.max_clip_duration * self.FPS))
                first, last = int(ts_frames.min()), int(ts_frames.max())
                if last - first > budget:
                    # No window of the allowed length holds every annotated point, and dropping
                    # some would make the count answer wrong, so the example is unusable.
                    n_too_long += 1
                    continue
                total = int(np.floor(video_duration * self.FPS))
                # Use the whole budget and jitter where it sits, keeping [first, last] covered.
                min_start = max(0, last - budget)
                max_start = min(first, total - budget)
                start = (min_start if max_start <= min_start
                         else int(rng.randint(min_start, max_start + 1)))
                end = min(start + budget, total)
                assert start <= first and end >= last, (start, end, first, last)
                clip = (start / self.FPS, end / self.FPS)
                ts_frames = ts_frames - start
                video_duration = (end - start) / self.FPS
            timestamps = ts_frames / self.FPS

            gt_abs_triplets = []
            gt_abs_masks = []
            for i, masks in enumerate(row["masks"]):
                gt_point = row["points"][i]
                gt_t = timestamps[i]
                gt_abs_triplets.append((gt_t, gt_point["x"], gt_point["y"]))
                time2mask = {}
                for mask in masks:
                    mask_t = mask["frame_id"] / self.FPS
                    if clip is not None:
                        # `is_point_in_tublet` looks the predicted time up in this dict directly,
                        # and the model only ever sees clip-relative times, so the keys have to
                        # move with them or every clipped example scores zero. The offset is a
                        # whole number of 0.5s steps, so the subtraction is exact.
                        if not (clip[0] <= mask_t <= clip[1]):
                            continue
                        mask_t = mask_t - clip[0]
                    rle = mask["rle"]
                    counts = rle["counts"]
                    time2mask[mask_t] = mask_utils.decode({
                        "size": [int(v) for v in rle["size"]],
                        "counts": counts.encode() if isinstance(counts, str) else counts})
                gt_abs_masks.append(time2mask)
            # normalizing points and adding to metadata for visualization
            norm_points = [[{"x": round(p["x"] / width * 100, 1), "y": round(p["y"] / height * 100, 1)}] for p in row["points"]]
            metadata = {
                "gt_abs_triplets": gt_abs_triplets,
                "gt_abs_masks": gt_abs_masks,
                "video_duration": video_duration,
                "video_height": height,
                "video_width": width,
                "category": row["category"],
            }
            if clip is not None:
                # Read by `DataFormatter` (data_formatter.py:2075) to actually clip the video --
                # without these the timestamps would be rebased against an unclipped video.
                metadata["clip_start_time"] = clip[0]
                metadata["clip_end_time"] = clip[1]
            msg = {
                "video": (join(VIDEO_DATA_HOME, row["video_path"]) if row.get("video_path")
                          else join(self.video_root, f'{row["video_id"]}_2fps.mp4')),
                "label": row["label"],
                "question": f'How many "{row["label"]}" are there in the video?',
                "style": ("3d_detection_from_jitter" if self.as_3d_detection
                          else "video_point"),
                "timestamps": timestamps,
                "points": norm_points,
                "metadata": metadata,
            }
            formatted_data.append(msg)
        if n_too_long:
            logging.info("%s: dropped %d/%d examples whose annotations span more than %.1fs",
                         self.name, n_too_long, n_too_long + len(formatted_data),
                         self.max_clip_duration)
        return formatted_data
