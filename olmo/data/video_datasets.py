import ast
import dataclasses
import json
import logging
import math
import os
import random
import re
import requests
import shutil
import subprocess
import tarfile
import unicodedata
from collections import Counter, defaultdict
from os.path import join, dirname, basename, relpath, exists
from pathlib import Path
from typing import List, ClassVar, Dict, Tuple
from typing import Optional

import datasets
import numpy as np
import pandas as pd
from datasets import Dataset as HfDataset
from tqdm import tqdm

from olmo import tokenizer
from olmo.data.dataset import VIDEO_DATA_HOME, PUBLIC_VIDEO_BASE_URL, Dataset, ListDatasetConfig, \
    BaseDatasetConfig
from olmo.data.vixmo_datasets import sample_random_clip
from olmo.eval.molmo_prediction_evaluators import VqaEval, QVHighlightsEval, TempCompassEval, \
    TomatoEval, VideoMMEEval, MLVUGenEval, LVBenchEval, LongVideoBenchEval, \
    VSIBenchEval, \
    VixMoPointCountEval
from olmo.io import (
    read_file,
    is_url,
    file_exists,
    glob as olmo_glob,
    list_directory, write_file, read_json
)
from olmo.torch_util import get_global_rank
from olmo.util import flatten_lists, resource_path, split_into_groups, set_example_style, \
    add_style_copies
log = logging.getLogger(__name__)


def create_video_from_frames(frames_dir, start_frame, end_frame, fps=3, pad_frames=True):
    """
    Creates a video file from a sequence of frames in a directory.

    Args:
        frames_dir (str): Directory containing the frames
        start_frame (int): Starting frame number
        end_frame (int): Ending frame number
        fps (int): Frames per second for the output video
        pad_frames (bool): Whether to pad frames to make them divisible by 16

    Returns:
        str: Path to the created video file
    """

    # Generate output path
    output_path = os.path.join(frames_dir, f"video_{start_frame:05d}_{end_frame:05d}.mp4")

    if file_exists(output_path):
        return output_path

    #  FIXME we should switch this to use torchcodec
    import imageio.v3 as iio
    # Get list of frame files within the range
    frame_files = []
    for i in range(start_frame, end_frame + 1):
        frame_path = os.path.join(frames_dir, f"{i:05d}.jpg")  # Using 5-digit frame numbers
        if file_exists(frame_path):
            frame_files.append(frame_path)

    if not frame_files:
        raise ValueError(f"No frames found in range {start_frame} to {end_frame} in {frames_dir}")
    
    # Read and pad frames
    frames = []
    for f in frame_files:
        frame = iio.imread(f)
        h, w = frame.shape[:2]
        if pad_frames:
            # Calculate padded dimensions (divisible by 16)
            new_h = ((h + 15) // 16) * 16
            new_w = ((w + 15) // 16) * 16
            
            if h != new_h or w != new_w:
                # Pad with black pixels
                if len(frame.shape) == 3:
                    padded = np.zeros((new_h, new_w, frame.shape[2]), dtype=frame.dtype)
                else:
                    padded = np.zeros((new_h, new_w), dtype=frame.dtype)
                padded[:h, :w] = frame
                frame = padded 

        frames.append(frame)

    # Read frames and write video
    # frames = [iio.imread(f) for f in frame_files]
    iio.imwrite(output_path, frames, fps=fps, codec='libx264')

    return output_path


def save_bounded_video(video_path, start_time, end_time, task_type="default",
                       output_folder=None, clip_tag="bounded_decimal_2",
                       use_video_file_clip=False):
    """
    Creates a new video file containing only the segment between start_time and end_time.

    Args:
        video_path (str): Path to the original video file or frames directory
        start_time (float): Start time in seconds
        end_time (float): End time in seconds
        task_type (str): Type of task, determines handling of frames vs video
        output_folder (str): Path to the output folder, if None, output folder will be created
        clip_tag (str): Tag for the new video file, if None, no tag will be added to the new video file

    Returns:
        str: Path to the new bounded video file
    """
    if task_type == "Episodic Reasoning":
        # For frame-based videos, convert frame numbers from time
        fps = 3  # As specified in the frames directory name
        start_frame = int(start_time * fps) + 1  # +1 because frames start at 1
        end_frame = int(end_time * fps)
        return create_video_from_frames(video_path, start_frame, end_frame, fps)

    # Original video handling code
    base_path, ext = os.path.splitext(video_path)

    # round start_time and end_time to 2 decimal places
    start_time = round(start_time, 2)
    end_time = round(end_time, 2)

    clip_id = f"{start_time}_{end_time}{ext}"
    if clip_tag:
        clip_id = f"{clip_tag}_{clip_id}"

    if output_folder is None:
        output_path = f"{base_path}_{clip_id}"
    else:
        file_name_no_ext = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(output_folder, f"{file_name_no_ext}_{clip_id}")

    if file_exists(output_path):
        return output_path

    #  FIXME we should switch this to use torchcodec
    import imageio.v3 as iio
    metadata = iio.immeta(video_path)
    duration = metadata['duration']

    if use_video_file_clip:
        from moviepy import VideoFileClip
        video = VideoFileClip(video_path)
        clip = video.subclipped(start_time, min(end_time, duration))
        clip.write_videofile(output_path, codec='libx264')
        video.close()
        clip.close()
    else:
        import ffmpeg
        input_file = ffmpeg.input(video_path).trim(start=start_time, end=end_time).setpts('PTS-STARTPTS')
        output_file = ffmpeg.output(input_file, output_path)
        ffmpeg.run(output_file)

    return output_path


def hf_snapshot(repo: str, local_dir: str, n_procs=1, allow_patterns=None):
    """Download (part of) a HF dataset repo into `local_dir`"""
    from huggingface_hub import snapshot_download
    snapshot_download(repo, repo_type="dataset", local_dir=local_dir, allow_patterns=allow_patterns,
                      max_workers=n_procs)


def extract_zips(folder: str):
    """Extract every zip in `folder` there, then delete it"""
    import zipfile
    for name in sorted(os.listdir(folder)):
        if name.endswith(".zip"):
            log.info(f"Extracting {join(folder, name)}")
            with zipfile.ZipFile(join(folder, name)) as z:
                z.extractall(folder)
            os.remove(join(folder, name))


def require_files(paths: List[str], instructions: str):
    """Raise with `instructions` if any of `paths` (files that must be downloaded by hand) is missing"""
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        shown = "\n".join(f"  {p}" for p in missing[:10]) + (f"\n  ... ({len(missing)} in all)" if len(missing) > 10 else "")
        raise FileNotFoundError(f"Missing files that must be downloaded by hand:\n{shown}\n{instructions}")


class NeXTQAConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 12
    data_path: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "NeXTQA")
    task: str = "multiple-choice"
    flat: bool = False
    max_per_video: Optional[int] = None

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The test split (questions and videos) from lmms-lab/NExTQA and the train/val annotations
        from the authors' GitHub; train/val's videos (`NExTVideo-all-videos/`) must be downloaded by
        hand, see https://github.com/doc-doc/NExT-QA"""
        from olmo.data.download_urls import fetch
        for name in ["train.csv", "val.csv", "map_vid_vidorID.json"]:
            fetch(f"https://raw.githubusercontent.com/doc-doc/NExT-QA/main/dataset/nextqa/{name}", cls.data_path, name)
        if not videos:
            hf_snapshot("lmms-lab/NExTQA", cls.data_path, n_procs, ["MC/*"])
        elif not exists(join(cls.data_path, "NExTVideo")):
            hf_snapshot("lmms-lab/NExTQA", cls.data_path, n_procs, ["MC/*", "videos.zip"])
            extract_zips(cls.data_path)

    @property
    def name(self):
        return "nextqa_mc"

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VqaEval("nextqa_mc", n_to_log=n_to_log)


    def mc_qoa_template(self, data):
        options = [data[f'a{idx}'].strip() for idx in range(5)]
        option_text = "\n".join(
            f"{chr(ord('A') + idx)}. {options[idx]}" for idx in range(5)
        )
        answer = f"{chr(ord('A') + int(data['answer']))}"
        question = "\n".join(
            [
                data["question"].strip(),
                option_text,
                "Answer with the option's letter from the given choices directly.",
            ]
        )
        return question, options, answer

    def build_data(self, split: str):
        # implement MC task for now
        if self.task == "multiple-choice":
            assert split in ["train", "val", "test"]
        else:
            raise NotImplementedError(f"Task {self.task} not implemented")

        task = self.task
        data_list = []
        if task == "multiple-choice" and split == "test":
            # df = pd.read_parquet(os.path.join(self.data_path, "MC", "test-00000-of-00001.parquet"))
            # bytes_io = BytesIO(read_file(os.path.join(self.data_path, "MC", "test-00000-of-00001.parquet"), "rb"))
            # df = pd.read_parquet(bytes_io)
            df_path = join(self.data_path, "MC", "test-00000-of-00001.parquet")
            df = pd.read_parquet(resource_path(dirname(df_path), basename(df_path)))

            for idx, row in df.iterrows():
                video_path = os.path.join(self.data_path, "NExTVideo", f"{row['video']}.mp4")
                question, options, answer = self.mc_qoa_template(row)

                example_id = f"{row['video']}_{idx}_type_{row['type']}"

                example = {
                    "question": question,
                    "answer": answer,
                    "video": video_path,
                    "style": "video_eval_multiple_choice",
                    "metadata": dict(
                        example_id=example_id,
                        question_id=str(idx),
                        question_type=row["type"],
                        video_id=row["video"],
                        options=options,

                        video_url=PUBLIC_VIDEO_BASE_URL + video_path[len(VIDEO_DATA_HOME):],
                    )
                }
                data_list.append(example)

        elif task == "multiple-choice" and split in {"train", "val"}:
            df_path = join(self.data_path, f"{split}.csv")
            id_map_path = join(self.data_path, "map_vid_vidorID.json")

            df = pd.read_csv(resource_path(dirname(df_path), basename(df_path)))
            id_map = json.load(open(resource_path(dirname(id_map_path), basename(id_map_path))))
            df["video_path"] = df["video"].apply(lambda x: join(self.data_path, "NExTVideo-all-videos", id_map[str(x)] + ".mp4"))

            video2msgs = {}
            for row in df.itertuples(False):
                video_path = row.video_path
                video2msgs[video_path] = video2msgs.get(video_path, [])
                msg = dict(
                    question=row.question,
                    options=[row.a0, row.a1, row.a2, row.a3, row.a4],
                    answer_idx=row.answer,
                    style="video_multiple_choice",
                )
                video2msgs[video_path].append(msg)

                if self.flat:
                    formatted_ex = {
                        "video": video_path,
                        "message_list": [msg]
                    }
                    data_list.append(formatted_ex)

            if not self.flat:
                for video, msgs in video2msgs.items():
                    if len(msgs) == 0: continue
                    if self.max_per_video:
                        for msg in split_into_groups(msgs, self.max_per_video):
                            formatted_ex = {
                                "video": video,
                                "message_list": msg
                            }
                            data_list.append(formatted_ex)
                    else:
                        formatted_ex = {
                            "video": video,
                            "message_list": msgs,
                        }
                        data_list.append(formatted_ex)
        else:
            raise NotImplementedError(f"Task {task} not implemented")

        return data_list

    def format_example(self, example, rng, split: str):
        return example


def time_to_seconds(time_str: str) -> float:
    h, m, s = time_str.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


class LVBenchConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 12
    data_path: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "LVBench")

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """Annotations from zai-org/LVBench; its YouTube videos must be downloaded by hand"""
        from huggingface_hub import hf_hub_download
        hf_hub_download("zai-org/LVBench", "video_info.meta.jsonl", repo_type="dataset", local_dir=cls.data_path)
        if videos:
            with open(join(cls.data_path, "video_info.meta.jsonl")) as f:
                keys = [json.loads(line)["key"] for line in f if line.strip()]
            require_files([join(cls.data_path, k + ".mp4") for k in keys],
                          f"Download them as <key>.mp4 into {cls.data_path}, following "
                          f"https://huggingface.co/datasets/zai-org/LVBench")

    @property
    def name(self):
        return "lvbench"

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return LVBenchEval(n_to_log=n_to_log)


    @staticmethod
    def parse_mcq_lines(text: str):
        """
        Assumes:
          - line 1 = question
          - lines 2..n = options (one per line)
        Accepts options like "(A) foo", "A) foo", "A. foo", or just "foo".
        Returns: (question, [(label, option_text), ...])
        """
        lines = [ln.strip() for ln in text.replace("\r\n", "\n").split("\n") if ln.strip()]
        if not lines:
            return "", []

        question = lines[0]
        raw_options = lines[1:]

        options = []
        for i, opt in enumerate(raw_options):
            # Try to pull a leading label; otherwise fall back to 1-based index
            # Patterns: (A) foo | A) foo | A. foo
            label = None
            if len(opt) >= 3:
                if opt[0] == "(" and ")" in opt[:4]:
                    label = opt[1:opt.index(")")]
                    opt = opt[opt.index(")") + 1:].strip()
                elif opt[1:3] in (") ", ").") and opt[0].isalnum():
                    label = opt[0]
                    opt = opt[3:].strip()
                elif len(opt) > 2 and opt[1] == "." and opt[0].isalnum():
                    label = opt[0]
                    opt = opt[2:].strip()

            if label is None:
                label = str(i + 1)  # fallback label

            options.append((label, opt))

        return question, options

    def qa_template(self, data):
        question, options = self.parse_mcq_lines(data['question'])
        options = "\n".join(f"{idx}. {c}" for idx, c in options)
        answer = f"{data['answer']}."
        question = "\n".join(
            [
                question,
                options,
                "Please respond with only the letter of the correct answer.",
            ]
        )
        return question, answer

    def build_data(self, split: str):
        data = []

        with open(join(self.data_path, "video_info.meta.jsonl"), "r") as f:
            video_info = [json.loads(line) for line in f.readlines()]

        for info in video_info:
            for qa in info["qa"]:
                question, answer = self.qa_template(qa)
                data.append(dict(
                    video=join(self.data_path, info["key"] + ".mp4"),
                    question=question,
                    metadata=dict(
                        answer=answer,
                        type=info["type"],
                        uid=qa["uid"],
                        qtype=qa["question_type"],
                        time_reference=qa["time_reference"],
                        video_url=PUBLIC_VIDEO_BASE_URL + join("LVBench", info["key"] + ".mp4")
                    ),
                    style="video_eval_multiple_choice",
                ))

        return data

    def format_example(self, example, rng, split: str):
        return example


class LongVideoBenchConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 12
    data_path: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "LongVideoBench")
    duration_groups: ClassVar[List[str]] = ["15", "60", "600", "3600"]
    allow_subtitle: bool = True
    duration_group: str = "all"
    with_subtitle: bool = False

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """From longvideobench/LongVideoBench, a gated repo: accept its terms on the Hub first"""
        if not videos:
            hf_snapshot("longvideobench/LongVideoBench", cls.data_path, n_procs, ["*.json"])
            return
        if not exists(join(cls.data_path, "videos")):
            hf_snapshot("longvideobench/LongVideoBench", cls.data_path, n_procs)
            subprocess.run("cat videos.tar.part.* | tar -xf - && rm videos.tar.part.*", shell=True, check=True,
                           cwd=cls.data_path)
            subprocess.run("tar -xf subtitles.tar && rm subtitles.tar", shell=True, check=True, cwd=cls.data_path)

    @property
    def name(self):
        if self.with_subtitle:
            return "long_video_bench_w_subtitle"
        else:
            return "long_video_bench_no_subtitle"

    def get_default_evaluator(self, n_to_log=None):
        return LongVideoBenchEval(n_to_log=n_to_log)

    def qa_template(self, qa_data):
        option_text = "\n".join(f"{chr(ord('A') + idx)}. {opt}" for idx, opt in enumerate(qa_data['candidates']))
        answer = f"{chr(ord('A') + qa_data['correct_choice'])}" if "correct_choice" in qa_data else None
        question = "\n".join(
            [
                qa_data["question"],
                option_text,
                "Answer with the option's letter from the given choices directly.",
            ]
        )
        return question, answer

    def build_data(self, split: str):
        assert split in ["validation", "test"]
        assert self.duration_group in (self.duration_groups + ["all"])
        if self.with_subtitle:
            assert self.allow_subtitle is True, "with_subtitle at True, want to include subtitle questions"


        if split == "validation":
            json_data = json.loads(read_file(os.path.join(self.data_path, "lvb_val.json")))
        else:
            json_data = json.loads(read_file(os.path.join(self.data_path, "lvb_test_wo_gt.json")))

        data = []
        for row_idx, qa_data in enumerate(json_data):
            question, answer = self.qa_template(qa_data)
            if not self.allow_subtitle and "subtitle" in question:
                continue
            if self.duration_group != "all" and qa_data["duration_group"] != self.duration_group:
                continue

            video_path = os.path.join(self.data_path, "videos", qa_data["video_path"])
            example = {
                "question": question,
                "answer": answer,
                "video": video_path,
                "metadata": dict(
                    question_id=qa_data["id"],
                    video_id=qa_data["video_id"],
                    level=qa_data["level"],
                    options=qa_data["candidates"],
                    question_category=qa_data["question_category"],
                    duration_group=qa_data["duration_group"],
                    video_url=PUBLIC_VIDEO_BASE_URL + video_path[len(VIDEO_DATA_HOME):],
                )
            }
            if split == "validation":
                example_id = f"{qa_data['video_id']}_{qa_data['id']}_{row_idx}"
                example['metadata']['example_id'] = example_id

            if self.with_subtitle:
                subtitle = json.loads(read_file(os.path.join(self.data_path, "subtitles", qa_data["subtitle_path"])))
                subtitle_dict = {}
                starting_timestamp_for_subtitles = qa_data['starting_timestamp_for_subtitles']
                ending_timestamp_for_subtitles = starting_timestamp_for_subtitles + qa_data['duration']
                for entry in subtitle:
                    if "timestamp" in entry:
                        sub_start, sub_end = entry["timestamp"]
                        if not isinstance(sub_end, float):
                            sub_end = qa_data['duration']
                        text = entry["text"]
                    else:
                        sub_start, sub_end = float(time_to_seconds(entry['start'])), float(time_to_seconds(entry['end']))
                        text = entry["line"]

                    if sub_end < starting_timestamp_for_subtitles or sub_start > ending_timestamp_for_subtitles:
                        continue
                    sub_start -= starting_timestamp_for_subtitles
                    sub_end -= starting_timestamp_for_subtitles
                    if sub_start < 0:
                        sub_start = 0.0
                    subtitle_dict[(sub_start, sub_end)] = text
                example['subtitle'] = subtitle_dict
            data.append(example)
        return data

    def format_example(self, example, rng, split: str):
        style = "video_eval_multiple_choice_w_subtitle" if self.with_subtitle else "video_eval_multiple_choice"
        return dict(**example, style=style)


class MLVUConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 192
    data_path: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "MVLU", "MLVU")
    test_data_path: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "MLVU_Test")
    val_mc_tasks: ClassVar[List[str]] = [
        "plotQA",
        "needle",
        "ego",
        "count",
        "order",
        "anomaly_reco",
        "topic_reasoning"
    ]
    vak_gen_tasks: ClassVar[List[str]] = ["sub_scene", "summary"]
    task: str

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """From MLVU/MVLU (dev) and MLVU/MLVU_Test, gated repos: accept their terms on the Hub first"""
        home = dirname(cls.data_path)
        if not videos:
            hf_snapshot("MLVU/MVLU", home, n_procs, ["MLVU/json/*"])
            hf_snapshot("MLVU/MLVU_Test", cls.test_data_path, n_procs, ["test-ground-truth/*"])
            return
        if not exists(join(cls.data_path, "video")):
            hf_snapshot("MLVU/MVLU", home, n_procs)
        if not exists(join(cls.test_data_path, "video")):
            hf_snapshot("MLVU/MLVU_Test", cls.test_data_path, n_procs)
            parts = join(cls.test_data_path, "MLVU_Test")
            subprocess.run(f"cat {parts}/test_video.tar.gz.part-* | tar -xzf - && rm {parts}/test_video.tar.gz.part-*",
                           shell=True, check=True, cwd=cls.test_data_path)

    @property
    def name(self):
        return "mlvu_mc_test"
    use_resize: bool = False

    def get_default_evaluator(self, n_to_log=None):
        if self.task == "multiple-choice":
            return VqaEval("em_start", n_to_log=n_to_log)
        else:
            return MLVUGenEval(n_to_log)

    def mc_qa_template(self, data):
        """lmms-eval uses the MVBench's template, but llava-video uses the different one, so just follow the PerceptionTest's template"""
        option_text = "\n".join(f"{chr(ord('A') + idx)}. {opt}" for idx, opt in enumerate(data['candidates']))
        answer_idx = data['candidates'].index(data['answer'])
        answer = f"{chr(ord('A') + answer_idx)}"
        question = "\n".join(
            [
                data["question"],
                option_text,
                "Answer with the option's letter from the given choices directly.",
            ]
        )
        return question, answer
        """
        option_text = "\n".join(f"({chr(ord('A') + idx)}) {opt}" for idx, opt in enumerate(data['candidates']))
        answer_idx = data['candidates'].index(data['answer'])
        answer = f"{chr(ord('A') + answer_idx)}"
        question = "\n".join([data["question"], option_text, "Only give the best option.", "Best option: ("])
        return question, answer
        """

    def build_data(self, split: str):
        assert split in ["validation", "test"]
        assert self.task in ["multiple-choice", "generation"]
        task = self.task
        data = []
        if split == "test":
            assert self.task in "multiple-choice"
            gt_video_path = os.path.join(self.test_data_path, "video")
            gt_path = os.path.join(self.test_data_path, "test-ground-truth", "test_mcq_gt.json")
            gt_data = json.load(open(gt_path, "r"))

            data = []
            for qa_data in gt_data:
                video_path = os.path.join(gt_video_path, qa_data['video'])
                question, answer = self.mc_qa_template(qa_data)
                example = {
                    "question": question,
                    "answer": answer,
                    "video": video_path,
                    "style": "video_eval_multiple_choice",
                    "metadata": dict(
                        question_id=str(qa_data['question_id']),
                        video_id=qa_data['video'],
                        video_url=PUBLIC_VIDEO_BASE_URL + video_path[len(VIDEO_DATA_HOME):],
                        duration=qa_data['duration'],
                    )
                }
                data.append(example)

        elif task == "multiple-choice":
            question_id = 0
            for idx, task_type in enumerate(self.val_mc_tasks, 1):
                name = f"{idx}_{task_type}"
                json_data = json.loads(read_file(os.path.join(self.data_path, "json", f"{name}.json")))
                for qa_data in json_data:
                    small_video_path = os.path.join(self.data_path, "video_resized", name, f"{qa_data['video']}")
                    if self.use_resize and os.path.exists(small_video_path):
                        video_path = small_video_path
                    else:
                        video_path = os.path.join(self.data_path, "video", name, f"{qa_data['video']}")
                    question, answer = self.mc_qa_template(qa_data)
                    example = {
                        "question": question,
                        "answer": answer,
                        "video": video_path,
                        "style": "video_eval_multiple_choice",
                        "metadata": dict(
                            question_id=str(question_id),
                            video_id=qa_data['video'],
                            task_type=task_type,
                            video_url=PUBLIC_VIDEO_BASE_URL + video_path[len(VIDEO_DATA_HOME):],
                            duration=qa_data['duration'],
                        )
                    }
                    data.append(example)
                    question_id += 1
        else:
            question_id = 0
            for idx, task_type in enumerate(self.vak_gen_tasks, 1):
                name = f"{len(self.val_mc_tasks) + idx}_{task_type}"
                json_data = json.loads(read_file(os.path.join(self.data_path, "json", f"{name}.json")))
                for qa_data in json_data:
                    video_path = os.path.join(self.data_path, "video", name, f"{qa_data['video']}")
                    example = {
                        "question": qa_data['question'],
                        "answer": qa_data['answer'],
                        "video": video_path,
                        "style": "demo",
                        "metadata": dict(
                            question_id=str(question_id),
                            question=qa_data['question'],
                            answer=qa_data['answer'],
                            video_id=qa_data['video'],
                            task_type=task_type,
                            video_url=PUBLIC_VIDEO_BASE_URL + video_path[len(VIDEO_DATA_HOME):],
                            duration=qa_data['duration'],
                        )
                    }
                    if "scoring_points" in qa_data:
                        example["metadata"]["scoring_points"] = qa_data["scoring_points"]
                    data.append(example)
                    question_id += 1
        data.sort(key=lambda x: x["metadata"]["duration"])
        # # Manually filter outlier that is >32K seconds
        # data = [x for x in data if x["metadata"]["duration"] < 8500]
        return data

    def format_example(self, example, rng, split: str):
        return example


class PerceptionTestConfig(ListDatasetConfig):
    """PerceptionTest Multiple-Choice Video QA task"""
    DEFAULT_MAX_TOKENS: ClassVar[int] = 12
    data_path: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "PerceptionTest_Val")
    flat: bool = False
    max_per_video: Optional[int] = None
    # data_path = os.path.join(VIDEO_DATA_HOME, "PerceptionTest")

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The validation split from lmms-lab/PerceptionTest_Val; the test and train splits must be
        downloaded by hand from https://github.com/google-deepmind/perception_test (see `build_data`
        for where their files go)"""
        if not videos:
            hf_snapshot("lmms-lab/PerceptionTest_Val", cls.data_path, n_procs, ["mc_question_val/*"])
        elif not exists(join(cls.data_path, "videos")):
            hf_snapshot("lmms-lab/PerceptionTest_Val", cls.data_path, n_procs, ["mc_question_val/*", "videos_*.zip"])
            extract_zips(cls.data_path)

    @property
    def name(self):
        return "perception_test"

    def get_default_evaluator(self, n_to_log=None):
        return VqaEval("perception_test_mc", n_to_log)


    def qa_template(self, question, options, answer_id):
        prefixes = "abcdefg".upper()
        option_text = "\n".join(
            f"{prefix}. {opt}" for prefix, opt in zip(prefixes, options)
        )
        question = "\n".join(
            [
                question,
                option_text,
                "Answer with the option's letter from the given choices directly.",
            ]
        )
        if answer_id is not None:
            answer = prefixes[answer_id]
        else:
            answer = None
        return question, answer

    def build_data(self, split: str):
        assert split in ["train", "validation", "test"]
        data_list = []
        if split == "validation":
            parquet_path = os.path.join(self.data_path, "mc_question_val", "validation-00000-of-00001.parquet")
            df = pd.read_parquet(resource_path(parquet_path))

            for idx, row in df.iterrows():
                video_path = os.path.join(self.data_path, "videos", row["video_name"] + ".mp4")
                question, answer = self.qa_template(row["question"], row["options"], int(row["answer_id"]))
                example = {
                    "question": question,
                    "answer": answer,
                    "video": video_path,
                    "metadata": dict(
                        question_id=row["question_id"],
                        video_id=row["video_name"],
                        answer_idx=int(row["answer_id"]),
                        area=row["area"],
                        reasoning=row["reasoning"],
                        video_url=PUBLIC_VIDEO_BASE_URL + video_path[len(VIDEO_DATA_HOME):],
                    )
                }
                data_list.append(example)

        elif split == "test":
            parquet_path = os.path.join(self.data_path, "Test/mc_question", "test-00000-of-00001.parquet")
            df = pd.read_parquet(resource_path(parquet_path))
            for idx, row in df.iterrows():
                video_path = os.path.join(self.data_path, "Test/videos", row["video_name"] + ".mp4")
                question, _ = self.qa_template(row["question"], row["options"], None)
                example = {
                    "question": question,
                    "video": video_path,
                    "metadata": dict(
                        question_id=row["question_id"],
                        video_id=row["video_name"],
                    )
                }
                data_list.append(example)

        elif split == "train":
            json_path = os.path.join(self.data_path, "all_train.json")
            train_anns = json.load(open(resource_path(dirname(json_path), basename(json_path))))

            video2msgs = {}
            for video_id, ann in train_anns.items():
                video_path = os.path.join(self.data_path, "train_videos", video_id + ".mp4")
                for qa_data in ann["mc_question"]:
                    if video_path not in video2msgs:
                        video2msgs[video_path] = []
                    msg = dict(
                        question=qa_data['question'],
                        options=qa_data["options"],
                        answer_idx=qa_data["answer_id"],
                        style="video_multiple_choice",
                    )
                    if self.flat:
                        formatted_ex = {
                            "video": video_path,
                            "message_list": [msg]
                        }
                        data_list.append(formatted_ex)
                    video2msgs[video_path].append(msg)

            if not self.flat:
                for video, msgs in video2msgs.items():
                    if len(msgs) == 0: continue
                    if self.max_per_video:
                        for msg in split_into_groups(msgs, self.max_per_video):
                            formatted_ex = {
                                "video": video,
                                "message_list": msg
                            }
                            data_list.append(formatted_ex)
                    else:
                        formatted_ex = {
                            "video": video,
                            "message_list": msgs,
                        }
                        data_list.append(formatted_ex)

        return data_list

    def format_example(self, example, rng, split: str):
        return dict(**example, style="video_eval_multiple_choice")


class EgoSchemaConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 16
    data_path: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "egoschema")

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """From lmms-lab/egoschema"""
        if not videos:
            hf_snapshot("lmms-lab/egoschema", cls.data_path, n_procs, ["*/test-*.parquet"])
        elif not exists(join(cls.data_path, "videos")):
            hf_snapshot("lmms-lab/egoschema", cls.data_path, n_procs)
            extract_zips(cls.data_path)

    @property
    def name(self):
        return "ego_schema"

    def get_default_evaluator(self, n_to_log=None):
        return VqaEval("ego_schema_mc")

    def question_template(self, question, options):
        question = "\n".join(
            [
                question,
                "\n".join(options),
                "Answer with the option's letter from the given choices directly.",
            ]
        )
        return question

    def build_data(self, split: str):
        assert split in ["validation", "test"]
        subset_tag = "Subset" if split == "validation" else "MC"
        parquet_path = os.path.join(self.data_path, subset_tag, "test-00000-of-00001.parquet")
        df = pd.read_parquet(resource_path(dirname(parquet_path), basename(parquet_path)))
        data = []
        for idx, row in df.iterrows():
            video_path = os.path.join(self.data_path, "videos", row["video_idx"] + ".mp4")
            question = self.question_template(row["question"], row["option"])

            if split == "validation":
                answer = "abcdefg".upper()[int(row["answer"])]
            else:
                answer = None
            example_id = f"{row['question_idx']}_{row['video_idx']}_{idx}"

            example = {
                "question": question,
                "answer": answer,
                "video": video_path,
                "metadata": dict(
                    example_id=example_id,
                    question_id=row["question_idx"],
                    video_id=row["video_idx"],
                    options=list(row["option"]),
                    answer_idx=row["answer"],
                    video_url=PUBLIC_VIDEO_BASE_URL + video_path[len(VIDEO_DATA_HOME):]
                )
            }
            data.append(example)
        return data

    def format_example(self, example, rng, split: str):
        return dict(**example, style="video_eval_multiple_choice")


class VideoMMEConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 12
    data_path: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "Video-MME")
    _duration_values: ClassVar[List[str]] = ["short", "medium", "long"]
    duration: str = "all"
    with_subtitle: bool = False

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """Questions and videos from lmms-lab/Video-MME, the subtitles as Molmo2 published them"""
        from huggingface_hub import hf_hub_download
        hf_hub_download("allenai/Molmo2-VideoMME", "subtitles.json", repo_type="dataset", local_dir=cls.data_path)
        if not videos:
            hf_snapshot("lmms-lab/Video-MME", cls.data_path, n_procs, ["videomme/*"])
        elif not exists(join(cls.data_path, "data")):
            hf_snapshot("lmms-lab/Video-MME", cls.data_path, n_procs)
            extract_zips(cls.data_path)

    @property
    def name(self):
        if self.with_subtitle:
            return "video_mme_w_subtitle"
        else:
            return "video_mme"

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VideoMMEEval("all", n_to_log=n_to_log)


    def question_template(self, question, options):
        prompt = "Select the best answer to the following multiple-choice question based on the video."
        prompt += " Respond with only the letter (A, B, C, or D) of the correct option."
        question = "\n".join(
            [
                prompt,
                question,
                "\n".join(options),
                "The best answer is:"
            ]
        )
        return question

    def build_data(self, split: str):
        assert split in ["validation"]
        assert self.duration in (self._duration_values + ["all"])
        parquet_path = os.path.join(self.data_path, "videomme", "test-00000-of-00001.parquet")
        df = pd.read_parquet(resource_path(dirname(parquet_path), basename(parquet_path)))
        if self.duration != "all":
            df = df[df["duartion"] == self.duration]
        data = []
        video_dir = os.path.join(self.data_path, "data")
        subtitles = json.loads(read_file(resource_path(os.path.join(self.data_path, "subtitles.json"))))
        for idx, row in df.iterrows():
            question = self.question_template(row["question"], row["options"])
            video_path = os.path.join(video_dir, row["videoID"] + ".mp4")
            example_id = f"{row['question_id']}_{row['video_id']}_{idx}"

            example = {
                "question": question,
                "answer": row["answer"],
                "video": video_path,
                "style": "video_eval_multiple_choice",
                "metadata": dict(
                    example_id=example_id,
                    video_id=row["video_id"],
                    question_id=row["question_id"],
                    duration=row["duration"],
                    domain=row["domain"],
                    sub_category=row["sub_category"],
                    task_type=row["task_type"],
                    video_url=PUBLIC_VIDEO_BASE_URL + video_path[len(VIDEO_DATA_HOME):],
                )
            }
            if self.with_subtitle and row["videoID"] in subtitles:
                subtitle = {}
                for i, entry in subtitles[row["videoID"]].items():
                    subtitle[(entry["start"], entry["end"])] = entry["text"]
                example["subtitle"] = subtitle
                example["style"] = "video_eval_multiple_choice_w_subtitle"
            data.append(example)

        return data

    def format_example(self, example, rng, split: str):
        return example


class TempCompassConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 192
    data_path: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "TempCompass")
    tasks: ClassVar = ["multi-choice", "yes_no", "caption_matching", "captioning"]
    answer_prompt: ClassVar = {
        "multi-choice": "Please directly give the best option:",
        "yes_no": "Please answer yes or no:",
        "caption_matching": "Please directly give the best option:",
        "captioning": ""  # The answer "Generated Caption:" is already contained in the question
    }
    task: str = "all"

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """Questions and videos from lmms-lab/TempCompass, meta_info.json from the authors' GitHub"""
        from olmo.data.download_urls import fetch
        fetch("https://raw.githubusercontent.com/llyx97/TempCompass/main/meta_info.json", cls.data_path, "meta_info.json")
        if not videos:
            hf_snapshot("lmms-lab/TempCompass", cls.data_path, n_procs, ["*/test-*.parquet"])
        elif not exists(join(cls.data_path, "videos")):
            hf_snapshot("lmms-lab/TempCompass", cls.data_path, n_procs)
            extract_zips(cls.data_path)

    @property
    def name(self):
        return "temp_compass_internal"

    def get_default_evaluator(self, n_to_log=None):
        return TempCompassEval(n_to_log=n_to_log, task=self.task)

    def question_template(self, question, task):
        question = "\n".join([question, self.answer_prompt[task]])
        return question

    def build_data(self, split: str):
        assert split in ["validation"]
        assert self.task in (self.tasks + ["all", "internal"])
        if self.task == "all":
            target_tasks = self.tasks
        elif self.task == "internal":
            target_tasks = ["multi-choice", "yes_no", "caption_matching"]
        else:
            target_tasks = [self.task]


        meta_infos = json.loads(read_file(os.path.join(self.data_path, "meta_info.json")))
        data = []
        for task in target_tasks:
            parquet_file = resource_path(join(self.data_path, task), "test-00000-of-00001.parquet")
            df = pd.read_parquet(parquet_file)
            if task == "captioning":
                style = "demo"
            elif task in ["multi-choice", "caption_matching"]:
                style = "video_eval_multiple_choice"
            else:
                style = "video_eval_short_answer"
            for sample_idx, row in df.iterrows():
                vid = row["video_id"]
                question = self.question_template(row["question"], task)
                video_path = os.path.join(self.data_path, "videos", f"{vid}.mp4")
                temp_asp = row["dim"]

                vid_identifier = vid.replace('.jpg', '').replace('.mp4', '')  # Follow the original evaluation script
                fine_grained_temp_asp = meta_infos[vid_identifier]["eval_dim"][temp_asp]["type"] if temp_asp != "order" else "order"

                example_id = f"{vid}_{task}_{sample_idx}"

                answer = row["answer"]
                if task == "caption_matching":
                    question = row["question"].split("\n")[0]
                    # question\n...\nOption 2: The woman is dancing and singing.
                    options = row["question"].split("\n")[1:]
                    if answer in options:
                        answer_idx = options.index(answer)
                    else:
                        logging.warning("Skipping example with no GT answer in the options")
                        continue
                    # remove prefix and leave options formatting to data formatter
                    no_prefix_options = [option.split(":")[1].strip() for i, option in enumerate(options)]
                    example = {
                        "question": question,
                        "answer_idx": answer_idx,
                        "answer": answer,
                        "options": no_prefix_options,
                        "video": video_path,
                        "metadata": dict(
                            video_id=vid,
                            task=task,
                            question=row["question"],
                            temporal_aspect=temp_asp,
                            fine_grained_temporal_aspect=fine_grained_temp_asp,
                            example_id=example_id,
                            video_url=PUBLIC_VIDEO_BASE_URL + video_path[len(VIDEO_DATA_HOME):],
                        ),
                        "style": style,
                    }
                else:
                    example = {
                        "question": question,
                        "answer": answer,
                        "video": video_path,
                        "metadata": dict(
                            video_id=vid,
                            task=task,
                            question=row["question"],
                            temporal_aspect=temp_asp,
                            fine_grained_temporal_aspect=fine_grained_temp_asp,
                            example_id=example_id,
                            video_url=PUBLIC_VIDEO_BASE_URL + video_path[len(VIDEO_DATA_HOME):],
                        ),
                        "style": style,
                    }
                if "mc_question" in row:
                    example["metadata"]["mc_question"] = row["mc_question"]
                    example["metadata"]["mc_answer"] = row["mc_answer"]
                data.append(example)

        return data

    def format_example(self, example, rng, split: str):
        return example


class MVBenchConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 16
    data_path: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "MVBench")
    data_types_with_bound: ClassVar = {"Action Sequence", "Action Prediction", "Object Interaction", "Action Localization", "Episodic Reasoning"}
    sample: Optional[int] = None

    @property
    def name(self):
        return "mvbench"

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VqaEval("em_start", n_to_log=n_to_log)


    @classmethod
    def download(cls, n_procs=1, videos=True):
        """Annotations and most videos from the HF Hub; Fine-grained Pose's NTU RGB+D videos must be
        downloaded by hand. Clips of bounded tasks are cut when the dataset is built"""
        if not videos:
            hf_snapshot("OpenGVLab/MVBench", cls.data_path, n_procs, ["json/*"])
            return
        video_home = join(cls.data_path, "video")
        stamp = join(video_home, ".extracted")
        if not exists(stamp):
            hf_snapshot("OpenGVLab/MVBench", cls.data_path, n_procs)
            extract_zips(video_home)
            # data0613 holds updated copies of some videos
            data0613 = join(video_home, "data0613")
            for root, _, files in os.walk(data0613):
                for f in files:
                    dst = join(video_home, relpath(join(root, f), data0613))
                    os.makedirs(dirname(dst), exist_ok=True)
                    shutil.copyfile(join(root, f), dst)
            Path(stamp).touch()
        with open(join(video_home, "MVBench_videos_ntu.txt")) as f:
            ntu = [line.strip() for line in f if line.strip()]
        require_files([join(video_home, "nturgbd", x) for x in ntu],
                      f"Get them from NTU RGB+D (https://rose1.ntu.edu.sg/dataset/actionRecognition/), see "
                      f"https://huggingface.co/datasets/OpenGVLab/MVBench, into {video_home}/nturgbd")
        # Fine-grained Pose reads mp4 copies
        from moviepy import VideoFileClip
        out_dir = join(video_home, "nturgbd_convert")
        os.makedirs(out_dir, exist_ok=True)
        for name in ntu:
            out = join(out_dir, name.replace(".avi", ".mp4"))
            if not exists(out):
                with VideoFileClip(join(video_home, "nturgbd", name)) as clip:
                    clip.write_videofile(out, codec="libx264", audio=False, logger=None)

    def qa_template(self, data):
        question = data['question']
        answer = data['answer']
        options = "\n".join(f"{chr(ord('A') + idx)}. {c}" for idx, c in enumerate(data['candidates']))
        answer_idx = data['candidates'].index(answer)
        answer = f"{chr(ord('A') + answer_idx)}."
        question = "\n".join(
            [
                question,
                options,
                "Please respond with only the letter of the correct answer.",
            ]
        )
        return question, answer

    def build_data(self, split: str):
        assert split in ["validation", "val"]
        if split == "validation":
            split = "val"
        data_list = {
            "Action Sequence": ("action_sequence.json", f"{self.data_path}/video/star/Charades_v1_480/", "video", True),
            "Action Prediction": ("action_prediction.json", f"{self.data_path}/video/star/Charades_v1_480/", "video", True),
            "Action Antonym": ("action_antonym.json", f"{self.data_path}/video/ssv2_video/", "video", False),
            "Fine-grained Action": ("fine_grained_action.json", f"{self.data_path}/video/Moments_in_Time_Raw/videos/", "video", False),
            "Unexpected Action": ("unexpected_action.json", f"{self.data_path}/video/FunQA_test/test/", "video", False),
            "Object Existence": ("object_existence.json", f"{self.data_path}/video/clevrer/video_validation/", "video", False),
            "Object Interaction": ("object_interaction.json", f"{self.data_path}/video/star/Charades_v1_480/", "video", True),
            "Object Shuffle": ("object_shuffle.json", f"{self.data_path}/video/perception/videos/", "video", False),
            "Moving Direction": ("moving_direction.json", f"{self.data_path}/video/clevrer/video_validation/", "video", False),
            "Action Localization": ("action_localization.json", f"{self.data_path}/video/sta/sta_video/", "video", True),
            "Scene Transition": ("scene_transition.json", f"{self.data_path}/video/scene_qa/video/", "video", False),
            "Action Count": ("action_count.json", f"{self.data_path}/video/perception/videos/", "video", False),
            "Moving Count": ("moving_count.json", f"{self.data_path}/video/clevrer/video_validation/", "video", False),
            "Moving Attribute": ("moving_attribute.json", f"{self.data_path}/video/clevrer/video_validation/", "video", False),
            "State Change": ("state_change.json", f"{self.data_path}/video/perception/videos/", "video", False),
            "Fine-grained Pose": ("fine_grained_pose.json", f"{self.data_path}/video/nturgbd_convert/", "video", False),
            "Character Order": ("character_order.json", f"{self.data_path}/video/perception/videos/", "video", False),
            "Egocentric Navigation": ("egocentric_navigation.json", f"{self.data_path}/video/vlnqa/", "video", False),
            "Episodic Reasoning": ("episodic_reasoning.json", f"{self.data_path}/video/tvqa/frames_fps3_hq/", "frame", True),
            "Counterfactual Inference": ("counterfactual_inference.json", f"{self.data_path}/video/clevrer/video_validation/", "video", False),
        }
        data = []
        for k, v in data_list.items():
            json_data = json.loads(read_file(os.path.join(self.data_path, "json", v[0])))

            for qa_idx, qa_data in enumerate(json_data):
                example_id = f"{k}_{qa_idx}"

                question, answer = self.qa_template(qa_data)
                if k == "Fine-grained Pose":
                    video_name = qa_data['video']
                    converted_video_name = video_name.replace(".avi", ".mp4")
                    video_path = os.path.join(v[1], converted_video_name)
                else:
                    video_path = os.path.join(v[1], qa_data['video'])

                if k in self.data_types_with_bound:
                    if is_url(video_path):
                        base_path, ext = os.path.splitext(video_path)
                        start_time, end_time = qa_data['start'], qa_data['end']
                        if k == "Episodic Reasoning":
                            fps = 3
                            start_frame = int(start_time * fps) + 1  # +1 because frames start at 1
                            end_frame = int(end_time * fps)
                            video_path = os.path.join(video_path, f"video_{start_frame:05d}_{end_frame:05d}.mp4")
                        else:
                            start_time = round(start_time, 2)
                            end_time = round(end_time, 2)
                            video_path = f"{base_path}_bounded_decimal_2_{start_time}_{end_time}{ext}"
                    else:
                        video_path = save_bounded_video(video_path, qa_data['start'], qa_data['end'], k)

                data.append({
                    'question': question,
                    'answer': answer,
                    'video': video_path,
                    "metadata": dict(
                        example_id=example_id,
                        video_path=video_path,
                        task_type=k,
                        prefix=v[1],
                        data_type=v[2],
                        start_time=qa_data['start'] if 'start' in qa_data else None,
                        end_time=qa_data['end'] if 'end' in qa_data else None,
                        video_url=PUBLIC_VIDEO_BASE_URL + video_path[len(VIDEO_DATA_HOME):]
                    )
                })
        if self.sample:
            np.random.RandomState(6817).shuffle(data)
            data = data[:self.sample]
        return data

    def format_example(self, example, rng, split: str):
        return dict(**example, style="video_eval_multiple_choice")


class MotionBenchConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 12
    data_path: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "MotionBench/MotionBench")

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """From zai-org/MotionBench"""
        patterns = ["MotionBench/video_info.meta.jsonl"] if not videos else ["MotionBench/*"]
        hf_snapshot("zai-org/MotionBench", dirname(cls.data_path), n_procs, patterns)

    @property
    def name(self):
        return "motionbench"

    def get_default_evaluator(self, n_to_log=None):
        return VqaEval("em_start", n_to_log=n_to_log)

    def find_video_path(self, video_filename, all_files):
        self_collected_path = os.path.join(self.data_path, "self-collected")
        public_dataset_path = os.path.join(self.data_path, "public-dataset")
        self_collected_video_path = os.path.join(self_collected_path, video_filename)
        if self_collected_video_path in all_files:
            return self_collected_video_path
        public_dataset_video_path = os.path.join(public_dataset_path, video_filename)
        if public_dataset_video_path in all_files:
            return public_dataset_video_path
        return None

    def build_data(self, split: str):
        if split == "val":
            split = "validation"
        assert split in ["validation", "test"]
        self_collected_path = os.path.join(self.data_path, "self-collected")
        public_dataset_path = os.path.join(self.data_path, "public-dataset")
        metadata_path = os.path.join(self.data_path, "video_info.meta.jsonl")
        data = []
        all_files = set(list_directory(self_collected_path, recurse=True, include_files=True, include_dirs=False))
        all_files.update(list_directory(public_dataset_path, recurse=True, include_files=True, include_dirs=False))
        with open(resource_path(metadata_path)) as f:
            data_entries = f.readlines()
        for line in data_entries:
            entry = json.loads(line.strip().strip("\n"))
            # Samples in the test set don't have answers - https://github.com/zai-org/MotionBench/issues/9
            qas = [qa for qa in entry["qa"] if not (split == "validation" and qa["answer"] == "NA")]
            if not qas:
                continue
            video_path = self.find_video_path(entry["video_path"], all_files)
            if video_path is None:
                raise ValueError(f"Missing video {entry['video_path']}")
            for qa_instance in qas:
                answer = qa_instance["answer"]
                data.append(
                    dict(
                        question=qa_instance["question"],
                        answer=answer,
                        video=video_path,
                        metadata=dict(
                            video=video_path,
                            example_id=f"{qa_instance['uid']}_{entry['key']}",
                            qa_uid=qa_instance["uid"],
                            video_info=entry.get("video_info", {}),
                            task_type=entry.get("question_type", ""),
                            video_type=entry.get("video_type", "")
                        ),
                    ))
                # For whatever reason these videos have a chance of hanging decord, and the hanges
                # seems to occur for different videos depending on the video loading settings,
                # such as the number of frames. The videos are short anyway so just never
                # use decord for any of them.
                data[-1]["metadata"]["decode_method"] = "av_noseek"
        return data

    def format_example(self, example, rng, split: str):
        return dict(**example, style="video_eval_multiple_choice")


class QVHighlightsConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 40
    data_path: ClassVar[str] = "QVHighlights"
    minimum: float = 0.0
    max_detected_windows: int = 5

    @classmethod
    def download(cls, n_procs=1, videos=True):
        from olmo.data.download_urls import fetch
        home = join(VIDEO_DATA_HOME, cls.data_path)
        for split in ["train", "val"]:
            name = f"highlight_{split}_release.jsonl"
            fetch(f"https://raw.githubusercontent.com/jayleicn/moment_detr/main/data/{name}", home, name)
        if videos:
            fetch("https://nlp.cs.unc.edu/data/jielei/qvh/qvhilights_videos.tar.gz", home, "videos")

    @property
    def name(self):
        return "qv_highlights"

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return QVHighlightsEval(n_to_log=n_to_log)

    @staticmethod
    def qa_template(data):
        question = f"Here is a query: {data['query'].rstrip('.')}. Where are all the segments for the query? Report the segments in seconds."
        answer_parts = []
        for start, end in data['relevant_windows']:
            answer_parts.append(f"[{start}-{end}]")
        return question, f"Segments: {', '.join(answer_parts)}", data['query'].rstrip('.')

    def build_data(self, split: str):
        if split == "val":
            split = "validation"
        assert split in ["validation", "train"]
        assert 0 <= self.minimum < 1.0
        data = []
        data_path = os.path.join(VIDEO_DATA_HOME, "QVHighlights")
        if split == "validation":
            metadata_file_path = resource_path(join(data_path, "highlight_val_release.jsonl"))
        else:
            metadata_file_path = resource_path(join(data_path, "highlight_train_release.jsonl"))

        with open(metadata_file_path, "r") as f:
            lines = f.readlines()

        skipped = 0
        for line in lines:
            data_info = json.loads(line.strip())
            if len(data_info['relevant_windows']) > self.max_detected_windows:
                continue

            video_path = join(VIDEO_DATA_HOME, self.data_path, "videos", f"{data_info['vid']}.mp4")
            if not file_exists(video_path):
                skipped += 1
                continue

            example_id = f"{data_info['qid']}_{data_info['vid']}"

            question, answer, frame_sel_input = self.qa_template(data_info)

            # scale from 0 to 4 to 0 to (1 - self.minimum)
            scaled_scored_id_to_score = {}
            for index, clip_id in enumerate(data_info['relevant_clip_ids']):
                scaled_scored_id_to_score[clip_id] = (sum(data_info['saliency_scores'][index]) / 3.0) / 4.0 * (1 - self.minimum)

            # Outputs scores between self.minimum and 1.0
            scaled_avg_scores = [self.minimum for _ in range(data_info['duration'] // 2)]
            for clip_id in range(len(scaled_avg_scores)):
                if clip_id in scaled_scored_id_to_score:
                    scaled_avg_scores[clip_id] += scaled_scored_id_to_score[clip_id]

            data.append({
                'question': question,
                'answer': answer,
                'video': video_path,
                "metadata": dict(
                    example_id=example_id,
                    video_path=video_path,
                    query=data_info['query'],
                    duration=data_info['duration'],
                    relevant_windows=data_info['relevant_windows'],
                    relevant_clip_ids=data_info['relevant_clip_ids'],
                    saliency_scores=data_info['saliency_scores'],
                    scaled_avg_scores=scaled_avg_scores,
                    frame_sel_input=frame_sel_input
                )
            })

        if skipped > 0:
            if get_global_rank() == 0:
                log.warning(f"Skipped {skipped} examples with missing videos.")

        return data

    def format_example(self, example, rng, split: str):
        return dict(**example, style="video_short_answer")


class LLaVAVideo178KConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 16
    data_path: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "LLaVA-Video-178K")
    shuffled_video_names_path: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "LLaVA-Video-178K", "shuffled_llava_video_names.json")
    # the HF README's configs, with activitynet's folder names fixed and llava_hound removed
    subset_configs: ClassVar[List[Dict]] = [
        dict(config_name="0_30_s_academic_v0_1", data_files=[
            dict(split="caption", path="0_30_s_academic_v0_1/*cap*.json"),
            dict(split="open_ended", path="0_30_s_academic_v0_1/*oe*.json"),
            dict(split="multi_choice", path="0_30_s_academic_v0_1/*mc*.json"),
        ]),
        dict(config_name="0_30_s_youtube_v0_1", data_files=[
            dict(split="caption", path="0_30_s_youtube_v0_1/*cap*.json"),
            dict(split="open_ended", path="0_30_s_youtube_v0_1/*oe*.json"),
            dict(split="multi_choice", path="0_30_s_youtube_v0_1/*mc*.json"),
        ]),
        dict(config_name="0_30_s_activitynetqa", data_files=[
            dict(split="open_ended", path="0_30_s_activitynetqa/*oe*.json"),
        ]),
        dict(config_name="0_30_s_perceptiontest", data_files=[
            dict(split="multi_choice", path="0_30_s_perceptiontest/*mc*.json"),
        ]),
        dict(config_name="0_30_s_nextqa", data_files=[
            dict(split="open_ended", path="0_30_s_nextqa/*oe*.json"),
            dict(split="multi_choice", path="0_30_s_nextqa/*mc*.json"),
        ]),
        dict(config_name="30_60_s_academic_v0_1", data_files=[
            dict(split="caption", path="30_60_s_academic_v0_1/*cap*.json"),
            dict(split="open_ended", path="30_60_s_academic_v0_1/*oe*.json"),
            dict(split="multi_choice", path="30_60_s_academic_v0_1/*mc*.json"),
        ]),
        dict(config_name="30_60_s_youtube_v0_1", data_files=[
            dict(split="caption", path="30_60_s_youtube_v0_1/*cap*.json"),
            dict(split="open_ended", path="30_60_s_youtube_v0_1/*oe*.json"),
            dict(split="multi_choice", path="30_60_s_youtube_v0_1/*mc*.json"),
        ]),
        dict(config_name="30_60_s_activitynetqa", data_files=[
            dict(split="open_ended", path="30_60_s_activitynetqa/*oe*.json"),
        ]),
        dict(config_name="30_60_s_perceptiontest", data_files=[
            dict(split="multi_choice", path="30_60_s_perceptiontest/*mc*.json"),
        ]),
        dict(config_name="30_60_s_nextqa", data_files=[
            dict(split="open_ended", path="30_60_s_nextqa/*oe*.json"),
            dict(split="multi_choice", path="30_60_s_nextqa/*mc*.json"),
        ]),
        dict(config_name="1_2_m_youtube_v0_1", data_files=[
            dict(split="caption", path="1_2_m_youtube_v0_1/*cap*.json"),
            dict(split="open_ended", path="1_2_m_youtube_v0_1/*oe*.json"),
            dict(split="multi_choice", path="1_2_m_youtube_v0_1/*mc*.json"),
        ]),
        dict(config_name="1_2_m_academic_v0_1", data_files=[
            dict(split="caption", path="1_2_m_academic_v0_1/*cap*.json"),
            dict(split="open_ended", path="1_2_m_academic_v0_1/*oe*.json"),
            dict(split="multi_choice", path="1_2_m_academic_v0_1/*mc*.json"),
        ]),
        dict(config_name="1_2_m_activitynetqa", data_files=[
            dict(split="open_ended", path="1_2_m_activitynetqa/*oe*.json"),
        ]),
        dict(config_name="1_2_m_nextqa", data_files=[
            dict(split="open_ended", path="1_2_m_nextqa/*oe*.json"),
            dict(split="multi_choice", path="1_2_m_nextqa/*mc*.json"),
        ]),
        dict(config_name="2_3_m_youtube_v0_1", data_files=[
            dict(split="caption", path="2_3_m_youtube_v0_1/*cap*.json"),
            dict(split="open_ended", path="2_3_m_youtube_v0_1/*oe*.json"),
            dict(split="multi_choice", path="2_3_m_youtube_v0_1/*mc*.json"),
        ]),
        dict(config_name="2_3_m_academic_v0_1", data_files=[
            dict(split="caption", path="2_3_m_academic_v0_1/*cap*.json"),
            dict(split="open_ended", path="2_3_m_academic_v0_1/*oe*.json"),
            dict(split="multi_choice", path="2_3_m_academic_v0_1/*mc*.json"),
        ]),
        dict(config_name="2_3_m_activitynetqa", data_files=[
            dict(split="open_ended", path="2_3_m_activitynetqa/*oe*.json"),
        ]),
        dict(config_name="2_3_m_nextqa", data_files=[
            dict(split="open_ended", path="2_3_m_nextqa/*oe*.json"),
            dict(split="multi_choice", path="2_3_m_nextqa/*mc*.json"),
        ]),
    ]
    # left out of the train/validation split (`shuffled_video_names_path`)
    unsplit_videos: ClassVar[set] = {
        "0_30_s_youtube_v0_1/liwei_youtube_videos/videos/youtube_video_2024/ytb_3ujEaKQBqqE.mp4",
        "30_60_s_youtube_v0_1/liwei_youtube_videos/videos/youtube_video_2024/ytb_93RkWNK3BZc.mp4",
        "30_60_s_youtube_v0_1/liwei_youtube_videos/videos/youtube_video_2024/ytb_FwoZBsssEXg.mp4",
        "30_60_s_youtube_v0_1/liwei_youtube_videos/videos/youtube_video_2024/ytb_GqeRnxSuLFI.mp4",
    }
    answer_type: str = "multi_choice"
    flat: bool = False
    max_per_video: Optional[int] = None
    id_source: Optional[str] = None
    cap_source: str = "lv"
    cap_kw: str = "merged_caption"
    subset: str = "all"
    files_not_found: ClassVar = {"ytb_GqeRnxSuLFI.mp4", "ytb_y6ReUXtm_VE.mp4"}
    corrupt_files: ClassVar = {
        "ytb_3ujEaKQBqqE.mp4",
        "ytb_93RkWNK3BZc.mp4",
        "ytb_FwoZBsssEXg.mp4",
        "v_iB20nDf5yJs.mp4",
        "ytb_-CTxMb7fsWE.mp4",
        "ytb_F0IdifHpXRc.mp4",
        "ytb_bRwdpNx6bdM.mp4",
        "v_ZTHsS5lQyvQ.mp4",
        "ytb_pvf5ykfo5Ko.mp4",
        "ytb_nJ11r1kVt14.mp4",
        "ytb_pWRqmt6EEqw.mp4",
        "ytb_ZIGajSaQQLM.mp4",
        "ytb_4s2QqSla2CA.mp4",
        "ytb_UKLnTkIzsxs.mp4",
        "ytb_KWmrJ_jxozc.mp4"
    }

    @classmethod
    def download(cls, n_procs=1, videos=True, academic_only=True):
        """The annotations and videos from lmms-lab/LLaVA-Video-178K. The videos are only fetched for
        the academic sources (NExT-QA, ActivityNet-QA and PerceptionTest) unless ;
        the train/validation split needs every annotation file"""
        if not exists(cls.shuffled_video_names_path):
            hf_snapshot("lmms-lab/LLaVA-Video-178K", cls.data_path, n_procs, [f"{c['config_name']}/*.json" for c in cls.subset_configs])
            names = set()
            for config_item in cls.subset_configs:
                for data_file in config_item["data_files"]:
                    for file in sorted(olmo_glob(join(cls.data_path, data_file["path"])))[:1]:
                        names.update(join(x["data_source"], x["video"]) for x in json.loads(read_file(file)))
            names = sorted(names - cls.unsplit_videos)
            random.Random(42).shuffle(names)
            write_file(cls.data_path, basename(cls.shuffled_video_names_path), json.dumps(names), True)
        if not videos:
            return
        for config_item in cls.subset_configs:
            dir_name = config_item["config_name"]
            if academic_only and "_".join(dir_name.split("_")[3:]) not in ["nextqa", "activitynetqa", "perceptiontest"]:
                continue
            done = join(cls.data_path, dir_name, ".extracted")
            if exists(done):
                continue
            hf_snapshot("lmms-lab/LLaVA-Video-178K", cls.data_path, n_procs, [f"{dir_name}/*.tar.gz"])
            for name in sorted(os.listdir(join(cls.data_path, dir_name))):
                if name.endswith(".tar.gz"):
                    log.info(f"Extracting {name}")
                    with tarfile.open(join(cls.data_path, dir_name, name)) as tar:
                        tar.extractall(join(cls.data_path, dir_name))
                    os.remove(join(cls.data_path, dir_name, name))
            write_file(dirname(done), basename(done), "", True)

    @property
    def name(self):
        return "llava_video_mc_academic" if self.answer_type == 'multi_choice' else "llava_video_oe_academic"

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VqaEval("em_start", n_to_log=n_to_log)

    def get_shuffle_subset(self, set_video_paths):
        """
        Code to create a shuffled video names file that can be used to get train/val split
        """
        video_id_list = []
        for video_path in set_video_paths:
            video_id_list.append(video_path.split("LLaVA-Video-178K/")[1])
        print(f"Unique video names: {len(video_id_list)}")

        sorted_video_names = sorted(video_id_list)
        random.Random(42).shuffle(sorted_video_names)
        json.dump(sorted_video_names, open(self.shuffled_video_names_path, 'w'))

    def build_data(self, split: str):
        if split == "val":
            split = "validation"
        assert split in ["train", "validation"]
        assert self.answer_type in ["multi_choice", "open_ended", "caption", "all", "caption_no_prompt"]
        assert self.cap_source in ["lv", "human"]
        assert self.subset in ["all", "academic", "gpt"]

        if self.answer_type == "caption_no_prompt":
            effective_answer_type = "caption"
            no_question = True
        else:
            effective_answer_type = self.answer_type
            no_question = False

        if self.subset == "academic":
            allowed_suffixes = ["nextqa", "activitynetqa", "perceptiontest"]
        elif self.subset == "gpt":
            allowed_suffixes = ["youtube_v0_1", "academic_v0_1"]
        else:
            allowed_suffixes = None

        config = dict(configs=self.subset_configs)

        shuffled_video_names = json.loads(read_file(self.shuffled_video_names_path))
        if split == "train":
            subset_video_names = set(shuffled_video_names[:int(len(shuffled_video_names) * 0.95)])
        elif split == "validation":
            subset_video_names = set(shuffled_video_names[int(len(shuffled_video_names) * 0.95):])
        else:
            raise NotImplementedError(split)

        # Add human caption data as the captions in training
        allowed_subset_to_caption = {}
        if self.id_source:
            data_frame = pd.read_parquet(resource_path(join(os.environ["MOLMO_DATA_DIR"], self.id_source)))
            for _, row in data_frame.iterrows():
                allowed_subset_to_caption[row['video_path']] = row[self.cap_kw]

        data = {}
        data_list_format = []
        for config_item in config.get('configs', []):
            for data_file in config_item['data_files']:
                question_type = data_file['split']
                data_path = data_file['path']
                if self.subset != "all":
                    dir = os.path.dirname(data_path)
                    dir_suffix = "_".join(dir.split("_")[3:])
                    if dir_suffix not in allowed_suffixes:
                        continue

                if effective_answer_type != "all" and question_type != effective_answer_type:
                    continue

                if question_type == "caption":
                    style = "video_long_caption"
                else:
                    style = "video_" + ("short_answer" if question_type == "open_ended" else "multiple_choice")

                config_path = os.path.join(self.data_path, data_file['path'])
                first_file_data = None
                for file in olmo_glob(config_path):
                    first_file_data = json.loads(read_file(file))
                    break

                for qa_data in first_file_data:
                    relative_video_path = os.path.join(qa_data['data_source'], qa_data['video'])
                    video_path = os.path.join(self.data_path, qa_data['data_source'], qa_data['video'])
                    if self.id_source and (relative_video_path not in allowed_subset_to_caption) and (video_path not in allowed_subset_to_caption):
                        continue

                    video_name = os.path.basename(video_path)
                    if video_name in self.files_not_found or video_name in self.corrupt_files:
                        continue
                    video_id = os.path.join(qa_data['data_source'], qa_data['video'])
                    if video_id not in subset_video_names:
                        continue

                    example_id = f"{qa_data['id']}_{qa_data['data_source']}_{qa_data['video']}_{question_type}"

                    conversations = qa_data['conversations']
                    if example_id not in data:
                        messages = []
                    else:
                        messages = data[example_id]['message_list']

                    for conv_idx in range(0, len(conversations), 2):
                        question = conversations[conv_idx]['value']
                        if tokenizer.IMAGE_PROMPT in question:
                            raise ValueError()
                        if question.startswith("<image>\n"):
                            question = question[len("<image>\n"):]
                        answer = conversations[conv_idx + 1]['value']
                        answer = answer.lstrip().strip()

                        if self.id_source and self.cap_source == "human":
                            answer = allowed_subset_to_caption[relative_video_path]

                        msg = dict(answer=answer, style=style)
                        if not no_question:
                            msg["question"] = question
                        messages.append(msg)

                    data[example_id] = {
                        'video': video_path,
                        'prefix': data_file['path'],
                        'message_list': messages
                    }

        for example_id, example in data.items():
            data_list_format.append({
                "video": example["video"],
                "metadata": dict(
                    example_id=example_id,
                    prefix=example["prefix"],
                    video_url=PUBLIC_VIDEO_BASE_URL + example["video"][len(VIDEO_DATA_HOME):],
                ),
                "message_list": example["message_list"],
            })

        if self.flat:
            data_list_format = flatten_lists(
                [dict(ex, message_list=[message]) for message in ex["message_list"]]
                for ex in data_list_format
            )
        elif self.max_per_video:
            flat = []
            for ex in tqdm(data_list_format):
                for msg in split_into_groups(ex["message_list"], self.max_per_video):
                    flat.append(dict(ex, message_list=msg))
            logging.info(f"Split {len(data_list_format)} in {len(flat)} examples")
            data_list_format = flat

        return data_list_format

    def format_example(self, example, rng, split: str):
        return example


class VideoEvalProMCConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 16
    data_path: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "VideoEvalPro", "videos_filtered")
    resized_data_path: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "VideoEvalPro", "videos_filtered_resized")
    parquet_path: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "VideoEvalPro", "data", "test-00000-of-00001.parquet")
    resized_video_list: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "VideoEvalPro", "resized_videos_list.json")

    use_resize: bool = False

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VqaEval("em_start", n_to_log=n_to_log)

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """From TIGER-Lab/VideoEval-Pro"""
        home = dirname(dirname(cls.parquet_path))
        if not videos:
            hf_snapshot("TIGER-Lab/VideoEval-Pro", home, n_procs, ["data/*"])
        elif not exists(cls.data_path):
            hf_snapshot("TIGER-Lab/VideoEval-Pro", home, n_procs)
            subprocess.run("cat videos/videos_part_*.tar.gz | tar -xzf - && rm -r videos", shell=True, check=True, cwd=home)

    @property
    def name(self):
        return "video_eval_pro_mc"

    def build_data(self, split: str):
        assert split in ["test"]
        resized_videos = set()
        if self.use_resize:
            with open(resource_path(self.resized_video_list), "r") as f:
                resized_videos = set(json.load(f))

        data = []
        data_table = pd.read_parquet(resource_path(dirname(self.parquet_path), basename(self.parquet_path)))
        for row_index, row in data_table.iterrows():
            # Check if resized version exists and use_resize is True
            resized_video_path = os.path.join(self.resized_data_path, row['video'])
            if self.use_resize and row['video'] in resized_videos:
                video_path = resized_video_path
            else:
                video_path = os.path.join(self.data_path, row['video'])
            question = row['question']
            options = list(row['options'])
            answer = row["answer"]

            # metadata = json.loads(row['meta'])
            metadata = {}
            metadata['answer_text'] = row["answer_text"]
            metadata['source_set'] = row['source']
            metadata["original_qa_subtype"] = row['qa_subtype']
            metadata["original_qa_type"] = row['qa_type']
            example_id = f"{row_index}_{row['video']}"
            metadata['example_id'] = example_id
            metadata["display_in_eval"] = True
            metadata['video_url'] = PUBLIC_VIDEO_BASE_URL + video_path[len(VIDEO_DATA_HOME):]


            # For MC mode, we use the options
            formatted_question = "\n".join([question, "\n".join(options), "Please respond with only the letter of the correct answer."])

            data.append({
                'question': formatted_question,
                'answer': answer,
                'video': video_path,
                "metadata": metadata
            })
        return data

    def format_example(self, example, rng, split: str):
        return dict(**example, style="video_eval_multiple_choice")


class TomatoConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 32
    data_path: ClassVar[str] = os.path.join(VIDEO_DATA_HOME, "TOMATO")
    reasoning_type: str = "ALL"
    demonstration_type: str = "ALL"
    reasoning_type_choices: ClassVar[List[str]] = [
        "count",
        "direction",
        "rotation",
        "shape&trend",
        "velocity&frequency",
        "visual_cues"
    ]
    demonstration_type_choices: ClassVar[List[str]] = [
        "human",
        "object",
        "simulated"
    ]

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """Annotations from the authors' GitHub, videos from their Google Drive"""
        from olmo.data.download_urls import fetch
        from olmo.hf_datasets.google_drive import drive_url, check_drive_downloads
        for name in cls.reasoning_type_choices:
            fetch(f"https://raw.githubusercontent.com/yale-nlp/TOMATO/main/data/{name}.json",
                  join(cls.data_path, "data"), f"{name}.json")
        if videos and not exists(join(cls.data_path, "videos")):
            import requests, zipfile
            tmp = join(cls.data_path, "videos.zip")
            with requests.get(drive_url("1-dNt9bZcp6C3RXuGoAO3EBgWkAHg8NWR"), stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            check_drive_downloads({"TOMATO videos": tmp})
            with zipfile.ZipFile(tmp) as z:
                z.extractall(cls.data_path)
            os.remove(tmp)

    @property
    def name(self):
        return "tomato"

    @staticmethod
    def validate_choices(input_value, all_choices, input_name):
        if input_value == 'ALL':
            return all_choices
        else:
            selected_values = [item.strip() for item in input_value.split(",")]
            invalid_values = [item for item in selected_values if item not in all_choices]
            if invalid_values:
                raise ValueError(f"Invalid {input_name} type(s): {', '.join(invalid_values)}. "
                                 f"Valid choices are: {', '.join(all_choices + ['ALL'])}")
            return selected_values

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return TomatoEval(n_to_log=n_to_log)


    def build_data(self, split: str):
        assert split in ["test"]
        reasoning_type = self.validate_choices(self.reasoning_type, self.reasoning_type_choices, "reasoning")
        demonstration_type = self.validate_choices(self.demonstration_type, self.demonstration_type_choices, "demonstration")
        queries = []
        for rt in reasoning_type:
            dataset_path = resource_path(join(self.data_path, f"data/{rt}.json"))
            with open(dataset_path, "r") as f:
                qas = json.load(f)
            for id_, qa in qas.items():
                if qa['demonstration_type'] in demonstration_type:
                    if (qa["demonstration_type"], qa["key"]) == ("object", "0390-01"):
                        # This is a super special snowflake video the causes decord to hang
                        decode_method = "av_noseek"
                    else:
                        decode_method = None
                    queries.append(dict(
                        video=join(self.data_path, "videos", qa["demonstration_type"], qa["key"] + ".mp4"),
                        question=qa['question'],
                        options=qa["options"],
                        answer_idx=qa["answer"],
                        metadata=dict(
                            decode_method=decode_method,
                            example_id=id_,
                            key=qa["key"],
                            reasoning_type=rt,
                            demonstration_type=qa["demonstration_type"],
                            motion_type=qa["motion_type"],
                        ),
                        style="video_multiple_choice",
                    ))
        return queries

    def format_example(self, example, rng, split: str):
        return example


class CLEVRERConfig(ListDatasetConfig):
    """CLEVRER Video QA dataset"""
    data_path: ClassVar[str] = join(VIDEO_DATA_HOME, "CLEVRER")
    answer_type: str = "all"
    include_multiple_correct: bool = False
    flat: bool = False
    max_per_video: Optional[int] = None

    @classmethod
    def download(cls, n_procs=1, videos=True):
        from olmo.data.download_urls import fetch
        for split in ["train", "validation", "test"]:
            fetch(f"http://data.csail.mit.edu/clevrer/questions/{split}.json", cls.data_path, f"{split}.json")
        if videos:
            # each zip holds `video_XXXXX-YYYYY` folders of 1000 videos
            for split, first in [("train", 0), ("validation", 10000), ("test", 15000)]:
                fetch(f"http://data.csail.mit.edu/clevrer/videos/{split}/video_{split}.zip", cls.data_path,
                      f"video_{first:05d}-{first + 1000:05d}")

    @property
    def name(self):
        return "clevrer"

    @staticmethod
    def format_options_and_answer(choices):
        choice_texts = []
        correct_choices = []
        answer_idx = None
        for i, choice in enumerate(choices):
            choice_texts.append(choice['choice'])
            if choice['answer'] == 'correct':
                answer_idx = i
                correct_choices.append(f"{chr(ord('A') + choice['choice_id'])}")
        multiple_correct = len(correct_choices) > 1
        answer = "\n".join(correct_choices)
        return choice_texts, answer_idx, answer, multiple_correct

    def build_data(self, split: str):
        assert split in ["train", "validation", "test"], f"Invalid split: {split}"
        assert self.answer_type in ["open_ended", "multi_choice", "all"], f"Invalid answer type: {self.answer_type}"
        # load data from json path
        json_path = join(self.data_path, f"{split}.json")
        with open(resource_path(dirname(json_path), basename(json_path))) as f:
            data = json.load(f)

        data_list = []
        num_no_gt_ans = 0
        total_num = 0
        for ex in data:
            questions = ex['questions']
            video = ex['video_filename']
            video_id = int(video.split(".")[0].replace("video_", ""))
            k = video_id // 1000
            video_folder = f"video_{k * 1000:05d}-{(k + 1) * 1000:05d}"
            video_path = join(self.data_path, video_folder, video)
            msgs = []
            for q in questions:
                if self.answer_type == "open_ended" and "answer" not in q:
                    continue
                if self.answer_type == "multi_choice" and "choices" not in q:
                    continue

                if "answer" in q:
                    msg = dict(
                        question=q['question'],
                        answer=q['answer'],
                        style="video_short_answer",
                    )
                    msgs.append(msg)
                elif "choices" in q:
                    options, answer_idx, answer, multiple_correct = self.format_options_and_answer(q['choices'])
                    if multiple_correct:
                        if self.include_multiple_correct:
                            msg = dict(
                                    question=q['question'],
                                    options=options,
                                    answer=answer,
                                    style="video_multiple_choice_multiple_correct",
                                )
                            msgs.append(msg)

                    else:
                        if answer_idx is not None:
                            msg = dict(
                                question=q['question'],
                                options=options,
                                answer_idx=answer_idx,
                                style="video_multiple_choice",
                            )
                            msgs.append(msg)
                        else:
                            num_no_gt_ans += 1
                        total_num += 1
                else:
                    raise ValueError("Question must have either 'answer' or 'choices' field.")

                if self.flat:
                    formatted_ex = {
                        "video": video_path,
                        "metadata": {
                            "question_id": q['question_id'],
                            "question_type": q['question_type'],
                            "program": q['program']
                        },
                        "message_list": [msg],
                        }
                    data_list.append(formatted_ex)
            if not self.flat:
                if len(msgs) == 0: continue
                if self.max_per_video:
                    for msg in split_into_groups(msgs, self.max_per_video):
                        formatted_ex = {
                            "video": video_path,
                            "message_list": msg,
                            }
                        data_list.append(formatted_ex)
                else:
                    formatted_ex = {
                        "video": video_path,
                        "message_list": msgs,
                        }
                    data_list.append(formatted_ex)
        if get_global_rank() == 0:
            log.warning(f"Skipped {num_no_gt_ans} / {total_num} examples that don't have GT answer.")
        return data_list

    def format_example(self, example, rng, split: str):
        return example


class STARConfig(ListDatasetConfig):
    """STAR Video QA dataset"""
    data_path: ClassVar[str] = join(VIDEO_DATA_HOME, "STAR")
    video_path: ClassVar[str] = join(VIDEO_DATA_HOME, "Charades/Charades_v1")
    answer_type: str = "all"
    flat: bool = False
    max_per_video: Optional[int] = None

    @property
    def name(self):
        return "star"

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """STAR's QA from the authors' bucket; its Charades videos come from `CharadesSTAConfig`"""
        # STAR jsons are huge and can take a while to load, so we save a slimmed-down version
        # that only contains the fields we need here for faster startup time
        os.makedirs(cls.data_path, exist_ok=True)
        for split in ["train", "val", "test"]:
            compressed_path = join(cls.data_path, f"STAR_{split}_compressed.json")
            if exists(compressed_path):
                continue
            url = f"https://star-benchmark.s3.us-east.cloud-object-storage.appdomain.cloud/Question_Answer_SituationGraph/STAR_{split}.json"
            with requests.get(url, timeout=60) as r:
                r.raise_for_status()
                data = r.json()
            data = [
                {k: x[k] for k in
                 ["video_id", "start", "end", "question", "answer", "choices"] if k in x}
                for x in data
            ]
            write_file(cls.data_path, f"STAR_{split}_compressed.json", json.dumps(data), True)
        if videos:
            CharadesSTAConfig.download(n_procs)

    @staticmethod
    def format_options_and_answer(answer, choices):
        """Format the options and answer for multiple choice questions."""
        choice_texts = []
        answer_idx = None
        for i, choice in enumerate(choices):
            choice_texts.append(choice['choice'])
            if choice['choice'] == answer:
                answer_idx = i
        return choice_texts, answer_idx

    def build_data(self, split: str):
        assert split in ["train", "validation", "test"], f"Invalid split: {split}"
        assert self.answer_type in ["open_ended", "multi_choice", "all"], f"Invalid answer type: {self.answer_type}"
        json_path = join(self.data_path, f"STAR_{split}.json")
        compressed_path = join(self.data_path, f"STAR_{split}_compressed.json")
        if file_exists(compressed_path):
            with open(resource_path(compressed_path), 'r') as f:
                data = json.load(f)
        else:
            with open(resource_path(json_path), 'r') as f:
                data = json.load(f)

        data_list = []
        video2msgs = {}
        video2meta = {}
        num_no_gt_ans = 0
        total_num = 0
        for ex in data:
            video_id = ex['video_id']
            start = float(ex['start'])
            end = float(ex['end'])
            abs_video_path = join(self.video_path, f"{video_id}.mp4")

            clip_id = f"{video_id}_{start}_{end}"
            video2msgs[clip_id] = video2msgs.get(clip_id, [])
            if clip_id not in video2meta:
                video2meta[clip_id] = [start, end, abs_video_path]

            msgs = []
            if self.answer_type == "open_ended" or self.answer_type == "all":
                msg = dict(
                    question=ex['question'],
                    answer=ex['answer'],
                    style="video_short_answer"
                )
                msgs.append(msg)

            if self.answer_type == "multi_choice" or self.answer_type == "all":
                choices = ex['choices']
                options, answer_idx = self.format_options_and_answer(ex['answer'], choices)
                if answer_idx is not None:
                    msg = dict(
                        question=ex['question'],
                        options=options,
                        answer_idx=answer_idx,
                        style="video_multiple_choice"
                    )
                    msgs.append(msg)
                else:
                    num_no_gt_ans += 1
                total_num += 1

            video2msgs[clip_id] += msgs

            if self.flat:
                for msg in msgs:
                    formatted_ex = {
                        "video": abs_video_path,
                        "metadata": {
                            "clip_start_time": start,
                            "clip_end_time": end,
                        },
                        "message_list": [msg]
                    }
                    data_list.append(formatted_ex)

        if get_global_rank() == 0:
            log.warning(f"Skipped {num_no_gt_ans} / {total_num} examples without GT answer.")

        if not self.flat:
            for clip_id, msgs in video2msgs.items():
                if len(msgs) == 0: continue
                start, end, video = video2meta[clip_id]
                if self.max_per_video:
                    for msg in split_into_groups(msgs, self.max_per_video):
                        formatted_ex = {
                            "video": video,
                            "message_list": msg,
                            "metadata": {
                                "clip_start_time": float(start),
                                "clip_end_time": float(end),
                            }
                        }
                        data_list.append(formatted_ex)
                else:
                    formatted_ex = {
                        "video": video,
                        "message_list": msgs,
                        "metadata": {
                            "clip_start_time": float(start),
                            "clip_end_time": float(end),
                        }
                    }
                    data_list.append(formatted_ex)
        return data_list

    def format_example(self, example, rng, split: str):
        return example


class FunQAConfig(ListDatasetConfig):
    """FunQA Video QA dataset"""
    data_path: ClassVar[str] = join(VIDEO_DATA_HOME, "FunQA")
    answer_type: str = "all"
    flat: bool = False
    max_per_video: Optional[int] = None

    @classmethod
    def download(cls, n_procs=1, videos=True):
        names = ["FunQA_train.json", "FunQA_val.json", "FunQA_test.json", "Funqa_mcqa_v1.json"]
        if videos:
            names += [f"{split}.zip" for split in ["train", "val", "test"] if not exists(join(cls.data_path, split))]
        names = [x for x in names if not exists(join(cls.data_path, x))]
        if names:
            hf_snapshot("fesvhtr/FunQA", cls.data_path, n_procs, [f"raw/{x}" for x in names])
            for x in names:
                os.replace(join(cls.data_path, "raw", x), join(cls.data_path, x))
            extract_zips(cls.data_path)

    @property
    def name(self):
        return "funqa"

    @staticmethod
    def format_options_and_answer(answer_idx, options):
        modified_options = []
        answer = None
        for i, opt in enumerate(options):
            choice_letter = chr(ord('A') + i)
            if i == answer_idx - 1:
                answer = choice_letter
            opt_content = opt.replace(f"Options {i+1}: ", "").strip()
            modified_options.append(opt_content)
        return modified_options, answer

    def build_data(self, split: str):
        assert split in ["train", "val", "test"], f"Invalid split: {split}"
        # H1, C1, M1
        video_path = join(VIDEO_DATA_HOME, f"FunQA/{split}")
        oe_json_path = resource_path(join(self.data_path, f"FunQA_{split}.json"))
        mc_json_path = resource_path(join(self.data_path, f"Funqa_mcqa_v1.json"))
        if self.answer_type == "open_ended":
            oe_data = json.load(open(resource_path(dirname(oe_json_path), basename(oe_json_path)), 'r'))
            mc_data = []
        elif self.answer_type == "multi_choice":
            mc_data = json.load(open(resource_path(dirname(mc_json_path), basename(mc_json_path)), 'r'))
            oe_data = []
        elif self.answer_type == "all":
            oe_data = json.load(open(resource_path(dirname(oe_json_path), basename(oe_json_path)), 'r'))
            mc_data = json.load(open(resource_path(dirname(mc_json_path), basename(mc_json_path)), 'r'))
        else:
            raise ValueError(f"Invalid answer type: {self.answer_type}")

        # Faster on weka and GCP to fetch all the filepaths and then check against that
        # instead of using `file_exists` repeatedly
        all_files = set(list_directory(self.data_path, recurse=True, include_dirs=False))
        data_list = []
        video2msgs = {}
        for ex in oe_data:
            if ex['task'] in ['H1', 'C1', 'M1', 'C4', 'C5']:
                continue  # Skip these tasks with timestamps as outputs
            if ex['task'].startswith("H"):
                video_dir = f"{split}_humor"
            elif ex['task'].startswith("C"):
                video_dir = f"{split}_creative"
            elif ex['task'].startswith("M"):
                video_dir = f"{split}_magic"
            else:
                raise ValueError(f"Unknown task {ex['task']}")

            key = join(video_dir, ex['visual_input'])
            video = join(video_path, video_dir, ex['visual_input'])
            if video not in all_files:
                continue

            question = ex['instruction']
            answer = ex['output']
            msg = dict(
                question=question,
                answer=answer,
                style="video_short_answer"
            )
            if self.flat:
                formatted_ex = {
                    "video": video,
                    "metadata": {
                        "task": ex['task'],
                    },
                    "message_list": [msg]
                }
                data_list.append(formatted_ex)
            video2msgs[video] = video2msgs.get(video, [])
            video2msgs[video].append(msg)

        gt_oob_cnt = 0
        for ex in mc_data:
            if ex['visual_input'].startswith("H"):
                video_dir = f"{split}_humor"
            elif ex['visual_input'].startswith("C"):
                video_dir = f"{split}_creative"
            elif ex['visual_input'].startswith("M"):
                video_dir = f"{split}_magic"

            key = ex['visual_input']
            video = join(video_path, video_dir, ex['visual_input'])
            if video not in all_files:
                continue
            sentences = ex['instruction'].split("\n")
            question = sentences[-2].replace("The Question is:", "").strip()
            options = sentences[-1]

            # instruction: ...\n The Options are: ['Options 1: Black', 'Options 2: White'...]
            options_list = ast.literal_eval(options.replace(" The Options are: ", ""))
            try:
                # gt is 1-indexed
                gt_idx = int(ex['gt'])
                if gt_idx > len(options_list):
                    gt_oob_cnt += 1
                    raise IndexError(f"{gt_idx} out of bounds for options {options_list}")
            except Exception as e:
                continue

            options, answer = self.format_options_and_answer(gt_idx, options_list)
            msg = dict(
                question=question,
                options=options,
                answer_idx=gt_idx-1,
                style="video_multiple_choice"
            )
            if self.flat:
                formatted_ex = {
                    "video": video,
                    "metadata": {
                        "id": ex['id'],
                    },
                    "message_list": [msg]
                }
                data_list.append(formatted_ex)
            video2msgs[video] = video2msgs.get(video, [])
            video2msgs[video].append(msg)
        if get_global_rank() == 0:
            log.warning(f"Number of questions with out-of-bound GT index: {gt_oob_cnt}")

        if not self.flat:
            for video, msgs in video2msgs.items():
                if len(msgs) == 0: continue
                if self.max_per_video:
                    for msg in split_into_groups(msgs, self.max_per_video):
                        formatted_ex = {
                            "video": video,
                            "message_list": msg,
                        }
                        data_list.append(formatted_ex)
                else:
                    formatted_ex = {
                        "video": video,
                        "message_list": msgs,
                    }
                    data_list.append(formatted_ex)
        return data_list

    def format_example(self, example, rng, split: str):
        return example


class TGIFConfig(ListDatasetConfig):
    """TGIF Video QA dataset"""
    data_path: ClassVar[str] = join(VIDEO_DATA_HOME, "TGIF")
    video_path: ClassVar[str] = join(VIDEO_DATA_HOME, "TGIF/videos")
    answer_type: str = "all"
    subset: str = "all"
    flat: bool = False

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The QA from allenai/Molmo2-TGIF; the videos (GIFs converted to mp4) are manual"""
        if not exists(join(cls.data_path, "Train_action_question.csv")):
            hf_snapshot("allenai/Molmo2-TGIF", cls.data_path, n_procs, ["*.csv"])
        if videos:
            require_files([cls.video_path], f"""Download the TGIF GIFs (see
https://github.com/YunseokJANG/tgif-qa/blob/master/dataset/README.md) and convert each to mp4 in {cls.video_path}:
  ffmpeg -i <name>.gif -movflags faststart -pix_fmt yuv420p -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" {cls.video_path}/<name>.mp4""")

    @property
    def name(self):
        return "tgif"

    @staticmethod
    def format_options_and_answer(answer_idx, choices):
        choice_texts = []
        correct_choice = None
        for i, choice in enumerate(choices):
            choice_texts.append(choice)
            if i == answer_idx:
                correct_choice = f"{chr(ord('A') + i)}"
        return choice_texts, correct_choice

    def build_data(self, split: str):
        assert split in ["train", "test"], f"Invalid split: {split}"
        subset2data = {}
        if self.subset != "all":
            csv_path = join(self.data_path, f"{split.capitalize()}_{self.subset}_question.csv")
            data = pd.read_csv(resource_path(dirname(csv_path), basename(csv_path)), sep="\t")
            subset2data[self.subset] = data
        else:
            for subset in ["action", "count", "transition", "frameqa"]:
                csv_path = join(self.data_path, f"{split.capitalize()}_{subset}_question.csv")
                df = pd.read_csv(resource_path(dirname(csv_path), basename(csv_path)), sep="\t")
                subset2data[subset] = df

        data_list = []
        video2msgs = {}
        for subset, df in subset2data.items():
            for row in df.itertuples(False):
                msgs = []
                question = row.question
                video = f"{row.gif_name}.mp4"
                abs_video_path = join(self.video_path, video)

                # these subsets have choices
                if subset in ["action", "transition"]:
                    options = [getattr(row, f'a{i}') for i in range(1, 6)]
                    answer_idx = row.answer
                    if answer_idx >= len(options):
                        raise IndexError(f"Answer index {answer_idx} out of bounds for options {options}")
                    answer = options[answer_idx]  # TGIF uses 0-indexed answers

                    options, mc_answer = self.format_options_and_answer(answer_idx, options)
                    if self.answer_type == "multi_choice" or self.answer_type == "all":
                        mc_msg = dict(
                            question=question,
                            options=options,
                            answer_idx=answer_idx,
                            style="video_multiple_choice",
                        )
                        msgs.append(mc_msg)

                        if self.flat:
                            formatted_ex = {
                                "video": abs_video_path,
                                "metadata": {
                                    "vid_id": row.vid_id,
                                    "subset": subset,
                                },
                                "message_list": [mc_msg]
                            }
                            data_list.append(formatted_ex)
                    if self.answer_type == "open_ended" or self.answer_type == "all":
                        oe_msg = dict(
                            question=question,
                            answer=str(answer),
                            style="video_short_answer",
                        )

                        msgs.append(oe_msg)

                        if self.flat:
                            formatted_ex = {
                                "video": abs_video_path,
                                "metadata": {
                                    "vid_id": row.vid_id,
                                    "subset": subset,
                                },
                                "message_list": [oe_msg]
                            }
                            data_list.append(formatted_ex)
                # these subsets don't have choices
                elif subset in ["count", "frameqa"]:
                    if self.answer_type == "open_ended" or self.answer_type == "all":
                        answer = row.answer
                        msg = dict(
                            question=question,
                            answer=str(answer),
                            style="video_short_answer",
                        )
                        msgs.append(msg)

                        if self.flat:
                            formatted_ex = {
                                "video": abs_video_path,
                                "metadata": {
                                    "vid_id": row.vid_id,
                                    "subset": subset,
                                },
                                "message_list": [msg]
                            }
                            data_list.append(formatted_ex)
                else:
                    raise ValueError(f"Unknown subset: {subset}")

                video2msgs[abs_video_path] = video2msgs.get(abs_video_path, [])
                video2msgs[abs_video_path].extend(msgs)

        if not self.flat:
            for video, msgs in video2msgs.items():
                if len(msgs) == 0: continue
                formatted_ex = {
                    "video": video,
                    "message_list": msgs,
                }
                data_list.append(formatted_ex)
        return data_list

    def format_example(self, example, rng, split: str):
        return example


class IntentQAConfig(ListDatasetConfig):
    """IntentQA Video QA dataset"""
    video_path: ClassVar[str] = join(VIDEO_DATA_HOME, "IntentQA", "videos")
    data_path: ClassVar[str] = join(VIDEO_DATA_HOME, "IntentQA")
    answer_type: str = "all"
    flat: bool = False

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The QA from the authors' GitHub; the videos (NExT-QA's) are manual"""
        from olmo.data.download_urls import fetch
        for split in ["train", "val", "test"]:
            fetch(f"https://raw.githubusercontent.com/JoseponLee/IntentQA/main/datasets/IntentQA/{split}.csv",
                  cls.data_path, f"{split}.csv")
        if videos:
            require_files([cls.video_path], "Download IntentQA's videos from "
                          "https://drive.google.com/drive/folders/17xu7AGS1VZ8m9J4MeZEzH2515I9MiAPg "
                          f"and put the mp4 files in {cls.video_path}")

    @property
    def name(self):
        return "intent_qa"

    @staticmethod
    def format_options_and_answer(answer_idx, choices):
        choice_texts = []
        correct_choice = None
        for i, choice in enumerate(choices):
            choice_texts.append(choice)
            if i == answer_idx:
                correct_choice = f"{chr(ord('A') + i)}"
        return choice_texts, correct_choice

    def build_data(self, split: str):
        assert split in ["train", "val", "test"], f"Invalid split: {split}"
        assert self.answer_type in ["open_ended", "multi_choice", "all"], f"Invalid answer type: {self.answer_type}"
        csv_path = resource_path(join(self.data_path, f"{split}.csv"))
        df = pd.read_csv(csv_path)
        data_list = []
        video2msgs = {}
        for row in df.itertuples(False):
            abs_video_path = join(self.video_path, f"{row.video_id}.mp4")
            video2msgs[abs_video_path] = video2msgs.get(abs_video_path, [])
            question = row.question

            options = [getattr(row, f'a{i}') for i in range(5)]
            answer_idx = row.answer
            # answer_idx is 0-indexed
            if answer_idx >= len(options):
                raise IndexError(f"Answer index {answer_idx} out of bounds for options {options}")
            answer = options[answer_idx]  # IntentQA uses 0-indexed answers
            if self.answer_type == "open_ended" or self.answer_type == "all":
                msg = dict(
                    question=question,
                    answer=answer,
                    style="video_short_answer"
                )
                video2msgs[abs_video_path].append(msg)
                if self.flat:
                    formatted_ex = {
                        "video": abs_video_path,
                        "metadata": {
                            "video_id": row.video_id,
                            "type": row.type,
                        },
                        "message_list": [msg]
                    }
                    data_list.append(formatted_ex)

            if self.answer_type == "multi_choice" or self.answer_type == "all":
                options, mc_answer = self.format_options_and_answer(answer_idx, options)
                msg = dict(
                    question=question,
                    options=options,
                    answer_idx=answer_idx,
                    style="video_multiple_choice"
                )
                video2msgs[abs_video_path].append(msg)

                if self.flat:
                    formatted_ex = {
                        "video": abs_video_path,
                        "metadata": {
                            "video_id": row.video_id,
                            "type": row.type,
                        },
                        "message_list": [msg]
                    }
                    data_list.append(formatted_ex)

        if not self.flat:
            for video, msgs in video2msgs.items():
                if len(msgs) == 0: continue
                formatted_ex = {
                    "video": video,
                    "message_list": msgs,
                }
                data_list.append(formatted_ex)

        return data_list

    def format_example(self, example, rng, split: str):
        return example


class PaxionConfig(ListDatasetConfig):
    """Paxion dataset"""
    ssv2_video_path: ClassVar[str] = join(VIDEO_DATA_HOME, "sth-sth-v2", "videos")
    ego4d_video_path: ClassVar[str] = join(VIDEO_DATA_HOME, "Ego4d", "ego4d_data", "v2", "full_scale")
    ego4d_clips_path: ClassVar[str] = join(VIDEO_DATA_HOME, "paxion-ego4d-clips")
    flat: bool = False
    max_per_video: Optional[int] = None
    use_extracted_clips: bool = True
    corrupt_files: ClassVar[List[str]] = ["703d550a-0a84-4bcf-9b45-e25c864ade70"]
    corrupt_clips: ClassVar[List[str]] = ["1348c9f9-fc8b-40c7-b1ab-5b6281e5d390_978.617_979.098.mp4"]
    question_templates: ClassVar[List[str]] = [  # MVBench question templates
        "What activity does the video depict?",
        "What is the action performed by the person in the video?",
        "Which one of these descriptions correctly matches the actions in the video?"
    ]

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The annotations from allenai/Molmo2-Paxion. The videos are manual: Something-Something
        v2 (sharded into `<shard>/<id>.webm` from a flat folder of the official files) and clips cut
        from Ego4D's full-scale videos by scripts/process_paxion_ego4d/extract_paxion_ego4d_clips.py"""
        home = join(VIDEO_DATA_HOME, "paxion")
        if not exists(join(home, "ssv2")):
            hf_snapshot("allenai/Molmo2-Paxion", home, n_procs)
        if not videos:
            return
        ssv2_flat = join(VIDEO_DATA_HOME, "sth-sth-v2", "20bn-something-something-v2")
        if not exists(cls.ssv2_video_path) and exists(ssv2_flat):
            # only train's annotations have the shard paths
            for rel_path in pd.read_json(join(home, "ssv2", "antonyms", "train_with_rel_path.json")).rel_vid_path:
                os.makedirs(dirname(join(cls.ssv2_video_path, rel_path)), exist_ok=True)
                shutil.move(join(ssv2_flat, basename(rel_path)), join(cls.ssv2_video_path, rel_path))
        require_files([cls.ssv2_video_path], "Download Something-Something v2 from "
                      "https://www.qualcomm.com/developer/software/something-something-v-2-dataset and "
                      f"extract its webm files to {ssv2_flat}")
        require_files([cls.ego4d_clips_path], "Download Ego4D's full-scale videos (https://ego4d-data.org/) "
                      "and cut Paxion's clips with scripts/process_paxion_ego4d/extract_paxion_ego4d_clips.py")

    @property
    def name(self):
        return "paxion"

    def build_data(self, split: str):
        assert split in ["train", "val", "test"], f"Invalid split: {split}"
        ssv2_json_path = join(VIDEO_DATA_HOME, "paxion", "ssv2", "antonyms", f"{split}_with_rel_path.json")
        ego4d_json_path = join(VIDEO_DATA_HOME, "paxion", "ego4d", "egoclip_subset_action_antonyms_train_val_test_split", f"{split}.jsonl")

        ssv2_df = pd.read_json(resource_path(ssv2_json_path))
        ego4d_df = pd.read_json(resource_path(ego4d_json_path), lines=True)

        data_list = []
        video2msgs = defaultdict(list)
        rng = random.Random(42)

        for row in ssv2_df.itertuples(False):
            abs_video_path = join(self.ssv2_video_path, row.rel_vid_path)
            question = rng.choice(self.question_templates)

            options = [row.label, row.label_action_antonym_clip_text, 'Not sure']
            # shuffle options
            options = rng.sample(options, len(options))
            answer_idx = options.index(row.label)

            msg = dict(
                question=question,
                options=options,
                answer_idx=answer_idx,
                style="video_multiple_choice"
            )

            video2msgs[(abs_video_path, None, None)].append(msg)

            if self.flat:
                formatted_ex = {
                    "video": abs_video_path,
                    "message_list": [msg]
                }
                data_list.append(formatted_ex)

        for row in ego4d_df.itertuples(False):
            if row.clip_start >= row.clip_end:
                continue
            if row.video_uid in self.corrupt_files:
                continue

            # Determine video path based on whether to use extracted clips
            if self.use_extracted_clips:
                start_time = float(row.clip_start)
                end_time = float(row.clip_end)
                clip_filename = f"{row.video_uid}_{start_time:.3f}_{end_time:.3f}.mp4"
                abs_video_path = join(self.ego4d_clips_path, clip_filename)
                if clip_filename in self.corrupt_clips:
                    continue
                video_key = (abs_video_path, None, None)
                clip_metadata = None  # No need for metadata when using extracted clips
            else:
                # Use original full video with clip timing
                abs_video_path = join(self.ego4d_video_path, f"{row.video_uid}.mp4")
                clip_metadata = {
                    "clip_start_time": row.clip_start,
                    "clip_end_time": row.clip_end,
                }
                video_key = (abs_video_path, row.clip_start, row.clip_end)

            question = rng.choice(self.question_templates)

            label = row.clip_text
            antonym = row.action_antonym_clip_text

            if isinstance(label, str) and label.startswith("#") and len(label) > 1 and not label[1].isspace():
                label = label[2:].lstrip()
            if isinstance(antonym, str) and antonym.startswith("#") and len(antonym) > 1 and not antonym[1].isspace():
                antonym = antonym[2:].lstrip()
 
            # Capitalize the first letter of label if not already
            if isinstance(label, str) and label and not label[0].isupper():
                label = label[0].upper() + label[1:] 
            if isinstance(antonym, str) and antonym and not antonym[0].isupper():
                antonym = antonym[0].upper() + antonym[1:]

            options = [label, antonym, 'Not sure']
            # shuffle options
            options = rng.sample(options, len(options))
            answer_idx = options.index(label)
            msg = dict(
                question=question,
                options=options,
                answer_idx=answer_idx,
                style="video_multiple_choice"
            )

            video2msgs[video_key].append(msg)

            if self.flat:
                formatted_ex = {
                    "video": abs_video_path,
                    "message_list": [msg]
                }
                # Only add metadata if using original video (not extracted clips)
                if clip_metadata is not None:
                    formatted_ex["metadata"] = clip_metadata
                data_list.append(formatted_ex) 
        
        if not self.flat:
            for video_start_end, msgs in video2msgs.items():
                video, start, end = video_start_end
                meta = None

                # Only include metadata if using original video (not extracted clips)
                # Check if this is an extracted clip by looking at the path
                if not video.startswith(self.ego4d_clips_path) and start is not None and end is not None:
                    meta = {
                        "clip_start_time": start,
                        "clip_end_time": end,
                    }

                if len(msgs) == 0:
                    continue
                if self.max_per_video:
                    for msg in split_into_groups(msgs, self.max_per_video):
                        formatted_ex = {
                            "video": video,
                            "message_list": msg,
                        }
                        formatted_ex.update({"metadata": meta} if meta is not None else {})
                        data_list.append(formatted_ex)
                else:
                    formatted_ex = {
                        "video": video,
                        "message_list": msgs,
                    }
                    formatted_ex.update({"metadata": meta} if meta is not None else {})
                    data_list.append(formatted_ex)

        return data_list

    def format_example(self, example, rng, split: str):
        return example


class Ego4dCachedClipsConfig(ListDatasetConfig):
    """Ego4d with cached clips extracted offline."""
    clips_path: ClassVar[str] = join(VIDEO_DATA_HOME, "ego4d-clips")
    metadata_file: ClassVar[str] = join(VIDEO_DATA_HOME, "Ego4d", "ego4d_cached_train_metadata.parquet")
    task: str = "all"
    max_per_video: Optional[int] = None

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The clips' messages from Molmo2's bucket; the clips (`<uid>_<start>_<end>_custom_clip.mp4`,
        listed in that file) are cut from Ego4D's full-scale videos by hand, see
        scripts/process_ego4d/extract_ego4d_clips.py"""
        from olmo.data.download_urls import fetch
        fetch("https://storage.googleapis.com/molmo-datasets/ego4d_cached_train_metadata.parquet",
              dirname(cls.metadata_file), basename(cls.metadata_file))
        if videos:
            require_files([cls.clips_path], "Download Ego4D's full-scale videos (https://ego4d-data.org/) "
                          "and cut the clips with scripts/process_ego4d/extract_ego4d_clips.py")

    @property
    def name(self):
        return "ego4d_all"

    def build_data(self, split: str):
        assert split in ["train", "val", "test"], f"Invalid split: {split}"
        assert self.task in ["all"], f"Invalid task: {self.task}"
        ego4d_meta = pd.read_parquet(self.metadata_file)
        ego4d_meta = ego4d_meta[~ego4d_meta["corrupt"]]
        return [
            dict(
                message_list=[{k: v for k, v in msg.items() if v is not None} for msg in row.message_list],
                video=join(self.clips_path, row.clip),
            )
            for row in ego4d_meta.itertuples(False)
        ]

    def format_example(self, example, rng, split: str):
        return example


class TVQAConfig(ListDatasetConfig):
    """TVQA dataset"""
    video_path: ClassVar[str] = join(VIDEO_DATA_HOME, "TVQA", "video-frames", "frames_hq")
    flat: bool = False
    max_per_video: Optional[int] = None
    with_subtitle: bool = False
    corrupt_files: ClassVar[List[str]] = [
        "grey_s03e15_seg02_clip_05/video_00001_00051.mp4",
        "castle_s08e08_seg02_clip_14/video_00001_00019.mp4",
    ]
    show_name_to_frame_dir: ClassVar[Dict[str, str]] = {
        "Grey's Anatomy": "grey_frames",
        "How I Met You Mother": "met_frames",
        "The Big Bang Theory": "bbt_frames",
        "House M.D.": "house_frames",
        "Castle": "castle_frames",
        "Friends": "friends_frames",
    }

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The annotations from allenai/Molmo2-TVQA; the frames are manual (see
        https://nlp.cs.unc.edu/data/jielei/tvqa/tvqa_public_html/download_tvqa.html), and their
        clips are built from them here"""
        home = join(VIDEO_DATA_HOME, "TVQA")
        if not exists(join(home, "missing_clips.txt")):
            hf_snapshot("allenai/Molmo2-TVQA", home, n_procs, ["*.jsonl", "missing_clips.txt"])
        if not videos:
            return
        require_files([cls.video_path], "Download TVQA's frames (tvqa_video_frames_fps3_hq.tar.gz, see "
                      "https://nlp.cs.unc.edu/data/jielei/tvqa/tvqa_public_html/download_tvqa.html) and "
                      f"extract them to {cls.video_path}")
        # Cut each question's clip from the frames, as `build_data` expects
        from concurrent.futures import ThreadPoolExecutor
        missing = set(x.strip() for x in read_file(join(home, "missing_clips.txt")).split("\n") if x.strip())
        jobs = set()
        for split in ["train", "val", "test_public"]:
            for row in pd.read_json(join(home, f"tvqa_{split}.jsonl"), lines=True).itertuples(False):
                start, end = [float(t) for t in row.ts.split("-")]
                if pd.isna(start) or pd.isna(end):
                    continue
                frame_dir = cls.show_name_to_frame_dir[row.show_name]
                if f"{frame_dir}/{row.vid_name}:{row.ts}" not in missing:
                    jobs.add((join(cls.video_path, frame_dir, row.vid_name), start, end))
        with ThreadPoolExecutor(n_procs) as pool:
            list(tqdm(pool.map(lambda x: save_bounded_video(*x, task_type="Episodic Reasoning"), sorted(jobs)),
                      total=len(jobs), desc="TVQA clips"))

    @property
    def name(self):
        return "tvqa_with_sub"

    def process_bounded_video(self, video_info):
        """Helper function to process a single bounded video"""
        abs_video_path, start, end = video_info
        try:
            return save_bounded_video(
                video_path=abs_video_path,
                start_time=start,
                end_time=end,
                task_type="Episodic Reasoning"
            )
        except Exception as e:
            return None

    def get_clip_subtitles(self, subtitle_df, vid_name, start, end):
        """Extract subtitles that overlap with the given time range."""
        if not self.with_subtitle:
            return []

        sub = subtitle_df.get(vid_name, [])
        if not isinstance(sub, list):
            return []

        clip_sub = {}
        for el in sub:
            try:
                # Validate subtitle structure
                if not all(key in el for key in ['start', 'end', 'text']):
                    continue

                sub_start, sub_end = float(el['start']), float(el['end'])

                # Check for overlap: two intervals overlap if neither ends before the other starts
                if not (sub_end <= start or sub_start >= end):
                    clip_sub[(sub_start-start, sub_end-start)] = el['text']

            except (ValueError, TypeError, KeyError):
                continue

        return clip_sub

    def build_data(self, split: str):
        assert split in ["train", "val", "test"], f"Invalid split: {split}"
        if split == "test":
            split = "test_public"
        show_name_to_frame_dir_map = {
            "Grey's Anatomy": "grey_frames",
            "How I Met You Mother": "met_frames",
            "The Big Bang Theory": "bbt_frames",
            "House M.D.": "house_frames",
            "Castle": "castle_frames",
            "Friends": "friends_frames",
        }
        json_path = join(VIDEO_DATA_HOME, "TVQA", f"tvqa_{split}.jsonl")
        df = pd.read_json(resource_path(dirname(json_path), basename(json_path)), lines=True)
        if self.with_subtitle:
            subtitle_json_path = join(VIDEO_DATA_HOME, "TVQA", "tvqa_preprocessed_subtitles.jsonl")
            subtitle_df = pd.read_json(resource_path(dirname(subtitle_json_path), basename(subtitle_json_path)), lines=True)
            subtitle_df = subtitle_df.set_index("vid_name")
            subtitle_df = subtitle_df['sub'].to_dict()

        # FIXME it would be better to do this with an offline scripts then caching it in `load`
        video_infos = []
        valid_rows = []
        missing_clip_f = join(VIDEO_DATA_HOME, "TVQA", f"missing_clips.txt")
        generate_clips = not file_exists(missing_clip_f)
        if generate_clips:
            missing_clips = set()
            log.info("TVQA Clips will be re-generated")
        else:
            log.info("TVQA Clips are pre-built")
            with open(resource_path(missing_clip_f), 'r') as f:
                missing_clips = set(x.strip() for x in f.read().split("\n") if x.strip())

        for row in df.itertuples(False):
            abs_video_path = join(self.video_path, show_name_to_frame_dir_map[row.show_name], f"{row.vid_name}")
            start, end = [float(t) for t in row.ts.split("-")]
            if pd.isna(start) or pd.isna(end):
                continue
            
            video_infos.append((abs_video_path, start, end))
            valid_rows.append(row)

        ###################################################################### 
        # This is only necessary to run only once to cache the processed videos.
        # Process all bounded videos using ThreadPoolExecutor
        ######################################################################
        # import concurrent.futures
        # from concurrent.futures import ThreadPoolExecutor
        # logging.info(f"Processing {len(video_infos)} bounded videos using 64 threads...")
        # with ThreadPoolExecutor(max_workers=64) as executor:
        #     # Submit all jobs
        #     future_to_info = {
        #         executor.submit(self.process_bounded_video, info): info 
        #         for info in video_infos
        #     }
        #     processed_videos = {}
        #     with tqdm(total=len(future_to_info), desc="Processing bounded videos") as pbar:
        #         for future in concurrent.futures.as_completed(future_to_info):
        #             info = future_to_info[future]
        #             result = future.result()
        #             if result is not None:
        #                 processed_videos[info] = result
        #             pbar.update(1)
        ######################################################################

        data_list = []
        video2msgs = {}
        video2meta = {}
        corrupt = 0
        for i, row in enumerate(valid_rows):
            abs_video_path = join(self.video_path, show_name_to_frame_dir_map[row.show_name], f"{row.vid_name}")

            start, end = [float(t) for t in row.ts.split("-")]
            video_info = (abs_video_path, start, end)
            path = Path(abs_video_path)
            clip_key = f"{path.parent.name}/{path.name}:{row.ts}"
            if generate_clips:
                try:
                    abs_video_path = save_bounded_video(
                        video_path=abs_video_path,
                        start_time=start,
                        end_time=end,
                        task_type="Episodic Reasoning"
                    )
                except Exception as e:
                    abs_video_path = None
                    missing_clips.add(clip_key)
            else:
                # Assume the video has already been generated
                if clip_key in missing_clips:
                    abs_video_path = None
                else:
                    fps = 3  # As specified in the frames directory name
                    start_frame = int(start * fps) + 1  # +1 because frames start at 1
                    end_frame = int(end * fps)
                    abs_video_path = os.path.join(abs_video_path, f"video_{start_frame:05d}_{end_frame:05d}.mp4")

            if abs_video_path is None:
                corrupt += 1
                continue

            path = Path(abs_video_path)
            video_key = f"{path.parent.name}/{path.name}"
            if video_key in self.corrupt_files:
                corrupt += 1
                continue

            ######################################################################
            # This is only necessary to run once to find the corrupt videos.
            # try:
            #     _ = iio.immeta(abs_video_path)
            # except Exception as e:
            #     logging.error(f"Error reading video metadata for {abs_video_path}: {e}")
            #     with open("bad_videos.txt", "a") as f:
            #         f.write(f"{abs_video_path}\n")
            #     continue 
            ######################################################################

            video2msgs[abs_video_path] = video2msgs.get(abs_video_path, [])
            video2meta[abs_video_path] = video2meta.get(abs_video_path, {})

            question = row.q

            options = [getattr(row, f'a{i}') for i in range(5)]
            answer_idx = row.answer_idx
            if answer_idx >= len(options):
                raise IndexError(f"Answer index {answer_idx} out of bounds for options {options}")

            style = "video_multiple_choice"

            if self.with_subtitle:
                clip_sub = self.get_clip_subtitles(subtitle_df, row.vid_name, start, end)
                if clip_sub:
                    style = "video_multiple_choice_w_subtitle"

            msg = dict(
                question=question,
                answer_idx=answer_idx,
                options=options,
                style=style
            )

            if self.flat:
                formatted_ex = {
                    "video": abs_video_path,
                    "metadata": video2meta[abs_video_path],
                    "message_list": [msg]
                }
                if self.with_subtitle and clip_sub:
                    formatted_ex["subtitle"] = clip_sub
                data_list.append(formatted_ex)
            else:
                video2msgs[abs_video_path].append(msg)
                video2meta[abs_video_path].update(
                    {
                        "show_name": row.show_name,
                        "ts"       : row.ts,
                    }
                )
                if self.with_subtitle and clip_sub:
                    video2meta[abs_video_path]["subtitle"] = clip_sub

        if get_global_rank() == 0:
            log.warning(f"Skipped {corrupt} corrupt TVQA videos.")

        if not self.flat:
            for video, msgs in video2msgs.items():
                if len(msgs) == 0:
                    continue
                subtitle = video2meta[video].get("subtitle", None)
                if self.max_per_video:
                    for msg in split_into_groups(msgs, self.max_per_video):
                        formatted_ex = {
                            "video": video,
                            "metadata": video2meta[video],
                            "message_list": msg,
                        }
                        if subtitle:
                            formatted_ex["subtitle"] = subtitle
                        data_list.append(formatted_ex)
                else:
                    formatted_ex = {
                        "video": video,
                        "metadata": video2meta[video],
                        "message_list": msgs,
                    }
                    if subtitle:
                        formatted_ex["subtitle"] = subtitle
                    data_list.append(formatted_ex)

        if generate_clips:
            if get_global_rank() == 0:
                log.info("Caching missing clips data")
                write_file(dirname(missing_clip_f), basename(missing_clip_f),
                           "\n".join(missing_clips), True)
        return data_list

    def format_example(self, example, rng, split: str):
        return example


class VideoLocalizedNarrativesConfig(ListDatasetConfig):
    """Video Localized Narratives dataset"""
    video_path: ClassVar[str] = join(VIDEO_DATA_HOME, "oops/oops_video_transformed")
    oops_path: ClassVar[str] = join(VIDEO_DATA_HOME, "oops/oops_video")
    flat: bool = False
    answer_type: str = "open_ended"

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The QA from Google's release; the Oops videos are manual. They are linked as
        `oops_video_transformed/<split>/<annotation index>.mp4`, since their names hold characters
        some storage backends handle badly"""
        from olmo.data.download_urls import fetch
        home = join(VIDEO_DATA_HOME, "video-localized-narratives")
        fetch("https://storage.googleapis.com/video-localized-narratives/videoqa.zip", home, "videoqa")
        if not videos:
            return
        require_files([join(cls.oops_path, "train"), join(cls.oops_path, "val")],
                      f"Download the Oops videos (https://oops.cs.columbia.edu/data/) to {cls.oops_path}/<split>/")
        for split in ["train", "val"]:
            annotations = read_json(join(home, "videoqa", "text_output", f"oops_{split}", "qa_text_output.json"))["annotations"]
            os.makedirs(join(cls.video_path, split), exist_ok=True)
            for key, ex in annotations.items():
                link = join(cls.video_path, cls.transformed_name(split, key))
                if not os.path.lexists(link):
                    os.symlink(join(cls.oops_path, ex["video_name"] + ".mp4"), link)

    @staticmethod
    def transformed_name(split, key):
        return f"{split}/{int(key):06d}.mp4"

    @property
    def name(self):
        return "video_localized_narratives"

    def build_data(self, split: str):
        assert split in ["train", "val"], f"Invalid split: {split}"
        data_list = []
        json_path = join(VIDEO_DATA_HOME, f"video-localized-narratives/videoqa/text_output/oops_{split}/qa_text_output.json")
        data = pd.read_json(resource_path(dirname(json_path), basename(json_path)))
        for key, ex in data['annotations'].items():
            video_path = join(self.video_path, self.transformed_name(split, key))
            qa_pairs = ex['qa_pairs']
            msgs = []
            for q in qa_pairs:
                question = q['raw_question']
                answer = q['raw_answer']
                msg = dict(
                    question=question,
                    answer=answer,
                    style="video_short_answer"
                )
                msgs.append(msg)
                if self.flat:
                    formatted_ex = {
                        "video": video_path,
                        "metadata": {
                            "video_name": ex['video_name'],
                            "question_id": q['question_id'],
                        },
                        "message_list": [msg]
                    }
                    data_list.append(formatted_ex)
            if not self.flat:
                if len(msgs) == 0: continue
                formatted_ex = {
                    "video": video_path,
                    "message_list": msgs,
                    "metadata": {
                        "video_name": ex['video_name'],
                    }
                }
                data_list.append(formatted_ex)
        return data_list

    def format_example(self, example, rng, split: str):
        return example


class VideoLocalizedNarrativesCaptionHfConfig(BaseDatasetConfig):

    @classmethod
    def download(cls, n_procs=1, videos=True):
        VideoLocalizedNarrativesCaptionHf.download(n_procs, videos)

    @property
    def name(self):
        return "video_localized_narratives_caption"

    def build(self, split: str) -> 'VideoLocalizedNarrativesCaptionHf':
        return VideoLocalizedNarrativesCaptionHf(split)


class VideoLocalizedNarrativesCaptionHf(Dataset):
    """Video Localized Narratives dataset"""

    oops_video_path = "oops/oops_video"
    kinetics_video_path = "kinetics/kinetics700"
    uvo_sparse_video_path = "UVO/uvo_videos_sparse"
    uvo_dense_video_path = "UVO/uvo_videos_dense"
    ovis_video_path = "OVIS/train_mp4_5fps"

    kinetics_corrupt_files = set([
        'ixQrfusr6k8_000001_000011'
    ])
    @staticmethod
    def normalize_label(s: str) -> str:
        # Normalize Unicode, convert weird spaces to regular spaces, collapse runs
        s = unicodedata.normalize("NFKC", s)
        s = s.replace("\u00A0", " ").replace("\u2009", " ").replace("\u202F", " ")
        s = re.sub(r"\s+", " ", s.strip())
        return s

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The captions from allenai/Molmo2-VideoLocalizedNarrativesCaptionHf; the videos (Oops,
        Kinetics-700, UVO and OVIS) are manual"""
        home = join(VIDEO_DATA_HOME, "video-localized-narratives")
        if not exists(join(home, "hf_dataset")):
            hf_snapshot("allenai/Molmo2-VideoLocalizedNarrativesCaptionHf", home, n_procs, ["hf_dataset/*"])
        if videos:
            require_files(
                [join(VIDEO_DATA_HOME, x) for x in [join(cls.oops_video_path, "train"), join(cls.kinetics_video_path, "train"),
                                                    cls.uvo_sparse_video_path, cls.uvo_dense_video_path, cls.ovis_video_path]],
                "Download the videos: Oops (https://oops.cs.columbia.edu/data/), Kinetics-700 (see "
                "Kinetics710Config), UVO (https://sites.google.com/view/unidentified-video-object) and "
                "OVIS (https://songbai.site/ovis/, as 5 fps mp4s)")

    def __init__(self, split):
        assert split in ["train"], f"Invalid split: {split}"
        self.data = HfDataset.load_from_disk(
            join(VIDEO_DATA_HOME, "video-localized-narratives", "hf_dataset"))

    def __len__(self):
        return len(self.data)

    def get(self, item, rng):
        ex = self.data[item]
        messages = [dict(text=c, object=a.lower(), style="video_object_caption")
                    for c, a in zip(ex['captions'], ex["actor_names"])]
        return dict(
            video=join(VIDEO_DATA_HOME, ex["video"]),
            message_list=messages,
            metadata=dict(id=ex["id"])
        )


class CountixConfig(ListDatasetConfig):
    """Countix dataset"""
    kinetics_video_path: ClassVar = join(VIDEO_DATA_HOME, "kinetics/kinetics700")
    kinetics_corrupt_files: ClassVar = ['ixQrfusr6k8_000001_000011']
    answer_format: str = "oe"

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The counts from allenai/Molmo2-Countix; the videos are Kinetics-700's, see Kinetics710Config"""
        if not exists(join(cls.kinetics_video_path, "countix_train_mapped.csv")):
            hf_snapshot("allenai/Molmo2-Countix", cls.kinetics_video_path, n_procs,
                        ["countix_train_mapped.csv", "class_to_question.json"])
        if videos:
            Kinetics710Config.download(n_procs)

    @property
    def name(self):
        return "countix_oe"

    def build(self, split: str):
        assert split in ["train"], f"Invalid split: {split}"
        data_list = []
        csv_path = join(self.kinetics_video_path, f"countix_train_mapped.csv")
        data = pd.read_csv(resource_path(dirname(csv_path), basename(csv_path)))
        question_template = json.loads(read_file(
            join(self.kinetics_video_path, "class_to_question.json"), "r"
        ))
        return Countix(data, self.answer_format, question_template, self.kinetics_video_path)


@dataclasses.dataclass
class Countix(Dataset):
    """Countix dataset"""
    data: List
    answer_format: str
    question_template: Dict
    kinetics_video_path: str

    @staticmethod
    def generate_consecutive_options(correct, min_val=1):
        # pick an offset from -3 to 0, but clamp so that start >= min_val
        possible_offsets = [o for o in range(-3, 1) if correct + o >= min_val]
        start_offset = random.choice(possible_offsets)
        start = correct + start_offset

        options = [start + i for i in range(4)]
        return options

    def __len__(self):
        return len(self.data)

    def get(self, item, rng):
        row = self.data.iloc[item]
        video_path = join(self.kinetics_video_path, row['video_path'])
        action = row['class']
        question = rng.choice(self.question_template[action])
        count = row['count']

        if self.answer_format == "oe":
            msg = dict(
                question=question,
                answer=str(count),
                style="video_short_answer"
            )
        else:
            options = self.generate_consecutive_options(count, min_val=1)
            answer_idx = options.index(count)
            msg = dict(
                question=question,
                options=options,
                answer_idx=answer_idx,
                style="video_multiple_choice"
            )
        formatted_ex = {
            "video"       : video_path,
            "message_list": [msg]
        }
        return formatted_ex


class RoadTextVQAConfig(ListDatasetConfig):
    """RoadText Video QA dataset"""
    video_path: ClassVar[str] = join(VIDEO_DATA_HOME, "RoadTextVQA", "videos")
    flat: bool = False
    answer_type: str = "open_ended"

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The QA from the authors' site; the videos (their videos.zip) are manual"""
        from olmo.data.download_urls import fetch
        for split in ["train", "val", "test"]:
            # the authors' site (cvit.iiit.ac.in) is down, so these come from the Wayback Machine
            fetch(f"https://web.archive.org/web/20260322022946id_/https://cvit.iiit.ac.in/images/datasets/RoadTextVQA/{split}.json",
                  dirname(cls.video_path), f"{split}.json", f"{split}.json")
        if videos:
            require_files([cls.video_path], "Download the RoadTextVQA videos (see "
                          f"https://github.com/georg3tom/RoadtextVQA) to {cls.video_path}")

    @property
    def name(self):
        return "road_text_vqa"

    def build_data(self, split: str):
        assert split in ["train", "val", "test"], f"Invalid split: {split}"
        data_list = []
        json_path = join(VIDEO_DATA_HOME, "RoadTextVQA", f"{split}.json")
        data = json.loads(read_file(json_path, "r"))
        video2msgs = {}
        for ex in data['data']:
            video_path = join(self.video_path, ex['video'])
            video2msgs[video_path] = video2msgs.get(video_path, [])
            question = ex['question']
            msg = dict(
                question=question,
                answer=ex["answer"],
                style="video_short_answer"
            )
            video2msgs[video_path].append(msg)
            if self.flat:
                formatted_ex = {
                    "video": video_path,
                    "metadata": {
                        "questionId": ex['questionId'],
                        "answer": ex['answer']
                    },
                    "message_list": [msg]
                }
                data_list.append(formatted_ex)
        if not self.flat:
            for video, msgs in video2msgs.items():
                if len(msgs) == 0: continue
                formatted_ex = {
                    "video": video,
                    "message_list": msgs,
                }
                data_list.append(formatted_ex)
        return data_list

    def format_example(self, ex, rng, split: str):
        message_list = []
        for msg in ex['message_list']:
            message_list.append(dict(msg, answer=rng.choice(msg['answer'])))
        return dict(ex, message_list=message_list)


class CinepileHfConfig(BaseDatasetConfig):
    with_subtitle: bool = False

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The QA from allenai/Molmo2-cinepile (CinePile's grouped by clip, for the clips we have);
        the clips are manual, from YouTube"""
        hf_dir = join(VIDEO_DATA_HOME, "cinepile", "hf_dataset")
        if not exists(join(hf_dir, "dataset_dict.json")):
            hf_snapshot("allenai/Molmo2-cinepile", hf_dir, n_procs)
        if videos:
            video_path = join(VIDEO_DATA_HOME, "cinepile", "videos")
            require_files([video_path], f"Download CinePile's clips (yt_clip_link in its examples) from YouTube "
                          f"as {video_path}/<video_id>/<video_id>.mp4")

    @property
    def name(self):
        return "cinepile_with_sub"

    def build(self, split: str) -> 'CinepileHf':
        return CinepileHf(split, with_subtitle=self.with_subtitle)


class CinepileHf(Dataset):
    """Cinepile Video QA dataset saved in HF form for faster loading times"""
    video_path = join(VIDEO_DATA_HOME, "cinepile", "videos")

    def __init__(
        self,
        split,
        with_subtitle: bool = False
    ):
        assert split in ["train", "test"], f"Invalid split: {split}"
        self.with_subtitle = with_subtitle
        self.data = datasets.load_from_disk(
            join(VIDEO_DATA_HOME, "cinepile", f"hf_dataset"),
            keep_in_memory=False
        )[split]

    def __len__(self):
        return len(self.data)

    def get(self, item, rng):
        ex = self.data[item]
        abs_video_path = join(self.video_path, ex['video_id'], f"{ex['video_id']}.mp4")

        out = dict(
            video=abs_video_path,
            metadata=dict(video_id=ex['video_id'], movie_name=ex["movie_name"]),
        )
        style = "video_multiple_choice"
        if self.with_subtitle:
            subtitle = ex.get('subtitles', '')
            if subtitle:
                out["subtitle"] = subtitle.replace('<subtitle> ', '').strip()
                style = "video_multiple_choice_w_subtitle"

        messages = []
        for row in ex["examples"]:
            question = row['question']
            answer = row['answer_key']
            options = row['choices']
            answer_idx = row['answer_key_position']
            if answer_idx >= len(options):
                raise IndexError(f"Answer index {answer_idx} out of bounds for options {options}")
            assert answer == options[answer_idx]
            messages.append(dict(
                question=question,
                answer_idx=answer_idx,
                options=options,
                style=style
            ))
        out["message_list"] = messages
        return out


def generate_action_localization_qa(segments):
    return None, None, []
    action_locate_templates = [
        "In the given video, when does the action '{action}' take place?",
        "During which part of the video does the action '{action}' occur?",
        "Can you identify when the action '{action}' happens in the video?",
        "At what moment in the video does the action '{action}' occur?",
        "When in the video sequence do we observe the action '{action}'?"
    ]
    ALL = "Throughout the entire video."
    START = "At the beginning of the video."
    END = "At the end of the video."
    MIDDLE = "In the middle of the video."

    message_list = []
    N = len(segments)
    if N > 0:
        clip_start = min([s[0] for s in segments])
        clip_end = max([s[1] for s in segments])

        if N == 1:
            action = segments[0][2]
            correct = ALL
            options = [ALL, START, END, MIDDLE]
            random.shuffle(options)
            answer_idx = options.index(correct)
            message_list.append(dict(
                question=random.choice(action_locate_templates).format(action=action),
                options=options,
                answer_idx=answer_idx,
                style="video_multiple_choice"
            ))
        else:
            action_to_time = {}
            for i, (s, e, a) in enumerate(segments):
                if a not in action_to_time:
                    action_to_time[a] = []
                action_to_time[a].append((i, s, e))
            for action, times in action_to_time.items():
                idxs = [i for i, _, _ in times]
                # thirds by index
                t1 = N / 3.0
                t2 = 2.0 * N / 3.0

                start_cnt = sum(i < t1 for i in idxs)
                middle_cnt = sum(t1 <= i < t2 for i in idxs)
                end_cnt = sum(i >= t2 for i in idxs)

                if start_cnt > 0 and middle_cnt == 0 and end_cnt == 0:
                    correct = START
                elif start_cnt == 0 and middle_cnt == 0 and end_cnt > 0:
                    correct = END
                elif start_cnt == 0 and middle_cnt > 0 and end_cnt == 0:
                    correct = MIDDLE
                elif start_cnt > 0 and middle_cnt > 0 and end_cnt > 0:
                    correct = ALL
                else:
                    # skip this action if it doesn't meet simple rules
                    continue

                options = [ALL, START, END, MIDDLE]
                random.shuffle(options)
                answer_idx = options.index(correct)
                message_list.append(dict(
                    question=random.choice(action_locate_templates).format(action=action),
                    options=options,
                    answer_idx=answer_idx,
                    style="video_multiple_choice"
                ))

        return clip_start, clip_end, message_list
    else:
        return None, None, []


class Youcook2Config(ListDatasetConfig):
    """YouCook2 dataset"""
    video_path: ClassVar[str] = join(VIDEO_DATA_HOME, "youcook2", "videos")
    flat: bool = False
    task: str = "caption_clip"
    max_per_video: Optional[int] = None
    qa_format: bool = False
    templates: ClassVar[List[str]] = [
        "What action is being performed?",
        "What action is occurring?",
        "What activity does the video depict?"
    ]

    # segments whose clips fail to decode
    corrupt_segments: ClassVar[List[Dict]] = [
        {"video_id": "UB1_MNpdvgs", "metadata": {"clip_end_time": 613, "clip_start_time": 595}},
        {"video_id": "UB1_MNpdvgs", "metadata": {"clip_end_time": 635, "clip_start_time": 624}},
    ]

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The annotations from the authors' site; the videos (from YouTube) are manual"""
        from olmo.data.download_urls import fetch
        fetch("http://youcook2.eecs.umich.edu/static/YouCookII/youcookii_annotations_trainval.tar.gz",
              dirname(cls.video_path), "youcookii_annotations_trainval.json")
        if videos:
            require_files([cls.video_path], "Download the YouCook2 videos (see "
                          f"http://youcook2.eecs.umich.edu/download) to {cls.video_path}/<id>.<mp4|mkv|webm>")

    @property
    def name(self):
        return "youcook2_all_qa"

    def build_data(self, split: str):
        """
        Args:
            split (str): Dataset split to use. Must be one of ["train", "validation", "test"].
        """
        assert split in ["train", "validation", "test"], f"Invalid split: {split}"
        json_path = join(VIDEO_DATA_HOME, "youcook2", f"youcookii_annotations_trainval.json")
        data = pd.read_json(resource_path(json_path))
        corrupt = pd.DataFrame(self.corrupt_segments)
        corrupt = corrupt.groupby("video_id")
        corrupt_video_ids = corrupt.groups.keys()

        all_files_f = join(VIDEO_DATA_HOME, "youcook2", "all_videos.json")
        if file_exists(all_files_f):
            log.info(f"Using cached filelist {all_files_f}")
            with open(resource_path(all_files_f)) as f:
                all_videos = set(json.load(f))
        else:
            all_videos = list(list_directory(self.video_path, recurse=True, include_files=True, include_dirs=False))
            all_videos = [relpath(x, self.video_path) for x in all_videos]
            if get_global_rank() == 0:
                log.info(f"Saving filelist to {all_files_f}")
                write_file(all_files_f, None, json.dumps(all_videos), True)

        data_list = []
        video2msgs = defaultdict(list)

        skipped = 0
        for video_id, v in data['database'].items():
            if split not in v['subset']:
                continue
            for ext in [".mkv", ".mp4", ".webm"]:
                if f"{video_id}{ext}" in all_videos:
                    break
            else:
                skipped += 1
                continue

            abs_video_path = join(self.video_path, f"{video_id}{ext}")
            segments = []
            complete = video_id not in corrupt_video_ids
            for ann in v['annotations']:
                segment = ann.get('segment', None)
                if segment is None:
                    continue
                if segment[1] <= segment[0]:
                    complete = False
                    continue
                start, end = segment
                sentence = ann['sentence']+"."
                segments.append((start, end, sentence))

                if self.task in ["caption_clip", "all"]:
                    if self.qa_format:
                        msg = dict(
                            question=self.templates,
                            answer=sentence,
                            style="youcook2_label"
                        )
                    else:
                        msg = dict(
                            text=sentence,
                            style="video_short_caption"
                        )
                    meta = {
                        "clip_start_time": start,
                        "clip_end_time": end,
                    }
                    is_corrupt = False
                    if video_id in corrupt_video_ids:
                        corrupt_group = corrupt.get_group(video_id)
                        if meta in corrupt_group['metadata'].values:
                            is_corrupt = True

                    if not is_corrupt:
                        video2msgs[(abs_video_path, start, end)].append(msg)
                        if self.flat:
                            formatted_ex = {
                                "video": abs_video_path,
                                "message_list": [msg]
                            }
                            formatted_ex.update({"metadata": meta})
                            data_list.append(formatted_ex)

                if self.task in ["caption_start_end", "all"]:
                    msg = dict(
                        start_time=start,
                        end_time=end,
                        text=sentence,
                        style="video_clip_short_caption_start_end"
                    )
                    video2msgs[(abs_video_path, None, None)].append(msg)
                    if self.flat:
                        formatted_ex = {
                            "video": abs_video_path,
                            "message_list": [msg]
                        }
                        data_list.append(formatted_ex)

        if get_global_rank() == 0:
            log.warning(f"Skipped {skipped}/{skipped+len(data['database'])} missing Youcook2 videos.")

        if not self.flat:
            for video_start_end, msgs in video2msgs.items():
                video, start, end = video_start_end
                meta = None
                if start is not None and end is not None:
                    meta = {
                        "clip_start_time": start,
                        "clip_end_time": end,
                    }
                if len(msgs) == 0:
                    continue
                if self.max_per_video:
                    for msg in split_into_groups(msgs, self.max_per_video):
                        formatted_ex = {
                            "video": video,
                            "message_list": msg,
                        }
                        formatted_ex.update({"metadata": meta} if meta is not None else {})
                        data_list.append(formatted_ex)
                else:
                    formatted_ex = {
                        "video": video,
                        "message_list": msgs,
                    }
                    formatted_ex.update({"metadata": meta} if meta is not None else {})
                    data_list.append(formatted_ex)

        return data_list

    def format_example(self, example, rng, split: str):
        message_list = []
        for msg in example["message_list"]:
            if "question" in msg:
                message_list.append(dict(msg, question=rng.choice(msg["question"])))
            else:
                message_list.append(msg)
        return dict(example, message_list=message_list)


class COINConfig(ListDatasetConfig):
    """COIN dataset"""
    video_path: ClassVar[str] = join(VIDEO_DATA_HOME, "coin", "videos")
    flat: bool = False
    task: str = "caption_clip"
    max_per_video: Optional[int] = None
    qa_format: bool = False
    action_templates: ClassVar[List[str]] = [
        "What action is being performed?",
        "What action is occurring?",
        "What activity does the video depict?"
    ]

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The annotations from the authors' GitHub and the clips that fail to decode from Molmo2's
        bucket; the videos (from YouTube) are manual"""
        from olmo.data.download_urls import fetch
        home = dirname(cls.video_path)
        fetch("https://raw.githubusercontent.com/coin-dataset/annotations/master/COIN.json", home, "COIN.json")
        fetch("https://storage.googleapis.com/molmo-datasets/coin_corrupt.parquet", home, "coin_corrupt.parquet")
        if videos:
            require_files([cls.video_path], "Download the COIN videos (see https://github.com/coin-dataset/annotations) "
                          f"to {cls.video_path}/<id>.<mp4|mkv|webm>")

    @property
    def name(self):
        return "coin_all_qa"

    def build_data(self, split: str):
        assert split in ["train", "test"], f"Invalid split: {split}"
        json_path = join(VIDEO_DATA_HOME, "coin", f"COIN.json")
        data = json.load(open(resource_path(json_path)))
        corrupt = pd.read_parquet(join(VIDEO_DATA_HOME, "coin", "coin_corrupt.parquet"))
        corrupt = corrupt.groupby("video_id")
        corrupt_video_ids = corrupt.groups.keys()

        data_list = []
        video2msgs = defaultdict(list)
        extensions_file = join(VIDEO_DATA_HOME, "coin", "file_extensions.json")
        if file_exists(extensions_file):
            precomputed_extensions = True
            with open(resource_path(extensions_file), "r") as f:
                extensions = json.load(f)
        else:
            precomputed_extensions = False
            extensions = {}
        skipped = 0

        for video_id, v in data['database'].items():
            if split not in v['subset']:
                continue
            if precomputed_extensions:
                ex = extensions[video_id]
                if ex is None:
                    skipped += 1
                    continue
                else:
                    abs_video_path = join(self.video_path, f"{video_id}{ex}")
            else:
                for ext in [".mkv", ".mp4", ".webm"]:
                    abs_video_path = join(self.video_path, f"{video_id}{ext}")
                    if file_exists(abs_video_path):
                        extensions[video_id] = ext
                        break
                else:
                    extensions[video_id] = None
                    skipped += 1
                    continue

            segments = []
            complete = video_id not in corrupt_video_ids
            for ann in v['annotation']:
                segment = ann.get('segment', None)
                if segment is None:
                    continue
                if segment[1] <= segment[0]:
                    complete = False
                    continue
                start, end = segment
                segments.append((start, end, ann['label']))

                if self.task in ["caption_clip", "all"]:

                    meta = {
                        "clip_start_time": segment[0],
                        "clip_end_time": segment[1],
                    }
                    if video_id in corrupt_video_ids:
                        corrupt_group = corrupt.get_group(video_id)
                        if meta in corrupt_group['metadata'].values:
                            continue

                    if self.flat:
                        formatted_ex = {
                            "video": abs_video_path,
                            "meta": {
                                "clip_start_time": start,
                                "clip_end_time": end,
                            },
                            "message_list": [ann['label']]
                        }
                        data_list.append(formatted_ex)
                    else:
                        video2msgs[(abs_video_path, start, end)].append(ann['label'])

        if get_global_rank() == 0:
            log.warning(f"Skipped {skipped}/{skipped + len(data['database'])} missing COIN videos.")

        if not self.flat:
            for video_start_end, msgs in video2msgs.items():
                video, start, end = video_start_end
                if len(msgs) == 0:
                    continue
                if self.max_per_video:
                    for msg in split_into_groups(msgs, self.max_per_video):
                        formatted_ex = {
                            "video": video,
                            "metadata": {
                                "clip_start_time": start,
                                "clip_end_time": end,
                            },
                            "message_list": msg,
                        }
                        data_list.append(formatted_ex)
                else:
                    formatted_ex = {
                        "video": video,
                        "metadata": {
                            "clip_start_time": start,
                            "clip_end_time": end,
                        },
                        "message_list": msgs,
                    }
                    data_list.append(formatted_ex)

        if get_global_rank() == 0 and not precomputed_extensions:
            log.info("Caching file extensions")
            write_file(join(VIDEO_DATA_HOME, "coin"), "file_extensions.json", json.dumps(extensions), save_overwrite=False)
        return data_list

    def format_example(self, example, rng, split: str):
        message_list = []
        for caption in example["message_list"]:
            if self.qa_format:
                msg = dict(
                    question=rng.choice(self.action_templates),
                    answer=caption,
                    style="coin_label"
                )
            else:
                msg = dict(text=caption, style="coin_label")
            message_list.append(msg)
        return dict(example, message_list=message_list)


class SportsQAConfig(ListDatasetConfig):
    video_path: ClassVar[str] = join(VIDEO_DATA_HOME, "SportsQA")
    max_per_video: Optional[int] = None
    flat: bool = False

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The QA from the authors' figshare and the videos from HopLeeTop/Sports-QA"""
        from olmo.data.download_urls import fetch
        fetch("https://ndownloader.figshare.com/files/57448480", cls.video_path, "meta-data", "meta-data.zip")
        if videos and not exists(join(cls.video_path, "fg")):
            hf_snapshot("HopLeeTop/Sports-QA", cls.video_path, n_procs, ["*.zip"])
            extract_zips(cls.video_path)
            # FineGym's clips come in five zips but are read from one folder
            os.makedirs(join(cls.video_path, "fg"), exist_ok=True)
            for part in sorted(os.listdir(cls.video_path)):
                if part.startswith("finegym_"):
                    for name in os.listdir(join(cls.video_path, part)):
                        os.replace(join(cls.video_path, part, name), join(cls.video_path, "fg", name))
                    os.rmdir(join(cls.video_path, part))

    @property
    def name(self):
        return "sportsqa_oe"

    def build_data(self, split: str):
        assert split in ["train", "val", "test"], f"Invalid split: {split}"
        json_path = join(VIDEO_DATA_HOME, "SportsQA", "meta-data", f"{split}.json")
        df = pd.read_json(resource_path(dirname(json_path), basename(json_path)))
        data_list = []
        video2msgs = {}

        all_files_f = join(VIDEO_DATA_HOME, "SportsQA", "all_videos.json")
        if file_exists(all_files_f):
            log.info(f"Using cached filelist {all_files_f}")
            with open(resource_path(all_files_f)) as f:
                all_files = json.load(f)
        else:
            video_files = list_directory(self.video_path, recurse=True, include_files=True, include_dirs=False)
            all_files = [relpath(el, self.video_path) for el in video_files]
            if get_global_rank() == 0:
                log.info(f"Saving filelist to {all_files_f}")
                write_file(all_files_f, None, json.dumps(all_files), True)
        all_files = set(all_files)

        skipped = 0
        for _, row in df.iterrows():
            video_id = row['video']
            for ext in [".avi", ".mp4", ".webm"]:
                if f"{video_id}{ext}" in all_files:
                    abs_video_path = join(self.video_path, f"{video_id}{ext}")
                    break
            else:
                skipped += 1
                continue

            video2msgs[abs_video_path] = video2msgs.get(abs_video_path, [])
            question = row['question']
            answer = row['answer']

            msg = dict(
                question=question,
                answer=answer,
                style="video_short_answer"
            )
            video2msgs[abs_video_path].append(msg)

            if self.flat:
                formatted_ex = {
                    "video": abs_video_path,
                    "message_list": [msg]
                }
                data_list.append(formatted_ex)

        if not self.flat:
            for video, msgs in video2msgs.items():
                if self.max_per_video:
                    for msg in split_into_groups(msgs, self.max_per_video):
                        formatted_ex = {
                            "video": video,
                            "message_list": msg,
                        }
                        data_list.append(formatted_ex)
                else:
                    formatted_ex = {
                        "video": video,
                        "message_list": msgs,
                    }
                    data_list.append(formatted_ex)
        return data_list

    def format_example(self, example, rng, split: str):
        return example


class Kinetics710Config(ListDatasetConfig):
    root_path: ClassVar[str] = join(VIDEO_DATA_HOME, "kinetics")
    flat: bool = False
    max_per_video: Optional[int] = None
    qa_format: bool = False

    templates: ClassVar[List[str]] = [
        "What action is being performed?",
        "What is the person doing?",
        "What action is the person taking?"
        "What activity does the video depict?"
    ]

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The videos that fail to decode come from Molmo2's bucket. The videos
        (`kinetics{600,700}/<split>/<label>/<id>.mp4`, see https://github.com/cvdfoundation/kinetics-dataset)
        and Kinetics-710's label maps and lists (`kinetics710/`, from UniFormerV2's
        https://drive.google.com/drive/folders/17VB-XdF3Kfr9ORmnGyXCxTMs86n0L4QL) are manual"""
        from olmo.data.download_urls import fetch
        fetch("https://storage.googleapis.com/molmo-datasets/kinetics_corrupt.parquet", cls.root_path, "kinetics_corrupt.parquet")
        k710 = join(cls.root_path, "kinetics710")
        require_files(
            [join(k710, x) for x in ["k710_label_map.txt", "map_k600.json", "map_k700.json"]] +
            [join(k710, f"{k}_{split}_list_videos.txt") for k in ["k600", "k700"] for split in ["train", "val"]],
            "Download Kinetics-710's files from UniFormerV2's "
            f"https://drive.google.com/drive/folders/17VB-XdF3Kfr9ORmnGyXCxTMs86n0L4QL to {k710}")
        if not videos:
            return
        existing_videos_file = join(cls.root_path, "existing_videos.json")
        if not exists(existing_videos_file):
            require_files([join(cls.root_path, f"kinetics{k}", split) for k in [600, 700] for split in ["train", "val"]],
                          "Download the Kinetics-600 and Kinetics-700 videos (see "
                          f"https://github.com/cvdfoundation/kinetics-dataset) as {cls.root_path}/kinetics<600|700>/<split>/<label>/<id>.mp4")
            existing = []
            for dataset in ["kinetics600", "kinetics700"]:
                for split in ["train", "val"]:
                    for label in sorted(os.listdir(join(cls.root_path, dataset, split))):
                        if os.path.isdir(join(cls.root_path, dataset, split, label)):
                            existing += [join(dataset, split, label, x) for x in sorted(os.listdir(join(cls.root_path, dataset, split, label)))
                                         if x.endswith(".mp4")]
            write_file(cls.root_path, "existing_videos.json", json.dumps(existing), True)

    @property
    def name(self):
        return "kinetics_qa"

    def _load_mappings(self):
        """Load all label mappings in one place"""
        # Load k710 labels
        k710_labels = Path(resource_path(join(self.root_path, "kinetics710", "k710_label_map.txt"))).read_text().splitlines()

        # Load mapping files
        k700_map = json.load(open(resource_path(join(self.root_path, "kinetics710", "map_k700.json"))))
        k600_map = json.load(open(resource_path(join(self.root_path, "kinetics710", "map_k600.json"))))

        return {
            'k710_labels': {i: line for i, line in enumerate(k710_labels)},
            'k600_to_k710': {i: int(v) for i, v in enumerate(k600_map)},
            'k700_to_k710': {i: int(v) for i, v in enumerate(k700_map)},
        }

    def _load_video_list(self, dataset_name, split):
        """Load video list for a specific dataset (k600 or k700)"""
        file_path = join(self.root_path, "kinetics710", f"{dataset_name}_{split}_list_videos.txt")
        lines = Path(resource_path(file_path)).read_text().splitlines()

        return {
            line.strip().split(" ")[0]: int(line.strip().split(" ")[1])
            for line in lines
        }

    def build_data(self, split: str):
        assert split in ["train", "val"], f"Invalid split: {split}"
        # Load all mappings in a more organized way
        mappings = self._load_mappings()

        # Load video lists and create mappings to k710 labels
        k600_video_to_k710_label = {}
        k700_video_to_k710_label = {}

        # Process k600 videos
        k600_list = self._load_video_list("k600", split)
        for video_path, label_id in k600_list.items():
            video_id = video_path.split("/")[-1]
            k600_video_to_k710_label[video_id] = mappings['k710_labels'][label_id]

        # Process k700 videos
        k700_list = self._load_video_list("k700", split)
        for video_path, label_id in k700_list.items():
            video_id = video_path.split("/")[-1]
            k700_video_to_k710_label[video_id] = mappings['k710_labels'][label_id]

        corrupt = pd.read_parquet(resource_path(join(self.root_path, "kinetics_corrupt.parquet")))
        corrupt_videos = set(corrupt['video'].apply(lambda x: join(self.root_path, x)).values)

        with open(resource_path(join(self.root_path, "existing_videos.json")), "r") as f:
            existing_videos = json.load(f)
        existing_videos = set([join(self.root_path, el) for el in existing_videos])

        # Process videos and create dataset
        data_list = []
        video2msgs = {}
        skipped = 0

        for video_id, label in list(k700_video_to_k710_label.items()):
            # Get the K710 label text
            abs_video_path = join(self.root_path, "kinetics700", split, label, video_id)
            if abs_video_path not in existing_videos:
                skipped += 1
                continue
            if abs_video_path in corrupt_videos:
                skipped += 1
                continue

            if self.flat:
                formatted_ex = {
                    "video": abs_video_path,
                    "message_list": [label]
                }
                data_list.append(formatted_ex)
            else:
                video2msgs[abs_video_path] = video2msgs.get(abs_video_path, [])
                video2msgs[abs_video_path].append(label)

        for video_id, label in list(k600_video_to_k710_label.items()):
            abs_video_path = join(self.root_path, "kinetics600", split, label.replace(" ", "_"), video_id)
            if abs_video_path in corrupt_videos:
                skipped += 1
                continue
            if abs_video_path not in existing_videos:
                skipped += 1
                continue

            if self.flat:
                formatted_ex = {
                    "video": abs_video_path,
                    "message_list": [label]
                }
                data_list.append(formatted_ex)
            else:
                video2msgs[abs_video_path] = video2msgs.get(abs_video_path, [])
                video2msgs[abs_video_path].append(label)

        if get_global_rank() == 0:
            log.warning(f"Skipped {skipped}/{len(k700_video_to_k710_label) + len(k600_video_to_k710_label)} missing Kinetics710 videos.")

        if not self.flat:
            for video, msgs in video2msgs.items():
                if len(msgs) == 0:
                    continue
                if self.max_per_video:
                    for msg_group in split_into_groups(msgs, self.max_per_video):
                        formatted_ex = {
                            "video": video,
                            "message_list": msg_group,
                        }
                        data_list.append(formatted_ex)
                else:
                    formatted_ex = {
                        "video": video,
                        "message_list": msgs,
                    }
                    data_list.append(formatted_ex)

        return data_list

    def format_example(self, example, rng, split: str):
        message_list = []
        for label in example["message_list"]:
            if self.qa_format:
                msg = dict(question=rng.choice(self.templates), answer=label)
            else:
                msg = dict(text=label)
            msg["style"] = "kinetics_label"
            message_list.append(msg)
        return dict(video=example["video"], message_list=message_list)


class CharadesSTAConfig(ListDatasetConfig):
    video_path: ClassVar[str] = join(VIDEO_DATA_HOME, "Charades")
    flat: bool = False
    task: str = "caption_clip"
    qa_format: bool = False

    # Videos with incorrect segment annotations
    INCORRECT_SEGMENTS: ClassVar[set] = {"LEOL6", "AKKWU"}

    templates: ClassVar[List[str]] = [
        "What action is being performed?",
        "What is the person doing?",
        "What action is the person taking?",
        "What activity does the video depict?"
    ]

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """Charades-STA's annotations (a copy in Microsoft's VideoX repo) and Charades' videos from AI2"""
        from olmo.data.download_urls import fetch
        fetch("https://raw.githubusercontent.com/microsoft/VideoX/master/2D-TAN/data/Charades-STA/charades_sta_train.txt",
              cls.video_path, "charades_sta_train.txt")
        if not videos:
            return
        fetch("https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades_v1.zip", cls.video_path, "Charades_v1")
        if not exists(join(cls.video_path, "existing_videos.json")):
            existing = []
            for line in read_file(join(cls.video_path, "charades_sta_train.txt")).splitlines():
                video_id = line.split(" ")[0]
                if exists(join(cls.video_path, "Charades_v1", f"{video_id}.mp4")):
                    existing.append(video_id)
            write_file(cls.video_path, "existing_videos.json", json.dumps(existing), True)

    @property
    def name(self):
        return "charades_sta_all_qa"

    def build_data(self, split: str):
        assert split in ["train"], f"Invalid split: {split}"
        data = Path(resource_path(join(VIDEO_DATA_HOME, "Charades", "charades_sta_train.txt"))).read_text().splitlines()
        data_list = []
        video2msgs = defaultdict(list)
        skipped = 0
        with open(resource_path(join(VIDEO_DATA_HOME, "Charades", "existing_videos.json")), "r") as f:
            existing_videos = json.load(f)

        video2segments = defaultdict(list)
        path_to_id = {}
        for line in data:
            rest, caption = line.strip().split("##")
            video_id, start, end = rest.split(" ")
            abs_video_path = join(self.video_path, "Charades_v1", f"{video_id}.mp4")
            if video_id not in existing_videos:
                skipped += 1
                continue
            path_to_id[abs_video_path] = video_id
            start, end = float(start), float(end)

            if end <= start:
                skipped += 1
                continue

            video2segments[abs_video_path].append((start, end, caption))

            if self.task in ["caption_clip", "all"]:
                if self.flat:
                    formatted_ex = {
                        "video": abs_video_path,
                        "metadata": {
                            "clip_start_time": start,
                            "clip_end_time": end,
                        },
                        "message_list": [caption]
                    }
                    data_list.append(formatted_ex)
                else:
                    video2msgs[(abs_video_path, start, end)].append(caption)

        if not self.flat:
            for video_start_end, msgs in video2msgs.items():
                video, start, end = video_start_end
                if len(msgs) == 0:
                    continue
                formatted_ex = {
                    "video": video,
                    "metadata": {
                        "clip_start_time": start,
                        "clip_end_time": end,
                    },
                    "message_list": msgs,
                }
                data_list.append(formatted_ex)

        if get_global_rank() == 0:
            log.warning(f"Skipped {skipped} missing or corrupt CharadesSTA annotations.")

        return data_list

    def format_example(self, example, rng, split: str):
        message_list = []
        for caption in example["message_list"]:
            if self.qa_format:
                msg = dict(
                    question=rng.choice(self.templates),
                    answer=caption,
                    style="charades_sta"
                )
            else:
                msg = dict(text=caption, style="charades_sta")
            message_list.append(msg)
        return dict(example, message_list=message_list)


class ActivityNetConfig(ListDatasetConfig):
    video_path: ClassVar[str] = join(VIDEO_DATA_HOME, "ActivityNet", "all-videos")
    flat: bool = False
    max_per_video: Optional[int] = None
    task: str = "all"
    qa_format: bool = False

    templates: ClassVar[List[str]] = [
        "What activity is being performed?",
        "What activity is occurring?",
        "What activity does the video depict?"
    ]

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """ActivityNet's captions and ActivityNet-QA from the authors' GitHub; the videos (from
        YouTube) are manual"""
        from olmo.data.download_urls import fetch
        home = dirname(cls.video_path)
        fetch("https://raw.githubusercontent.com/activitynet/ActivityNet/master/Evaluation/data/activity_net.v1-3.min.json",
              home, "activity_net.v1-3.min.json")
        for split in ["train", "val", "test"]:
            for kind in ["q", "a"]:
                fetch(f"https://raw.githubusercontent.com/MILVLG/activitynet-qa/master/dataset/{split}_{kind}.json",
                      home, f"{split}_{kind}.json")
        if videos:
            require_files([cls.video_path], "Download the ActivityNet videos (see http://activity-net.org/download.html) "
                          f"as {cls.video_path}/<id>/<id>.mp4")

    @property
    def name(self):
        return "activitynet_all_qa"

    def build_data(self, split: str):
        assert split in ["train", "validation"], f"Invalid split: {split}"
        if split == "validation":
            split = "val"
        caption_json_path = join(VIDEO_DATA_HOME, "ActivityNet", f"activity_net.v1-3.min.json")
        q_json_path = join(VIDEO_DATA_HOME, "ActivityNet", f"{split}_q.json")
        a_json_path = join(VIDEO_DATA_HOME, "ActivityNet", f"{split}_a.json")

        missing_videos_f = join(VIDEO_DATA_HOME, "ActivityNet", f"missing_videos.json")
        missing_videos_precomputed = file_exists(missing_videos_f)
        if missing_videos_precomputed:
            with open(resource_path(missing_videos_f), "r") as f:
                missing_videos = set(json.load(f))
        else:
            missing_videos = set()

        data_list = []
        video2msgs = {}

        if self.task in ["captioning", "all"]:
            existing = 0
            missing = 0
            bad_annotation = 0

            caption_data = json.load(open(resource_path(caption_json_path)))
            for vid, anns in caption_data['database'].items():
                abs_video_path = join(self.video_path, vid, f"{vid}.mp4")
                if not missing_videos_precomputed and not file_exists(abs_video_path):
                    missing_videos.add(vid)
                if vid in missing_videos:
                    missing += 1
                    continue
                existing += 1

                segments = []
                complete = True
                for ann in anns['annotations']:
                    start, end = ann['segment']
                    if pd.isna(start) or pd.isna(end):
                        bad_annotation += 1
                        continue
                    if end <= start:
                        bad_annotation += 1
                        complete = False
                        continue
                    segments.append((start, end, ann['label']))

                    if self.qa_format:
                        msg = dict(
                            question=self.templates,
                            answer=ann['label'],
                            style="activitynet_label"
                        )
                    else:
                        msg = dict(
                            text=ann['label'],
                            style="activitynet_short_caption"
                        )

                    if self.flat:
                        formatted_ex = {
                            "video": abs_video_path,
                            "meta": {
                                "clip_start_time": start,
                                "clip_end_time": end,
                            },
                            "message_list": [msg]
                        }
                        data_list.append(formatted_ex)
                    else:
                        video2msgs[(abs_video_path, start, end)] = video2msgs.get((abs_video_path, start, end), [])
                        # sometimes there are identical annotations for the same segment
                        if msg not in video2msgs[(abs_video_path, start, end)]:
                            video2msgs[(abs_video_path, start, end)].append(msg)

                # if complete and self.task in ["action_localization_mc", "all"]:
                #     clip_start, clip_end, message_list = generate_action_localization_qa(segments)
                #     if len(message_list) > 0:
                #         video2msgs[(abs_video_path, clip_start, clip_end)] = video2msgs.get((abs_video_path, clip_start, clip_end), [])
                #         video2msgs[(abs_video_path, clip_start, clip_end)] += message_list
                #         if self.flat:
                #             for msg in message_list:
                #                 formatted_ex = {
                #                     "video"       : abs_video_path,
                #                     "meta"        : {
                #                         "clip_start_time": clip_start,
                #                         "clip_end_time"  : clip_end,
                #                     },
                #                     "message_list": [msg]
                #                 }
                #                 data_list.append(formatted_ex)

            if get_global_rank() == 0:
                log.warning(f"Skipped {missing}/{missing+existing} missing Activitynet captioning videos.")
                log.warning(f"Skipped {bad_annotation} corrupt Activitynet captioning annotations.")

        if self.task in ["qa", "all"]:
            existing = 0
            missing = 0
            q_df = pd.read_json(resource_path(dirname(q_json_path), basename(q_json_path)))
            a_df = pd.read_json(resource_path(dirname(a_json_path), basename(a_json_path)))
            qa_df = pd.merge(q_df, a_df, on="question_id", how="inner")

            for video_name, question, answer in zip(qa_df["video_name"], qa_df["question"], qa_df["answer"]):
                abs_video_path = join(self.video_path, video_name, f"{video_name}.mp4")
                if not missing_videos_precomputed and not file_exists(abs_video_path):
                    missing_videos.add(video_name)
                if video_name in missing_videos:
                    missing += 1
                    continue
                existing += 1
                video2msgs[(abs_video_path, None, None)] = video2msgs.get((abs_video_path, None, None), [])
                if not question.endswith("?"):
                    question = question.strip() + "?"

                msg = dict(
                    question=question,
                    answer=answer,
                    style="video_short_answer"
                )
                video2msgs[(abs_video_path, None, None)].append(msg)

                if self.flat:
                    formatted_ex = {
                        "video": abs_video_path,
                        "message_list": [msg]
                    }
                    data_list.append(formatted_ex)

            if get_global_rank() == 0:
                log.warning(f"Skipped {missing}/{missing+existing} Activitynet QA samples with missing videos.")

        if not self.flat:
            for video_start_end, msgs in video2msgs.items():
                video, start, end = video_start_end
                meta = None
                if start is not None and end is not None:
                    meta = {
                        "clip_start_time": start,
                        "clip_end_time": end,
                    }
                if len(msgs) == 0:
                    continue
                if self.max_per_video:
                    for msg in split_into_groups(msgs, self.max_per_video):
                        formatted_ex = {
                            "video": video,
                            "message_list": msg,
                        }
                        formatted_ex.update({"metadata": meta} if meta is not None else {})
                        data_list.append(formatted_ex)
                else:
                    formatted_ex = {
                        "video": video,
                        "message_list": msgs,
                    }
                    formatted_ex.update({"metadata": meta} if meta is not None else {})
                    data_list.append(formatted_ex)

        if not missing_videos_precomputed:
            if get_global_rank() == 0:
                log.info("Caching missing videos to missing_videos.json")
                write_file(join(VIDEO_DATA_HOME, "ActivityNet"), f"missing_videos.json", json.dumps(list(missing_videos)), True)
        return data_list

    def format_example(self, example, rng, split: str):
        message_list = []
        for msg in example["message_list"]:
            if "question" in msg and isinstance(msg["question"], list):
                message_list.append(dict(msg, question=rng.choice(msg["question"])))
            else:
                message_list.append(msg)
        return dict(example, message_list=message_list)


class MomentsInTimeConfig(ListDatasetConfig):
    flat: bool = False
    max_per_video: Optional[int] = None
    qa_format: bool = False

    templates: ClassVar[List[str]] = [
        "What action is being performed?",
        "What action is occurring?",
        "What activity does the video depict?"
    ]

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """Moments in Time is manual (http://moments.csail.mit.edu/): its `<split>.csv` and
        `<split>-videos/` go in `moments_in_time/Moments_in_Time_Raw`. The videos are then linked as
        `<split>-videos-renamed/<label>/<row index>.mp4`, since their names hold characters some
        storage backends handle badly, and `<split>_with_missing_renamed.csv` lists them"""
        home = join(VIDEO_DATA_HOME, "moments_in_time", "Moments_in_Time_Raw")
        for split in ["train", "validation"]:
            renamed_csv = join(home, f"{split}_with_missing_renamed.csv")
            if exists(renamed_csv):
                continue
            require_files([join(home, f"{split}.csv"), join(home, f"{split}-videos")],
                          f"Download Moments in Time (http://moments.csail.mit.edu/) to {home}")
            with open(join(home, f"{split}.csv")) as f:
                has_header = f.readline().startswith("video_path,")
            df = pd.read_csv(join(home, f"{split}.csv"), header=0 if has_header else None,
                             names=None if has_header else ["video_path", "label", "n_workers_agree", "n_workers_disagree"])
            video_dir, renamed_dir = join(home, f"{split}-videos"), join(home, f"{split}-videos-renamed")
            df["missing"] = [not exists(join(video_dir, x)) for x in df.video_path]
            df["transformed_video_path"] = [f"{label}/{i:07d}.mp4" for i, label in enumerate(df.label)]
            if not exists(renamed_dir):
                for row in df.itertuples(index=False):
                    if not row.missing:
                        os.makedirs(join(renamed_dir, row.label), exist_ok=True)
                        os.symlink(join(video_dir, row.video_path), join(renamed_dir, row.transformed_video_path))
            df.to_csv(renamed_csv, index=False)

    @property
    def name(self):
        return "moments_in_time_qa"

    def build_data(self, split: str):
        assert split in ["train", "validation"], f"Invalid split: {split}"
        video_path = join(VIDEO_DATA_HOME, "moments_in_time", "Moments_in_Time_Raw", f"{split}-videos-renamed")
        csv_path = join(VIDEO_DATA_HOME, "moments_in_time", "Moments_in_Time_Raw", f"{split}_with_missing_renamed.csv")
        data = pd.read_csv(resource_path(dirname(csv_path), basename(csv_path)))
        data_list = []
        video2msgs = {}
        skipped = 0

        # Use `itertuples` since this dataset is huge and itertuples is much faster then `iterrows`
        for row in data.itertuples(index=False):
            label = row.label
            abs_video_path = join(video_path, row.transformed_video_path)
            if row.missing:
                skipped += 1
                continue

            if '+' in label:
                label = label.replace('+', ' ')
                if label.startswith("child ") or label.startswith("adult "):
                    continue

            if self.qa_format:
                msg = dict(question=self.templates, answer=label)
            else:
                msg = dict(text=label)

            if self.flat:
                formatted_ex = {
                    "video": abs_video_path,
                    "message_list": [msg]
                }
                data_list.append(formatted_ex)
            else:
                video2msgs[abs_video_path] = video2msgs.get(abs_video_path, [])
                video2msgs[abs_video_path].append(msg)

        if get_global_rank() == 0:
            log.warning(f"Skipped {skipped}/{len(data)} missing Moments in Time videos.")
        if not self.flat:
            for video, msgs in video2msgs.items():
                formatted_ex = {
                    "video": video,
                    "message_list": msgs,
                }
                data_list.append(formatted_ex)
        return data_list

    def format_example(self, example, rng, split: str):
        message_list = []
        for msg in example["message_list"]:
            if self.qa_format:
                msg = dict(question=rng.choice(self.templates), answer=msg["answer"])
            else:
                msg = dict(text=msg["text"])
            msg["style"] = "moments_in_time_label"
            message_list.append(msg)
        return dict(video=example["video"], message_list=message_list)


class How2QAConfig(ListDatasetConfig):
    data_path: ClassVar[str] = join(VIDEO_DATA_HOME, "how2QA")
    clip_dir: ClassVar[str] = join(VIDEO_DATA_HOME, "how2QA", "video-clips")
    flatten: bool = False
    corrupt_videos: ClassVar[set] = {"Z1NEMNKgR9U"}  # Unable to download from how2 100m
    corrupt_clips: ClassVar[set] = {"onGTfd-EKrs_89.15_89.44.mp4", "bkl7eK8B6ig_147.73_149.83.mp4"}  # output of bounds clip

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The QA from the authors' GitHub. The clips are manual: cut each question's segment of its
        How2 video (from YouTube) to `video-clips/<id>_<start>_<end>.<ext>`, with the times rounded to
        two decimals; `extensions.json` is then built from them"""
        from olmo.data.download_urls import fetch
        for split in ["train", "val"]:
            name = f"how2QA_{split}_release.csv"
            fetch(f"https://raw.githubusercontent.com/ych133/How2R-and-How2QA/master/how2QA/{name}", cls.data_path, name)
        extensions_file = join(cls.data_path, "extensions.json")
        if not videos or exists(extensions_file):
            return
        require_files([cls.clip_dir], f"Cut How2QA's clips to {cls.clip_dir}, see How2QAConfig.download")
        extensions = {}
        for name in sorted(os.listdir(cls.clip_dir)):
            stem, _, ext = name.rpartition(".")
            parts = stem.rsplit("_", 2)
            if len(parts) == 3:
                extensions.setdefault(parts[0], ext)
        write_file(cls.data_path, "extensions.json", json.dumps(extensions), True)

    @property
    def name(self):
        return "how2qa"

    def build_data(self, split: str):
        if split == "validation":
            split = "val"
        assert split in ["train", "val"]
        data = pd.read_csv(resource_path(join(self.data_path, f'how2QA_{split}_release.csv')), header=None)
        extension_file_path = resource_path(join(self.data_path, "extensions.json"))
        with open(extension_file_path, encoding="utf-8") as json_file:
            extensions = json.load(json_file)

        data_list = []
        errors = Counter()
        clip_to_question = defaultdict(list)
        for row in data.itertuples(index=False):
            start, end = eval(row[1].replace(':', ','))
            if start >= end:
                errors["invalid_clip"] += 1
                continue

            vid = row[0]
            if vid not in extensions:
                errors["missing_in_extensions"] += 1
                continue
            if vid in self.corrupt_videos:
                errors["corrupt"] += 1
                continue

            ext = extensions[vid]
            start = round(start, 2)
            end = round(end, 2)
            clip_id = f"{vid}_{start}_{end}.{ext}"
            if clip_id in self.corrupt_clips:
                errors["corrupt_clip"] += 1
                continue
            clip_path = join(self.clip_dir, clip_id)
            clip_to_question[clip_path].append(dict(
                question=row[5], answer=row[6], neg_options=list(row[2:5])))

        for clip_path, msgs in clip_to_question.items():
            if self.flatten:
                for msg in msgs:
                    data_list.append(dict(video=clip_path, message_list=[msg]))
            else:
                data_list.append(dict(video=clip_path, message_list=msgs))
        return data_list

    def format_example(self, ex, rng, split: str):
        message_list = []
        for msg in ex["message_list"]:
            answer = msg["answer"]
            neg_options = list(msg["neg_options"])
            answer_idx = rng.randint(0, len(neg_options) + 1)
            neg_options.insert(answer_idx, answer)
            assert answer_idx < len(neg_options), f"Answer index {answer_idx} out of bounds for options {neg_options}"
            message_list.append(dict(
                question=msg["question"],
                answer_idx=answer_idx,
                options=neg_options,
                style="video_multiple_choice",
            ))
        return dict(ex, message_list=message_list)


class CameraBenchTrainConfig(ListDatasetConfig):
    data_path: ClassVar = join(VIDEO_DATA_HOME, "CameraBench")
    video_dir: ClassVar = join(VIDEO_DATA_HOME, "CameraBench", "train")

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The QA from allenai/Molmo2-CameraBenchTrain; the videos are manual"""
        if not exists(join(cls.data_path, "camerabench_qa.parquet")):
            hf_snapshot("allenai/Molmo2-CameraBenchTrain", cls.data_path, n_procs, ["camerabench_qa.parquet"])
        if videos:
            require_files([cls.video_dir], "Download CameraBench's training videos (see "
                          "https://github.com/sy77777en/CameraBench#-how-to-access--evaluate-on-camerabench) "
                          f"to {cls.video_dir}")

    @property
    def name(self):
        return "camerabench_qa"

    def build_data(self, split: str):
        data = pd.read_parquet(resource_path(join(self.data_path, f'camerabench_qa.parquet')))
        data_list = []
        for ex_id, row in data.iterrows():
            video_path = os.path.join(self.video_dir, row["video_path"])
            qa_list = row["mc_qa_list"]
            if len(qa_list) == 0:
                continue
            data_list.append(dict(video=video_path, qa_list=qa_list))
        return data_list

    def format_example(self, ex, rng, split: str):
        message_lists = []
        for msg in ex["qa_list"]:
            answer = msg["Answer"]
            neg_options = list(msg["NegativeAnswers"])
            answer_idx = rng.randint(0, len(neg_options) + 1)
            neg_options.insert(answer_idx, answer)
            assert answer_idx < len(neg_options), f"Answer index {answer_idx} out of bounds for options {neg_options}"
            message_lists.append(dict(
                question=msg["Question"],
                answer_idx=answer_idx,
                options=neg_options,
                style="video_multiple_choice",
            ))
        return dict(video=ex["video"], message_list=message_lists)


class NewsVideoQAConfig(ListDatasetConfig):
    data_path: ClassVar[str] = join(VIDEO_DATA_HOME, "NewsVideoQA")
    video_path: ClassVar[str] = join(VIDEO_DATA_HOME, "NewsVideoQA", "final_data_feb_16", "videos")
    flat: bool = False
    filter_empty_answers: bool = True
    corrupt_files: ClassVar[set] = {'389x18', '76x16', '254x17', '254x21', '389x15', '254x20', '389x17'}

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The QA from allenai/Molmo2-NewsVideoQA; the videos are manual"""
        home = join(cls.data_path, "final_data_feb_16")
        if not exists(join(home, "json_files", "raw_files", "new_val.json")):
            hf_snapshot("allenai/Molmo2-NewsVideoQA", home, n_procs, ["json_files/*"])
        if videos:
            require_files([cls.video_path], "Download the NewsVideoQA videos (see "
                          f"https://cvit.iiit.ac.in/research/projects/cvit-projects/videoqa) to {cls.video_path}/<split>/")

    @property
    def name(self):
        return "news_video_qa_filtered"

    def build_data(self, split: str):
        assert split in ["train", "val"]
        data = json.load(open(resource_path(join(self.data_path, "final_data_feb_16", "json_files", "raw_files", f'new_{split}.json')), 'r'))

        if self.flat:
            data_list = []
            for item in data:
                if item['uni_clipped_id'] in self.corrupt_files:
                    continue
                video_path = join(self.video_path, split, f"{item['uni_clipped_id']}.mp4")
                answer = item['answer']
                if self.filter_empty_answers and len(answer.strip()) == 0:
                    continue
                question = item['question']
                msg = dict(
                    question=question,
                    answer=answer,
                    style="video_short_answer"
                )
                msgs = [msg]
                formatted_example = {
                    "video"       : video_path,
                    "message_list": msgs,
                    "metadata": dict(
                        decode_method = "av_noseek",
                    )
                }
                data_list.append(formatted_example)
        else:
            data_list = []
            video2msgs = {}
            for item in data:
                if item['uni_clipped_id'] in self.corrupt_files:
                    continue
                video_path = join(self.video_path, split, f"{item['uni_clipped_id']}.mp4")
                video2msgs[video_path] = video2msgs.get(video_path, [])
                answer = item['answer']
                if self.filter_empty_answers and len(answer.strip()) == 0:
                    continue
                question = item['question']
                msg = dict(
                    question=question,
                    answer=answer,
                    style="video_short_answer"
                )
                video2msgs[video_path].append(msg)

            for video, msgs in video2msgs.items():

                formatted_example = {
                    "video"       : video,
                    "message_list": msgs,
                    "metadata": dict(
                        decode_method="av_noseek",
                    )
                }
                data_list.append(formatted_example)

        return data_list

    def format_example(self, example, rng, split: str):
        return example


class SUTDTrafficQAConfig(ListDatasetConfig):
    flat: bool = False
    data_path: ClassVar[str] = join(VIDEO_DATA_HOME, "SUTD-TrafficQA")
    video_path: ClassVar[str] = join(VIDEO_DATA_HOME, "SUTD-TrafficQA", "compressed_videos")

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """SUTD-TrafficQA is manual (access-restricted on Zenodo)"""
        require_files([join(cls.data_path, f"R2_{split}.jsonl") for split in ["train", "test"]] +
                      ([cls.video_path] if videos else []),
                      "Request access to SUTD-TrafficQA at https://zenodo.org/records/7431011 and put "
                      f"R2_train.jsonl, R2_test.jsonl and compressed_videos/ in {cls.data_path}")

    @property
    def name(self):
        return "sutd_trafficqa"

    def build_data(self, split: str):
        assert split in ["train", "test"]
        tmp = pd.read_json(resource_path(join(self.data_path, f'R2_{split}.jsonl')), orient="values", lines=True)

        cols = tmp.iloc[0].tolist()
        data = tmp.iloc[1:].copy()
        data.columns = cols

        data_list = []
        if self.flat:
            for ex_id, row in data.iterrows():
                video_path = join(self.video_path, row['vid_filename'])
                options = [row['option0'], row['option1'], row['option2'], row['option3']]
                question = row['q_body']
                answer = options[row['answer']]
                options = [o for o in options if o]
                answer_idx = options.index(answer)

                assert answer_idx < len(options), f"Answer index {answer_idx} out of bounds for options {options}"
                msg = dict(
                    question=question,
                    answer_idx=answer_idx,
                    options=options,
                    style="video_multiple_choice",
                )
                msgs = [msg]
                formatted_example = {
                    "video"       : video_path,
                    "message_list": msgs
                }
                data_list.append(formatted_example)

        else:
            video2msgs = {}
            for ex_id, row in data.iterrows():
                video_path = join(self.video_path, row['vid_filename'])

                video2msgs[video_path] = video2msgs.get(video_path, [])
                options = [row['option0'], row['option1'], row['option2'], row['option3']]
                question = row['q_body']
                answer = options[row['answer']]
                options = [o for o in options if o]
                answer_idx = options.index(answer)

                assert answer_idx < len(options), f"Answer index {answer_idx} out of bounds for options {options}"
                msg = dict(
                    question=question,
                    answer_idx=answer_idx,
                    options=options,
                    style="video_multiple_choice",
                )
                video2msgs[video_path].append(msg)

            for video, msgs in video2msgs.items():
                formatted_example = {
                    "video"       : video,
                    "message_list": msgs,
                }
                data_list.append(formatted_example)

        return data_list

    def format_example(self, example, rng, split: str):
        return example


class SocialIQ2Config(ListDatasetConfig):
    data_path: ClassVar[str] = join(VIDEO_DATA_HOME, "social-iq2", "qa")
    video_path: ClassVar[str] = join(VIDEO_DATA_HOME, "social-iq2", "video")
    flat: bool = False

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The QA and videos from PediaMedAI/Social-IQ-Video"""
        home = dirname(cls.data_path)
        if not exists(join(cls.data_path, "qa_test.json")) or (videos and not exists(cls.video_path)):
            hf_snapshot("PediaMedAI/Social-IQ-Video", home, n_procs, ["qa/*"] + (["video/*"] if videos else []))

    @property
    def name(self):
        return "social_iq2"

    def build_data(self, split: str):
        assert split in ["train", "val", "test"]
        data = pd.read_json(resource_path(join(self.data_path, f'qa_{split}.json')), orient="records", lines=True)
        all_videos = set(list_directory(self.video_path))

        data_list = []
        skip_videos = set()
        if self.flat:
            for ex_id, row in data.iterrows():
                video_path = join(self.video_path, f"{row['vid_name']}.mp4")
                if video_path not in all_videos:
                    skip_videos.add(video_path)
                    continue
                options = [row['a0'], row['a1'], row['a2'], row['a3']]
                question = row['q']
                answer_idx = row['answer_idx']
                assert answer_idx < len(options), f"Answer index {answer_idx} out of bounds for options {options}"
                msg = dict(
                    question=question,
                    answer_idx=answer_idx,
                    options=options,
                    style="video_multiple_choice",
                )
                msgs = [msg]
                formatted_example = {
                    "video"       : video_path,
                    "message_list": msgs
                }
                data_list.append(formatted_example)

        else:
            video2msgs = {}
            for ex_id, row in data.iterrows():
                video_path = join(self.video_path, f"{row['vid_name']}.mp4")
                if video_path not in all_videos:
                    skip_videos.add(video_path)
                    continue
                video2msgs[video_path] = video2msgs.get(video_path, [])

                options = [row['a0'], row['a1'], row['a2'], row['a3']]
                question = row['q']
                answer_idx = row['answer_idx']
                assert answer_idx < len(options), f"Answer index {answer_idx} out of bounds for options {options}"
                msg = dict(
                    question=question,
                    answer_idx=answer_idx,
                    options=options,
                    style="video_multiple_choice",
                )
                video2msgs[video_path].append(msg)

            for video, msgs in video2msgs.items():
                formatted_example = {
                    "video"       : video,
                    "message_list": msgs,
                }
                data_list.append(formatted_example)

        if get_global_rank() == 0:
            log.warning(f"Skipped {len(skip_videos)} SocialIQ2 videos that were not found.")
        return data_list

    def format_example(self, example, rng, split: str):
        return example


class EpicKitchensConfig(ListDatasetConfig):
    """Epic Kitchens 100 dataset for short video clip captioning.

    Epic Kitchens is a large-scale dataset of egocentric videos in kitchen environments
    with temporal action annotations. Each clip contains narrations describing kitchen
    activities like "open door", "take cup", etc.

    When use_extracted_clips=True (default), it looks for pre-extracted clips in clips_path.
    When use_extracted_clips=False, it uses the original full videos with clip timing metadata.
    """
    data_path: ClassVar[str] = join(VIDEO_DATA_HOME, "epic-kitchens")
    clips_path: ClassVar[str] = join(VIDEO_DATA_HOME, "epic-kitchens-clips")
    corrupt_clips: ClassVar[List[str]] = [
        "P01_102_229.910_234.300.mp4", "P01_102_90.240_93.490.mp4",
        "P01_104_65.170_92.450.mp4", "P02_118_722.700_723.550.mp4",
    ]
    templates: ClassVar[List[str]] = [
        "What action is being performed?",
        "What action is occurring?",
        "What activity does the video depict?"
    ]

    flat: bool = False
    max_per_video: Optional[int] = None
    use_extracted_clips: bool = True
    qa_format: bool = False

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The annotations from the authors' GitHub; the clips are manual, cut from the
        Epic-Kitchens-100 videos (https://epic-kitchens.github.io/) by
        scripts/process_epic_kitchens/extract_epic_kitchens_clips.py. `missing` marks the
        annotations whose clip is absent"""
        from olmo.data.download_urls import fetch
        annotations = join(cls.data_path, "epic-kitchens-100-annotations")
        for split in ["train", "validation"]:
            fetch(f"https://raw.githubusercontent.com/epic-kitchens/epic-kitchens-100-annotations/master/EPIC_100_{split}.csv",
                  annotations, f"EPIC_100_{split}.csv")
        if not videos:
            return
        require_files([cls.clips_path], f"Cut the Epic-Kitchens clips to {cls.clips_path}, see EpicKitchensConfig.download")
        for split in ["train", "validation"]:
            out = join(annotations, f"EPIC_100_{split}_with_missing.csv")
            if not exists(out):
                df = pd.read_csv(join(annotations, f"EPIC_100_{split}.csv"))
                df["missing"] = [
                    not exists(join(cls.clips_path, row.participant_id, "videos",
                                    f"{row.video_id}_{cls._parse_timestamp(row.start_timestamp):.3f}_"
                                    f"{cls._parse_timestamp(row.stop_timestamp):.3f}.mp4"))
                    for row in df.itertuples(index=False)
                ]
                df.to_csv(out)

    @property
    def name(self):
        return "epic_kitchens_qa"

    def get_video_path(self, participant_id, video_id, start_time, stop_time):
        """Get the appropriate video path, preferring extracted clips when available."""
        if self.use_extracted_clips:
            # Try to find pre-extracted clip
            video_fname = f"{video_id}_{start_time:.3f}_{stop_time:.3f}.mp4"
            if video_fname not in self.corrupt_clips:
                clip_path = os.path.join(
                    self.clips_path,
                    participant_id,
                    "videos",
                    video_fname
                )
                return clip_path, None  # No metadata needed for extracted clips
            else:
                return None, None  # Skip corrupt clips

        # Fall back to original video with metadata
        original_path = os.path.join(
            self.data_path,
            participant_id,
            "videos",
            f"{video_id}.mp4"
        )
        metadata = {
            "clip_start_time": start_time,
            "clip_end_time": stop_time,
        }
        return original_path, metadata

    def build_data(self, split: str):
        assert split in ["train", "validation"], f"Invalid split: {split}"
        annotation_file = os.path.join(
            self.data_path,
            "epic-kitchens-100-annotations",
            f"EPIC_100_{split}_with_missing.csv"
        )
        annotation_file = resource_path(dirname(annotation_file), basename(annotation_file))

        if not file_exists(annotation_file):
            raise FileNotFoundError(f"Annotation file not found: {annotation_file}")

        # Read CSV file
        df = pd.read_csv(annotation_file)

        data_list = []
        video2msgs = defaultdict(list)
        skipped_clips = 0

        for row in df.itertuples(index=False):
            # Parse timestamps
            if row.missing:
                skipped_clips += 1
                continue

            start_time = self._parse_timestamp(row.start_timestamp)
            stop_time = self._parse_timestamp(row.stop_timestamp)

            # Get video path and metadata using new method
            participant_id = row.participant_id
            video_id = row.video_id
            video_path, clip_metadata = self.get_video_path(
                participant_id, video_id, start_time, stop_time
            )

            if video_path is None:
                skipped_clips += 1
                continue

            # Get the narration (caption)
            narration = row.narration

            if self.qa_format:
                msg = dict(
                    question=self.templates,
                    answer=narration,
                    style="epic_kitchens_label"
                )
            else:
                msg = dict(
                    text=narration,
                    style="epic_kitchens_short_caption"
                )

            if self.flat:
                formatted_ex = {
                    "video": video_path,
                    "message_list": [msg]
                }
                # Only add metadata if using original video (not extracted clips)
                if clip_metadata is not None:
                    formatted_ex["metadata"] = clip_metadata
                data_list.append(formatted_ex)
            else:
                # Use a unique key that includes metadata info for grouping
                video_key = (video_path, start_time if clip_metadata else None, stop_time if clip_metadata else None)
                video2msgs[video_key].append(msg)

        log.info(f"Loaded Epic Kitchens clips from {split} split")
        if skipped_clips > 0 and get_global_rank() == 0:
            log.warning(f"Skipped {skipped_clips}/{skipped_clips+len(video2msgs)} epic-kitchens clips due to missing video files.")

        if not self.flat:
            for video_key, msgs in video2msgs.items():
                video_path, start_time, stop_time = video_key

                if len(msgs) == 0:
                    continue

                # Determine if we need metadata (when using original video)
                clip_metadata = None
                if start_time is not None and stop_time is not None:
                    clip_metadata = {
                        "clip_start_time": start_time,
                        "clip_end_time": stop_time,
                    }

                if self.max_per_video:
                    for msg_group in split_into_groups(msgs, self.max_per_video):
                        formatted_ex = {
                            "video": video_path,
                            "message_list": msg_group,
                        }
                        if clip_metadata is not None:
                            formatted_ex["metadata"] = clip_metadata
                        data_list.append(formatted_ex)
                else:
                    formatted_ex = {
                        "video": video_path,
                        "message_list": msgs,
                    }
                    if clip_metadata is not None:
                        formatted_ex["metadata"] = clip_metadata
                    data_list.append(formatted_ex)

        return data_list

    @staticmethod
    def _parse_timestamp(timestamp_str):
        """Parse timestamp string like '00:00:01.089' to seconds."""
        try:
            parts = timestamp_str.split(':')
            hours = int(parts[0])
            minutes = int(parts[1])
            seconds = float(parts[2])
            return hours * 3600 + minutes * 60 + seconds
        except (ValueError, IndexError) as e:
            raise ValueError(f"Invalid timestamp format: {timestamp_str}") from e

    def format_example(self, example, rng, split: str):
        message_list = []
        for msg in example["message_list"]:
            if "question" in msg and isinstance(msg["question"], list):
                message_list.append(dict(msg, question=rng.choice(msg["question"])))
            else:
                message_list.append(msg)
        return dict(example, message_list=message_list)


# Where each subset's 2fps videos go (all of a video's frames played at 2fps) and the frames they
# are encoded from, given a row of `allenai/molmo2-academic-video-points`
ACADEMIC_POINTS_SUBSETS = {
    "train": ["lvvis", "ovis", "burst", "refdavis17", "mevis", "refyoutube"],
    "val": ["lvvis", "burst"],
}
BURST_POINT_SOURCES = ["ArgoVerse", "BDD", "Charades", "LaSOT", "YFCC100M"]
LVVIS_VAL_DRIVE_ID = "1vTYUz_XLOBnYb9e7upJsZM-nQz2S6wDn"
OVIS_INSTRUCTIONS = (
    "Download OVIS's train frames (train.zip of the Occluded Video Instance Segmentation benchmark, "
    "https://arxiv.org/abs/2102.01558) and extract them so each video's frames are in "
    f"{join(VIDEO_DATA_HOME, 'OVIS', 'train')}/<video>/")


def academic_point_video(subset: str, split: str, row) -> Tuple[str, str]:
    """(2fps video, frames folder) of a row"""
    v = row.video_name
    if subset == "lvvis":
        return (join(VIDEO_DATA_HOME, "LV-VIS", split, "videos_2fps", f"{v}.mp4"),
                join(VIDEO_DATA_HOME, "LV-VIS", split, "JPEGImages", v))
    if subset == "ovis":
        return join(VIDEO_DATA_HOME, "OVIS", "videos_2fps", f"{v}.mp4"), join(VIDEO_DATA_HOME, "OVIS", "train", v)
    if subset == "burst":
        return (join(VIDEO_DATA_HOME, "TAO-Amodal", split, "videos_2fps", row.dataset, f"{v}.mp4"),
                join(VIDEO_DATA_HOME, "TAO-Amodal", "frames", split, row.dataset, v))
    name = v[:-len(".mp4")]
    if subset == "refdavis17":
        return (join(VIDEO_DATA_HOME, "Ref-DAVIS17", split, "videos-2fps", v),
                join(VIDEO_DATA_HOME, "Ref-DAVIS17", "DAVIS", "JPEGImages", "480p", name))
    if subset == "mevis":
        return (join(VIDEO_DATA_HOME, "mevis", "MeViS_release", split, "videos-2fps", v),
                join(VIDEO_DATA_HOME, "mevis", "MeViS_release", split, "JPEGImages", name))
    assert subset == "refyoutube", subset
    return (join(VIDEO_DATA_HOME, "Ref-YT-VOS", split, "videos-2fps", v),
            join(VIDEO_DATA_HOME, "Ref-YT-VOS", split, "JPEGImages", name))


class AcademicTrackingPointsConfig(ListDatasetConfig):
    """Points of the objects of academic tracking datasets, from Molmo2's
    `allenai/molmo2-academic-video-points` (our tables minus rows the configs we use skip: BURST's
    HACS / AVA videos and annotations spanning more than 63s)"""
    DEFAULT_MAX_TOKENS: ClassVar[int] = 2048
    HF_REPO: ClassVar[str] = "allenai/molmo2-academic-video-points"
    data_path: ClassVar[str] = join(VIDEO_DATA_HOME, "video_points", "molmo2-academic-video-points")
    subset: str = "all"
    mode: List[str] = ("point",)
    flat: bool = False
    max_points: int = -1
    point_sort_by: Optional[str] = None
    max_seconds: int = -1
    fake_timestamp_fps: Optional[float] = None
    load_clip_times_from_metadata: bool = False
    """Use the tables' clips (of at most 63s), else sample them"""
    fake_fps_candidates: Optional[List[float]] = None
    max_raw_duration: int = -1
    render_as_box3d: float = 0.0
    """Probability of rendering an example's points as fake 3D boxes (`video_points_as_3d_det`)"""
    replicate: bool = False
    """Add the box3d messages as copies of the point messages instead of replacing them"""

    @classmethod
    def _table(cls, subset: str, split: str) -> pd.DataFrame:
        df = pd.read_parquet(join(cls.data_path, "data", subset, split, f"{subset}_points_{split}.parquet"))
        df["subset"] = subset
        return df

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """Molmo2's annotations and (with `videos`) the 2fps videos, encoded from each dataset's frames"""
        from olmo.data import video_object_tracking_datasets as tracking
        hf_snapshot(cls.HF_REPO, cls.data_path, n_procs, ["data/*/*/*.parquet"])
        if not videos:
            return
        jobs = {}
        for split, subsets in ACADEMIC_POINTS_SUBSETS.items():
            for subset in subsets:
                for row in cls._table(subset, split).itertuples(False):
                    video, frames = academic_point_video(subset, split, row)
                    jobs[video] = dict(frames_dir=frames, output_path=video, fps=2)
        if any(not exists(j["output_path"]) for j in jobs.values()):
            tracking.LVVISConfig._fetch_sources(n_procs, True)
            tracking.fetch_drive(LVVIS_VAL_DRIVE_ID, tracking.LVVISConfig.DATA_PATH, "val.zip", "val/JPEGImages")
            require_files([join(VIDEO_DATA_HOME, "OVIS", "train")], OVIS_INSTRUCTIONS)
            for split in ACADEMIC_POINTS_SUBSETS:
                tracking.fetch_tao_frames(split, BURST_POINT_SOURCES, n_procs)
            tracking.RefDavis17Config._fetch_sources(n_procs, True)
            tracking.MevisConfig._fetch_sources(n_procs, True)
            tracking.RefYoutubeVOSConfig._fetch_sources(n_procs, True)
        tracking.encode_videos(list(jobs.values()), n_procs)

    @property
    def name(self):
        return "burst_count_clip_63s" if self.subset == 'burst' else "academic_points_clip_63s_2fps"

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VixMoPointCountEval(n_to_log=n_to_log)

    def build_data(self, split: str):
        assert split in ["train", "val"], f"Invalid split: {split}"
        # check if only one of fake_timestamp_fps and fake_fps_candidates is provided
        assert self.fake_timestamp_fps is None or self.fake_fps_candidates is None, \
            "Only one of fake_timestamp_fps and fake_fps_candidates should be provided."
        if self.load_clip_times_from_metadata:
            assert self.max_seconds == 63, "The tables only have clips of at most 63s"

        # set timestamp step based on the fake fps, default to 0.5s (2fps) if not specified
        fake_timestamp_fps = self.fake_timestamp_fps
        timestamp_step = 1 / fake_timestamp_fps if fake_timestamp_fps is not None else 0.5

        subsets = ACADEMIC_POINTS_SUBSETS[split] if self.subset == "all" else [self.subset]
        df = pd.concat([self._table(subset, split) for subset in subsets])

        video2msgs = {}
        formatted_data = []
        total_skipped_examples = 0
        for row in df.itertuples(False):
            subset = row.subset
            if subset == "burst" and row.dataset not in BURST_POINT_SOURCES:
                continue
            video_path = academic_point_video(subset, split, row)[0]
            if not file_exists(video_path):
                continue
            total_points = sum([len(points) for points in row.points])
            if self.max_points > 0 and total_points > self.max_points:
                continue
            if self.fake_fps_candidates is not None:
                # randomly assign a fake fps from the candidates for this example
                fake_fps = random.choice(self.fake_fps_candidates)
                fake_timestamp_fps = fake_fps
                timestamp_step = 1 / fake_fps
            ann_start = min(row.timestamps)
            ann_end = max(row.timestamps)
            ann_duration = ann_end - ann_start
            if self.max_seconds > 0 and ann_duration > self.max_seconds:
                continue
            msg = {
                "label": row.category.lower(),
                "answer": str(total_points),
                "count": int(total_points),
                "example_id": f"{video_path.replace(VIDEO_DATA_HOME, '')[1:]}_{row.category.lower()}",
            }
            if split != "train":
                # use the same "how many" question template for val/test
                msg["question"] = f"How many \"{msg['label']}\" are there in the video?"
            video_duration = row.video_duration if self.max_seconds > 0 else ann_end
            if self.max_raw_duration > 0 and video_duration > self.max_raw_duration:
                continue
            if self.max_seconds > 0:
                if video_duration <= self.max_seconds:
                    msg["clip_start_time"] = 0.0
                    msg["clip_end_time"] = video_duration
                elif self.load_clip_times_from_metadata:
                    msg["clip_start_time"] = row.clip_start_time
                    msg["clip_end_time"] = row.clip_end_time
                else:
                    rand_start, rand_end = sample_random_clip(
                        video_duration=video_duration,
                        start_time=ann_start,
                        end_time=ann_end,
                        min_seconds=0.5,  # at least one timestamp step
                        max_seconds=self.max_seconds,
                        timestamp_step=0.5,
                        seed=42,
                    )
                    msg["clip_start_time"] = rand_start
                    msg["clip_end_time"] = rand_end

                assert msg['clip_start_time'] >= 0, msg['clip_start_time']
                assert msg['clip_end_time'] <= video_duration, (msg['clip_end_time'], video_duration)
                assert msg['clip_start_time'] < msg['clip_end_time'], (msg['clip_start_time'], msg['clip_end_time'])
                assert msg['clip_end_time'] - msg['clip_start_time'] <= self.max_seconds, (msg['clip_end_time'], msg['clip_start_time'], self.max_seconds)
                assert msg['clip_start_time'] <= ann_start, (msg['clip_start_time'], ann_start)
                assert msg['clip_end_time'] >= ann_end, (msg['clip_end_time'], ann_end)

            sorted_timestamps = []
            sorted_points = []
            for i, ts in sorted(enumerate(row.timestamps), key=lambda x: x[1]):
                # assuming we use 2fps annotations by default
                assert ts / 0.5 == int(
                    ts / 0.5
                ), f"Original timestamp {ts} not aligned to 0.5s intervals"

                if "clip_start_time" in msg:
                    ts = ts - msg["clip_start_time"]
                # align timestamps to the specified fps intervals
                ts = math.floor(ts / 0.5) * timestamp_step
                sorted_timestamps.append(ts)

                points = list(row.points[i])
                # sort points by x
                if self.point_sort_by == "xy":
                    # sort by x first and then by y
                    points = sorted(points, key=lambda p: (p["x"], p["y"]))
                elif self.point_sort_by == "yx":
                    points = sorted(points, key=lambda p: (p["y"], p["x"]))
                sorted_points.append(points)

            msg["points"] = sorted_points
            msg["timestamps"] = sorted_timestamps

            video2msgs[video_path] = video2msgs.get(video_path, []) + [msg]
            if self.flat or self.max_seconds > 0:
                metadata = {
                    "points": sorted_points,
                    "timestamps": sorted_timestamps,
                    "count": msg["count"],
                    "subset": "object"
                }
                if fake_timestamp_fps is not None:
                    metadata["fake_timestamp_fps"] = fake_timestamp_fps
                if self.max_seconds > 0:
                    metadata.update({
                        "clip_start_time": msg["clip_start_time"],
                        "clip_end_time": msg["clip_end_time"],
                    })
                msg.update({
                    "video": video_path,
                    "metadata": metadata
                })
                formatted_data.append(msg)
        if not self.flat and self.max_seconds < 0:
            for video_path, msgs in video2msgs.items():
                example = {
                    "video": video_path,
                    "message_list": msgs,
                }
                formatted_data.append(example)
        return formatted_data

    def format_example(self, example, rng, split: str):
        if self.render_as_box3d and rng.random() < self.render_as_box3d:
            if not self.replicate:
                return set_example_style(example, "video_points_as_3d_det")
            example = set_example_style(example, f"video_{rng.choice(self.mode)}")
            return add_style_copies(example, "video_points_as_3d_det")
        return set_example_style(example, f"video_{rng.choice(self.mode)}")


class MotionBenchCaptionConfig(ListDatasetConfig):
    """Video Localized Narratives dataset"""
    video_path: ClassVar[str] = join(VIDEO_DATA_HOME, "MotionBench/MotionBenchCaption-train/videos")
    caption_path: ClassVar[str] = join(VIDEO_DATA_HOME, "MotionBench/MotionBenchCaption-train/train.jsonl")
    qa_path: ClassVar[str] = join(VIDEO_DATA_HOME, "MotionBench/MotionBenchCaption-train/motionbench_qa.parquet")
    flat: bool = False

    @classmethod
    def download(cls, n_procs=1, videos=True):
        """The captions and videos from zai-org/MotionBench"""
        home = dirname(dirname(cls.video_path))
        if not exists(cls.caption_path) or (videos and not exists(cls.video_path)):
            hf_snapshot("zai-org/MotionBench", home, n_procs,
                        ["MotionBenchCaption-train/train.jsonl"] + (["MotionBenchCaption-train/videos/*"] if videos else []))

    @property
    def name(self):
        return "motionbench_train"

    def build_data(self, split: str):
        assert split in ["train"], f"Invalid split: {split}"
        video2qa = {}
        # data = pd.read_parquet(resource_path(self.qa_path))
        # for ex_id, row in data.iterrows():
        #     video_path = join(self.video_path, row['video_path'])
        #     qa_list = row["mc_qa_list"]
        #     msgs = []
        #     for q_id, ex in enumerate(qa_list):
        #         question = ex["Question"]
        #         answer = ex["Answer"]
        #
        #         neg_options = list(ex["NegativeAnswers"])
        #         answer_idx = random.randint(0, len(neg_options))
        #         neg_options.insert(answer_idx, answer)
        #         assert answer_idx < len(neg_options), f"Answer index {answer_idx} out of bounds for options {neg_options}"
        #         msg = dict(
        #             question=question,
        #             answer_idx=answer_idx,
        #             options=neg_options,
        #             style="video_multiple_choice",
        #             category=ex["Category"] if "Category" in ex else None,
        #         )
        #         msgs.append(msg)
        #     video2qa[video_path] = video2qa.get(video_path, []) + msgs


        json_path = self.caption_path
        data = pd.read_json(resource_path(dirname(json_path), basename(json_path)), lines=True, orient='records')
        data_list = []
        for i, row in data.iterrows():
            video_path = join(self.video_path, row['video_path'])
            qa_msgs = video2qa.get(video_path, [])

            msg = dict(
                text=row['motion_caption'],
                style="video_motion_caption"
            )
            formatted_ex = {
                "video"       : video_path,
                "message_list": [msg]+qa_msgs
            }
            data_list.append(formatted_ex)

        return data_list

    def format_example(self, example, rng, split: str):
        return example


class VSIBenchConfig(BaseDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 16
    multi_image: bool = False
    max_frames: int = 32
    keep_in_memory: bool = False

    @property
    def name(self):
        return "vsi_bench"

    def get_default_evaluator(self, n_to_log=None):
        return VSIBenchEval(n_to_log=n_to_log)

    @classmethod
    def download(cls, n_procs=1, videos=True):
        if videos:
            VSIBench.download(n_procs)
        else:
            datasets.load_dataset_builder(VSIBench.PATH).download_and_prepare()

    def build(self, split: str) -> 'VSIBench':
        return VSIBench(split, multi_image=self.multi_image, max_frames=self.max_frames, keep_in_memory=self.keep_in_memory)


class VSIBench(Dataset):
    PATH = "nyu-visionx/VSI-Bench"
    MCA_QUESTION_TYPES = [
        "object_rel_direction_easy",
        "object_rel_direction_medium",
        "object_rel_direction_hard",
        "object_rel_distance",
        "route_planning",
        "obj_appearance_order",
    ]
    NA_QUESTION_TYPES = [
        "object_abs_distance",
        "object_counting",
        "object_size_estimation",
        "room_size_estimation",
    ]

    @classmethod
    def download(cls, n_procs=1):
        from huggingface_hub import snapshot_download
        import zipfile
        from pathlib import Path

        logging.info(f"Downloading VSI-Bench...")
        snapshot_download(
            repo_id=cls.PATH,
            repo_type="dataset",
            revision="main",
            local_dir=join(VIDEO_DATA_HOME, "VSI-Bench"),
            local_dir_use_symlinks=False,
        )

        for subset in ["arkitscenes", "scannet", "scannetpp"]:
            zip_path = join(VIDEO_DATA_HOME, "VSI-Bench", f"{subset}.zip")
            extract_dir = join(VIDEO_DATA_HOME, "VSI-Bench")
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(extract_dir)
            Path(zip_path).unlink()
        
        datasets.load_dataset_builder(cls.PATH).download_and_prepare()

    def __init__(self, split: str, multi_image: bool = False, max_frames: int = 32, keep_in_memory=False):
        assert split == "test"
        self.multi_image = multi_image
        self.max_frames = max_frames
        self.split = split
        self.dataset = datasets.load_dataset(
            self.PATH, split=split, keep_in_memory=keep_in_memory
        )

    def __len__(self):
        return len(self.dataset)
    
    def sample_frames(self, video_path: str):
        from torchcodec.decoders import VideoDecoder
        video_dec = VideoDecoder(video_path, seek_mode="exact", num_ffmpeg_threads=1)
        n_frames = video_dec.metadata.num_frames
        indices = np.linspace(
            0,
            n_frames-1,
            num=min(self.max_frames, n_frames),
            endpoint=True,
            dtype=np.int32
        )
        frames = video_dec.get_frames_at(indices).data.numpy().transpose(0, 2, 3, 1)
        frames = [frame for frame in frames]
        return frames
    
    def qo_template(self, question: str, question_type: str, options: Optional[List[str]] = None):
        if question_type in self.NA_QUESTION_TYPES:
            prompt = "\n".join([question, "Do not response anything other than a single number!"])
        else:
            prompt = "\n".join(
                [
                    question,
                    "Options:",
                    "\n".join(options),
                    "Answer with the option's letter from the given choices directly.",
                ]
            )
            options = [opt[2:].lstrip() for opt in options]
        return prompt, options
    
    def get(self, item, rng):
        ex = self.dataset[item]
        video_path = join(
            VIDEO_DATA_HOME,
            "VSI-Bench",
            ex["dataset"],
            ex["scene_name"] + ".mp4",
        )

        prompt, options = self.qo_template(ex["question"], ex["question_type"], ex["options"])
        out = dict(
            question=prompt,
            answer=ex["ground_truth"],
            metadata=dict(
                example_id=ex["id"],
                question_type=ex["question_type"],
            )
        )

        if self.multi_image:
            out["image"] = self.sample_frames(video_path)
            style = "eval_multi_image_mc" if options is not None else "eval_multi_image_da"
        else:
            out["video"] = video_path
            style = "video_eval_multiple_choice" if options is not None else "video_eval_short_answer"
        
        out["style"] = style
        if options is not None:
            out["metadata"]["options"] = options
        
        return out


if __name__ == "__main__":
    # dataset = CLEVRER(split)
    # print(f"Total samples: {len(dataset)}")
    # dataset = STAR(split)
    # print(f"Total samples: {len(dataset)}")
    # dataset = FunQA(split)
    # print(f"Total samples: {len(dataset)}")
    # dataset = TGIF(split)
    # print(f"Total samples: {len(dataset)}")
    # ds = TempCompass(split="validation", task="captioning")
    # splits = ["train"] # , "val"]
    # for split in splits:
    #     for dataset_cls in [FunQA,]: #TGIF, CLEVRER ,STAR,IntentQA,  VideoLocalizedNarratives, RoadTextVQA
    #         # 10k*14 -> 20k, 3*30 -> 10k, 4*50 -> 22k, 60*3.5, 3*8, 7.5*4, 2*4
    #         for flat in [False]: # , True
    #             # for answer_type in ["open_ended", "multi_choice", "all"]:
    #             print(f"Loading {dataset_cls.__name__} with split {split} and flat={flat}")
    #             ds = dataset_cls(split, flat=flat, answer_type="multi_choice") #   max_per_video=10
    #             print(f"Total samples: {len(ds)}")
    #             # ds = dataset_cls(split, flat=flat, include_multiple_correct=True) #  answer_type="multi_choice" max_per_video=10
    #             # print(f"Total samples: {len(ds)}")
    # ds = AcademicTrackingPointsConfig(max_points=60, mode="point_count", max_seconds=63, load_clip_times_from_metadata=True).build("train")
    ds = AcademicTrackingPointsConfig(max_points=60, subset="all", mode="point_count", flat=True, max_seconds=63, load_clip_times_from_metadata=True).build("val")
    print(len(ds))
    breakpoint()