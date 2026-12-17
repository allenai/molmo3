"""Embodied-reasoning (ER) benchmarks.

Examples match molmo2's ``olmo/data/er_benchmarks.py``, so metrics are comparable with it.
Data lives under ``MOLMO_DATA_DIR/torch_datasets/er_benchmarks/``; task names are registered in
``er_registry.py``, and the pointing, yes/no and trace benchmarks are scored by the evaluators in
``olmo/eval/er_pointing_eval.py``.
"""
import io
import json
import logging
import os
import re
import subprocess
import zipfile
import zlib
from os.path import exists, join
from pathlib import Path
from typing import ClassVar, List, Optional

import datasets
import numpy as np
from datasets.exceptions import DatasetNotFoundError
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image, ImageDraw

from olmo.data.academic_datasets import BLINKConfig
from olmo.data.academic_datasets_manual import PointBenchConfig
from olmo.data.dataset import DATA_HOME, ListDatasetConfig
from olmo.eval.er_pointing_eval import (
    ErMcLetterEval,
    ErPioS3Eval,
    ErPointingEval,
    ErTraceEval,
    ErYesNoEval,
    PointMotionBenchEval,
    TraceSpatial3DEval,
    TraceSpatialEval,
)
from olmo.eval.molmo_prediction_evaluators import VqaEval

log = logging.getLogger(__name__)

ER_BENCHMARKS_HOME = join(DATA_HOME, "er_benchmarks")


def strip_terminal_punctuation(instruction):
    """Drop a trailing ".", "?" or "!", since trace prompts splice the instruction in before a period."""
    return instruction.strip().rstrip(".?!").strip()


# ############################################################################
# Shared helpers (ported verbatim from molmo2/olmo/data/er_benchmarks.py so the
# parsing behaviour -- and therefore the scores -- match exactly)
# ############################################################################


def _to_bool_mask(mask) -> np.ndarray:
    """Convert a PIL image or array mask to a boolean (H, W) array"""
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = np.any(mask > 127, axis=2)
    elif mask.dtype != bool:
        mask = mask > 127
    return mask


def _decode_image(image):
    """Decode an image stored as a PIL image, raw bytes, or a {"bytes": ...} dict"""
    if isinstance(image, dict) and "bytes" in image:
        image = image["bytes"]
    if isinstance(image, bytes):
        image = Image.open(io.BytesIO(image)).convert("RGB")
    return image


def _example_image(ex):
    """Get the image from an example that stores it as `image` or `images[0]`,
    possibly as raw bytes"""
    return _decode_image(ex["images"][0] if "images" in ex else ex["image"])


def _polygons_to_mask(polygons, height, width) -> np.ndarray:
    """Rasterize COCO-style polygons [[x1, y1, ..., xN, yN], ...] to a bool mask"""
    mask = Image.new("1", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for poly in polygons:
        coords = [float(v) for v in poly]
        draw.polygon(list(zip(coords[::2], coords[1::2])), fill=1)
    return np.array(mask, dtype=bool)


_TAG_RE = re.compile(r"<type>.*?</type>|</?[a-z_]+>", re.DOTALL)


def _parse_tagged_json(answer):
    """Parse VABench `answer` strings like '<type>fsd_free_point</type>{...json...}',
    passing through answers already stored as parsed objects"""
    if not isinstance(answer, str):
        return answer
    return json.loads(_TAG_RE.sub("", answer).strip())


# CausalSpatial embeds options in two formats: "(A) Yes, (B) No or (C) Not
# sure." and "A. xxx; B. xxx; ... F. Not Sure." (occasionally with no space
# after the dot, e.g. "E.Removing"); ERQA additionally uses "A: xxx B: xxx"
# and "A) xxx B) xxx"
_MC_PAREN_RE = re.compile(r"\(([A-F])\)\s*")
_MC_DOT_RE = re.compile(r"(?<![A-Za-z0-9])([A-F])\.(?!\d)\s*")
_MC_COLON_RE = re.compile(r"(?<![A-Za-z0-9])([A-F]):\s*")
_MC_HALF_PAREN_RE = re.compile(r"(?<![A-Za-z0-9])([A-F])\)\s*")


def _parse_mc_options(text, allow_unordered=False):
    """Parse embedded multiple-choice text into
    (question_without_options, list_of_options)"""
    for marker_re in (_MC_PAREN_RE, _MC_DOT_RE, _MC_COLON_RE, _MC_HALF_PAREN_RE):
        markers = [(m.start(), m.end(), m.group(1)) for m in marker_re.finditer(text)]
        letters = [m[2] for m in markers]
        # Markers must be increasing from A to guard against stray
        # capital-letter-period matches in the question text; gaps are allowed
        # (one collision question has a corrupted "E." marker) with options
        # kept index-aligned to their letters. allow_unordered additionally
        # accepts unique letters in scrambled order (some MindCube questions
        # embed the options out of order)
        ordered = len(letters) >= 2 and letters[0] == "A" and letters == sorted(set(letters))
        unordered_ok = (allow_unordered and len(letters) >= 2 and "A" in letters
                        and len(set(letters)) == len(letters))
        if not (ordered or unordered_ok):
            continue
        question = text[:markers[0][0]].strip()
        question = re.sub(r"answer by$", "", question, flags=re.IGNORECASE).strip()
        options = [""] * (ord(max(letters)) - ord("A") + 1)
        for i, (_, end, letter) in enumerate(markers):
            content = text[end:markers[i + 1][0]] if i + 1 < len(markers) else text[end:]
            content = content.strip().rstrip(";,.").strip()
            if content.lower().endswith(" or"):
                content = content[:-3].rstrip(",").strip()
            options[ord(letter) - ord("A")] = content
        return question, options
    return text, []


_ANSWER_LETTER_RE = re.compile(r"^\(?([A-Fa-f])(?:[).:]|\s|$)")


def _answer_letter_to_idx(answer, options):
    """Answer index from formats like 'A', 'A.', '(A) content', or the option
    text itself"""
    answer = answer.strip()
    match = _ANSWER_LETTER_RE.match(answer)
    if match:
        idx = ord(match.group(1).upper()) - ord("A")
        if idx < len(options):
            return idx
    for idx, option in enumerate(options):
        if option.strip().lower() == answer.lower():
            return idx
    raise ValueError(f"Cannot match answer {answer!r} to options {options}")


_ERQA_INSTRUCTION_RE = re.compile(r"\s*Please answer directly with only the letter.*$",
                                  re.DOTALL | re.IGNORECASE)


def _parse_erqa_options(question):
    """Option texts from an ERQA question, which embeds them as
    'Choices: A. xxx B. xxx ... Please answer directly with only the letter...'"""
    tail = _ERQA_INSTRUCTION_RE.sub("", question.split("Choices:")[-1])
    _, options = _parse_mc_options(tail)
    if options:
        return options
    # Some questions ask about lettered points marked in the image, making the
    # choices just the letters themselves ("Choices: A. A. B. B. ..."), which
    # the general parser rejects as non-increasing; the letter accuracy metric
    # only needs the letters as option texts
    letters = sorted(set(_MC_DOT_RE.findall(tail)))
    if letters and letters[0] == "A" and letters == [
            chr(ord("A") + i) for i in range(len(letters))]:
        return letters
    return []


# ############################################################################
# Multiple-choice benchmarks
#
# molmo2 sets the evaluator and generation length in `eval_utils.py`; here they
# ride on the config. The values below mirror molmo2 exactly:
#   embspatial / sat / causal_spatial -> vqa_eval="mc"
#   erqa                              -> vqa_eval="muir_bench_mc"
#   cv_bench / mindcube               -> ErMcLetterEval
#   max_new_tokens                    -> 32 (128 for causal_spatial)
# ############################################################################


class EmbSpatialConfig(ListDatasetConfig):
    """EmbSpatial-Bench (arXiv:2406.05756)

    3,640 multiple-choice questions probing 6 egocentric spatial relations
    (left/right/above/under/close/far) in embodied indoor scenes (MP3D,
    ScanNet, AI2-THOR). Options are rendered with the standard `a_okvqa_mc`
    template and scored with the `mc` metric; `category` is the relation.
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 32
    HF_ID: ClassVar[str] = "Phineas476/EmbSpatial-Bench"
    HOME: ClassVar[str] = join(ER_BENCHMARKS_HOME, "embspatial_bench")

    keep_in_memory: bool = False

    @property
    def name(self):
        return "embspatial"

    @classmethod
    def download(cls, n_procs=1):
        if exists(cls.HOME):
            return
        src = hf_hub_download(cls.HF_ID, "embspatial_bench.json", repo_type="dataset")
        with open(src) as f:
            data = json.load(f)
        # The release stores images as base64 strings; decode to jpeg bytes
        import base64
        ds = datasets.Dataset.from_list([
            dict(
                image=base64.b64decode(ex["image"]),
                question=ex["question"],
                options=ex["answer_options"],
                answer_idx=ex["answer"],
                relation=ex["relation"],
                question_id=ex["question_id"],
                data_source=ex["data_source"],
            ) for ex in data
        ])
        log.info(f"EmbSpatial-Bench: {len(ds)} examples")
        ds.save_to_disk(cls.HOME)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VqaEval("mc", n_to_log=n_to_log)

    def build_data(self, split: str):
        # single-split benchmark; `split` accepted for registry compatibility
        return datasets.load_from_disk(self.HOME, keep_in_memory=self.keep_in_memory)

    def format_example(self, example, rng, split: str):
        ex = example
        return dict(
            style="a_okvqa_mc",
            image=_example_image(ex),
            question=ex["question"].strip(),
            options=list(ex["options"]),
            answer_idx=int(ex["answer_idx"]),
            metadata=dict(
                example_id=ex["question_id"],
                category=ex["relation"],
                data_source=ex["data_source"],
            ),
        )


class ErqaConfig(ListDatasetConfig):
    """ERQA: Embodied Reasoning QA (Gemini Robotics, arXiv:2503.20020)

    400 multiple-choice questions (287 single-image, 113 multi-image with up
    to 16 images) over robot-manipulation and egocentric scenes, spanning 8
    question types (spatial/action/trajectory reasoning, state estimation,
    pointing, ...). The choices and answer-format instruction are embedded in
    the question, which is kept verbatim; scored by letter accuracy
    (`muir_bench_mc`), matching the official exact-letter-match harness.

    Data comes from the FlagEval/ERQA parquet mirror of the official TFRecord
    (github.com/embodiedreasoning/ERQA). The official harness interleaves
    images at `visual_indices` character offsets in the question; here images
    are passed in order before the question instead (indices kept in metadata).

    NOTE: needs `--device_batch_size 1` (16-image questions) and a preprocessor
    `max_images` >= 16.
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 32
    HF_ID: ClassVar[str] = "FlagEval/ERQA"
    SPLIT: ClassVar[str] = "test"
    HOME: ClassVar[str] = join(ER_BENCHMARKS_HOME, "erqa")

    keep_in_memory: bool = False

    @property
    def name(self):
        return "erqa"

    @classmethod
    def download(cls, n_procs=1):
        if exists(cls.HOME):
            return
        ds = datasets.load_dataset(cls.HF_ID, split=cls.SPLIT)
        log.info(f"ERQA: {len(ds)} examples, columns={ds.column_names}")
        ds.save_to_disk(cls.HOME)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VqaEval("muir_bench_mc", n_to_log=n_to_log)

    def build_data(self, split: str):
        # single-split benchmark; `split` accepted for registry compatibility
        return datasets.load_from_disk(self.HOME, keep_in_memory=self.keep_in_memory)

    def format_example(self, example, rng, split: str):
        ex = example
        question = ex["question"].strip()
        options = _parse_erqa_options(question)
        answer = ex["answer"].strip().upper()
        answer_idx = ord(answer) - ord("A")
        if not options or not (0 <= answer_idx < len(options)):
            raise ValueError(
                f"Cannot parse options for ERQA {ex['question_id']}: {question!r}")
        images = [_decode_image(image) for image in ex["images"]]
        return dict(
            style="mantis_instruct_mc" if len(images) > 1 else "eval_multiple_choice",
            image=images if len(images) > 1 else images[0],
            question=question,
            answer=answer,
            metadata=dict(
                options=options,
                answer_idx=answer_idx,
                example_id=ex["question_id"],
                category=ex["question_type"],
                visual_indices=list(ex["visual_indices"]),
            ),
        )


class SATConfig(ListDatasetConfig):
    """SAT: Spatial Aptitude Training (arXiv:2412.07755)

    Multiple-choice spatial reasoning; subset `test` is the 150-example
    real-image dynamic benchmark split, `val` the 4k synthetic validation
    split. Motion questions have two images (before/after) and use the
    multi-image MC style. Option order is shuffled per example since the
    stored order is biased (per the dataset card). NOTE: the SAT paper
    reports circular eval on `test`; we report plain accuracy.

    Because options are shuffled with the per-example rng, the dataset must be
    fetched with the same seeded rng in generation and scoring.
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 32
    HF_ID: ClassVar[str] = "array/SAT"
    SUBSETS: ClassVar[tuple] = ("val", "test")
    HOME: ClassVar[str] = join(ER_BENCHMARKS_HOME, "sat")

    subset: str = "test"
    keep_in_memory: bool = False

    @property
    def name(self):
        return "sat" if self.subset == "test" else "sat_synthetic_val"

    @classmethod
    def download(cls, n_procs=1):
        # load per-subset parquet directly; the full builder also fetches the
        # much larger train/static splits
        for subset in cls.SUBSETS:
            local = join(cls.HOME, subset)
            if exists(local):
                continue
            ds = datasets.load_dataset(
                "parquet", split="train",
                data_files=f"hf://datasets/{cls.HF_ID}/SAT_{subset}.parquet")
            log.info(f"SAT/{subset}: {len(ds)} examples, columns={ds.column_names}")
            ds.save_to_disk(local)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VqaEval("mc", n_to_log=n_to_log)

    def build_data(self, split: str):
        if self.subset not in self.SUBSETS:
            raise ValueError(f"Unknown subset {self.subset}")
        # single-split subsets; `split` accepted for registry compatibility
        return datasets.load_from_disk(
            join(self.HOME, self.subset), keep_in_memory=self.keep_in_memory)

    def format_example(self, example, rng, split: str):
        ex = example
        images = [_decode_image(image) for image in ex["image_bytes"]]
        options = [str(x) for x in ex["answers"]]
        answer = str(ex["correct_answer"])
        if answer not in options:
            raise ValueError(f"SAT answer {answer!r} not in options {options}")
        order = rng.permutation(len(options))
        options = [options[i] for i in order]
        return dict(
            style="mantis_instruct_mc" if len(images) > 1 else "a_okvqa_mc",
            image=images if len(images) > 1 else images[0],
            question=ex["question"].strip(),
            options=options,
            answer_idx=options.index(answer),
            metadata=dict(category=ex["question_type"]),
        )


_MINDCUBE_FIRST_OPTION_RE = re.compile(r"\s+A\.\s+")
_MINDCUBE_OPTION_SPLIT_RE = re.compile(r"\s+(?=[A-D]\.\s)")
_MINDCUBE_OPTION_PREFIX_RE = re.compile(r"^[A-D]\.\s*")


def _parse_mindcube_options(question):
    """(question_without_options, options) for MindCube's inline
    "... A. xxx B. xxx C. xxx D. xxx" questions.

    Matches the reference ER eval protocol's parser, so the rendered prompt is
    the same. It differs from
    `_parse_mc_options` only in keeping an option's trailing period ("No." on
    87 of the 1,050 tinybench questions, 1,102 of the full 21,154). Parses
    every question of both subsets (verified 2026-08-24). Identical to
    molmo2's ``er_benchmarks._parse_mindcube_options``.
    """
    first = _MINDCUBE_FIRST_OPTION_RE.search(question)
    if not first:
        return question, []
    options = []
    for opt in _MINDCUBE_OPTION_SPLIT_RE.split(question[first.start():].strip()):
        opt = opt.strip()
        if opt and len(opt) > 2:
            content = _MINDCUBE_OPTION_PREFIX_RE.sub("", opt).strip()
            if content:
                options.append(content)
    return question[:first.start()].strip(), options


class MindCubeConfig(ListDatasetConfig):
    """MindCube: spatial mental modeling from limited views (arXiv:2506.21458)

    Multiple-choice questions over 2-4 photos of a scene from different
    viewpoints (settings: among / around / rotation / translation, tracked as
    `category`; the paper's question `type`, e.g. `three_view` / `2_frame`,
    as `question_type`). Subset `full` is the complete 21,154-question
    benchmark, `tinybench` the official 1,050-question subsample -- the split
    the reference protocol reports.

    The inline "A. xxx B. xxx" options are parsed out and rendered through the
    standard MC template under the `multi_image_mc` style; 32 new tokens; scored
    by `ErMcLetterEval` (the reference letter extractor, letters up to D, with a
    per-`question_type` breakdown).
    Examples are byte-identical to molmo2's `MindCube`.
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 32
    HF_ID: ClassVar[str] = "MLL-Lab/MindCube"
    SUBSETS: ClassVar[tuple] = ("full", "tinybench")
    FILES: ClassVar[dict] = {"full": "MindCube.jsonl", "tinybench": "MindCube_tinybench.jsonl"}
    HOME: ClassVar[str] = join(ER_BENCHMARKS_HOME, "mindcube")

    subset: str = "full"

    @property
    def name(self):
        return "mindcube_full" if self.subset == "full" else "mindcube_tinybench"

    @classmethod
    def download(cls, n_procs=1):
        if exists(join(cls.HOME, "data", "raw", "MindCube.jsonl")):
            return
        zip_path = hf_hub_download(cls.HF_ID, "data.zip", repo_type="dataset")
        os.makedirs(cls.HOME, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            # the zip root is a data/ directory with raw/*.jsonl and images
            zf.extractall(cls.HOME)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return ErMcLetterEval(n_to_log=n_to_log)

    def build_data(self, split: str):
        if self.subset not in self.SUBSETS:
            raise ValueError(f"Unknown subset {self.subset}")
        # single-split subsets; `split` accepted for registry compatibility
        with open(join(self.HOME, "data", "raw", self.FILES[self.subset])) as f:
            return [json.loads(line) for line in f if line.strip()]

    def format_example(self, example, rng, split: str):
        ex = example
        question, options = _parse_mindcube_options(ex["question"])
        answer = ex["gt_answer"].strip().upper()
        answer_idx = ord(answer) - ord("A")
        if len(options) < 2 or not (0 <= answer_idx < len(options)):
            # the reference falls back to the verbatim question here, but no
            # question of either subset needs it
            raise ValueError(f"Cannot parse options for MindCube {ex['id']}: {question!r}")
        images = [join(self.HOME, "data", p) for p in ex["images"]]
        return dict(
            style="multi_image_mc",
            image=images,
            question=question,
            options=options,
            answer_idx=answer_idx,
            metadata=dict(
                example_id=ex["id"],
                answer_idx=answer_idx,
                max_letter="D",
                category=ex["id"].split("_")[0],
                question_type=str(ex["type"]),
            ),
        )


class CVBenchConfig(ListDatasetConfig):
    """CV-Bench: the Cambrian-1 vision-centric benchmark (arXiv:2406.16860)

    2,638 multiple-choice questions repurposing classic vision tasks over
    ADE20K / COCO / Omni3D images: 2D counting (788) and spatial relation
    (650), 3D relative depth (600) and distance (600); `task` is tracked as
    `category` and the 2D / 3D `type` as `question_type`. Two to six
    options, answers up to (F).

    Protocol: the release's
    pre-formatted `prompt` ("... Select from the following choices.\n(A) ...")
    is passed through verbatim (`user_qa`), 32 new tokens, scored by
    `ErMcLetterEval` (the reference letter extractor, letters up to H, with
    a per-task breakdown). Staged from the `test_2d` + `test_3d` parquet
    files of `nyu-visionx/CV-Bench` (the repo's default `test` config).
    Examples are byte-identical to molmo2's `CVBench`.
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 32
    HF_ID: ClassVar[str] = "nyu-visionx/CV-Bench"
    PARQUETS: ClassVar[tuple] = ("test_2d.parquet", "test_3d.parquet")
    HOME: ClassVar[str] = join(ER_BENCHMARKS_HOME, "cv_bench")

    keep_in_memory: bool = False

    @property
    def name(self):
        return "cv_bench"

    @classmethod
    def download(cls, n_procs=1):
        if exists(cls.HOME):
            return
        files = [hf_hub_download(cls.HF_ID, name, repo_type="dataset") for name in cls.PARQUETS]
        ds = datasets.load_dataset("parquet", data_files={"test": files})["test"]
        # keep the encoded image bytes (the parquet stores them as such)
        ds = ds.cast_column("image", datasets.Image(decode=False))
        ds = ds.map(lambda ex: {"image": ex["image"]["bytes"]},
                    remove_columns=["image"], features=datasets.Features(
                        {**{k: v for k, v in ds.features.items() if k != "image"},
                         "image": datasets.Value("binary")}))
        log.info(f"CV-Bench: {len(ds)} examples")
        ds.save_to_disk(cls.HOME)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return ErMcLetterEval(n_to_log=n_to_log)

    def build_data(self, split: str):
        # single-split benchmark; `split` accepted for registry compatibility
        return datasets.load_from_disk(self.HOME, keep_in_memory=self.keep_in_memory)

    def format_example(self, example, rng, split: str):
        ex = example
        answer_idx = ord(ex["answer"].strip("()").upper()) - ord("A")
        return dict(
            style="user_qa",
            image=_example_image(ex),
            question=ex["prompt"],
            answer=ex["answer"],
            metadata=dict(
                example_id=int(ex["idx"]),
                options=list(ex["choices"]),
                answer_idx=answer_idx,
                max_letter="H",
                category=ex["task"],
                question_type=ex["type"],
                source=ex["source"],
            ),
        )


class CausalSpatialConfig(ListDatasetConfig):
    """CausalSpatial: object-centric causal spatial reasoning VQA
    (https://huggingface.co/datasets/Mwxinnn/CausalSpatial)

    Multiple-choice questions about physical outcomes (collision,
    compatibility, occlusion, physics, realworld subsets; 1541 examples
    total). Synthetic subsets embed options in the question with a letter
    answer -- collision uses 'A. xxx; B. xxx; ...' (up to F), the others
    '(A) Yes, (B) No or (C) Not sure.'; realworld stores an explicit options
    list with a text answer. All are converted to the standard `a_okvqa_mc`
    format and scored with the `mc` VQA metric.
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 128
    HF_ID: ClassVar[str] = "Mwxinnn/CausalSpatial"
    SUBSETS: ClassVar[tuple] = ("collision", "compatibility", "occlusion", "physics", "realworld")
    HOME: ClassVar[str] = join(ER_BENCHMARKS_HOME, "causal_spatial")

    subset: str = "collision"
    keep_in_memory: bool = False

    @property
    def name(self):
        return f"causal_spatial_{self.subset}"

    @classmethod
    def download(cls, n_procs=1):
        for subset in cls.SUBSETS:
            local = join(cls.HOME, subset)
            if exists(local):
                continue
            try:
                ds = datasets.load_dataset(cls.HF_ID, subset, split="train")
            except ValueError:
                # In case subsets are stored as splits rather than configs
                ds = datasets.load_dataset(cls.HF_ID, split=subset)
            log.info(f"CausalSpatial/{subset}: {len(ds)} examples, columns={ds.column_names}")
            ds.save_to_disk(local)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VqaEval("mc", n_to_log=n_to_log)

    def build_data(self, split: str):
        if self.subset not in self.SUBSETS:
            raise ValueError(f"Unknown subset {self.subset}")
        # single-split benchmark; `split` accepted for registry compatibility
        return datasets.load_from_disk(
            join(self.HOME, self.subset), keep_in_memory=self.keep_in_memory)

    def format_example(self, example, rng, split: str):
        ex = example
        if ex.get("options"):
            # realworld: explicit options list, answer given as text or letter
            question = ex["question"].strip()
            options = list(ex["options"])
        else:
            question, options = _parse_mc_options(ex["question"])
            if not options:
                raise ValueError(
                    f"Could not parse options from CausalSpatial/{self.subset} "
                    f"question: {ex['question']!r}")
        return dict(
            style="a_okvqa_mc",
            image=_example_image(ex),
            question=question,
            options=options,
            answer_idx=_answer_letter_to_idx(ex["answer"], options),
            metadata=dict(
                example_id=ex["id"],
                category=self.subset,
            ),
        )


# ############################################################################
# Pointing / yes-no / trace benchmarks
#
# molmo2 sets the style in the dataset class and the evaluator + generation
# length in `eval_utils.py`; here the last two ride on the config. The values
# below mirror molmo2 exactly:
#   refspatial_bench_* / where2place / robospatial_home_context / vabench_p /
#   point_it_out*                       -> ErPointingEval,      max_tokens 256
#   robospatial_home_context_ma2        -> ErPointingEval,      max_tokens 1024
#   robospatial_home_{configuration,compatibility}
#                                       -> ErYesNoEval,         max_tokens 32
#   vabench_v / sharerobot_v            -> ErTraceEval,         max_tokens 256
#   tracespatial_bench                  -> TraceSpatialEval,    max_tokens 256
#   tracespatial_bench_3d               -> TraceSpatial3DEval,  max_tokens 256
#   blink_relative_depth                -> VqaEval("muir_bench_mc"), 32
# ############################################################################


# MolmoAct2 paper-time prompt surgery (VLMEvalKit):
# the canonical BAAI/RefSpatial-Bench stores the instruction (`prompt`) and
# the "[(x1, y1), ...]" answer-format directive (`suffix`) as separate
# fields, and the paper-time loader reads only `prompt` -- so its RefSpatial
# prompts carry no format directive at all. RoboSpatial questions ship with
# the directive inline; the paper-time eval strips it (and appends a
# Molmo-native pointing instruction, see RoboSpatialHomeConfig). Our mirrors
# bake the directive into the question text, so the _ma2 variants strip it.
_MA2_TUPLE_DIRECTIVE_RE = re.compile(
    r"\s*Your answer should be formatted as a list of tuples.*$",
    flags=re.IGNORECASE | re.DOTALL)


# SINCE 2026-10-28 the BARE task names render the request as a plain
# "Point to ..." instruction and the release's own directive-bearing question
# is the opt-in ``_directive``. All variants keep the ``pointing`` style.
#
#   point_prompt=True     (the DEFAULT, bare names) -- the directive sentence
#       is gone and the request is restated as "Point to ...", the phrasing a
#       native-pointing checkpoint is trained on.
#   strip_directive=True  (``_nodirective``) -- the minimal edit: delete the
#       directive sentence, change nothing else. The request keeps the
#       release's own wording ("Locate several points within ...", "Please
#       point out ..."), isolating the directive's effect from the rephrasing's.
#   directive_prompt=True (``_directive``) -- the release question verbatim,
#       the column's prompt until 2026-10-28.
#
# WHY THE DEFAULT MOVED. The directive is honored, not ignored: ErPointingEval
# parses "[(x1, y1), ...]" tuples alongside native point tags, so a checkpoint
# that obeys it answers in text and a base molmo3 invents coordinates
# (stage2-allv8 ck30000: 0.02 / 0.00 / 0.01 success). Measured over 24 stage-2
# checkpoints under the strict decoder, "Point to ..." moved Where2Place +11.7
# and RoboSpatial-context +25.5 point_rate against the release question and
# took unclosed point lists from 13.2% / 29.3% to 0.3% / 0.0%. RefSpatial
# barely moves (+0.5): its questions are singular already. ``_nodirective`` is
# the WORST of the three on the two plural benchmarks -- deleting the sentence
# removes the length cue while leaving "several points", so the model opens a
# list it cannot close.
#
# Unlike ``ma2_prompt`` none of these is a paper-reproduction switch. The
# rules below were derived from, and verified against, every row of the
# staged releases:
#
#   Where2Place           100/100 rows, 52 distinct lead-in phrasings, all of
#                         the form "<verb> <quantifier> <noun> <preposition>".
#   RoboSpatial-Home ctx  122/122 rows, a single phrasing behind an
#                         "In the image, there is a <object>." sentence whose
#                         object always reappears in the request itself, so
#                         dropping that sentence loses nothing.
#   RefSpatial-Bench      277/277 rows read "Please point out/to ...", which
#                         `_point` normalises to "Point to ...". Note our
#                         RefSpatial SFT trains on the release's own wording,
#                         so for this benchmark `_nodirective` is the variant
#                         that matches training.
_POINT_INTRO_RE = re.compile(
    r"^In the image,\s*there (?:is|are)\s+(?:an?|the)?\s*.+?\.\s*",
    flags=re.IGNORECASE)
# the two misspellings are in the Where2Place release, not typos here
_POINT_LEAD_RE = re.compile(
    r"^(?:locate|find|identify|select|pinpoint|indicate|detect)\s+"
    r"(?:several|some|a few|one or more|sevaral)\s+"
    r"(?:points?|spots?|places?|locations?)\s+"
    r"(?:within|witihin|inside|in|at|on|to)\s+",
    flags=re.IGNORECASE)
# "Find the free space that ...", where the target follows the verb directly
_POINT_BARE_LEAD_RE = re.compile(
    r"^(?:locate|find|identify|select|pinpoint|indicate|detect)\s+(?=the\s)",
    flags=re.IGNORECASE)
# RefSpatial-Bench's own imperative
_POINT_PLEASE_LEAD_RE = re.compile(
    r"^please\s+point\s+(?:out|to)\s+", flags=re.IGNORECASE)


def _prompt_variant_suffix(ma2_prompt: bool, point_prompt: bool,
                           strip_directive: bool, directive_prompt: bool) -> str:
    """Task-name suffix for the prompt variant flags; at most one may be set.

    Since 2026-10-28 ``point_prompt`` is the default, so the BARE task names
    carry no suffix and the release's own directive-bearing question is the
    opt-in ``_directive``. A config saved before the switch spells the old
    prompt as ``point_prompt=False`` with nothing else set, which lands on
    ``_directive`` here -- i.e. it still reproduces what it recorded.
    """
    return {"ma2": "_ma2", "nodirective": "_nodirective",
            "point": "", "directive": "_directive"}[_prompt_variant(
                ma2_prompt, point_prompt, strip_directive, directive_prompt)]


def _prompt_variant(ma2_prompt: bool, point_prompt: bool,
                    strip_directive: bool, directive_prompt: bool) -> str:
    """Which prompt the flags select: ma2 | nodirective | point | directive.

    ``point_prompt`` is a DEFAULT, not a choice, so any one of the three
    explicit opt-ins overrides it -- ``Config(ma2_prompt=True)`` keeps
    working unchanged. Two explicit opt-ins at once is a mistake and raises.
    """
    chosen = [name for name, on in (("ma2_prompt", ma2_prompt),
                                    ("strip_directive", strip_directive),
                                    ("directive_prompt", directive_prompt)) if on]
    if len(chosen) > 1:
        raise ValueError(
            f"prompt variants are mutually exclusive, got {' + '.join(chosen)}")
    if ma2_prompt:
        return "ma2"
    if strip_directive:
        return "nodirective"
    if directive_prompt:
        return "directive"
    return "point" if point_prompt else "directive"


def _variant_of(cfg) -> str:
    """The prompt variant a benchmark config selects."""
    return _prompt_variant(cfg.ma2_prompt, cfg.point_prompt,
                           cfg.strip_directive, cfg.directive_prompt)


def _strip_format_directive(question: str) -> str:
    """Drop the trailing "...formatted as a list of tuples..." directive."""
    return _MA2_TUPLE_DIRECTIVE_RE.sub("", question).strip()


def _as_point_request(question: str, drop_intro: bool = False) -> str:
    """Restate a RoboPoint-style request as a Molmo-native pointing instruction.

    Falls back to the directive-stripped question unchanged if no lead-in
    matches, so an unseen phrasing degrades to "directive removed" rather than
    to a mangled prompt.
    """
    text = _strip_format_directive(question)
    if drop_intro:
        text = _POINT_INTRO_RE.sub("", text).strip()
    for pattern in (_POINT_LEAD_RE, _POINT_BARE_LEAD_RE, _POINT_PLEASE_LEAD_RE):
        rewritten, n_subs = pattern.subn("Point to ", text, count=1)
        if n_subs:
            return rewritten.strip()
    return text


class RefSpatialBenchConfig(ListDatasetConfig):
    """RefSpatial-Bench (RoboRefer, arXiv:2506.04308)

    Referring expressions over cluttered tabletop/indoor scenes with three
    subsets: `location` (point at an object), `placement` (point at free space),
    and `unseen` (held-out spatial relation combinations). Ground truth is a
    region mask; the standard metric is whether the predicted point(s) fall
    inside it.

    The canonical repo (JingkunAn/RefSpatial-Bench, fields `prompt`/`rgb`) is
    gated on HF; download() falls back to the ungated per-subset Zray26
    mirrors (fields `question`/`image`, same 100/100/77 examples, with the
    question holding the official full prompt including the "[(x1, y1), ...]"
    answer-format instruction that the evaluator parses alongside point tags).
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 256
    HF_ID: ClassVar[str] = "JingkunAn/RefSpatial-Bench"
    MIRROR_ID: ClassVar[str] = "Zray26/refspatial-bench-{subset}"
    SUBSETS: ClassVar[tuple] = ("location", "placement", "unseen")
    HOME: ClassVar[str] = join(ER_BENCHMARKS_HOME, "refspatial_bench")

    subset: str = "location"
    ma2_prompt: bool = False
    # the 2026-10-28 default: the "Point to ..." request (see the note above)
    point_prompt: bool = True
    strip_directive: bool = False
    directive_prompt: bool = False
    keep_in_memory: bool = False

    @property
    def name(self):
        suffix = _prompt_variant_suffix(
            self.ma2_prompt, self.point_prompt, self.strip_directive,
            self.directive_prompt)
        return f"refspatial_bench_{self.subset}{suffix}"

    @classmethod
    def download(cls, n_procs=1):
        for subset in cls.SUBSETS:
            local = join(cls.HOME, subset)
            if exists(local):
                continue
            try:
                ds = datasets.load_dataset(cls.HF_ID, split=subset)
            except (FileNotFoundError, DatasetNotFoundError):
                ds = datasets.load_dataset(cls.MIRROR_ID.format(subset=subset), split="test")
            log.info(f"RefSpatial-Bench/{subset}: {len(ds)} examples, columns={ds.column_names}")
            ds.save_to_disk(local)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return ErPointingEval(n_to_log=n_to_log)

    def build_data(self, split: str):
        if self.subset not in self.SUBSETS:
            raise ValueError(f"Unknown subset {self.subset}")
        # single-split benchmark; `split` accepted for registry compatibility
        return datasets.load_from_disk(
            join(self.HOME, self.subset), keep_in_memory=self.keep_in_memory)

    def format_example(self, example, rng, split: str):
        ex = example
        question = ex["prompt"] if "prompt" in ex else ex["question"]
        variant = _variant_of(self)
        if variant == "point":
            # every RefSpatial row reads "Please point out/to ..."; normalise
            # it to the bare "Point to ..." imperative
            question = _as_point_request(question)
        elif variant in ("ma2", "nodirective"):
            # paper-time prompts are the bare `prompt` field -- no
            # answer-format suffix (see _MA2_TUPLE_DIRECTIVE_RE note)
            question = _strip_format_directive(question)
        # variant == "directive": the release question verbatim
        return dict(
            # ma2_prompt: the MolmoAct2 paper-time protocol passes the official
            # question through the plain user_qa template instead of the pointing style
            style="user_qa" if self.ma2_prompt else "pointing",
            image=ex["rgb"] if "rgb" in ex else ex["image"],
            question=question,
            metadata=dict(
                mask=_to_bool_mask(ex["mask"]),
                category=self.subset,
                object=ex.get("object"),
                step=ex.get("step"),
            ),
        )


class Where2PlaceConfig(ListDatasetConfig):
    """Where2Place (RoboPoint, arXiv:2406.10721)

    100 real-world images asking for points in free space described by a
    spatial relation (e.g. "to the left of the mug"). Ground truth is a region
    mask; the standard metric is the fraction of predicted points inside it.

    The HF repo is an imagefolder with `images/`, `masks/`, and
    `point_questions.jsonl`.
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 256
    REPO_ID: ClassVar[str] = "wentao-yuan/where2place"
    HOME: ClassVar[str] = join(ER_BENCHMARKS_HOME, "where2place")

    ma2_prompt: bool = False
    # the 2026-10-28 default: the "Point to ..." request (see the note above)
    point_prompt: bool = True
    strip_directive: bool = False
    directive_prompt: bool = False

    @property
    def name(self):
        return "where2place" + _prompt_variant_suffix(
            self.ma2_prompt, self.point_prompt, self.strip_directive,
            self.directive_prompt)

    @classmethod
    def download(cls, n_procs=1):
        if exists(join(cls.HOME, "point_questions.jsonl")):
            return
        os.makedirs(cls.HOME, exist_ok=True)
        snapshot_download(repo_id=cls.REPO_ID, repo_type="dataset", local_dir=cls.HOME)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return ErPointingEval(n_to_log=n_to_log)

    @staticmethod
    def _field(ex, keys, source):
        for k in keys:
            if k in ex:
                return ex[k]
        raise KeyError(f"None of {keys} found in example from {source}, has {list(ex)}")

    def build_data(self, split: str):
        # single-split benchmark; `split` accepted for registry compatibility
        with open(join(self.HOME, "point_questions.jsonl")) as f:
            return [json.loads(line) for line in f if line.strip()]

    def format_example(self, example, rng, split: str):
        ex = example
        image_file = self._field(ex, ["image", "image_path", "image_id"], "point_questions.jsonl")
        question = self._field(ex, ["question", "text", "prompt"], "point_questions.jsonl")
        variant = _variant_of(self)
        if variant == "point":
            # drop the tuple directive and restate as a pointing instruction;
            # ma2_prompt deliberately leaves the question alone (its prompt is
            # identical to the directive one's)
            question = _as_point_request(question)
        elif variant == "nodirective":
            question = _strip_format_directive(question)
        stem = os.path.splitext(os.path.basename(str(image_file)))[0]
        # the release stores some masks only as jpg (png preferred when present)
        mask_path = join(self.HOME, "masks", stem + ".png")
        if not exists(mask_path):
            mask_path = join(self.HOME, "masks", stem + ".jpg")
        mask = PointBenchConfig.load_mask(mask_path)
        return dict(
            # ma2_prompt: see RefSpatialBenchConfig.format_example
            style="user_qa" if self.ma2_prompt else "pointing",
            image=join(self.HOME, "images", os.path.basename(str(image_file))),
            question=question,
            metadata=dict(mask=mask, image_file=str(image_file)),
        )


class RoboSpatialHomeConfig(ListDatasetConfig):
    """RoboSpatial-Home (arXiv:2411.16537)

    350 questions over real home scenes in three subsets: `context` (122
    pointing questions -- point somewhere in the region satisfying a spatial
    relation, scored against the ground-truth mask with `ErPointingEval`) and
    `configuration` / `compatibility` (123 + 105 yes/no spatial questions,
    scored with `ErYesNoEval`). The context headline is `ErPointingEval`'s
    `robospatial` key since 2026-10-29: the official RoboSpatial-Eval rule,
    any of the first two emitted points in the mask (our parse, its selection).

    Questions are kept verbatim from the release, including the official
    answer-format instructions ("[(x1, y1), ...]" tuples for context -- which
    the evaluator parses alongside Molmo point tags -- and "Answer yes or no.").
    The depth images shipped with the benchmark are not used.

    `mc_prompt` (yes/no subsets only, protocol variant since 2026-10-31) asks
    the question as a two-option MC under `a_okvqa_mc` -- Yes / No in an
    order fixed per question (crc32 of its text, so every checkpoint sees the
    same letters), the formatter's "Only return the correct answer option."
    listing -- instead of the bare `eval_short_answer` question (which molmo3
    renders under the `vqa2:` prefix). It is the shape
    er15_qa_cosmos's yes/no rows train in (`yes_no_as_options`). The
    release's trailing "Answer yes or no." is dropped (`_mc`) unless
    `mc_keep_directive` (`_mc_directive`). Scored by `ErYesNoEval` through
    the metadata `yes_idx`.

    COMPATIBILITY PROTOCOL (since 2026-11-01): the bare
    `robospatial_home_compatibility` IS the MC-with-directive form
    (`mc_prompt` + `mc_keep_directive`, what `_mc_directive` was), and the
    old `vqa2:` short-answer question is the opt-in `_sa`. `configuration`
    keeps the short-answer default and its `_mc` / `_mc_directive` variants.
    The field defaults stay False, so a config saved before the switch (no
    `mc_prompt` key) still names itself `_sa` -- what it recorded; the
    registry builds the bare compatibility name with both flags set.
    """
    HF_ID: ClassVar[str] = "chanhee-luke/RoboSpatial-Home"
    SUBSETS: ClassVar[tuple] = ("context", "configuration", "compatibility")
    HOME: ClassVar[str] = join(ER_BENCHMARKS_HOME, "robospatial_home")
    YES_NO_DIRECTIVE: ClassVar[str] = "Answer yes or no."

    subset: str = "context"
    ma2_prompt: bool = False
    # the 2026-10-28 default: the "Point to ..." request (see the note above)
    point_prompt: bool = True
    strip_directive: bool = False
    directive_prompt: bool = False
    mc_prompt: bool = False
    mc_keep_directive: bool = False
    keep_in_memory: bool = False

    @property
    def name(self):
        if self.subset != "context":
            if self.mc_keep_directive and not self.mc_prompt:
                raise ValueError("mc_keep_directive needs mc_prompt")
            if self.subset == "compatibility":
                # MC + directive is the bare name since 2026-11-01 (see above)
                suffix = ("" if self.mc_keep_directive else "_mc") if self.mc_prompt else "_sa"
            else:
                suffix = ("_mc_directive" if self.mc_keep_directive else "_mc") if self.mc_prompt else ""
            return f"robospatial_home_{self.subset}{suffix}"
        if self.mc_prompt:
            raise ValueError("mc_prompt is for the yes/no subsets, not context")
        suffix = _prompt_variant_suffix(
            self.ma2_prompt, self.point_prompt, self.strip_directive,
            self.directive_prompt)
        return f"robospatial_home_{self.subset}{suffix}"

    @property
    def DEFAULT_MAX_TOKENS(self):
        """Per-subset budget, since one class serves three molmo2 task names.

        A property rather than the usual ClassVar because ``eval_utils`` gives
        the three names three different values; ``generation_evaluator`` reads
        this off the *instance*, so the override resolves correctly.
        """
        if self.subset != "context":
            return 32  # yes/no answers, as the other MC benchmarks
        if self.ma2_prompt:
            # MolmoAct2 paper-time value: the rewritten prompt elicits long
            # Molmo-native point sequences that truncate at 256/512
            return 1024
        return 256

    @classmethod
    def download(cls, n_procs=1):
        for subset in cls.SUBSETS:
            local = join(cls.HOME, subset)
            if exists(local):
                continue
            ds = datasets.load_dataset(cls.HF_ID, split=subset)
            log.info(f"RoboSpatial-Home/{subset}: {len(ds)} examples, columns={ds.column_names}")
            ds.save_to_disk(local)

    def get_default_evaluator(self, n_to_log=None):
        if self.subset == "context":
            return ErPointingEval(n_to_log=n_to_log)
        return ErYesNoEval(n_to_log=n_to_log)

    def build_data(self, split: str):
        if self.subset not in self.SUBSETS:
            raise ValueError(f"Unknown subset {self.subset}")
        # single-split benchmark; `split` accepted for registry compatibility
        return datasets.load_from_disk(
            join(self.HOME, self.subset), keep_in_memory=self.keep_in_memory)

    def format_example(self, example, rng, split: str):
        ex = example
        if self.subset == "context":
            question = ex["question"].strip()
            variant = _variant_of(self)
            if variant == "ma2":
                # paper-time rewrite (VLMEvalKit convert_pointing_prompt):
                # strip the directive, append a Molmo pointing instruction
                question = (_strip_format_directive(question)
                            + " Point to the areas that the prompt asked.")
            elif variant == "point":
                # drop the directive and the redundant "In the image, there is
                # a <object>." sentence, then restate as a pointing request
                question = _as_point_request(question, drop_intro=True)
            elif variant == "nodirective":
                # directive only: the "In the image, ..." sentence and the
                # release's own wording stay exactly as shipped
                question = _strip_format_directive(question)
            return dict(
                style="user_qa" if self.ma2_prompt else "pointing",
                image=ex["img"],
                question=question,
                metadata=dict(
                    mask=_to_bool_mask(ex["mask"]),
                    category=self.subset,
                ),
            )
        if self.mc_prompt:
            question = ex["question"].strip()
            if not self.mc_keep_directive:
                if not question.endswith(self.YES_NO_DIRECTIVE):
                    raise ValueError(f"no trailing {self.YES_NO_DIRECTIVE!r}: {question!r}")
                question = question[:-len(self.YES_NO_DIRECTIVE)].rstrip()
            answer = ex["answer"].strip()
            # order fixed by the question text, not the rng: every checkpoint
            # and rerun sees the same letter for the same answer
            options = ["Yes", "No"] if zlib.crc32(ex["question"].encode()) % 2 == 0 else ["No", "Yes"]
            yes_idx = options.index("Yes")
            return dict(
                style="a_okvqa_mc",
                image=ex["img"],
                question=question,
                options=options,
                answer_idx=yes_idx if answer.lower() == "yes" else 1 - yes_idx,
                metadata=dict(
                    answer=answer,
                    yes_idx=yes_idx,
                    category=self.subset,
                ),
            )
        return dict(
            style="eval_short_answer",
            image=ex["img"],
            question=ex["question"].strip(),
            answer=ex["answer"].strip(),
            metadata=dict(
                answer=ex["answer"].strip(),
                category=self.subset,
            ),
        )


class VABenchPConfig(ListDatasetConfig):
    """VABench-P: placement pointing (Embodied-R1, arXiv:2508.13998)

    300 tabletop-manipulation scenes; the model must point at where the object
    should be placed for the task in `problem`. The HF release provides the
    target region as a binary `mask` image (0/255, image-sized) rather than
    the answer-JSON bbox used in Embodied-R1's own eval script; the metric is
    the fraction of predicted points inside it (`point_rate` in
    `ErPointingEval`).
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 256
    HF_ID: ClassVar[str] = "IffYuan/VABench-P"
    SPLIT: ClassVar[str] = "test"
    HOME: ClassVar[str] = join(ER_BENCHMARKS_HOME, "vabench_p")

    keep_in_memory: bool = False

    @property
    def name(self):
        return "vabench_p"

    @classmethod
    def download(cls, n_procs=1):
        if exists(cls.HOME):
            return
        ds = datasets.load_dataset(cls.HF_ID, split=cls.SPLIT)
        log.info(f"VABench-P: {len(ds)} examples, columns={ds.column_names}")
        ds.save_to_disk(cls.HOME)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return ErPointingEval(n_to_log=n_to_log)

    def build_data(self, split: str):
        # single-split benchmark; `split` accepted for registry compatibility
        return datasets.load_from_disk(self.HOME, keep_in_memory=self.keep_in_memory)

    def format_example(self, example, rng, split: str):
        ex = example
        return dict(
            # `pointing`, like the rest of the ER pointing suite. A no-op on
            # molmo2 checkpoints (`demo_or_style_v2` renders it as an empty
            # prefix); on molmo3 (`style_and_length_v3`) it is the literal
            # "pointing:" prefix.
            style="pointing",
            image=_example_image(ex),
            question=ex["problem"].strip(),
            metadata=dict(
                mask=_to_bool_mask(ex["mask"]),
                example_id=ex["id"],
            ),
        )


# A leading English article, lower-cased when PIO-S1 is restated as "Point to ..."
_LEADING_ARTICLE_RE = re.compile(r"^(A|An|The)\b")


class PointItOutConfig(ListDatasetConfig):
    """Point-It-Out (PIO) S1/S2: embodied visual grounding
    (https://github.com/xavihart/PIO)

    ~500 human-curated grounding questions: S1 = object reference under
    constraints (location/part/appearance), S2 = task-centric grounding
    (recommendation, affordance, next-state). Ground truth is a COCO-style
    polygon, rasterized here to a mask and scored with `ErPointingEval`
    (point-in-region). Note the official `eval_s1s2.py` reports a
    normalized-IoU metric for bbox-output models; our numbers follow the
    pointing protocol instead. The prompt is the official PIO Molmo
    template (xavihart/PIO `prompts/molmo.txt`) verbatim by default; the
    three switches below take it apart. S3 (visual traces, LLM-judged) is
    ``PioS3Config`` below.
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 256
    REPO_URL: ClassVar[str] = "https://github.com/xavihart/PIO"
    HOME: ClassVar[str] = join(ER_BENCHMARKS_HOME, "pio")
    STAGES: ClassVar[tuple] = ("s1", "s2", "s1s2")
    # `lang` values that are already imperatives and need no "Point to" wrapper
    IMPERATIVE_PREFIXES: ClassVar[tuple] = (
        "point", "identify", "find", "locate", "show", "mark", "indicate")
    # The abstention ban from the official PIO Molmo wrapper
    # (xavihart/PIO `prompts/molmo.txt`, used for allenai/Molmo-7B-D-0924 and
    # Molmo-72B-0924), verbatim. Every S1/S2 example has a ground-truth
    # region, so an empty point list is always a miss; the molmo3 finetunes
    # abstain on 2.6-6.6% of S1 (their pixmo rehearsal teaches "<points>
    # with no coordinates" for absent objects), and this sentence is what the
    # benchmark's own authors appended for Molmo to stop that.
    NO_ABSTAIN_NOTE: ClassVar[str] = (
        'Note: The object referenced in the question always exists, so do not '
        'respond with "I don\'t know." / "There are none"')
    # The other two pieces of the official Molmo template (xavihart/PIO
    # `prompts/molmo.txt`, byte-for-byte; `{question}` is the raw `lang`, S1
    # and S2 alike -- the official loop never wraps or distinguishes them):
    #
    #     Point to one or more points that best correspond to the following question:
    #     {question}
    #     Note: The object referenced in the question always exists, so do not respond with "I don't know." / "There are none"
    #
    #     Please DO NOT output any other texts besides points!
    #
    # The pointing instruction LEADS and the `lang` sits on its own line,
    # unlike our wrapper; the last line is an output-format footer.
    OFFICIAL_LEAD: ClassVar[str] = (
        "Point to one or more points that best correspond to the following question:")
    OFFICIAL_FOOTER: ClassVar[str] = "Please DO NOT output any other texts besides points!"

    stage: str = "s1s2"
    # THE DEFAULT SINCE 2026-10-28 (all three switches left None, the bare
    # task names) is PER STAGE:
    #
    #   S1  "Point to {lang}."  -- every S1 `lang` is a bare noun phrase (229
    #       of 229, 193 opening "the"), so it is restated mechanically: the
    #       leading article lower-cased ("Point to a road sign on the
    #       bridge."), exactly one terminal period. The wrapper below, minus
    #       its capitalised "Point to A ...".
    #   S2  OFFICIAL_LEAD + "\n" + raw lang, no note, no footer -- S2 `lang`
    #       is mostly a wh-question or a situation ("I'm thirsty. What could
    #       help?"; 242 of 271 contain "?"), which no mechanical rule turns
    #       into "Point to X", so the official lead stays and only the note
    #       and footer go (= the `_lead` cell).
    #
    # Both drop the abstention note and the footer. The bet: the training
    # side now pairs every "Point to" request with a single-point answer
    # (`_ptprompt` mixtures), so "one or more points" and the note -- which
    # pushed ER finetunes to 4+ points on a third to a half of S1 and cost
    # 3-10 S1 points under point_rate -- are no longer what keeps the model
    # pointing. Watch S2 no_pred: the note is what erased the wrapper-era
    # abstentions (er_evud - VSR/EgoClip 64.6% -> 6.6%).
    #
    # Spelling any switch selects an explicit cell and then ALL THREE must be
    # spelled. From 2026-10-23 to 2026-10-28 the default was all three on,
    # prompts/molmo.txt verbatim, now the `_official` cell; before that, our
    # own wrapper (all off, `_ours`). The 2026-10-23 switch was
    # made on the four stage-2 checkpoints below plus the replayv7 /
    # replayv8 intermediate steps (10k-50k): weighted S1+S2 under the
    # official template reads +1.5 to +9.6 over the wrapper on every
    # replayv8 step and every replayv7 step from 30k on (er_rbqa-2ep@65 72.6
    # -> 72.7, pointing-2ep@7000 71.1 -> 65.7 -- that one emits 3+ points on
    # "one or more points" -- replayv7@49449 68.8 -> 70.2, replayv8@54301
    # 68.4 -> 71.8), the lead ("Point to one or more points ...") carrying
    # the S1 gain and the abstention note erasing the empty-list misses.
    # Every other combination is a protocol variant under its own task name.
    #
    #   official_lead  OFFICIAL_LEAD + "\n" + raw lang, instead of our wrapper
    #                  ("Point to {lang}." / "{question} Point to the answer
    #                  in the image.")
    #   no_abstain     append NO_ABSTAIN_NOTE on its own line after the question
    #   footer         append "\n\n" + OFFICIAL_FOOTER last
    #
    #   lead note footer  task-name suffix
    #   (all None)        (none)               the per-stage default above
    #    x    x    x      _official            prompts/molmo.txt verbatim, the
    #                                          2026-10-23..10-28 column
    #    -    -    -      _ours                our wrapper, the pre-2026-10-23 column
    #    -    x    -      _noabstain
    #    -    -    x      _footer
    #    -    x    x      _noabstain_footer
    #    x    -    -      _lead
    #    x    x    -      _official_nofooter   (named before the design was filled in)
    #    x    -    x      _lead_footer
    #
    # A bare-named predictions dir holds whichever prompt was the default when
    # it ran; its metrics.json `eval_config.data.dataset` says which: no
    # `official_lead` key = `_ours` era, all three True = `_official` era, all
    # three null = this default. collect_er_results.py marks every non-current
    # one (OURS_PROMPT_MARK).
    official_lead: Optional[bool] = None
    no_abstain: Optional[bool] = None
    footer: Optional[bool] = None

    def _switches(self, stage):
        """(official_lead, no_abstain, footer, tidy_s1) for an example of `stage`."""
        flags = (self.official_lead, self.no_abstain, self.footer)
        if all(f is None for f in flags):
            # the per-stage default: S1 plain "Point to ...", S2 official lead
            return (stage == "s2", False, False, stage == "s1")
        if any(f is None for f in flags):
            raise ValueError("PointItOutConfig: spell all of official_lead / no_abstain / "
                             "footer, or none of them for the per-stage default")
        return flags + (False,)

    @property
    def name(self):
        base = "point_it_out" if self.stage == "s1s2" else f"point_it_out_{self.stage}"
        key = (self.official_lead, self.no_abstain, self.footer)
        if key == (None, None, None):
            return base
        if None in key:
            self._switches(self.stage)      # raises with the message above
        suffix = {
            (True, True, True): "_official",
            (False, False, False): "_ours",
            (False, True, False): "_noabstain",
            (False, False, True): "_footer",
            (False, True, True): "_noabstain_footer",
            (True, False, False): "_lead",
            (True, True, False): "_official_nofooter",
            (True, False, True): "_lead_footer",
        }[key]
        return base + suffix

    @classmethod
    def download(cls, n_procs=1):
        if exists(join(cls.HOME, "data", "s1s2.json")):
            return
        subprocess.run(
            ["git", "clone", "--depth", "1", cls.REPO_URL, cls.HOME], check=True)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return ErPointingEval(n_to_log=n_to_log)

    def build_data(self, split: str):
        if self.stage not in self.STAGES:
            raise ValueError(f"Unknown stage {self.stage}")
        # single-split benchmark; `split` accepted for registry compatibility
        with open(join(self.HOME, "data", "s1s2.json")) as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = list(data.values())
        if self.stage != "s1s2":
            data = [x for x in data if str(x["s1_or_s2"]).lower() == self.stage]
        return data

    def format_example(self, example, rng, split: str):
        ex = example
        # `lang` mixes bare referring expressions ("carrots"), full questions
        # ("Where should I pour the water?"), and imperatives ("Identify the
        # contact point..."); without an explicit pointing instruction the
        # model captions instead of pointing. The official lead supplies it
        # for every form; the `_ours` wrapper below picks one per form.
        expr = ex["lang"].strip()
        stage = str(ex.get("s1_or_s2", self.stage)).lower()
        official_lead, no_abstain, footer, tidy_s1 = self._switches(stage)
        if official_lead:
            # the official template's lead, `lang` verbatim (its own
            # punctuation kept, as the official loop passes it)
            question = f"{self.OFFICIAL_LEAD}\n{ex['lang']}"
        elif expr.lower().startswith(self.IMPERATIVE_PREFIXES):
            question = expr
        elif expr.endswith("?"):
            question = f"{expr} Point to the answer in the image."
        elif tidy_s1:
            # the 2026-10-28 S1 default: lower-case a leading article and end
            # on exactly one period ("A road sign on the bridge." -> "Point to
            # a road sign on the bridge.")
            body = _LEADING_ARTICLE_RE.sub(lambda m: m.group(1).lower(), expr)
            question = f"Point to {body.rstrip(' .!;,')}."
        else:
            question = f"Point to {expr.rstrip('.')}."
        if no_abstain:
            question = f"{question}\n{self.NO_ABSTAIN_NOTE}"
        if footer:
            question = f"{question}\n\n{self.OFFICIAL_FOOTER}"
        return dict(
            # `pointing`, as for VABenchPConfig
            style="pointing",
            image=join(self.HOME, "data", "images_s1s2", os.path.basename(ex["image_path"])),
            question=question,
            metadata=dict(
                mask=_polygons_to_mask(ex["polygon"], ex["height"], ex["width"]),
                category=str(ex.get("subclasses", ex["s1_or_s2"])),
                stage=ex["s1_or_s2"],
            ),
        )


class PioS3Config(ListDatasetConfig):
    """Point-It-Out stage 3 (visual trace prediction) under the
    Embodied-R1.5 EmbodiedEvalKit protocol ("PIO-S3-Verified").

    100 manipulation tasks over four image subsets; the model traces the
    end-effector trajectory as 8 ordered 2D points. There is no geometric
    ground truth: scoring is an offline LLM judge over the rendered
    trajectory (the kit's ``TRAJECTORY_EVAL_PROMPT``), so generation and
    judging are separate passes. This repo has no judge: the in-loop
    ``ErPioS3Eval`` reports generation-side parse stats only, with
    ``judged=0`` marking the metrics as pre-judge.

    The prompt is the kit's (``benchmark/pio_s3.py prepare_dataset``),
    byte-for-byte: its unified trajectory template — ER1.5's ShareRobot-V
    SFT surface with the waypoint count hard-coded to 8 and a red-marker
    sentence appended — plus the format directive from its
    ``get_default_instruct`` named by ``instruct``. Note the marker
    sentence over-promises: only the 49 agibot/rt/droid images carry the
    baked-in red start marker (pose also encoded in the ``_mark_<x>_<y>``
    filename, kept in metadata for the judge's renderer); the 51
    ``droid_more`` images have neither. That is ER1.5's protocol as
    published — their HF ``IffYuan/PIO-S3`` was verified byte-identical
    to the original PIO clone's ``data/s3.json`` + ``data/images_s3``
    (100/100 images and questions, same order, 2026-08-30), which is what
    ``download()`` stages, so runs work on offline compute nodes.

    Relation to molmo2's ``PioS3`` (er_benchmarks.py there):

    - ``instruct`` names the directive baked into the question for the
      torchrun path (style ``"user_qa"``); it defaults to ``"tuples"`` --
      exactly what molmo2's ``get_dataset.py`` registers for the ``pio_s3``
      task -- so the rendered prompt is byte-identical to molmo2's.
      ``instruct=None`` is molmo2's other branch (style ``"pio_s3"``, no
      directive; the caller appends one at prompt-build time). The registry
      name keeps the ``"tuples"`` default.
    - metadata additionally carries the scalar ``marked`` flag:
      ``SavePredictions`` persists only scalar metadata, so ``start_point``
      (a list) never reaches predictions.json and molmo2's offline scorer
      re-derives it from ``image_path`` with ``_POSE_RE``; ours does the
      same, so the extra key cannot change any number — it just makes the
      49/51 split visible in the saved rows.
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 256
    HOME: ClassVar[str] = PointItOutConfig.HOME
    # EmbodiedEvalKit benchmark/pio_s3.py prompt_template, verbatim (the
    # trailing newline separates it from the format directive)
    PROMPT: ClassVar[str] = (
        "You are currently a robot performing robotic manipulation tasks. "
        "The task instruction is: {task}. Use 2D points to trace the "
        "movement trajectory of the robot arm end-effector (not the "
        "manipulated object) as it moves to complete the task. You must "
        "provide the points in the order of the trajectory, and the number "
        "of points must be 8.\n"
        "You will also be offered the starting points of the current "
        "end-effector (annotated in red marker in the given image)\n"
    )
    # The kit's get_default_instruct branches, verbatim: "tuples" is the
    # gpt/pelican/internvl/magma directive, "json" the qwen3/gemini-2.5/
    # qwen2.5/mimo one (what ER1.5's Gemini and Qwen rows saw)
    INSTRUCT: ClassVar[dict] = {
        "tuples": (
            "Your answer should be formatted as a list of tuples, i.e. "
            "[(x1, y1), ...], where each tuple contains the x and y "
            "coordinates of a point satisfying the conditions above. The "
            "coordinates should be between 0 and 1, indicating the "
            "normalized pixel locations of the points."),
        "json": (
            'The answer should be presented in JSON format as follows: '
            '[{"point_2d": [x, y]}].'),
    }
    # The marked filenames encode the normalized end-effector start pose,
    # e.g. agibot/0_mark_0.19_0.72.jpg (the original test_s3.py's regex)
    _POSE_RE: ClassVar[re.Pattern] = re.compile(
        r"_([0-9]*\.?[0-9]+)_([0-9]*\.?[0-9]+)\.(?:jpg|png)$")

    instruct: Optional[str] = "tuples"

    @property
    def name(self):
        return "pio_s3"

    @classmethod
    def download(cls, n_procs=1):
        PointItOutConfig.download(n_procs)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return ErPioS3Eval(n_to_log=n_to_log)

    def build_data(self, split: str):
        # single-split benchmark; `split` accepted for registry compatibility.
        # The benchmark index is attached per row because format_example (unlike
        # molmo2's Dataset.get) does not receive the item index, and example_id
        # keys the offline judge cache.
        with open(join(self.HOME, "data", "s3.json")) as f:
            data = json.load(f)
        return [dict(ex, _index=ix) for ix, ex in enumerate(data)]

    def format_example(self, example, rng, split: str):
        ex = example
        pose = self._POSE_RE.search(ex["image_path"])
        question = self.PROMPT.format(task=ex["lang"])
        if self.instruct:
            question += self.INSTRUCT[self.instruct]
        return dict(
            style="user_qa" if self.instruct else "pio_s3",
            image=join(self.HOME, "data", "images_s3", ex["image_path"]),
            question=question,
            metadata=dict(
                # SavePredictions persists only scalar metadata, so start_point
                # (a list) does not reach predictions.json; it can be re-derived
                # from image_path with _POSE_RE
                example_id=ex["_index"],
                task=ex["lang"],
                image_path=ex["image_path"],
                category=ex["image_path"].split("/")[0],
                marked=pose is not None,
                start_point=([float(pose.group(1)), float(pose.group(2))]
                             if pose else None),
            ),
        )


class VABenchVConfig(ListDatasetConfig):
    """VABench-V: visual trace prediction (Embodied-R1, arXiv:2508.13998)

    300 manipulation scenes; the model must produce an ordered sequence of
    waypoints moving the object to its goal. The HF release stores the 8
    ground-truth waypoints in *pixel* coordinates of the native image, so they
    are scaled to the 0-999 grid here (as `ShareRobotVConfig` does) --
    `ErTraceEval` scales predictions the same way, and the official
    EmbodiedEvalKit scales both sides identically
    (`benchmark/vabench_visual_trace.py`, `(x / width) * (1000 - 1)`). Scored
    by `ErTraceEval`, which follows the official protocol (interpolate
    predicted and ground-truth traces to a common length, then RMSE/MAE).

    Molmo predicts the trace with its native ordered point format; the
    evaluator parses points in generation order.
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 256
    HF_ID: ClassVar[str] = "IffYuan/vabench-v"
    SPLIT: ClassVar[str] = "train"
    HOME: ClassVar[str] = join(ER_BENCHMARKS_HOME, "vabench_v")

    keep_in_memory: bool = False

    @property
    def name(self):
        return "vabench_v"

    @classmethod
    def download(cls, n_procs=1):
        if exists(cls.HOME):
            return
        ds = datasets.load_dataset(cls.HF_ID, split=cls.SPLIT)
        log.info(f"VABench-V: {len(ds)} examples, columns={ds.column_names}")
        ds.save_to_disk(cls.HOME)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return ErTraceEval(n_to_log=n_to_log)

    def build_data(self, split: str):
        # single-split benchmark; `split` accepted for registry compatibility
        return datasets.load_from_disk(self.HOME, keep_in_memory=self.keep_in_memory)

    def format_example(self, example, rng, split: str):
        ex = example
        image = _example_image(ex)
        width, height = image.size
        answer = _parse_tagged_json(ex["answer"])
        trajectory = answer["trajectory"] if isinstance(answer, dict) else answer
        trajectory = np.asarray(trajectory, dtype=np.float64)
        trajectory[:, 0] = trajectory[:, 0] / width * 999
        trajectory[:, 1] = trajectory[:, 1] / height * 999
        return dict(
            style="user_qa",
            image=image,
            question=ex["problem"].strip(),
            metadata=dict(
                trajectory=trajectory,
                example_id=ex["id"],
            ),
        )


class ShareRobotVConfig(ListDatasetConfig):
    """ShareRobot-V: end-effector visual-trace prediction (Embodied-R1.5,
    arXiv:2606.11324)

    200 robot-manipulation frames with 3-7 waypoint end-effector trajectories
    built from ShareRobot (RoboBrain, arXiv:2502.21257) annotations. The
    official EmbodiedEvalKit prompt is used, including the ground-truth point
    count (minus the backbone-specific format instruction -- Molmo answers in
    its native point format). Ground-truth pixel waypoints are scaled to the
    0-999 grid here so `ErTraceEval` scores RMSE / MAE / DFD with the
    official protocol.

    Verified against the kit (`pickxiguapi/EmbodiedEvalKit` @ 5ec3a60,
    `benchmark/sharerobot_bench_trajectory.py`) via a stored kit run: the
    template matches on all 200 examples, with **one deliberate deviation**.
    Every ShareRobot-V ``problem`` ends in a period, and the kit splices it into
    "instruction is: {problem}." without stripping, so it sends
    "The task is assemble one_leg.. Use 2D points ...". We normalize with
    `strip_terminal_punctuation` so the eval prompt renders exactly like the
    aligned trace SFT data (`er_sft_datasets._BENCHMARK_PROMPT_REWRITES`). Our
    numbers are therefore internally consistent but one character from a
    kit-produced number.
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 256
    HF_ID: ClassVar[str] = "IffYuan/sharerobot_trajectory"
    SPLIT: ClassVar[str] = "train"
    HOME: ClassVar[str] = join(ER_BENCHMARKS_HOME, "sharerobot_v")

    PROMPT: ClassVar[str] = (
        "You are currently a robot performing robotic manipulation tasks. The task "
        "instruction is: {problem}. Use 2D points to trace the movement trajectory "
        "of the robotic arm (not the manipulated object) as it moves to complete "
        "the task. You must provide the points in the order of the trajectory, and "
        "the number of points must be {point_num}."
    )

    keep_in_memory: bool = False

    @property
    def name(self):
        return "sharerobot_v"

    @classmethod
    def download(cls, n_procs=1):
        if exists(cls.HOME):
            return
        ds = datasets.load_dataset(cls.HF_ID, split=cls.SPLIT)
        log.info(f"ShareRobot-V: {len(ds)} examples, columns={ds.column_names}")
        ds.save_to_disk(cls.HOME)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return ErTraceEval(n_to_log=n_to_log)

    def build_data(self, split: str):
        # single-split benchmark; `split` accepted for registry compatibility
        return datasets.load_from_disk(self.HOME, keep_in_memory=self.keep_in_memory)

    def format_example(self, example, rng, split: str):
        ex = example
        image = _example_image(ex)
        width, height = image.size
        trajectory = np.asarray(ex["answer"], dtype=np.float64)
        trajectory[:, 0] = trajectory[:, 0] / width * 999
        trajectory[:, 1] = trajectory[:, 1] / height * 999
        return dict(
            style="user_qa",
            image=image,
            question=self.PROMPT.format(
                problem=strip_terminal_punctuation(ex["problem"]),
                point_num=len(trajectory)),
            metadata=dict(
                trajectory=trajectory,
                example_id=ex["id"],
            ),
        )


def _project_to_normalized(points_xyz, intrinsics, width, height) -> np.ndarray:
    """Project (N, 3) camera-frame points to (N, 2) image coords in [0, 1]"""
    points_xyz = np.asarray(points_xyz, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    z = points_xyz[:, 2]
    u = (intrinsics[0, 0] * points_xyz[:, 0] / z + intrinsics[0, 2]) / width
    v = (intrinsics[1, 1] * points_xyz[:, 1] / z + intrinsics[1, 2]) / height
    return np.stack([u, v], -1)


class TraceSpatialBenchConfig(ListDatasetConfig):
    """TraceSpatial-Bench (RoboTracer, arXiv:2512.13660)

    100 pick&place / push&pull instructions over real cluttered indoor scenes
    (CA1M, ScanNet); the model must trace the path the target object should
    follow. Ground truth is a 3D camera-frame trajectory; following the
    official 2D setting it is projected to normalized image coordinates with
    the GT-depth intrinsics. `TraceSpatialEval` reports start-in-mask rate
    (first point vs the target-object mask), end-in-bbox rate (any of the
    last 3 points vs the projected destination box), and path RMSE / MAE /
    Hausdorff / discrete Frechet on traces arc-length-resampled to 100
    points.

    PROMPT is our *fixed* form of RoboTracer's official baseline prompt
    (`Zhoues/RoboTracer`, `Evaluation/test_benchmark.py`, the branch gated on
    "Gemini"/"Qwen" -- the one every published baseline number used). Four
    changes, each forced:

    1. Upstream's `suffix` is written as an f-string but interpolates nothing, so
       the object name in "starting from ..." is a literal -- "the toothpaste on
       the table" in 2D, "the pale blue pillow ..." in 3D. Those are exactly the
       ``target_object`` of examples 98 and 0, i.e. leftovers from testing on
       them, so 99 of 100 prompts name the wrong object in the suffix while the
       prefix names the right one. We interpolate ``target_object``.
    2. Upstream discards the dataset's natural-language ``prompt`` and rebuilds
       the task as "move {object} to {location}". That is false for the 18
       push&pull examples, where ``destination_direction`` is a verb phrase: it
       renders "move the handle of the door to close the door" behind "You have
       already pick up the handle of the door". We use ``prompt`` verbatim, as
       RoboTracer's own model branch does.
    3. The grasp clause is gated on ``category == "pick&place"`` for the same
       reason (and upstream's "pick up" is corrected to "picked up").
    4. The answer-format sentences ask for "[[x1, y1], ...]" on a 0-1000 grid.
       `er_pointing_eval._NORM_TUPLE_RE` matches only parenthesised tuples and
       deliberately rejects values above 1, so verbatim adoption would parse to
       zero points on every example; we state our own convention instead. The
       trailing "Output the point coordinates in JSON format." is dropped since
       Molmo answers in tuple text.

    Consequence: our numbers are internally comparable across models but not to
    RoboTracer's published table -- which was already true, and unavoidable given
    (1). This prompt change invalidates any stored `tracespatial_bench` model
    predictions; they must be re-inferenced, not just re-scored.
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 256
    HF_ID: ClassVar[str] = "JingkunAn/TraceSpatial-Bench"
    SPLIT: ClassVar[str] = "train"
    HOME: ClassVar[str] = join(ER_BENCHMARKS_HOME, "tracespatial_bench")

    PROMPT: ClassVar[str] = (
        "You are currently a robot performing robotic manipulation tasks.{grasp} "
        "The task instruction is: {instruction}. Please predict up to 10 key 2D "
        "trajectory points starting from {target_object} to complete the task. "
        "Your answer should be formatted as a list of tuples, i.e. [(x1, y1), "
        "(x2, y2), ...], where each tuple contains the x and y coordinates of a "
        "point. The coordinates should be between 0 and 1, indicating the "
        "normalized pixel locations of the points in the image."
    )
    # Only pick&place targets have actually been grasped
    GRASP_CLAUSE: ClassVar[str] = " You have already picked up {target_object}."

    keep_in_memory: bool = False

    @property
    def name(self):
        return "tracespatial_bench"

    def _build_question(self, ex):
        target = strip_terminal_punctuation(ex["target_object"])
        grasp = (self.GRASP_CLAUSE.format(target_object=target)
                 if ex["category"] == "pick&place" else "")
        return self.PROMPT.format(
            grasp=grasp,
            instruction=strip_terminal_punctuation(ex["prompt"]),
            target_object=target)

    @classmethod
    def download(cls, n_procs=1):
        if exists(cls.HOME):
            return
        ds = datasets.load_dataset(cls.HF_ID, split=cls.SPLIT)
        log.info(f"TraceSpatial-Bench: {len(ds)} examples, columns={ds.column_names}")
        ds.save_to_disk(cls.HOME)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return TraceSpatialEval(n_to_log=n_to_log)

    def build_data(self, split: str):
        # single-split benchmark; `split` accepted for registry compatibility
        return datasets.load_from_disk(self.HOME, keep_in_memory=self.keep_in_memory)

    def format_example(self, example, rng, split: str):
        ex = example
        # The official eval normalizes everything against the GT-depth camera;
        # predictions on the RGB image are comparable in normalized coordinates
        intrinsics = np.asarray(ex["gt_depth_intrinsics"], dtype=np.float64)
        depth_w, depth_h = ex["gt_depth"].size
        trajectory = _project_to_normalized(
            ex["trajectory"], intrinsics, depth_w, depth_h)
        # Destination box corners: center + R @ (signed extent / 2)
        center = np.asarray(ex["bbox_center"], dtype=np.float64)
        extent = np.asarray(ex["bbox_extent"], dtype=np.float64)
        rotation = np.asarray(ex["bbox_rotation"], dtype=np.float64)
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        corners = center[None, :] + (signs * extent[None, :] / 2) @ rotation.T
        corners = _project_to_normalized(corners, intrinsics, depth_w, depth_h)
        end_bbox = np.array([
            corners[:, 0].min(), corners[:, 1].min(),
            corners[:, 0].max(), corners[:, 1].max()])
        return dict(
            style="user_qa",
            image=ex["image"],
            question=self._build_question(ex),
            metadata=dict(
                trajectory_norm=trajectory,
                mask=_to_bool_mask(ex["mask"]),
                end_bbox_norm=end_bbox,
                example_id=ex["id"],
                category=ex["category"],
                step=ex["step"],
                data_source=ex["data_source"],
            ),
        )


class TraceSpatialBench3DConfig(TraceSpatialBenchConfig):
    """TraceSpatial-Bench, official 3D setting (RoboTracer, arXiv:2512.13660)

    Same 100 examples and data as `TraceSpatialBenchConfig`, but the model must
    output (x, y, depth) waypoints -- x/y as [0, 1] tuple coordinates (our SFT
    convention -- see `TraceSpatialBenchConfig.PROMPT` for why the official
    0-1000 wording cannot be adopted verbatim) and depth in absolute meters.
    `TraceSpatial3DEval` mirrors the official scorer (RoboTracer
    summarize_acc.py): predictions are back-projected with the GT-depth
    intrinsics, then scored as 3D start (<0.2 m to the target-object point
    cloud), 3D end (<0.2 m to the destination 3D box), collision-free rate
    along the trace against a TSDF occupancy grid of the scene, `success` =
    all three (the headline metric RoboBrain-2.5 reports as
    Start/End/Success), and 3D path RMSE/MAE/Hausdorff/Frechet in meters.
    Requires open3d at eval time -- it is not a dependency, so install it
    before running this one task (the import is lazy).
    """

    # Same fixed-variant-A derivation as TraceSpatialBenchConfig.PROMPT (see
    # there); only the answer-format sentences differ. Matches the wording the
    # `robocasa_3d_trace` SFT subset is supervised in.
    PROMPT: ClassVar[str] = (
        "You are currently a robot performing robotic manipulation tasks.{grasp} "
        "The task instruction is: {instruction}. Please predict up to 10 key 3D "
        "trajectory points starting from {target_object} to complete the task. "
        "Your answer should be formatted as a list of tuples, i.e. "
        "[(x1, y1, d1), (x2, y2, d2), ...], where each tuple contains the x and y "
        "coordinates of a point and its depth. The coordinates should be between "
        "0 and 1, indicating the normalized pixel locations of the points in the "
        "image. The unit of depth is meters. Do not output the unit, just the "
        "number.")

    @property
    def name(self):
        return "tracespatial_bench_3d"

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return TraceSpatial3DEval(n_to_log=n_to_log)

    def format_example(self, example, rng, split: str):
        ex = example
        # The official eval works in the GT-depth camera frame: predictions
        # are back-projected with these intrinsics against this depth map
        return dict(
            style="user_qa",
            image=ex["image"],
            question=self._build_question(ex),
            metadata=dict(
                trajectory_3d=np.asarray(ex["trajectory"], dtype=np.float64),
                mask=_to_bool_mask(ex["mask"]),
                gt_depth_mm=np.asarray(ex["gt_depth"], dtype=np.uint16),
                gt_depth_intrinsics=np.asarray(
                    ex["gt_depth_intrinsics"], dtype=np.float64),
                bbox_center=np.asarray(ex["bbox_center"], dtype=np.float64),
                bbox_extent=np.asarray(ex["bbox_extent"], dtype=np.float64),
                bbox_rotation=np.asarray(ex["bbox_rotation"], dtype=np.float64),
                example_id=ex["id"],
                category=ex["category"],
                step=ex["step"],
                data_source=ex["data_source"],
            ),
        )


class BlinkRelativeDepthConfig(BLINKConfig):
    """BLINK Relative-Depth (arXiv:2404.12390), val split.

    molmo2 registers this as ``BLINK(split, names=["Relative_Depth"])`` and
    scores it with the ``muir_bench_mc`` letter metric at 32 new tokens.
    Our ``BLINKConfig`` has no subset filter and defaults to ``BLINKEval`` over
    all 14 subsets, so this subclass narrows ``NAMES`` and restates the
    evaluator/budget to follow that protocol.

    ``format_example`` is inherited unchanged and is already byte-identical to
    molmo2's ``BLINK.get``, so only the subset selection differs.
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 32
    NAMES: ClassVar[List[str]] = ["Relative_Depth"]

    @property
    def name(self):
        return "blink_relative_depth"

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        # options are embedded verbatim in the question; the metric parses the
        # answer letter (with option-content fallbacks) like BLINK/MuirBench
        return VqaEval("muir_bench_mc", n_to_log=n_to_log)


class PointMotionBenchConfig(ListDatasetConfig):
    """PointMotionBench 3D point-trajectory forecasting (MolmoMotion,
    arXiv:2606.18558; HF `allenai/PointMotionBench`), subsets HOT3D (2,475
    egocentric manipulation clips), WorldTrack (155 clips over 4 splits) and
    DAVIS (90 third-person clips). The example dicts match molmo2's
    ``PointMotionBench``.

    Protocol is the MolmoMotion mini-SFT eval
    (`trajectory_3d_<subset>_bench_test_p8_h3_f8`): per clip
    one object and up to 3 deterministic query timestamps (earliest/middle/
    latest that fit H history + F future frames); the model sees the H=3
    history frames as video plus the history 3D coordinates rendered as a
    `<tracks coords="ts id dx dy dz ...">` block (anchor-relative deltas of
    P=8 points, quantized x1000, invisible points omitted), and must emit the
    F=8 future frames in the same format. Scored by `PointMotionBenchEval`
    (ADE/FDE/PWT in camera-frame meters + parse_rate).

    Zero-shot generalist models do not know this output format (a control run
    parses 0%): the benchmark is meaningful for checkpoints whose
    SFT includes 3D-trajectory data, and parse_rate must be read alongside
    the error metrics (ADE/FDE/PWT average over parsed examples only).

    Data (tracks + captions from HF, videos reconstructed per the dataset
    README) must be staged under `HOME`. ``launch_scripts/eval_er.py`` runs
    the group as ``er_pmb`` (its own job, ``--max_examples 512`` for hot3d
    per the source protocol; ``DEFAULT_MAX_TOKENS`` 1024 -- `<tracks>`
    answers are ~350 tokens at F=8).
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 1024
    HOME: ClassVar[str] = join(ER_BENCHMARKS_HOME, "pointmotionbench")
    SUBSETS: ClassVar[tuple] = ("hot3d", "worldtrack", "davis")
    WORLDTRACK_SPLITS: ClassVar[tuple] = ("adt_mini", "ds_mini", "po_mini", "pstudio_mini")
    # The branch's p8_h3_f8 recipe: 8 tracked points, 3 history frames
    # (the video input), 8 future timestamps to predict.
    P: ClassVar[int] = 8
    H: ClassVar[int] = 3
    F: ClassVar[int] = 8
    LABEL_HISTORY: ClassVar[str] = "3d object history"
    LABEL_FUTURE: ClassVar[str] = "3d object trajectories"

    subset: str = "hot3d"

    @property
    def name(self):
        return f"pointmotionbench_{self.subset}"

    @property
    def root(self):
        return join(self.HOME, self.subset)

    @classmethod
    def download(cls, n_procs=1):
        if exists(cls.HOME):
            return
        raise FileNotFoundError(
            f"PointMotionBench is not staged at {cls.HOME}. Download the "
            "annotations with `huggingface-cli download allenai/PointMotionBench "
            "--repo-type dataset --local-dir <dir>`, reconstruct the HOT3D/DAVIS "
            "videos per its README, and place (or symlink) the result at that "
            "path.")

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return PointMotionBenchEval(n_to_log=n_to_log)

    def build_data(self, split: str):
        # single-split benchmark; `split` accepted for registry compatibility
        assert self.subset in self.SUBSETS, self.subset
        builder = getattr(self, f"_build_{self.subset}_entries")
        entries = builder()
        # The source implementation sorts entries by file stem after building
        # (glob order differs where one stem is a prefix of another, e.g.
        # DAVIS `paragliding` vs `paragliding-launch`).
        entries.sort(key=lambda e: e["file"])
        # One row per (entry, query timestamp); the entry rides along because
        # format_example (unlike molmo2's Dataset.get) sees only the row.
        return [dict(cfg, entry=entries[cfg["entry_idx"]])
                for cfg in self._build_eval_configs(entries)]

    # -- entry builders (one dict per clip) --------------------------------

    def _build_hot3d_entries(self):
        captions_path = join(self.root, "captions.json")
        if not exists(captions_path):
            captions_path = join(self.root, "hot3d_annotations.json")
        captions = {}
        if exists(captions_path):
            with open(captions_path) as f:
                captions = json.load(f)
        entries = []
        for npz_path in sorted((Path(self.root) / "tracks").glob("*_3d.npz")):
            stem = npz_path.stem[:-3]  # strip "_3d"
            with np.load(npz_path, allow_pickle=True) as f:
                num_frames = int(f["points_3d"].shape[1])
            entries.append(dict(
                file=stem, num_frames=num_frames,
                caption=captions.get(stem, {}).get("caption", ""), obj="obj0"))
        return entries

    def _build_worldtrack_entries(self):
        entries = []
        for split_name in self.WORLDTRACK_SPLITS:
            split_root = Path(self.root) / split_name
            if not split_root.exists():
                continue
            for clip_dir in sorted(split_root.iterdir()):
                if not clip_dir.is_dir():
                    continue
                npz_path = clip_dir / f"{clip_dir.name}.npz"
                if not npz_path.exists():
                    continue
                caption = ""
                cap_path = clip_dir / "caption.json"
                if cap_path.exists():
                    try:
                        with open(cap_path) as f:
                            caption = json.load(f).get("caption", "")
                    except Exception:
                        pass
                with np.load(npz_path, allow_pickle=True) as f:
                    num_frames = int(f["tracks_XYZ"].shape[0])
                entries.append(dict(
                    file=f"{split_name}/{clip_dir.name}", num_frames=num_frames,
                    caption=caption, obj="obj0"))
        return entries

    def _build_davis_entries(self):
        entries = []
        for npz_path in sorted((Path(self.root) / "tracks").glob("*_3d.npz")):
            seq = npz_path.stem[:-3]
            with np.load(npz_path, allow_pickle=True) as f:
                d = f["points_3d"].item()
            # one object per clip: the alphabetically first (source protocol)
            obj = sorted(d.keys())[0]
            entries.append(dict(
                file=seq, num_frames=int(d[obj].shape[1]),
                caption=f"motion in DAVIS sequence {seq}", obj=obj))
        return entries

    # -- per-subset track loading ------------------------------------------

    def _load_3d(self, entry):
        """(N, T, 3) float32 camera-frame points + (N, T) bool visibility."""
        if self.subset == "hot3d":
            path = join(self.root, "tracks", f"{entry['file']}_3d.npz")
            with np.load(path, allow_pickle=True) as f:
                pts = f["points_3d"].astype(np.float32)
                vis = f["visibility"].astype(bool).squeeze(-1)
            return pts, vis
        if self.subset == "worldtrack":
            path = join(self.root, entry["file"], f"{entry['file'].split('/')[-1]}.npz")
            with np.load(path, allow_pickle=True) as f:
                pts = f["tracks_XYZ"].astype(np.float32)  # (T, N, 3)
                vis = f["visibility"].astype(bool)        # (T, N)
            return np.transpose(pts, (1, 0, 2)), vis.T
        path = join(self.root, "tracks", f"{entry['file']}_3d.npz")
        with np.load(path, allow_pickle=True) as f:
            d = f["points_3d"].item()
        pts = d[entry["obj"]].astype(np.float32)
        vis = np.isfinite(pts).all(axis=-1)  # DAVIS marks invisibility with NaN
        return pts, vis

    # -- deterministic eval-config expansion --------------------------------

    def _build_eval_configs(self, entries):
        """Per entry: up to 3 query timestamps t (earliest / middle / latest
        for which H history and F future frames fit the clip); short clips
        fall back to one clamped t with the future padded at scoring time."""
        H, F = self.H, self.F
        configs = []
        for entry_idx, entry in enumerate(entries):
            ext_start, ext_end = 0, entry["num_frames"] - 1
            t_min = ext_start + H - 1
            t_max = ext_end - F
            if t_max < t_min:
                t_list = [max(ext_start, min(ext_start + H - 1, ext_end))]
            else:
                t_mid = (t_min + t_max) // 2
                seen = set()
                t_list = []
                for t in (t_min, t_mid, t_max):
                    if t not in seen:
                        t_list.append(t)
                        seen.add(t)
            for t in t_list:
                hist_frames = list(range(max(ext_start, t - H + 1), t + 1))
                while len(hist_frames) < H:
                    hist_frames.insert(0, hist_frames[0])
                future_frames = list(range(t + 1, min(ext_end, t + F) + 1))
                configs.append(dict(entry_idx=entry_idx, t=t,
                                    hist_frames=hist_frames,
                                    future_frames=future_frames))
        return configs

    # -- text formatting -----------------------------------------------------

    @staticmethod
    def _format_tracks_text(timestamps, points_delta, visibility, label):
        frame_strings = []
        for fi, ts in enumerate(timestamps):
            parts = [f"{ts:.1f}"]
            for pi in range(points_delta.shape[0]):
                if not visibility[pi, fi]:
                    continue
                x = int(round(points_delta[pi, fi, 0] * 1000))
                y = int(round(points_delta[pi, fi, 1] * 1000))
                z = int(round(points_delta[pi, fi, 2] * 1000))
                parts.append(f"{pi + 1} {x} {y} {z}")
            if len(parts) > 1:
                frame_strings.append(" ".join(parts))
        return f'<tracks coords="{";".join(frame_strings)}">{label}</tracks>'

    # -- video frames --------------------------------------------------------

    def _load_history_frames(self, entry, hist_frames):
        """(H, height, width, 3) uint8 RGB at the history track indices."""
        if self.subset == "worldtrack":
            path = join(self.root, entry["file"], f"{entry['file'].split('/')[-1]}.npz")
            with np.load(path, allow_pickle=True) as f:
                jpegs = f["images_jpeg_bytes"]
            frames = []
            for fi in hist_frames:
                fi = max(0, min(int(fi), len(jpegs) - 1))
                img = np.array(_decode_image(bytes(jpegs[fi])))
                frames.append(img)
            return np.stack(frames, axis=0)
        if self.subset == "hot3d":
            mp4 = join(self.root, "rgbs", f"{entry['file']}.mp4")
        else:
            mp4 = join(self.root, "videos", "input_480p", f"{entry['file']}.mp4")
        from decord import VideoReader, cpu
        vr = VideoReader(mp4, ctx=cpu(0))
        idx = [max(0, min(int(fi), len(vr) - 1)) for fi in hist_frames]
        return vr.get_batch(idx).asnumpy()

    # -- dataset interface ---------------------------------------------------

    def format_example(self, example, rng, split: str):
        from olmo.data.video_loader import VideoFrames

        cfg = example
        entry = cfg["entry"]
        t, hist_frames, future_frames = cfg["t"], cfg["hist_frames"], cfg["future_frames"]
        H, F, P = self.H, self.F, self.P

        pts_3d, visibility = self._load_3d(entry)
        # Choose P points visible at the query frame t, uniformly spaced
        visible_idx = np.where(visibility[:, min(t, pts_3d.shape[1] - 1)])[0]
        if len(visible_idx) == 0:
            visible_idx = np.arange(pts_3d.shape[0])
        if len(visible_idx) >= P:
            step = len(visible_idx) / P
            chosen = visible_idx[[int(i * step) for i in range(P)]]
        else:
            chosen = np.tile(visible_idx, P // len(visible_idx) + 1)[:P]

        all_frames = hist_frames + future_frames
        n_actual_future = len(future_frames)
        traj_clean = np.nan_to_num(pts_3d[chosen][:, all_frames, :], nan=0.0)

        # Anchor: point 1 at the query frame t; everything is anchor-relative
        anchor = traj_clean[0, min(H - 1, traj_clean.shape[1] - 1), :].copy()
        traj_delta = traj_clean - anchor[np.newaxis, np.newaxis, :]
        if traj_delta.shape[1] < H + F:  # pad short futures (masked at scoring)
            pad = np.repeat(traj_delta[:, -1:, :], (H + F) - traj_delta.shape[1], axis=1)
            traj_delta = np.concatenate([traj_delta, pad], axis=1)

        vis_chosen = visibility[chosen]
        hist_vis = np.stack([vis_chosen[:, fi] for fi in hist_frames], axis=1)
        valid_mask = np.zeros((P, F), dtype=bool)
        for fi_idx in range(n_actual_future):
            valid_mask[:, fi_idx] = vis_chosen[:, future_frames[fi_idx]]

        hist_delta = traj_delta[:, :H, :].copy()
        future_delta = traj_delta[:, H:, :].copy()
        hist_delta[~hist_vis] = 0.0
        future_delta[~valid_mask] = 0.0

        input_tracks = self._format_tracks_text(
            [float(i) for i in range(H)], hist_delta, hist_vis, self.LABEL_HISTORY)
        gt_answer = self._format_tracks_text(
            [float(H + i) for i in range(F)], future_delta, valid_mask, self.LABEL_FUTURE)

        caption = entry["caption"].strip() if entry["caption"] else ""
        question = (
            f"Predict the future 3D point coordinates of {P} points over "
            f"{n_actual_future} timestamps, "
            f'given action: "{caption}", '
            f'and history 3d point coordinates: "{input_tracks}".')

        gt_future_raw = traj_clean[:, H:H + n_actual_future, :].astype(np.float32)
        if n_actual_future < F:
            if gt_future_raw.shape[1] > 0:
                pad = np.repeat(gt_future_raw[:, -1:, :], F - gt_future_raw.shape[1], axis=1)
                gt_future_raw = np.concatenate([gt_future_raw, pad], axis=1)
            else:
                gt_future_raw = np.zeros((P, F, 3), dtype=np.float32)

        frames_rgb = self._load_history_frames(entry, hist_frames)
        video = VideoFrames(
            frames=frames_rgb,
            timestamps=np.arange(len(hist_frames), dtype=np.float64),
            target_fps=1.0)

        return dict(
            style="video_qa",
            video=video,
            question=question,
            metadata=dict(
                example_id=f"traj3d_{self.subset}_bench_{entry['file']}_{entry['obj']}_t{t}",
                category=entry["file"].split("/")[0] if self.subset == "worldtrack" else self.subset,
                gt_answer=gt_answer,
                gt_anchor=anchor,
                gt_future_raw=gt_future_raw,
                gt_future_vis=valid_mask,
                n_history=len(hist_frames),
            ),
        )
