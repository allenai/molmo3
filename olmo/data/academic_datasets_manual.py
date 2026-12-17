"""Datasets the load directly from source files,
Currently not used in favour of using HF datasets"""
import copy
import json
import logging
import os
import subprocess
import zipfile
from collections import defaultdict
from os import environ, remove
from os.path import exists
from os.path import join
from pathlib import Path
from typing import ClassVar, Optional, Tuple

import datasets
import numpy as np
from PIL import Image
from cached_path import cached_path
from huggingface_hub import snapshot_download

from olmo.data.coco_val2017 import is_coco_val2017, is_val2017_image
from olmo.data.download_urls import fetch, fetch_coco_images
from olmo.data.dataset import DATA_HOME, ListDatasetConfig, SubIndexedData, FormattedData, \
    BaseDatasetConfig
from olmo.eval.molmo_prediction_evaluators import VqaEval, MulSetEval, PointBenchEval, \
    ScreenSpotEvaluator, ScreenSpotProEvaluator, OsWorldGEvaluator
from olmo.io import read_file, write_json, file_exists, list_directory
from olmo.preprocessing.image_preprocessor import save_images
from olmo.util import resource_path

log = logging.getLogger(__name__)

_VQA2_URL = "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_{}_mscoco.zip"
VQA2_FILES = {  # zip -> a file it holds
    "Questions_Train": "v2_OpenEnded_mscoco_train2014_questions.json",
    "Questions_Val": "v2_OpenEnded_mscoco_val2014_questions.json",
    "Questions_Test": "v2_OpenEnded_mscoco_test2015_questions.json",
    "Annotations_Train": "v2_mscoco_train2014_annotations.json",
    "Annotations_Val": "v2_mscoco_val2014_annotations.json",
}
VG_IMAGES_URLS = {"VG_100K": "https://cs.stanford.edu/people/rak248/VG_100K_2/images.zip",
                  "VG_100K_2": "https://cs.stanford.edu/people/rak248/VG_100K_2/images2.zip"}


if DATA_HOME is not None:
    DOWNLOADS = join(DATA_HOME, "downloads")
    CHARTQA_SOURCE = join(DATA_HOME, "chartqa")
    DOCQA_SOURCE = join(DATA_HOME, "docqa")
    INFOQA_SOURCE = join(DATA_HOME, "info_qa")
    ST_QA_SRC = join(DATA_HOME, "scene-text")
    VQA2_SOURCE = join(DATA_HOME, "vqa2")
    A_OKVQA_SOURCE = join(DATA_HOME, "a_okvqa")
    TEXT_VQA_SOURCE = join(DATA_HOME, "text_vqa")
    TALLY_QA_SOURCE = join(DATA_HOME, "tally_qa")
    FIGURE_QA_SOURCE = join(DATA_HOME, "figure_qa")
    PLOT_QA_SOURCE = join(DATA_HOME, "plot_qa")
    DVQA_SOURCE = join(DATA_HOME, "dvqa")
    MULSET_SOURCE = join(DATA_HOME, "MulSeT")
else:
    CHARTQA_SOURCE = None
    DOCQA_SOURCE = None
    INFOQA_SOURCE = None
    ST_QA_SRC = None
    VQA2_SOURCE = None
    A_OKVQA_SOURCE = None
    TEXT_VQA_SOURCE = None
    TALLY_QA_SOURCE = None
    FIGURE_QA_SOURCE = None
    PLOT_QA_SOURCE = None
    DVQA_SOURCE = None
    MULSET_SOURCE = None


class Vqa2Config(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 12
    multi_question: bool = False
    sample: Optional[int] = None
    exclude_coco_val2017: bool = True
    """Drop COCO val2017 images, drops 1 train image that is close to a val image"""
    val2017: bool = False
    """Keep only validation questions on COCO val2017 images, which training can hold out"""

    @property
    def name(self):
        if self.val2017:
            return f"coco_2017_vqa_{self.sample}" if self.sample else "coco_2017_vqa"
        if self.sample:
            return f"coco_2014_vqa_{self.sample}"
        else:
            return "coco_2014_vqa_multi"

    def get_default_evaluator(self, n_to_log=None):
        # Note: split not available at config level; evaluator is split-agnostic here
        return VqaEval("vqa_score", n_to_log=n_to_log)

    @classmethod
    def download(cls, n_procs=1):
        for name, expect in VQA2_FILES.items():
            fetch(_VQA2_URL.format(name), VQA2_SOURCE, expect)
        fetch_coco_images(VQA2_SOURCE, "train2014", "val2014", "test2015")

    def _load(self, split: str):
        if file_exists(join(VQA2_SOURCE, f"molmo_{split}.json")):
            return json.loads(read_file(join(VQA2_SOURCE, f"molmo_{split}.json")))

        if split == "test":
            q_filename = "v2_OpenEnded_mscoco_test2015_questions.json"
            image_dir = "test2015"
        else:
            q_filename = f"v2_OpenEnded_mscoco_{split}2014_questions.json"
            image_dir = f"{split}2014"
        q_filename = join(VQA2_SOURCE, q_filename)
        questions = json.loads(read_file(q_filename))

        a_filename = join(VQA2_SOURCE, f"v2_mscoco_{split}2014_annotations.json") if split != "test" else None
        if a_filename is not None:
            annotations = json.loads(read_file(a_filename))
            qa = {ann["question_id"]: ann for ann in annotations["annotations"]}
        else:
            qa = None

        grouped_by_image = defaultdict(list)
        for q in questions["questions"]:
            grouped_by_image[q["image_id"]].append(q)

        out = []
        image_ids = sorted(grouped_by_image.keys())
        for image_id in image_ids:
            qs = grouped_by_image[image_id]
            msgs = []
            for question in qs:
                anno = qa[question["question_id"]] if qa is not None else None
                answers = [x["answer"] for x in anno["answers"]] if anno is not None else None
                msgs.append(
                    dict(
                        question=question["question"],
                        answers=answers,
                        question_id=question["question_id"],
                        style="vqa2",
                    )
                )
            out.append(
                dict(
                    messages=msgs,
                    image_id=image_id,
                    image=join(VQA2_SOURCE, image_dir, f"COCO_{image_dir}_{image_id:0>12}.jpg"),
                )
            )
        write_json(join(VQA2_SOURCE, f"molmo_{split}.json"), out)
        return out

    def build_data(self, split: str):
        split = "val" if split == "validation" else split
        assert split in ["train", "val", "test"]
        dataset = self._load(split)
        if self.exclude_coco_val2017 and split == "train":
            dataset = [x for x in dataset if not is_coco_val2017(x["image"])]
        if self.val2017:
            assert split == "val", "val2017 is a subset of the validation split"
            dataset = [x for x in dataset if is_val2017_image(x["image"])]
        if not self.multi_question:
            flattened_data = []
            for item in dataset:
                for q in item["messages"]:
                    flattened_data.append(dict(
                        style=q['style'],
                        question=q["question"],
                        answers=q["answers"],
                        image=item["image"],
                        image_id=item["image_id"],
                        question_id=q["question_id"],
                    ))
            if self.sample:
                logging.info(f"Sampling {self.sample} of {len(flattened_data)} ({100*self.sample/len(flattened_data):0.1f}%)")
                np.random.RandomState(9123).shuffle(flattened_data)
                flattened_data = flattened_data[:self.sample]
            return flattened_data
        else:
            assert self.sample is None
            return dataset

    def format_example(self, example, rng, split: str):
        if self.multi_question:
            return dict(
                metadata=dict(image_id=example["image_id"]),
                image=example["image"],
                message_list=example["messages"],
            )
        else:
            return dict(
                style="vqa2",
                answers=example["answers"],
                metadata=dict(image_id=example["image_id"], example_id=example["question_id"]),
                image=example["image"],
                question=example["question"],
            )


class AOkVqaConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 32
    direct_answer: bool = False

    @property
    def name(self):
        return "a_okvqa_da" if self.direct_answer else "a_okvqa_mc"

    def get_default_evaluator(self, n_to_log=None):
        if self.direct_answer:
            return VqaEval("vqa_score", n_to_log=n_to_log)
        else:
            return VqaEval("mc", n_to_log=n_to_log)

    @classmethod
    def download(cls, n_procs=1):
        fetch("https://prior-datasets.s3.us-east-2.amazonaws.com/aokvqa/aokvqa_v1p0.tar.gz",
              A_OKVQA_SOURCE, "aokvqa_v1p0_train.json")
        fetch_coco_images(A_OKVQA_SOURCE, "train2017", "val2017", "test2017")

    def build_data(self, split: str):
        split = "val" if split == "validation" else split
        assert split in ["train", "val", "test"]
        a_filename = join(A_OKVQA_SOURCE, f"aokvqa_v1p0_{split}.json")
        data = json.loads(read_file(a_filename))

        loaded_data = []
        for ex in data:
            image_id = ex["image_id"]
            image_file_name = join(A_OKVQA_SOURCE, f"{split}2017", f"{image_id:0>12}.jpg")

            if self.direct_answer:
                if ex["difficult_direct_answer"] and split in ["val", "test"]:
                    continue
                out = dict(
                    image=image_file_name,
                    question=ex["question"],
                    answers=ex.get("direct_answers", None),
                    metadata=dict(
                        example_id=ex["question_id"]
                    )
                )
            else:
                correct_choice_idx = ex.get('correct_choice_idx', None)
                if correct_choice_idx is None:
                    out = dict(
                        image=image_file_name,
                        question=ex["question"],
                        options=ex["choices"],
                        metadata=dict(
                            example_id=ex["question_id"]
                        )
                    )
                else:
                    out = dict(
                        image=image_file_name,
                        question=ex["question"],
                        options=ex["choices"],
                        answer_idx=correct_choice_idx,
                        metadata=dict(
                            example_id=ex["question_id"]
                        )
                    )
            loaded_data.append(out)
        return loaded_data

    def format_example(self, example, rng, split: str):
        style = "a_okvqa_" + ("da" if self.direct_answer else "mc")
        return dict(**example, style=style)


class TextVqaConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 12
    _NUM_ANSWERS_PER_QUESTION: ClassVar[int] = 10
    identifier: Optional[str] = None
    exclude_coco_val2017: bool = True

    @property
    def name(self):
        return "text_vqa"

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VqaEval("vqa_score", n_to_log=n_to_log)

    @classmethod
    def download(cls, n_procs=1):
        for split in ["train", "val", "test"]:
            fetch(f"https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_{split}.json",
                  TEXT_VQA_SOURCE, f"TextVQA_0.5.1_{split}.json")
        fetch("https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip", TEXT_VQA_SOURCE, "train_images")
        fetch("https://dl.fbaipublicfiles.com/textvqa/images/test_images.zip", TEXT_VQA_SOURCE, "test_images")

    def build_data(self, split: str):
        split = "val" if split == "validation" else split
        assert split in ["train", "val", "test"]
        data = json.loads(read_file(join(TEXT_VQA_SOURCE, f"TextVQA_0.5.1_{split}.json")))['data']
        out = []
        for item in data:
            item = copy.deepcopy(item)
            item["answers"] = item.get("answers", ["" for _ in range(self._NUM_ANSWERS_PER_QUESTION)])
            image_id = item["image_id"]
            image_subfolder = "train_images" if item["set_name"] != "test" else "test_images"
            item["image"] = join(TEXT_VQA_SOURCE, image_subfolder, f"{image_id}.jpg")
            if split == "train" and self.exclude_coco_val2017 and is_coco_val2017(item["image"]):
                continue
            out.append(item)
        return out

    def format_example(self, example, rng, split: str):
        return dict(
            image=example["image"],
            question=example["question"],
            answers=example.get("answers", []),
            metadata=dict(
                image_url=example["flickr_300k_url"],
                image_id=example["image_id"],
                example_id=example["question_id"],
            ),
            style="text_vqa"
        )


class TallyQaConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 12
    IMAGE_SOURCES: ClassVar[dict] = {
        "train2014": VQA2_SOURCE,
        "val2014": VQA2_SOURCE,
        "VG_100K": TALLY_QA_SOURCE,
        "VG_100K_2": TALLY_QA_SOURCE
    }

    exclude_coco_val2017: bool = True
    """Drop COCO val2017 images and copies of them (see `coco_val2017.py`). Train has 4,052 as
    `val2014/` files, 1,062 as Visual Genome files, and 5 other COCO images that are copies."""

    @property
    def name(self):
        return "tally_qa"

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VqaEval("em", n_to_log=n_to_log)

    @classmethod
    def download(cls, n_procs=1):
        fetch("https://github.com/manoja328/tallyqa/blob/master/tallyqa.zip?raw=true", TALLY_QA_SOURCE, "train.json")
        for name, url in VG_IMAGES_URLS.items():
            fetch(url, TALLY_QA_SOURCE, name)
        fetch_coco_images(VQA2_SOURCE, "train2014", "val2014")

    def build_data(self, split: str):
        assert split in ["train", "test"]
        data = json.loads(read_file(join(TALLY_QA_SOURCE, f"{split}.json")))
        grouped_by_image = defaultdict(list)
        for ex in data:
            grouped_by_image[ex["image"]].append(ex)

        out = []
        for image, questions in grouped_by_image.items():
            if self.exclude_coco_val2017 and split == "train" and is_coco_val2017(image):
                continue
            image_id = questions[0]["image_id"]
            for q in questions:
                assert q.pop("image_id") == image_id
                assert q.pop("image") == image
                if "issimple" in q:
                    q["issimple"] = int(q["issimple"])
                else:
                    q["issimple"] = -1
            image_src, path = image.split("/")
            image_path = join(self.IMAGE_SOURCES[image_src], image_src, path)
            record = dict(
                image_id=image_id,
                image=image_path,
                questions=questions,
            )
            record["image/filename"] = image
            out.append(record)
        return out

    def format_example(self, example, rng, split: str):
        messages = []
        questions = [q["question"] for q in example["questions"]]
        answers = [q["answer"] for q in example["questions"]]
        for question, answer in zip(questions, answers):
            messages.append(dict(
                question=question,
                answer=str(answer),
                style="tally_qa"
            ))
        return dict(
            image=example["image"],
            message_list=messages,
            metadata=dict(image_id=example["image_id"])
        )


class InfoQaConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 12

    @property
    def name(self):
        return "info_qa"

    @classmethod
    def download(cls, n_procs=1):
        for split in ["train", "validation", "test"]:
            if split == "validation":
                filename = "infographicsVQA_val_v1.0_withQT.json"
            else:
                filename = f"infographicsVQA_{split}_v1.0.json"
            if not exists(join(INFOQA_SOURCE, filename)):
                raise ValueError(
                    "InfoQa requires manually downloading https://rrc.cvc.uab.es/?ch=17 (Task 3)"
                    f" please download and unzip the data into `{INFOQA_SOURCE}`"
                )

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VqaEval("ansl,em", n_to_log=n_to_log)

    def build_data(self, split: str):
        assert split in ["train", "validation", "test"]
        if split == "validation":
            filename = "infographicsVQA_val_v1.0_withQT.json"
        else:
            filename = f"infographicsVQA_{split}_v1.0.json"
        filename = join(INFOQA_SOURCE, filename)
        logging.info(f"Loading infoqa data from {filename}")
        with open(cached_path(filename, cache_dir=environ.get("MOLMO_CACHE_DIR"))) as f:
            data = json.load(f)
        out = []
        for ex in data["data"]:
            image_path = join(INFOQA_SOURCE, "images", ex.pop("image_local_name"))
            out.append(dict(
                image=image_path,
                question=ex["question"],
                answers=ex.get("answers", [""]),
                metadata=dict(example_id=ex["questionId"]),
            ))
        return out

    def format_example(self, example, rng, split: str):
        return dict(**example, style="info_qa")


class DocQaConfig(ListDatasetConfig):

    DEFAULT_MAX_TOKENS: ClassVar[int] = 12

    @property
    def name(self):
        return "doc_qa"

    @classmethod
    def download(cls, n_procs=1):
        for split in ["train", "validation", "test"]:
            if split == "validation":
                split = "val"
            if split == "test":
                src = join(DOCQA_SOURCE, f"{split}_v1.0.json")
            else:
                src = join(DOCQA_SOURCE, f"{split}_v1.0_withQT.json")
            if not exists(src):
                raise ValueError(
                    "DocQa requires manually downloading https://rrc.cvc.uab.es/?ch=17 (Task 1)"
                    f" please download and unzip the data into `{DOCQA_SOURCE}`"
                )

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VqaEval("ansl,em", n_to_log=n_to_log)


    def build_data(self, split: str):
        assert split in ["train", "validation", "test"]
        file_split = "val" if split == "validation" else split
        if split == "test":
            src = join(DOCQA_SOURCE, f"{file_split}_v1.0.json")
        else:
            src = join(DOCQA_SOURCE, f"{file_split}_v1.0_withQT.json")
        logging.info(f"Loading docqa data from {src}")
        with open(cached_path(src, cache_dir=environ.get("MOLMO_CACHE_DIR"))) as f:
            data = json.load(f)
        out = []
        for ex in data["data"]:
            assert ex.pop("data_split") == file_split
            if split == "test":
                for k in ["answers", "question_types"]:
                    assert k not in ex
                    ex[k] = [""]
            out.append(dict(
                image=join(DOCQA_SOURCE, ex["image"]),
                question=ex["question"],
                answers=ex.get("answers"),
                metadata=dict(
                    doc_id=ex["docId"],
                    question_types=ex.get("question_types"),
                    example_id=ex["questionId"],
                ),
            ))
        return out

    def format_example(self, example, rng, split: str):
        return dict(example, style="doc_qa")


class _ChartQaRows:
    """Selected rows of an HF ChartQA split, as examples in the source-file format"""

    def __init__(self, dataset, rows: np.ndarray, example_ids: np.ndarray):
        self.dataset = dataset
        self.rows = rows
        self.example_ids = example_ids

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        ex = self.dataset[int(self.rows[i])]
        # The source files store a single label string; the HF copy wraps it in a list
        assert len(ex["label"]) == 1, ex["label"]
        return dict(
            image=ex["image"],
            question=ex["query"],
            answers=ex["label"][0],
            metadata=dict(
                is_human=ex["human_or_machine"] == 0,
                example_id=int(self.example_ids[i])
            )
        )


class ChartQaConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 12
    PATH: ClassVar[str] = "HuggingFaceM4/ChartQA"
    parts: str = "both"
    weighted: bool = False
    use_exp: bool = False

    @property
    def name(self):
        return "chart_qa"

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VqaEval("relaxed_correctness,scifi_relaxed_correctness,em", n_to_log=n_to_log)

    @classmethod
    def download(cls, n_procs=1):
        datasets.load_dataset_builder(cls.PATH).download_and_prepare(num_proc=n_procs)

    def build_data(self, split: str):
        assert split in ["train", "validation", "test"]
        assert self.parts in ["human", "augmented", "both"]
        dataset = datasets.load_dataset(self.PATH, split="val" if split == "validation" else split)
        # Human examples first, then augmented, each numbered from 0, as when read from the
        # source `<split>_human.json` and `<split>_augmented.json` files
        kind = np.asarray(dataset["human_or_machine"])
        parts = ["human", "augmented"] if self.parts == "both" else [self.parts]
        rows = [np.flatnonzero(kind == (0 if part == "human" else 1)) for part in parts]
        example_ids = np.concatenate([np.arange(len(r)) for r in rows])
        return _ChartQaRows(dataset, np.concatenate(rows), example_ids)

    def format_example(self, example, rng, split: str):
        ex = dict(example, style="chart_qa_exp" if self.use_exp else "chart_qa")
        if self.weighted:
            is_human = ex["metadata"]["is_human"]
            # Weight to balanced human/augmented sets
            if is_human:
                w = 2*20901/(20901+7398)
            else:
                w = 2*7398/(20901+7398)
            ex["weight"] = w
        return ex


class ScienceQAImageOnlyConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 32
    PATH: ClassVar[str] = "derek-thomas/ScienceQA"

    @property
    def name(self):
        return "science_qa_img"

    @classmethod
    def download(cls, n_procs=1):
        # Download the HF data and save the images to disk in separate files
        splits = datasets.load_dataset(cls.PATH)
        for split in ["train", "validation", "test"]:
            ds = splits[split].cast_column("image", datasets.Image(decode=False))
            ds = ds.filter(lambda ex: ex["image"] is not None)
            image_ids = [f"{split}_{i+1}.png" for i in range(len(ds))]
            filenames = [
                join(DATA_HOME, "science_qa_img_only", "images", img_id)
                for img_id in image_ids
            ]
            image_iterator = (ex["image"]["bytes"] for ex in ds if ex["image"])
            saved_images = save_images(image_iterator, filenames, n_procs)
            examples = []
            for ex, img_id in zip(ds, image_ids):
                examples.append(dict(
                    image=img_id,
                    question=ex["question"],
                    hint=ex["hint"],
                    answer=ex["answer"],
                    choices=ex["choices"],
                ))
            write_json(join(DATA_HOME, "science_qa_img_only", f"{split}.json"), examples)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VqaEval("mc", n_to_log=n_to_log)


    def build_data(self, split: str):
        assert split in ["train", "validation", "test"]
        with open(resource_path(join(DATA_HOME, "science_qa_img_only", f"{split}.json"))) as f:
            return json.load(f)

    def format_example(self, example, rng, split: str):
        question = example["question"]
        hint = example["hint"]
        if hint:
            question = hint + "\n" + question
        return dict(
            image=join(DATA_HOME, "science_qa_img_only", "images", example["image"]),
            question=question,
            style="science_qa",
            answer_idx=example["answer"],
            options=example["choices"],
        )


class SceneTextQaConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 12
    exclude_coco_val2017: bool = True

    @property
    def name(self):
        return "st_qa"

    @classmethod
    def download(cls, n_procs=1):
        for split in ["train", "test"]:
            if not exists(join(join(ST_QA_SRC, f"{split}_task_3.json"))):
                raise ValueError(
                    "SceneTextQa requires manually downloading https://rrc.cvc.uab.es/?ch=11"
                    f" please download and unzip the data into `{ST_QA_SRC}`"
                )

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VqaEval("ansl,em", n_to_log=n_to_log)


    def build_data(self, split: str):
        assert split in ["train", "test", "validation"]
        file_split = "train" if split == "validation" else split
        src = join(ST_QA_SRC, f"{file_split}_task_3.json")
        logging.info(f"Loading scene text data from {src}")
        data = json.loads(read_file(src))["data"]
        out = []
        for question in data:
            out.append(dict(
                image=join(ST_QA_SRC, question["file_path"]),
                question=question["question"],
                metadata=dict(example_id=question["question_id"]),
                answers=question.get("answers", []),
            ))
        if split in ["train", "validation"]:
            # Custom val split since the data doesn't have one
            out.sort(key=lambda x: x["metadata"]["example_id"])
            np.random.RandomState(63069).shuffle(out)
            out = out[1024:] if split == "train" else out[:1024]
        if self.exclude_coco_val2017 and split == "train":
            out = [x for x in out if not is_coco_val2017(x["image"])]
        return out

    def format_example(self, example, rng, split: str):
        return dict(example, style="st_qa")


class MulSetConfig(ListDatasetConfig):
    """2 images per question"""
    DEFAULT_MAX_TOKENS: ClassVar[int] = 12
    PATH: ClassVar[str] = "WanyueZhang/MulSeT"

    @classmethod
    def download(cls, n_procs=1):
        from huggingface_hub import snapshot_download
        import os

        # Download the dataset
        logging.info(f"Downloading MulSeT...")
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        snapshot_download(
            repo_id=cls.PATH,
            repo_type="dataset",
            revision="main",
            local_dir=join(DATA_HOME, "MulSeT"),
            local_dir_use_symlinks=False,
        )

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return MulSetEval(n_to_log=n_to_log)


    def build_data(self, split: str):
        assert split == "test"
        data = []
        for task in ["mask", "distance", "direction"]:
            src_path = join(MULSET_SOURCE, split, f"merged_{task}_questions.jsonl")
            with open(resource_path(src_path), "r") as f:
                for line in f.readlines():
                    ex: dict = json.loads(line)
                    ex = dict(**ex, task=task)
                    data.append(ex)
        return data

    def format_example(self, example, rng, split: str):
        if example["task"] == "mask":
            images = [
                join(MULSET_SOURCE, split, example["image_1"]),
                join(MULSET_SOURCE, split, example["mask_image"]),
            ]
            options = example["options"]
        else:
            images = [
                join(MULSET_SOURCE, split, example["image_1"]),
                join(MULSET_SOURCE, split, example["image_2"]),
            ]
            options = [opt["text"] for opt in example["options"]]

        return dict(
            image=images,
            question=example["query"],
            answer=example["answer"],
            style=f"eval_multi_image_mc",
            metadata=dict(
                task=example["task"],
                options=options,
            )
        )


class PointBenchConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 128
    SRC_DIR: ClassVar[str] = join(DATA_HOME, "point_arena")
    IMAGES_DIR: ClassVar[Path] = Path(join(DATA_HOME, "point_arena", "selected_images"))
    MASKS_DIR: ClassVar[Path] = Path(join(DATA_HOME, "point_arena", "selected_masks"))

    @property
    def name(self):
        return "point_bench"

    @classmethod
    def download(cls, n_procs=1):
        """Point-Bench (PointArena) from the HF Hub, as Molmo2 does"""
        from huggingface_hub import hf_hub_download
        for name in ["data.json", "selected_images.zip", "selected_masks.zip"]:
            if exists(join(cls.SRC_DIR, name.replace(".zip", ""))):
                continue
            os.makedirs(cls.SRC_DIR, exist_ok=True)
            if name.endswith(".zip"):
                path = hf_hub_download("PointArena/pointarena-data", name, repo_type="dataset")
                # Python's zipfile mangles some of these filenames, so use unzip
                subprocess.run(["unzip", "-q", path, "-d", cls.SRC_DIR], check=True)
            else:
                hf_hub_download("PointArena/pointarena-data", name, repo_type="dataset", local_dir=cls.SRC_DIR)

    @staticmethod
    def load_mask(mask_path):
        """Load a binary mask from a PNG file."""
        # Load the mask image
        mask_img = Image.open(mask_path)

        # Convert to numpy array (values will be 0 for black and 255 for white)
        mask_array = np.array(mask_img)

        # Normalize to binary (True/False) mask
        # For grayscale, consider any value > 127 as True
        if len(mask_array.shape) == 2:
            binary_mask = mask_array > 127
        # For RGB, consider any channel > 127 as True (if any channel is white)
        elif len(mask_array.shape) == 3:
            binary_mask = np.any(mask_array > 127, axis=2)
        else:
            raise ValueError(f"Unexpected mask shape: {mask_array.shape}")

        return binary_mask

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return PointBenchEval(n_to_log=n_to_log)


    def build_data(self, split: str):
        with open(join(self.SRC_DIR, "data.json"), "r") as f:
            data = json.load(f)
        return [x for x in data if "mask_filename" in x]

    def format_example(self, example, rng, split: str):
        image_filename = example["image_filename"]
        image_path = str(self.IMAGES_DIR / example["category"] / image_filename)
        mask_filename = example["mask_filename"]
        mask_path = str(self.MASKS_DIR / example["category"] / mask_filename)
        mask = self.load_mask(mask_path)
        return dict(
            style="pointing",
            image=image_path,
            question=example["user_input"],
            metadata=dict(mask=mask, category=example["category"])
        )


def _get_prompt(prompt_format, instruction):
    if prompt_format == "find":
        return "Find " + instruction
    elif prompt_format == "demo_find":
        return "demo: Find " + instruction
    elif prompt_format == "none":
        return instruction
    elif prompt_format == "click":
        return "Click " + instruction
    else:
        raise ValueError(f"Unknown prompt: {prompt_format}")


class ScreenSpotV2Config(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 128
    data_path: ClassVar[str] = join(DATA_HOME, "ScreenSpot-v2")
    kinds: Tuple[str, ...] = ("desktop", "web", "mobile")
    prompt: str = "find"
    # Stage-1 "user_qa:" is only ever an SN tag; "pointing" matches the GUI-synthetic training rows
    style: str = "user_qa"

    @property
    def name(self):
        if self.style != "user_qa":
            return f"screen_spot_v2_{self.prompt}_{self.style}"
        return "screen_spot_v2"

    @classmethod
    def download(cls, n_procs=1):
        if not exists(cls.data_path):
            log.info(f"Downloading ScreenSpot-v2...")
            snapshot_download(
                repo_id="OS-Copilot/ScreenSpot-v2",
                repo_type="dataset",
                local_dir=cls.data_path,
                local_dir_use_symlinks=False,
                max_workers=n_procs
            )
            image_zip_file = join(cls.data_path, "screenspotv2_image.zip")
            log.info(f"Extracting {image_zip_file}")
            with zipfile.ZipFile(image_zip_file, 'r') as zip_ref:
                zip_ref.extractall(cls.data_path)
            remove(image_zip_file)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return ScreenSpotEvaluator()


    def build_data(self, split: str):
        all_data = []
        for kind in self.kinds:
            with open(join(self.data_path, f"screenspot_{kind}_v2.json")) as f:
                data = json.load(f)
                for ex in data:
                    ex["kind"] = kind
                all_data += [ex for ex in data]
        return all_data

    def format_example(self, example, rng, split: str):
        metadata = {k: example[k] for k in ["kind", "bbox", "data_type", "data_source", "instruction", "img_filename"]}
        return dict(
            instruction=example["instruction"],
            img_filename=example["img_filename"],
            image=join(self.data_path, "screenspotv2_image", example["img_filename"]),
            prompt=_get_prompt(self.prompt, example["instruction"]),
            metadata=metadata,
            style=self.style
        )


class ScreenSpotProConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 128
    data_path: ClassVar[str] = join(DATA_HOME, "ScreenSpotPro")
    prompt: str = "find"
    style: str = "user_qa"

    @property
    def name(self):
        suffix = "" if self.style == "user_qa" else f"_{self.style}"
        if self.prompt != "none":
            return f"screen_spot_pro_{self.prompt}{suffix}"
        else:
            return f"screen_spot_pro{suffix}"

    @classmethod
    def download(cls, n_procs=1):
        if not exists(cls.data_path):
            log.info(f"Downloading ScreenSpotPro...")
            snapshot_download(
                repo_id="likaixin/ScreenSpot-Pro",
                repo_type="dataset",
                local_dir=cls.data_path,
                local_dir_use_symlinks=False,
                max_workers=n_procs
            )

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return ScreenSpotProEvaluator()


    def build_data(self, split: str):
        all_data = []
        for file in list_directory(join(self.data_path, "annotations")):
            with open(join(self.data_path, "annotations", file)) as f:
                all_data += json.load(f)
        return all_data

    def format_example(self, example, rng, split: str):
        metadata = {k: example[k] for k in ["bbox", "instruction", "id", "application", "platform", "ui_type", "group"]}
        return dict(
            image=join(self.data_path, "images", example["img_filename"]),
            prompt=_get_prompt(self.prompt, example["instruction"]),
            metadata=metadata,
            style=self.style
        )


class Molmo2SyntheticPointConfig(BaseDatasetConfig):
    keep_in_memory: bool = False
    p_intent: float = 0.8
    use_name_as_label: bool = False
    split_annotations: bool = False

    @property
    def name(self):
        return "molmo2_syn_point"

    @classmethod
    def download(cls, n_procs=1):
        for part in ["desktop", "mobile", "web"]:
            datasets.load_dataset_builder("allenai/MolmoPoint-GUISyn", part).download_and_prepare()

    def build(self, split: str):
        all_parts = []
        for part in ["desktop", "mobile", "web"]:
            all_parts.append(datasets.load_dataset("allenai/MolmoPoint-GUISyn", part, split=split, keep_in_memory=self.keep_in_memory))
        dataset = datasets.concatenate_datasets(all_parts)
        rng = np.random.RandomState(42)
        if self.split_annotations:
            subindex = []
            for anno_ix, anno in enumerate(dataset["annotation"]):
                if len(anno) == 1:
                    subindex.append((anno_ix, None))
                else:
                    ix = rng.permutation(len(anno))
                    subindex.append((anno_ix, ix[:len(anno)//2]))
                    subindex.append((anno_ix, ix[len(anno)//2:]))
            return SubIndexedData(dataset, subindex, split, self)
        else:
            return FormattedData(dataset, split, self)

    def format_example(self, example, rng, split: str, sub_index=None):
        message_list = []
        width, height = example["image"].size
        annotations = example["annotation"]
        if sub_index is not None:
            annotations = [annotations[i] for i in sub_index]
        for annotation in annotations:
            points = np.array([annotation["x_center"], annotation["y_center"]])[None, :]
            points = points / np.array([width, height]) * 100
            msg = dict(
                points=points,
                style="pointing",
                point_scale=100,
                clip_points=True,
            )
            name = annotation["name"]
            if len(annotation["intent"]) > 0 and (not name or rng.random() < self.p_intent):
                if name and self.use_name_as_label:
                    msg["label_cased"] = annotation["name"]
                msg["question"] = rng.choice(annotation["intent"])
            elif name:
                msg["label_cased"] = annotation["name"]
            else:
                continue
            message_list.append(msg)
        assert len(message_list) > 0
        return dict(
            image=example["image"],
            message_list=message_list,
            metadata=dict(example_id=example["id"])
        )


class OSWorldGConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 128
    HF_PATH: ClassVar[str] = "MMInstruction/OSWorld-G"
    prompt: str = "none"
    style: str = "user_qa"

    @property
    def name(self):
        if self.style != "user_qa":
            return f"os_worldg_{self.prompt}_{self.style}"
        return "os_worldg"

    @classmethod
    def download(cls, n_procs=1):
        datasets.load_dataset_builder("MMInstruction/OSWorld-G").download_and_prepare(num_proc=n_procs)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return OsWorldGEvaluator()


    def build_data(self, split: str):
        return datasets.load_dataset(self.HF_PATH, split=split)

    def format_example(self, example, rng, split: str):
        metadata = {k: example[k] for k in ["box_coordinates", "instruction", "id", "box_type"]}
        return dict(
            image=example["image"],
            prompt=_get_prompt(self.prompt, example["instruction"]),
            metadata=metadata,
            style=self.style
        )


class AriaUiDataConfig(ListDatasetConfig):
    data_home: ClassVar[str] = join(DATA_HOME, "aria_u_data")
    bbox_to_point_model: str = "center"

    @property
    def name(self):
        return "aria_u_data"

    @classmethod
    def download(cls, n_procs=1):
        snapshot_download(
            repo_id="Aria-UI/Aria-UI_Data",
            repo_type="dataset",
            revision="main",
            local_dir=cls.data_home,
            local_dir_use_symlinks=False,
        )
        snapshot_download(
            repo_id="Yuxiang007/AMEX",
            repo_type="dataset",
            revision="main",
            local_dir=cls.data_home,
            local_dir_use_symlinks=False,
            # FIXME not sure if this pattern is correct
            allow_patterns="screenshot.*"
        )

        "zip -s 0 images.zip --out combined.zip"
        "unzip combined.zip"

    def build_data(self, split: str):
        all_data = []
        log.info(f"Loading desktop json")
        with open(join(self.data_home, "desktop", "aria_ui_desktop_fix_batch_2_with_instructions.json")) as f:
            data = json.load(f)
            for ex in data:
                image = join(self.data_home, "desktop", "screenshots_fix_batch2", ex["img_file"])
                msgs = []
                for element in ex["elements"]:
                    if not element.get('position (top-left x&y)'):
                        continue
                    if not element.get("instructions"):
                        continue
                    x1, y1 = element['position (top-left x&y)']
                    w, h = element['size (w&h)']
                    msgs.append(dict(
                        bbox=[x1, y1, x1+w, y1+h],
                        instructions=element["instructions"],
                    ))
                if len(msgs) > 0:
                    all_data.append(dict(
                        image=image,
                        elements=msgs,
                    ))

        log.info(f"Loading web json")
        with open(join(self.data_home, "web", "aria_ui_web_2889k.json")) as f:
            data = json.load(f)
            for ex in data:
                msgs = []
                for element in ex["elements"]:
                    if not element.get("instructions"):
                        continue
                    msgs.append(dict(
                        bbox=element["bbox"],
                        instructions=element["instructions"],
                    ))
                if len(msgs) > 0:
                    all_data.append(dict(
                        image=join(self.data_home, "web", "images", ex["image_path"]),
                        elements=msgs,
                    ))

        log.info(f"Loading mobile json")
        with open(join(self.data_home, "mobile", "aria_ui_mobile_AMEX_1077k.json")) as f:
            data = json.load(f)
            for ex in data:
                image_path = join(self.data_home, "AMEX", "screenshot", ex["image_path"])
                if not image_path.isascii() and not exists(image_path):
                    continue
                msgs = []
                for element in ex["clickable_elements"]:
                    if not element.get("instructions"):
                        continue
                    if not element.get("bbox"):
                        continue
                    msgs.append(dict(
                        bbox=element["bbox"],
                        instructions=element["instructions"],
                        element_caption=element["long_element_caption"],
                    ))
                if len(msgs) > 0:
                    all_data.append(dict(
                        image=join(self.data_home, "AMEX", "screenshot", ex["image_path"]),
                        elements=msgs,
                    ))
        return all_data

    def format_example(self, example, rng, split: str):
        message_list = []
        for element in example["elements"]:
            bbox = element["bbox"]
            point = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
            message_list.append(dict(
                question=rng.choice(element["instructions"]),
                style="pointing",
                clip_points=True,
                points=np.array([point])
            ))
        return dict(
            image=example["image"],
            message_list=message_list,
        )
