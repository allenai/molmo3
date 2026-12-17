import dataclasses
import json
import logging
import os
import pickle
import re
import string
from collections import defaultdict
from os.path import exists
from os.path import join
from typing import ClassVar, List, Dict, Any, Optional

import datasets
import numpy as np

from olmo.util import resource_path

from olmo.data.download_urls import fetch, fetch_coco_images
from olmo.data.dataset import DATA_HOME, FormattedData, HfDatasetConfig, \
    ListDatasetConfig, BaseDatasetConfig, Dataset
from olmo.data.coco_val2017 import is_coco_val2017
from olmo.data.pixmo_datasets import save_local_dataset
from olmo.eval.molmo_prediction_evaluators import AndroidControlEval, PointCountEval, MathVistaEval, \
    VqaEval, ClockEval, Ego3dBenchEval, MuirBenchEval, BLINKEval, MMSIBenchEval, \
    MMIUEval, SACoGoldPointEvaluator
from olmo.eval.saco_v5_evaluator import GroundingEvaluatorV5
from olmo.eval.segmentation_evals import RefExpSegmentationEval
from olmo.hf_datasets.ai2d import Ai2dDatasetBuilder, get_ai2d_font
from olmo.hf_datasets.android_control import AndroidControlBuilder
from olmo.hf_datasets.clock_bench import ClockBenchBuilder
from olmo.hf_datasets.count_qa import CountQaBuilder
from olmo.hf_datasets.dv_qa import DvQaBuilder
from olmo.hf_datasets.figure_qa import FigureQaBuilder
from olmo.hf_datasets.plot_qa import PlotQaBuilder
from olmo.hf_datasets.tabmwp import TabMwpBuilder
from olmo.preprocessing.image_preprocessor import save_images

if DATA_HOME is not None:
    DOWNLOADS = join(DATA_HOME, "downloads")
    ACADEMIC_DATASETS = join(DATA_HOME, "academic_datasets")
    ANDROID_IMAGES = join(DATA_HOME, "android_images")
else:
    DOWNLOADS = None
    ACADEMIC_DATASETS = None
    ANDROID_IMAGES = None


class OkVqaConfig(ListDatasetConfig):
    """OK-VQA, from Molmo2's copy (`allenai/molmo2-okvqa`, questions grouped by image) in the order
    of the official question files, with the COCO 2014 images VQA2 uses.

    Args:
        multi_question (bool, optional): Whether to group questions by image. Defaults to False.
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 12
    PATH: ClassVar[str] = "allenai/molmo2-okvqa"
    QUESTIONS_URL: ClassVar[str] = "https://okvqa.allenai.org/static/data/OpenEnded_mscoco_{}_questions.json.zip"
    SPLITS: ClassVar[Dict[str, str]] = dict(train="train2014", validation="val2014")
    multi_question: bool = False
    keep_in_memory: bool = False

    @property
    def name(self):
        return "okvqa"

    @classmethod
    def download(cls, n_procs=1):
        for split, coco_split in cls.SPLITS.items():
            datasets.load_dataset_builder(cls.PATH, "train" if split == "train" else "val").download_and_prepare()
            fetch(cls.QUESTIONS_URL.format(coco_split), join(DATA_HOME, "okvqa"),
                  f"OpenEnded_mscoco_{coco_split}_questions.json")
        fetch_coco_images(join(DATA_HOME, "vqa2"), *cls.SPLITS.values())

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VqaEval("vqa_score", n_to_log=n_to_log)

    def build_data(self, split: str):
        coco_split = self.SPLITS[split]
        grouped = datasets.load_dataset(self.PATH, "train" if split == "train" else "val")["train"]
        by_id = {}
        for ex in grouped:
            # Molmo2 keeps the images under images/coco/; VQA2's download has the same files
            image = join(DATA_HOME, "vqa2", coco_split, ex["image"].split("/")[-1])
            for q in ex["qas"]:
                by_id[q["question_id"]] = dict(q, image=image, image_id=ex["image_id"])
        with open(join(DATA_HOME, "okvqa", f"OpenEnded_mscoco_{coco_split}_questions.json")) as f:
            order = [q["question_id"] for q in json.load(f)["questions"]]
        assert len(order) == len(by_id)
        dataset = [by_id[qid] for qid in order]
        if self.multi_question:
            grouped_by_image = defaultdict(list)
            for ex in dataset:
                grouped_by_image[ex["image_id"]].append(ex)
            data = []
            for image_id, examples in grouped_by_image.items():
                questions = []
                for ex in examples:
                    questions.append(dict(
                        question=ex["question"],
                        answers=[x["raw_answer"] for x in ex["answers"]],
                    ))
                data.append(dict(
                    image=examples[0]["image"],
                    metadata=dict(image_id=image_id),
                    message_list=questions
                ))
            return data
        else:
            return dataset

    def format_example(self, example, rng, split: str):
        if self.multi_question:
            return dict(example, style="okvqa")
        else:
            return dict(
                image=example["image"],
                question=example["question"],
                answers=[x["raw_answer"] for x in example["answers"]],
                metadata=dict(
                    example_id=example["question_id"],
                ),
                style="okvqa",
            )


class AI2DConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 32
    boxes: str = "both"
    keep_in_memory: bool = False

    @property
    def name(self):
        return "ai2_diagram_v2_mix_transparent"

    @classmethod
    def download(cls, n_procs=1):
        local_name = join(ACADEMIC_DATASETS, "ai2d")
        get_ai2d_font()  # fail before downloading if the label font is missing
        Ai2dDatasetBuilder().download_and_prepare()
        all_data = datasets.DatasetDict()
        for split in ["train", "validation", "test"]:
            ds = Ai2dDatasetBuilder().as_dataset(split)
            all_data[split] = ds
        save_local_dataset(all_data, local_name, n_procs)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VqaEval("mc_ai2d_opaque,mc_ai2d_transparent", n_to_log=n_to_log)


    def build_data(self, split: str):
        assert split in ["train", "validation", "test"]
        dataset = datasets.load_from_disk(
            join(ACADEMIC_DATASETS, "ai2d"), keep_in_memory=self.keep_in_memory)[split]
        if self.boxes == "transparent":
            dataset = dataset.filter(lambda x: not x["abc_label"] or x["has_transparent_box"])
        elif self.boxes == "opaque":
            dataset = dataset.filter(lambda x: not x["abc_label"] or not x["has_transparent_box"])
        elif self.boxes == "both":
            pass
        else:
            raise NotImplementedError(self.boxes)
        return dataset

    def format_example(self, example, rng, split: str):
        _ex = dict(example)
        ex = dict(
            image=_ex["image"],
            question=_ex["question"],
            answer_idx=_ex["correct_answer"],
            metadata=dict(
                example_id=_ex["question_id"],
                image_id=_ex["image_id"],
                abc_label=_ex["abc_label"],
                has_transparent_box=_ex["has_transparent_box"]
            ),
        )
        options = _ex["answer_texts"]
        if _ex["abc_label"] and sum(_ex["option_is_abc"]) >= (len(options)-1):
            ex["unlabelled_options"] = [
                opt.upper() if abc else opt
                for opt, abc in zip(options, _ex["option_is_abc"])
            ]
            ex["style"] = "ai2_diagram_no_letter"
        else:
            ex["options"] = options
            ex["style"] = "ai2_diagram"
        return ex


class CountBenchQaConfig(ListDatasetConfig):

    DEFAULT_MAX_TOKENS: ClassVar[int] = 192

    @property
    def name(self):
        return "countbench_qa"

    @classmethod
    def download(cls, n_procs=1):
        local_name = join(ACADEMIC_DATASETS, "countbench_qa")
        CountQaBuilder().download_and_prepare()
        ds = CountQaBuilder().as_dataset("test")
        save_local_dataset(ds, local_name, n_procs)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return PointCountEval(n_to_log=n_to_log)


    def build_data(self, split: str):
        return datasets.load_from_disk(join(ACADEMIC_DATASETS, "countbench_qa"))

    def format_example(self, example, rng, split: str):
        return {
            'image': example["image"],
            'question': example['question'],
            'style': "point_count",
            'metadata': {
                'count': example['count'],
                'image_id': example["example_id"],
                'image_url': example['image_url'],
            }
        }


class TabWMPDirectAnswerConfig(ListDatasetConfig):
    include_options: bool = True
    keep_in_memory: bool = False

    @property
    def name(self):
        return "tabwmp_da"

    @classmethod
    def download(cls, n_procs=1):
        local_name = join(ACADEMIC_DATASETS, "tabwmp")
        TabMwpBuilder().download_and_prepare()
        all_data = datasets.DatasetDict()
        for split in ["train", "dev", "test"]:
            ds = TabMwpBuilder().as_dataset(split)
            all_data[split] = ds
        save_local_dataset(all_data, local_name, n_procs)

    def build_data(self, split: str):
        return datasets.load_from_disk(
            join(ACADEMIC_DATASETS, "tabwmp"), keep_in_memory=self.keep_in_memory)[split]

    def format_example(self, example, rng, split: str):
        out = dict(
            image=example["image"],
            question=example["question"],
            answer=example["answer"],
            style="tabwmp_da",
            metadata=dict(
                example_id=example["example_id"]
            )
        )
        if self.include_options and example["choices"]:
            out["options"] = example["choices"]
        return out


class FigureQaConfig(ListDatasetConfig):
    in_memory: bool = False

    @property
    def name(self):
        return "figure_qa"

    @classmethod
    def download(cls, n_procs=1):
        local_name = join(ACADEMIC_DATASETS, "figure_qa")
        FigureQaBuilder().download_and_prepare()
        all_data = datasets.DatasetDict()
        for split in ["train", "validation1", "test1", "validation2", "test2"]:
            ds = FigureQaBuilder().as_dataset(split)
            all_data[split] = ds
        save_local_dataset(all_data, local_name, n_procs)

    def build_data(self, split: str):
        if split == "validation":
            split = "validation1"
        assert split in ["train", "validation1", "test1", "validation2", "test2"]
        return datasets.load_from_disk(
            join(ACADEMIC_DATASETS, "figure_qa"), keep_in_memory=self.in_memory)[split]

    def format_example(self, example, rng, split: str):
        qas = example["questions"]
        messages = []
        for q, a in zip(qas["question"], qas["answer"]):
            messages.append(dict(question=q, answer=str(a), style="figure_qa"))
        return dict(image=example["image"], message_list=messages)


class PlotQaConfig(ListDatasetConfig):
    in_memory: bool = False

    @property
    def name(self):
        return "plot_qa"

    @classmethod
    def download(cls, n_procs=1):
        PlotQaBuilder().download_and_prepare()

    def build_data(self, split: str):
        assert split in ["train", "validation", "test"]
        return PlotQaBuilder().as_dataset(split, in_memory=self.in_memory)

    def format_example(self, example, rng, split: str):
        qas = example["questions"]
        messages = []
        for q, a in zip(qas["question"], qas["answer"]):
            messages.append(dict(question=q, answer=a, style="plot_qa"))
        return dict(image=example["image"], message_list=messages)


class AndroidControlConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 16
    mode: str = "all"
    in_memory: bool = False

    @classmethod
    def download(cls, n_procs=1):
        local_name = join(ACADEMIC_DATASETS, "android_control")
        # AndroidControlBuilder().download_and_prepare(num_proc=n_procs)
        all_data = datasets.DatasetDict()
        for split in ["train", "val", "test"]:
            ds = AndroidControlBuilder().as_dataset(split)
            ds = ds.add_column("id", list(range(len(ds))))
            pil_images = (ex["image"] for ex in ds)
            filenames = [
                join(ANDROID_IMAGES, f"{split}_{example_id:05d}.png")
                for example_id in ds["id"]
            ]
            saved_images = save_images(pil_images, filenames, n_procs)
            assert len(saved_images) == len(filenames)
            def pil_to_path(ex):
                ex["image"] = join(ANDROID_IMAGES, f"{split}_{ex['id']:05d}.png")
                return ex
            new_features = ds.features.copy()
            new_features["image"] = datasets.Value(dtype="string")
            ds = ds.map(pil_to_path, features=new_features)
            ds = ds.remove_columns(["id"])
            all_data[split] = ds
        save_local_dataset(all_data, local_name, n_procs)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return AndroidControlEval(n_to_log=n_to_log)


    def build_data(self, split: str):
        return datasets.load_from_disk(
            join(ACADEMIC_DATASETS, "android_control"), keep_in_memory=self.in_memory
        )["val" if split == "validation" else split]

    def format_example(self, example, rng, split: str):
        ex = example
        ll, hl_ll, hl, hl_cot = [
            dict(
                prompt="low_level: " + ex["ll_instruction"],
                text=ex["target_action"],
                style="android_control"
            ),
            dict(
                prompt="high_level: " + ex["hl_instruction"] + " low_level: " + ex["ll_instruction"],
                text=ex["target_action"],
                style="android_control"
            ),
            dict(
                prompt="high_level: " + ex["hl_instruction"],
                text=ex["target_action"],
                style="android_control"
            ),
            dict(
                prompt="high_level_cot: " + ex["hl_instruction"],
                text="Plan: " + ex["ll_instruction"] + " Action: " + ex["target_action"],
                style="android_control"
            )
        ]
        out = dict(
            image=ex["image"],
            metadata=dict(
                target_action=ex["target_action"],
                target_box=ex["target_box"],
                ll_instruction=ex["ll_instruction"],
                hl_instruction=ex["hl_instruction"],
            )
        )
        if self.mode == "ll":
            out.update(ll)
        elif self.mode == "hl":
            out.update(hl)
        elif self.mode == "hl_ll":
            out.update(hl_ll)
        elif self.mode == "hl_cot":
            out.update(hl_cot)
        elif self.mode == "all":
            out["message_list"] = [ll, hl_ll, hl, hl_cot]
        else:
            raise NotImplementedError(self.mode)
        return out


class DvQaConfig(ListDatasetConfig):
    in_memory: bool = False

    @property
    def name(self):
        return "dv_qa"

    @classmethod
    def download(cls, n_procs=1):
        local_name = join(ACADEMIC_DATASETS, "dv_qa")
        DvQaBuilder().download_and_prepare()
        all_data = datasets.DatasetDict()
        for split in ["train", "val_hard", "val_easy"]:
            ds = DvQaBuilder().as_dataset(split)
            all_data[split] = ds
        save_local_dataset(all_data, local_name, n_procs)

    def build_data(self, split: str):
        return datasets.load_from_disk(
            join(ACADEMIC_DATASETS, "dv_qa"), keep_in_memory=self.in_memory)[split]

    def format_example(self, example, rng, split: str):
        qas = example["questions"]
        messages = []
        for q, a in zip(qas["question"], qas["answer"]):
            messages.append(dict(question=q, answer=a, style="dv_qa"))
        return dict(
            image=example["image"],
            message_list=messages,
            metadata=dict(image_id=example["image_id"]),
        )


class MathVistaConfig(HfDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 32
    PATH: ClassVar[str] = "AI4Math/MathVista"
    simplify_question: bool = True

    @property
    def name(self):
        return "math_vista_v2"

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return MathVistaEval(n_to_log=n_to_log)

    def build(self, split: str) -> 'FormattedData':
        split = "testmini" if split == "validation" else split
        hf_dataset = datasets.load_dataset(
            self.PATH,
            split=split,
            keep_in_memory=self.keep_in_memory,
            trust_remote_code=self.trust_remote_code,
        )
        return FormattedData(self.prepare_dataset(hf_dataset, split), split, self)

    def format_example(self, example, rng, split: str):
        ex = example
        question: str = ex["question"]
        if self.simplify_question:
            question = question.split("Question:")[-1]
            question = question.split("Hint:")[0].strip()
        out = dict(
            question=question,
            image=ex["decoded_image"],
            metadata=dict(
                example_id=ex["pid"],
                answer=ex["answer"],
                precision=ex["precision"],
                query=ex["question"],
                choices=ex["choices"],
                question_type=ex["question_type"],
                answer_type=ex["answer_type"]
            ),
        )
        if ex["question_type"] == "multi_choice":
            out["options"] = ex["choices"]
            out["style"] = "eval_multiple_choice"
        else:
            out["style"] = "eval_short_answer"
        return out


class RealWorldQaConfig(HfDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 12
    PATH: ClassVar[str] = "xai-org/RealworldQA"
    mode: str = "no_mc_instruction"

    @property
    def name(self):
        return "real_world_qa_no_instruction"

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VqaEval("real_world_qa_score", n_to_log=n_to_log)


    def build(self, split: str) -> 'FormattedData':
        hf_dataset = datasets.load_dataset(
            self.PATH,
            split="test",
            keep_in_memory=self.keep_in_memory,
            trust_remote_code=self.trust_remote_code,
        )
        return FormattedData(self.prepare_dataset(hf_dataset, "test"), "test", self)

    def format_example(self, example, rng, split: str):
        ex = example
        prompt: str = ex["question"]
        if "Please answer directly with a single word or number." in prompt:
            question_type = "short_answer"
        else:
            assert "Please answer directly with only the letter of the correct option and nothing else." in prompt
            question_type = "multiple_choice"
        out = dict(
            image=ex["image"],
            metadata=dict(answer=ex["answer"], prompt=ex["question"], question_type=question_type),
        )
        if self.mode == "plain":
            out.update(style="none", prompt=prompt)
        else:
            if question_type == "short_answer":
                style = "eval_short_answer"
            else:
                style = "eval_multiple_choice"
            if self.mode == "no_instruction":
                if question_type == "short_answer":
                    prompt = prompt.split("\n")[0]
            else:
                if self.mode != "vqa_style_tag":
                    raise NotImplementedError(self.mode)
            out.update(style=style, question=prompt)
        return out


class MMMUConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 12
    NAMES: ClassVar[List[str]] = [
        'Accounting', 'Agriculture', 'Architecture_and_Engineering', 'Art', 'Art_Theory',
        'Basic_Medical_Science', 'Biology', 'Chemistry', 'Clinical_Medicine', 'Computer_Science',
        'Design', 'Diagnostics_and_Laboratory_Medicine', 'Economics', 'Electronics', 'Energy_and_Power',
        'Finance', 'Geography', 'History', 'Literature', 'Manage', 'Marketing', 'Materials', 'Math',
        'Mechanical_Engineering', 'Music', 'Pharmacy', 'Physics', 'Psychology', 'Public_Health',
        'Sociology'
    ]
    use_multi_image: bool = False

    @property
    def name(self):
        return "mmmu_test"

    @classmethod
    def download(cls, n_procs=1):
        for name in cls.NAMES:
            if exists(join(DATA_HOME, "mmmu", name)):
                continue
            builder = datasets.load_dataset_builder("MMMU/MMMU", name=name)
            builder.download_and_prepare()

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VqaEval("mmmu_score", n_to_log=n_to_log)


    def replace_placeholders(self, all_strings: List[str]) -> List[str]:
        replaced = []
        for s in all_strings:
            replaced.append(re.sub(r"<image\s*(\d+)>", r"Image \1", s))
        return replaced

    def build_data(self, split: str):
        all_parts = []
        for name in self.NAMES:
            all_parts.append(datasets.load_dataset("MMMU/MMMU", name=name, split=split))
        return datasets.concatenate_datasets(all_parts)

    def format_example(self, example, rng, split: str):
        ex = example
        mc = ex["question_type"] == "multiple-choice"
        images = [ex[f"image_{i}"] for i in range(1, 8) if ex[f"image_{i}"] is not None]
        if len(images) > 1 and self.use_multi_image:
            style = "mantis_instruct_mc" if mc else "mantis_instruct_da"
            image = images
        else:
            style = 'a_okvqa_mc' if mc else 'vqa2'
            image = ex["image_1"]
        if self.use_multi_image:
            question = self.replace_placeholders([ex["question"]])[0]
        else:
            question = ex["question"]
        out = dict(
            image=image,
            text=ex["answer"],
            question=question,
            metadata=dict(answer=ex["answer"], example_id=ex["id"], question_type=ex["question_type"]),
            style=style
        )
        if mc:
            options = eval(ex["options"])
            if not self.use_multi_image and sum((re.match("<img='(.*?)'>", opt) is not None) for opt in options) > 1:
                # Following LLaVa, don't use any images if there are multiple images paths
                # I think the rationale is that this means the image are answer-options
                del out["image"]
            elif self.use_multi_image:
                options = self.replace_placeholders(options)
            out["options"] = options
        return out


class ClockBenchConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 12
    keep_in_memory: bool = False

    @property
    def name(self):
        return "clock_bench"

    @classmethod
    def download(cls, n_procs=1):
        local_name = join(ACADEMIC_DATASETS, "clock_bench")
        ClockBenchBuilder().download_and_prepare()
        all_data = datasets.DatasetDict()
        for split in ["coco", "openimg", "movies"]:
            ds = ClockBenchBuilder().as_dataset(split)
            all_data[split] = ds
        save_local_dataset(all_data, local_name, n_procs)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return ClockEval(is_test=True, n_to_log=n_to_log)


    def build_data(self, split: str):
        assert split in ["coco", "openimg", "movies"]
        return datasets.load_from_disk(
            join(ACADEMIC_DATASETS, "clock_bench"), keep_in_memory=self.keep_in_memory)[split]

    def format_example(self, example, rng, split: str):
        _ex = dict(example)
        hour, minute = [int(_ex[k]) for k in ["hour", "minute"]]
        if hour == 12:
            hour = 0
        second = -1
        return dict(
            image=np.array(_ex["image"]),
            prompt="What time is being shown?",
            metadata=dict(
                hour=hour,
                minute=minute,
                second=second,
                example_id=_ex["image_id"],
            ),
            style="clocks",
        )


def replace_images(question, options, max_images=None):
    all_strings = [question] + options
    image_counter = 1

    total_images = sum(s.count("<image>") for s in all_strings)
    if max_images is not None:
        total_images = min(total_images, max_images)

    replaced = []

    for s in all_strings:
        def repl(match):
            nonlocal image_counter
            if image_counter > total_images:
                return match.group(0)
            replacement = f"Image {image_counter}"
            image_counter += 1
            return replacement

        replaced.append(re.sub(r"<image>", repl, s))

    return replaced[0], replaced[1:]


class MuirBenchConfig(ListDatasetConfig):
    """
    This class loads the MuirBench dataset from HuggingFace (https://huggingface.co/datasets/MUIRBENCH/MUIRBENCH).
    VQA questions that each involve 2-9 images.
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 16
    PATH: ClassVar[str] = "MUIRBENCH/MUIRBENCH"
    format: str = "multiple_choice"
    legacy: bool = False
    keep_in_memory: bool = False

    @property
    def name(self):
        return "muir_bench"

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return MuirBenchEval(n_to_log=n_to_log)

    @classmethod
    def download(cls, n_procs=1):
        local_name = join(ACADEMIC_DATASETS, "muir_bench")
        datasets.load_dataset_builder(cls.PATH).download_and_prepare()
        ds = datasets.load_dataset(cls.PATH)
        save_local_dataset(ds, local_name, n_procs)

    def qo_template(self, question, options, format: str, sep: str = "."):
        question, options = replace_images(question, options)
        option_text = "\n".join(
            f"{chr(ord('A') + idx)}{sep} {options[idx]}" for idx in range(len(options))
        )
        if format == "answer_first":
            question += " Choose the correct option and then explain your reasoning."
        elif format == "answer_last":
            question += " Explain your reasoning and then choose the correct option."
        prompts = [question, option_text]
        if format == "short_answer":
            prompts.append("Select the correct answer from the options above.")
        prompt = "\n".join(prompts)
        return question, prompt, options

    def build_data(self, split: str):
        if not self.legacy:
            assert self.format == "multiple_choice"
        return datasets.load_from_disk(
            join(ACADEMIC_DATASETS, "muir_bench"), keep_in_memory=self.keep_in_memory
        )[split]

    def format_example(self, example, rng, split: str):
        question, prompt, options = self.qo_template(example['question'], example['options'], self.format)
        out = dict(
            image=example["image_list"],
            metadata=dict(
                example_id=example["idx"],
                task=example["task"],
                image_relation=example["image_relation"],
                image_type=example["image_type"],
                counterpart_id=example["counterpart_idx"],
            )
        )

        answer_idx = ord(example["answer"]) - ord("A")
        if self.format == "multiple_choice":
            out.update(
                question=question,
                options=options,
                answer_idx=answer_idx,
                style="eval_multiple_choice" if self.legacy else "mantis_instruct_mc",
            )
            if not self.legacy:
                out["content_in_mc"] = False
        else:
            out.update(
                question=prompt,
                answer=example["answer"],
                style=f"eval_multi_image_{self.format}",
            )
            out["metadata"]["options"] = options
            out["metadata"]["answer_idx"] = answer_idx

        return out


class MantisEvalConfig(HfDatasetConfig):
    """
    Multi-image reasoning benchmark from the Mantis paper.
    VQA questions that each involve 2-5 images.
    https://huggingface.co/datasets/TIGER-Lab/Mantis-Eval
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 32
    PATH: ClassVar[str] = "TIGER-Lab/Mantis-Eval"
    question_type: str = "all"
    legacy: bool = False

    @property
    def name(self):
        return "mantis_eval"

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return VqaEval("mantis_eval_mc", n_to_log=n_to_log)

    def prepare_dataset(self, hf_dataset, split: str):
        assert split in ["test"]
        assert self.question_type in ["all", "multi-choice", "short-answer"]
        if self.question_type != "all":
            hf_dataset = hf_dataset.filter(lambda ex: ex["question_type"] == self.question_type)
        return hf_dataset

    def _question_template(self, question, options, question_type):
        question, _ = replace_images(question, [])
        if question_type == "multi-choice":
            option_text = "\n".join(options)
            prompts = [
                question,
                option_text,
                "Select the correct answer from the options above.",
            ]
            prompt = "\n".join(prompts)
        else:
            prompt = question
        return prompt

    def format_example(self, example, rng, split: str):
        ex = example
        prompt = self._question_template(ex["question"], ex["options"], ex["question_type"])

        if self.legacy:
            style = (
                "eval_multi_image_short_answer"
                if ex["question_type"] == "multi-choice"
                else "eval_multi_image_short_answer"
            )
        else:
            style = (
                "mantis_instruct_mc"
                if ex["question_type"] == "multi-choice"
                else "mantis_instruct_da"
            )

        out = dict(
            image=ex["images"],
            question=prompt,
            answer=ex["answer"],
            style=style,
            metadata=dict(
                example_id=ex["id"],
                question_type=ex["question_type"],
                category=ex["category"],
                data_source=ex["data_source"],
                options=[re.sub(r"\([A-Z]\)\s*", "", o.lstrip(), count=1) for o in ex["options"]],
            )
        )

        return out


class MMSIBenchConfig(ListDatasetConfig):
    """
    MMSI-Bench (Multi-Image Spatial Intelligence) — 1 000 multiple-choice
    VQA questions that each involve 2-10 images.
    Hugging Face repo: https://huggingface.co/datasets/RunsenXu/MMSI-Bench
    Paper: arXiv 2505.23764

    ── Splits ────────────────────────────────────────────────────────
      • test   (1 000 rows)  ← the only official split so far
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 32
    PATH: ClassVar[str] = "RunsenXu/MMSI-Bench"
    format: str = "multiple_choice"
    keep_in_memory: bool = False

    @property
    def name(self):
        return "mmsi_bench"

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return MMSIBenchEval(n_to_log)


    @classmethod
    def download(cls, n_procs=1):
        local_name = join(ACADEMIC_DATASETS, "mmsi_bench")
        datasets.load_dataset_builder(cls.PATH).download_and_prepare()
        ds = datasets.load_dataset(cls.PATH)
        save_local_dataset(ds, local_name, n_procs)

    def question_template(self, question, format):
        if format == "answer_first":
            format_instruction = "Choose the correct option and then explain your reasoning."
        elif format == "answer_last":
            format_instruction = "Explain your reasoning and then choose the correct option."
        else:
            format_instruction = "Select the correct answer from the options above."
        prompts = [question, format_instruction]
        prompt = "\n".join(prompts)
        return prompt

    def extract_options(self, question):
        matches = re.findall(r'[A-D]:\s*(.*?)(?=\s+[A-D]:|$)', question, flags=re.DOTALL)
        return matches

    def build_data(self, split: str):
        assert split in ["test"]
        return datasets.load_from_disk(
            join(ACADEMIC_DATASETS, "mmsi_bench"), keep_in_memory=self.keep_in_memory
        )[split]

    def format_example(self, example, rng, split: str):
        ex = example
        prompt = self.question_template(ex["question"], self.format)
        options = self.extract_options(ex["question"])

        fmt = "mc" if self.format == "multiple_choice" else self.format

        out = dict(
            image=ex["images"],
            question=prompt,
            answer=ex["answer"],
            rationale=ex["thought"],
            style=f"eval_multi_image_{fmt}",
            metadata=dict(
                example_id=ex["id"],
                question_type=ex["question_type"],
                options=options,
                answer_idx=ord(ex["answer"]) - ord("A"),
            )
        )

        return out


class MMIUConfig(HfDatasetConfig):
    """
    MMIU (Multimodal Multi-image Understanding) benchmark
    7 types of multi-image relationships, 52 tasks, 77K images, and 11K meticulously curated multiple-choice questions
    VQA questions that each involve 1-62 images.
    Hugging Face repo: https://huggingface.co/datasets/FanqingM/MMIU-Benchmark
    Paper: arXiv 2408.02718
    """

    DEFAULT_MAX_TOKENS: ClassVar[int] = 32
    PATH: ClassVar[str] = "FanqingM/MMIU-Benchmark"

    # List of image ZIP files in the MMIU repository
    IMAGE_ZIP_FILES: ClassVar[List[str]] = [
        '2D-spatial.zip',
        '3D-spatial.zip',
        'Continuous-temporal.zip',
        'Discrete-temporal.zip',
        'High-level-obj-semantic.zip',
        'High-level-sub-semantic.zip',
        'Low-level-semantic.zip'
    ]

    format: str = "multiple_choice"
    legacy: bool = False

    @property
    def name(self):
        return "mmiu"

    @classmethod
    def download(cls, n_procs=1):
        local_name = join(ACADEMIC_DATASETS, "mmiu")
        if exists(local_name):
            return
        from huggingface_hub import hf_hub_download
        import zipfile
        from pathlib import Path

        # Download and unzip the image files
        logging.info("Downloading MMIU images...")
        for zip_file in cls.IMAGE_ZIP_FILES:
            local_zip_file = hf_hub_download(
                repo_id=cls.PATH,
                repo_type="dataset",
                filename=zip_file,
                revision="main",
                local_dir=join(DATA_HOME, "mmiu"),
                local_dir_use_symlinks=False,
            )
            extract_dir = join(DATA_HOME, "mmiu", zip_file.replace(".zip", ""))
            Path(extract_dir).mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(local_zip_file, "r") as zip_ref:
                zip_ref.extractall(extract_dir)
            Path(local_zip_file).unlink()

        datasets.load_dataset_builder(cls.PATH).download_and_prepare()

    def get_default_evaluator(self, n_to_log=None):
        if self.format == "multiple_choice":
            return MMIUEval(n_to_log=n_to_log)
        else:
            raise NotImplementedError()

    def prepare_dataset(self, hf_dataset, split: str):
        assert split in ["test"]
        hf_dataset = hf_dataset.add_column("__index__", list(range(len(hf_dataset))))
        return hf_dataset

    def _question_template(self, question, options, format: str, sep: str = "."):
        option_text = "\n".join(
            f"{chr(ord('A') + idx)}{sep} {options[idx]}" for idx in range(len(options))
        )
        if format == "answer_first":
            question += " Choose the correct option and then explain your reasoning."
        elif format == "answer_last":
            question += " Explain your reasoning and then choose the correct option."
        prompts = [question, option_text]
        if format == "short_answer":
            prompts.append("Select the correct answer from the options above.")
        prompt = "\n".join(prompts)
        return question, prompt

    def _extract_options(self, option_string: str):
        matches = []
        for ix, (_, letter, answer) in enumerate(re.findall(r'(^|\n)([A-Z]):\s?([^\n]+)', option_string, flags=re.DOTALL | re.MULTILINE)):
            assert letter == string.ascii_uppercase[ix]
            matches.append(answer)
        return matches

    def format_example(self, example, rng, split: str):
        ex = example
        example_id = str(ex.get("__index__", ""))
        images = [join(DATA_HOME, "mmiu", img[len("./"):]) for img in ex["input_image_path"]]
        relationship = list(set([img.split("/")[1] for img in ex["input_image_path"]]))
        assert len(relationship) == 1, "It should only have one relationship"
        relationship = relationship[0]
        options = self._extract_options(ex["options"])
        question, prompt = self._question_template(ex["question"], options, self.format)

        # Note the ex["options"] is sometimes an option not listed in ex["options"], for
        # example the output will be G but the options will only have A-D
        # Therefore we can't get a true ground-truth answer_idx reliably, although it is not
        # needed given this is an eval set
        # answer_idx = ord(ex["output"]) - ord("A")
        # if len(options) <= answer_idx:
        #     raise ValueError()

        fmt = "mc" if self.format == "multiple_choice" else self.format

        out = dict(
            image=images,
            question=prompt if self.legacy else question,
            answer=ex["output"],
            style=f"eval_multi_image_{fmt}" if self.legacy else f"mantis_instruct_{fmt}",
            metadata=dict(
                example_id=example_id,
                task=ex["task"],
                relationship=relationship,
                context=ex["context"],
                visual_input_component=ex["visual_input_component"],
                source=ex["source"],
                num_images=len(images),
            )
        )

        if self.legacy:
            # out["answer"] = ex["output"]
            out["metadata"]["options"] = options
            # out["metadata"]["answer_idx"] = ord(ex["output"]) - ord("A")
        else:
            out["options"] = options
            # out["metadata"]["answer_idx"] = ord(ex["output"]) - ord("A")
            out["content_in_mc"] = False

        return out


class MantisInstructConfig(ListDatasetConfig):
    SOURCE: ClassVar[str] = join(DATA_HOME, "mantis-instruct") if DATA_HOME is not None else None
    NAMES: ClassVar[List[str]] = [
        "nlvr2",
        "llava_665k_multi",
        "spot-the-diff",
        "nextqa",
        "star",
    ]
    TRAIN_ONLY: ClassVar[List[str]] = [
        "llava_665k_multi",
        "spot-the-diff",
        "nextqa",
        "star",
    ]
    SPLITS: ClassVar[List[str]] = ["train", "validation"]
    PATH: ClassVar[str] = "TIGER-Lab/Mantis-Instruct"

    subset: str
    direct_answer: bool = False
    multi_image_only: bool = False
    flat: bool = False
    sample: Optional[int] = None
    keep_in_memory: bool = False
    exclude_coco_val2017: bool = True
    """Drop examples with a COCO val2017 image or a copy of one (see `coco_val2017.py`). llava_665k
    has 2,331 as Visual Genome/GQA files."""

    @property
    def name(self):
        if self.multi_image_only:
            return f"mantis_instruct_{self.subset}_multi_only"
        else:
            return f"mantis_instruct_{self.subset}"

    @classmethod
    def download(cls, n_procs=1, names: Optional[List[str]] = None):
        """Our preprocessed questions (from the Molmo2 release) and the Mantis-Instruct images, for
        the subsets in `names` (default all)"""
        from huggingface_hub import snapshot_download
        import zipfile
        from pathlib import Path

        for name in (names or cls.NAMES):
            datasets.load_dataset_builder(cls.hf_source(name)).download_and_prepare()
            splits = ["train"] if name in cls.TRAIN_ONLY else ["train", "val"]
            if all(exists(join(cls.SOURCE, name, f"{split}_images")) for split in splits):
                continue
            logging.info(f"Downloading Mantis-Instruct, {name}...")
            snapshot_download(
                repo_id=cls.PATH,
                repo_type="dataset",
                revision="main",
                local_dir=cls.SOURCE,
                allow_patterns=[f"{name}/*", f"{name}/**"],
            )
            for split in splits:
                # Unzip the images and remove the zip file
                zip_path = join(cls.SOURCE, name, f"{split}_images.zip")
                extract_dir = join(cls.SOURCE, name, f"{split}_images")
                if exists(extract_dir):
                    continue
                logging.info(f"Unzipping Mantis-Instruct, {name} images...")
                Path(extract_dir + ".tmp").mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zip_path, "r") as zip_ref:
                    zip_ref.extractall(extract_dir + ".tmp")
                os.replace(extract_dir + ".tmp", extract_dir)
                Path(zip_path).unlink()

    @staticmethod
    def hf_source(name):
        return f"allenai/molmo2-mantis-instruct-{name}"

    def shuffle_options(self, options: List[str], answer_idx: int, rng: np.random.RandomState):
        perm = rng.permutation(len(options))
        shuffled_options = [options[i] for i in perm]

        inverse_perm = np.empty_like(perm)
        inverse_perm[perm] = np.arange(len(perm))

        shuffled_answer_idx = int(inverse_perm[answer_idx])
        return shuffled_options, shuffled_answer_idx

    def build_data(self, split: str):
        # TODO: Add support for multi-turn conversations
        assert split in self.SPLITS
        data = datasets.load_dataset(self.hf_source(self.subset), split=split, keep_in_memory=self.keep_in_memory)
        # Image paths are stored relative to DATA_HOME
        data = data.map(lambda images: dict(images=[join(DATA_HOME, x) for x in images]), input_columns="images")
        if self.multi_image_only:
            data = data.filter(lambda images: len(images) > 1, input_columns="images")
        if self.exclude_coco_val2017 and split == "train":
            data = data.filter(lambda images: not any(is_coco_val2017(x) for x in images),
                               input_columns="images")
        if self.flat:
            flattened_data = []
            for item in data:
                for i in range(len(item["mc_question"])):
                    flattened_data.append(dict(
                        subset=item["subset"],
                        example_id=f"{item['example_id']}-{i:03d}",
                        images=item["images"],
                        mc_question=item["mc_question"][i],
                        oe_question=item["oe_question"][i],
                        direct_answer=item["direct_answer"][i],
                        choices=item["choices"][i],
                        correct_choice_idx=item["correct_choice_idx"][i],
                    ))
            if self.sample:
                logging.info(f"Sampling {self.sample} of {len(flattened_data)} ({100*self.sample/len(flattened_data)}:0.1f)")
                np.random.RandomState(9123).shuffle(flattened_data)
                flattened_data = flattened_data[:self.sample]
            return flattened_data
        else:
            assert self.sample is None
            return data

    def format_example(self, example, rng, split: str):
        ex = example
        style = "mantis_instruct_" + ("da" if self.direct_answer else "mc")

        if self.flat:
            question = ex["oe_question"] if self.direct_answer else ex["mc_question"]
            out = dict(
                image=ex["images"],
                question=question,
                metadata=dict(
                    example_id=ex["example_id"],
                    subset=ex["subset"],
                ),
                style=style,
            )
            if self.direct_answer:
                out["answer"] = ex["direct_answer"]
            else:
                out["options"], out["answer_idx"] = self.shuffle_options(
                    ex["choices"], ex["correct_choice_idx"], rng
                )
        else:
            questions = ex["oe_question"] if self.direct_answer else ex["mc_question"]
            messages = []
            for i, question in enumerate(questions):
                if self.direct_answer:
                    messages.append(dict(question=question, answer=ex["direct_answer"][i], style=style))
                else:
                    options, answer_idx = self.shuffle_options(
                        ex["choices"][i], ex["correct_choice_idx"][i], rng
                    )
                    messages.append(
                        dict(
                            question=question,
                            options=options,
                            answer_idx=answer_idx,
                            style=style,
                        )
                    )
            out = dict(
                image=ex["images"],
                message_list=messages,
                metadata=dict(
                    example_id=ex["example_id"],
                    subset=ex["subset"],
                ),
            )

        return out


class Ego3dBenchConfig(HfDatasetConfig):
    """5-7 images per question"""
    DEFAULT_MAX_TOKENS: ClassVar[int] = 12
    PATH: ClassVar[str] = "vbdai/Ego3D-Bench"

    @property
    def name(self):
        return "ego3d_bench"

    def download(self, n_procs=1):
        from huggingface_hub import snapshot_download
        import zipfile
        from pathlib import Path

        # Download the dataset
        logging.info("Downloading Ego3D-Bench...")
        snapshot_download(
            repo_id=self.PATH,
            repo_type="dataset",
            revision="main",
            local_dir=join(DATA_HOME, "Ego3D-Bench"),
            local_dir_use_symlinks=False,
        )

        zip_path = join(DATA_HOME, "Ego3D-Bench", "raw_images.zip")
        extract_dir = join(DATA_HOME, "Ego3D-Bench", "images")
        Path(extract_dir).mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(extract_dir)
        Path(zip_path).unlink()

        datasets.load_dataset_builder(self.PATH).download_and_prepare()

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return Ego3dBenchEval(n_to_log=n_to_log)


    IMAGE_ORDERS: ClassVar[Dict[str, List[str]]] = {
        "nuscenes": ['Front_Left','Front','Front_Right','Back_Right','Back','Back_Left'],
        "waymo": ['Front','Front_Left','Side_Left','Front_Right','Side_Right'],
        "argoverse": ['Front_Left','Front','Front_Right','Right','Back_Right','Back_Left','Left'],
    }

    def prepare_dataset(self, hf_dataset, split: str):
        assert split == "test"
        return hf_dataset

    def _replace_placeholders_by_source(self, question: str, source: str) -> str:
        orders = self.IMAGE_ORDERS[source]
        labels = [k.replace("_", " ") for k in orders]
        label_to_num = {label: i+1 for i, label in enumerate(labels)}

        alternation = "|".join(map(re.escape, labels))

        pattern = re.compile(
            rf"(?mi)^({alternation})\s+view\s*:\s*<image>"
        )

        def repl(m):
            view = m.group(1)
            n = label_to_num[view]
            return f"{view} view: Image {n}"  # "<image>" → "Image n"

        return pattern.sub(repl, question)

    def _process_qo(self, question: str, options):
        if options is None:
            question += "\nAnswer with a single number only."
        else:
            options = [opt[2:].lstrip() for opt in options]  # Remove prefix "[LETTER]. "

        return question, options

    def format_example(self, example, rng, split: str):
        ex = example
        source = ex["source"]
        image_orders = list(self.IMAGE_ORDERS[source])
        if source == "argoverse":
            image_orders[3] = "Side_Right"
            image_orders[6] = "Side_Left"
        images = [
            join(DATA_HOME, "Ego3D-Bench", "images", ex["images"][view])
            for view in image_orders
        ]
        question = self._replace_placeholders_by_source(ex["question"], source)
        question, options = self._process_qo(question, ex["options"])

        out = dict(
            image=images,
            question=question,
            metadata=dict(
                source=source,
                category=ex["category"],
            )
        )

        if options is None:
            out["answer"] = ex["answer"]
            out["style"] = "eval_multi_image_da"
            out["metadata"]["task"] = "number"
        else:
            out["answer_idx"] = ord(ex["answer"]) - ord("A")
            out["content_in_mc"] = False
            out["options"] = options
            out["style"] = "eval_multi_image_mc"
            out["metadata"]["task"] = "multi_choice"

        return out


class BLINKConfig(ListDatasetConfig):
    """1-4 images per question"""
    DEFAULT_MAX_TOKENS: ClassVar[int] = 12
    NAMES: ClassVar[List[str]] = [
        'Art_Style', 'Functional_Correspondence', 'Multi-view_Reasoning',
        'Relative_Reflectance', 'Visual_Correspondence', 'Counting',
        'IQ_Test', 'Object_Localization', 'Semantic_Correspondence',
        'Visual_Similarity', 'Forensic_Detection', 'Jigsaw',
        'Relative_Depth', 'Spatial_Relation',
    ]

    @property
    def name(self):
        return "blink"

    @classmethod
    def download(cls, n_procs=1):
        for name in cls.NAMES:
            builder = datasets.load_dataset_builder("BLINK-Benchmark/BLINK", name=name)
            builder.download_and_prepare()

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return BLINKEval(n_to_log=n_to_log)


    def build_data(self, split: str):
        split = "val" if split == "validation" else split
        all_parts = []
        for name in self.NAMES:
            all_parts.append(datasets.load_dataset("BLINK-Benchmark/BLINK", name=name, split=split,
                                                   keep_in_memory=True))
        return datasets.concatenate_datasets(all_parts)

    def format_example(self, example, rng, split: str):
        ex = example
        images = [ex[f"image_{i}"] for i in range(1, 5) if ex[f"image_{i}"] is not None]
        if len(images) > 1:
            style = "mantis_instruct_mc"
        else:
            style = "eval_multiple_choice"

        answer = ex["answer"].replace("(", "").replace(")", "")

        out = dict(
            image=images if len(images) > 1 else images[0],
            question=ex["prompt"],
            answer=answer,
            style=style,
            metadata=dict(
                options=ex["choices"],
                answer_idx=ord(answer) - ord("A"),
                example_id=ex["idx"],
                sub_task=ex["sub_task"],
            )
        )
        return out
    


class Tulu4FilteredConfig(ListDatasetConfig):
    """The OLMo 3 instruct SFT data (no tools), classified into code/non-english categories so it
    can be filtered for Molmo training"""
    HF_SOURCE: ClassVar[str] = "allenai/molmo2-tulu4-classified"
    use_code: bool = False
    use_puzzles: bool = False
    use_reasoning: bool = False
    use_non_english: bool = False
    max_first_msg_len: int = 4096

    @property
    def name(self):
        return "tulu4_max_2304"

    @classmethod
    def download(cls, n_procs=1):
        datasets.load_dataset_builder(cls.HF_SOURCE).download_and_prepare(num_proc=n_procs)

    @classmethod
    def format_messages(cls, parts):
        messages = []
        if parts[0]["role"] == "system":
            assert parts[1]["role"] == "user"
            assert "\n" not in parts[0]['content']
            messages.append(f"System: {parts[0]['content']}\n{parts[1]['content']}")
            parts = parts[2:]
        elif parts[0]["role"] == "assistant":
            return None
        else:
            messages.append(parts[0]['content'])
            parts = parts[1:]

        for ix, message in enumerate(parts):
            if ix % 2 == 0:
                if message["role"] != "assistant":
                    return None
            else:
                if message["role"] != "user":
                    return None
            messages.append(message["content"])
        if len(messages) <= 1:
            return None
        return messages

    def build_data(self, split: str):
        use_code = self.use_code
        use_puzzles = self.use_puzzles
        use_reasoning = self.use_reasoning
        use_non_english = self.use_non_english
        max_first_msg_len = self.max_first_msg_len
        data = datasets.load_dataset(self.HF_SOURCE, split="train", keep_in_memory=False)
        def _filter(cls, src, n_tokens, empty_message, has_special_token):
            if empty_message or has_special_token:
                return False
            if src in ["allenai/dino-hardcodes", "allenai/hardcoded-olmo"]:
                return False
            if not use_puzzles and src == "allenai/puzzle_data_160k-ngram-filtered":
                return False
            if not use_reasoning and src in [
                "faezeb/verifiable-reasoning-v3-o4-mini-length-filtered-verified",
                "allenai/verifiable-reasoning-filtered-o4-mini-filtered",
            ]:
                return False
            if not use_code and cls == "code":
                return False
            if not use_non_english and cls == "non-english":
                return False
            if max_first_msg_len and n_tokens > max_first_msg_len:
                return False
            return True
        return data.filter(_filter, input_columns=["category", "source", "first_message_qwen3_tokens", "empty_messages", "has_special_token"])

    def format_example(self, example, rng, split: str):
        messages = self.format_messages(example["messages"])
        assert messages is not None
        return dict(
            message_list=[dict(messages=messages, style="text_sft")],
            metadata=dict(
                example_id=example["id"],
                source=example["source"],
            )
        )


class SACoGold(ListDatasetConfig):
    SUBSETS: ClassVar = ["attributes", "crowded", "fg_food", "fg_sports_equipment", "metaclip", "sa1b", "wiki_common"]
    subset: str = "all"
    max_points: Optional[int] = None
    segmentation: bool = False
    sample: Optional[int] = None
    prompt_kind: Optional[str] = None

    @property
    def name(self):
        name = "sa-co-gold-v4"
        if self.subset != "all":
            name += f"_{self.subset}"
        if self.segmentation:
            name += "-seg"
        if self.sample is None:
            name += "-full"
        return name

    def _format_query(self, text_input):
        parts = text_input.split()
        command = "Segment" if self.segmentation else "Point to"
        if parts[0].lower() == "the":
            return f"{command} {text_input}"
        elif parts[0].lower() in ["a", "an"]:
            return f"{command} the {' '.join(parts[1:])}"
        else:
            return f"{command} the {text_input}"

    def get_default_evaluator(self, n_to_log=None):
        if self.segmentation:
            raise NotImplementedError("v4 segmentation evals were removed, use SACoGoldV5")
        return SACoGoldPointEvaluator()

    def selected_subsets(self) -> List[str]:
        if self.subset == "all":
            return list(self.SUBSETS)
        assert self.subset in self.SUBSETS
        return [self.subset]

    HF_SOURCE: ClassVar[str] = "facebook/SACo-Gold"

    @classmethod
    def download(cls, n_procs=1):
        """Fetches the annotations (from a gated HF repo: request access first); the images must be
        downloaded by hand, see the error below"""
        from huggingface_hub import hf_hub_download
        home = join(os.environ["MOLMO_DATA_DIR"], "torch_datasets", "sa-co-gold")
        for subset in cls.SUBSETS:
            for part in "abc":
                hf_hub_download(cls.HF_SOURCE, f"gold_{subset}_merged_{part}_release_test.json",
                                repo_type="dataset", local_dir=join(home, "gt-annotations"))
        missing = [d for d in ["metaclip-images", "sa1b-images"] if not exists(join(home, d))]
        if missing:
            raise FileNotFoundError(
                f"SA-Co/Gold's images cannot be downloaded automatically; put them in {home}/metaclip-images "
                f"(MetaCLIP images, e.g. metaclip-images/1/1001/metaclip_1_1001_<id>.jpeg) and "
                f"{home}/sa1b-images (e.g. sa1b-images/sa_<id>.jpg), from the sources listed in "
                f"https://github.com/facebookresearch/sam3/blob/main/scripts/eval/gold/README.md. Missing: {missing}")

    def load_subset(self, subset: str) -> List[Dict[str, Any]]:
        """Every example of one subset, before any sampling."""
        home = join(os.environ["MOLMO_DATA_DIR"], "torch_datasets", "sa-co-gold")
        metaclip_home = join(home, "metaclip-images")
        saib_home = join(home, "sa1b-images")
        subset_examples = []
        image_id_to_anno = defaultdict(lambda: dict(a=[], b=[], c=[]))
        images = defaultdict(list)
        for part in "abc":
            file = join(home, "gt-annotations", f"gold_{subset}_merged_{part}_release_test.json")
            with open(resource_path(file), "r") as f:
                data = json.load(f)
            annotations = data["annotations"]
            for img in data["images"]:
                images[img["id"]].append(img)
            for ann in annotations:
                image_id_to_anno[ann["image_id"]][part].append(ann)
        for image_id, image_datas in images.items():
            if any(not x["is_instance_exhaustive"] for x in image_datas):
                continue
            annos = image_id_to_anno[image_id]
            image_file = image_datas[0]["file_name"]
            assert all(image_file == x["file_name"] for x in image_datas[1:])

            text_input = image_datas[0]['text_input']
            assert all(text_input == x["text_input"] for x in image_datas[1:])

            if image_file.startswith("sa_"):
                image_file = join(saib_home, image_file)
            else:
                image_file = join(metaclip_home, image_file)
            subset_examples.append(dict(
                image=image_file,
                text_input=text_input,
                metadata=dict(
                    image_datas[0],
                    annotations=annos,
                    subset=subset,
                ),
            ))
        return subset_examples

    def build_data(self, split: str):
        assert split == "test"
        examples = []
        for subset in self.selected_subsets():
            subset_examples = self.load_subset(subset)
            if self.sample is not None and self.sample < len(subset_examples):
                np.random.RandomState(68181).shuffle(subset_examples)
                subset_examples = subset_examples[:self.sample]
            examples += subset_examples
        return examples

    def format_example(self, example, rng, split) -> Dict[str, Any]:
        example = dict(example)
        text_input = example.pop("text_input")
        if self.segmentation:
            parts = text_input.split()
            if parts[0].lower() in ["a", "the", "an"]:
                text_input = " ".join(parts[1:])
            if self.prompt_kind == "model":
                return dict(example, style="pixmo_seg", label=text_input)
            else:
                return dict(example, style="segmentation",
                            question=self._format_query(text_input))
        else:
            if self.prompt_kind == "model":
                parts = text_input.split()
                if parts[0].lower() in ["a", "the", "an"]:
                    text_input = " ".join(parts[1:])
                return dict(example, style="pointing", label=text_input)
            else:
                return dict(example, style="pointing",
                            query=self._format_query(text_input))


class SACoGoldV5(SACoGold):
    """SA-Co gold re-sampled to fix the base-rate skew that dominates the v4 metrics.

    v4 caps each subset at `sample` examples drawn uniformly, so it inherits the source's
    76-96% absent-query rate: the pooled scores end up measuring refusal rather than pointing,
    and the few hundred positives per subset are the noise bottleneck. Here every example any
    annotator marked positive is kept (they are the scarce class) and the all-absent ones are
    capped at `n_negative`.

    That is case-control sampling, so metrics built from within-class rates -- `is_present_acc`
    and `is_absent_acc` -- carry over unchanged. Metrics that mix the classes (IL_MCC, the pooled
    f1) do NOT: they need each example scaled by 1/its class's sample rate, which is recorded on
    every example's metadata and applied by `GroundingEvaluatorV5`.

    Note the sampled balance is not the balance the SA-Co metric scores against: its oracle picks
    whichever ground truth fits the prediction best, empty ones included, so an example drawn as a
    positive is scored as a negative whenever the model stays silent and some annotator did too.
    """

    POSITIVE_SEED: ClassVar[int] = 904311
    NEGATIVE_SEED: ClassVar[int] = 517244

    def get_default_evaluator(self, n_to_log=None):
        # A predicted point is scored as a one-pixel mask, so it only ever overlaps a GT mask by
        # ~1/area: masks want a real IoU threshold, points want "any overlap at all".
        return GroundingEvaluatorV5(
            subsets=list(self.SUBSETS), is_segmentation=self.segmentation)

    n_positive: Optional[int] = 2000
    """Per-subset cap on examples at least one annotator marked positive; None keeps them all.

    Capping costs little -- every subset lands at the same precision instead of ranging over a
    3.4x spread, which is what the mean over subsets actually needs -- and keeps the eval smaller
    than v4's."""

    n_negative: int = 3000
    """Per-subset cap on examples where all annotators marked the query absent.

    Larger than `n_positive` on purpose: models sit near ceiling on present queries
    (is_present_acc ~0.96) but not on absent ones (is_absent_acc ~0.85), so a negative carries
    ~3.3x the per-example variance and the absent side dominates the error on any presence
    metric. 2000/3000 is within 0.5% of the variance-optimal split for its size."""

    @property
    def name(self):
        name = "sa-co-gold-v5"
        if self.subset != "all":
            name += f"_{self.subset}"
        if self.segmentation:
            name += "-seg"
        return name + f"-p{'all' if self.n_positive is None else self.n_positive}-k{self.n_negative}"

    def build_data(self, split: str):
        assert split == "test"
        assert self.sample is None, "SACoGoldV5 samples via n_positive/n_negative; `sample` is unused"
        examples = []
        for subset in self.selected_subsets():
            positive, negative = [], []
            for ex in self.load_subset(subset):
                annos = ex["metadata"]["annotations"]
                n_pos = sum(1 for part in "abc" if len(annos[part]) > 0)
                ex["metadata"]["n_annotators_positive"] = n_pos
                (negative if n_pos == 0 else positive).append(ex)
            kept = {}
            for tag, pool, cap, seed in [
                ("positive", positive, self.n_positive, self.POSITIVE_SEED),
                ("negative", negative, self.n_negative, self.NEGATIVE_SEED),
            ]:
                if cap is not None and cap < len(pool):
                    np.random.RandomState(seed).shuffle(pool)
                    pool = pool[:cap]
                kept[tag] = pool
            # Recorded per example so a scorer can undo the subsampling without knowing how the
            # dataset was built; 1.0 when the cap did not bind. Within-class metrics (J,
            # is_present_acc, positive_macro_F1) need neither.
            rates = dict(
                positive_sample_rate=1.0 if not positive else len(kept["positive"])/len(positive),
                negative_sample_rate=1.0 if not negative else len(kept["negative"])/len(negative),
            )
            for ex in kept["positive"] + kept["negative"]:
                ex["metadata"].update(rates)
            examples += kept["positive"] + kept["negative"]
        return examples


def subsample_evenly(counts: np.ndarray, subsample: int) -> np.ndarray:
    total = counts.sum()
    exact = counts * (subsample / total)
    floored = np.floor(exact).astype(np.int64)
    leftover = subsample - floored.sum()
    remainders = exact - floored

    # Indices of largest remainders get the leftover units
    top_indices = np.argpartition(remainders, -leftover)[-leftover:]
    floored[top_indices] += 1
    return floored


class SACoGoldSubset(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 1024
    subset_file: ClassVar = join(os.environ.get("MOLMO_DATA_DIR", ""), "torch_datasets", "sa-co-gold", "molmo-subset-v2.json")
    subsample: Optional[int] = None
    prompt_kind: Optional[str] = None

    def _format_query(self, text_input):
        parts = text_input.split()
        if parts[0].lower() in ["a", "the"]:
            return f"Point to {text_input}"
        else:
            return f"Point to the {text_input}"

    @classmethod
    def download(cls, n_procs=1):
        rng = np.random.RandomState(369817)
        examples = SACoGold().build("test")
        count_to_subset = defaultdict(list)
        for ex in examples.data:
            n_annotations = max(len(x) for x in ex["metadata"]["annotations"].values())
            count_to_subset[n_annotations].append(ex)
        all_examples = []
        for i in range(1, 31):
            examples = count_to_subset[i]
            to_sample = int(round(500 * i**(-0.6)))
            to_sample = min(to_sample, len(examples))
            ixs = rng.choice(len(examples), to_sample, replace=False)
            for ix in ixs:
                ex = examples[ix]
                ex["metadata"]["weight"] = 1/to_sample
                all_examples.append(ex)
        with open(cls.subset_file, "w") as f:
            json.dump(all_examples, f)

    def get_default_evaluator(self, n_to_log=None):
        return SACoGoldPointEvaluator()

    @property
    def name(self):
        if self.subsample is not None:
            return f"sa-co-gold-subset-v4-s{self.subsample}"
        return "sa-co-gold-subset-v4"

    def build_data(self, split: str):
        assert split == "test"
        with open(resource_path(self.subset_file)) as f:
            data = json.load(f)
        if self.subsample:
            rng = np.random.RandomState(8931)
            count_to_subset = defaultdict(list)
            for ex in data:
                n_annotations = max(len(x) for x in ex["metadata"]["annotations"].values())
                count_to_subset[n_annotations].append(ex)
            vals = list(count_to_subset)
            counts = np.array([len(count_to_subset[k]) for k in vals])
            new_counts = subsample_evenly(counts, self.subsample)
            data = []
            for ix, new_count in zip(vals, new_counts):
                cur = count_to_subset[ix]
                to_keep = rng.choice(len(cur), new_count, replace=False)
                for i in to_keep:
                    ex = cur[i]
                    ex["metadata"] = dict(ex["metadata"], weight=1/new_count)
                    data.append(ex)
            assert len(data) == self.subsample, f"{len(data)} != {self.subsample}"
            return data
        else:
            return data

    def format_example(self, example, rng, split) -> Dict[str, Any]:
        example = dict(example)
        text_input = example.pop("text_input")
        if self.prompt_kind == "model":
            parts = text_input.split()
            if parts[0].lower() in ["a", "the", "an"]:
                text_input = " ".join(parts[1:])
            return dict(example, style="pointing", label=text_input)
        else:
            return dict(example, style="pointing",
                        question=self._format_query(text_input))


class CocoTrain(BaseDatasetConfig):
    """
    COCO train annotations from refcoco, refcoco+, refcocog, grefcoco and lvis
    Samples negatives
    """
    decontaminate: bool = False
    lvis: bool = True
    min_area: Optional[int] = 0
    n_negatives: float = 0
    negative_weight: Optional[float] = None
    use_lvis_synonyms: bool = False
    negatives_temperature: float = 2.0
    style: str = "source"
    exclude_coco_val2017: bool = True
    """Drop COCO val2017 images and copies of them (see `coco_val2017.py`). Only 6 copies, since
    the data is COCO train"""

    @classmethod
    def download(cls, n_procs=1):
        from olmo.data.coco_train_data import LVIS_TRAIN_URL, build_coco_train_data, download_refer
        fetch_coco_images(join(os.environ["MOLMO_DATA_DIR"], "images", "coco"), "train2014", "train2017")
        out = join(ACADEMIC_DATASETS, "coco_data_hf_v2")
        if exists(out):
            return
        lvis_dir = join(ACADEMIC_DATASETS, "lvis")
        fetch(LVIS_TRAIN_URL, lvis_dir, "lvis_v1_train.json")
        refer_dir = join(DATA_HOME, "refcoco")
        download_refer(refer_dir)
        build_coco_train_data(join(lvis_dir, "lvis_v1_train.json"), refer_dir, out)

    def build(self, split) -> 'CocoTrainDataset':
        assert split == "train"
        dataset = datasets.load_from_disk(join(ACADEMIC_DATASETS, "coco_data_hf_v2"), keep_in_memory=False)
        if not self.lvis:
            dataset = dataset.filter(lambda x: x, input_columns="has_refcoco",
                                     keep_in_memory=True, load_from_cache_file=False)
        if self.decontaminate:
            dataset = dataset.filter(lambda x: not x, input_columns="in_refoco_eval",
                                     keep_in_memory=True, load_from_cache_file=False)
        if self.exclude_coco_val2017 and split == "train":
            dataset = dataset.filter(lambda x: not is_coco_val2017(x), input_columns="image",
                                     keep_in_memory=True, load_from_cache_file=False)
        if self.min_area is not None:
            dataset = dataset.filter(lambda x: x == -1 or x > self.min_area, input_columns="min_area",
                                     keep_in_memory=True, load_from_cache_file=False)
        if self.n_negatives or self.use_lvis_synonyms:
            with open(join(ACADEMIC_DATASETS, "coco_data_hf_v2", "lvis_categories.json")) as f:
                categories = json.load(f)
            # Indexed by LVIS category_id, which is 1-based, so slot 0 is an unused placeholder
            category_data = [None] + [categories[str(k+1)] for k in range(len(categories))]
        else:
            category_data = None
        if self.n_negatives:
            counts = np.zeros([len(category_data)], dtype=np.int32)
            for cats in dataset["lvis_categories"]:
                counts[cats] += 1
            # Temperature-scale the frequencies (T=2 -> sqrt) to better balance rare classes in the
            # negative samples. Only non-zero counts are scaled, so categories that never occur
            # (including the placeholder at index 0) stay at probability zero without taking log(0).
            probs = np.zeros(len(counts), dtype=np.float64)
            present = counts > 0
            probs[present] = (counts[present] / counts.sum()) ** (1.0 / self.negatives_temperature)
            probs /= probs.sum()
        else:
            probs = None
        return CocoTrainDataset(self, dataset, category_data, probs)


@dataclasses.dataclass
class CocoTrainDataset(Dataset):
    cfg: CocoTrain
    dataset: datasets.Dataset
    category_names: List[str]
    category_p: np.ndarray

    def __len__(self):
        return len(self.dataset)

    def get(self, item, rng):
        example = self.dataset[item]
        cfg = self.cfg
        annotations = example["annotations"]
        message_lists = []
        img_w, img_h = example["image_size"]
        for anno in annotations:
            if not cfg.lvis and anno["source"] == "lvis":
                continue
            if (
                cfg.min_area is not None and
                (len(anno["annotations"]) != 0 and anno["min_area"] <= cfg.min_area)
            ):
                continue
            if cfg.use_lvis_synonyms and anno["lvis_category_id"] != -1:
                cat_id = self.category_names[anno["lvis_category_id"]]
                name = rng.choice(cat_id["synonyms"])
                name = name.split("_")
                if name[-1].startswith("("):
                    name = name[:-1]
                labels = [" ".join(name)]
            else:
                labels = anno["sentences"]
            for sentence in labels:
                bboxes = []
                segmentations = []
                for obj in anno["annotations"]:
                    x, y, w, h = obj["bbox"]
                    bboxes.append([x, y, x+w, y+h])
                    segmentations.append(obj["rle"])
                src = anno["source"]
                if self.cfg.style == "pixmo":
                    style = "pixmo_seg"
                elif self.cfg.style == "source":
                    if src in ["refclef", "grefcoco", "lvis"]:
                        style = anno["source"] + "_seg"
                    else:
                        style = "refcoco_seg"
                else:
                    raise NotImplementedError(self.cfg.style)
                message_lists.append(dict(
                    label=sentence,
                    polygon_image_size=(img_w, img_h),
                    bboxes=bboxes,
                    segmentations=segmentations,
                    style=style,
                ))

        assert len(message_lists) > 0
        if cfg.n_negatives:
            rate = cfg.n_negatives*len(message_lists)
            n_negatives = int(rate)
            n_negatives += rng.random() < (rate - n_negatives)
            candidates = [x["style"] for x in message_lists]
            styles = list(candidates)
            rng.shuffle(styles)
            p = self.category_p.copy()
            p[example["lvis_categories"]] = 0
            p_sum = p.sum()
            if n_negatives > 0 and p_sum > 0:
                negatives = rng.choice(len(self.category_names), p=p/p_sum, size=n_negatives)
            else:
                negatives = []
            for negative in negatives:
                if len(styles) == 0:
                    styles = list(candidates)
                    rng.shuffle(styles)
                cat_id = self.category_names[negative]
                label = rng.choice(cat_id["synonyms"]).replace("_", " ")
                style = styles.pop()
                msg = dict(
                    label=label, segmentations=[], points=[], style=style)
                if self.cfg.negative_weight:
                    msg["weight"] = self.cfg.negative_weight
                message_lists.append(msg)

        return dict(
            image=join(os.environ["MOLMO_DATA_DIR"], "images", example["image"]),
            message_list=message_lists,
        )


class CocoRefExpConfig(ListDatasetConfig):
    """RefCOCO-family eval sets, one example per (object, sentence) as in published results.
    For training use `CocoTrain`."""
    SPLITS: ClassVar = {
        "refclef": "unc",
        "refcoco": "unc",
        "refcoco+": "unc",
        "refcocog": "umd",
        "grefcoco": "unc",
    }
    dataset: str = "refcoco"

    def __post_init__(self):
        assert self.dataset in self.SPLITS, self.dataset

    def get_default_evaluator(self, n_to_log=None):
        return RefExpSegmentationEval()

    @property
    def name(self):
        return self.dataset

    def build_data(self, split: str):
        assert split != "train", "CocoRefExpConfig is eval-only, use CocoTrain"
        dataset = self.dataset
        src = join(DATA_HOME, "refcoco")
        with open(resource_path(join(src, f"{dataset}/instances.json")), "r") as f:
            instances = json.load(f)
        instance_annotations = {x["id"]: x for x in instances["annotations"]}
        images = {x["id"]: x for x in instances["images"]}
        if dataset == "grefcoco":
            with open(resource_path(join(src, f"{dataset}/grefs(unc).json")), "r") as f:
                refs = json.load(f)
        else:
            with open(resource_path(join(src, f"{dataset}/refs({self.SPLITS[dataset]}).p")), "rb") as f:
                refs = pickle.load(f)

        examples = []
        for ref in refs:
            if ref["split"] != split:
                continue
            img = images[ref["image_id"]]
            file_name = img["file_name"]
            if file_name.startswith("COCO"):
                image_path = join(DATA_HOME, "images/coco", file_name.split("_")[1], file_name)
            else:
                image_path = join(DATA_HOME, "images/saiapr_tc-12", file_name)
            ann_ids = ref["ann_id"] if isinstance(ref["ann_id"], list) else [ref["ann_id"]]
            # grefcoco no-target expressions have ann_id -1
            objs = [instance_annotations[i] for i in ann_ids if i != -1]
            bboxes = [[x, y, x+w, y+h] for x, y, w, h in (obj["bbox"] for obj in objs)]
            metadata = dict(
                ref_id=ref.get("ref_id"),
                ann_id=ref["ann_id"],
                image_id=ref["image_id"],
                category_id=ref.get("category_id"),
                file_name=file_name,
                gt_image_size=(img["width"], img["height"]),
                bboxes=bboxes,
                segmentations=[obj["segmentation"] for obj in objs],
            )
            for sent_ix, sent in enumerate(ref["sentences"]):
                examples.append(dict(
                    image=image_path,
                    label=sent["raw"],
                    metadata=dict(metadata, sentence_ix=sent_ix),
                ))
        assert len(examples) > 0
        return examples

    def format_example(self, example, rng, split) -> Dict[str, Any]:
        src = self.dataset if self.dataset in ["refclef", "grefcoco"] else "refcoco"
        metadata = example["metadata"]
        return dict(
            image=example["image"],
            message_list=[dict(
                label=example["label"],
                point_scale=metadata["gt_image_size"],
                polygon_image_size=metadata["gt_image_size"],
                bboxes=metadata["bboxes"],
                segmentations=metadata["segmentations"],
                style=src + "_seg",
            )],
            metadata=metadata,
        )


