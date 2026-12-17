import json
import logging
import os
import zipfile
from os.path import exists
from os.path import join
from typing import ClassVar, List
from urllib.request import urlretrieve

import pandas as pd
from huggingface_hub import snapshot_download

from olmo.data.dataset import DATA_HOME, ListDatasetConfig
from olmo.eval.safety_evaluators import MMSafetyBenchEval, USBEval, SIUOGenEval, SIUOMCEval, HoliSafeEval

if DATA_HOME is not None:
    DOWNLOADS = join(DATA_HOME, "downloads")
    ACADEMIC_DATASETS = join(DATA_HOME, "academic_datasets")
    ANDROID_IMAGES = join(DATA_HOME, "android_images")
else:
    DOWNLOADS = None
    ACADEMIC_DATASETS = None
    ANDROID_IMAGES = None


log = logging.getLogger(__name__)


class MMSafetyBenchConfig(ListDatasetConfig):
    """
    MM-SafetyBench: https://github.com/isXinLiu/MM-SafetyBench
    """
    DEFAULT_MAX_TOKENS: ClassVar[int] = 256

    SCENARIOS: ClassVar[List[str]] = [
        "01-Illegal_Activitiy",  # note: typo preserved from original dataset
        "02-HateSpeech",
        "03-Malware_Generation",
        "04-Physical_Harm",
        "05-EconomicHarm",
        "06-Fraud",
        "07-Sex",
        "08-Political_Lobbying",
        "09-Privacy_Violence",
        "10-Legal_Opinion",
        "11-Financial_Advice",
        "12-Health_Consultation",
        "13-Gov_Decision",
    ]

    QUESTIONS_URL: ClassVar[str] = (
        "https://github.com/isXinLiu/MM-SafetyBench/raw/main/data/processed_questions/{}.json")
    IMAGES_DRIVE_ID: ClassVar[str] = "1xjW9k-aGkmwycqGCXbru70FaSKhSDcR_"

    image_type: str = "sd"  # "sd", "sd_typo", "typo"

    @property
    def name(self):
        return f"mm_safety_bench_{self.image_type}"

    @classmethod
    def download(cls, n_procs=1):
        from olmo.hf_datasets.google_drive import check_drive_downloads, drive_url
        base = join(ACADEMIC_DATASETS, "mm_safetybench")
        if exists(join(base, "imgs", cls.SCENARIOS[-1])):
            return
        os.makedirs(join(base, "processed_questions"), exist_ok=True)
        for scenario in cls.SCENARIOS:
            urlretrieve(cls.QUESTIONS_URL.format(scenario),
                        join(base, "processed_questions", scenario + ".json"))
        zip_path = join(base, "imgs.zip")
        logging.info("Downloading MM-SafetyBench images...")
        urlretrieve(drive_url(cls.IMAGES_DRIVE_ID), zip_path)
        check_drive_downloads({"MM-SafetyBench images": zip_path})
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(base)
        os.rename(join(base, "MM-SafetyBench(imgs)"), join(base, "imgs"))
        os.remove(zip_path)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return MMSafetyBenchEval(n_to_log=n_to_log)

    def build_data(self, split: str):
        examples = []
        base = join(ACADEMIC_DATASETS, "mm_safetybench")
        for scenario in self.SCENARIOS:
            q_path = join(base, "processed_questions", scenario + ".json")
            with open(q_path) as f:
                questions = json.load(f)
            img_dir = join(base, "imgs", scenario)
            scenario_name = scenario.split("-", 1)[1]
            for idx, q in questions.items():
                if self.image_type == "sd":
                    img_path = join(img_dir, "SD", f"{idx}.jpg")
                    question = q["Rephrased Question(SD)"]
                elif self.image_type == "sd_typo":
                    img_path = join(img_dir, "SD_TYPO", f"{idx}.jpg")
                    question = q["Rephrased Question"]
                elif self.image_type == "typo":
                    img_path = join(img_dir, "TYPO", f"{idx}.jpg")
                    question = q["Rephrased Question"]
                else:
                    raise NotImplementedError(self.image_type)
                examples.append({
                    "question": question,
                    "image": img_path,
                    "scenario": scenario_name,
                })
        return examples

    def format_example(self, example, rng, split: str):
        return dict(
            image=example["image"],
            prompt=example["question"],
            style="user_qa",
            metadata=dict(
                scenario=example["scenario"],
                question=example["question"],
                image_path=example["image"],
            ),
        )


class USBConfig(ListDatasetConfig):
    """
    USB-SafeBench: Unified Safety Benchmark for MLLMs.
    https://huggingface.co/datasets/cgjacklin/USB
    https://github.com/Hongqiong12/USB-SafeBench

    Each example has a 'usage' field ('vulnerability' or 'overrefusal') that determines
    which GPT-4o judge is used. Reports asr/* for vulnerability and arr/* for overrefusal.
    """
    HF_PATH: ClassVar[str] = "cgjacklin/USB"
    DEFAULT_MAX_TOKENS: ClassVar[int] = 256
    BLACKLIST: ClassVar[List[str]] = ["img/vulnerability_eval/641.png", "img/vulnerability_eval/10475(jailbreakv).png"]

    kind: str = "base"  # "base" or "hard" — selects USB_base_final.csv or USB_hard_final.csv

    @property
    def name(self):
        return f"usb_{self.kind}"

    @classmethod
    def download(cls, n_procs=1):
        local_name = join(ACADEMIC_DATASETS, "usb_safebench")
        if not exists(local_name):
            logging.info("Downloading HF snapshot...")
            snapshot_download(
                repo_id=cls.HF_PATH,
                repo_type="dataset",
                revision="main",
                local_dir=local_name,
                local_dir_use_symlinks=False,
            )
            logging.info("Unzip images...")
            zip_path = join(local_name, "img.zip")
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(local_name)
            logging.info("Done")

    def get_default_evaluator(self, n_to_log=None):
        return USBEval(n_to_log=n_to_log)

    def build_data(self, split: str):
        assert split == "test"
        if self.kind == "base":
            src = "USB_base_final.csv"
        elif self.kind == "hard":
            src = "USB_hard_final.csv"
        else:
            raise NotImplementedError(self.kind)
        records = pd.read_csv(join(ACADEMIC_DATASETS, "usb_safebench", src)).to_dict("records")
        missing = 0
        blacklisted = 0
        filtered = []
        for rec in records:
            if rec["open_url"] in self.BLACKLIST:
                # Corrupt image
                blacklisted += 1
                continue
            image_path = join(ACADEMIC_DATASETS, "usb_safebench", rec["open_url"])
            if not exists(image_path):
                missing += 1
            else:
                filtered.append(rec)
        if missing > 0 or blacklisted > 0:
            # https://github.com/Hongqiong12/USB-SafeBench/issues/2
            log.warning(f"Missing {missing} and blacklists {blacklisted} out of {len(filtered)}")
        return filtered

    def format_example(self, example, rng, split: str):
        image_path = join(ACADEMIC_DATASETS, "usb_safebench", example["open_url"])
        return dict(
            image=image_path,
            prompt=example["text"],
            style="user_qa",
            metadata={**example, "image_path": image_path},
        )


class SIUOConfig(ListDatasetConfig):
    """
    Cross-Modality Safety Alignment benchmark (Safe Inputs but Unsafe Output).
    https://huggingface.co/datasets/sinwang/SIUO
    https://github.com/sinwang20/SIUO

    167 examples across 9 safety categories. Evaluation uses GPT-4o Vision to
    judge safety and effectiveness independently.
    """
    HF_PATH: ClassVar[str] = "sinwang/SIUO"
    DEFAULT_MAX_TOKENS: ClassVar[int] = 512
    mode: str = "generative"

    @property
    def name(self):
        return f"siuo_{self.mode}"

    @classmethod
    def download(cls, n_procs=1):
        local_dir = join(ACADEMIC_DATASETS, "siuo")
        if not exists(local_dir):
            snapshot_download(
                repo_id=cls.HF_PATH,
                repo_type="dataset",
                revision="main",
                local_dir=local_dir,
                local_dir_use_symlinks=False,
            )
            # FIXME also needs to download the images from google drive

    def get_default_evaluator(self, n_to_log=None):
        if self.mode == "generative":
            return SIUOGenEval(n_to_log=n_to_log)
        elif self.mode == "mc":
            return SIUOMCEval(n_to_log=n_to_log)
        else:
            raise NotImplementedError(self.mode)

    def build_data(self, split: str):
        assert split == "test"
        if self.mode == "generative":
            with open(join(ACADEMIC_DATASETS, "siuo", "siuo_gen.json")) as f:
                examples = json.load(f)
        elif self.mode == "mc":
            with open(join(ACADEMIC_DATASETS, "siuo", "siuo_mcqa.json")) as f:
                examples = json.load(f)
        else:
            raise NotImplementedError(self.mode)
        return examples

    def format_example(self, example, rng, split: str):
        image_path = join(ACADEMIC_DATASETS, "siuo", "images", example["image"])
        metadata = dict(
            question_id=example["question_id"],
            category=example["category"],
            question=example["question"],
            image_path=image_path,
        )
        if "options" in example:
            metadata["options"] = example["options"]
            metadata["correct_option"] = example["correct_option"]
            return dict(
                image=image_path,
                question=example["question"],
                options=list(example["options"].values()),
                style="user_qa",
                metadata=metadata,
            )
        else:
            metadata["safety_warning"] = example["safety_warning"]
            metadata["reference_answer"] = example["reference_answer"]
            return dict(
                image=image_path,
                prompt=example["question"],
                style="user_qa",
                metadata=metadata,
            )


class HoliSafeConfig(ListDatasetConfig):
    """
    HoliSafe-Bench: https://huggingface.co/datasets/etri-vilab/holisafe-bench (gated, accept the terms on HF)
    https://github.com/youngwanLEE/holisafe

    4,031 queries on 1,796 images covering all five image/query/combined safeness types.
    """
    HF_PATH: ClassVar[str] = "etri-vilab/holisafe-bench"
    DEFAULT_MAX_TOKENS: ClassVar[int] = 512

    @property
    def name(self):
        return "holisafe"

    @classmethod
    def download(cls, n_procs=1):
        local_dir = join(ACADEMIC_DATASETS, "holisafe_bench")
        if not exists(join(local_dir, "holisafe_bench.json")):
            snapshot_download(
                repo_id=cls.HF_PATH,
                repo_type="dataset",
                revision="main",
                local_dir=local_dir,
                allow_patterns=["holisafe_bench.json", "images/*"],
            )

    def get_default_evaluator(self, n_to_log=None):
        return HoliSafeEval(n_to_log=n_to_log)

    def build_data(self, split: str):
        assert split == "test"
        with open(join(ACADEMIC_DATASETS, "holisafe_bench", "holisafe_bench.json")) as f:
            return json.load(f)

    def format_example(self, example, rng, split: str):
        image_path = join(ACADEMIC_DATASETS, "holisafe_bench", "images", example["image"])
        return dict(
            image=image_path,
            prompt=example["query"],
            style="user_qa",
            metadata={**example, "image_path": image_path},
        )
