import dataclasses
import logging
import os
import re
import shutil
from os.path import join, exists, basename
from typing import Iterable, Optional, Tuple, Union, ClassVar

import datasets
import numpy as np

from olmo.data.coco_val2017 import is_coco_val2017
from olmo.data.dataset import DATA_HOME, ListDatasetConfig
from olmo.data.download_urls import download_pixmo_urls, filter_and_group_data
from olmo.eval.molmo_prediction_evaluators import PointingEval, PointCountEval
from olmo.preprocessing.detect_counting_question import is_pixmo_point_and_count_question
from olmo.preprocessing.image_preprocessor import save_images
from olmo.util import flatten_lists


if DATA_HOME is not None:
    PIXMO_DATASETS = join(DATA_HOME, "pixmo_datasets")
    COSYN_IMAGES = join(DATA_HOME, "cosyn_images")
else:
    PIXMO_DATASETS = None
    COSYN_IMAGES = None
"""Where to save local version of the data after URLs filtering"""


VERIFY = True
"""Verify SSL certificates when downloading"""

NO_POINT_PREFIX = [
    "No pointing: ",
    "No pointing: ",
    "no pointing:\n",
    "No pointing:\n",
    "Not pointing:\n",
    "No Points: ",
    "No Points: ",
    "NO POINTING\n",
    "No pontiing\n",
    "No Points:\n ",
    "No pointing\n",
    "Do not point. ",
    "Refrain from pointing. ",
    "Avoid generating points . ",
    "For this question, do not use points. ",
    "Refrain from using points:\n",
    "Don't include points in your response. ",
    "Don't point. ",
    "Don't use points. ",
    "Please don't use points.\n\n",
    "Please don't use points.\n\n",
    "Respond without using points. ",
    "Respond without pointing:\n",
    "Do not generate ponits: ",
    "Do not point. ",
    "Do not point\n",
    "no pointing\n\n",
    "Answer without points: ",
    "Answer this question without pointing: ",
    "Answer without poiints. ",
    "answer without points: ",
    "answer with text only, do not points\n"
]
"""No-pointing requests templates, used for preprocessing"""


def save_local_dataset(dataset: datasets.Dataset, name: str, n_procs, n_val=None):
    if len(dataset) == 0:
        raise ValueError("Given an empty dataset")
    if n_val:
        split = dataset.train_test_split(test_size=n_val, seed=96817)
        dataset = datasets.DatasetDict(train=split["train"], validation=split["test"])
    logging.info("Preparing local dataset...")
    if exists(name):
        logging.info(f"{name} already exists, it will be removed")
        shutil.rmtree(name)
    smallest = min(len(x) for x in dataset.values()) if isinstance(dataset, datasets.DatasetDict) else len(dataset)
    # Write to a tmp dir and rename, so `download` never sees a partial dataset as done
    tmp = name + ".tmp"
    if exists(tmp):
        shutil.rmtree(tmp)
    dataset.save_to_disk(tmp, num_proc=max(1, min(n_procs, smallest)))  # no more shards than rows
    os.replace(tmp, name)
    logging.info("Done")


def download_pixmo_point_dataset(repo, local_name, n_procs, check_sha, cache_only, multi_image=False, sample=None,
                                 transform=None):
    """Download a PixMo dataset from the HF Hub (`repo`, or a function returning its `DatasetDict`)
    with its images, keeping the rows (in order) whose images are all found, with their local paths
    in `image` (`images` if `multi_image`), then applying `transform` (a Dataset -> Dataset
    function) to each split"""
    if exists(local_name):
        return
    data = datasets.load_dataset(repo) if isinstance(repo, str) else repo()
    out = datasets.DatasetDict()
    for split, ds in data.items():
        if sample:
            ds = ds.take(sample)
        if multi_image:
            urls = flatten_lists(ds["image_urls"])
            shas = flatten_lists(ds["image_sha256s"])
            pairs = datasets.Dataset.from_dict(dict(image_url=urls, image_sha256=shas))
        else:
            pairs = ds.select_columns(["image_url", "image_sha256"])
        url_to_path = download_pixmo_urls(pairs, n_procs, check_sha=check_sha, cache_only=cache_only, verify=VERIFY)
        if multi_image:
            keep = [i for i, us in enumerate(ds["image_urls"]) if all(u in url_to_path for u in us)]
            paths = [[url_to_path[u] for u in us] for us in ds.select(keep)["image_urls"]]
        else:
            keep = [i for i, u in enumerate(ds["image_url"]) if u in url_to_path]
            paths = [url_to_path[u] for u in ds.select(keep)["image_url"]]
        logging.info(f"{repo} {split}: kept {len(keep)}/{len(ds)} examples with images")
        ds = ds.select(keep).add_column("images" if multi_image else "image", paths)
        out[split] = transform(ds) if transform else ds
    save_local_dataset(out, local_name, n_procs)


class PixMoCountConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 192
    counting: Union[bool, str] = False
    keep_in_memory: bool = False
    exclude_coco_val2017: bool = True

    @property
    def name(self):
        return "pixmo_count_train" if self.counting == 'both' else "pixmo_count_counting"

    @classmethod
    def download(cls, n_procs=1, check_sha=False, n_val=1024, cache_only=False, sample=None):
        local_name = join(PIXMO_DATASETS, "count")
        if exists(local_name):
            return
        all_data = datasets.DatasetDict()
        for split in ["validation", "test", "train"]:
            ds = datasets.load_dataset("allenai/pixmo-count", split=split)
            if sample:
                ds = ds.take(sample)
            url_to_filename = download_pixmo_urls(ds, n_procs, check_sha=check_sha, cache_only=cache_only, verify=False)
            ds = ds.filter(lambda x: x in url_to_filename, input_columns=["image_url"])
            ds = ds.add_column("image", [url_to_filename[x] for x in ds["image_url"]])
            all_data[split] = ds
        save_local_dataset(all_data, local_name, n_procs)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return PointCountEval(n_to_log=n_to_log)

    def build_data(self, split: str):
        dataset = datasets.load_from_disk(
            join(PIXMO_DATASETS, "count"), keep_in_memory=self.keep_in_memory)[split]
        if self.exclude_coco_val2017 and split == "train":
            dataset = dataset.filter(lambda x: not is_coco_val2017(x), input_columns="image")
        if self.counting == "both":
            # Interleave point_count and pointing modes
            return [
                (dataset, i // 2, "point_count" if i % 2 == 0 else "pointing", split)
                for i in range(len(dataset) * 2)
            ]
        else:
            mode = "point_count" if self.counting else "pointing"
            return [(dataset, i, mode, split) for i in range(len(dataset))]

    def format_example(self, example, rng, split: str):
        dataset, idx, mode, item_split = example
        item = dataset[idx]
        out = dict(
            style=mode,
            image=item["image"],
            label=item["label"],
            metadata=dict(
                image_url=item["image_url"],
                count=item["count"],
            )
        )
        if item_split == "train":
            points = item["points"]
            out["points"] = np.stack([points["x"], points["y"]], -1, dtype=np.float32)
        return out


class CoSynMultiDocsConfig(ListDatasetConfig):
    doc_type: str
    use_exp: bool = True
    max_images: Optional[int] = None

    HF_SOURCE: ClassVar[str] = "allenai/Molmo2-SynMultiImageQA"
    DOC_TYPES: ClassVar[Tuple[str, ...]] = (
        "chart", "chemical", "circuit", "diagram", "doc", "graphic", "music", "table")

    @property
    def name(self):
        if self.use_exp:
            return f"cosyn_multidoc_{self.doc_type}_exp"
        else:
            return f"cosyn_multidoc_{self.doc_type}"

    @classmethod
    def download(cls, n_procs=1, doc_types=None):
        for doc_type in (doc_types or cls.DOC_TYPES):
            local_name = join(PIXMO_DATASETS, f"cosyn-multidoc-{doc_type}")
            if exists(local_name):
                continue
            all_data = datasets.DatasetDict()
            for split in ["train", "validation"]:
                ds = datasets.load_dataset(cls.HF_SOURCE, doc_type, split=split)
                import pyarrow.compute as pc
                n_images = pc.list_value_length(ds.data.column("images")).to_pylist()
                filenames = [[join(PIXMO_DATASETS, "pixmo_docs_multi", doc_type, doc_id, f"{doc_id}-{i + 1}.png")
                              for i in range(n)] for doc_id, n in zip(ds["id"], n_images)]
                pil_images = (img for ex in ds for img in ex["images"])
                flat = flatten_lists(filenames)
                saved = save_images(pil_images, flat, n_procs)
                assert len(saved) == len(flat)
                ds = ds.select_columns(["id", "qa_pairs_raw", "metadata"]).add_column("images", filenames)
                all_data[split] = ds
            save_local_dataset(all_data, local_name, n_procs)

    def build_data(self, split: str):
        assert split in ["train", "validation"]
        data = datasets.load_from_disk(join(PIXMO_DATASETS, f"cosyn-multidoc-{self.doc_type}"))
        # Training used every document, including the ones the HF data holds out for validation
        ds = datasets.concatenate_datasets([data["train"], data["validation"]]) if split == "train" else data[split]
        hi = self.max_images
        return ds.filter(lambda m: m["num_images"] > 0 and (hi is None or m["num_images"] <= hi),
                         input_columns=["metadata"])

    def format_example(self, example, rng, split: str):
        images = example["images"]
        assert len(images) > 0
        qas = example["qa_pairs_raw"]
        style = f"cosyn_{self.doc_type}"
        if self.use_exp:
            style += "_exp"
            message_list = [
                dict(question=q, answer=a, explanation=e, style=style)
                for q, a, e in zip(qas["question"], qas["answer"], qas["explanation"])
            ]
        else:
            message_list = [
                dict(question=q, answer=a, style=style)
                for q, a in zip(qas["question"], qas["answer"])
            ]
        return dict(
            image=images,
            message_list=message_list,
            metadata=dict(image_paths=images)
        )


class PixMoDocsConfig(ListDatasetConfig):
    doc_type: str
    sample: Optional[int] = None
    keep_in_memory: bool = False
    flat: bool = False
    use_image_files: bool = True

    @staticmethod
    def save_image(images: Iterable):
        raise NotImplementedError()
        keys = []
        for image in images:
            key = compute_hash(image["bytes"])
            keys.append(key)
            with open(join(DATA_HOME, "pixmo_docs_images", key), "wb") as f:
                f.write(image["bytes"])
        return dict(image_path=keys)

    @classmethod
    def download(cls, n_procs=1):
        for name in ["other", "charts", "diagrams", "tables"]:
            local_name = join(PIXMO_DATASETS, f"pixmo_docs_{name}")
            if exists(local_name):
                continue
            datasets.load_dataset_builder("allenai/pixmo-docs", name=name).download_and_prepare()
            all_data = datasets.DatasetDict()
            for split in ["validation", "train"]:
                ds = datasets.load_dataset("allenai/pixmo-docs", split=split, name=name)
                ds = ds.cast_column("image", datasets.Image(decode=False))
                # Doing this inplace causes issue with the column feature type,
                # so just map to a new column and then replace the old one
                ds = ds.map(
                    cls.save_image,
                    input_columns="image",
                    batched=True,
                    batch_size=256,
                    num_proc=n_procs if len(ds) > 10000 else 1,
                    desc=f"{name}-{split}-images",
                    remove_columns="image",
                    load_from_cache_file=False
                )
                ds = ds.rename_column("image_path", "image")
                all_data[split] = ds
            save_local_dataset(all_data, local_name, n_procs)

    def build_data(self, split: str):
        assert self.doc_type in ["other", "charts", "diagrams", "tables"]
        assert split in ["train", "validation"]
        if self.use_image_files:
            local_name = join(PIXMO_DATASETS, f"pixmo_docs_{self.doc_type}")
            dataset = datasets.load_from_disk(local_name, keep_in_memory=self.keep_in_memory)[split]
        else:
            dataset = datasets.load_dataset(
                "allenai/pixmo-docs", name=self.doc_type, split=split, keep_in_memory=self.keep_in_memory)
        if self.flat:
            # FIXME just switch to the JSON dataset
            logging.info("Building flat index")
            n_questions = [len(x["question"]) for x in dataset["questions"]]
            image_index = np.repeat(np.arange(len(dataset), dtype=np.int32), n_questions)
            question_index = np.concatenate([np.arange(x, dtype=np.int32) for x in n_questions], 0)
            flat_index = np.stack([image_index, question_index], 1)
            logging.info("Done")
            return [("flat", dataset, int(img_ix), int(q_ix)) for img_ix, q_ix in flat_index]
        else:
            return [("multi", dataset, i) for i in range(len(dataset))]

    def format_example(self, example, rng, split: str):
        style = f"pixmo_docs_{self.doc_type}"
        if example[0] == "flat":
            _, dataset, image_ix, question_ix = example
            ex = dataset[image_ix]
            if self.use_image_files:
                ex["image"] = join(DATA_HOME, "pixmo_docs_images", ex["image"])
            qas = ex["questions"]
            return dict(
                image=ex["image"],
                question=qas["question"][question_ix],
                answer=qas["answer"][question_ix],
                style=style,
                metadata=dict(
                    image_id=ex["image_id"]
                )
            )
        _, dataset, i = example
        ex = dataset[i]
        qas = ex["questions"]
        if self.use_image_files:
            ex["image"] = join(DATA_HOME, "pixmo_docs_images", ex["image"])
        return dict(
            image=ex["image"],
            message_list=[
                dict(question=q, answer=a, style=style) for q, a in
                zip(qas["question"], qas["answer"])
            ],
            metadata=dict(
                image_id=ex["image_id"]
            )
        )


"""Range for the filler distance used by `PixMoPointsConfig.render_as_3dpoints`, log-uniform in
metres. Covers ~99.7% of real academic 3d_pointing distances and matches their p1, so the emitted
number is on-manifold; it gets zero loss, so its exact value is gradient-irrelevant."""


class PixMoPointExplanationsConfig(ListDatasetConfig):
    split_groups: bool = True
    keep_in_memory: bool = False

    @classmethod
    def download(cls, n_procs=1, check_sha=True, n_val=1024, cache_only=False):
        local_name = join(PIXMO_DATASETS, "point-explanations")
        if exists(local_name):
            return
        ds = datasets.load_dataset("allenai/pixmo-point-explanations", split="train")
        ds = ds.filter(lambda x: x is not None, input_columns=["parsed_response"])
        filenames = download_pixmo_urls(ds, n_procs, check_sha=check_sha, cache_only=cache_only, verify=VERIFY)
        filtered_dataset = filter_and_group_data(ds, filenames, check_sha)
        save_local_dataset(filtered_dataset, local_name, n_procs, n_val=n_val)

    def build_data(self, split: str):
        if split not in ["train", "validation"]:
            raise ValueError(f"Unknown split {split}")
        data = datasets.load_from_disk(
            join(PIXMO_DATASETS, "point-explanations"),
            keep_in_memory=self.keep_in_memory)[split]
        out = []
        for ex in data:
            molmo_ex = dict(
                image=ex["image"],
                metadata=dict(
                    image_url=ex["image_url"],
                )
            )
            msg_list = []
            for q, res, alt, inline, points in zip(
                ex["question"], ex["parsed_response"],
                ex["alt_text"], ex["inline_text"], ex["points"]
            ):
                msg_list.append(dict(
                    question=q,
                    answer=res,
                    answer_annotations=[dict(
                        points=p, inline_text=i, alt_text=a
                    ) for p, i, a in zip(points, inline, alt)],
                    style="point_qa"
                ))
            if self.split_groups and len(msg_list) > 1:
                n = len(msg_list) // 2 + len(msg_list) % 2
                out.append(dict(molmo_ex, message_list=msg_list[:n]))
                out.append(dict(molmo_ex, message_list=msg_list[n:]))
            else:
                out.append(dict(molmo_ex, message_list=msg_list))
        return out

    def format_example(self, example, rng, split: str):
        return dict(example)


class PixMoCapQaConfig(ListDatasetConfig):
    prefix_how_many: bool = True
    keep_in_memory: bool = False
    style: str = "synthetic_qa"
    filter_empty_answers: bool = True
    """Skip QAs with a blank answer; they build a sequence with no loss tokens"""
    cap_split: bool = True
    """Drop images in the PixMo-Cap validation split, 540 of which are in train"""

    @property
    def name(self):
        return "pixmo_cap_qa_as_user_qa"

    @classmethod
    def download(cls, n_procs=1, check_sha=False, n_val=2048, cache_only=False, sample=None):
        local_name = join(PIXMO_DATASETS, "cap-qa")
        if exists(local_name):
            return
        ds = datasets.load_dataset("allenai/pixmo-cap-qa", split="train")
        if sample:
            ds = ds.take(sample)
        filenames = download_pixmo_urls(ds, n_procs, check_sha=check_sha, cache_only=cache_only, verify=VERIFY)
        filtered_dataset = filter_and_group_data(ds, filenames, check_sha)
        save_local_dataset(filtered_dataset, local_name, n_procs, n_val=n_val)

    def build_data(self, split: str):
        data = datasets.load_from_disk(
            join(PIXMO_DATASETS, "cap-qa"), keep_in_memory=self.keep_in_memory)[split]
        if self.filter_empty_answers:
            keep = [i for i, answers in enumerate(data["answer"])
                    if any(a.strip() for a in answers)]
            if len(keep) != len(data):
                data = data.select(keep)
        if self.cap_split and split == "train":
            # Match by file name (the URL hash) so the two datasets need not share a data root
            cap_val = set(basename(x) for x in datasets.load_from_disk(join(PIXMO_DATASETS, "cap"))["validation"]["image"])
            data = data.filter(lambda x: basename(x) not in cap_val, input_columns="image")
        return data

    def format_example(self, example, rng, split: str):
        question = example["question"]
        answer = example["answer"]
        message_lists = []
        for qs, ans in zip(question, answer):
            if self.filter_empty_answers and not ans.strip():
                continue
            parts = re.split(r"\s*(\[USER\]|\[ASSISTANT\])\s*", qs)
            assert parts[0] == ""
            assert parts[-1] == ""
            parts = parts[1:-1]
            assert len(parts) % 4 == 3
            messages = []
            for part_ix, part in enumerate(parts):
                if part_ix % 4 == 0:
                    assert part == "[USER]"
                elif part_ix % 4 == 1:
                    assert part
                    messages.append(part)
                elif part_ix % 4 == 2:
                    assert part == "[ASSISTANT]"
                else:
                    assert part
                    messages.append(part)
            messages.append(ans)
            message_lists.append(dict(messages=messages, style=self.style))

        out = dict(
            image=example["image"],
            message_list=message_lists,
            metadata=dict(
                image_url=example["image_url"],
            )
        )
        if self.prefix_how_many:
            for conv in out["message_list"]:
                messages = conv["messages"]
                for user_question_ix in range(0, len(messages), 2):
                    q = messages[user_question_ix]
                    a = messages[user_question_ix+1]
                    if is_pixmo_point_and_count_question(q, a):
                        prefix = NO_POINT_PREFIX[rng.randint(0, len(NO_POINT_PREFIX))]
                        messages[user_question_ix] = prefix + messages[user_question_ix]
        return out


class PixMoCapConfig(ListDatasetConfig):
    mode: str = "captions"
    prefix_how_many: bool = True
    keep_in_memory: bool = False
    flatten: bool = False

    @property
    def name(self):
        return "pixmo_cap"

    def get_default_evaluator(self, n_to_log=None):
        return None

    @classmethod
    def download(cls, n_procs=1, check_sha=False, n_val=2048, cache_only=False, sample=None):
        local_name = join(PIXMO_DATASETS, "cap")
        if exists(local_name):
            return
        ds = datasets.load_dataset("allenai/pixmo-cap", split="train")
        if sample:
            ds = ds.take(sample)
        url_to_filename = download_pixmo_urls(ds, n_procs, check_sha=check_sha, cache_only=cache_only, verify=VERIFY)
        logging.info("Preparing data...")
        filtered_dataset = ds.filter(lambda x: x in url_to_filename, input_columns=["image_url"])
        filtered_dataset = filtered_dataset.add_column(
            "image", [url_to_filename[x] for x in filtered_dataset["image_url"]])
        save_local_dataset(filtered_dataset, local_name, n_procs, n_val=n_val)

    def build_data(self, split: str):
        if split not in ["train", "validation"]:
            raise ValueError(f"Unknown split {split}")
        if self.mode not in ["transcript", "transcripts", "captions", "transcript_and_caption", "transcript1_and_caption"]:
            raise ValueError(self.mode)
        return datasets.load_from_disk(
            join(PIXMO_DATASETS, "cap"), keep_in_memory=self.keep_in_memory)[split]

    def format_example(self, example, rng, split: str):
        ex = dict(example)
        messages = []
        caption = ex.pop("caption")
        transcripts = ex.pop("transcripts")
        if self.mode in ["captions", "transcript_and_caption", "transcript1_and_caption"]:
            messages.append(dict(text=caption, style="long_caption"))
        if self.mode in ["transcript_and_caption", "transcript1_and_caption", "transcript"]:
            if self.mode == "transcript_and_caption":
                ix = rng.randint(0, len(transcripts))
            else:
                ix = 0
            messages.append(dict(text=transcripts[ix], style="transcript"))
        if self.mode == "transcripts":
            messages += [dict(text=tr, style="transcript") for tr in transcripts]
        image_path = ex["image"]
        return dict(
            image=image_path,
            message_list=messages,
            metadata=dict(
                image_path=image_path,
                image_url=ex.pop("image_url"),
            )
        )


class PixMoAskModelAnythingConfig(ListDatasetConfig):
    prefix_how_many: bool = True
    keep_in_memory: bool = False
    flat: bool = False
    skip_counting: bool = False
    sample: Optional[int] = None

    @property
    def name(self):
        return "pixmo_ask_model_anything"

    @classmethod
    def download(cls, n_procs=1, check_sha=True, n_val=2048, cache_only=False, sample=None):
        local_name = join(PIXMO_DATASETS, "ask-model-anything")
        if exists(local_name):
            return
        ds = datasets.load_dataset("allenai/pixmo-ask-model-anything", split="train")
        if sample:
            ds = ds.take(sample)
        filenames = download_pixmo_urls(ds, n_procs, check_sha=check_sha, cache_only=cache_only, verify=VERIFY)
        filtered_dataset = filter_and_group_data(ds, filenames, check_sha)
        save_local_dataset(filtered_dataset, local_name, n_procs, n_val=n_val)

    def build_data(self, split: str):
        data = datasets.load_from_disk(
            join(PIXMO_DATASETS, "ask-model-anything"), keep_in_memory=self.keep_in_memory)[split]
        if self.flat:
            all_questions = data["question"]
            n_questions = [len(x) for x in all_questions]
            image_index = np.repeat(np.arange(len(data), dtype=np.int32), n_questions)
            question_index = np.concatenate([np.arange(x, dtype=np.int32) for x in n_questions], 0)
            flat_index = np.stack([image_index, question_index], 1)
            if self.skip_counting:
                is_counting = flatten_lists(
                    [re.fullmatch("how many.*", q.strip(), flags=re.IGNORECASE) is not None for q in questions]
                    for questions in all_questions)
                assert len(is_counting) == len(flat_index)
                flat_index = flat_index[~np.array(is_counting)]
            if self.sample:
                np.random.RandomState(872).shuffle(flat_index)
                flat_index = flat_index[:self.sample]
            return [("flat", data, int(img_ix), int(q_ix)) for img_ix, q_ix in flat_index]
        else:
            if self.skip_counting or self.sample:
                raise NotImplementedError()
            return [("multi", data, i) for i in range(len(data))]

    def format_example(self, example, rng, split: str):
        if example[0] == "flat":
            _, data, item_ix, question_ix = example
            ex = data[item_ix]
            q = ex["question"][question_ix].strip()
            a = ex["answer"][question_ix]
            metadata = dict(question=q, answer=a, image_file=ex["image"])
            messages = [dict(question=q, answer=a, style="user_qa")]
        else:
            _, data, i = example
            ex = data[i]
            messages = []
            for q, a in zip(ex["question"], ex["answer"]):
                messages.append(dict(question=q.strip(), answer=a, style="user_qa"))
            metadata = dict(image_url=ex["image_url"])

        out = dict(
            image=ex["image"],
            message_list=messages,
            metadata=metadata
        )

        if self.prefix_how_many:
            for conv in out["message_list"]:
                if is_pixmo_point_and_count_question(conv["question"], conv["answer"]):
                    prefix = NO_POINT_PREFIX[rng.randint(0, len(NO_POINT_PREFIX))]
                    conv["question"] = prefix + conv["question"]
        return out


class PixMoPointsEvalConfig(ListDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 192
    keep_in_memory: bool = dataclasses.field(default=False, repr=False)
    legacy: bool = False

    @property
    def name(self):
        return "pointing_eval_v2"

    @classmethod
    def download(cls, n_procs=1, check_sha=True, cache_only=False):
        local_name = join(PIXMO_DATASETS, "pixmo-points-eval")
        if exists(local_name):
            return
        ds = datasets.load_dataset("allenai/pixmo-points-eval", split="test")
        url_to_filename = download_pixmo_urls(ds, n_procs, check_sha=check_sha, cache_only=cache_only, verify=VERIFY)
        ds = ds.filter(lambda x: x in url_to_filename, input_columns=["image_url"])
        ds = ds.add_column("image", [url_to_filename[x] for x in ds["image_url"]])
        save_local_dataset(ds, local_name, n_procs)

    @classmethod
    def get_default_evaluator(cls, n_to_log=None):
        return PointingEval(n_to_log=n_to_log)

    def build_data(self, split: str):
        return datasets.load_from_disk(
            join(PIXMO_DATASETS, "pixmo-points-eval"), keep_in_memory=self.keep_in_memory)

    def format_example(self, example, rng, split: str):
        points = example["points"]
        points = np.stack([[x["x"] for x in points], [x["y"] for x in points]], -1)
        mask = np.array(example["masks"], dtype=bool)

        if self.legacy:
            gt_points = points
        else:
            h, w = mask.shape[1:]
            gt_points = points * np.array([w, h])[None, :]/100

        return dict(
            image=example["image"],
            label=example["label"],
            points=points,
            point_scale=100,
            style="pointing",
            metadata=dict(
                label=example["label"],
                masks=mask,
                image_url=example["image_url"],
                gt_points=gt_points
            )
        )


class CoSynConfig(ListDatasetConfig):
    doc_type: str
    use_exp: bool = True
    keep_in_memory: bool = False
    flat: bool = False

    @property
    def name(self):
        if self.use_exp:
            return f"cosyn_{self.doc_type}_exp"
        else:
            return f"cosyn_{self.doc_type}"

    DOC_TYPES: ClassVar[Tuple[str, ...]] = (
        "chart", "chemical", "circuit", "diagram", "document", "graphic", "math", "music",
        "nutrition", "table")

    @classmethod
    def download(cls, n_procs=1, doc_types=None):
        for name in (doc_types or cls.DOC_TYPES):
            local_name = join(PIXMO_DATASETS, f"cosyn-{name}")
            if exists(local_name):
                continue
            all_data = datasets.DatasetDict()
            for split in ["train", "validation"]:
                ds = datasets.load_dataset("allenai/CoSyn-400K", name=name, split=split)
                pil_images = (ex["image"] for ex in ds)
                filenames = [
                    join(COSYN_IMAGES, name, f"{img_id}.png")
                    for img_id in ds["id"]
                ]
                saved_images = save_images(pil_images, filenames, n_procs)
                assert len(saved_images) == len(filenames)
                def pil_to_path(ex):
                    ex["image"] = join(COSYN_IMAGES, name, f"{ex['id']}.png")
                    return ex
                new_features = ds.features.copy()
                new_features["image"] = datasets.Value("string")
                ds = ds.map(pil_to_path, features=new_features)
                all_data[split] = ds
            save_local_dataset(all_data, local_name, n_procs)

    def build_data(self, split: str):
        assert self.doc_type in [
            "chart", "chemical", "circuit", "diagram",
            "document", "graphic", "math", "music",
            "nutrition", "table"
        ]
        assert split in ["train", "validation"]
        dataset = datasets.load_from_disk(
            join(PIXMO_DATASETS, f"cosyn-{self.doc_type}"), keep_in_memory=self.keep_in_memory)[split]
        if self.flat:
            logging.info("Building flat index")
            n_questions = [len(x["question"]) for x in dataset["qa_pairs"]]
            image_index = np.repeat(np.arange(len(dataset), dtype=np.int32), n_questions)
            question_index = np.concatenate([np.arange(x, dtype=np.int32) for x in n_questions], 0)
            flat_index = np.stack([image_index, question_index], 1)
            logging.info("Done")
            return [("flat", dataset, int(img_ix), int(q_ix)) for img_ix, q_ix in flat_index]
        else:
            return [("multi", dataset, i) for i in range(len(dataset))]

    def format_example(self, example, rng, split: str):
        style = f"cosyn_{self.doc_type}"
        if example[0] == "flat":
            _, dataset, item_ix, question_ix = example
            ex = dataset[item_ix]
        else:
            _, dataset, item_ix = example
            question_ix = None
            ex = dataset[item_ix]
        qeas = ex["qa_pairs"]
        if self.use_exp:
            style += "_exp"
            message_list = [
                dict(question=q, explanation=e, answer=a, style=style) for q, e, a in
                zip(qeas["question"], qeas["explanation"], qeas["answer"])
            ]
        else:
            message_list = [
                dict(question=q, answer=a, style=style) for q, a in
                zip(qeas["question"], qeas["answer"])
            ]
        if question_ix is not None:
            message_list = [message_list[question_ix]]
        return dict(
            image=ex["image"],
            message_list=message_list,
            metadata=dict(
                image_id=ex["id"]
            )
        )


class CorrectionQaConfig(ListDatasetConfig):
    multi_image_only: bool = False
    max_images: Optional[int] = None
    prefix_how_many: bool = True

    # Molmo2's published copy, which drops ~2% of the groups we trained on
    LOCAL_NAME: ClassVar[str] = "pixmo-multi-image-qa"

    def __post_init__(self):
        super().__post_init__()
        if not self.multi_image_only or self.max_images is None or self.max_images > 5:
            raise ValueError("The released correction QA data only has groups of 2-5 images: "
                             "use multi_image_only=True and max_images<=5")

    @property
    def name(self):
        return "correction_qa_multi_only_max5"

    @classmethod
    def download(cls, n_procs=1, check_sha=False, cache_only=False, sample=None):
        download_pixmo_point_dataset("allenai/Molmo2-MultiImageQA", join(PIXMO_DATASETS, cls.LOCAL_NAME),
                                     n_procs, check_sha, cache_only, multi_image=True, sample=sample)

    def build_data(self, split: str):
        ds = datasets.load_from_disk(join(PIXMO_DATASETS, self.LOCAL_NAME))[split]
        if self.max_images < 5:
            ds = ds.filter(lambda x: len(x) <= self.max_images, input_columns=["images"])
        return ds

    def format_example(self, example, rng: np.random.RandomState, split: str):
        messages = []
        for q, a in zip(example["qa_pairs"]["question"], example["qa_pairs"]["answer"]):
            if self.prefix_how_many:
                if is_pixmo_point_and_count_question(q, a):
                    prefix = NO_POINT_PREFIX[rng.randint(0, len(NO_POINT_PREFIX))]
                    q = prefix + q
            messages.append(dict(question=q, answer=a, style="correction_qa"))
        return dict(image=example["images"], message_list=messages)


