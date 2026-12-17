"""Builds `CocoTrain`'s table: COCO train images with their RefCOCO, RefCOCO+, RefCOCOg, gRefCOCO
and LVIS annotations, from public copies of those datasets.

RefCOCO/+/g come from archived copies of the refer API's files, gRefCOCO from its authors' HF repo
and LVIS from its official release. A ref's sentences are deduplicated in order of first appearance; the table the
release was trained on held them in arbitrary (set) order, which is the only difference.
"""
import json
import logging
import pickle
from collections import defaultdict, Counter
from os.path import join

import numpy as np
from datasets import Dataset
from pycocotools import mask as mask_utils
from tqdm import tqdm

from olmo.util import ann_to_rle

# The refer API's files (https://github.com/lichengunc/refer), whose host is gone, from the Wayback
# Machine; identical to the copies the release was trained on
REFER_URL = "https://web.archive.org/web/20220413011718/https://bvisionweb1.cs.unc.edu/licheng/referit/data/{}.zip"
REFER_SPLITS = {"refcoco": "unc", "refcoco+": "unc", "refcocog": "umd"}
GREFCOCO_HF = "FudanCVL/gRefCOCO"
LVIS_TRAIN_URL = "https://dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip"
SOURCES = ["refcoco", "refcoco+", "refcocog", "grefcoco", "lvis"]


def download_refer(refer_dir):
    """RefCOCO/+/g and gRefCOCO into `refer_dir/<dataset>/`"""
    from huggingface_hub import hf_hub_download
    from olmo.data.download_urls import fetch
    for name, split_by in REFER_SPLITS.items():
        fetch(REFER_URL.format(name), refer_dir, f"{name}/refs({split_by}).p")
    for f in ["instances.json", "grefs(unc).json"]:
        hf_hub_download(GREFCOCO_HF, f, repo_type="dataset", local_dir=join(refer_dir, "grefcoco"))


def _load_refer(refer_dir, dataset):
    """`refs`, instance annotations by id and images by id"""
    src = join(refer_dir, dataset)
    if dataset == "grefcoco":
        with open(join(src, "grefs(unc).json")) as f:
            refs = json.load(f)
    else:
        with open(join(src, f"refs({REFER_SPLITS[dataset]}).p"), "rb") as f:
            refs = pickle.load(f)
    with open(join(src, "instances.json")) as f:
        instances = json.load(f)
    return refs, {x["id"]: x for x in instances["annotations"]}, {x["id"]: x for x in instances["images"]}


def load_sources(lvis_train_json, refer_dir):
    image_id_to_file = {}
    image_id_to_annotations = defaultdict(list)
    lvis_categories = None
    for dataset in SOURCES:
        logging.info(f"Loading {dataset}")
        if dataset == "lvis":
            with open(lvis_train_json, "r") as f:
                data = json.load(f)
            cat_id_to_name = {}
            for cat in data["categories"]:
                name = cat["name"].split("_")
                if name[-1].startswith("("):
                    name = name[:-1]
                cat_id_to_name[cat["id"]] = " ".join(name)

            anno_group = defaultdict(list)
            for anno in data["annotations"]:
                anno_group[(anno["image_id"], anno["category_id"])].append(anno)

            lvis_categories = {c["id"]: c for c in data["categories"]}
            images = {c["id"]: c for c in data["images"]}
            for (image_id, category_id), annos in anno_group.items():
                img = images[image_id]
                if category_id in img["not_exhaustive_category_ids"]:
                    continue
                if image_id not in image_id_to_file:
                    image_id_to_file[image_id] = f"coco/train2017/{str(img['id']).zfill(12)}.jpg"
                image_id_to_annotations[image_id].append(dict(
                    source=dataset,
                    split="train",
                    image_size=(img["width"], img["height"]),
                    sentences=[cat_id_to_name[category_id]],
                    lvis_category_id=category_id,
                    annotation=[dict(
                        bbox=anno["bbox"],
                        area=anno["area"],
                        id=anno["id"],
                        segmentation=anno["segmentation"],
                    ) for anno in annos]
                ))
        else:
            annotations, instance_annotations, images = _load_refer(refer_dir, dataset)
            for anno in annotations:
                image_id = anno["image_id"]
                img = images[image_id]
                if isinstance(anno["ann_id"], list):
                    annotation = [instance_annotations[ann_id] for ann_id in anno["ann_id"]
                                  if ann_id != -1]
                else:
                    annotation = [instance_annotations[anno["ann_id"]]]

                file_name = img["file_name"]
                if not file_name.startswith("COCO"):
                    # Make sure image_id doesn't conflict between COCO/non-COCO sources
                    image_id = f"saiapr_tc-12-{image_id}"
                if image_id not in image_id_to_file:
                    if file_name.startswith("COCO"):
                        coco_split = file_name.split("_")[1]
                        image_path = join("coco", coco_split, file_name)
                    else:
                        image_path = join("saiapr_tc-12", file_name)
                    image_id_to_file[image_id] = image_path
                image_id_to_annotations[image_id].append(dict(
                    source=dataset,
                    split=anno["split"],
                    image_size=(img["width"], img["height"]),
                    sentences=list(dict.fromkeys(x["raw"] for x in anno["sentences"])),
                    annotation=annotation,
                    ref_id=anno.get("ref_id"),
                    image_id=image_id,
                    category_id=anno.get("category_id"),
                    file_name=img["file_name"],
                ))
    return [dict(
        image=image_id_to_file[image_id],
        image_id=image_id,
        annotations=image_id_to_annotations[image_id]
    ) for image_id in image_id_to_file], lvis_categories


def _build_record(example):
    annotations = example["annotations"]
    keep = [x for x in annotations if x["split"] == "train"]
    if not keep:
        return None, "no-train"

    in_refoco_eval = any(x["split"] != "train" for x in annotations)
    if in_refoco_eval:
        # Always skip LVIS annotations for contaminated images
        # We allow the possibility of keeping RefCOCO ones since that is what prior work as done
        annotations = [x for x in keep if (x["source"] != "lvis")]
        if not annotations:
            return None, "lvis-decontaminated"
    else:
        annotations = keep
    image = example["image"]
    anno0 = annotations[0]
    w, h = anno0["image_size"]
    assert all((w, h) == anno["image_size"] for anno in annotations)
    record = dict(
        image=image,
        image_size=(w, h),
        image_id=example["image_id"],
        in_refoco_eval=in_refoco_eval,
    )
    record[f"has_refcoco"] = any(anno["source"] != "lvis" for anno in annotations)
    labels = []
    for anno in annotations:
        masks = []
        for ann in anno["annotation"]:
            rle = ann_to_rle(ann["segmentation"], (w, h))
            pixel_area = mask_utils.area(rle)
            masks.append(dict(
                bbox=ann["bbox"],
                area=ann["area"],
                pixel_area=pixel_area,
                rle=rle,
                id=ann["id"],
            ))
        if len(masks) == 0:
            min_area = -1
        else:
            min_area = min(ann["pixel_area"] for ann in masks)
        cat_id = anno.get("lvis_category_id", -1)
        labels.append(dict(
            source=anno["source"],
            lvis_category_id=cat_id,
            sentences=anno["sentences"],
            annotations=masks,
            min_area=min_area,
        ))
    record["annotations"] = labels
    record["lvis_categories"] = [x["lvis_category_id"] for x in labels if x["lvis_category_id"] != -1]
    record["min_area"] = min(x["min_area"] for x in labels)
    return record, None


def build_coco_train_data(lvis_train_json: str, refer_dir: str, out_dir: str, sample=None):
    """Build the table into `out_dir` (a HF dataset plus `lvis_categories.json`)"""
    data, lvis_categories = load_sources(lvis_train_json, refer_dir)
    logging.info("Parsing...")
    np.random.RandomState(128182).shuffle(data)
    if sample:
        data = data[:sample]

    records = []
    skipped = Counter()
    for example in tqdm(data):
        record, err = _build_record(example)
        if record:
            records.append(record)
        else:
            skipped[err] += 1
    logging.info(f"Errors: {skipped}")

    logging.info(f"Saving to {out_dir}...")
    Dataset.from_list(records).save_to_disk(out_dir)
    with open(join(out_dir, "lvis_categories.json"), "w") as f:
        f.write(json.dumps(lvis_categories, indent=2))
