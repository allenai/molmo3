"""3D object-detection datasets Omni3D abd Wild3DDet

Use for eval, for training prefer the HF dataset loader in `3d_det_hf_dataset.py`
"""

import json
from dataclasses import replace
from os.path import exists, join
from typing import Dict, List, Optional, ClassVar

import numpy as np

from olmo.data.dataset import Dataset, BaseDatasetConfig
from olmo.data.det3d_sources import (
    DET3D_IMAGES, OMNI3D_ANNOTATIONS, WILD_BENCH_HOME, WILD_BENCH_REPO, download_omni3d, download_wild_images, get_2d_bbox as _get_2d_bbox)
from olmo.message import Box3D, BoundingBoxes3D, ImageMsg, fov_from_K
from olmo.util import make_random_state


def _box3d_from_omni3d_with_bbox(anno: Dict, image_w: int, image_h: int) -> Box3D:
    """``Box3D.from_omni3d_record`` plus the annotation's clipped 2D box as ``bbox_2d``
    (xyxy pixels; ``normalize_coordinates`` maps it to [0, 1] at format time)."""
    return replace(Box3D.from_omni3d_record(anno), bbox_2d=_get_2d_bbox(anno, image_w, image_h))


class Omni3DConfig(BaseDatasetConfig):
    OMNI3D_SUBSETS: ClassVar[list] = ["Hypersim", "nuScenes", "ARKitScenes", "KITTI", "Objectron", "SUNRGBD"]

    # Omni3D's filter settings from cudnncrr `cubercnn_DLA34_FPN.yaml` config and their test script.
    # Train and eval  deliberately differ: do_test() in tools/train_net.py overrides visibility /
    # truncation / min_height for evaluation.
    TRAIN_FILTER_SETTINGS: ClassVar[dict] = {
        "truncation_thres": 0.75,    # Base.yaml
        "visibility_thres": 0.25,    # Base.yaml
        "min_height_thres": 0.05,    # Base.yaml
        "max_height_thres": 1.50,    # hardcoded in get_filter_settings_from_cfg
        "max_depth": 1e8,            # config.py default
        "modal_2D_boxes": False,     # config.py default
        "trunc_2D_boxes": True,      # Base.yaml
    }
    EVAL_FILTER_SETTINGS: ClassVar[dict] = {
        **TRAIN_FILTER_SETTINGS,
        "truncation_thres": 0.5,     # do_test(): cfg.TEST.TRUNCATION_THRES
        "visibility_thres": 0.5,     # do_test(): cfg.TEST.VISIBILITY_THRES
        "min_height_thres": 0.0625,  # do_test(): hardcoded
    }
    DEFAULT_MAX_TOKENS: ClassVar[int] = 4096

    dataset: str = "Hypersim"
    sample: Optional[int] = None
    normalized: bool = False
    fov: str = 'none'

    def get_default_evaluator(self, n_to_log=None):
        from olmo.eval.molmo3d_det_evaluator import Molmo3DDetEvaluator, Molmo3DDetF1Evaluator, OMNI3D50
        subset = self.dataset if self.dataset in OMNI3D50 else None
        return [Molmo3DDetF1Evaluator(), Molmo3DDetEvaluator(omni3d50_subset=subset)]

    @property
    def name(self):
        name = f"omni3d_{self.dataset}"
        if self.sample is not None:
            if self.sample % 1000 == 0:
                name += f"_{self.sample // 1000}k"
            else:
                name += f"_{self.sample}"
        if self.fov == "none":
            name += f"_nofov"
        elif self.fov == "fixed":
            name += f"_fixedfov"
        elif self.fov == "ground_truth":
            pass
        else:
            raise ValueError(f"Unknown fov: {self.fov}")
        if self.normalized:
            name += f"_norm"
        return name

    def build(self, split: str):
        filter_settings = self.TRAIN_FILTER_SETTINGS if split == "train" else self.EVAL_FILTER_SETTINGS
        root = OMNI3D_ANNOTATIONS
        if self.dataset == "all":
            annotation_file = [
                f"{root}/{k}_{split}.json"
                for k in self.OMNI3D_SUBSETS
            ]
            shuffle_seed = list(range(len(annotation_file)))
        else:
            assert self.dataset in self.OMNI3D_SUBSETS
            annotation_file = f"{root}/{self.dataset}_{split}.json"
            shuffle_seed = self.OMNI3D_SUBSETS.index(self.dataset)

        return Omni3D(
            annotation_file, self.sample, shuffle_seed, self.normalized, self.fov,
            image_root=DET3D_IMAGES,
            filter_settings=filter_settings
        )

    @classmethod
    def download(cls, n_procs=1, images=True):
        download_omni3d(images)


class WildDet3DConfig(BaseDatasetConfig):
    """WildDet3D-Bench with GT-category prompts"""
    sample: Optional[int] = None
    fov: str = "ground_truth"
    DEFAULT_MAX_TOKENS = 4096

    # (eval kit's data_loader._get_default_filter_settings fallback).
    FILTER_SETTINGS = {"truncation_thres": 0.99, "visibility_thres": 0.01, "max_depth": 1e8}

    def get_default_evaluator(self, n_to_log=None):
        from olmo.eval.molmo3d_det_evaluator import Molmo3DDetEvaluator, Molmo3DDetF1Evaluator
        return [Molmo3DDetEvaluator(), Molmo3DDetF1Evaluator()]

    @property
    def name(self):
        name = "wilddet3d"
        if self.sample is not None:
            if self.sample % 1000 == 0:
                name += f"_{self.sample // 1000}k"
            else:
                name += f"_{self.sample}"
        if self.fov == "none":
            name += f"_nofov"
        elif self.fov == "fixed":
            name += f"_fixedfov"
        elif self.fov == "ground_truth":
            pass
        else:
            raise ValueError(f"Unknown fov: {self.fov}")
        return name

    def build(self, split: str):
        # InTheWild images live directly under data_root; annotations under data_root/annotations.
        annotation_file = join(WILD_BENCH_HOME, "annotations", f"InTheWild_v3_{split}.json")
        image_root = join(DET3D_IMAGES, "in_the_wild")
        return Omni3D(
            annotation_file, self.sample, 813481,
            fov=self.fov, image_root=image_root, normalize=False,
            filter_settings=self.FILTER_SETTINGS, loose_ignore=True)

    @classmethod
    def download(cls, n_procs=1, images=True):
        from olmo.data.video_datasets import hf_snapshot
        if not exists(join(WILD_BENCH_HOME, "annotations", "InTheWild_v3_val.json")):
            hf_snapshot(WILD_BENCH_REPO, WILD_BENCH_HOME, n_procs, allow_patterns=["annotations/*"])
        if images:
            download_wild_images(("coco_train", "coco_val", "obj365_val"))


class Omni3D(Dataset):
    """
    Dataset the loads 3D boxes from Omni3D-like json annotations
    """

    def __init__(self, annotation_file, sample, sample_seed,
                 normalize: bool, fov: str, image_root: str,
                 filter_settings: Optional[Dict] = None, loose_ignore: bool = False):
        self.normalize = normalize
        self.fov = fov
        self.sample = sample
        self.annotations_file = annotation_file
        self.sample_seed = sample_seed
        self.image_root = image_root
        self.loose_ignore = loose_ignore
        self.filter_settings = filter_settings
        if isinstance(annotation_file, str):
            self.data = self.load_json(annotation_file, sample_seed)
        else:
            self.data = []
            for file, sample_seed in zip(self.annotations_file, sample_seed):
                self.data += self.load_json(file, sample_seed)

    def _is_ignore(self, anno: Dict, image_height: int) -> bool:
        """
        Standalone port of cubercnn's is_ignore (hard criteria + vis/trunc).
        From: https://github.com/neeharperi/cubercnn/blob/def2d742e7d31f3504b8c3d483698faf18b00c05/cubercnn/data/datasets.py#L82

        This applied during training and evaluation
        """
        fs = self.filter_settings
        if fs is None:
            return False
        if (
            anno["behind_camera"] or
            (not bool(anno["valid3D"])) or
            (anno['dimensions'][0] <= 0) or
            (anno['dimensions'][1] <= 0) or
            (anno['dimensions'][2] <= 0) or
            (anno['center_cam'][2] > fs['max_depth']) or
            (anno['lidar_pts'] == 0) or
            (anno['segmentation_pts'] == 0) or
            (anno['depth_error'] > 0.5) or
            (anno['truncation'] >=0 and anno['truncation'] >= fs['truncation_thres']) or
            (0 <= anno['visibility'] <= fs['visibility_thres']) or
            ("ignore_names" in fs and anno['category_name'] in fs['ignore_names'])
        ):
            return True

        # tightly annotated 2D boxes are not always available.
        if fs['modal_2D_boxes'] and 'bbox2D_tight' in anno and anno['bbox2D_tight'][0] != -1:
            # bbox2D =  BoxMode.convert(anno['bbox2D_tight'], BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)
            height = anno['bbox2D_tight'][3] - anno['bbox2D_tight'][1]

        # truncated projected 2D boxes are also not always available.
        elif fs['trunc_2D_boxes'] and 'bbox2D_trunc' in anno and not np.all([val==-1 for val in anno['bbox2D_trunc']]):
            height = anno['bbox2D_trunc'][3] - anno['bbox2D_trunc'][1]

        # use the projected 3D --> 2D box, which requires a visible 3D cuboid.
        elif 'bbox2D_proj' in anno:
            height = anno['bbox2D_proj'][3] - anno['bbox2D_proj'][1]

        else:
            # "box" isn't in the Omni3D data spec, but this branch is in the original so we keep it
            height = anno['box'][3] - anno['box'][1]

        return (
            (height <= fs['min_height_thres']*image_height) or
            (height >= fs['max_height_thres']*image_height)
        )

    def _is_ignore_loose(self, anno: Dict, image_height: int) -> bool:
        """Standalone is_ignore from Wild3dDet."""
        fs = self.filter_settings
        if (
            anno.get("behind_camera", False)
            or (not bool(anno.get("valid3D", True)))
            or (anno["dimensions"][0] <= 0)
            or (anno["dimensions"][1] <= 0)
            or (anno["dimensions"][2] <= 0)
            or (anno["center_cam"][2] > fs["max_depth"])
        ):
            return True
        truncation = anno.get("truncation", -1)
        if truncation >= 0 and truncation >= fs["truncation_thres"]:
            return True
        visibility = anno.get("visibility", -1)
        if visibility >= 0 and visibility <= fs["visibility_thres"]:
            return True
        return False

    @staticmethod
    def _make_sample(image_path, category, hfov, vfov, K_tuple, boxes, gt_boxes,
                     img_id, width, height, ignore_boxes=()) -> Dict:
        return {
            "image_path": image_path,
            "category": category,
            "hfov": hfov,
            "vfov": vfov,
            "K": K_tuple,
            "boxes": boxes,
            "metadata": {
                "image_id": img_id,
                "category": category,
                "num_objects": len(boxes),
                "width": width,
                "height": height,
                "hfov": hfov,
                "vfov": vfov,
                "K": K_tuple,
                "gt_boxes": gt_boxes,
                # Same shape as `gt_boxes`, but neither scored nor counted -- see `load_json`.
                # Only `Molmo3DDetEvaluator` reads these; everything else sees `gt_boxes` alone.
                "ignore_boxes": list(ignore_boxes),
            },
        }

    @staticmethod
    def _gt_box_dict(a, width, height) -> Dict:
        return {
            "center_cam": [float(v) for v in a["center_cam"]],
            "dimensions": [float(v) for v in a["dimensions"]],
            "R_cam": [[float(v) for v in r] for r in np.array(a["R_cam"]).reshape(3, 3)],
            "bbox2D": _get_2d_bbox(a, width, height),
        }

    @staticmethod
    def _has_usable_3d(a) -> bool:
        """Whether a box can be turned into 8 corners, which an ignore box needs to suppress a
        detection: `Omni3Deval` sets `dtIg` from a 3D IoU match, so geometry-less boxes can't."""
        if a.get("center_cam") is None or a.get("dimensions") is None or a.get("R_cam") is None:
            return False
        return min(a["dimensions"]) > 0 and a["center_cam"][2] > 0

    def load_json(self, annotation_path, sample_seed):
        """Read one raw Omni3D annotation file into (image, category) sample dicts.

        We don't group by images since this dataset is mainly used for testing
        """
        with open(annotation_path) as f:
            data = json.load(f)
        images = {img["id"]: img for img in data["images"]}
        categories = {c["id"]: c["name"] for c in data["categories"]}
        img_to_annos: Dict[int, List[Dict]] = {}
        for anno in data["annotations"]:
            img_to_annos.setdefault(anno["image_id"], []).append(anno)

        # We extend the Omni3D format to allow explicit negatives
        # through a image_id -> [list of negative categories] map
        neg_by_image: Dict[int, List[int]] = {
            int(k): v for k, v in (data.get("negative_annotations") or {}).items()
        }

        samples = []
        for img_id in set(img_to_annos):
            annos = img_to_annos.get(img_id, [])
            img = images[img_id]
            if "K" not in img:
                continue  # cannot recover FOV without intrinsics
            width, height = img["width"], img["height"]
            K = np.array(img["K"], dtype=np.float64).reshape(3, 3)
            hfov, vfov = fov_from_K(K, width, height)
            K_tuple = tuple(tuple(float(v) for v in r) for r in K)
            image_path = join(self.image_root, img["file_path"])

            # Keep valid (non-ignored, full-3D) annotations, grouped by category. The ignored ones
            # are kept aside rather than dropped: a detection landing on one is a real object, so
            # it should not be scored as a false positive. They ride along on samples that already
            # exist and NEVER create one, so the sample list -- and therefore the sampled eval set
            # -- is unchanged and old predictions stay comparable without re-running the model.
            by_cat: Dict[str, list] = {}
            ignored_by_cat: Dict[str, list] = {}
            for a in annos:
                cat = categories.get(a["category_id"], "unknown")
                is_ignore = (self._is_ignore_loose(a, height) if self.loose_ignore
                             else self._is_ignore(a, height))
                if is_ignore:
                    if self._has_usable_3d(a):
                        ignored_by_cat.setdefault(cat, []).append(a)
                    continue
                if a.get("center_cam") is None or a.get("dimensions") is None or a.get("R_cam") is None:
                    continue
                by_cat.setdefault(cat, []).append(a)

            def ignore_boxes_for(category):
                return [self._gt_box_dict(a, width, height)
                        for a in ignored_by_cat.get(category, [])]

            for category, cat_annos in by_cat.items():
                boxes = [_box3d_from_omni3d_with_bbox(a, width, height) for a in cat_annos]
                gt_boxes = [self._gt_box_dict(a, width, height) for a in cat_annos]
                samples.append(self._make_sample(
                    image_path, category, hfov, vfov, K_tuple, boxes, gt_boxes, img_id,
                    width, height, ignore_boxes_for(category)))

            for cid in neg_by_image.get(img_id, []):
                category = categories.get(cid, "unknown")
                samples.append(self._make_sample(
                    image_path, category, hfov, vfov, K_tuple, [], [], img_id, width, height,
                    ignore_boxes_for(category)))

        if self.sample is not None:
            # Guard on the sample count, not the seed: sample_seed==0 (e.g. Hypersim,
            # the first Omni3D subset) is a valid seed, not "no sampling".
            make_random_state(5924, sample_seed).shuffle(samples)
            samples = samples[:self.sample]
        return samples

    def __len__(self):
        return len(self.data)

    def get(self, item, rng):
        ex = self.data[item]
        image = ImageMsg(ex["image_path"], K=ex["K"])
        if self.fov == "none":
            hfov, vfov = None, None
        elif self.fov == "fixed":
            hfov, vfov = 69.16, 69.16
        elif self.fov == "ground_truth":
            hfov, vfov = ex["hfov"], ex["vfov"]
        else:
            raise NotImplementedError(self.fov)
        example = {
            "image": image,
            "label": ex["category"],
            "3d_boxes": BoundingBoxes3D(ex["boxes"], K=ex["K"]),
            "style": "3d_det_eval",
            "metadata": ex["metadata"],
        }
        if hfov is not None:
            example["vfov"] = vfov
            example["hfov"] = hfov
        return example


