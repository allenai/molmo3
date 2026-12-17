"""MindCube-Bench, following EASI's data release."""
import ast
import json
import logging
import os
import re
import zipfile
from os.path import join
from typing import ClassVar

import pandas as pd
from cached_path import cached_path
from huggingface_hub import snapshot_download
from tqdm import tqdm

from olmo.data.dataset import BaseDatasetConfig, Dataset, DATA_HOME

log = logging.getLogger(__name__)


def _fix_path(path_str, dataset_path):
    """Convert relative path to absolute path"""
    if not isinstance(path_str, str):
        return path_str

    s = path_str.strip()
    s = os.path.expanduser(os.path.expandvars(s))

    if not dataset_path:
        return os.path.normpath(s)

    return os.path.normpath(os.path.join(dataset_path, s.lstrip(r'\/')))


def _parse_image_paths(image_path_val, dataset_path):
    """Parse image_path column which can be a string, list, or JSON string"""
    if pd.isna(image_path_val) or image_path_val == '':
        return []

    if isinstance(image_path_val, list):
        return [_fix_path(p, dataset_path) for p in image_path_val]

    if isinstance(image_path_val, str):
        s = image_path_val.strip()
        if s.startswith('[') and s.endswith(']'):
            try:
                lst = ast.literal_eval(s)
                if isinstance(lst, list):
                    return [_fix_path(p, dataset_path) for p in lst]
            except Exception:
                pass
            try:
                lst = json.loads(s)
                if isinstance(lst, list):
                    return [_fix_path(p, dataset_path) for p in lst]
            except Exception:
                pass

        return [_fix_path(s, dataset_path)]

    return []


def _load_images_from_paths(image_paths, strict=False):
    """Load PIL Images from paths as in-memory RGB copies"""
    from PIL import Image

    images = []
    for path in image_paths:
        if os.path.exists(path):
            try:
                img = Image.open(path)
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                img.load()
                img_copy = img.copy()
                images.append(img_copy)
                img.close()
            except Exception as e:
                log.warning(f"Failed to load image {path}: {e}")
        else:
            log.warning(f"Image path does not exist: {path}")

    if strict and len(images) != len(image_paths):
        raise RuntimeError("Benchmark image loading failed; refusing to evaluate incomplete visual input")
    return images if images else None


def _download_hf_dataset(repo_id, sentinel_name, cache_subdir):
    """Download and extract a dataset from HuggingFace, unpacking its zip files"""
    cache_dir = join(DATA_HOME, cache_subdir) if DATA_HOME else None
    if cache_dir and os.path.exists(cache_dir):
        sentinel_path = os.path.join(cache_dir, sentinel_name)
        if os.path.exists(sentinel_path):
            log.info(f"Using existing dataset at {cache_dir}")
            return cache_dir

    log.info(f"Downloading dataset from {repo_id}...")
    dataset_path = snapshot_download(
        repo_id=repo_id,
        repo_type='dataset',
        local_dir=cache_dir if cache_dir else None,
        local_dir_use_symlinks=False,
    )

    if os.path.isdir(dataset_path):
        zip_files = [
            os.path.join(dataset_path, f) for f in os.listdir(dataset_path)
            if f.endswith('.zip')
        ]
        zip_files.sort()

        if zip_files:
            log.info(f"Extracting {len(zip_files)} zip files from dataset...")
            for zip_file in tqdm(zip_files, desc=f'Unpacking {cache_subdir} data'):
                try:
                    with zipfile.ZipFile(zip_file, 'r') as zf:
                        for info in zf.infolist():
                            if info.is_dir():
                                continue

                            rel = os.path.normpath(info.filename).lstrip('/\\')
                            dst = os.path.join(dataset_path, rel)

                            absp = os.path.abspath(dataset_path)
                            absd = os.path.abspath(dst)
                            if not absd.startswith(absp + os.sep):
                                raise RuntimeError(f'Unsafe path in zip: {info.filename}')

                            os.makedirs(os.path.dirname(dst), exist_ok=True)
                            with zf.open(info, 'r') as src, open(dst, 'wb') as out:
                                out.write(src.read())
                except Exception as e:
                    log.warning(f"Failed to extract {zip_file}: {e}")

            sentinel_path = os.path.join(dataset_path, sentinel_name)
            with open(sentinel_path, 'w') as f:
                f.write('done')
            log.info(f'{cache_subdir} data extracted successfully.')

    return dataset_path


def _parse_candidates(candidates_val):
    """Parse candidates column: multi-line "A. opt1\nB. opt2", list string, or list.
    Returns option texts with the "A. " prefixes removed."""
    if pd.isna(candidates_val) or candidates_val == '':
        return []

    if isinstance(candidates_val, list):
        candidates_list = candidates_val
    elif isinstance(candidates_val, str):
        s = candidates_val.strip()
        if not s:
            return []

        if '\n' in s:
            candidates_list = [line.strip() for line in s.split('\n') if line.strip()]
        elif s.startswith('[') and s.endswith(']'):
            try:
                candidates_list = ast.literal_eval(s)
                if not isinstance(candidates_list, list):
                    return []
            except Exception:
                return []
        else:
            return []
    else:
        return []

    options = []
    for candidate in candidates_list:
        if isinstance(candidate, str):
            match = re.match(r'^[A-Z]\.?\s*(.+)$', candidate)
            if match:
                options.append(match.group(1).strip())
            else:
                options.append(candidate.strip())

    return options


def _extract_metadata(row, idx, answer, category_col='category', question_type_col=None):
    """Extract common metadata fields from a row"""
    example_id = str(row.get('index', idx))

    category = None
    if question_type_col and question_type_col in row:
        category = row.get(question_type_col, '')
        category = None if pd.isna(category) else str(category).strip()
    if not category and category_col in row:
        category = row.get(category_col, '')
        category = None if pd.isna(category) else str(category).strip()

    answer_idx = ord(answer) - ord("A") if len(answer) == 1 and answer in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" else None

    return {
        "example_id": example_id,
        "category": category,
        "answer_idx": answer_idx,
    }


def _log_loading_summary(stats, dataset_name):
    log.info(
        f"{dataset_name} loading summary: "
        f"{stats['rows_loaded']}/{stats['total_rows']} rows loaded "
        f"({100*stats['rows_loaded']/stats['total_rows']:.1f}%), "
        f"{stats.get('rows_skipped_no_image', stats.get('rows_skipped_no_video', 0))} skipped (no image/video), "
        f"{stats['rows_skipped_other']} skipped (other issues)"
    )
    if dataset_name in {"SiteBenchImage", "SiteBenchVideo", "ViewSpatialBench"} and stats["rows_loaded"] != stats["total_rows"]:
        raise RuntimeError(f"{dataset_name}: incomplete benchmark assets/annotations; refusing a reduced evaluation denominator")


def replace_images(question, options, max_images=None):
    """Replace <image> placeholders with "Image N" references"""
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


class MindCubeBench(Dataset):
    """MindCube-Bench (arXiv:2506.21458, EASI release): 2-4 images per question"""

    DATASET_URL_TINY = 'https://huggingface.co/datasets/lmms-lab-si/EASI-Leaderboard-Data/resolve/main/MindCubeBench_tiny_raw_qa.tsv'
    DATASET_MD5_TINY = '35f69fc30d7c2d2880417ce0769f5347'
    DATASET_URL = 'https://huggingface.co/datasets/lmms-lab-si/EASI-Leaderboard-Data/resolve/main/MindCubeBench_raw_qa.tsv'
    DATASET_MD5 = '6a53cd353bc93d8e3a87098249c806ad'
    REPO_ID = 'MLL-Lab/MindCube'
    SENTINEL_NAME = '.mindcubebench_extracted'

    def __init__(self, split: str, use_tiny: bool = False, use_depth_map: bool = False, use_codes: bool = False):
        assert split in ["validation", "test"], f"MindCubeBench only supports validation/test, got {split}"
        self.use_tiny = use_tiny
        self.use_depth_map = use_depth_map
        self.use_codes = use_codes
        self.dataset_path = None
        self.data = self._load()

    def _load(self):
        if self.use_tiny:
            tsv_path = cached_path(self.DATASET_URL_TINY, quiet=True)
        else:
            tsv_path = cached_path(self.DATASET_URL, quiet=True)
        df = pd.read_csv(tsv_path, sep='\t')

        self.dataset_path = _download_hf_dataset(self.REPO_ID, self.SENTINEL_NAME, "mindcubebench")

        data = []
        stats = {
            'total_rows': len(df),
            'rows_loaded': 0,
            'rows_skipped_no_image': 0,
            'rows_skipped_other': 0,
        }

        for idx, row in df.iterrows():
            input_prompt = str(row.get('input_prompt', ''))
            if pd.isna(input_prompt) or input_prompt == '':
                stats['rows_skipped_other'] += 1
                continue

            answer = str(row.get('answer', '')).strip().upper()
            if pd.isna(answer) or answer == '':
                stats['rows_skipped_other'] += 1
                continue

            if len(answer) != 1 or answer not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                stats['rows_skipped_other'] += 1
                continue

            options = _parse_candidates(row.get('candidates', ''))
            if not options or len(options) == 0:
                stats['rows_skipped_other'] += 1
                continue

            image_paths = _parse_image_paths(row.get('image_path', ''), self.dataset_path)
            if not image_paths:
                stats['rows_skipped_no_image'] += 1
                continue

            valid_paths = [p for p in image_paths if os.path.exists(p)]
            if not valid_paths:
                stats['rows_skipped_no_image'] += 1
                continue

            metadata_base = _extract_metadata(row, idx, answer, category_col='category')

            data.append({
                "image_paths": image_paths,  # load lazily in get()
                "input_prompt": input_prompt,  # full prompt with <image> placeholders
                "options": options,
                "answer": answer,
                "metadata": {
                    **metadata_base,
                    "dataset": "MindCubeBench",
                    "options": options,
                }
            })
            stats['rows_loaded'] += 1

        _log_loading_summary(stats, "MindCubeBench")

        return data

    def __len__(self):
        return len(self.data)

    def get(self, item, rng):
        ex = self.data[item]

        images = _load_images_from_paths(ex["image_paths"])
        if images is None or len(images) == 0:
            raise RuntimeError(f"Failed to load images for item {item}: {ex['image_paths']}")

        # The <image> placeholders are dropped; images are passed separately
        input_prompt = ex["input_prompt"].replace("<image>", "").strip()

        if self.use_codes:
            tag = "codes"
        elif self.use_depth_map:
            tag = "depth"
        else:
            tag = ""

        out = dict(
            image=images,
            question=input_prompt,
            answers=[ex["answer"]],
            style=f"spatial_{tag}_mc" if tag else "spatial_mc",
            metadata=ex["metadata"]
        )

        if self.use_depth_map:
            out["depth"] = [
                os.path.join(
                    DATA_HOME, "mindcubebench",
                    "tiny_depth" if self.use_tiny else "depth",
                    ex["metadata"]["example_id"], f"{i:04d}.npy",
                )
                for i in range(len(images))
            ]
        return out


class MindCubeBenchConfig(BaseDatasetConfig):
    DEFAULT_MAX_TOKENS: ClassVar[int] = 64
    use_tiny: bool = False
    use_depth_map: bool = False
    use_codes: bool = False

    @property
    def name(self):
        return "mindcube_tiny" if self.use_tiny else "mindcube"

    @classmethod
    def download(cls, n_procs=1):
        cached_path(MindCubeBench.DATASET_URL, quiet=True)
        cached_path(MindCubeBench.DATASET_URL_TINY, quiet=True)
        _download_hf_dataset(MindCubeBench.REPO_ID, MindCubeBench.SENTINEL_NAME, "mindcubebench")

    def get_default_evaluator(self, n_to_log=None):
        from olmo.eval.spatial_bench_evaluators import MindCubeBenchEval
        return MindCubeBenchEval(n_to_log=n_to_log)

    def build(self, split: str) -> MindCubeBench:
        return MindCubeBench(
            split, use_tiny=self.use_tiny,
            use_depth_map=self.use_depth_map, use_codes=self.use_codes)


