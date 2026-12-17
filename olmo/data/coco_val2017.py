"""Checks if images are in the COCO 2017 val split, which should never be trained on.

A copy is found one of three ways:
- a COCO file, by id. A few non-val2017 COCO images are edited copies of val2017 ones.
- a Visual Genome or GQA file (both reuse COCO photos), by the VG id whose `coco_id` is in val2017.
- Any other file, by its path. These were found by content hash.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

_COCO_FILE = re.compile(r"(?:COCO_(?:train|val)2014_|(?:train|val)2017/)(\d{12})\.jpg$")
_VG_FILE = re.compile(r"(?:VG_100K(?:_2)?|gqa/images|VisualGenome/\d+)/(\d+)\.jpg$")


@lru_cache(maxsize=None)
def _ids():
    ids = json.loads(Path(__file__).with_name("coco_val2017_ids.json").read_text())
    return (frozenset(ids["coco_ids"] + ids["coco_copy_ids"]),
            frozenset(ids["vg_ids"] + ids["vg_copy_ids"]), tuple(ids["other_copies"]),
            frozenset(ids["coco_ids"]))


def is_coco_val2017(path: str) -> bool:
    """Whether the image file at `path` is a COCO val2017 image or a copy of one"""
    coco, vg, other, _ = _ids()
    if m := _COCO_FILE.search(path):
        return int(m.group(1)) in coco
    if m := _VG_FILE.search(path):
        return int(m.group(1)) in vg
    return path.endswith(other)


def is_val2017_image(path: str) -> bool:
    """Whether `path` is a COCO file of a val2017 image itself, not a copy; for selecting eval data"""
    m = _COCO_FILE.search(path)
    return m is not None and int(m.group(1)) in _ids()[3]
