import pytest

from olmo.data.coco_val2017 import is_coco_val2017, is_val2017_image

# 139 is a val2017 image, 9 is train2017; 334631 is a train2014 image that is a copy of val2017
# 423123. Visual Genome image 2316209 is val2017 image 481390, 2415074 is train2017 image 33554, and
# 2415076 is not a COCO image. 214648 is a val2014 copy of val2017 129062, and GQA image 2378719 a
# copy of val2017 52996 that VG's `coco_id` does not link
@pytest.mark.parametrize("path,expected", [
    ("/data/vqa2/val2014/COCO_val2014_000000000139.jpg", True),
    ("/data/coco/val2017/000000000139.jpg", True),
    ("/data/coco/train2017/000000000009.jpg", False),
    ("/data/vqa2/train2014/COCO_train2014_000000000009.jpg", False),
    ("/data/vqa2/train2014/COCO_train2014_000000334631.jpg", True),
    ("/data/tally_qa/VG_100K/2316209.jpg", True),
    ("/data/llava/gqa/images/2316209.jpg", True),
    ("/data/scene-text/VisualGenome/1/2316209.jpg", True),
    ("/data/tally_qa/VG_100K_2/2415074.jpg", False),
    ("/data/tally_qa/VG_100K_2/2415076.jpg", False),
    ("/data/text_vqa/train_images/ae0f7d97fa53d36c.jpg", True),
    ("/data/text_vqa/train_images/5df4c808111378a3.jpg", False),
    ("/data/vqa2/val2014/COCO_val2014_000000214648.jpg", True),
    ("/data/llava/gqa/images/2378719.jpg", True),
])
def test_is_coco_val2017(path, expected):
    assert is_coco_val2017(path) == expected


@pytest.mark.parametrize("path,expected", [
    ("/data/vqa2/val2014/COCO_val2014_000000000139.jpg", True),
    ("/data/vqa2/train2014/COCO_train2014_000000334631.jpg", False),
    ("/data/tally_qa/VG_100K/2316209.jpg", False),
    ("/data/text_vqa/train_images/ae0f7d97fa53d36c.jpg", False),
])
def test_is_val2017_image(path, expected):
    assert is_val2017_image(path) == expected
