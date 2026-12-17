"""Molmo3DetHfAsVideo's multi-image mode: the real image sits among distractors, and the 3D-box answer
predicts one supervised fov per image before the boxes."""
import numpy as np

from olmo.data.det3d_datasets_hf import Molmo3DetHfAsVideo, Molmo3DetHfAsVideoData
from olmo.message import BoundingBoxes3D, Box3D, fov_from_K
from olmo.models.molmo3.molmo3_grounding_formatter import (
    Molmo3GroundingPreprocessor, PointLabel, PredictPov)

NH = NW = 3
N = NH * NW
SIZE = 300
K = [[200.0, 0, 150.0], [0, 200.0, 150.0], [0, 0, 1.0]]
RECORD = dict(center_cam=[0.5, 0.2, 3.0], dimensions=[1.0, 1.0, 1.0], R_cam=np.eye(3).tolist(),
              bbox2D=[150.0, 120.0, 230.0, 200.0])


def _data(p_multi_image, max_multi_images=4):
    data = object.__new__(Molmo3DetHfAsVideoData)
    data.cfg = Molmo3DetHfAsVideo(source="SUNRGBD", styles={"3d_detection_from_jitter": 1.0},
                                  p_multi_image=p_multi_image, max_multi_images=max_multi_images)
    data.split = "train"
    data.rows = [dict(K=K, width=SIZE, height=SIZE, image_file="real.jpg", image_id=7,
                      annotations=[dict(category="chair", boxes=[RECORD])])]
    data.frame_sources = [f"d{i}.jpg" for i in range(20)]
    # distinct focals so each distractor's fov is identifiable
    data.image_pool = [dict(image=f"d{i}.jpg", K=[[100.0 + i, 0, 80], [0, 100.0 + i, 60], [0, 0, 1]],
                            width=160, height=120) for i in range(20)]
    return data


def test_multi_image_example():
    data = _data(1.0)
    for seed in range(20):
        ex = data.get(0, np.random.RandomState(seed))
        images, real_ix = ex["image"], ex["metadata"]["target_image_ix"]
        assert 2 <= len(images) <= 4
        assert images[real_ix].endswith("real.jpg")
        for msg in ex["message_list"]:
            assert "hfov" not in msg
            boxes = msg["3d_boxes"]
            assert [b.mm_ix for b in boxes.coordinates] == [real_ix]
            assert all(b.time is None for b in boxes.coordinates)
            assert len(boxes.image_fovs) == len(images)
            for i, (path, fov) in enumerate(zip(images, boxes.image_fovs)):
                if i == real_ix:
                    assert np.allclose(fov, fov_from_K(np.array(K), SIZE, SIZE))
                else:
                    d = int(path.split("/")[-1][1:-4])
                    assert np.allclose(fov, fov_from_K(np.array(data.image_pool[d]["K"]), 160, 120))


def test_cap_is_respected():
    data = _data(1.0, max_multi_images=2)
    assert all(len(data.get(0, np.random.RandomState(s))["image"]) == 2 for s in range(10))


def test_default_is_a_video():
    ex = _data(0.0).get(0, np.random.RandomState(0))
    assert "video" in ex and ex["message_list"][0]["3d_boxes"].image_fovs is None


def _mm(n):
    return [dict(vit_patch_mapping=np.arange(N).reshape(NH, NW), token_pooling=np.arange(N).reshape(N, 1),
                 image_size=(SIZE, SIZE), K=K) for _ in range(n)]


def test_formatter_emits_one_supervised_camera_per_image():
    fovs = [(40.0, 30.0), (73.74, 73.74), (90.0, 60.0)]
    boxes = BoundingBoxes3D([Box3D.from_omni3d_record(RECORD, mm_ix=1)], label="chair", K=K,
                            image_fovs=fovs, format_as="from_jitter")
    fmt = Molmo3GroundingPreprocessor(include_point_number="no_space_id_last", patch_location=4,
                                      box3d_format="flag", predict_fov_with_box3d=PredictPov.before)
    np.random.seed(0)
    out = fmt(boxes, _mm(3))
    segments = out.tokens.segments
    cameras = [t for t, masked in segments if t.startswith(" hfov=") and not masked]
    assert cameras == [" hfov=%0.2f vfov=%0.2f" % f for f in fovs]
    # the center lands in image 1's tokens
    rows = out.other_data["point_labels"]
    center = rows[rows[:, -1] == PointLabel.center_patch]
    assert len(center) == 1 and N <= center[0, 0] < 2 * N
