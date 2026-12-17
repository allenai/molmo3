"""`MolmoPointDevPackFn` must keep every `point_labels` index pointing at its own example's image tokens."""
import numpy as np
import pytest

from olmo.models.molmo3.molmo3 import MolmoPointDevPackFn
from olmo.models.molmo3.molmo3_grounding_formatter import Molmo3GroundingPreprocessor, PointLabel

N_GLOBAL = 4  # low-res tokens at the start of each image, all with image_pos_id 0
PATCHES_PER_CROP = 16


def _example(n_tokens, patch_ids, n_text=8):
    """One single-image example with a point list on `patch_ids`, laid out like a multi-crop image."""
    n_crops = -(-4 * n_tokens // PATCHES_PER_CROP)
    token_pooling = np.arange(4 * n_tokens).reshape(n_tokens, 4)
    image_pos_ids = np.concatenate([np.zeros(N_GLOBAL), np.arange(n_tokens - N_GLOBAL)])
    rows = [[p, 0, 0, 1, PointLabel.patch] for p in patch_ids]
    rows.append([0, -1, -1, 1, PointLabel.stop_pointing])
    point_labels = Molmo3GroundingPreprocessor._add_rotate_by(np.array(rows, dtype=np.int64))
    return dict(
        input_tokens=np.zeros(n_text, dtype=np.int64),
        position_ids=np.arange(n_text),
        images=np.zeros([n_crops, PATCHES_PER_CROP, 3], dtype=np.uint8),
        token_pooling=token_pooling,
        image_pos_ids=image_pos_ids[:, None].astype(np.int64),
        point_labels=point_labels,
    )


def _text_only(n_text=8):
    return dict(input_tokens=np.zeros(n_text, dtype=np.int64), position_ids=np.arange(n_text),
                image_pos_ids=np.zeros([0, 1], dtype=np.int64))


def _pack_and_check(examples):
    before = [(ex.get("point_labels"), ex.get("image_pos_ids")) for ex in examples]
    before = [(None if pl is None else pl.copy(), ip) for pl, ip in before]
    out = MolmoPointDevPackFn()(*examples)
    packed_pos = out["image_pos_ids"][:, 0]

    start = 0
    for labels, pos in before:
        if labels is None:
            continue
        rows = out["point_labels"][start:start + len(labels)]
        start += len(labels)
        for col in [0, 4]:
            valid = labels[:, col] >= 0
            np.testing.assert_array_equal(
                packed_pos[rows[valid, col]], pos[labels[valid, col], 0],
                err_msg=f"column {col} reads another example's image tokens")
    assert start == len(out["point_labels"])
    return out


def test_first_example_unchanged():
    ex = _example(20, [10, 15])
    labels = ex["point_labels"].copy()
    out = _pack_and_check([ex, _example(30, [5])])
    np.testing.assert_array_equal(out["point_labels"][:len(labels)], labels)


def test_rotate_by_beyond_earlier_example():
    """A later example's rotate_by exceeds the first example's token count."""
    out = _pack_and_check([_example(12, [6]), _example(40, [20, 35])])
    later = out["point_labels"][2:]
    assert (later[:, 4] >= 12).all()


@pytest.mark.parametrize("sizes", [(12, 40, 25), (40, 12, 25), (25, 25, 25)])
def test_three_examples(sizes):
    rng = np.random.RandomState(0)
    examples = [_example(n, sorted(rng.choice(np.arange(N_GLOBAL, n), 3, replace=False)))
                for n in sizes]
    _pack_and_check(examples)


def test_text_only_example_in_between():
    _pack_and_check([_example(12, [6, 9]), _text_only(), _example(40, [20, 35])])
