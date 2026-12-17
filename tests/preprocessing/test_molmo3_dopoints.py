"""`<dopoints>`: a part's point plus its motion, rendered like `<pointsn>` and parsed back."""
import math

import numpy as np

from olmo.message import PLACEHOLDER, DoPoints, InterleavedText, MessageObject
from olmo.models.molmo3.molmo3_grounding_formatter import (
    DOPOINTS_TAG_RE,
    Molmo3GroundingPreprocessor,
)

NH = NW = 3
N = NH * NW
SIZE = 300
PATCH_LOCATION = 4
# sub-cell centres (x.5 multiples of 25) round-trip exactly
PARTS = [
    ("treble keyboard", (62.5, 62.5), None),
    ("bass machine", (237.5, 212.5), None),
    ("treble key", (162.5, 112.5), (0.0, 0.0, 1.0)),
    ("treble-side body", (287.5, 37.5), (math.cos(math.radians(170.5)), math.sin(math.radians(170.5)), 0.0)),
    ("bass-side body", (137.5, 262.5), (math.cos(math.radians(1.9)), math.sin(math.radians(1.9)), 0.0)),
]


def _mm():
    return [dict(vit_patch_mapping=np.arange(N).reshape(NH, NW),
                 token_pooling=np.arange(N).reshape(N, 1), image_size=(SIZE, SIZE))]


def _fmt():
    return Molmo3GroundingPreprocessor(include_point_number="no_space_id_last", patch_location=PATCH_LOCATION)


def _part(label, xy, motion):
    return DoPoints([(0, *xy, *(motion if motion is not None else (None, None, None)))], label=label)


def test_payload_is_a_flag_then_two_decimal_components():
    fmt = _fmt()
    pts = [[3, 0, 0, 1, 0], [7, 1, 2, 1, 0], [5, 0, 1, 1, 0]]
    motions = [(math.cos(math.radians(272.3)), math.sin(math.radians(272.3)), 0.0), None, (0.0, 0.0, -1.0)]
    segs = fmt.coord_segments_motion(pts, motions)
    text = "".join(t for t, _ in segs)
    assert "1 0.04 -1.00 0.00" in text
    assert "<|POINT_LOC|>2 0<|POINT_PATCH|>" in text, "a part that does not move ends at its flag"
    assert "1 0.00 0.00 -1.00" in text
    assert "-0.00" not in text
    assert [t for t, masked in segs if masked] == [" 0.04 -1.00 0.00", " 0.00 0.00 -1.00"], \
        "only the components are maskable"


def test_tag_regex_matches_its_own_encoder():
    fmt = _fmt()
    out = fmt(_part(*PARTS[3]), _mm())
    m = DOPOINTS_TAG_RE.search(out.tokens)
    assert m.group(1) == "dopoints" and m.group(3) == "treble-side body"
    assert out.tokens.startswith('<dopoints coords="<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>1 1 -0.99 0.17 0.00')


def test_guide_with_five_tags_round_trips_in_text_order():
    fmt = _fmt()
    step_text = ("1. Hold the {0} and the {1}.\n2. Press in a {2}.\n"
                 "3. Pull the {3} and the {4} apart.")
    rendered, targets = [], []
    for label, xy, motion in PARTS:
        out = fmt(_part(label, xy, motion), _mm())
        rendered.append(out.tokens)
        pl = out.other_data["point_labels"]
        targets += [[r[0], r[1], r[2]] for r in pl[:-1]]  # generation hands back ids, not EoP rows
    text = step_text.format(*rendered)
    decoded = fmt.extract_grounding(text, _mm(), targets, [])

    assert decoded.text == step_text.format(*[PLACEHOLDER] * len(PARTS))
    assert [g.label for g in decoded.multi_modal] == [p[0] for p in PARTS]
    for g, (_, xy, motion) in zip(decoded.multi_modal, PARTS):
        assert isinstance(g, DoPoints)
        (_, x, y, *mv), = g.coordinates
        assert (x, y) == xy
        if motion is None:
            assert mv == [None, None, None]
        else:
            assert mv == [round(c, 2) + 0.0 for c in motion]


def test_unsupervised_motion_masks_only_the_components():
    fmt = _fmt()
    g = DoPoints([(0, 62.5, 62.5, 1.0, 0.0, 0.0), (0, 237.5, 212.5, None, None, None)],
                 label="lever", supervise_motion=False)
    out = fmt(g, _mm())
    masked = [t for t, is_masked in out.tokens.segments if is_masked]
    assert masked == [" 1.00 0.00 0.00"], "location tokens, ids and the flag keep their loss"


def test_json_round_trip():
    g = DoPoints([(0, 0.2, 0.5, 0.04, -1.0, 0.0), (0, 0.7, 0.5, None, None, None)], label="wheel")
    back = MessageObject.from_json_dict(g.to_json_dict())
    assert isinstance(back, DoPoints) and back.label == "wheel"
    assert [tuple(c) for c in back.coordinates] == g.coordinates  # JSON turns tuples into lists


def test_answer_counts_one_placeholder_per_part():
    parts = [_part(*p) for p in PARTS]
    answer = InterleavedText("Hold the " + PLACEHOLDER * len(parts), parts)
    assert len(answer.multi_modal) == 5
