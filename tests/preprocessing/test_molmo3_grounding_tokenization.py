"""molmo3 tokenizes a grounding element's tag text together with the text around it.

Encoding the element on its own splits a word piece that spans the boundary: `point_to_depth: `
followed by `<points` gives `Ġ` `<` where the joined string gives the single token `Ġ<`. Only the
span between the first and last grounding token is safe to encode alone, since the tokenizer
isolates those before BPE runs.
"""
import numpy as np
import pytest

from olmo.message import Points, Points3D, PointsNormal
from olmo.models.molmo3.molmo3_grounding_formatter import Molmo3GroundingPreprocessor
from olmo.models.molmo3.molmo3_preprocessor import _split_at_grounding_tokens, _encode_segments
from olmo.preprocessing.preprocessor_utils import MaskedText
from olmo.tokenizer import build_tokenizer

NH = NW = 3
N = NH * NW
SIZE = 300
P0 = (62.5, 62.5)
P1 = (237.5, 212.5)

# text a prompt template can leave immediately before/after the element
BEFORE = ["Locate each of ", "point_to_depth: ", "Points:\n", "How far are these? ", ""]
AFTER = [" and give the distance.", ".", "\nReport each.", ""]


@pytest.fixture(scope="module")
def tok():
    return build_tokenizer("Qwen/Qwen3-4B")


def _mm():
    return [dict(vit_patch_mapping=np.arange(N).reshape(NH, NW),
                 token_pooling=np.arange(N).reshape(N, 1), image_size=(SIZE, SIZE))]


def _fmt(**kwargs):
    kwargs.setdefault("patch_location", 4)
    return Molmo3GroundingPreprocessor(**kwargs)


ELEMENTS = {
    "points": lambda: _fmt()(Points([(0, *P0), (0, *P1)], label="cat"), _mm()),
    "points_no_label": lambda: _fmt()(Points([(0, *P0)], label=None), _mm()),
    "points3d": lambda: _fmt()(Points3D([(0, *P0, 5.2), (0, *P1, -1.0)], label="cat"), _mm()),
    "points3d_no_label": lambda: _fmt()(Points3D([(0, *P0, 5.2)], label=None), _mm()),
    "pointsn": lambda: _fmt()(PointsNormal([(0, *P0, 0.1, 0.2, 0.3)], label=None), _mm()),
    "given_points": lambda: _fmt()(Points([(0, *P0)], label=None), _mm(), is_answer=False),
    # masked: the distance/normal VALUES carry no loss, so these arrive as MaskedText
    "points3d_masked": lambda: _fmt()(
        Points3D([(0, *P0, 5.2), (0, *P1, 3.0)], label="cat", supervise_depth=False), _mm()),
    "pointsn_masked": lambda: _fmt()(
        PointsNormal([(0, *P0, 0.1, 0.2, 0.3)], label="cat", supervise_normal=False), _mm()),
    "pointsn_per_point_masked": lambda: _fmt()(
        PointsNormal([(0, *P0, 0.1, 0.2, 0.3), (0, *P1, 0.4, 0.5, 0.6)], label=None,
                     supervise_normal=[True, False], flags=[1, 2]), _mm()),
}


def _segments(name):
    """The element as `(text, is_masked)` segments, however the formatter chose to return it."""
    tokens = ELEMENTS[name]().tokens
    return tokens.segments if isinstance(tokens, MaskedText) else [(tokens, False)]


def _text(segments):
    return "".join(text for text, _ in segments)


@pytest.mark.parametrize("name", list(ELEMENTS))
def test_split_reassembles(name):
    segments = _segments(name)
    head, middle, tail = _split_at_grounding_tokens(segments)
    assert _text(head) + _text(middle) + _text(tail) == _text(segments)
    assert middle, "every grounding element has at least one grounding token to key on"
    assert "<|" not in _text(head) and "<|" not in _text(tail)


@pytest.mark.parametrize("name", list(ELEMENTS))
def test_split_preserves_the_mask_of_every_span(name):
    segments = _segments(name)
    head, middle, tail = _split_at_grounding_tokens(segments)
    # walk both sides character by character: the split may cut a segment, never re-label one
    flat = [m for text, m in segments for _ in text]
    split = [m for text, m in head + middle + tail for _ in text]
    assert flat == split


@pytest.mark.parametrize("after", AFTER)
@pytest.mark.parametrize("before", BEFORE)
@pytest.mark.parametrize("name", list(ELEMENTS))
def test_split_tokenizes_like_the_joined_string(name, before, after, tok):
    """The three chunks the preprocessor encodes give the same ids as encoding the whole message."""
    segments = _segments(name)
    head, middle, tail = _split_at_grounding_tokens(segments)
    ids = np.concatenate([
        _encode_segments(tok, [(before, False)] + head).tokens,
        _encode_segments(tok, middle).tokens,
        _encode_segments(tok, tail + [(after, False)]).tokens,
    ])
    assert ids.tolist() == tok.encode(before + _text(segments) + after)


@pytest.mark.parametrize("name", ["points3d_masked", "pointsn_masked"])
def test_masked_spans_survive_the_split(name, tok):
    """The masked text still lands on exactly the tokens it labelled, after the run is re-encoded."""
    segments = _segments(name)
    head, middle, tail = _split_at_grounding_tokens(segments)
    assert not any(m for _, m in head + tail), "these elements mask only inside the span"
    enc = _encode_segments(tok, middle)
    masked = enc.other_data["null_labels"]
    assert masked.any()
    assert tok.decode(enc.tokens[masked].tolist()) == _text([s for s in middle if s[1]])


def test_encoding_the_element_alone_really_does_differ(tok):
    """What the flag is for: the old scheme's ids are not the joined string's."""
    rendered = _text(_segments("points3d"))
    before = "point_to_depth: "
    split = tok.encode(before) + tok.encode(rendered)
    assert split != tok.encode(before + rendered)
    # the boundary, specifically: a lone space then `<` instead of the single ` <` piece
    space_lt = tok.encode(" <")
    assert len(space_lt) == 1
    assert space_lt[0] in tok.encode(before + rendered)
    assert space_lt[0] not in split


def test_no_grounding_tokens_is_all_head():
    assert _split_at_grounding_tokens([("There are none.", False)]) == (
        [("There are none.", False)], [], [])


@pytest.mark.parametrize("swap", [False, True])
def test_per_point_supervise_normal_masks_only_those_points(swap):
    """A per-point `supervise_normal` masks the components of the unsupervised points only, whatever
    order the points arrive in (the formatter re-sorts them)."""
    pts = [((0, *P0, 0.1, 0.2, 0.3), True, 1), ((0, *P1, 0.4, 0.5, 0.6), False, 2)]
    if swap:
        pts = pts[::-1]
    pn = PointsNormal([c for c, _, _ in pts], label=None, supervise_normal=[s for _, s, _ in pts],
                      flags=[f for _, _, f in pts])
    segments = _fmt()(pn, _mm()).tokens.segments
    masked = "".join(t for t, m in segments if m)
    kept = "".join(t for t, m in segments if not m)
    assert "0.4000 0.5000 0.6000" in masked and "0.1000" not in masked
    assert "0.1000 0.2000 0.3000" in kept and " 2" in kept and " 1" in kept
