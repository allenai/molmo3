"""A point list is an INPUT because it sits in a question, not because a flag says so.

`as_input` used to carry this, set by hand at three dataset sites and readable nowhere else, so a
question built without it silently trained the model to answer its own prompt. The message role
already says which side a grounding is on, so the preprocessor derives it.

Role alone is not enough, though: only `Points`/`Points3D`/`PointsNormal` ever carried the
distinction. A `Segmentation` or the `VideoPoints` tracking query that `format_video_point_track`
puts in a PROMPT never had the flag and so took the answer path; a bare role check would reroute
them into the point text renderer. Hence the type gate, which the last test here pins.
"""
import numpy as np
import pytest

from olmo.message import (Points, InterleavedText, UserMessage,
                          AssistantMessage, MessageTree, PLACEHOLDER, ImageMsg, VideoPoints,
                          Segmentation)
from tests.models.test_molmo3_embed_location import _config, _ptpatch_config, _image


def _render(cfg, message):
    pre = cfg.build_preprocessor(for_inference=False, is_training=True, max_seq_len=2048)
    tok = pre.tokenize_messages(MessageTree(prefix=[message], branches=[]),
                                np.random.RandomState(0), [])
    out = []
    for m in tok.prefix:
        for part in m.tokenized:
            out.append(part.tokens if isinstance(part.tokens, str)
                       else pre.tokenizer.decode(part.tokens))
    return "".join(out)


PTS = [(0, 40.0, 60.0)]


def _body(label):
    return InterleavedText(f"{PLACEHOLDER} {PLACEHOLDER}",
                           [ImageMsg(_image()), Points(PTS, label, 100)])


def test_a_point_in_a_question_renders_as_text_digits():
    """Default config: the question's point must be plain coordinates, the answer's patch tokens."""
    cfg = _config(embed_location=True)
    q = _render(cfg, UserMessage(_body(None)))
    a = _render(cfg, AssistantMessage(_body("cat")))
    assert "<|POINT_PATCH|>" not in q and '<points coords="' in q, q[-120:]
    assert "<|POINT_PATCH|>" in a, a[-120:]


def test_under_input_points_as_patches_a_question_takes_the_input_path():
    """The flag renders a question's point as the same triple, but still via the INPUT path: no
    trailing end-of-points patch and no closing tag, which is what separates it from an answer."""
    cfg = _ptpatch_config(embed_location=True)
    q = _render(cfg, UserMessage(_body(None)))
    a = _render(cfg, AssistantMessage(_body("cat")))
    assert q.endswith('<|POINT_LOC|>1">'), q[-60:]
    assert a.endswith('<|POINT_PATCH|>">cat</points>'), a[-60:]


def _fmt_and_mm():
    return (_ptpatch_config(embed_location=True).mm_preprocessor.grounding,
            [dict(vit_patch_mapping=np.arange(9).reshape(3, 3),
                  token_pooling=np.arange(9).reshape(9, 1), image_size=(300, 300))])


def _attempt(fmt, grounding, mm, is_answer):
    """Outcome including the exception type, since some kinds need video metadata to render."""
    try:
        return ("ok", str(fmt(grounding, mm, is_answer)))
    except Exception as e:
        return ("raised", type(e).__name__)


def test_a_tracking_query_dispatches_the_same_either_way():
    """`VideoPoints` never carried the input/answer distinction, and `format_video_point_track` puts
    one in a PROMPT, so the type gate has to leave it on the answer path."""
    fmt, mm = _fmt_and_mm()
    grounding = VideoPoints(coordinates=[(0, 0.0, 40.0, 60.0)], label="cat", scale=100)
    assert _attempt(fmt, grounding, mm, True) == _attempt(fmt, grounding, mm, False)


def test_a_segmentation_cannot_be_a_question():
    """A question has nothing to segment, and routing one here would run the mask encoder over it.
    Refused rather than rendered -- the branch says so itself."""
    fmt, mm = _fmt_and_mm()
    grounding = Segmentation(masks=[np.zeros((300, 300), np.uint8)], label="x")
    with pytest.raises(AssertionError, match="only be outputs"):
        fmt(grounding, mm, False)
    # An answer has to get PAST that gate. Whether the mask encoder then succeeds is a different
    # question -- this fixture's 3x3 patch grid is too small for it, which is not what is under test.
    try:
        fmt(grounding, mm, True)
    except AssertionError as e:
        assert "only be outputs" not in str(e), "the gate must not reject an answer"
    except Exception:
        pass
