"""Unit tests for generation_evaluator._render_message_text point-token splice."""
from olmo.eval.generation_evaluator import _render_message_text
from olmo.message import PLACEHOLDER, DoPoints, InterleavedText, Points


def test_empty_points_render_empty_string():
    # An empty (abstained) grounding must render "" -- not a literal PLACEHOLDER.
    msg = InterleavedText(f"answer: {PLACEHOLDER}", multi_modal=[Points([], label=None)])
    out = _render_message_text(msg, {"mm_metadata": []})
    assert out == "answer: " and PLACEHOLDER not in out


def test_unrenderable_points_keep_placeholder():
    # Missing image_size => un-renderable => keep PLACEHOLDER so it surfaces as a parse failure.
    msg = InterleavedText(f"answer: {PLACEHOLDER}", multi_modal=[Points([(0, 50.0, 50.0)], label=None)])
    out = _render_message_text(msg, {"mm_metadata": []})
    assert out == f"answer: {PLACEHOLDER}"


def test_dopoints_render_location_motion_and_label():
    msg = InterleavedText(f"Press the {PLACEHOLDER}, then pull the {PLACEHOLDER}.", multi_modal=[
        DoPoints([(0, 50.0, 25.0, 0.0, 0.0, 1.0)], label="treble key"),
        DoPoints([(0, 150.0, 100.0, None, None, None)], label="body")])
    out = _render_message_text(msg, {"mm_metadata": [{"image_size": (200, 100)}]})
    assert out == ('Press the <dopoint x="25.0" y="25.0" dx="0.00" dy="0.00" dz="1.00" label="treble key">, '
                   'then pull the <dopoint x="75.0" y="100.0" motion="none" label="body">.')
