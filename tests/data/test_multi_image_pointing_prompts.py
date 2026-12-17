"""The PixMoMultiPoint prompt path draws on the image-set phrasings when it asks about all images."""
import numpy as np

from olmo.data.data_formatter import DataFormatter, MULTI_IMAGE_POINTING_PROMPTS, GENERAL_PROMPTS_V1
from olmo.message import Points

EXAMPLE = dict(
    style="multi_image_pointing",
    labels=["dog", "dog", "dog"],
    normalized_labels=["dog", "dog", "dog"],
    points=[[dict(x=10.0, y=20.0)], [dict(x=30.0, y=40.0), dict(x=50.0, y=60.0)], [dict(x=70.0, y=80.0)]],
    point_scale=100,
    clip_points=True,
)


def _prompts(n=1500):
    formatter = DataFormatter(prompt_templates="uber_model_v2", system_prompt="none")
    out = []
    for seed in range(n):
        question, answer = formatter.format_multi_points(dict(EXAMPLE), np.random.RandomState(seed))
        out.append((question, answer))
    return out


def test_image_set_phrasings_are_used_for_all_images():
    new_bank = {t.format(label="dog") for t in MULTI_IMAGE_POINTING_PROMPTS}
    old_bank = {t.format(label="dog") for t in GENERAL_PROMPTS_V1["pointing"]}
    seen_new = seen_old = seen_subset = 0
    for question, answer in _prompts():
        if question in new_bank:
            seen_new += 1
            # An image-set phrasing asks about every image, so the answer covers all three
            points = [x for x in answer.multi_modal if isinstance(x, Points)][0]
            assert {int(c[0]) for c in points.coordinates} == {0, 1, 2}, question
        elif question in old_bank:
            seen_old += 1
        else:
            seen_subset += 1
            assert "image_" in question or "all images" in question, question
    # All-images is drawn 1/3 * 1/2 of the time for three images, then split over the two banks
    assert seen_new > 10 and seen_old > 10 and seen_subset > 100, (seen_new, seen_old, seen_subset)


def test_subset_draw_can_cover_every_image():
    """`randint` is exclusive at the top; the draw has to be able to pick all the images"""
    questions = [q for q, _ in _prompts()]
    assert any("all images" in q for q in questions)
    assert any(q.count("image_") == 3 for q in questions)
