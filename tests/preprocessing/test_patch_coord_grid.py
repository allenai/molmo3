import pytest

from olmo.preprocessing.preprocessor_utils import patch_coord_grid


@pytest.mark.parametrize("patch_location,expected", [
    (None, (3, 4)),      # no sub-cell level: the ViT patch itself is the floor
    (0, (3, 4)),
    ("3x3", (9, 12)),
    (3, (9, 12)),
    (4, (12, 16)),
])
def test_patch_coord_grid(patch_location, expected):
    """`(cells_x, cells_y)` from a `(rows, cols)` ViT grid -- note the axes swap."""
    assert patch_coord_grid((4, 3), patch_location) == expected
    assert patch_coord_grid(None, patch_location) is None
