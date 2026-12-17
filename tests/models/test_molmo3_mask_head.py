"""The two pieces of the mask head that shape a mask beyond its own patch.

`SubpatchConv` lets a subpatch key see its neighbours before the location logits are read off it;
`MaskAffinity` + `diffuse_mask` couple neighbouring location decisions after the fact. Both are
zero-initialised, so a checkpoint trained without them is unchanged until they learn something.
"""
import torch

from olmo.models.molmo3.molmo3_mask_modules import (
    MaskAffinity, SubpatchConv, diffuse_mask)


def test_subpatch_conv_is_a_no_op_until_trained():
    conv = SubpatchConv(8, 8, 3)
    conv.reset_parameters()
    feats = torch.randn(2, 2 * 5 * 5, 8)                  # 2 crops of a 5x5 ViT grid
    assert float(conv(feats, 5, 5).abs().max()) == 0.0

def test_subpatch_conv_gives_each_patch_its_neighbours():
    """The point of the change: a patch's output must depend on the patches around it."""
    conv = SubpatchConv(4, 4, 3)
    conv.reset_parameters()
    torch.nn.init.normal_(conv.conv.weight, 0, 0.5)       # off the zero-init no-op
    feats = torch.zeros(1, 25, 4)
    base = conv(feats, 5, 5)
    feats[0, 12] = 1.0                                    # centre of the 5x5 grid
    moved = (conv(feats, 5, 5) - base).abs().sum(-1) > 1e-6
    got = set(torch.nonzero(moved[0]).flatten().tolist())
    assert got == {6, 7, 8, 11, 12, 13, 16, 17, 18}, got  # exactly the 3x3 around it

def test_subpatch_conv_does_not_leak_between_crops():
    conv = SubpatchConv(4, 4, 3)
    conv.reset_parameters()
    torch.nn.init.normal_(conv.conv.weight, 0, 0.5)
    feats = torch.zeros(1, 50, 4)                         # two 5x5 crops back to back
    base = conv(feats, 5, 5)
    feats[0, 24] = 1.0                                    # last patch of crop 0
    moved = (conv(feats, 5, 5) - base).abs().sum(-1) > 1e-6
    assert not moved[0, 25:].any(), "a crop must not see into the next one"

def test_diffusion_is_a_no_op_with_zero_weights():
    mask = torch.randn(2, 3, 8, 8)
    assert float((diffuse_mask(mask, torch.zeros(2, 8, 8, 8), 2) - mask).abs().max()) == 0.0

def test_diffusion_reaches_exactly_the_eight_neighbours():
    mask = torch.zeros(1, 1, 5, 5)
    mask[0, 0, 2, 2] = 1.0
    moved = (diffuse_mask(mask, torch.full((1, 8, 5, 5), 1.0), 1) - mask).abs()[0, 0] > 1e-9
    got = {tuple(x) for x in torch.nonzero(moved).tolist()}
    assert got == {(r, c) for r in (1, 2, 3) for c in (1, 2, 3)}, got

def test_diffusion_does_not_wrap_around_an_edge():
    mask = torch.zeros(1, 1, 5, 5)
    mask[0, 0, 2, 4] = 1.0                      # right edge
    moved = (diffuse_mask(mask, torch.full((1, 8, 5, 5), 1.0), 1) - mask).abs()[0, 0] > 1e-9
    assert not moved[:, 0].any(), "diffusion wrapped to the far side of the row"

def test_affinity_is_zero_at_init_but_still_trains():
    aff = MaskAffinity(4, 16)
    aff.reset_parameters()
    feats = torch.randn(1, 2 * 5 * 5, 4)
    weights = aff(feats, 5, 5)
    assert tuple(weights.shape) == (2, 8, 20, 20)
    assert float(weights.abs().max()) == 0.0
    # zero weights are a no-op, yet the gradient to the head is not zero
    diffuse_mask(torch.randn(2, 2, 20, 20), weights, 1).sum().backward()
    assert float(aff.conv.weight.grad.abs().sum()) > 0
