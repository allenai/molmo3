"""`Molmo3Config.embed_location`: feeding the emitted within-patch location back into the sequence.

A point is addressed at three widening levels -- `<|POINT_PATCH|>` (pooled patch), `<|POINT_SUBPATCH|>`
(ViT patch) and `<|POINT_LOC|>` (a `patch_location**2` sub-cell inside it). The first two are chosen by
matching against image features, so the chosen FEATURE is added to the next token's embedding. The
third has no feature to add -- the ViT's finest unit is the ViT patch -- so it is a pure classifier
(`loc_q`), and before this flag its choice was written to the output and never fed back. The effective
inbound resolution therefore stopped at the ViT patch while the outbound one was a sub-cell.

`embed_location` closes that with an `nn.Embedding(n_locations, d_model)` added at the token AFTER
`<|POINT_LOC|>` -- which, for `points3d`, is the position that predicts the distance.

`_reset_point_predictors` zero-initializes embeddings, so switching the flag on is a no-op at step 0
and a checkpoint keeps its behaviour while learning to use the new channel.
"""
from dataclasses import replace

import numpy as np
import pytest
from omegaconf import OmegaConf
import torch

from olmo.models.molmo3.molmo3 import Molmo3, Molmo3Config
from olmo.models.molmo3.molmo3_grounding_formatter import Molmo3GroundingPreprocessor, PointLabel

from .test_dynamic_resolution_molmo3 import small_model_config

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

PATCH_LOCATION = 4
N_LOCATIONS = PATCH_LOCATION ** 2

POINTS = np.array([[15.0, 30.0], [40.0, 70.0], [80.0, 20.0]])
# point_to_depth and 3d_pointing, each with a measurable/unmeasurable mix, plus the two masked
# (`supervise_depth=False`) shapes fake_3dpoints uses and the empty-answer path.
CASES = {
    "point_to_depth": dict(points=POINTS, dists=np.array([5.2, 3.0, -1.0]),
                           style="point_to_depth"),
    "3d_pointing": dict(label="cat", points=POINTS, dists=np.array([5.2, 3.0, -1.0]),
                        style="3d_pointing"),
    "fake_3dpoints_masked": dict(label="cat", points=POINTS, dists=np.array([5.2, 3.0, 7.1]),
                                 style="3d_pointing", supervise_depth=False),
    "all_unmeasurable_masked": dict(label="cat", points=POINTS, dists=np.array([-1.0, -1.0, -1.0]),
                                    style="3d_pointing", supervise_depth=False),
    "empty": dict(label="cat", points=np.zeros((0, 2)), dists=np.zeros((0,)),
                  style="3d_pointing"),
    "2d_pointing": dict(question="point to the cat", label="cat", points=POINTS,
                        style="pointing"),
}


def _config(embed_location):
    """The multi-crop (sdpa) variant, so this runs without flash attention.

    The input-point settings are pinned to their legacy values: this file tests `embed_location`
    with text-rendered questions.
    """
    config = small_model_config("overlap-and-resize-c2")
    return replace(
        config, patch_location=PATCH_LOCATION, embed_location=embed_location,
        mm_preprocessor=replace(
            config.mm_preprocessor,
            grounding=Molmo3GroundingPreprocessor(
                include_point_number="no_space_id_last", dist_scale="m",
                input_points_as_patches=False, input_points_eop=False)))


def _image(seed=0):
    return np.random.RandomState(seed).randint(64, 192, (300, 200, 3)).astype(np.uint8)


def _batch(config, case, for_inference=False):
    preprocessor = config.build_preprocessor(
        for_inference=for_inference, is_training=not for_inference, max_seq_len=1024)
    example = dict(CASES[case], point_scale=100, clip_points=True, image=_image())
    out = preprocessor(example, rng=np.random.RandomState(1))
    collator = config.build_collator(
        preprocessor.get_output_shapes(), pad_mode="to_max", include_metadata=False)
    batch = collator([dict(out)])
    batch.pop("n_truncated", None)
    return preprocessor, batch


def _cuda(batch):
    return {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}


def _model(config, seed=0):
    torch.manual_seed(seed)
    model = config.build_model(device=None)
    model.reset_parameters()
    return model.cuda()


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def test_on_by_default_and_allocated_when_on():
    """Default ON, since `input_points_as_patches` -- also on by default -- needs it to read the
    sub-cell of a given point. A config saved before the flag existed does not carry it, so the
    legacy hook has to put `False` back rather than allocating a module the checkpoint has no
    weights for."""
    assert small_model_config("overlap-and-resize-c2").embed_location is True
    # unstructured, so the key can be removed the way an old saved config simply lacks it
    legacy = OmegaConf.create(OmegaConf.to_container(
        OmegaConf.structured(small_model_config("overlap-and-resize-c2")), resolve=True))
    del legacy["embed_location"]
    assert Molmo3Config.update_legacy_settings(legacy).embed_location is False
    off = _config(False).build_model(device=None)
    assert off.build_location_embeddings is None, "nothing should be allocated when off"
    on = _config(True).build_model(device=None)
    assert on.build_location_embeddings.weight.shape == (
        N_LOCATIONS, _config(True).llm.d_model)


def test_the_new_module_joins_the_pointing_group_and_is_zero_initialized():
    """`get_pointing_modules` drives both the parameter grouping and `_reset_point_predictors`, which
    zero-inits embeddings -- that zero is what makes turning the flag on a no-op at step 0."""
    model = _config(True).build_model(device=None)
    model.reset_parameters()
    assert model.build_location_embeddings in list(model.get_pointing_modules())
    assert (model.build_location_embeddings.weight == 0).all()


@needs_cuda
def test_switching_it_on_does_not_change_a_loaded_checkpoint():
    """Allocating a module shifts the init RNG stream, so two fresh models differ everywhere. What
    matters is the flag applied to the SAME weights: with the embedding at zero the logits must be
    bit-identical, and only differ once it holds something."""
    off, on = _model(_config(False)).eval(), _model(_config(True)).eval()
    _, batch = _batch(_config(False), "point_to_depth")
    batch = _cuda(batch)

    def logits(model):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return model(**batch).logits.float().clone()

    missing, unexpected = on.load_state_dict(off.state_dict(), strict=False)
    assert list(missing) == ["build_location_embeddings.weight"] and not list(unexpected)
    assert (on.build_location_embeddings.weight == 0).all()
    assert torch.equal(logits(off), logits(on)), "a zero embedding must perturb nothing"

    with torch.no_grad():
        on.build_location_embeddings.weight.normal_(0, 0.02)
    assert not torch.equal(logits(off), logits(on)), "a filled embedding must reach the LM"


# ---------------------------------------------------------------------------
# The two selections that have to agree
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", list(CASES))
def test_the_injected_count_matches_the_token_count(case):
    """`forward` picks the values from `point_labels` but the positions from the token ids, so the two
    have to line up. They come from different places, so a mismatch is possible in principle -- and
    the `+=` would either raise or, worse, land the wrong location on the wrong point."""
    config = _config(True)
    preprocessor, batch = _batch(config, case)
    loc_id = preprocessor.tokenizer.encode("<|POINT_LOC|>")[0]

    is_loc = batch["input_ids"] == loc_id
    after_loc = torch.nn.functional.pad(is_loc[:, :-1], [1, 0])
    labels = batch["point_labels"]
    valid = labels[labels[:, :, -1] >= 0]
    n_values = int((valid[:, 2] >= 0).sum())

    assert n_values == int(after_loc.sum()) == int(is_loc.sum())


# ---------------------------------------------------------------------------
# Training forward
# ---------------------------------------------------------------------------

@needs_cuda
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("embed_location", [False, True])
def test_forward_and_backward(embed_location, case):
    """Every depth/pointing answer shape has to survive the flag, including the masked ones -- masking
    sets loss WEIGHTS while this adds an input EMBEDDING, so the two are independent by construction
    and this pins that they stay so."""
    config = _config(embed_location)
    _, batch = _batch(config, case)
    model = _model(config).train()
    out = None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(**_cuda(batch))
    out.logits.float().mean().backward()

    assert out.logits.shape[0] == batch["input_ids"].numel()
    if not embed_location:
        return
    grad = model.build_location_embeddings.weight.grad
    n_points = len(CASES[case]["points"])
    rows = 0 if grad is None else int((grad.abs().sum(-1) > 0).sum())
    # one row per distinct sub-cell the answer's points fell in, so at most one per point
    assert rows <= n_points
    assert (rows > 0) == (n_points > 0), f"expected {n_points} points to reach the embedding"


@needs_cuda
def test_it_lands_after_the_loc_token_and_never_on_it():
    """Where it lands is the whole correctness question. `<|POINT_LOC|>`'s own position is where
    `loc_q` PREDICTS the location, so adding the answer's embedding there would leak the label into
    its own classifier -- and inference cannot reproduce it, since the location is not known yet at
    that position. The value must reach the NEXT token, which for `points3d` is the one that predicts
    the distance.

    Observed on the embeddings themselves (`transformer.emb_drop` runs right after the injections),
    by changing only the location column and seeing which rows move.
    """
    config = _config(True)
    preprocessor, batch = _batch(config, "point_to_depth")
    loc_id = preprocessor.tokenizer.encode("<|POINT_LOC|>")[0]
    is_loc = (batch["input_ids"] == loc_id)[0]
    assert is_loc.sum() == len(CASES["point_to_depth"]["points"])

    model = _model(config).eval()
    with torch.no_grad():  # zero would make every location identical
        model.build_location_embeddings.weight.normal_(0, 1.0)

    captured = []
    model.transformer.emb_drop.register_forward_hook(
        lambda _m, _i, out: captured.append(out.detach().float().clone()))

    def embeddings(location_column):
        labels = batch["point_labels"].clone()
        valid = labels[:, :, 2] >= 0
        labels[:, :, 2][valid] = location_column
        captured.clear()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            model(**_cuda(dict(batch, point_labels=labels)))
        return captured[0][0]

    moved = (embeddings(0) - embeddings(N_LOCATIONS - 1)).abs().sum(-1) > 0
    expected = torch.nn.functional.pad(is_loc[:-1], [1, 0]).to(moved.device)
    assert torch.equal(moved, expected), (
        f"the location reached rows {moved.nonzero().flatten().tolist()}, "
        f"expected {expected.nonzero().flatten().tolist()} (one past each <|POINT_LOC|>)")
    assert not (moved & is_loc.to(moved.device)).any(), \
        "the location leaked into the position that predicts it"


# ---------------------------------------------------------------------------
# Generation (the `doing_inference` branch, fixed in b47a28cc)
# ---------------------------------------------------------------------------

@needs_cuda
@pytest.mark.parametrize("embed_location", [False, True])
def test_generate_feeds_the_emitted_location_back(embed_location):
    """The decode path reads `point_labels[mask, 0, 2]`, whose shape differs from the training path's
    (`[batch, 1, 6]`, one row per sequence). Getting that wrong raises rather than silently
    misbehaving, so the guard is to actually emit a point and step past it.

    Random weights will not emit a point on their own, so `<|POINT_PATCH|>` and `<|POINT_SUBPATCH|>`
    are forced for two steps; `generate` forces `<|POINT_LOC|>` after a subpatch by itself.
    """
    config = _config(embed_location)
    preprocessor, batch = _batch(config, "2d_pointing", for_inference=True)
    model = _model(config).eval()

    seen = []
    if model.build_location_embeddings is not None:
        inner = model.build_location_embeddings.forward
        model.build_location_embeddings.forward = \
            lambda ix: (seen.append(ix.detach().cpu().numpy().copy()), inner(ix))[1]

    original, state = Molmo3.forward, {"calls": 0}

    def forced(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        state["calls"] += 1
        if getattr(out, "logits", None) is not None:
            if state["calls"] == 1:
                out.logits[:, -1, self.point_patch_id] = 1e6
            elif state["calls"] == 2:
                out.logits[:, -1, self.point_subpatch_id] = 1e6
        return out

    Molmo3.forward = forced
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(_cuda(batch), max_steps=6)
    finally:
        Molmo3.forward = original

    tokens = out.token_ids[0, 0].cpu().tolist()
    assert tokens[:3] == [model.point_patch_id, model.point_subpatch_id, model.point_loc_id], \
        f"the forced point triple did not come out: {tokens[:3]}"

    if not embed_location:
        assert seen == []
        return
    used = [int(x) for a in seen for x in np.atleast_1d(a).ravel()]
    assert len(used) == 1, f"expected the one emitted location to be fed back, got {used}"
    assert 0 <= used[0] < N_LOCATIONS


# ---------------------------------------------------------------------------
# ptpatch: a GIVEN point routed through the patch tokens
# ---------------------------------------------------------------------------

def _ptpatch_config(embed_location=True):
    base = _config(embed_location)
    return replace(base, mm_preprocessor=replace(
        base.mm_preprocessor,
        grounding=replace(base.mm_preprocessor.grounding, input_points_as_patches=True)))


def test_ptpatch_requires_embed_location():
    """Without `embed_location` the query's sub-cell is emitted and then never read on the way in, so
    the point would be addressed no finer than its ViT patch -- coarser than the text form it replaced.
    Refuse the combination rather than train a quietly degraded arm."""
    _ptpatch_config(embed_location=True).build_preprocessor(
        for_inference=False, is_training=True, max_seq_len=1024)  # the supported pairing builds
    with pytest.raises(AssertionError, match="embed_location"):
        _ptpatch_config(embed_location=False).build_preprocessor(
            for_inference=False, is_training=True, max_seq_len=1024)


def test_ptpatch_prompt_tokens_carry_no_loss():
    """The question's point tokens condition the answer; they are not a target. `loss_masks` zeroes them
    because they sit in the prompt, and the `point_labels` weight column zeroes them again."""
    config = _ptpatch_config()
    preprocessor, _ = _batch(config, "point_to_depth")
    out = preprocessor(dict(CASES["point_to_depth"], point_scale=100, clip_points=True,
                            image=_image()), rng=np.random.RandomState(1))
    patch_id = preprocessor.tokenizer.encode("<|POINT_PATCH|>")[0]
    ids, loss = np.asarray(out["input_tokens"]), np.asarray(out["loss_masks"])
    labels = out["point_labels"]

    is_point = labels[:, -1] == PointLabel.patch
    prompt, answer = is_point & (labels[:, 3] == 0), is_point & (labels[:, 3] == 1)
    assert prompt.sum() == len(CASES["point_to_depth"]["points"]), "one prompt row per queried point"
    assert answer.sum() == len(CASES["point_to_depth"]["points"]), "one answer row each"
    # prompt <|POINT_PATCH|> tokens have no loss; the answer's do
    n_prompt = int(prompt.sum())
    assert (loss[ids == patch_id][:n_prompt] == 0).all()
    assert (loss[ids == patch_id][n_prompt:n_prompt + int(answer.sum())] > 0).all()


@needs_cuda
def test_ptpatch_puts_the_image_feature_on_the_prompt_tokens():
    """What the flag is for. Changing which patch the QUESTION names has to move the prompt-side
    embeddings, at the same offsets the answer side uses: the pooled feature onto `<|POINT_SUBPATCH|>`,
    the ViT sub-patch feature onto `<|POINT_LOC|>`, the sub-cell onto the token after it.
    """
    config = _ptpatch_config()
    preprocessor, batch = _batch(config, "point_to_depth")
    model = _model(config).eval()
    with torch.no_grad():
        model.build_location_embeddings.weight.normal_(0, 1.0)

    captured = []
    model.transformer.emb_drop.register_forward_hook(
        lambda _m, _i, out: captured.append(out.detach().float().clone()))

    def embeddings(labels):
        captured.clear()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            model(**_cuda(dict(batch, point_labels=labels)))
        return captured[0][0]

    base = batch["point_labels"]
    reference = embeddings(base)
    prompt_rows = [i for i in range(base.shape[1])
                   if base[0, i, -1] >= 0 and base[0, i, 3] == 0]
    assert prompt_rows, "no prompt-side point rows were emitted"

    for column in (0, 1, 2):
        labels = base.clone()
        for row in prompt_rows:
            labels[0, row, column] = (labels[0, row, column] + 1) % (
                N_LOCATIONS if column == 2 else 5)
        moved = ((embeddings(labels) - reference).abs().sum(-1) > 0).cpu()
        assert moved.any(), f"the question's column {column} reached nothing"
        # every position it moved must be a prompt position, never the answer's
        loss = batch["loss_masks"][0]
        assert (loss[moved] == 0).all(), \
            f"column {column} changed a supervised position; the question must only condition"
