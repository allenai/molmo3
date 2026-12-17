"""Tests for the SA-Co v5 scorer: the point/mask code path, the subsampling correction, and the
confidence-conditioned metrics."""
import numpy as np
import pytest
from pycocotools import mask as mask_utils

from olmo.eval.saco_v5_evaluator import GroundingEvaluatorV5, _auc, _f1
from olmo.message import InterleavedText, Points, Segmentation

H = W = 32


def rle(y0, y1, x0, x1):
    m = np.zeros([H, W], dtype=np.uint8)
    m[y0:y1, x0:x1] = 1
    return mask_utils.encode(np.asfortranarray(m))


def anns(*masks):
    return [{"segmentation": m, "iscrowd": 0} for m in masks]


def meta(subset="all", a=(), b=None, c=None, pos_rate=1.0, neg_rate=1.0, n_pos=None):
    b = a if b is None else b
    c = a if c is None else c
    if n_pos is None:
        n_pos = sum(1 for x in (a, b, c) if len(x) > 0)
    return dict(subset=subset, annotations=dict(a=list(a), b=list(b), c=list(c)),
                image_size=(W, H), n_annotators_positive=n_pos,
                positive_sample_rate=pos_rate, negative_sample_rate=neg_rate)


def msg_points(pts, confidence=None):
    p = Points(coordinates=[(0, float(x), float(y)) for x, y in pts], confidence=confidence)
    return InterleavedText("<|PLACEHOLDER|>", [p])


def msg_masks(masks, confidence=None):
    return InterleavedText("<|PLACEHOLDER|>",
                           [Segmentation(masks=list(masks), confidence=confidence)])


def run(messages, metadatas, **kw):
    ev = GroundingEvaluatorV5(**kw)
    return ev(metadatas, {"messages": messages}, None)


def test_missing_sample_rates_is_an_error_not_a_silent_bias():
    gt = anns(rle(4, 12, 4, 12))
    bare = {k: v for k, v in meta(a=gt).items()
            if k not in ("positive_sample_rate", "negative_sample_rate")}
    with pytest.raises(ValueError, match="sample_rate"):
        run([msg_points([(6, 6)])], [bare])
    got = run([msg_points([(6, 6)])], [bare], require_sample_rates=False)
    assert got["is_present_acc"] == pytest.approx(1.0)


def test_mixed_rates_within_a_subset_are_weighted_per_example():
    """Two negatives drawn at different rates must not be collapsed to one factor."""
    gt = anns(rle(4, 12, 4, 12))
    messages = [msg_points([(6, 6)]), msg_points([(6, 6)]), msg_points([])]
    metas = [meta(a=gt),
             meta(a=[], neg_rate=1.0),      # a false positive counted once
             meta(a=[], neg_rate=0.01)]     # a true negative standing for 100
    got = run(messages, metas)
    assert got["il_fp"] == pytest.approx(1.0)          # raw cells stay raw
    assert got["il_tn"] == pytest.approx(1.0)
    # corrected cells are tp=1, fn=0, fp=1, tn=100 -> 100/sqrt(2*1*101*100)
    assert got["IL_MCC"] == pytest.approx(100 / (2 * 1 * 101 * 100) ** 0.5)
    # collapsing both negatives to one rate would have given 1/sqrt(2*1*2*1) = 0.5
    flat = run(messages, [dict(m, negative_sample_rate=1.0) for m in metas])
    assert flat["IL_MCC"] == pytest.approx(0.5)


def test_f1_helper_edges():
    assert _f1(0, 0, 0) == 1.0          # correctly silent
    assert _f1(2, 0, 0) == 0.0          # pointed at nothing
    assert _f1(0, 2, 0) == 0.0          # missed everything
    assert _f1(2, 2, 2) == 1.0
    assert _f1(4, 2, 2) == pytest.approx(2 / 3)


def test_points_score_through_the_mask_path():
    """A point inside the GT mask matches; one outside does not. Needs a ~0 IoU threshold."""
    gt = anns(rle(4, 12, 4, 12))
    inside = run([msg_points([(6, 6)])], [meta(a=gt)])
    outside = run([msg_points([(30, 30)])], [meta(a=gt)])
    assert inside["f1"] == pytest.approx(1.0)
    assert outside["f1"] == pytest.approx(0.0)


def test_points_need_the_low_threshold():
    """At the segmentation threshold a one-pixel mask never matches, which is why pointing
    needs is_segmentation=False."""
    gt = anns(rle(4, 12, 4, 12))
    got = run([msg_points([(6, 6)])], [meta(a=gt)], is_segmentation=True)
    assert got["f1"] == pytest.approx(0.0)


def test_masks_use_iou_matching():
    gt = anns(rle(4, 12, 4, 12))
    exact = run([msg_masks([rle(4, 12, 4, 12)])], [meta(a=gt)], is_segmentation=True)
    poor = run([msg_masks([rle(20, 24, 20, 24)])], [meta(a=gt)], is_segmentation=True)
    assert exact["f1"] == pytest.approx(1.0)
    assert poor["f1"] == pytest.approx(0.0)


def test_oracle_scores_a_refusal_against_the_empty_annotator():
    """SA-Co's oracle (sam3 `_select_best_scoring`) prefers a ground truth that is empty when the
    prediction is too, so agreeing with an annotator who saw nothing is a correct absence."""
    gt = anns(rle(4, 12, 4, 12))
    m = meta(a=gt, b=[], c=[])          # 1 of 3 annotators saw something
    assert m["n_annotators_positive"] == 1

    got = run([msg_points([])], [m])
    assert (got["n_positive"], got["n_negative"]) == (0.0, 1.0)   # scored as a negative
    assert got["il_tn"] == pytest.approx(1.0)

    strict = run([msg_points([])], [m], oracle_annotator=False)
    assert (strict["n_positive"], strict["n_negative"]) == (1.0, 0.0)
    assert strict["il_fn"] == pytest.approx(1.0)
    assert strict["f1"] == pytest.approx(0.0)


def test_debiasing_follows_the_sampled_class_not_the_oracle_label():
    """The example was DRAWN from the positive pool, so it carries the positive rate even when
    the oracle ends up scoring it as a negative."""
    gt = anns(rle(4, 12, 4, 12))
    m = meta(a=gt, b=[], c=[], pos_rate=0.5, neg_rate=0.1)
    got = run([msg_points([])], [m])
    assert got["n_negative"] == 1.0                     # the oracle scored it as a negative...
    # ...but the weight came from the positive pool it was drawn from: 1/0.5 = 2, not 1/0.1 = 10
    assert got["negative_sample_rate"] == pytest.approx(0.5)


def test_best_annotator_is_used_for_a_positive():
    """Scored against whichever non-empty annotator likes the prediction most."""
    m = meta(a=anns(rle(20, 24, 20, 24)), b=anns(rle(4, 12, 4, 12)), c=[])
    got = run([msg_points([(6, 6)])], [m])
    assert got["f1"] == pytest.approx(1.0)


def test_presence_accuracies_are_within_class():
    gt = anns(rle(4, 12, 4, 12))
    messages = [msg_points([(6, 6)]), msg_points([]), msg_points([(6, 6)]), msg_points([])]
    metas = [meta(a=gt), meta(a=gt), meta(a=[]), meta(a=[])]   # pos hit, pos miss, neg FP, neg TN
    got = run(messages, metas)
    assert got["is_present_acc"] == pytest.approx(0.5)
    assert got["is_absent_acc"] == pytest.approx(0.5)
    assert got["classification_acc"] == pytest.approx(0.5)
    assert got["J"] == pytest.approx(0.0)
    assert (got["il_tp"], got["il_fn"], got["il_fp"], got["il_tn"]) == (1.0, 1.0, 1.0, 1.0)


def _population(n_pos, n_neg, sens, spec, seed=0):
    """Messages/metadata for a synthetic population with known sensitivity and specificity."""
    rng = np.random.RandomState(seed)
    gt = anns(rle(4, 12, 4, 12))
    messages, metas = [], []
    for _ in range(n_pos):
        hit = rng.rand() < sens
        messages.append(msg_points([(6, 6)] if hit else []))
        metas.append(meta(a=gt))
    for _ in range(n_neg):
        quiet = rng.rand() < spec
        messages.append(msg_points([] if quiet else [(6, 6)]))
        metas.append(meta(a=[]))
    return messages, metas


def test_correction_recovers_the_full_population_mcc():
    """Subsampling negatives inflates IL_MCC; scaling the class back undoes it."""
    n_pos, n_neg, keep = 400, 4000, 400
    messages, metas = _population(n_pos, n_neg, sens=0.75, spec=0.9)
    full = run(messages, metas)

    sub_msg = messages[:n_pos] + messages[n_pos:n_pos + keep]
    rate = keep / n_neg
    sub_meta = ([meta(a=anns(rle(4, 12, 4, 12)), neg_rate=rate) for _ in range(n_pos)]
                + [meta(a=[], neg_rate=rate) for _ in range(keep)])
    corrected = run(sub_msg, sub_meta)
    uncorrected = run(sub_msg, [dict(m, negative_sample_rate=1.0) for m in sub_meta])

    assert corrected["IL_MCC"] == pytest.approx(full["IL_MCC"], abs=0.05)
    # the bias being corrected: pi moves 0.09 -> 0.5, inflating MCC by ~0.15 in expectation
    assert uncorrected["IL_MCC"] > full["IL_MCC"] + 0.10
    # within-class rates never needed correcting in the first place
    assert corrected["is_present_acc"] == pytest.approx(full["is_present_acc"], abs=1e-9)
    assert corrected["is_absent_acc"] == pytest.approx(full["is_absent_acc"], abs=0.05)
    assert corrected["J"] == pytest.approx(full["J"], abs=0.05)


def test_the_applied_rates_are_reported():
    """They exist only in memory otherwise, so metrics.json could not be audited."""
    gt = anns(rle(4, 12, 4, 12))
    metas = [meta(a=gt, pos_rate=0.5), meta(a=[], neg_rate=0.25)]
    got = run([msg_points([(6, 6)]), msg_points([])], metas)
    assert got["positive_sample_rate"] == pytest.approx(0.5)
    assert got["negative_sample_rate"] == pytest.approx(0.25)


def test_sample_rates_argument_overrides_metadata():
    messages, metas = _population(50, 50, sens=0.8, spec=0.8)
    from_meta = run(messages, [dict(m, negative_sample_rate=0.25) for m in metas])
    from_arg = run(messages, metas,
                   subsets=["all"], sample_rates={"all": (1.0, 0.25)})
    assert from_arg["IL_MCC"] == pytest.approx(from_meta["IL_MCC"])


def test_confidence_below_threshold_is_scored_as_no_prediction():
    gt = anns(rle(4, 12, 4, 12))
    hi = run([msg_points([(6, 6)], confidence=0.9)], [meta(a=gt)])
    lo = run([msg_points([(6, 6)], confidence=0.1)], [meta(a=gt)])
    assert hi["is_present_acc"] == pytest.approx(1.0)
    assert lo["is_present_acc"] == pytest.approx(0.0)     # treated as a refusal
    assert lo["positive_f1"] == pytest.approx(1.0)        # ...but it did localise correctly


def test_positive_f1_ignores_the_confidence_threshold():
    gt = anns(rle(4, 12, 4, 12))
    got = run([msg_points([(6, 6)], confidence=0.2), msg_points([(6, 6)], confidence=0.9)],
              [meta(a=gt), meta(a=gt)])
    assert got["positive_f1"] == pytest.approx(1.0)     # both localised; the 0.2 is not applied
    assert got["positive_f1_n"] == 2.0
    # ...unlike f1, which does apply it
    assert got["f1"] == pytest.approx(0.5)


def test_positive_f1_needs_a_majority_of_annotators():
    """Population is fixed by the annotations, not by the model or a threshold."""
    gt = anns(rle(4, 12, 4, 12))
    msg = msg_points([(6, 6)], confidence=0.9)
    unanimous = run([msg], [meta(a=gt)])
    majority = run([msg], [meta(a=gt, b=gt, c=[])])
    minority = run([msg], [meta(a=gt, b=[], c=[])])
    assert unanimous["positive_f1_n"] == 1.0
    assert majority["positive_f1_n"] == 1.0             # 2 of 3 -> counted
    assert "positive_f1" not in minority                # 1 of 3 -> not counted

    strict = run([msg], [meta(a=gt, b=gt, c=[])],
                 min_positive_annotators=3)
    assert "positive_f1" not in strict


def test_positive_f1_falls_back_to_non_empty_for_single_gt_data():
    """PixMo has one ground truth, so a literal >=2 would select nothing."""
    got = run([msg_points([(6, 6)])], [pixmo_meta([rle(4, 12, 4, 12)])], require_sample_rates=False)
    assert got["positive_f1_n"] == 1.0
    assert got["positive_f1"] == pytest.approx(1.0)


def test_positive_f1_is_reported_without_confidence():
    gt = anns(rle(4, 12, 4, 12))
    got = run([msg_points([(6, 6)])], [meta(a=gt)])
    assert "positive_f1" in got and "presence_auc" not in got


def test_auc_is_prevalence_free():
    labels = np.array([True] * 20 + [False] * 20)
    scores = np.concatenate([np.linspace(0.6, 1.0, 20), np.linspace(0.0, 0.4, 20)])
    assert _auc(scores, labels) == pytest.approx(1.0)
    assert _auc(scores, ~labels) == pytest.approx(0.0)
    # dropping 3/4 of the negatives must not move it
    keep = np.concatenate([np.ones(20, bool), np.array([True] * 5 + [False] * 15)])
    assert _auc(scores[keep], labels[keep]) == pytest.approx(1.0)
    assert _auc(np.zeros(40), labels) == pytest.approx(0.5)   # all ties


def test_auc_reported_and_tracks_confidence_quality():
    gt = anns(rle(4, 12, 4, 12))
    messages = [msg_points([(6, 6)], confidence=0.9), msg_points([(6, 6)], confidence=0.8),
                msg_points([(6, 6)], confidence=0.2), msg_points([(6, 6)], confidence=0.1)]
    metas = [meta(a=gt), meta(a=gt), meta(a=[]), meta(a=[])]
    assert run(messages, metas)["presence_auc"] == pytest.approx(1.0)


def test_per_subset_keys_and_mean():
    gt = anns(rle(4, 12, 4, 12))
    messages = [msg_points([(6, 6)]), msg_points([])]
    metas = [meta(subset="x", a=gt), meta(subset="y", a=gt)]
    got = run(messages, metas, subsets=["x", "y"])
    assert got["x/is_present_acc"] == pytest.approx(1.0)
    assert got["y/is_present_acc"] == pytest.approx(0.0)
    assert got["is_present_acc"] == pytest.approx(0.5)     # mean over subsets


# --------------------------------------------------------------------------- #
# the multi-rank gather: rows are padded to the largest shard, trimmed on rank 0
# --------------------------------------------------------------------------- #
def _rank_worker(rank, world, port, out):
    import os
    import torch.distributed as dist
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
                      RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        gt = anns(rle(4, 12, 4, 12))
        n = rank + 1                      # deliberately unequal shards
        messages = [msg_points([(6, 6)])] * n + [msg_points([])] * n
        metas = [meta(a=gt)] * n + [meta(a=[])] * n
        out[rank] = dict(GroundingEvaluatorV5()(
            metas, {"messages": messages}, None))
    finally:
        dist.destroy_process_group()


def test_rows_gather_to_rank0_only():
    import socket
    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    world = 3
    with mp.Manager() as manager:
        out = manager.dict()
        mp.spawn(_rank_worker, args=(world, port, out), nprocs=world, join=True)
        got = {r: dict(out[r]) for r in range(world)}

    # shards of 1, 2 and 3 per class all reach rank 0
    assert got[0]["n_positive"] == 6 and got[0]["n_negative"] == 6
    assert got[0]["il_tp"] == 6 and got[0]["il_tn"] == 6
    assert got[0]["is_present_acc"] == pytest.approx(1.0)
    # the ranks that do not report are never shipped the rows
    assert all(got[r] == {} for r in range(1, world))


def test_low_confidence_is_scored_exactly_like_a_real_refusal():
    """`force_first_point` + threshold must reproduce what the model would have done unforced.

    The threshold therefore has to be applied before the oracle picks a ground truth: score the
    raw forced prediction first and the oracle grades against a NON-empty annotator, turning what
    should be a true negative into a false negative with f1=0.
    """
    gt = anns(rle(4, 12, 4, 12))
    m = meta(a=gt, b=gt, c=[])                       # annotators disagree, majority positive

    forced = run([msg_points([(6, 6)], confidence=0.2)], [m])
    natural = run([msg_points([])], [m])
    for key in ("n_positive", "n_negative", "il_tp", "il_fn", "il_fp", "il_tn", "f1"):
        assert forced[key] == pytest.approx(natural[key]), key
    assert forced["il_tn"] == pytest.approx(1.0)     # a correct absence, not a miss
    # ...while positive_f1 still sees the grounding it actually made
    assert forced["positive_f1"] == pytest.approx(1.0)


def test_crowd_regions_are_scored_by_containment():
    """v4 passes the real iscrowd flags to mask_utils.iou; dropping them makes matches harder."""
    gt_mask = rle(4, 20, 4, 20)
    small = rle(6, 8, 6, 8)                          # inside the GT, but IoU is far below 0.5
    plain = [{"segmentation": gt_mask, "iscrowd": 0}]
    crowd = [{"segmentation": gt_mask, "iscrowd": 1}]
    assert run([msg_masks([small])], [meta(a=plain)],
               is_segmentation=True)["f1"] == pytest.approx(0.0)
    assert run([msg_masks([small])], [meta(a=crowd)],
               is_segmentation=True)["f1"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# single-ground-truth datasets (PixMo) supply a flat `masks` list, not annotators
# --------------------------------------------------------------------------- #
def pixmo_meta(masks, decoded=False):
    from pycocotools import mask as mask_utils
    got = [mask_utils.decode(m) for m in masks] if decoded else list(masks)
    return dict(masks=got, image_size=(W, H))


def test_single_gt_metadata_scores_like_the_three_annotator_form():
    gt = rle(4, 12, 4, 12)
    hit, miss = msg_points([(6, 6)]), msg_points([(30, 30)])
    single = run([hit, miss], [pixmo_meta([gt]), pixmo_meta([gt])], require_sample_rates=False)
    triple = run([hit, miss], [meta(a=anns(gt)), meta(a=anns(gt))])
    assert single["f1"] == pytest.approx(triple["f1"])
    assert single["f1"] == pytest.approx(0.5)   # one hit, one miss


def test_decoded_masks_are_accepted():
    """PixMo pointing decodes its RLEs to arrays before they reach the evaluator."""
    gt = rle(4, 12, 4, 12)
    encoded = run([msg_points([(6, 6)])], [pixmo_meta([gt])], require_sample_rates=False)
    decoded = run([msg_points([(6, 6)])], [pixmo_meta([gt], decoded=True)], require_sample_rates=False)
    assert decoded["f1"] == pytest.approx(encoded["f1"])
    assert decoded["f1"] == pytest.approx(1.0)


def test_empty_gt_is_a_negative_for_single_gt_data():
    got = run([msg_points([]), msg_points([(6, 6)])],
              [pixmo_meta([]), pixmo_meta([])], require_sample_rates=False)
    assert (got["il_tn"], got["il_fp"]) == (1.0, 1.0)
    assert got["is_absent_acc"] == pytest.approx(0.5)


def test_points_score_without_image_size():
    """Single-GT datasets put points and masks in one space and record no `image_size`."""
    gt = rle(4, 12, 4, 12)
    md = {k: v for k, v in pixmo_meta([gt]).items() if k != "image_size"}
    got = run([msg_points([(6, 6)])], [md], require_sample_rates=False)
    assert got["f1"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# instance-count buckets
# --------------------------------------------------------------------------- #
def test_low_freq_excludes_the_zero_instance_examples():
    """v4's `low_freq` was `counts <= 3`, so it absorbed every absent query and tracked the
    refusal rate (r = 0.997 with is_absent_acc) rather than pointing quality."""
    gt1 = anns(rle(4, 8, 4, 8))
    messages = [msg_points([]), msg_points([(6, 6)])]
    metas = [pixmo_meta([]), pixmo_meta([rle(4, 8, 4, 8)])]
    got = run(messages, metas, require_sample_rates=False)
    assert got["zero_n"] == 1.0 and got["zero_f1"] == pytest.approx(1.0)
    assert got["low_freq_n"] == 1.0          # the absent example is NOT in here
    assert got["single_n"] == 1.0


def test_buckets_use_the_example_count_not_the_oracle_choice():
    """A refusal on a mixed example is scored against the empty annotator, but the example still
    belongs to the bucket its own instance count puts it in."""
    m = meta(a=anns(rle(4, 12, 4, 12), rle(16, 20, 16, 20)), b=[], c=[])
    got = run([msg_points([])], [m])
    assert got["n_negative"] == 1.0           # the oracle scored it as an absence...
    assert got["zero_n"] == 0.0               # ...but it is not a zero-instance example
    assert got["low_freq_n"] == 1.0           # count of 2 -> low_freq


def test_count_buckets():
    def counts_to_metas(counts):
        out = []
        for c in counts:
            masks = [rle(2 * i, 2 * i + 1, 0, 1) for i in range(c)]
            out.append(pixmo_meta(masks))
        return out
    counts = [0, 1, 3, 4, 9, 10, 12]
    metas = counts_to_metas(counts)
    got = run([msg_points([]) for _ in counts], metas, require_sample_rates=False)
    assert got["zero_n"] == 1.0                       # {0}
    assert got["single_n"] == 1.0                     # {1}
    assert got["low_freq_n"] == 2.0                   # {1, 3}
    assert got["med_freq_4_9_n"] == 2.0               # {4, 9}
    assert "med_freq_n" not in got
    assert got["high_freq_n"] == 2.0                  # {10, 12}


def test_a_few_text_only_answers_do_not_suppress_the_confidence_metrics():
    """No patch token means no confidence. A handful of those must not withdraw AUC/positive_f1
    for the whole eval, which an `.all()` gate did."""
    gt = anns(rle(4, 12, 4, 12))
    messages = [msg_points([(6, 6)], confidence=0.9) for _ in range(30)]
    messages += [msg_points([(30, 30)], confidence=0.1) for _ in range(30)]
    metas = [meta(a=gt)] * 30 + [meta(a=[])] * 30
    messages[0] = msg_points([])            # one text-only answer, no confidence at all

    got = run(messages, metas)
    assert got["n_no_confidence"] == 1.0
    assert "presence_auc" in got and "positive_f1" in got
    # all three annotators saw the object, so the oracle cannot fall back to an empty ground
    # truth: the text-only answer stays a positive and scores 0
    assert got["positive_f1_n"] == 30.0


def test_optimal_f1_finds_a_better_threshold_than_the_default():
    gt = anns(rle(4, 12, 4, 12))
    # negatives the model grounds with middling confidence: raising the cut fixes them
    messages = [msg_points([(6, 6)], confidence=0.9) for _ in range(10)]
    messages += [msg_points([(6, 6)], confidence=0.6) for _ in range(10)]
    metas = [meta(a=gt)] * 10 + [meta(a=[])] * 10
    got = run(messages, metas)
    assert got["optimal_f1"] > got["f1"]
    assert 0.6 < got["optimal_f1_threshold"] <= 0.9
    assert got["optimal_f1"] == pytest.approx(1.0)


def test_scoring_at_a_threshold_matches_configuring_it():
    """The sweep must agree with a run configured at that threshold."""
    gt = anns(rle(4, 12, 4, 12))
    messages = [msg_points([(6, 6)], confidence=c) for c in (0.1, 0.3, 0.55, 0.8, 0.95)]
    metas = [meta(a=gt), meta(a=[]), meta(a=gt), meta(a=[]), meta(a=gt)]
    rows = GroundingEvaluatorV5()._rows(metas, {"messages": messages}, ["all"])
    for t in (0.2, 0.5, 0.9):
        direct = run(messages, metas, confidence_threshold=t)
        assert direct["f1"] == pytest.approx(GroundingEvaluatorV5._f1_at(rows, t))


# --------------------------------------------------------------------------- #
# IoU metrics (segmentation only)
# --------------------------------------------------------------------------- #
def test_iou_metrics_only_for_segmentation():
    gt = anns(rle(4, 12, 4, 12))
    seg = run([msg_masks([rle(4, 12, 4, 12)])], [meta(a=gt)], is_segmentation=True)
    pts = run([msg_points([(6, 6)])], [meta(a=gt)])
    assert {"mean_iou", "positive_iou", "positive_macro_iou"} <= set(seg)
    assert not {"mean_iou", "positive_iou", "positive_macro_iou"} & set(pts)


def test_iou_is_the_union_overlap():
    gt = anns(rle(4, 12, 4, 12))                     # 8x8 = 64 px
    half = run([msg_masks([rle(4, 8, 4, 12)])], [meta(a=gt)], is_segmentation=True)
    assert half["positive_iou"] == pytest.approx(0.5)      # 32 / 64
    assert half["mean_iou"] == pytest.approx(0.5)
    exact = run([msg_masks([rle(4, 12, 4, 12)])], [meta(a=gt)], is_segmentation=True)
    assert exact["positive_iou"] == pytest.approx(1.0)


def test_correct_refusal_scores_a_perfect_iou():
    """Empty against empty is 1.0, matching how f1 treats it."""
    got = run([msg_masks([]), msg_masks([rle(4, 12, 4, 12)])],
              [meta(a=[]), meta(a=[])], is_segmentation=True)
    assert got["mean_iou"] == pytest.approx(0.5)     # one correct silence, one false positive


def test_positive_iou_ignores_the_threshold():
    gt = anns(rle(4, 12, 4, 12))
    m = [meta(a=gt)]
    low = run([msg_masks([rle(4, 12, 4, 12)], confidence=0.1)], m, is_segmentation=True)
    high = run([msg_masks([rle(4, 12, 4, 12)], confidence=0.9)], m, is_segmentation=True)
    assert low["positive_iou"] == pytest.approx(high["positive_iou"]) == pytest.approx(1.0)
    assert low["positive_macro_iou"] == pytest.approx(0.0)   # this one does apply it


def test_optima_use_one_threshold_across_subsets():
    """A per-subset optimum is not reachable by any single configuration, so the sweep is shared."""
    gt = anns(rle(4, 12, 4, 12))
    # two subsets whose best cut differs: x wants a low one, y a high one
    messages = ([msg_points([(6, 6)], confidence=0.3)] * 8 + [msg_points([(6, 6)], confidence=0.4)] * 8
                + [msg_points([(6, 6)], confidence=0.7)] * 8 + [msg_points([(6, 6)], confidence=0.8)] * 8)
    metas = ([meta(subset="x", a=gt)] * 8 + [meta(subset="x", a=[])] * 8
             + [meta(subset="y", a=gt)] * 8 + [meta(subset="y", a=[])] * 8)
    got = run(messages, metas, subsets=["x", "y"])
    shared = got["optimal_f1"]
    per_subset = np.mean([max(GroundingEvaluatorV5._f1_at(
        GroundingEvaluatorV5()._rows([m for m in metas if m["subset"] == s],
                                     {"messages": [x for x, m in zip(messages, metas)
                                                   if m["subset"] == s]}, [s]), t)
        for t in np.linspace(0, 1, 101)) for s in ("x", "y")])
    assert shared <= per_subset + 1e-9        # one threshold can only do worse
    assert 0.0 <= got["optimal_f1_threshold"] <= 1.0


def test_sam3_metrics_only_for_segmentation():
    gt = anns(rle(4, 12, 4, 12))
    assert "sam3_cgF1" not in run([msg_points([(6, 6)])], [meta(a=gt)])
    got = run([msg_masks([rle(4, 12, 4, 12)])], [meta(a=gt)], is_segmentation=True)
    assert got["sam3_pmF1"] == pytest.approx(1.0, abs=1e-3)


def test_sam3_pmf1_averages_over_iou_thresholds():
    # IoU 64/80 = 0.8 clears 0.50..0.80 (7 of 10 thresholds)
    gt = anns(rle(0, 8, 0, 8))
    got = run([msg_masks([rle(0, 8, 0, 10)])], [meta(a=gt)], is_segmentation=True)
    assert got["sam3_pmF1@0.5"] == pytest.approx(1.0, abs=1e-3)
    assert got["sam3_pmF1"] == pytest.approx(0.7, abs=1e-3)
    # our per-example f1 only sees IoU 0.5
    assert got["f1"] == pytest.approx(1.0)


def test_sam3_metrics_ignore_crowd_ground_truth():
    gt = [{"segmentation": rle(0, 8, 0, 8), "iscrowd": 0},
          {"segmentation": rle(20, 30, 20, 30), "iscrowd": 1}]
    got = run([msg_masks([rle(0, 8, 0, 8)])], [meta(a=gt)], is_segmentation=True)
    assert got["sam3_pmF1"] == pytest.approx(1.0, abs=1e-3)


def test_sam3_metrics_match_the_official_cgf1_evaluator(tmp_path):
    """Random 3-annotator data with refusals, crowd and empty GT, scored by sam3's own code."""
    import importlib.util
    import json
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "dev" / "eval_cfg1.py"
    if not path.exists():
        pytest.skip("dev/eval_cfg1.py not present")
    spec = importlib.util.spec_from_file_location("eval_cfg1", path)
    official_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official_mod)

    rng = np.random.RandomState(0)

    def box():
        y0, x0 = rng.randint(0, 24, 2)
        return int(y0), int(y0 + rng.randint(3, 8)), int(x0), int(x0 + rng.randint(3, 8))

    metas, messages, gt_files, dets = [], [], {p: dict(images=[], annotations=[]) for p in "abc"}, []
    for i in range(120):
        objects = [box() for _ in range(rng.randint(0, 4))]
        sets = {}
        for p in "abc":
            keep = [o for o in objects if rng.rand() < 0.85]
            sets[p] = [{"segmentation": rle(*o), "iscrowd": int(rng.rand() < 0.1)} for o in keep]
        metas.append(dict(subset="all", annotations=sets, image_size=(W, H),
                          n_annotators_positive=sum(1 for p in "abc" if sets[p]),
                          positive_sample_rate=1.0, negative_sample_rate=1.0))
        preds = []
        for o in objects:
            if rng.rand() < 0.8:
                d = rng.randint(-2, 3, 4)
                y0, y1, x0, x1 = o
                preds.append((max(0, y0 + d[0]), min(H, max(y0 + d[0] + 1, y1 + d[1])),
                              max(0, x0 + d[2]), min(W, max(x0 + d[2] + 1, x1 + d[3]))))
        if rng.rand() < 0.2:
            preds.append(box())
        conf = float(rng.rand())
        messages.append(msg_masks([rle(*b) for b in preds], confidence=conf))
        for p in "abc":
            gt_files[p]["images"].append(dict(id=i, height=H, width=W, is_instance_exhaustive=1))
            for a in sets[p]:
                r = a["segmentation"]
                gt_files[p]["annotations"].append(dict(
                    id=len(gt_files[p]["annotations"]) + 1, image_id=i, category_id=1,
                    iscrowd=a["iscrowd"], area=float(mask_utils.area(r)),
                    bbox=list(map(float, mask_utils.toBbox(r))),
                    segmentation={"size": r["size"], "counts": r["counts"].decode()}))
        if conf >= 0.5:
            for b in preds:
                r = rle(*b)
                dets.append(dict(image_id=i, category_id=1, score=1.0,
                                 segmentation={"size": r["size"], "counts": r["counts"].decode()}))
    paths = []
    for p in "abc":
        f = tmp_path / f"gt_{p}.json"
        f.write_text(json.dumps(dict(gt_files[p], categories=[dict(id=1, name="x")])))
        paths.append(str(f))
    pred_file = tmp_path / "preds.json"
    pred_file.write_text(json.dumps(dets))
    official = official_mod.CGF1Evaluator(paths, iou_type="segm").evaluate(str(pred_file))

    got = run(messages, metas, is_segmentation=True)
    assert got["sam3_IL_MCC"] == pytest.approx(official["cgF1_eval_segm_IL_MCC"], abs=1e-6)
    assert got["sam3_pmF1"] == pytest.approx(official["cgF1_eval_segm_positive_micro_F1"], abs=1e-6)
    assert got["sam3_cgF1"] == pytest.approx(official["cgF1_eval_segm_cgF1"], abs=1e-6)
    assert got["sam3_cgF1@0.5"] == pytest.approx(official["cgF1_eval_segm_cgF1@0.5"], abs=1e-6)
