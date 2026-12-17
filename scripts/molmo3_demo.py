"""Unified Gradio demo: one script for image or video, any grounding output, any prompt mode.

Replaces the per-task demos. The three axes are independent:

  input      an uploaded image/video, or a gallery of examples drawn from a dataset
  prompt     free-form text, or a (style, label) pair routed through the model's DataFormatter
  output     whatever the model emits -- points, video points, masks, 3D boxes, points carrying
             a distance or a surface normal -- all drawn

Everything goes through ``DataFormatter`` rather than a hand-built MessageTree, so the prompt the
model sees is the one its training data would have produced. Free-form text is not an exception:
it is passed as ``example["prompt"]``, which the formatter uses verbatim.

Rendering reuses ``dev_viz.viz_lib``, so overlays match the offline viewers exactly. For video the
result is a per-frame gallery: predictions are bucketed onto the frame nearest their timestamp,
using the model's own VideoLoader sampling, so a predicted time names a frame you can see.

Usage:
    # upload-only, no gallery
    python scripts/unified_demo.py /path/to/checkpoint

    # with a gallery of dataset examples to pick from
    python scripts/unified_demo.py /path/to/checkpoint --dataset pixmo_count_counting --n_examples 100
    python scripts/unified_demo.py /path/to/checkpoint --dataset 'VixMoPointsEvalConfig()' --split val
"""

import argparse
import dataclasses
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import PIL.Image
from PIL import ImageDraw, ImageFont

import gradio as gr

from olmo.data.get_dataset import get_dataset_config_by_name
from olmo.message import (
    BoundingBoxes3D, ImageMsg, MessageTree, Points, Points3D, PointsNormal, Segmentation,
    VideoMsg, VideoPoints,
)
from olmo.models.model_config import BaseModelConfig
# Importing these registers them under `model/<name>`, which is how a checkpoint's config.yaml is
# resolved. Without them `BaseModelConfig.load` raises "Unknown subclass name 'model/molmo3'" --
# and only works by accident when some other import happens to pull them in first.
from olmo.models.molmo3.molmo3 import Molmo3Config  # noqa: F401
from olmo.models.molmo2.molmo2 import Molmo2Config  # noqa: F401
from olmo.models.molmo.molmo import MolmoConfig  # noqa: F401
from olmo.torch_util import move_to_device
from olmo.train.checkpointer import load_model_state
from olmo.util import prepare_cli_environment, resource_path
from dev_viz.viz_lib import (
    DEFAULT_HFOV_DEG, _intrinsics_from_image, _nearest_frame, load_video_frames,
    pil_from_image_msg, render_box3d_on_image, render_seg_on_image, POINT_PALETTE,
)

log = logging.getLogger(__name__)

DEVICE: Optional[torch.device] = None
STATE: Dict[str, Any] = {}
EXAMPLES: List[Dict] = []   # gallery entries: {kind, image|video, clip, label, thumb, caption}

# Set from --no_video / --no_multi_image before the gallery loads, since they also filter it
ALLOW_VIDEO = True
ALLOW_MULTI_IMAGE = True
ALLOW_FREE_FORM = True
STYLE_FILTER: Optional[List[str]] = None   # --styles, None means "all of STYLE_CHOICES"

GT_RGB = (34, 197, 94)
PRED_RGB = (239, 68, 68)


# ───────────────────────────── model ─────────────────────────────

def load_model_and_tools(checkpoint: str, no_flex: bool):
    cfg_path = resource_path(checkpoint, "config.yaml")
    model_cfg = BaseModelConfig.load(cfg_path, key="model", validate_paths=False)
    if no_flex:
        model_cfg.llm.attention_type = "sdpa"
    log.info("Building model ...")
    with torch.device("meta"):
        model = model_cfg.build_model()
    model.to_empty(device=DEVICE)
    load_model_state(checkpoint, model)
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model.warmup_cache(device=DEVICE)
    model.apply_compile(dynamic=True)
    STATE.update(
        model=model, cfg=model_cfg,
        preprocessor=model_cfg.build_preprocessor(for_inference=True, is_training=False),
        collator=model_cfg.build_collator(
            model_cfg.build_preprocessor(for_inference=True, is_training=False).get_output_shapes(),
            None),
        formatter=model_cfg.data_formatter,
    )
    log.info("Loaded %s (%s params)", type(model).__name__, f"{model.num_params():,}")


# ───────────────────────────── gallery ─────────────────────────────

def load_gallery(dataset: str, split: str, n: int, seed: int):
    """Preload n dataset examples. Each keeps enough to rebuild the model input: the image or the
    video path plus its clip, and the label the dataset asked about."""
    cfg = get_dataset_config_by_name(dataset, split)
    ds = cfg.build(split)
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(ds))[:n]
    log.info("Loading %d example(s) from %s/%s ...", len(order), dataset, split)
    for i in order:
        try:
            ex = ds.get(int(i), rng)
        except Exception as e:
            log.warning("skip %d: %s", i, e)
            continue
        meta = ex.get("metadata", {}) or {}
        label = meta.get("label") or ex.get("label") or ""
        if "video" in ex:
            if not ALLOW_VIDEO:
                continue
            clip = None
            if meta.get("clip_start_time") is not None:
                clip = (float(meta["clip_start_time"]), float(meta["clip_end_time"]))
            src = ex["video"]
            thumb = _video_thumb(src, clip)
            EXAMPLES.append(dict(kind="video", video=src, clip=clip, label=label, thumb=thumb,
                                 caption=f"{label} · {'clip %.1f-%.1fs' % clip if clip else 'full'}"))
        elif "image" in ex:
            img = ex["image"]
            if isinstance(img, (list, tuple)) and len(img) == 1:
                img = img[0]  # a 1-image "multi-image" example is just an image
            if isinstance(img, (list, tuple)):
                # Multi-image datasets (e.g. PixMoMultiPointV2Config) hand out a list of images
                if not ALLOW_MULTI_IMAGE:
                    continue
                pils = []
                for one in img:
                    p, err = _to_pil(one)
                    if p is None:
                        log.warning("skip %d: %s", i, err)
                        break
                    pils.append(p)
                if len(pils) != len(img):
                    continue
                EXAMPLES.append(dict(kind="multi_image", images=pils, label=label, thumb=pils[0],
                                     caption=f"{label or 'example'} · {len(pils)} images"))
            else:
                pil, err = _to_pil(img)
                if pil is None:
                    log.warning("skip %d: %s", i, err)
                    continue
                EXAMPLES.append(dict(kind="image", image=pil, K=getattr(img, "K", None),
                                     label=label, thumb=pil,
                                     caption=label or f"example {i}"))
        if len(EXAMPLES) >= n:
            break
    log.info("Gallery: %d example(s)", len(EXAMPLES))


def _to_pil(img) -> Tuple[Optional[PIL.Image.Image], str]:
    """Anything a dataset puts in `image` -> RGB PIL."""
    if isinstance(img, PIL.Image.Image):
        return img.convert("RGB"), ""
    pil, err = pil_from_image_msg(img if isinstance(img, ImageMsg) else ImageMsg(img))
    return (pil.convert("RGB") if pil is not None else None), err


def _video_thumb(src, clip):
    """First sampled frame, so the gallery shows something without decoding on every render."""
    try:
        frames, err = load_video_frames(VideoMsg(src, clip=clip))
        if frames is not None:
            return PIL.Image.fromarray(frames.frames[0]).convert("RGB")
    except Exception as e:
        log.warning("thumb failed: %s", e)
    img = PIL.Image.new("RGB", (320, 180), (32, 32, 32))
    ImageDraw.Draw(img).text((8, 8), "no preview", fill=(200, 200, 200))
    return img


# ───────────────────────────── building the model input ─────────────────────────────

FREE_FORM_STYLE = "user_qa"
"""Style used for free-form prompts.

A style is not optional even when the prompt is given verbatim: `get_system_prompt` branches on it
(`style.startswith(...)`) and raises on None. `user_qa` is in DEMO_STYLES, so the style-based
system prompts emit no task prefix and the model just sees the typed question."""


def build_example(kind: str, media, clip, prompt_mode: str, text: str, style: str, label: str,
                  K=None) -> Dict:
    """The dict handed to DataFormatter.

    `prompt` (free-form) and `style`+`label` are the two routes the formatter understands; picking
    between them here is the whole difference between "ask anything" and "reproduce a training
    task exactly".
    """
    example: Dict[str, Any] = {}
    if kind == "video":
        example["video"] = media
        if clip is not None:
            example["metadata"] = dict(clip_start_time=clip[0], clip_end_time=clip[1])
    elif kind == "multi_image":
        # DataFormatter takes a list here and emits one placeholder per image
        example["image"] = list(media)
    else:
        example["image"] = ImageMsg(media, K=K) if K is not None else media

    if prompt_mode == "free-form":
        example["prompt"] = text
        example["style"] = FREE_FORM_STYLE
    else:
        example["style"] = style
        if label:
            example["label"] = label
        if style.startswith("multi_image_"):
            # These styles build the target answer eagerly (even for inference, where there is
            # no ground truth), and that builder reads `points`. An empty list gives it the
            # "There are none." answer, which inference discards -- we only want the prompt.
            example.setdefault("points", [])
    return example


def generate(example: Dict, max_steps: int, min_points: int, max_crops: Optional[int] = None):
    formatter, preprocessor, collator, model, cfg = (
        STATE["formatter"], STATE["preprocessor"], STATE["collator"], STATE["model"], STATE["cfg"])
    if max_crops is not None and preprocessor.image_preprocessor is not None:
        # Read at call time by MultiCropImagePreprocessor, so setting it here applies to this run.
        # Safe to mutate because the collator was built with pad=None (no fixed-shape padding) and
        # gradio serializes events; video has its own preprocessor and is unaffected.
        preprocessor.image_preprocessor.max_crops = int(max_crops)
    tree, _meta = formatter(example, is_training=False, for_inference=True,
                            rng=np.random.RandomState(0))
    assert isinstance(tree, MessageTree)
    query = "\n".join(f"[{m.role.value}] {m.content.text}" for m in tree.prefix
                      if not getattr(m, "is_assistant", False))
    batch = collator([preprocessor(tree)])
    batch_metadata = batch.pop("metadata", None)
    batch = move_to_device(batch, DEVICE)
    kwargs = dict(max_steps=max_steps)
    if min_points:
        kwargs["min_points"] = min_points
    with torch.inference_mode():
        with torch.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
            out = model.generate(batch, **kwargs)
    result = cfg.post_process(batch, out, batch_metadata)
    msg = result["messages"][0]
    # Beam search returns [batch, beam, seq]; greedy paths return [batch, seq]. Peel leading dims
    # rather than assuming one, since the tokenizer wants a flat sequence.
    ids = out.token_ids
    while getattr(ids, "ndim", 1) > 1:
        ids = ids[0]
    raw = cfg.tokenizer.decode(ids, False)
    return msg, query, raw


# ───────────────────────────── drawing ─────────────────────────────

def _split_grounding(msg):
    """The multi_modal elements we know how to draw, by kind.

    `Points3D`/`PointsNormal` get their own bucket rather than joining `points`: their coordinates
    carry a payload past x,y, so the `(c[-2], c[-1])` the plain point path uses would read the
    distance as a y."""
    points, vpoints, segs, boxes, valued = [], [], [], [], []
    for el in getattr(msg, "multi_modal", []) or []:
        if isinstance(el, VideoPoints):
            vpoints.append(el)
        elif isinstance(el, (Points3D, PointsNormal)):
            valued.append(el)
        elif isinstance(el, Points):
            points.append(el)
        elif isinstance(el, Segmentation):
            segs.append(el)
        elif isinstance(el, BoundingBoxes3D):
            boxes.append(el)
    return points, vpoints, segs, boxes, valued


# `size=` on the default font is Pillow >= 10.1; older versions give the fixed-size bitmap font.
try:
    TAG_FONT = ImageFont.load_default(15)
except TypeError:
    TAG_FONT = ImageFont.load_default()


def _payload_values(el) -> List[str]:
    """A `Points3D`/`PointsNormal` point's values past x,y, formatted as `viz_lib` formats them:
    a distance with `?` for the negative unmeasurable sentinel, or the three normal components."""
    out = []
    for c in el.coordinates:
        rest = list(c[3:])
        if isinstance(el, Points3D):
            d = rest[0] if rest else None
            out.append("?" if d is None or float(d) < 0 else f"{float(d):.2f}m")
        elif any(v is None for v in rest):
            out.append("n/a")
        else:
            out.append(" ".join(f"{float(v):+.2f}" for v in rest))
    return out


def _valued_xys(el, w: int, h: int):
    """Pixel positions for a `Points3D`/`PointsNormal`, paired with their formatted values."""
    xys = _scaled([(c[1], c[2]) for c in el.coordinates], el.scale, w, h)
    return list(zip(xys, _payload_values(el)))


def _kind_of(el) -> str:
    return "3d point" if isinstance(el, Points3D) else "normal"


def _slots() -> Dict:
    """Per-canvas buckets. `vals` holds ((x, y), text) for the value-carrying point kinds."""
    return dict(pts=[], boxes=[], segs=[], vals=[])


def _draw_points(img: PIL.Image.Image, xys, rgb=PRED_RGB, values=None) -> PIL.Image.Image:
    draw = ImageDraw.Draw(img)
    r = max(4, int(max(img.size) * 0.008))
    for i, (x, y) in enumerate(xys):
        c = rgb if rgb else tuple(int(POINT_PALETTE[i % len(POINT_PALETTE)].lstrip("#")[j:j+2], 16)
                                  for j in (0, 2, 4))
        draw.ellipse([x - r, y - r, x + r, y + r], fill=c, outline=(255, 255, 255), width=2)
        if values and i < len(values) and values[i]:
            # On a filled chip, since a bare distance over a light image is unreadable.
            tx, ty = x + r + 3, y - r
            box = draw.textbbox((tx, ty), values[i], font=TAG_FONT)
            draw.rectangle([box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1], fill=c)
            draw.text((tx, ty), values[i], fill=(255, 255, 255), font=TAG_FONT)
    return img


def _scaled(coords, scale, w, h):
    """Grounding coordinates -> pixels. `scale` None means they are already absolute."""
    if scale is None:
        return [(float(x), float(y)) for x, y in coords]
    sx, sy = (scale, scale) if not isinstance(scale, (list, tuple)) else scale
    return [(float(x) / sx * w, float(y) / sy * h) for x, y in coords]


def _lift_center(box, intr):
    """A box parsed without intrinsics keeps only (center_2d, depth); back-project it through the
    intrinsics we draw with so the wireframe still lands on the predicted pixel."""
    if box.center is not None or box.center_2d is None or box.depth is None:
        return box
    fx, fy, cx, cy = intr
    u, v = box.center_2d
    z = float(box.depth)
    return dataclasses.replace(box, center=(z * (u - cx) / fx, z * (v - cy) / fy, z))


def render_image_result(pil: PIL.Image.Image, msg, max_px: int) -> Tuple[List, str]:
    """A one-cell gallery, so every input kind returns the same shape."""
    points, _v, segs, boxes, valued = _split_grounding(msg)
    img = pil.convert("RGB")
    w, h = img.size
    notes = []
    for seg in segs:
        img = render_seg_on_image(img, seg)
        notes.append(f"{len(seg.masks)} mask(s)")
    intr = _intrinsics_from_image(w, h, DEFAULT_HFOV_DEG)
    for el in boxes:
        lifted = [_lift_center(b, intr) for b in el.coordinates]
        drawn = [b for b in lifted if b.center is not None]
        if drawn:
            img = render_box3d_on_image(img, dataclasses.replace(el, coordinates=drawn))
        notes.append(f"{len(drawn)} box(es)" +
                     (f", {len(lifted)-len(drawn)} unprojectable" if len(drawn) != len(lifted) else ""))
    for el in points:
        xys = _scaled([(c[-2], c[-1]) for c in el.coordinates], el.scale, w, h)
        img = _draw_points(img, xys)
        notes.append(f"{len(xys)} point(s)")
    for el in valued:
        pairs = _valued_xys(el, w, h)
        img = _draw_points(img, [xy for xy, _ in pairs], values=[v for _, v in pairs])
        notes.append(f"{len(pairs)} {_kind_of(el)}(s)")
    if max(img.size) > max_px:
        img.thumbnail((max_px, max_px), PIL.Image.LANCZOS)
    note = "; ".join(notes) if notes else "no grounding in output"
    return [(img, note)], note


def render_multi_image_result(pils: List[PIL.Image.Image], msg, max_px: int) -> Tuple[List, str]:
    """One gallery cell per input image, each carrying only the output that names it.

    Grounding over several images is indexed: `Points` coordinates lead with the multi-modal
    index and `Box3D` carries `mm_ix`. Drawing everything on one canvas would put image 2's
    points on image 1, so bucket by index first.
    """
    points, _v, segs, boxes, valued = _split_grounding(msg)
    per_image: Dict[int, Dict] = {i: _slots() for i in range(len(pils))}

    def slot(ix):
        return per_image.setdefault(int(ix), _slots())

    out_of_range = 0
    for el in points:
        for c in el.coordinates:
            ix = int(c[0]) if len(c) >= 3 else 0
            if not 0 <= ix < len(pils):
                out_of_range += 1
                continue
            w, h = pils[ix].size
            slot(ix)["pts"].extend(_scaled([(c[-2], c[-1])], el.scale, w, h))
    for el in valued:
        values = _payload_values(el)
        for i, c in enumerate(el.coordinates):
            ix = int(c[0])
            if not 0 <= ix < len(pils):
                out_of_range += 1
                continue
            w, h = pils[ix].size
            (xy,) = _scaled([(c[1], c[2])], el.scale, w, h)
            slot(ix)["vals"].append((xy, values[i] if i < len(values) else ""))
    for el in boxes:
        for b in el.coordinates:
            ix = int(getattr(b, "mm_ix", 0) or 0)
            if not 0 <= ix < len(pils):
                out_of_range += 1
                continue
            w, h = pils[ix].size
            lifted = _lift_center(b, _intrinsics_from_image(w, h, DEFAULT_HFOV_DEG))
            if lifted.center is not None:
                slot(ix)["boxes"].append((lifted, el))
    for el in segs:
        # `mm_ids` says which image each mask is on; None means they are all on the first.
        for mask, ix in zip(el.masks, el.ids_or_zeros()):
            if not 0 <= ix < len(pils):
                out_of_range += 1
                continue
            slot(ix)["segs"].append((mask, el.label))

    cells, n_drawn = [], 0
    for ix in sorted(per_image):
        item = per_image[ix]
        img = pils[ix].convert("RGB")
        if item["segs"]:
            # One Segmentation per image holding that image's masks, so the palette still gives
            # each mask on a given image its own colour.
            img = render_seg_on_image(img, Segmentation(
                masks=[m for m, _ in item["segs"]], label=item["segs"][0][1]))
        for box, el in item["boxes"]:
            img = render_box3d_on_image(img, dataclasses.replace(el, coordinates=[box]))
        img = _draw_points(img, item["pts"])
        img = _draw_points(img, [xy for xy, _ in item["vals"]],
                           values=[v for _, v in item["vals"]])
        if max(img.size) > max_px:
            img.thumbnail((max_px, max_px), PIL.Image.LANCZOS)
        bits = [f"{len(item['pts'])} pt" if item["pts"] else "",
                f"{len(item['vals'])} valued pt" if item["vals"] else "",
                f"{len(item['boxes'])} box" if item["boxes"] else "",
                f"{len(item['segs'])} seg" if item["segs"] else ""]
        bits = ", ".join(b for b in bits if b)
        n_drawn += bool(bits)
        cells.append((img, f"image {ix + 1}" + (f" · {bits}" if bits else " · nothing")))
    note = f"{len(pils)} images, {n_drawn} with output"
    if out_of_range:
        note += f" — {out_of_range} prediction(s) indexed a missing image"
    return cells, note


def render_video_result(src, clip, msg, max_px: int) -> Tuple[List, str]:
    """A gallery cell per frame that carries a prediction."""
    frames, err = load_video_frames(VideoMsg(src, clip=clip))
    if frames is None:
        return [], f"could not decode video: {err}"
    ts = np.asarray(frames.timestamps, dtype=np.float64)
    h, w = frames.frames.shape[1:3]
    points, vpoints, segs, boxes, valued = _split_grounding(msg)

    per_frame: Dict[int, Dict] = {}

    def slot(t):
        return per_frame.setdefault(_nearest_frame(ts, t), _slots())

    for el in vpoints:
        for c in el.coordinates:
            _, t, x, y = c
            (px, py), = _scaled([(x, y)], el.scale, w, h)
            slot(t)["pts"].append((px, py))
    intr = _intrinsics_from_image(w, h, DEFAULT_HFOV_DEG)
    n_untimed = 0
    for el in boxes:
        for b in el.coordinates:
            if b.time is None:
                n_untimed += 1
                continue
            lifted = _lift_center(b, intr)
            if lifted.center is not None:
                slot(b.time)["boxes"].append((lifted, el))
    # Non-video points/masks have no timestamp; show them on the first frame so they aren't lost.
    for el in points:
        slot(float(ts[0]))["pts"].extend(_scaled([(c[-2], c[-1]) for c in el.coordinates],
                                                 el.scale, w, h))
    for el in segs:
        slot(float(ts[0]))["segs"].append(el)
    for el in valued:
        slot(float(ts[0]))["vals"].extend(_valued_xys(el, w, h))

    out = []
    for idx in sorted(per_frame):
        item = per_frame[idx]
        img = PIL.Image.fromarray(frames.frames[idx]).convert("RGB")
        for seg in item["segs"]:
            img = render_seg_on_image(img, seg)
        for box, el in item["boxes"]:
            img = render_box3d_on_image(img, dataclasses.replace(el, coordinates=[box]))
        img = _draw_points(img, item["pts"])
        img = _draw_points(img, [xy for xy, _ in item["vals"]],
                           values=[v for _, v in item["vals"]])
        if max(img.size) > max_px:
            img.thumbnail((max_px, max_px), PIL.Image.LANCZOS)
        bits = [f"{len(item['pts'])} pt" if item["pts"] else "",
                f"{len(item['vals'])} valued pt" if item["vals"] else "",
                f"{len(item['boxes'])} box" if item["boxes"] else "",
                f"{len(item['segs'])} seg" if item["segs"] else ""]
        out.append((img, f"frame {idx} · t={ts[idx]:.2f}s · "
                         + ", ".join(b for b in bits if b)))
    note = f"{len(ts)} frames sampled ({ts[0]:.2f}-{ts[-1]:.2f}s), {len(per_frame)} with output"
    if n_untimed:
        note += f" — {n_untimed} box(es) had no timestamp"
    return out, note


# ───────────────────────────── callbacks ─────────────────────────────

def on_pick(evt: gr.SelectData):
    e = EXAMPLES[evt.index]
    return evt.index, f"**{e['caption']}**", e["label"]


def on_run(sel_idx, up_images, up_video, prompt_mode, text, style, label,
           max_steps, min_points, max_px, max_crops):
    """One entry point for every combination: gallery vs upload, single/multi image vs video.

    Images have a single upload widget; one file is an `image` example and several is a
    `multi_image` one, so the caller never has to say which they meant."""
    # The widget is hidden when disabled, but a hidden component can still be posted to /api.
    # `up_images` is not nulled here -- it is the single-image path too; the count is checked below.
    if not ALLOW_VIDEO:
        up_video = None
    allowed_styles = _style_choices()
    if not ALLOW_FREE_FORM and prompt_mode == "free-form":
        prompt_mode = "style + label"
    if prompt_mode != "free-form":
        if not allowed_styles:
            return [], "No styles are enabled -- nothing to run.", "", ""
        if style not in allowed_styles:
            return [], f"Style {style!r} is not enabled. Allowed: {', '.join(allowed_styles)}", "", ""

    if sel_idx is not None and EXAMPLES:
        e = EXAMPLES[sel_idx]
        kind, clip, K = e["kind"], e.get("clip"), e.get("K")
        media = e.get("images") if kind == "multi_image" else (e.get("image") or e.get("video"))
    elif up_video:
        kind, media, clip, K = "video", up_video, None, None
    elif up_images:
        # gr.Gallery hands back (path, caption) tuples
        clip, K = None, None
        media = [_to_pil(t[0] if isinstance(t, (list, tuple)) else t)[0] for t in up_images]
        media = [m for m in media if m is not None]
        if not media:
            return [], "Could not read the uploaded image(s).", "", ""
        if len(media) == 1:
            kind, media = "image", media[0]
        elif not ALLOW_MULTI_IMAGE:
            return [], (f"Multi-image input is disabled (--no_multi_image), but "
                        f"{len(media)} images were uploaded."), "", ""
        else:
            kind = "multi_image"
    else:
        opts = " or ".join(
            [("images" if ALLOW_MULTI_IMAGE else "an image")] + (["a video"] if ALLOW_VIDEO else []))
        return [], f"Pick a gallery example or upload {opts}.", "", ""

    example = build_example(kind, media, clip, prompt_mode, text, style, label, K=K)
    try:
        msg, query, raw = generate(example, int(max_steps), int(min_points), int(max_crops))
    except Exception as e:
        log.exception("generation failed")
        return [], f"{type(e).__name__}: {e}", "", ""
    text_out = f"{msg.text}\n\n---\n{raw}"

    if kind == "video":
        cells, note = render_video_result(media, clip, msg, int(max_px))
    elif kind == "multi_image":
        cells, note = render_multi_image_result(media, msg, int(max_px))
    else:
        pil = media if isinstance(media, PIL.Image.Image) else _to_pil(media)[0]
        cells, note = render_image_result(pil, msg, int(max_px))
    return cells, note, query, text_out


# ───────────────────────────── app ─────────────────────────────

STYLE_CHOICES = [
    "pointing", "point_count", "point_then_count",
    "video_point", "video_point_count",
    "pixmo_seg", "segmentation",
    "3d_detection", "3d_detection_from_jitter", "point_to_3d",
    # `point_to_depth` and `surface_normal` are the other <points3d>/<pointsn> styles, but their
    # prompts are built from an input point / the dataset's own question text, so they belong to
    # the free-form box rather than a (style, label) pair.
    "3d_pointing",
    "multi_image_pointing", "multi_image_point_then_count",
]


def _style_choices() -> List[str]:
    """Styles offered: --styles if given, minus any whose input kind is turned off."""
    allowed = STYLE_CHOICES if STYLE_FILTER is None else STYLE_FILTER
    return [s for s in allowed
            if (ALLOW_VIDEO or not s.startswith("video_"))
            and (ALLOW_MULTI_IMAGE or not s.startswith("multi_image_"))]


def _prompt_modes() -> List[str]:
    return (["free-form"] if ALLOW_FREE_FORM else []) + (["style + label"] if _style_choices() else [])


def build_app(has_gallery: bool):
    with gr.Blocks(title="molmo demo") as demo:
        kinds = " / ".join(["image"] + (["multi-image"] if ALLOW_MULTI_IMAGE else [])
                           + (["video"] if ALLOW_VIDEO else []))
        gr.Markdown(
            f"## molmo demo\nOne demo for {kinds}, points / masks / 3D boxes / points with a "
            "distance or surface normal. "
            "Prompt either free-form, or as a **(style, label)** pair routed through the model's "
            "own `DataFormatter` so it matches training exactly.")
        sel = gr.State(None)
        with gr.Row():
            with gr.Column(scale=1):
                if has_gallery:
                    gr.Markdown(f"### Gallery ({len(EXAMPLES)})")
                    gallery = gr.Gallery(value=[(e["thumb"], e["caption"]) for e in EXAMPLES],
                                         columns=4, height=340, allow_preview=False)
                    picked = gr.Markdown("*Nothing picked — or upload below.*")
                else:
                    gallery, picked = None, gr.Markdown("*Upload an image or video.*")
                up_images = gr.Gallery(
                    label="Upload images (several = multi-image)" if ALLOW_MULTI_IMAGE
                    else "Upload an image",
                    columns=3, height=320, object_fit="contain")
                # Kept in the graph when disabled so `on_run`'s input list never changes
                up_video = gr.Video(label="Upload video", visible=ALLOW_VIDEO)
            with gr.Column(scale=1):
                modes = _prompt_modes()
                styles = _style_choices()
                # With only one mode left the radio is just a fixed value; keep the component
                # (so `on_run`'s inputs never change) but stop showing a one-option choice
                prompt_mode = gr.Radio(modes, value=modes[0], label="Prompt mode",
                                       visible=len(modes) > 1)
                text = gr.Textbox(label="Prompt", placeholder="Describe this image.", lines=2,
                                  visible=ALLOW_FREE_FORM)
                with gr.Row(visible=bool(styles)):
                    style = gr.Dropdown(
                        styles, value=("pointing" if "pointing" in styles else
                                       (styles[0] if styles else None)), label="style")
                    label = gr.Textbox(label="label", placeholder="e.g. chair")
                with gr.Row():
                    max_steps = gr.Slider(label="max_steps", minimum=8, maximum=4096, step=1,
                                          value=512)
                    min_points = gr.Slider(label="min_points", minimum=0, maximum=32, step=1,
                                           value=0)
                    max_px = gr.Slider(label="render size", minimum=128, maximum=1024, step=16,
                                       value=512)
                    max_crops = gr.Slider(label="max_crops", minimum=1, maximum=32, step=1,
                                          value=8)
                run = gr.Button("Run", variant="primary")
        note = gr.Textbox(label="What was drawn", lines=1)
        # One cell for an image, one per image / per frame otherwise. `preview=True` opens the
        # enlarged view, so a single result is not stranded in a one-of-three grid cell.
        out_frames = gr.Gallery(label="Result", columns=3, height=460, object_fit="contain",
                                preview=True)
        with gr.Row():
            query_box = gr.Textbox(label="Formatted prompt (what the model sees)", lines=3)
            out_text = gr.Textbox(label="Model output", lines=3)

        if gallery is not None:
            gallery.select(on_pick, outputs=[sel, picked, label])
        run.click(on_run,
                  inputs=[sel, up_images, up_video, prompt_mode, text, style, label,
                          max_steps, min_points, max_px, max_crops],
                  outputs=[out_frames, note, query_box, out_text])
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="Checkpoint dir (with config.yaml)")
    parser.add_argument("--dataset", default=None,
                        help="Dataset name or a config expression, e.g. 'VixMoPointsEvalConfig()'. "
                             "Omit for an upload-only demo with no gallery.")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--n_examples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no_flex", action="store_true")
    parser.add_argument("--no_video", action="store_true",
                        help="Hide the video input and skip video gallery examples")
    parser.add_argument("--no_multi_image", action="store_true",
                        help="Hide the multi-image input and skip multi-image gallery examples")
    parser.add_argument("--no_free_form", action="store_true",
                        help="Drop the free-form prompt box, leaving only (style, label)")
    parser.add_argument("--styles", default=None,
                        help="Comma-separated subset of styles to offer, e.g. 'pointing,segmentation'. "
                             f"Choices: {', '.join(STYLE_CHOICES)}")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--server_name", default="0.0.0.0")
    args = parser.parse_args()

    prepare_cli_environment()
    global DEVICE, ALLOW_VIDEO, ALLOW_MULTI_IMAGE, ALLOW_FREE_FORM, STYLE_FILTER
    ALLOW_VIDEO = not args.no_video
    ALLOW_MULTI_IMAGE = not args.no_multi_image
    ALLOW_FREE_FORM = not args.no_free_form
    if args.styles:
        STYLE_FILTER = [s.strip() for s in args.styles.split(",") if s.strip()]
        unknown = [s for s in STYLE_FILTER if s not in STYLE_CHOICES]
        if unknown:
            parser.error(f"unknown style(s): {', '.join(unknown)}. "
                         f"Choices: {', '.join(STYLE_CHOICES)}")
    # Catch flag combinations that leave no way to prompt, rather than serving a dead UI
    if not _prompt_modes():
        parser.error("no prompt mode left: --no_free_form with no usable styles"
                     + (f" (--styles {args.styles} are all excluded by --no_video/--no_multi_image)"
                        if STYLE_FILTER else ""))
    DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if DEVICE.type == "cpu":
        log.warning("No GPU available — running on CPU (slow).")

    load_model_and_tools(args.checkpoint, args.no_flex)
    if args.dataset:
        load_gallery(args.dataset, args.split, args.n_examples, args.seed)
    build_app(bool(EXAMPLES)).queue().launch(
        server_name=args.server_name, share=False, show_error=True, server_port=args.port)


if __name__ == "__main__":
    main()
