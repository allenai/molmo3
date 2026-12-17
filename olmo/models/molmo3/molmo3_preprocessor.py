import dataclasses
import logging
import re
from dataclasses import dataclass
from typing import Any, Optional, Dict, List, Tuple

import numpy as np
from omegaconf import DictConfig

from olmo.models.molmo3.molmo3_grounding_formatter import PointLabel
from olmo.models.molmo3.molmo3_grounding_formatter import Molmo3GroundingPreprocessor, \
    GROUNDING_TOKENS, GROUNDING_TOKEN_RE
from olmo.config import BaseConfig
from olmo.data.data_formatter import DataFormatter
from olmo.data.video_loader import VideoFrames, load_frame
from olmo.message import InterleavedText, ImageMsg, VideoMsg, \
    MessageTree, PLACEHOLDER, AssistantMessage, ImageFilesAsVideo, VideoFrame
from olmo.models.molmo2.example_preprocessor import TokenizedMessageTree, \
    TokenizedMessage, apply_chat_template, shuffle_branches, flatten_tree
from olmo.preprocessing.image_preprocessor import load_image, load_pil_image
from olmo.preprocessing.multicrop_preprocessor import MultiCropConfig
from olmo.nn.llm import MROPE_AXES
from olmo.preprocessing.multimodal_preprocessor import get_multimodal_rope_index
from olmo.preprocessing.preprocessor_utils import TokenizedVisionData, TensorSpec, \
    VariablePaddingSpec, n_vit_patches, DYNAMIC_CROP_KEYS, patch_coord_grid, MaskedText, \
    encode_masked_text
from olmo.preprocessing.text_preprocessor import MessageWeight, apply_min_total, apply_per_decision
from olmo.preprocessing.video_preprocessor import VideoPreprocessorConfig, maybe_decode_example_video
from olmo.tokenizer import ANY_NUMERIC_TOKEN, LOCATION_CLS_TOKEN, numeric_token_ids
from olmo.util import flatten_lists

EXTRACT_POINT_IDS = re.compile(f"(?:coords=\"|{re.escape(LOCATION_CLS_TOKEN)})([0-9]+)")

log = logging.getLogger(__name__)


Segments = List[Tuple[str, bool]]


def _split_at_grounding_tokens(segments: Segments) -> Tuple[Segments, Segments, Segments]:
    """Split `(text, is_masked)` segments into the text before the first grounding token, the span
    from the first to the last, and the text after it."""
    hits = [(ix, list(GROUNDING_TOKEN_RE.finditer(text)))
            for ix, (text, _) in enumerate(segments)]
    hits = [(ix, found) for ix, found in hits if found]
    if not hits:
        return list(segments), [], []
    first_ix, last_ix = hits[0][0], hits[-1][0]
    start, end = hits[0][1][0].start(), hits[-1][1][-1].end()

    head, middle, tail = (list(segments[:first_ix]), list(segments[first_ix:last_ix + 1]),
                          list(segments[last_ix + 1:]))
    # Trim the text outside the span off the segments the two boundaries land in. End first, so a
    # span living in a single segment measures `start` against the untrimmed text.
    text, masked = middle[-1]
    middle[-1] = (text[:end], masked)
    if text[end:]:
        tail.insert(0, (text[end:], masked))
    text, masked = middle[0]
    middle[0] = (text[start:], masked)
    if text[:start]:
        head.append((text[:start], masked))
    return head, middle, tail


def check_must_fit(out: Dict, n_branches: int, max_sequence_len: Optional[int]) -> None:
    """Raise if an example flagged `must_fit` reached the length limit, which would drop conversations."""
    if max_sequence_len and len(out["input_tokens"]) >= max_sequence_len:
        raise ValueError(f"must_fit example with {max(n_branches, 1)} conversation(s) needs >= "
                         f"{len(out['input_tokens'])} tokens, max_sequence_len={max_sequence_len}")


def _encode_segments(tokenizer, segments: Segments) -> TokenizedVisionData:
    """Encode a run of segments, keeping `null_labels` only if something in it is masked."""
    out = encode_masked_text(MaskedText(list(segments)), tokenizer)
    if not out.other_data["null_labels"].any():
        out.other_data = None
    return out


class Molmo3PreprocessorConfig(BaseConfig):

    video: VideoPreprocessorConfig = dataclasses.field(default_factory=VideoPreprocessorConfig)
    """Video preprocessor"""

    image: MultiCropConfig = dataclasses.field(default_factory=MultiCropConfig)
    """Image preprocessor"""

    grounding: Molmo3GroundingPreprocessor = dataclasses.field(default_factory=Molmo3GroundingPreprocessor)
    """Grounding preprocessor"""

    query_channel: bool = False
    """Carry a drawn query mark on a 4th input plane instead of painting it into the RGB.

    The mark reaches the vision encoder without destroying the pixels underneath it. The plane
    rides alongside `images` as `query_masks` and becomes an additive ViT patch bias in the model,
    so nothing about the 3-channel patch embedding changes shape.
    """

    message_format: str = "qwen3"
    """Chat template"""

    loss_token_weighting: Optional[str] = "none"
    """How to weight loss tokens"""

    any_numeric_filler_loss: bool = False
    """Train masked filler tokens that are numeric (unsupervised distances, normals, box params) to be
    any numeric token, so the number's shape is learned but not its value"""

    @classmethod
    def update_legacy_settings(cls, config: DictConfig) -> DictConfig:
        assert config.pop("merge_grounding_text", True), "merge_grounding_text=False is no longer supported"
        if "dropout_mask" in config:
            assert config.pop("dropout_mask") is None, "dropout_mask is not supported"
        config.pop("replicate_3d_boxes", None)  # was never read
        config.grounding = Molmo3GroundingPreprocessor.update_legacy_settings(config.grounding)
        config.image = MultiCropConfig.update_legacy_settings(config.image)
        config.video = VideoPreprocessorConfig.update_legacy_settings(config.video)
        return config

    def build(
        self,
        data_formatter: DataFormatter, tokenizer, vit_preprocessor, image_pos_ids, max_seq_len,
        for_inference=False, is_training=False, include_image=False,
        use_multimodal_rope=False, mrope_spatial_reset=False,
        mrope=False, depth_input=False,
    ):
        video_preprocessor = self.video.build_video_preprocessor(tokenizer, vit_preprocessor)
        if mrope:
            self.image.mrope = True
        image_config = dataclasses.replace(self.image, depth_input=depth_input)
        image_preprocessor = image_config.build_image_preprocessor(
            tokenizer, vit_preprocessor, None, use_low_res_token_global_crops=True)[0]
        return MolmoPointDevPreprocessor(
            data_formatter,
            tokenizer,
            image_pos_ids=image_pos_ids,
            max_images=data_formatter.max_images,
            message_format=self.message_format,
            video_preprocessor=video_preprocessor,
            image_preprocessor=image_preprocessor,
            grounding_preprocessor=self.grounding,
            for_inference=for_inference,
            is_training=is_training,
            include_image=include_image,
            max_sequence_len=max_seq_len,
            default_message_weight=MessageWeight.from_string(self.loss_token_weighting),
            use_multimodal_rope=use_multimodal_rope,
            mrope_spatial_reset=mrope_spatial_reset,
            mrope=mrope,
            query_channel=self.query_channel,
            any_numeric_filler_loss=self.any_numeric_filler_loss,
        )

    def max_pooling_size(self):
        candidates = [self.image.pooling_w * self.image.pooling_h]
        if self.video is not None:
            candidates.append(self.video.pooling_w * self.video.pooling_h)
        return max(candidates)


@dataclass
class MolmoPointDevPreprocessor:
    """Preprocesses examples dictionaries as returned by our data loaders

    Includes loading the multi-modal data and formatting the text for the LLM
    """
    formatter: DataFormatter
    tokenizer: Any
    grounding_preprocessor: Molmo3GroundingPreprocessor
    image_preprocessor: Any
    video_preprocessor: Any
    default_message_weight: MessageWeight = dataclasses.field(default_factory=MessageWeight)
    max_sequence_len: Optional[int] = None
    max_images: Optional[int] = None
    image_pos_ids: str = ""
    message_format: str = "qwen3"
    for_inference: bool = False
    is_training: bool = False
    include_image: bool = False
    use_multimodal_rope: bool = False
    """Emit 3D (t, h, w) position ids instead of a flat sequence index. Requires dynamic crops."""
    mrope_spatial_reset: bool = False
    mrope: bool = False
    query_channel: bool = False
    """Carry the query marker on a separate plane fed to the ViT instead of painting it on pixels.

    OFF by default: with it off no `query_masks` key is produced anywhere and every existing task is
    byte-identical, which is the whole safety argument for the flag.
    """
    any_numeric_filler_loss: bool = False
    """Masked numeric filler tokens get the `ANY_NUMERIC_TOKEN` target, see the config field"""

    def __post_init__(self):
        point_tokens = self.tokenizer.encode("".join(GROUNDING_TOKENS))
        assert len(point_tokens) == 6
        self.point_tokens = np.array(point_tokens)
        (
            self.point_patch_id, self.point_subpatch_id, self.point_loc_id, self.seg_mask_id,
            self.center_patch_id, _
        ) = self.point_tokens
        if self.any_numeric_filler_loss:
            self.numeric_ids = numeric_token_ids(self.tokenizer)
        # pixels per patch: the query plane is patchified on the same raster as `images`
        self.query_patch_px = self.image_preprocessor.image_preprocessor.image_patch_size ** 2
        if self.use_multimodal_rope:
            # Checked here so a misconfigured run dies at construction rather than training happily
            # with 1-D positions and no multimodal RoPE at all
            assert self.dynamic_images, (
                "use_multimodal_rope requires crop_mode='dynamic': the position ids are laid out from "
                "each image's patch grid, which only that mode produces")
            image = self.image_preprocessor
            assert not image.use_col_tokens, (
                "use_multimodal_rope requires use_col_tokens=False: it advances past an image by its "
                "pooled grid area, so interleaved column tokens would shift every later position")
            assert image.image_pooling_h == image.image_pooling_w, \
                "use_multimodal_rope requires square pooling"

    @property
    def dynamic_images(self) -> bool:
        return getattr(self.image_preprocessor, "crop_mode", None) == "dynamic"

    def to_mrope_position_ids(self, position_ids: np.ndarray, chunks: List) -> np.ndarray:
        """Re-express 1-D token positions as 3-axis (t, h, w) positions.

        `flatten_tree` numbers tokens by *token* offset, which the 1-D path uses directly. Multimodal
        RoPE breaks that equivalence: an image consumes `grid_h * grid_w` tokens but only advances the
        position counter by `max(grid_h, grid_w)`, so token offsets and position offsets diverge and
        branch starts (`tree.n_prefix_tokens`) can no longer be used as positions.

        Rather than rewrite the traversal, translate: build a lookup from token offset to 3-axis
        position, then index it with the 1-D ids that were already computed. That keeps the existing
        branch/carry-over arithmetic as the single source of truth for *which* token offset each token
        has, including the carried-over token that deliberately re-uses the prefix's last offset.

        The lookup comes from running `get_multimodal_rope_index` over the tree **prefix**, which is
        where images live. Branches are text-only, so beyond the prefix all three axes just advance
        together, and the table is extended linearly.

        :param position_ids: (seq_len,) token offsets from the 1-D path
        :param chunks: the `(on_position, tokens, vit_patch_grids)` triples yielded per chunk, in order
        """
        # The prefix is the leading run of chunks whose offsets stay contiguous; a branch restarts at
        # an earlier offset, which is where the prefix ends.
        prefix_tokens, prefix_grids, expected = [], [], 0
        for on_position, tokens, grids in chunks:
            if on_position != expected:
                break  # a branch restarted, so the prefix is complete
            prefix_tokens.append(np.asarray(tokens))
            if grids is not None:
                prefix_grids.append(grids)
            expected = on_position + len(tokens)
        prefix_tokens = (
            np.concatenate(prefix_tokens) if prefix_tokens else np.zeros(0, dtype=np.int64))
        grids = (
            np.concatenate(prefix_grids, 0) if prefix_grids else np.zeros((0, 2), dtype=np.int32))

        prefix_ids = get_multimodal_rope_index(
            prefix_tokens,
            grids,
            self.image_preprocessor.image_pooling_h,
            self.tokenizer.image_start_token_id,
            self.tokenizer.image_patch_token_id,
            spatial_reset=self.mrope_spatial_reset,
        )

        n_offsets = int(position_ids.max()) + 1
        table = np.zeros((MROPE_AXES, max(n_offsets, prefix_ids.shape[1])), dtype=np.int64)
        table[:, :prefix_ids.shape[1]] = prefix_ids
        beyond = table.shape[1] - prefix_ids.shape[1]
        if beyond > 0:
            # Branch tokens: every axis advances in lockstep from the prefix's last position
            table[:, prefix_ids.shape[1]:] = (
                prefix_ids[:, -1:] + 1 + np.arange(beyond)[None, :])
        return table[:, position_ids]

    def build_sequence(self, tokenized: TokenizedMessageTree, root_length) -> Dict:
        all_input_ids = []
        all_loss_masks = []
        all_crops = []
        all_depth = []
        all_query_masks = []
        all_token_pooling = []
        all_patch_pos_ids = []
        all_position_ids = []
        mrope_chunks = []
        all_vit_patch_grids = []
        all_label_kinds = []
        all_subsegment_ids = []
        segmentation_labels = []
        patch_regions = []
        image_pos_ids = []
        point_labels = []
        token_pooling_offset = 0
        patch_pos_t_offset = 0
        total_sequence_length = 0
        n_image_tokens = 0
        mrope_cursor = {0: 0}
        for part, on_position, subsegment_id, weight, is_leaf_message in flatten_tree(tokenized, root_length):
            all_input_ids.append(part.tokens)

            if part.other_data and "null_labels" in part.other_data:
                label_kinds = np.where(part.other_data["null_labels"], 1, 0)
            else:
                label_kinds = np.zeros([len(part.tokens)], dtype=np.int32)
            if is_leaf_message:
                label_kinds[-1] = 2
            all_label_kinds.append(label_kinds)
            if subsegment_id is not None:
                all_subsegment_ids.append(np.full([len(part.tokens)], subsegment_id, dtype=np.int32))
            if part.images is not None:
                pooled_idx_with_offset = np.where(
                    part.token_pooling >= 0,
                    part.token_pooling + token_pooling_offset,
                    part.token_pooling,
                    )
                token_pooling_offset += n_vit_patches(part.images)
                all_crops.append(part.images)
                if self.image_preprocessor.depth_input:
                    all_depth.append(
                        part.depth_patches if part.depth_patches is not None
                        else np.zeros(part.images.shape[:-1] + (self.query_patch_px,), np.uint8))
                all_token_pooling.append(pooled_idx_with_offset)
                if self.query_channel:
                    # Zero-fill every image part that has no plane (the NL leg, video, ...) so this
                    # key exists on EVERY example with images -- `pack` concatenates keys on axis 0
                    # and KeyErrors on an example that is missing one.
                    all_query_masks.append(
                        part.query_masks if part.query_masks is not None
                        else np.zeros(part.images.shape[:2] + (self.query_patch_px,), np.uint8))
                if part.vit_patch_grids is not None:
                    all_vit_patch_grids.append(part.vit_patch_grids)
                if part.patch_pos_ids is not None:
                    pos = part.patch_pos_ids.copy()
                    pos[..., 0] += patch_pos_t_offset
                    used = part.token_pooling[part.token_pooling >= 0]
                    if used.size:
                        patch_pos_t_offset = int(pos.reshape(-1, 3)[used, 0].max()) + 1
                    all_patch_pos_ids.append(pos)
            if part.other_data and "image_pos_ids" in part.other_data:
                image_pos_ids.append(part.other_data["image_pos_ids"])

            all_loss_masks.append(np.full([len(part.tokens)], weight, dtype=np.float32))
            if self.mrope:
                cur = mrope_cursor[on_position]
                if part.position_ids is not None:
                    coords = part.position_ids + cur
                    cur = int(coords.max()) + 1
                else:
                    n = len(part.tokens)
                    coords = np.tile(np.arange(cur, cur + n, dtype=np.int32)[:, None], [1, 3])
                    cur += n
                mrope_cursor[on_position + len(part.tokens)] = cur
                all_position_ids.append(coords)
            else:
                all_position_ids.append(np.arange(on_position, on_position+len(part.tokens)))
                if self.use_multimodal_rope:
                    mrope_chunks.append((on_position, part.tokens, part.vit_patch_grids))

            if part.other_data and "point_labels" in part.other_data:
                point_labels.append(part.other_data["point_labels"])
            if part.other_data and "segmentation_labels" in part.other_data:
                segmentation_labels.append(part.other_data["segmentation_labels"])
            if part.other_data and "patch_regions" in part.other_data:
                patch_regions.append(part.other_data["patch_regions"])
            total_sequence_length += len(part.tokens)
            if self.max_sequence_len is not None and total_sequence_length >= self.max_sequence_len:
                break

        all_label_kinds = np.concatenate(all_label_kinds, 0)
        input_ids = np.concatenate(all_input_ids, 0)
        position_ids = np.concatenate(all_position_ids, 0)
        if self.use_multimodal_rope:
            position_ids = self.to_mrope_position_ids(position_ids, mrope_chunks)

        # Labels built by shifting the input ids, but segment ends use EOS, not the token
        # from the next segment over
        target_tokens = np.zeros_like(input_ids)
        targets = input_ids.copy()
        target_tokens[:-1] = targets[1:]
        target_tokens[all_label_kinds == 2] = self.tokenizer.eos_token_id

        # Loss masks are shifted to match the target ids
        loss_mask = np.concatenate(all_loss_masks, 0)
        if self.any_numeric_filler_loss:
            # masked numeric tokens keep their weight but can be any numeric token
            any_numeric = (all_label_kinds == 1) & np.isin(input_ids, self.numeric_ids)
            any_numeric[0] = False
            any_numeric[1:] &= all_label_kinds[:-1] != 2  # that target is an EOS
            target_tokens[:-1][any_numeric[1:]] = ANY_NUMERIC_TOKEN
            all_label_kinds = np.where(any_numeric, 0, all_label_kinds)
        loss_mask[all_label_kinds == 1] = 0  # tokens marked as non-labels
        loss_mask_shifted = np.zeros_like(loss_mask)
        loss_mask_shifted[:-1] = loss_mask[1:]
        # EOS target weight should match the input token weight
        loss_mask_shifted[all_label_kinds == 2] = loss_mask[all_label_kinds == 2]

        out = {
            "input_tokens": input_ids,
            "target_tokens": target_tokens,
            "loss_masks": loss_mask_shifted,
            "position_ids": position_ids,
        }
        if self.image_pos_ids:
            if image_pos_ids:
                out["image_pos_ids"] = np.concatenate(image_pos_ids, 0)
            else:
                out["image_pos_ids"] = np.zeros([0, 1 if self.image_pos_ids == "one_d" else 3], dtype=np.int32)
        if point_labels:
            out["point_labels"] = np.concatenate(point_labels, 0)
        elif all_crops:
            out["point_labels"] = np.full([0, 6], -1, dtype=np.int32)

        if all_subsegment_ids:
            out["subsegment_ids"] = np.concatenate(all_subsegment_ids, 0)

        if all_crops:
            out["images"] = np.concatenate(all_crops, 0)
            if all_depth:
                out["depth_patches"] = np.concatenate(all_depth, 0)
            out["token_pooling"] = np.concatenate(all_token_pooling, 0)
            if all_query_masks:
                out["query_masks"] = np.concatenate(all_query_masks, 0)
        if all_vit_patch_grids:
            out["vit_patch_grids"] = np.concatenate(all_vit_patch_grids, 0)
        if all_crops:
            if all_patch_pos_ids:
                out["patch_pos_ids"] = np.concatenate(all_patch_pos_ids, 0)

        if patch_regions:
            out["patch_regions"] = np.concatenate(patch_regions, 0)
        elif all_crops:
            n_patches, n_subpatches = out["token_pooling"].shape
            out["patch_regions"] = np.full([0, n_patches], -1, dtype=np.float32)

        if segmentation_labels:
            out["segmentation_labels"] = np.concatenate(segmentation_labels, 0)
        elif all_crops:
            n_patches, n_subpatches = out["token_pooling"].shape
            out["segmentation_labels"] = np.zeros(
                [0, n_patches, n_subpatches, self.grounding_preprocessor.patch_location**2],
                dtype=np.float32
            )
        return out

    def tokenize_message(self, message: InterleavedText, rng, mm_metadata, image_pos_ids=None,
                         is_answer=True, crop_draw: Optional[dict] = None) -> List[TokenizedVisionData]:
        """`crop_draw`, shared by every message of one example, holds the high-res choice drawn at
        its first image so the rest reuse it; None draws per image."""
        mm_parts = []
        for element in message.multi_modal:
            if isinstance(element, ImageMsg):
                try:
                    if isinstance(element.source, VideoFrame):
                        image = load_frame(element.source.video, element.source.timestamp)
                    else:
                        image = load_image(element.source)
                except Exception as e:
                    e.add_note(f"Could not load image: {element.source}")
                    raise e
                kw = {}
                if crop_draw is not None:
                    if "high_res" not in crop_draw:
                        crop_draw["high_res"] = self.image_preprocessor.draw_high_res(
                            self.is_training, rng)
                    kw["high_res"] = crop_draw["high_res"]
                tok = self.image_preprocessor(
                    image, is_training=self.is_training, rng=rng, depth=element.depth, **kw)
                if self.image_pos_ids:
                    image_pos_ids = self._build_image_pos_ids(tok, image_pos_ids)
                    tok.other_data = dict(image_pos_ids=image_pos_ids)
                mm_parts.append(tok)
                meta = dict(image_size=image.shape[:2][::-1], vit_patch_mapping=tok.token_mapping,
                            token_pooling=tok.token_pooling,
                            coord_grid=patch_coord_grid(
                                tok.token_mapping.shape,
                                self.grounding_preprocessor.patch_location))
                if element.K is not None:
                    meta["K"] = element.K
                if tok.metadata is not None:
                    meta.update(**tok.metadata)
                if self.include_image:
                    meta["image_path"] = element.source
                    meta["image"] = image
                mm_metadata.append(meta)
            elif isinstance(element, VideoMsg):
                if self.mrope:
                    raise NotImplementedError("M-RoPE is not implemented for video inputs")
                if self.dynamic_images:
                    # Dynamic images are [n_patches, patch_dim] while the video preprocessor is
                    # fixed-resolution and produces [n_frames, n_patches_per_frame, patch_dim], so
                    # the two cannot share the `images` tensor. Supporting both needs the video
                    # preprocessor to size frames with `build_dynamic_crop` and flatten frames into
                    # the patch axis; until then dynamic mode is image-only.
                    raise NotImplementedError(
                        "crop_mode='dynamic' does not support video yet: the video preprocessor "
                        "still emits fixed-size crops, which have a different `images` layout")
                video = element.source
                if isinstance(video, ImageFilesAsVideo):
                    size = (video.frame_size or
                            self.video_preprocessor.image_preprocessor.base_image_input_size)
                    video = VideoFrames(
                        np.stack([np.asarray(load_pil_image(x).resize(size)) for x in video.images], 0),
                        timestamps=video.timestamps,
                        target_fps=None
                    )
                elif isinstance(video, VideoFrames):
                    pass
                else:
                    try:
                        video = self.video_preprocessor.load_video(
                            video, element.clip,
                            subtitle=element.subtitles,
                            decode_method=element.decode_method,
                            is_training=self.is_training,
                            fake_timestamp_fps=element.fake_timestamp_fps,
                            **element.sampler_overrides
                        )
                    except Exception as e:
                        e.add_note(f"Could not load video: {message}")
                        raise e
                tok = self.video_preprocessor(video, None)
                if self.image_pos_ids:
                    image_pos_ids = self._build_image_pos_ids(tok, image_pos_ids)
                    tok.other_data = dict(image_pos_ids=image_pos_ids)
                mm_parts.append(tok)
                meta = dict(image_size=video.frames[0].shape[:2][::-1],
                            vit_patch_mapping=tok.token_mapping,
                            token_pooling=tok.token_pooling,
                            timestamps=video.timestamps)
                if self.include_image:
                    meta["video"] = element.source
                mm_metadata.append(meta)
            else:
                grounding = self.grounding_preprocessor(element, mm_metadata, is_answer)
                assert isinstance(grounding, str) or isinstance(grounding.tokens, (str, MaskedText)), \
                    "a grounding element must hand back text for the preprocessor to tokenize"
                mm_parts.append(grounding)

        # Get interleaved text/mm pieces
        text_parts = message.text.split(PLACEHOLDER)

        assert len(text_parts) == len(mm_parts) + 1
        parts = text_parts[:1] + flatten_lists(zip(mm_parts, text_parts[1:]))

        # Tokenize the various parts, we do this while grouping bits of continuous text into
        # runs to avoid token-splitting errors
        run = []
        merged = []

        def flush_run():
            if any(text for text, _ in run):
                merged.append(_encode_segments(self.tokenizer, run))
            run.clear()

        def encode_alone(part):
            flush_run()
            if isinstance(part.tokens, MaskedText):
                enc = encode_masked_text(part.tokens, self.tokenizer)
                part.tokens = enc.tokens
                part.other_data = dict(part.other_data or {}, **enc.other_data)
            elif isinstance(part.tokens, str):
                part.tokens = self.tokenizer.encode(part.tokens)
            merged.append(part)

        for part in parts:
            if isinstance(part, str):
                run.append((part, False))
            elif isinstance(part.tokens, (str, MaskedText)):
                # Text before or after special tokens in the grounding text get merged
                # in with the surrounding text. This avoids token splitting while keeping
                # the grounding tokens / image tokens aligned with their corresponding visual data
                segments = (part.tokens.segments if isinstance(part.tokens, MaskedText)
                            else [(part.tokens, False)])
                head, middle, tail = _split_at_grounding_tokens(segments)
                if not middle:
                    # No grounding token to merge around, e.g. a `MaskedText` that only carries a
                    # loss mask, so encode it on its own
                    encode_alone(part)
                    continue
                run.extend(head)
                flush_run()
                mid = _encode_segments(self.tokenizer, middle)
                part.tokens = mid.tokens
                if mid.other_data:
                    part.other_data = dict(part.other_data or {}, **mid.other_data)
                merged.append(part)
                run.extend(tail)
            else:
                encode_alone(part)
        flush_run()
        return merged, image_pos_ids

    def tokenize_messages(self, messages: MessageTree, rng, mm_data, image_pos_ids=None,
                          crop_draw: Optional[dict] = None) -> TokenizedMessageTree:
        prefix = []
        for ix, msg in enumerate(messages.prefix):
            tokens, image_pos_ids = self.tokenize_message(
                msg.content, rng, mm_data, is_answer=msg.is_assistant, crop_draw=crop_draw)
            if isinstance(msg, AssistantMessage):
                prefix.append(TokenizedMessage(msg.role, tokens, weight=msg.weight))
            else:
                prefix.append(TokenizedMessage(msg.role, tokens))
        branches = []
        for branch in messages.branches:
            branches.append(self.tokenize_messages(branch, rng, list(mm_data), image_pos_ids,
                                                   crop_draw=crop_draw))
        return TokenizedMessageTree(prefix, branches)

    def _build_image_pos_ids(self, tokenized, prev_pos_ids) -> np.ndarray:
        tokens = tokenized.tokens
        mapping = tokenized.token_mapping
        if self.image_pos_ids == "one_d":
            tokens = tokens[(
                (tokens == self.tokenizer.image_patch_token_id)  |
                (tokens == self.tokenizer.image_low_res_token_id)
            )]
            pos_ids = np.cumsum(tokens == self.tokenizer.image_patch_token_id)
            pos_ids = np.maximum(pos_ids-1, 0)
            if prev_pos_ids is not None:
                pos_ids += prev_pos_ids.max() + 1
            return pos_ids[:, None]
        else:
            if len(mapping.shape) == 3:
                if prev_pos_ids is None:
                    raise NotImplementedError()
                ts, h, w = mapping.shape
            else:
                h, w = mapping.shape
                ts = 1
            pooling_size = int(np.sqrt(tokenized.token_pooling.shape[-1]))
            h = (h + pooling_size - 1) // pooling_size
            w = (w + pooling_size - 1) // pooling_size
            if self.image_pos_ids == "twh":
                coords = np.stack([
                    np.tile(np.arange(ts)[:, None, None], [1, h, w]),
                    np.tile(np.arange(h)[None, :, None], [ts, 1, w]),
                    np.tile(np.arange(w)[None, None, :], [ts, h, 1])
                ], -1)
            elif self.image_pos_ids == "t-wh-ordered":
                ix = np.arange(ts*h*w, dtype=np.int64).reshape(ts, h, w)
                coords = np.stack([
                    np.tile(np.arange(ts)[:, None, None], [1, h, w]),
                    ix, np.transpose(ix, [0, 2, 1])], -1)
            else:
                raise NotImplementedError(self.image_pos_ids)
            coords = coords.reshape(-1, 3)
            # `dynamic` has a single crop and no global/low-res crop, so there is nothing to
            # reserve a leading position block for
            is_dynamic = tokenized.vit_patch_grids is not None
            if len(mapping.shape) == 2 and not is_dynamic:
                if self.image_pos_ids == "twh":
                    # FIXME here we hard-code assume there a 14x14 global image first
                    coords[:, 0] += 1
                    global_coords = np.stack([
                        np.zeros([14, 14], dtype=np.int32),
                        np.tile(np.arange(14)[:, None], [1, 14]),
                        np.tile(np.arange(14)[None, :], [14, 1])
                    ], -1).reshape(-1, 3)
                    coords = np.concat([global_coords, coords], 0)
                else:
                    raise NotImplementedError(self.image_pos_ids)
            if prev_pos_ids is not None:
                coords[:, 0] += prev_pos_ids[:, 0].max() + 1
            return coords

    def __call__(self, example, rng=np.random):
        messages: MessageTree
        if isinstance(example, dict):
            weight = example.get("weight")
            # Videos must be decoded before the data formatter runs since some of the tracking tasks
            # are constructed based on the decoded video
            example = maybe_decode_example_video(example, self.video_preprocessor, self.is_training)
            try:
                messages, formatter_metadata = self.formatter(example, self.is_training, self.for_inference, rng)
            except Exception as e:
                e.add_note(f"Error formatting example: {example}")
                raise e
        else:
            weight = None
            messages = example
            formatter_metadata = {}

        # Apply chat template
        messages = apply_chat_template(self.tokenizer, self.message_format, messages)

        # shuffle branches. this might matter if we truncate the messages to a max sequence length
        shuffle_branches(messages, rng)

        # Tokenize and collect metadata about multi-modal objects (e.g., image sizes)
        mm_data = []
        per_example = getattr(self.image_preprocessor, "high_res_per_example", False)
        tokenized = self.tokenize_messages(messages, rng, mm_data,
                                           crop_draw={} if per_example else None)

        # Pull everything into a sequence
        weight = self.default_message_weight.with_overrides(weight)
        out = self.build_sequence(tokenized, root_length=weight.root_length)
        if isinstance(example, dict) and example.get("must_fit"):
            check_must_fit(out, len(messages.branches), self.max_sequence_len)

        # Truncate to max_sequence_len
        self._maybe_truncate_example(out)
        if weight.per_point_decision:
            apply_per_decision(out["loss_masks"], out["target_tokens"], self.point_patch_id)

        # Apply example weighting besides root_len
        weight_scaling = 1 if weight.weight is None else weight.weight
        if weight.root_subsegments and messages.branches:
            n_non_truncated_subsegment = len(np.unique(out["subsegment_ids"])) - 1
            weight_scaling /= np.sqrt(n_non_truncated_subsegment)
        if weight_scaling != 1:
            out["loss_masks"] *= weight_scaling
        if weight.min_total:
            apply_min_total(out["loss_masks"], weight.min_total)

        # Aggregate metadata
        if isinstance(example, dict):
            metadata = example.get("metadata", {})
        else:
            metadata = {}

        if formatter_metadata:
            metadata.update(formatter_metadata)
        metadata["image_group_size"] = [x["image_size"] for x in mm_data]
        if len(mm_data) == 1:
            metadata.update(mm_data[0])
        metadata["mm_metadata"] = mm_data
        out["metadata"] = metadata
        return out

    def _maybe_truncate_example(self, ex):
        (
            point_patch_id, point_subpatch_id, point_loc_id, seg_mask_id, center_patch_id,
        ) = self.point_tokens[:5]

        # is_special_token = np.any(ex["input_tokens"][:, None] == np.array(self.point_tokens)[None, :], -1)
        # vals = np.argwhere(is_special_token)[:, 0]
        # if len(vals) > 0:
        #     self.max_sequence_len = vals[min(len(vals), 4)-1, np.random.randint(len(vals))]
        # else:
        #     self.max_sequence_len = 2048

        if self.max_sequence_len and (self.max_sequence_len < len(ex["input_tokens"])):
            truncate_to = self.max_sequence_len
            input_tokens = ex["input_tokens"]
            # This isn't technically required, but it makes life much easier since we can assume
            # sequences of grounding tokens in the labels/inputs are never broken up by truncation
            # `point_loc_id` is included so the kept sequence never *ends* on a location token: the
            # model adds its location embedding to the following position, which truncation would
            # otherwise have removed.
            grounding_ids = [
                point_patch_id, point_subpatch_id, point_loc_id, center_patch_id,
            ]
            while truncate_to > 0 and (
                input_tokens[truncate_to] in grounding_ids or
                input_tokens[truncate_to-1] in grounding_ids
            ):
                truncate_to -= 1

            if self.is_training:
                ex["n_truncated"] = np.array([len(ex["input_tokens"]) - truncate_to])

            # The image-side tensors are indexed by patch or by visual token, not by sequence
            # position, so a token count is the wrong slice for them. It was harmless while a crop
            # grid had fewer rows than the sequence length, but `dynamic` lets one image carry more
            # patches than that, and truncating `images` there silently drops patches that
            # `vit_patch_grids` and `token_pooling` still point at.
            image_side = {"images", "image_masks", "depth_patches", "token_pooling", *DYNAMIC_CROP_KEYS}
            for k, v in ex.items():
                if k in image_side:
                    continue
                # Multimodal RoPE position ids are (n_axes, seq_len); tiled M-RoPE's are (seq_len, n_axes)
                if k == "position_ids" and v.ndim == 2 and not self.mrope:
                    ex[k] = v[..., :truncate_to]
                else:
                    ex[k] = v[:truncate_to]
            input_tokens = ex["input_tokens"]
            if ex["loss_masks"].sum() == 0:
                raise ValueError("All loss tokens truncated")
            if "point_labels" in ex:
                n_patches = (
                    (input_tokens == point_patch_id).sum()
                    + (input_tokens == center_patch_id).sum()
                )
                ex["point_labels"] = ex["point_labels"][:n_patches]
            if "segmentation_labels" in ex:
                n_masks = (input_tokens == seg_mask_id).sum()
                ex["segmentation_labels"] = ex["segmentation_labels"][:n_masks]
            if "patch_regions" in ex:
                n_regions = PointLabel.is_region(ex["point_labels"][:, -1]).sum()
                ex["patch_regions"] = ex["patch_regions"][:n_regions]
        elif self.max_sequence_len and self.is_training:
            ex["n_truncated"] = np.zeros([1])

        # Sanity check
        input_ids = ex["input_tokens"]
        n_patch = (
            (input_ids == point_patch_id).sum()
            + (input_ids == center_patch_id).sum()
        )
        n_subpatch = (input_ids == point_subpatch_id).sum()
        n_loc = (input_ids == point_loc_id).sum()
        if "point_labels" in ex:
            points_targets = ex["point_labels"]
            assert np.all(points_targets[:, 0] >= 0)
            assert len(points_targets) == n_patch
            assert (points_targets[:, 1] >= 0).sum() == n_subpatch
            assert (points_targets[:, 2] >= 0).sum() == n_loc
        else:
            assert n_patch == 0
            assert n_subpatch == 0
            assert n_loc == 0

        if "patch_regions" in ex:
            if "point_labels" in ex:
                labels = ex["point_labels"][:, -1]
                if self.grounding_preprocessor.segmentation_region_loss:
                    is_region = (labels == PointLabel.region_for_mask) | (labels == PointLabel.region)
                else:
                    is_region = (labels == PointLabel.region)
                n_regions = is_region.sum()
            else:
                n_regions = 0
            assert len(ex["patch_regions"]) == n_regions

        n_masks = (input_ids == seg_mask_id).sum()
        if "segmentation_labels" in ex:
            if "point_labels" in ex:
                n_seg_patch = (ex["point_labels"][:, -1] == PointLabel.region_for_mask).sum()
            else:
                n_seg_patch = 0
            assert n_masks == len(ex["segmentation_labels"])
            assert n_masks == n_seg_patch
        else:
            assert n_masks == 0
        return ex

    def get_output_shapes(self):
        # Describes how to pad the outputs
        specs = []
        if self.image_preprocessor is not None and self.max_images:
            image_shapes = self.image_preprocessor.get_output_shapes()
            tokens_shape = image_shapes.pop("tokens") * self.max_images
            for k, v in image_shapes.items():
                assert k in ["images", "image_masks", "depth_patches", "token_pooling", "patch_pos_ids"] + DYNAMIC_CROP_KEYS
                new_shape = list(v.shape)
                # Dim 0 is the per-image axis for all of these: crops (or patches, when the
                # `dynamic` mode drops the crop axis), visual tokens, or n_images
                new_shape[0] *= self.max_images
                image_shapes[k] = TensorSpec(tuple(new_shape), v.dtype)
            if self.dynamic_images:
                # `tokens` normally comes from the video spec below; supply it from the images
                # instead when video is skipped. Only done in the dynamic case so the token bound
                # for the multi-crop modes stays exactly as it was.
                image_shapes["tokens"] = tokens_shape
            specs.append(image_shapes)
        # Dynamic images are [n_patches, patch_dim] but the video preprocessor emits
        # [n_frames, n_patches_per_frame, patch_dim], so their `images` specs cannot be merged.
        # `tokenize_message` raises if a video example actually shows up in dynamic mode.
        if not self.dynamic_images:
            specs.append(self.video_preprocessor.get_output_shapes())
        # Assume for now up to one video following Molmo2's limitations
        spec = TensorSpec.max_dictionaries(*specs)
        if self.image_preprocessor.depth_input and "images" in spec:
            spec["depth_patches"] = TensorSpec(
                tuple(spec["images"].shape[:-1]) + (self.query_patch_px,), np.uint8)
        max_seq_len = self.max_sequence_len
        if max_seq_len:
            if spec["tokens"].shape[0] > max_seq_len:
                raise ValueError(f"Max sequence length {spec['tokens'].shape[0]} is greater than preprocessor max token length {max_seq_len}")
            spec["tokens"] = TensorSpec([max_seq_len], np.int64)
        else:
            # Unknown since we don't have a bound on the number of tokens
            spec["tokens"] = TensorSpec([None], np.int64)
        if self.query_channel and "images" in spec:
            # Same [n_images, n_patches] shape as `images`, one value per pixel instead of three.
            # uint8 on purpose: the collator pads uint8 with 0, which is exactly "no marker".
            spec["query_masks"] = TensorSpec(
                tuple(spec["images"].shape[:2]) + (self.query_patch_px,), np.uint8)
        spec["point_labels"] = VariablePaddingSpec([0, 6], np.int64)
        label_dim = self.grounding_preprocessor.patch_location**2
        spec["segmentation_labels"] = VariablePaddingSpec([0, 1, 1, label_dim], np.float32)
        if self.grounding_preprocessor.segmentation_region_loss:
            spec["patch_regions"] = VariablePaddingSpec([0, 1], np.float32)
        if self.image_pos_ids:
            if self.image_pos_ids == "one_d":
                spec["image_pos_ids"] = VariablePaddingSpec([0, 1], np.int64)
            else:
                spec["image_pos_ids"] = VariablePaddingSpec([0, 3], np.int64)
        return spec

