import dataclasses
from dataclasses import dataclass
from typing import Any, Optional, Dict, List

import numpy as np
from omegaconf import DictConfig, OmegaConf

from olmo.config import BaseConfig

from olmo.preprocessing.multicrop_preprocessor import MultiCropConfig
from olmo.preprocessing.video_preprocessor import VideoPreprocessorConfig, maybe_decode_example_video
from olmo.util import flatten_lists

from olmo.data.video_loader import VideoFrames
from olmo.data.data_formatter import DataFormatter
from olmo.models.molmo2.grounding_formatter import GroundingPreprocessor
from olmo.message import InterleavedText, ImageMsg, VideoMsg, \
    MessageTree, AssistantMessage, UserMessage, SystemMessage, PLACEHOLDER, Role, BoundingBoxes3D
from olmo.preprocessing.image_preprocessor import load_image
from olmo.nn.llm import MROPE_AXES
from olmo.preprocessing.multimodal_preprocessor import get_multimodal_rope_index
from olmo.preprocessing.preprocessor_utils import TokenizedVisionData, TensorSpec, shuffle_branches, \
    TokenizedMessage, TokenizedMessageTree, flatten_tree, apply_chat_template, n_vit_patches, \
    MaskedText, encode_masked_text, DYNAMIC_CROP_KEYS
from olmo.preprocessing.text_preprocessor import MessageWeight


class Molmo2PreprocessorConfig(BaseConfig):

    video: VideoPreprocessorConfig = dataclasses.field(default_factory=VideoPreprocessorConfig)
    """Video preprocessor"""

    image: MultiCropConfig = dataclasses.field(default_factory=MultiCropConfig)
    """Image preprocessor"""

    grounding: GroundingPreprocessor = dataclasses.field(default_factory=GroundingPreprocessor)
    """Grounding preprocessor"""

    message_format: str = "qwen3"
    """Chat template"""

    loss_token_weighting: Optional[str] = "none"
    """How to weight loss tokens"""

    @classmethod
    def build_from_legacy_config(cls, config: DictConfig, message_format, grounding_preprocessor) -> DictConfig:
        assert not config.max_answer_len
        assert not config.last_message_loss_only
        assert not config.max_text_tokens
        return OmegaConf.structured(Molmo2PreprocessorConfig(
            image=config.image,
            video=VideoPreprocessorConfig.build_from_legacy_config(config),
            grounding=grounding_preprocessor,
            message_format=message_format,
            loss_token_weighting=config.loss_token_weighting,
        ))

    def build(
        self,
        data_formatter: DataFormatter, tokenizer, vit_preprocessor, max_seq_len,
        for_inference=False, is_training=False, include_image=False,
        use_multimodal_rope=False, mrope_spatial_reset=False,
    ):
        video_preprocessor = self.video.build_video_preprocessor(tokenizer, vit_preprocessor)
        image_preprocessor = self.image.build_image_preprocessor(tokenizer, vit_preprocessor, None)[0]
        return Molmo2ExamplePreprocessor(
            data_formatter,
            tokenizer,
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
        )


@dataclass
class Molmo2ExamplePreprocessor:
    """Preprocesses examples dictionaries as returned by our data loaders

    Includes loading the multi-modal data and formatting the text for the LLM
    """
    formatter: DataFormatter
    tokenizer: Any
    grounding_preprocessor: GroundingPreprocessor
    image_preprocessor: Any
    video_preprocessor: Any
    default_message_weight: MessageWeight = dataclasses.field(default_factory=MessageWeight)
    max_sequence_len: Optional[int] = None
    max_images: Optional[int] = None
    message_format: str = "qwen3"
    for_inference: bool = False
    is_training: bool = False
    include_image: bool = False
    use_multimodal_rope: bool = False
    """Emit 3D (t, h, w) position ids instead of a flat sequence index. Requires dynamic crops."""
    mrope_spatial_reset: bool = False

    def __post_init__(self):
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
        position counter by `max(grid_h, grid_w)`, so token offsets and position offsets diverge.

        Rather than rewrite the traversal, translate: build a lookup from token offset to 3-axis
        position, then index it with the 1-D ids that were already computed. That keeps the existing
        branch/carry-over arithmetic as the single source of truth for *which* token offset each token
        has. The lookup comes from running `get_multimodal_rope_index` over the tree **prefix**, which
        is where images live; branches are text-only, so beyond the prefix all three axes advance
        together and the table is extended linearly.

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
        all_token_pooling = []
        all_position_ids = []
        mrope_chunks = []
        all_vit_patch_grids = []
        all_segment_ends = []
        all_subsegment_ids = []
        token_pooling_offset = 0
        total_sequence_length = 0
        for part, on_position, subsegment_id, weight, is_leaf_message in flatten_tree(tokenized, root_length):
            all_input_ids.append(part.tokens)
            segment_ends = np.zeros([len(part.tokens)], dtype=bool)
            if is_leaf_message:
                segment_ends[-1] = True
            all_segment_ends.append(segment_ends)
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
                all_token_pooling.append(pooled_idx_with_offset)
                if part.vit_patch_grids is not None:
                    all_vit_patch_grids.append(part.vit_patch_grids)
            part_loss_mask = np.full([len(part.tokens)], weight, dtype=np.float32)
            if part.other_data and "null_labels" in part.other_data:
                # Tokens the model should not be trained to predict (e.g. the filler distance of a
                # 2d point rendered as 3d_pointing). Zeroed on the INPUT positions so the shift below
                # moves the zero onto the position that predicts them; multiplied in so the
                # message-level weight still applies to everything else.
                part_loss_mask *= ~np.asarray(part.other_data["null_labels"], dtype=bool)
            all_loss_masks.append(part_loss_mask)
            all_position_ids.append(np.arange(on_position, on_position+len(part.tokens)))
            if self.use_multimodal_rope:
                mrope_chunks.append((on_position, part.tokens, part.vit_patch_grids))
            total_sequence_length += len(part.tokens)

        all_segment_ends = np.concatenate(all_segment_ends, 0)
        if not self.max_sequence_len:
            assert all_segment_ends[-1]
        input_ids = np.concatenate(all_input_ids, 0)
        position_ids = np.concatenate(all_position_ids, 0)
        if self.use_multimodal_rope:
            position_ids = self.to_mrope_position_ids(position_ids, mrope_chunks)

        # Labels built by shifting the input ids, but segment ends use EOS, not the token
        # from the next segment over
        target_tokens = np.zeros_like(input_ids)
        target_tokens[:-1] = input_ids[1:]
        target_tokens[all_segment_ends] = self.tokenizer.eos_token_id

        # Loss masks are shifted to match the target ids
        loss_mask = np.concatenate(all_loss_masks, 0)
        loss_mask_shifted = np.zeros_like(loss_mask)
        loss_mask_shifted[:-1] = loss_mask[1:]
        loss_mask_shifted[all_segment_ends] = loss_mask[all_segment_ends]

        out = {
            "input_tokens": input_ids,
            "target_tokens": target_tokens,
            "loss_masks": loss_mask_shifted,
            "position_ids": position_ids,
        }

        if all_subsegment_ids:
            out["subsegment_ids"] = np.concatenate(all_subsegment_ids, 0)
        if all_crops:
            out["images"] = np.concatenate(all_crops, 0)
            out["token_pooling"] = np.concatenate(all_token_pooling, 0)
        if all_vit_patch_grids:
            out["vit_patch_grids"] = np.concatenate(all_vit_patch_grids, 0)
        return out

    def tokenize_message(self, message: InterleavedText, rng, mm_metadata) -> List[TokenizedVisionData]:
        mm_parts = []
        for element in message.multi_modal:
            if isinstance(element, ImageMsg):
                try:
                    image = load_image(element.source)
                except Exception as e:
                    e.add_note(f"Could not load image: {element.source}")
                    raise e
                meta = dict(image_size=image.shape[:2][::-1])
                if element.K is not None:
                    meta["K"] = element.K
                if self.include_image:
                    meta["image_path"] = element.source
                    meta["image"] = image
                mm_metadata.append(meta)
                mm_parts.append(self.image_preprocessor(image, is_training=self.is_training, rng=rng))
            elif isinstance(element, VideoMsg):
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
                if not isinstance(video, VideoFrames):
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
                meta = dict(image_size=video.frames[0].shape[:2][::-1],
                            timestamps=video.timestamps)
                if self.include_image:
                    meta["video"] = element.source
                mm_metadata.append(meta)
                mm_parts.append(self.video_preprocessor(video, None))
            else:
                # Groundings are usually plain strings that get tokenized with the surrounding text.
                # One that needs a per-token loss mask returns MaskedText instead; encode it here, per
                # segment, so the mask stays token-aligned. The merge below then keeps it as its own
                # chunk rather than folding it into the text.
                grounding = self.grounding_preprocessor(element, mm_metadata)
                if isinstance(grounding, MaskedText):
                    grounding = encode_masked_text(grounding, self.tokenizer)
                mm_parts.append(grounding)

        # Get interleaved text/mm pieces
        text_parts = message.text.split(PLACEHOLDER)
        assert len(text_parts) == len(mm_parts) + 1
        parts = text_parts[:1] + flatten_lists(zip(mm_parts, text_parts[1:]))

        # Merge the text parts since they should be tokenized together as one string; this
        # stops word pieces getting incorrectly split if they cross part boundaries
        text = []
        merged = []
        for part in parts:
            if isinstance(part, str):
                if part:
                    text.append(part)
            else:
                if text:
                    merged.append(TokenizedVisionData(self.tokenizer.encode("".join(text)), None))
                    text.clear()
                merged.append(part)
        if text:
            merged.append(TokenizedVisionData(self.tokenizer.encode("".join(text)), None))
        return merged

    def tokenize_messages(self, messages: MessageTree, rng, mm_data) -> TokenizedMessageTree:
        prefix = []
        for ix, msg in enumerate(messages.prefix):
            tokens = self.tokenize_message(msg.content, rng, mm_data)
            prefix.append(TokenizedMessage(msg.role, tokens))
        branches = []
        for branch in messages.branches:
            branches.append(self.tokenize_messages(branch, rng, list(mm_data)))
        return TokenizedMessageTree(prefix, branches)

    def __call__(self, example, rng=np.random):
        messages: MessageTree
        if isinstance(example, dict):
            weight = example.get("weight")
            # The formatter filters per-frame video targets to the sampled frames, so it needs
            # the decoded timestamps; this preprocessor otherwise decodes after formatting.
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
        tokenized = self.tokenize_messages(messages, rng, mm_data)

        # Pull everything into a sequence
        weight = self.default_message_weight.with_overrides(weight)
        out = self.build_sequence(tokenized, root_length=weight.root_length)

        # Truncate to max_sequence_len
        if self.max_sequence_len is not None:
            truncate_to = self.max_sequence_len

            if not self.for_inference:
                # No point in including tokens that are not followed by any loss tokens.
                # Removing them might improve packing efficiency
                last_loss_token = np.argwhere(out["loss_masks"] != 0).max() + 1
                truncate_to = min(truncate_to, last_loss_token)
                if truncate_to == 0:
                    raise ValueError(f"Truncation to {truncate_to} removed all loss tokens")

            # FIXME for interleaved image/text we might want to support truncating
            # images, but for now we can't since it will throw off the token_pooling mapping
            assert np.all(out["input_tokens"][truncate_to:] != self.tokenizer.image_patch_token_id)

            # truncate and track some truncation statistics
            formatter_metadata["n_tokens_truncated"] = len(out["input_tokens"]) - truncate_to
            if "subsegment_ids" in out:
                subsegment_ids = out["subsegment_ids"]
                subsegment_ids_trunc = subsegment_ids[:truncate_to]
                formatter_metadata["n_segments_truncated"] = len(np.unique(subsegment_ids)) - len(np.unique(subsegment_ids_trunc))
                out["subsegment_ids"] = subsegment_ids_trunc
            for k in ["input_tokens", "target_tokens", "loss_masks", "position_ids"]:
                if k in out:
                    # Multimodal RoPE position ids are (n_axes, seq_len), so the sequence axis is last
                    out[k] = out[k][..., :truncate_to] if out[k].ndim == 2 else out[k][:truncate_to]

        # Apply example weighting besides root_len
        weight_scaling = 1 if weight.weight is None else weight.weight
        if weight.root_subsegments and messages.branches:
            n_non_truncated_subsegment = len(np.unique(out["subsegment_ids"])) - 1
            weight_scaling /= np.sqrt(n_non_truncated_subsegment)
        if weight_scaling != 1:
            out["loss_masks"] *= weight_scaling

        # Aggregate metadata
        if "metadata" in example or formatter_metadata or mm_data:
            metadata = example.get("metadata", {})
            if formatter_metadata:
                metadata.update(formatter_metadata)
            if len(mm_data) == 1:
                metadata.update(mm_data[0])
            else:
                metadata["image_group_size"] = [x["image_size"] for x in mm_data]
            metadata["mm_metadata"] = mm_data
            out["metadata"] = metadata
        return out

    def get_output_shapes(self):
        # Describes how to pad the outputs
        specs = []
        if self.image_preprocessor is not None and self.max_images:
            image_shapes = self.image_preprocessor.get_output_shapes()
            tokens_shape = image_shapes.pop("tokens") * self.max_images
            for k, v in image_shapes.items():
                assert k in ["images", "image_masks", "token_pooling", "patch_pos_ids"] + DYNAMIC_CROP_KEYS
                new_shape = list(v.shape)
                # Dim 0 is the per-image axis for all of these: crops (or patches, when the `dynamic`
                # mode drops the crop axis), visual tokens, or n_images
                new_shape[0] *= self.max_images
                image_shapes[k] = TensorSpec(tuple(new_shape), v.dtype)
            if self.dynamic_images:
                # `tokens` normally comes from the video spec below; supply it from the images instead
                # when video is skipped. Only done in the dynamic case so the token bound for the
                # multi-crop modes stays exactly as it was.
                image_shapes["tokens"] = tokens_shape
            specs.append(image_shapes)
        # Dynamic images are [n_patches, patch_dim] but the video preprocessor emits
        # [n_frames, n_patches_per_frame, patch_dim], so their `images` specs cannot be merged.
        # `tokenize_message` raises if a video example actually shows up in dynamic mode.
        if not self.dynamic_images:
            specs.append(self.video_preprocessor.get_output_shapes())
        # Assume for now up to one video following Molmo2's limitations
        spec = TensorSpec.max_dictionaries(*specs)
        spec.pop("patch_pos_ids", None)
        max_seq_len = self.max_sequence_len
        if max_seq_len:
            if spec["tokens"].shape[0] > max_seq_len:
                raise ValueError(f"Max sequence length {spec['tokens'].shape[0]} is greater than preprocessor max token length {max_seq_len}")
            spec["tokens"] = TensorSpec([max_seq_len], np.int64)
        else:
            # Unknown since we don't have a bound on the number of tokens
            spec["tokens"] = TensorSpec([None], np.int64)
        return spec

