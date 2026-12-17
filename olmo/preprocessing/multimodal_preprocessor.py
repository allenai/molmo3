import dataclasses
from enum import IntEnum
from typing import Any, Optional, Dict, List

import numpy as np

from olmo.data.video_loader import VideoFrames
from olmo.data.legacy_data_formatter import LegacyDataFormatter
from olmo.nn.llm import MROPE_AXES
from olmo.preprocessing.image_preprocessor import load_image
from olmo.preprocessing.preprocessor_utils import TensorSpec
from olmo.preprocessing.preprocessor_utils import TokenizedVisionData, n_vit_patches
from olmo.preprocessing.text_preprocessor import InterleavedTextPreprocessor


def get_multimodal_rope_index(
    tokens: np.ndarray,
    vit_patch_grids: np.ndarray,
    pooling_size: int,
    start_id: int,
    patch_id: int,
    spatial_reset: bool = False,
) -> np.ndarray:
    """Build 3D `(t, h, w)` multimodal RoPE position ids for a token sequence.

    Text runs sequentially on all three axes. Each image's tokens instead get the row/col of their
    pooled grid on the `h`/`w` axes, with `t` held constant across the whole image, so that spatial
    neighbours are close in position space. Text after an image resumes past the extent the image
    occupied, so text positions match what plain 1D RoPE would have given if the image were one
    token per pooled patch.

    :param tokens: [seq_len] token ids for one example
    :param vit_patch_grids: [n_images, 2] of (Hp, Wp) in ViT-patch units, i.e. *before* pooling;
        divided by `pooling_size` here
    :param pooling_size: pooling window per side; requires square pooling
    :param start_id: token id that begins an image block
    :param patch_id: token id of a visual patch token, used only to assert the visual tokens really
        are one contiguous run (see below)
    :param spatial_reset: use the spatial-reset design of https://arxiv.org/abs/2510.23095, where
        only `t` carries the block anchor and `(h, w)` restart from 0 for every image. The full
        spatial extent is still reserved afterwards, so text positions are unaffected.
    :return: [3, seq_len]

    Note this requires each image's visual tokens to be a single contiguous run right after
    `start_id`, because it advances by exactly `llm_grid_h * llm_grid_w` per image. Interleaved
    column tokens break that, which is why the MRoPE configs set `use_col_tokens=False`; the
    `patch_id` assert below turns that from silent position corruption into a clear failure.
    """
    # Callers sometimes hold token ids as a plain list; without this `tokens == start_id` collapses to
    # a scalar `False` and `argwhere` returns a (0, 0) array instead of (0, 1)
    tokens = np.asarray(tokens)
    start_indices = np.argwhere(tokens == start_id)[:, 0].tolist()
    n_images = len(start_indices)
    assert len(vit_patch_grids) >= n_images, \
        f"{n_images} image start tokens but only {len(vit_patch_grids)} grids"

    blocks = []
    # Highest position id assigned so far on any axis; the next block starts at cur_max + 1.
    # Tracked explicitly rather than read back off the last block so that spatial-reset can reserve
    # the spatial extent even though its reset coordinates are smaller than the running anchor.
    cur_max = -1
    st = 0
    for i in range(n_images):
        ed = start_indices[i] + 1  # text block includes the start token itself
        llm_grid_h = int(vit_patch_grids[i][0]) // pooling_size
        llm_grid_w = int(vit_patch_grids[i][1]) // pooling_size
        n_visual = llm_grid_h * llm_grid_w
        assert np.all(tokens[ed:ed + n_visual] == patch_id), (
            f"image {i}: expected {n_visual} contiguous patch tokens after the start token; "
            "are column tokens enabled? MRoPE requires use_col_tokens=False"
        )

        text_len = ed - st
        st_idx = cur_max + 1
        blocks.append(
            np.broadcast_to(np.arange(text_len).reshape(1, -1), (MROPE_AXES, text_len)) + st_idx)

        anchor = text_len + st_idx
        rows = np.broadcast_to(
            np.arange(llm_grid_h).reshape(-1, 1), (llm_grid_h, llm_grid_w)).flatten()
        cols = np.broadcast_to(
            np.arange(llm_grid_w).reshape(1, -1), (llm_grid_h, llm_grid_w)).flatten()
        if spatial_reset:
            grid = np.stack([np.full_like(rows, anchor), rows, cols], axis=0)
            # Reserve the extent the spatial axes would have covered, so the following text lands
            # where standard MRoPE would put it and never collides with the image's coordinates.
            cur_max = anchor + max(llm_grid_h, llm_grid_w) - 1
        else:
            grid = np.stack([np.zeros_like(rows), rows, cols], axis=0) + anchor
            cur_max = int(grid.max())
        blocks.append(grid)
        st = ed + n_visual

    if st < len(tokens):
        text_len = len(tokens) - st
        blocks.append(
            np.broadcast_to(np.arange(text_len).reshape(1, -1), (MROPE_AXES, text_len)) + cur_max + 1)

    # `blocks` is empty only for an empty token sequence, which np.concatenate rejects
    position_ids = (
        np.concatenate(blocks, axis=1) if blocks
        else np.zeros((MROPE_AXES, 0), dtype=np.int64))
    assert position_ids.shape == (MROPE_AXES, len(tokens)), \
        f"built {position_ids.shape} position ids for {len(tokens)} tokens"
    return position_ids


class MultimodalTypes(IntEnum):
    TEXT_ONLY = 0
    IMAGE = 1
    VIDEO = 2
    MULTI_IMAGE = 3


@dataclasses.dataclass
class MultimodalPreprocessor:
    """Preprocessor that combines text with various types of visual input """
    text_preprocessor: InterleavedTextPreprocessor
    image_preprocessor: Any = None
    video_preprocessor: Any = None
    multi_image_preprocessor: Any = None
    include_image_metadata: bool = False
    use_multimodal_rope: bool = False
    """Emit 3D (t, h, w) `position_ids` via `get_multimodal_rope_index`. Requires the image
    preprocessor to produce `vit_patch_grids`, i.e. `crop_mode="dynamic"`."""
    mrope_spatial_reset: bool = False
    _output_shapes: Optional[Dict[str, TensorSpec]] = None

    @classmethod
    def build(cls, *args, text_seq_len=None, **kwargs) -> 'MultimodalPreprocessor':
        """
        Build a `MultimodalPreprocessor` with max_sequence_length defaulting to
        `text_len` + max number of multi-modal vision tokens if text_len is set
        """
        preprocessor = cls(*args, **kwargs)
        if text_seq_len is not None and preprocessor.text_preprocessor.max_sequence_length is None:
            mm_text_len = max(
                x.get_output_shapes()["tokens"].shape[0] for x in
                [preprocessor.image_preprocessor, preprocessor.video_preprocessor, preprocessor.multi_image_preprocessor]
                if x is not None
            )
            max_seq_len = mm_text_len + text_seq_len
            preprocessor.text_preprocessor.max_sequence_length = max_seq_len
        return preprocessor

    def _build_mrope_index(self, tokenized_data: TokenizedVisionData) -> np.ndarray:
        """3D (t, h, w) position ids for one visual block's tokens."""
        preprocessor = self.image_preprocessor
        if tokenized_data.vit_patch_grids is None:
            raise ValueError(
                "use_multimodal_rope needs vit_patch_grids, which only crop_mode='dynamic' "
                "produces")
        assert preprocessor.image_pooling_h == preprocessor.image_pooling_w, \
            "use_multimodal_rope requires square pooling"
        tokenizer = self.text_preprocessor.tokenizer
        return get_multimodal_rope_index(
            tokenized_data.tokens,
            tokenized_data.vit_patch_grids,
            preprocessor.image_pooling_h,
            tokenizer.image_start_token_id,
            tokenizer.image_patch_token_id,
            spatial_reset=self.mrope_spatial_reset,
        )

    def __call__(
        self,
        messages,
        is_training=False,
        rng=None,
        image=None,
        video=None,
        image_group=None,
        weight=None,
        metadata=None
    ):
        if sum([
            video is not None,
            image is not None,
            image_group is not None
        ]) > 1:
            raise NotImplementedError("Multiple kinds of visual input")

        tokenized_data: Optional[TokenizedVisionData]
        # 3D (t, h, w) position ids, one entry per visual block, built below from that block's grid
        multimodal_pos_ids: Optional[List[np.ndarray]] = None
        if image is not None:
            if self.image_preprocessor is None:
                raise ValueError("This preprocessor does not support images")
            tokenized_data = self.image_preprocessor(image, is_training=is_training, rng=rng)
            if self.use_multimodal_rope:
                multimodal_pos_ids = [self._build_mrope_index(tokenized_data)]
        elif video is not None:
            if self.video_preprocessor is None:
                raise ValueError("This preprocessor does not support video")
            tokenized_data = self.video_preprocessor(
                video, messages, is_training=is_training, rng=rng, metadata=metadata)
        elif image_group is not None:
            if self.multi_image_preprocessor is None:
                raise ValueError("This preprocessor does not support multi-image")
            tokenized_data = self.multi_image_preprocessor(
                image_group, is_training=is_training, rng=rng)
            if self.use_multimodal_rope:
                multimodal_pos_ids = [self._build_mrope_index(x) for x in tokenized_data]
        else:
            tokenized_data = None

        if tokenized_data is None:
            example = self.text_preprocessor.tokenize_and_interleave(messages, [], weight=weight)
        elif isinstance(tokenized_data, (list, tuple)):
            assert image_group is not None
            multi_model_pos_ids = (
                None if tokenized_data[0].position_ids is None
                else [tokenized_data[i].position_ids for i in range(len(tokenized_data))]
            )
            example = self.text_preprocessor.tokenize_and_interleave(
                messages,
                [tokenized_data[i].tokens for i in range(len(tokenized_data))],
                multi_model_pos_ids,
                weight=weight,
                multimodal_pos_ids=multimodal_pos_ids,
            )
            if tokenized_data[0].image_masks is not None:
                example["image_masks"] = np.concatenate(
                    [tokenized_data[i].image_masks for i in range(len(tokenized_data))]
                )
            if tokenized_data[0].images is not None:
                all_crops = []
                pooled_patches_idx = []
                num_starts = 0
                for i in range(len(tokenized_data)):
                    offset = sum(n_vit_patches(x) for x in all_crops)
                    pooled_idx_with_offset = np.where(
                        tokenized_data[i].token_pooling >= 0,
                        tokenized_data[i].token_pooling + offset,
                        tokenized_data[i].token_pooling,
                    )
                    pooled_patches_idx.append(pooled_idx_with_offset)
                    all_crops.append(tokenized_data[i].images)
                    num_starts += (tokenized_data[i].tokens == self.image_preprocessor.tokenizer.image_start_token_id).sum()
                    num_starts += (tokenized_data[i].tokens == self.image_preprocessor.tokenizer.low_res_image_start_token_id).sum()
                    num_starts += (tokenized_data[i].tokens == self.image_preprocessor.tokenizer.frame_start_token_id).sum()
                example["images"] = np.concatenate(all_crops)
                example["token_pooling"] = np.concatenate(pooled_patches_idx)
                if tokenized_data[0].vit_patch_grids is not None:
                    example["vit_patch_grids"] = np.concatenate(
                        [x.vit_patch_grids for x in tokenized_data])
                if self.include_image_metadata:
                    example["num_images"] = np.array([example["images"].shape[0]], dtype=np.int64)
                    example["num_image_starts"] = np.array([num_starts], dtype=np.int64)
        else:
            example = self.text_preprocessor.tokenize_and_interleave(
                messages,
                [tokenized_data.tokens],
                None if tokenized_data.position_ids is None else [tokenized_data.position_ids],
                weight,
                multimodal_pos_ids=multimodal_pos_ids,
            )
            if tokenized_data.images is not None:
                example["images"] = tokenized_data.images
                # example["num_images"] = np.array([tokenized_data.images.shape[0]], dtype=np.int64)
            if tokenized_data.image_masks is not None:
                example["image_masks"] = tokenized_data.image_masks
            if tokenized_data.token_pooling is not None:
                example["token_pooling"] = tokenized_data.token_pooling
            if tokenized_data.low_res_token_pooling is not None:
                example["low_res_token_pooling"] = tokenized_data.low_res_token_pooling
            if tokenized_data.vit_patch_grids is not None:
                example["vit_patch_grids"] = tokenized_data.vit_patch_grids
            if tokenized_data.other_data is not None:
                example.update(tokenized_data.other_data)
            if self.include_image_metadata:
                num_starts =  (tokenized_data.tokens == self.image_preprocessor.tokenizer.image_start_token_id).sum()
                num_starts += (tokenized_data.tokens == self.image_preprocessor.tokenizer.low_res_image_start_token_id).sum()
                num_starts += (tokenized_data.tokens == self.image_preprocessor.tokenizer.frame_start_token_id).sum()
                example["num_image_starts"] = np.array([num_starts], dtype=np.int64)

        multimodal_type = MultimodalTypes.IMAGE if image is not None else (
            MultimodalTypes.VIDEO if video is not None else MultimodalTypes.MULTI_IMAGE if image_group is not None else MultimodalTypes.TEXT_ONLY
        )
        if self.include_image_metadata:
            example["multimodal_type"] = np.array([multimodal_type], dtype=np.int64)
            if "images" not in example:
                example["num_images"] = np.array([0], dtype=np.int64)
                example["num_image_starts"] = np.array([0], dtype=np.int64)
        return example

    def get_output_shapes(self) -> Dict[str, TensorSpec]:
        if self._output_shapes is not None:
            return self._output_shapes
        specs = [
            x.get_output_shapes() for x in
            [self.image_preprocessor, self.video_preprocessor, self.multi_image_preprocessor]
            if x is not None
        ]
        spec = TensorSpec.max_dictionaries(*specs)
        spec.pop("patch_pos_ids", None)
        max_seq_len = self.text_preprocessor.max_sequence_length
        if max_seq_len:
            if spec["tokens"].shape[0] > max_seq_len:
                raise ValueError(f"Max sequence length {spec['tokens'].shape[0]} is greater than preprocessor max token length {max_seq_len}")
            spec["tokens"] = TensorSpec([max_seq_len], np.int64)
        else:
            # Unknown since we don't have a bound on the number of tokens
            spec["tokens"] = TensorSpec([None], np.int64)
        if self.include_image_metadata:
            spec["multimodal_type"] = TensorSpec([1], np.int64)
            spec["num_images"] = TensorSpec([1], np.int64)
            spec["num_image_starts"] = TensorSpec([1], np.int64)
        self._output_shapes = spec
        return spec


@dataclasses.dataclass
class ExamplePreprocessor:
    """Preprocesses examples dictionaries as returned by our data loaders

    Includes loading the multi-modal data and formatting the text for the LLM
    """
    formatter: LegacyDataFormatter
    preprocessor: MultimodalPreprocessor
    for_inference: bool = False
    is_training: bool = False
    include_image: bool = False

    def get_output_shapes(self) -> Dict[str, TensorSpec]:
        return self.preprocessor.get_output_shapes()

    @property
    def tokenizer(self):
        return self.preprocessor.text_preprocessor.tokenizer

    def __call__(self, example, rng=np.random):
        example = dict(example)
        image: Optional[np.ndarray] = None
        image_group: Optional[List[np.ndarray]] = None
        video: Optional[VideoFrames] = None
        if "image" in example:
            is_image_group = isinstance(example["image"], (list, tuple))
            try:
                if is_image_group:
                    image_group = [load_image(x) for x in example["image"]]
                else:
                    if isinstance(example["image"], str):
                        image_path = example["image"]
                    else:
                        image_path = None
                    image = load_image(example["image"])
            except Exception as e:
                e.add_note(f"Could not load image: {example['image']}")
                raise e
            if not is_image_group:
                # So the formatter can know the height/weight of the video
                example["image"] = image
            image_to_video_metadata = None
        if "images" in example:
            example["images"] = [load_image(x) for x in example["images"]]

        if "video" in example:
            video_path = example["video"]
            if isinstance(example["video"], VideoFrames):
                video = example["video"]
            else:
                try:
                    decode_method = None
                    if "metadata" in example and "decode_method" in example["metadata"]:
                        decode_method = example["metadata"]["decode_method"]
                    clip = None
                    if "metadata" in example and "clip_start_time" in example["metadata"]:
                        clip = (example["metadata"]["clip_start_time"], example["metadata"]["clip_end_time"])
                    subtitle = None
                    if 'subtitle' in example:
                        subtitle = example['subtitle']
                    sampler_overrides = {}
                    if "metadata" in example and "sampler_overrides" in example["metadata"]:
                        sampler_overrides = example["metadata"]["sampler_overrides"]
                    fake_timestamp_fps = None
                    if "metadata" in example and "fake_timestamp_fps" in example["metadata"]:
                        fake_timestamp_fps = example["metadata"]["fake_timestamp_fps"]
                    video = self.preprocessor.video_preprocessor.load_video(example["video"], clip, subtitle=subtitle, decode_method=decode_method, is_training=self.is_training,
                                                                            fake_timestamp_fps=fake_timestamp_fps, **sampler_overrides)

                except Exception as e:
                    e.add_note(f"Could not load video: {example}")
                    raise e
                # So the formatter can know the details of the video
                example["video"] = video

        try:
            messages, formatter_metadata = self.formatter(example, self.is_training, self.for_inference, rng)
        except Exception as e:
            e.add_note(f"Error formatting example: {example}")
            raise e

        if isinstance(messages[0], list):
            # If there are multiple conversations for this example, shuffle their order
            # This might matter if we truncate the tokens to a max sequence length
            rng.shuffle(messages)

        try:
            out = self.preprocessor(
                messages, video=video, image=image,
                image_group=image_group, weight=example.get("weight"),
                metadata=example.get("metadata"),
                rng=rng,
                is_training=self.is_training
            )
        except Exception as e:
            e.add_note(f"Error preprocessing example: {example}")
            raise e

        if formatter_metadata is None:
            formatter_metadata = {}
        if video is not None:
            h, w = video.frames[0].shape[:2]
            formatter_metadata["image_size"] = (w, h)
            formatter_metadata["timestamps"] = video.timestamps
        elif image_group is not None:
            image_sizes = [(x.shape[1], x.shape[0]) for x in image_group]
            formatter_metadata["image_group_size"] = image_sizes
        elif image is not None:
            h, w = image.shape[:2]
            formatter_metadata["image_size"] = (w, h)
        else:
            sz = None

        if self.include_image:
            if video is not None:
                formatter_metadata["video_path"] = video_path
                formatter_metadata["video_frames"] = video
            elif image_group is not None:
                formatter_metadata["images"] = example["image"]
            elif image is not None:
                formatter_metadata["image_path"] = image_path
                formatter_metadata["image"] = image_path or image
        if "metadata" in example or formatter_metadata:
            metadata = example.get("metadata", {})
            if formatter_metadata:
                metadata.update(formatter_metadata)
            out["metadata"] = metadata
        return out
