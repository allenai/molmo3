import dataclasses
import math
from typing import List, Union, Tuple, Dict, Optional

import PIL
import numpy as np
from PIL import ImageFile
from einops import einops
from transformers.image_utils import ImageInput

from olmo.config import BaseConfig
from olmo.preprocessing.image_preprocessor import ImagePreprocessor
from olmo.preprocessing.preprocessor_utils import TokenizedVisionData, batch_pixels_to_patches, \
    DYNAMIC_CROP_KEYS, TensorSpec, patch_pos_ids_from_mapping
from olmo.tokenizer import HfTokenizerWrapper


def setup_pil():
    PIL.Image.MAX_IMAGE_PIXELS = None
    ImageFile.LOAD_TRUNCATED_IMAGES = True


def arange_for_pooling(idx_arr, pool_h, pool_w):
    h_pad = pool_h * ((idx_arr.shape[0] + pool_h - 1) // pool_h) - idx_arr.shape[0]
    w_pad = pool_w * ((idx_arr.shape[1] + pool_w - 1) // pool_w) - idx_arr.shape[1]
    idx_arr = np.pad(idx_arr, [[h_pad//2, (h_pad+1)//2], [w_pad//2, (w_pad+1)//2]],
                     mode='constant',constant_values=-1)
    return einops.rearrange(
        idx_arr, "(h dh) (w dw) -> h w (dh dw)", dh=pool_h, dw=pool_w)


def _split_query_plane_patches(crop_arr, image_patch_size):
    """Patchify crops, peeling off an opt-in 4th query-marker plane.

    The plane travelled with the RGB through resize and the crop loop, so patchifying both with the
    SAME function on the SAME array guarantees their geometry agrees -- there is no second code path
    that could drift. Returns (images [n, p, size*size*3], query_masks [n, p, size*size] or None).
    """
    if crop_arr.shape[-1] != 4:
        return batch_pixels_to_patches(crop_arr, image_patch_size), None
    images = batch_pixels_to_patches(np.ascontiguousarray(crop_arr[..., :3]), image_patch_size)
    query_masks = batch_pixels_to_patches(_plane_to_uint8(crop_arr[..., 3]), image_patch_size)
    return images, query_masks


def _plane_to_uint8(plane):
    """Put the query plane on the uint8 [0, 255] contract the collator and model both assume.

    The resize's output dtype depends on `normalize_on_gpu`: with it OFF the plane comes back float
    in [0, 1], with it ON (which is what the trained configs use) it stays uint8 [0, 255]. Branch on
    the dtype rather than assuming one of them.

    This previously did `np.clip(plane, 0.0, 1.0) * 255`, which is right for the float path and
    catastrophic for the uint8 one: clip maps every value >= 1 to 1, so the whole anti-aliased
    profile collapses to a hard binary mask. Under normalize_on_gpu=True that turned a Gaussian into
    a filled disc out to ~3.5 sigma and destroyed the intensity gradient the continuous mark exists
    to provide. Pinned by a test that runs BOTH normalize paths -- the old test only exercised the
    float one, so it passed while the configuration we actually trained was broken.
    """
    if np.issubdtype(plane.dtype, np.integer):
        return np.ascontiguousarray(plane, dtype=np.uint8)
    # float path: values live in [0, 1]. Round rather than cast -- a bare astype floors the
    # anti-aliased fringe to 0, and on high-res sources that fringe is most of the ink.
    return np.round(np.clip(plane, 0.0, 1.0) * 255.0).astype(np.uint8)


def get_dynamic_worst_case_shapes(max_area: int, factor: int) -> List[List[int]]:
    """Image sizes that maximize each `dynamic`-mode output, for `get_output_shapes` to probe.

    Writing the grid in blocks as (Hb, Wb) with `Hb*Wb <= max_area`, the outputs are:

    - patches (`images`): ``4*Hb*Wb``, maximized by any shape hitting `max_area`
    - visual tokens (`token_pooling`): ``Hb*Wb``, likewise
    - `tokens`: ``2 + Hb*Wb + Hb`` with column tokens, since each row costs one extra token. For a
      fixed `Hb` the best `Wb` is ``max_area//Hb``, giving at most ``2 + max_area + Hb``, so this is
      maximized by making `Hb` as *large* as possible: ``Hb = max_area, Wb = 1``.

    So the degenerate one-block-wide column bounds everything, and `(max_area*factor, factor)` maps
    to it exactly under `get_smart_size` (it needs no rescaling). Note the token bound is
    ``2 + 2*max_area`` when `use_col_tokens` is set, i.e. twice the visual-token budget -- one
    reason the MRoPE configs turn column tokens off.

    A near-square shape is probed too. It is redundant given the above, but it is two cheap calls
    and it keeps the bound honest if another output is added whose maximum sits elsewhere.
    """
    shapes = [[max_area*factor, factor], [factor, max_area*factor]]
    for i in range(int(math.sqrt(max_area)), 0, -1):
        if max_area % i == 0:
            shapes += [[i*factor, (max_area//i)*factor], [(max_area//i)*factor, i*factor]]
            break
    return shapes


def grid_position_ids(start, h, w, use_col_tokens):
    """Build relative (t, h, w) coords for one pooled image grid.

    Returns:
        coords: [h * (w + use_col_tokens), 3] int32
        advance: how much the mrope cursor should move after this grid
    """
    n_cols = w + int(use_col_tokens)
    t = np.full([h, n_cols], start, dtype=np.int32)
    hh = start + np.arange(h, dtype=np.int32)[:, None] + np.zeros_like(t)
    ww = start + np.arange(n_cols, dtype=np.int32)[None, :] + np.zeros_like(t)
    return np.stack([t, hh, ww], -1).reshape(-1, 3), max(h, n_cols)


def text_like_position_ids(start, n=1):
    """(p, p, p) coords for special tokens such as <im_start>/<im_end>."""
    vals = np.arange(start, start + n, dtype=np.int32)
    return np.stack([vals, vals, vals], -1)


class MultiCropConfig(BaseConfig):
    crop_mode: str = "resize"
    use_col_tokens: bool = True
    min_crops: Optional[int] = None
    max_crops: int = 6
    high_res_max_crops: int = 24
    min_area: int = 14 * 14
    """`dynamic` mode only: minimum blocks (= pooled visual tokens) per image. Acts as a floor, so
    images smaller than this are upscaled to reach it."""
    max_area: int = 1408
    """`dynamic` mode only: maximum blocks (= pooled visual tokens) per image."""
    high_res_max_area: int = 3712
    """`dynamic` mode counterpart of `high_res_max_crops`, used with probability `p_high_res`."""
    p_high_res: float = 0
    pooling_w: int = 2
    pooling_h: int = 2
    overlap_margins: Tuple[int, int] = (4, 4)
    max_images: Optional[int] = None
    max_multi_image_crops: int = 4
    multi_image_pooling_w: int = 2
    multi_image_pooling_h: int = 2
    use_single_crop_col_tokens: Optional[bool] = None
    use_single_crop_start_token: bool = False
    mrope: bool = False
    depth_input: bool = False
    """Accept an optional uint8 depth-code map and emit aligned depth patches."""

    def build_image_preprocessor(
        self, tokenizer, image_preprocessor, image_padding_mask,
        legacy_image_mask=False, use_low_res_token_global_crops=False):
        # Passed by keyword: this dataclass has enough fields that positional construction makes
        # inserting a new one a silent mis-binding hazard.
        image = MultiCropImagePreprocessor(
            tokenizer=tokenizer,
            image_preprocessor=image_preprocessor,
            legacy_image_mask=legacy_image_mask,
            crop_mode=self.crop_mode,
            use_col_tokens=self.use_col_tokens,
            max_crops=self.max_crops,
            high_res_max_crops=self.high_res_max_crops,
            min_area=self.min_area,
            max_area=self.max_area,
            high_res_max_area=self.high_res_max_area,
            p_high_res=self.p_high_res,
            image_pooling_w=self.pooling_w,
            image_pooling_h=self.pooling_h,
            image_padding_mask=image_padding_mask,
            overlap_margins=self.overlap_margins,
            use_low_res_token_global_crops=use_low_res_token_global_crops,
            use_single_crop_col_tokens=self.use_single_crop_col_tokens,
            use_single_crop_start_token=self.use_single_crop_start_token,
            min_crops=self.min_crops,
            mrope=self.mrope,
            depth_input=self.depth_input,
        )
        if self.max_images is not None:
            multi_image = MultiImagePreprocessor(
                dataclasses.replace(
                    image,
                    max_crops=self.max_multi_image_crops,
                    image_pooling_w=self.multi_image_pooling_w,
                    image_pooling_h=self.multi_image_pooling_h,
                    p_high_res=0,
                ),
                self.max_images
            )
        else:
            multi_image = None
        return image, multi_image


@dataclasses.dataclass
class MultiCropImagePreprocessor:
    """
    Converts text/images inputs into tensors that can be used in the forward method
    for the a model
    """
    tokenizer: HfTokenizerWrapper
    image_preprocessor: ImagePreprocessor
    legacy_image_mask: bool = False
    # How to crops/resize images
    crop_mode: str = "resize"
    use_col_tokens: bool = True
    max_crops: int = 6
    high_res_max_crops: int = 12
    min_area: int = 14 * 14
    max_area: int = 1408
    high_res_max_area: int = 3712
    p_high_res: float = 0
    image_pooling_w: int = 2
    image_pooling_h: int = 2
    image_padding_mask: Union[bool, int] = False
    overlap_margins: Tuple[int, int] = (4, 4)

    min_crops: Optional[int] = None
    use_low_res_token_global_crops: bool = False
    use_single_crop_col_tokens: Optional[bool] = None
    use_single_crop_start_token: bool = False
    mrope: bool = False
    depth_input: bool = False
    high_res_per_example: bool = False
    """Draw the high-res choice once per example instead of once per image, so all of an
    example's images share one crop budget (see `draw_high_res`)"""

    def get_output_shapes(self) -> Dict[str, TensorSpec]:
        """Return the maximumly sized output shapes this preprocessor could produce"""
        specs = []
        # Computing the output shapes of this preprocessor statically is possible but
        # annoying to keep updated and can be error-prone
        # Instead we just preprocesses some large inputs and then retrieve the output shapes
        # col tokens and overlap regions means large rectangular images will produce the
        # largest possible output, so we use those images as input
        # HACK: `token_pooling` might have the larger first dimension for sqaure images,
        # so we need to add a square image to the specs. Any square larger than the largest tiling
        # gets the same tiling (and `resize` / `dynamic` outputs saturate), so it only needs to
        # exceed `max_crops` crops a side; a 50000px one cost a ~30GB float copy in the resize.
        max_crops = max(self.max_crops, self.high_res_max_crops) if self.p_high_res > 0 else self.max_crops
        base = self.image_preprocessor.base_image_input_size
        crop_side = base if isinstance(base, int) else max(base)
        square = min(50000, (max_crops + 1) * crop_side)
        dummy_shapes = [[50000, 100], [100, 50000], [square, square]]
        if self.crop_mode == "dynamic":
            # Those three probes do not bound the dynamic mode: `get_smart_size` rescales to hit
            # `max_area`, so the worst case depends on the aspect ratio rather than on how large
            # the input is. Add shapes that are already at the budget from both directions.
            max_area = self.high_res_max_area if self.p_high_res > 0 else self.max_area
            dummy_shapes += get_dynamic_worst_case_shapes(
                max_area, self.image_preprocessor.resize_factor)
        for [h, w] in dummy_shapes:
            tmp_crops, tmp_area = self.max_crops, self.max_area
            if self.p_high_res > 0:
                self.max_crops = max(self.max_crops, self.high_res_max_crops)
                self.max_area = max(self.max_area, self.high_res_max_area)
            specs.append(TensorSpec.get_spec(self(np.zeros([h, w, 3], dtype=np.uint8))))
            if self.p_high_res > 0:
                self.max_crops, self.max_area = tmp_crops, tmp_area
        specs = TensorSpec.max_dictionaries(*specs)
        if self.depth_input:
            image_spec = specs["images"]
            specs["depth_patches"] = TensorSpec(
                tuple(image_spec.shape[:-1]) + (self.image_preprocessor.image_patch_size**2,),
                np.dtype(np.uint8))
        if self.crop_mode == "dynamic":
            # Round the patch axis up so that the number of distinct padded shapes stays small,
            # which keeps recompilation down when the batch is padded to this spec.
            n_patches = (specs["images"].shape[0] + 127) // 128 * 128
            specs["images"] = TensorSpec(
                (n_patches,) + tuple(specs["images"].shape[1:]), specs["images"].dtype)
            if self.depth_input:
                specs["depth_patches"] = TensorSpec(
                    (n_patches,) + tuple(specs["depth_patches"].shape[1:]), np.dtype(np.uint8))
        return specs

    def draw_high_res(self, is_training, rng) -> bool:
        """The high-res choice `__call__` makes when not given one; consumes `rng` the same way."""
        return bool(is_training and (self.p_high_res and rng.random() < self.p_high_res))

    def __call__(
        self,
        image: ImageInput,
        is_training=False,
        rng=np.random,
        depth: Optional[np.ndarray] = None,
        high_res: Optional[bool] = None,
    ) -> TokenizedVisionData:
        """`high_res` None draws the high-res choice for this image; a bool imposes one the caller
        drew for several images."""
        pooling_h = self.image_pooling_h
        pooling_w = self.image_pooling_w
        patch_id = self.tokenizer.image_patch_token_id
        base_image_input_size = self.image_preprocessor.base_image_input_size
        image_patch_size = self.image_preprocessor.image_patch_size
        if self.use_single_crop_col_tokens is None:
            use_single_crop_col_tokens = self.use_col_tokens
        else:
            use_single_crop_col_tokens = self.use_single_crop_col_tokens

        if isinstance(base_image_input_size, int):
            base_image_input_size = (base_image_input_size, base_image_input_size)

        base_image_input_d = image_patch_size
        crop_patch_w = base_image_input_size[1] // base_image_input_d
        crop_patch_h = base_image_input_size[0] // base_image_input_d

        original_image_h, original_image_w = image.shape[:2]
        crop_size = base_image_input_size[0]

        if depth is not None:
            if not self.depth_input:
                raise ValueError("depth was passed but MultiCropConfig.depth_input is False")
            if depth.shape != image.shape[:2]:
                raise ValueError(f"depth shape {depth.shape} does not match image {image.shape[:2]}")

        if self.crop_mode == "resize":
            resized, resized_mask, resize_idx, depth_arr = self.image_preprocessor.build_single_crop(
                image, is_training=is_training, rng=rng, depth=depth)
            resize_idx = np.arange(crop_patch_w*crop_patch_h).reshape([crop_patch_h, crop_patch_w])
            pooling_idx = arange_for_pooling(resize_idx, pooling_h, pooling_w)
            h, w = pooling_idx.shape[:2]
            pooling_idx = pooling_idx.reshape([-1, pooling_h*pooling_w])
            per_row = np.full(
                (w,),
                patch_id,
                dtype=np.int32
            )
            if use_single_crop_col_tokens:
                per_row = np.concatenate([per_row, [self.tokenizer.image_col_token_id]], 0)
            extra_tokens = np.tile(per_row, [h])
            joint = [
                [self.tokenizer.image_start_token_id],
                extra_tokens,
                [self.tokenizer.image_end_token_id],
            ]
            tokens = np.concatenate(joint, 0)
            position_ids = None
            if self.mrope:
                p = 0
                start_pos = text_like_position_ids(p, 1)
                p += 1
                grid_pos, advance = grid_position_ids(p, h, w, use_single_crop_col_tokens)
                p += advance
                end_pos = text_like_position_ids(p, 1)
                position_ids = np.concatenate([start_pos, grid_pos, end_pos], 0)
                assert len(position_ids) == len(tokens)
            images, query_masks = _split_query_plane_patches(resized, image_patch_size)
            return TokenizedVisionData(
                tokens=tokens,
                images=images,
                depth_patches=None if depth_arr is None else batch_pixels_to_patches(depth_arr, image_patch_size),
                image_masks=None if resized_mask is None else batch_pixels_to_patches(resized_mask, image_patch_size).mean(-1),
                token_pooling=pooling_idx,
                token_mapping=resize_idx,
                patch_pos_ids=patch_pos_ids_from_mapping(
                    images.shape[0], images.shape[1], crop_patch_w),
                position_ids=position_ids,
                query_masks=query_masks,
            )

        if self.crop_mode == "dynamic":
            # One crop per image, sized to preserve the aspect ratio, so the patch grid -- and the
            # number of tokens -- varies per image.
            #
            # The 4th query-marker plane is NOT supported here, and the failure would be silent
            # rather than loud: build_dynamic_crop calls normalize_image directly (not
            # _normalize_keeping_query_plane, which normalizes RGB only) and this branch patchifies
            # without _split_query_plane_patches, so a stacked plane would be normalized as if it
            # were colour and then folded into the image patches. Combining dynamic resolution with
            # query_channel is a port, not a merge -- fail loudly until someone does it.
            assert image.shape[-1] != 4, (
                "query plane (4-channel input) is not supported in dynamic crop mode; "
                "see _split_query_plane_patches / _normalize_keeping_query_plane")
            if high_res is None:
                high_res = self.draw_high_res(is_training, rng)
            if high_res:
                max_area = self.high_res_max_area
            else:
                max_area = self.max_area
            crop_arr, mask_arr, patch_idx_arr, depth_arr = self.image_preprocessor.build_dynamic_crop(
                image, is_training=is_training, rng=rng,
                min_area=self.min_area, max_area=max_area, depth=depth)
            grid = np.array([patch_idx_arr.shape], dtype=np.int32)  # [1, 2] of (Hp, Wp)

            pooling_idx = arange_for_pooling(patch_idx_arr, pooling_h, pooling_w)
            h, w = pooling_idx.shape[:2]
            pooling_idx = pooling_idx.reshape([-1, pooling_h*pooling_w])

            per_row = np.full((w,), patch_id, dtype=np.int32)
            if self.use_col_tokens:
                per_row = np.concatenate([per_row, [self.tokenizer.image_col_token_id]], 0)
            joint = [
                [self.tokenizer.image_start_token_id],
                np.tile(per_row, [h]),
                [self.tokenizer.image_end_token_id],
            ]

            if mask_arr is not None:
                mask_arr = batch_pixels_to_patches(
                    mask_arr, image_patch_size).astype(np.float32).mean(axis=-1)[0]
            return TokenizedVisionData(
                tokens=np.concatenate(joint, 0),
                # Drop the crop axis. With a single crop, `token_pooling` indexes the patch axis
                # directly instead of `crop_idx * n_patches_per_crop + patch_idx`, so the indices
                # stay correct however far the patch axis gets padded at collation.
                images=batch_pixels_to_patches(crop_arr, image_patch_size)[0],
                depth_patches=None if depth_arr is None else batch_pixels_to_patches(depth_arr, image_patch_size)[0],
                image_masks=mask_arr,
                token_pooling=pooling_idx,
                vit_patch_grids=grid,
                token_mapping=patch_idx_arr,
            )

        if self.crop_mode in ["overlap-and-resize-c2", "overlap-and-resize"]:
            if high_res is None:
                high_res = self.draw_high_res(is_training, rng)
            if high_res:
                max_crops = self.high_res_max_crops
                min_crops = 1
            else:
                max_crops = self.max_crops
                min_crops = self.min_crops
            crop_arr, mask_arr, patch_idx_arr, resized_to, depth_arr = self.image_preprocessor.build_overlapping_crops(
                image, is_training=is_training, rng=rng, min_crops=min_crops,
                max_crops=max_crops, overlap_margins=self.overlap_margins, depth=depth)
            pooling_idx = arange_for_pooling(patch_idx_arr, pooling_h, pooling_w)
            h, w = pooling_idx.shape[:2]
            pooling_idx = pooling_idx.reshape([-1, pooling_h*pooling_w])

            # Now build the output tokens
            per_row = np.full(w, self.tokenizer.image_patch_token_id, dtype=np.int32)
            if self.use_col_tokens:
                per_row = np.concatenate([per_row, [self.tokenizer.image_col_token_id]], 0)
            joint = np.tile(per_row, [h])
            joint = [
                [self.tokenizer.image_start_token_id],
                joint,
                [self.tokenizer.image_end_token_id]
            ]
            high_res_h, high_res_w = h, w

            if self.crop_mode == "overlap-and-resize":
                if depth is not None:
                    raise NotImplementedError("depth input requires overlap-and-resize-c2")
                crop_arr = batch_pixels_to_patches(crop_arr, image_patch_size)
                if mask_arr is not None:
                    mask_arr = batch_pixels_to_patches(mask_arr, image_patch_size).astype(np.float32).mean(axis=-1)
                return np.concatenate(joint, 0), crop_arr, mask_arr, pooling_idx

            # Finally do the same for the global image
            resized, resized_mask, resize_idx, depth_global = self.image_preprocessor.build_single_crop(
                image, is_training=is_training, rng=rng, depth=depth)
            crop_arr = np.concatenate([resized, crop_arr], 0)
            if depth_arr is not None:
                depth_arr = np.concatenate([depth_global, depth_arr], 0)

            if mask_arr is not None:
                if self.legacy_image_mask:
                    mask_arr = np.pad(mask_arr.astype(np.float32), [[0, 1], [0, 0], [0, 0]], constant_values=-1)
                else:
                    mask_arr = np.concatenate([resized_mask, mask_arr], 0)

            resize_idx = arange_for_pooling(resize_idx, pooling_h, pooling_w)
            h, w = resize_idx.shape[:2]
            resize_idx = resize_idx.reshape([-1, pooling_h*pooling_w])

            # Global image goes first, so the order of patches in previous crops gets increased
            pooling_idx = np.where(
                pooling_idx >= 0,
                pooling_idx + crop_patch_h*crop_patch_w,
                -1
            )
            patch_idx_arr += crop_patch_h*crop_patch_w
            pooling_idx = np.concatenate([resize_idx, pooling_idx])

            per_row = np.full(
                (w,),
                self.tokenizer.image_low_res_token_id if self.use_low_res_token_global_crops else patch_id,
                dtype=np.int32
            )
            if use_single_crop_col_tokens:
                per_row = np.concatenate([per_row, [self.tokenizer.image_col_token_id]], 0)
            extra_tokens = np.tile(per_row, [h])
            if self.use_single_crop_start_token:
                start_token = self.tokenizer.low_res_image_start_token_id
            else:
                start_token = self.tokenizer.image_start_token_id
            joint = [
                        [start_token],
                        extra_tokens,
                        [self.tokenizer.image_end_token_id],
                    ] + joint
            if mask_arr is not None:
                mask_arr = batch_pixels_to_patches(mask_arr, image_patch_size).astype(np.float32).mean(axis=-1)
            tokens = np.concatenate(joint, 0)
            position_ids = None
            if self.mrope:
                # Sequential blocks: low-res/global first, then high-res.
                p = 0
                low_start = text_like_position_ids(p, 1)
                p += 1
                low_grid, low_advance = grid_position_ids(p, h, w, use_single_crop_col_tokens)
                p += low_advance
                low_end = text_like_position_ids(p, 1)
                p += 1
                high_start = text_like_position_ids(p, 1)
                p += 1
                high_grid, high_advance = grid_position_ids(
                    p, high_res_h, high_res_w, self.use_col_tokens)
                p += high_advance
                high_end = text_like_position_ids(p, 1)
                position_ids = np.concatenate(
                    [low_start, low_grid, low_end, high_start, high_grid, high_end], 0)
                assert len(position_ids) == len(tokens)
            images, query_masks = _split_query_plane_patches(crop_arr, image_patch_size)
            return TokenizedVisionData(
                tokens=tokens,
                images=images,
                depth_patches=None if depth_arr is None else batch_pixels_to_patches(depth_arr, image_patch_size),
                image_masks=mask_arr,
                token_pooling=pooling_idx,
                token_mapping=patch_idx_arr,
                patch_pos_ids=patch_pos_ids_from_mapping(
                    images.shape[0], images.shape[1], crop_patch_w,
                    token_mapping=patch_idx_arr, global_crop=True),
                query_masks=query_masks,
                metadata=dict(resized_size=resized_to),
                position_ids=position_ids,
            )
        else:
            raise NotImplementedError(self.crop_mode)


@dataclasses.dataclass
class MultiImagePreprocessor:
    image_preprocessor: MultiCropImagePreprocessor
    max_images: int

    def get_output_shapes(self) -> Dict[str, TensorSpec]:
        image_shapes = self.image_preprocessor.get_output_shapes()
        tokens_shape = image_shapes.pop("tokens") * self.max_images
        tokens_shape = tokens_shape.extend(
            sum(len(self.image_preprocessor.tokenizer.encode(f"Image {i+1}")) for i in range(self.max_images))
        )
        for k, v in image_shapes.items():
            assert k in ["images", "image_masks", "depth_patches", "token_pooling", "patch_pos_ids"] + DYNAMIC_CROP_KEYS
            new_shape = list(v.shape)
            # Dim 0 is the per-image axis for every one of these: crops (or patches, when
            # `dynamic` drops the crop axis) for images/image_masks, visual tokens for
            # token_pooling, and n_images for the vit_patch_* keys.
            new_shape[0] *= self.max_images
            image_shapes[k] = TensorSpec(tuple(new_shape), v.dtype)
        image_shapes["tokens"] = tokens_shape
        return image_shapes

    def __call__(
        self,
        images,
        is_training=False,
        rng=None,
    ) -> List[TokenizedVisionData]:
        tokenized_images = []
        for idx, image in enumerate(images):
            image_data = self.image_preprocessor(image, is_training, rng)
            if len(images) > 1:
                # Add prefix to the image tokens if there are multiple images
                prefix = f"Image {idx + 1}"
                prefix_tokens = self.image_preprocessor.tokenizer.encode(prefix)
                image_data.tokens = np.concatenate([prefix_tokens, image_data.tokens], 0)
                if image_data.position_ids is not None:
                    # Text-like prefix, then offset the relative image coords.
                    n_prefix = len(prefix_tokens)
                    prefix_pos = text_like_position_ids(0, n_prefix)
                    image_data.position_ids = np.concatenate(
                        [prefix_pos, image_data.position_ids + n_prefix], 0)
                    assert len(image_data.position_ids) == len(image_data.tokens)
            tokenized_images.append(image_data)
            if self.max_images is not None and idx == self.max_images - 1:
                break
        return tokenized_images

