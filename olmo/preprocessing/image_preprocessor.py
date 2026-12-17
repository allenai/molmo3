import dataclasses
import logging
import math
import multiprocessing
import os
import warnings
from io import BytesIO
from typing import Tuple, Iterable, List, Optional, Set

import PIL
import numpy as np
import torch
import torchvision.transforms
from PIL import ImageFile, ImageOps
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import convert_image_dtype
from tqdm import tqdm
from transformers.image_utils import (
    OPENAI_CLIP_MEAN,
    OPENAI_CLIP_STD,
)

from olmo.data.dataset import DATA_HOME, MULTI_IMG_DATA_HOME
from olmo.io import get_bytes_range, write_file, file_exists

DEFAULT_IMAGE_PATH = "/weka/oe-training-default/mm-olmo/torch_datasets"
DEFAULT_MULTI_IMAGE_PATH = "/weka/oe-training-default/mm-olmo/multi_image_datasets"


def setup_pil():
    PIL.Image.MAX_IMAGE_PIXELS = None
    ImageFile.LOAD_TRUNCATED_IMAGES = True


def load_pil_image(image_path: str) -> PIL.Image.Image:
    setup_pil()  # Call here so the setting is applied in multi-processing contexts
    # This a bit of hack to handle cases where the image path was hard-coded
    # into the dataset to the weka path
    if DATA_HOME != DEFAULT_IMAGE_PATH and DEFAULT_IMAGE_PATH in image_path:
        image_path = image_path.replace(DEFAULT_IMAGE_PATH, DATA_HOME)
    elif MULTI_IMG_DATA_HOME != DEFAULT_MULTI_IMAGE_PATH and DEFAULT_MULTI_IMAGE_PATH in image_path:
        image_path = image_path.replace(DEFAULT_MULTI_IMAGE_PATH, MULTI_IMG_DATA_HOME)
    # Ignore image loading warning
    with warnings.catch_warnings(record=True) as w:
        if image_path.startswith("gs://"):
            image_bytes = get_bytes_range(image_path, 0, None)
            img = PIL.Image.open(BytesIO(image_bytes))
        else:
            img = PIL.Image.open(image_path)
        img = img.convert("RGB")
    try:
        img = ImageOps.exif_transpose(img)
    except Exception as e:
        pass
    return img


def load_image(image_path):
    setup_pil()  # Call here so the setting is applied in multi-processing contexts
    if isinstance(image_path, PIL.Image.Image):
        # Avoid annoying palette transparency warnings filling up the logs
        with warnings.catch_warnings(record=True) as w:
            image = image_path.convert("RGB")
        try:
            image = ImageOps.exif_transpose(image)
        except Exception as e:
            pass
        return np.array(image)
    elif isinstance(image_path, np.ndarray):
        assert len(image_path.shape) == 3, "Image should have 3 dimensions"
        # 4 channels = RGB + an opt-in query-marker plane (see _split_query_plane). The plane rides
        # the RGB through resize and cropping so its geometry cannot drift from the image's.
        assert image_path.shape[2] in (3, 4), "Image should have 3 or 4 channels"
        assert image_path.dtype == np.uint8, "Image should have uint8 type"
        return image_path
    else:
        from olmo.data.dataset import DATA_HOME, MULTI_IMG_DATA_HOME

        # This a bit of hack to handle cases where the image path was hard-coded
        # into the dataset to the weka path
        if DATA_HOME != DEFAULT_IMAGE_PATH and DEFAULT_IMAGE_PATH in image_path:
            image_path = image_path.replace(DEFAULT_IMAGE_PATH, DATA_HOME)
        elif MULTI_IMG_DATA_HOME != DEFAULT_MULTI_IMAGE_PATH and DEFAULT_MULTI_IMAGE_PATH in image_path:
            image_path = image_path.replace(DEFAULT_MULTI_IMAGE_PATH, MULTI_IMG_DATA_HOME)

        # Ignore image loading warning
        with warnings.catch_warnings(record=True) as w:
            if image_path.startswith("gs://"):
                image_bytes = get_bytes_range(image_path, 0, None)
                with PIL.Image.open(BytesIO(image_bytes)) as image:
                    return load_image(image)
            else:
                with PIL.Image.open(image_path) as image:
                    return load_image(image)


def save_image(args) -> Tuple[str, bool]:
    image: PIL.Image.Image = args[0]
    filename: str = args[1]

    if isinstance(image, bytes):
        image_bytes = image
    else:
        assert isinstance(image, PIL.Image.Image), \
            f"{filename}: Expected a PIL image, got {type(image)}"
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        image_bytes = buffer.getvalue()
    write_file(
        os.path.dirname(filename),
        os.path.basename(filename),
        image_bytes,
        save_overwrite=True
    )
    return filename, file_exists(filename)


def save_images(
    pil_images: Iterable[PIL.Image.Image],
    filenames: List[str],
    n_procs: int = 1,
) -> Set[str]:
    if n_procs != 1:
        def _iter():
            with multiprocessing.Pool(processes=n_procs, initializer=setup_pil) as pool:
                for val in pool.imap_unordered(save_image, zip(pil_images, filenames)):
                    yield val
    else:
        setup_pil()
        def _iter():
            for val in zip(pil_images, filenames):
                yield save_image(val)

    pbar = tqdm(total=len(filenames), desc="Saving images")
    saved_images = set()
    for val in _iter():
        if val[1]:
            saved_images.add(val[0])
        pbar.update(1)
    pbar.close()
    logging.info(
        f"Saved {len(saved_images)}/{len(filenames)} ({len(saved_images)/len(filenames) * 100:0.2f}%) images")
    return saved_images


def get_smart_size(
    height: int,
    width: int,
    factor: int = 28,
    min_area: int = 14 * 14,
    max_area: int = 1792,
    min_height: Optional[int] = None,
    min_width: Optional[int] = None,
) -> Tuple[int, int]:
    """Rescale an image so that it can be encoded at (close to) its native aspect ratio.

    Used by the `dynamic` crop mode. The returned size satisfies:

    1. Both dimensions are divisible by `factor`.
    2. The number of blocks, `(H/factor) * (W/factor)`, is within `[min_area, max_area]`.
    3. `min_height`/`min_width` (in pixels, if given) are respected unless that would violate
       `max_area`.
    4. The aspect ratio is preserved as closely as possible, and is only sacrificed when that is
       the only way to satisfy 1-3.

    Note `min_area`/`max_area` count **blocks of `factor` pixels**, not pixels. Callers pass
    `factor = image_patch_size * pooling_size`, so one block is one pooled visual token and
    `max_area` is therefore the per-image visual-token budget.

    :return: (height, width) in pixels
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"height and width must be positive, got {height}x{width}")

    # Scale up so neither side is below one block, then convert to block units
    scale = max(1.0, factor / height, factor / width)
    H = max(1, math.ceil((height * scale) / factor))
    W = max(1, math.ceil((width * scale) / factor))

    h_min_blocks = math.ceil(min_height / factor) if min_height else 1
    w_min_blocks = math.ceil(min_width / factor) if min_width else 1

    # Enforce max_area, preserving the aspect ratio
    if H * W > max_area:
        beta = math.sqrt((H * W) / max_area)
        H = max(1, math.floor(H / beta))
        W = max(1, math.floor(W / beta))
        # Flooring can still leave us over budget when one side has collapsed to a single block,
        # in which case the whole budget goes to the other side
        if H * W > max_area:
            if H == 1:
                W = max_area
            elif W == 1:
                H = max_area

    # Enforce min_area and the per-dimension minimums
    if (H * W < min_area) or (H < h_min_blocks) or (W < w_min_blocks):
        H = max(H, h_min_blocks)
        W = max(W, w_min_blocks)
        if H * W < min_area:
            beta = math.sqrt(min_area / (H * W))
            H = math.ceil(H * beta)
            W = math.ceil(W * beta)

        # Raising to meet the minimums can push us back over max_area. There is no scaling that
        # satisfies both, so search for the in-bounds shape closest to the original aspect ratio
        # (compared in log space so that being 2x too tall and 2x too wide cost the same).
        if H * W > max_area:
            original_ratio = height / width
            best_diff = float("inf")
            for h_cand in range(max(1, h_min_blocks), max_area + 1):
                min_w = max(math.ceil(min_area / h_cand), w_min_blocks)
                max_w = max_area // h_cand
                if min_w > max_w:
                    continue
                for w_cand in range(min_w, max_w + 1):
                    diff = abs(math.log(h_cand / w_cand) - math.log(original_ratio))
                    if diff < best_diff:
                        best_diff = diff
                        H, W = h_cand, w_cand

    return int(H * factor), int(W * factor)


def resize_and_pad(
    image,
    desired_output_size,
    is_training=False,
    resize_method="torch-bilinear",
    pad_value=0,
    rng=np.random
):
    """Resize an image while padding to preserve uts aspect ratio."""
    desired_height, desired_width = desired_output_size
    height, width = image.shape[:2]

    # Cast into float32 since the training code did this in float32 and it (very rarely) effects
    # the results after rounding.
    image_scale_y = np.array(desired_height, np.float32) / np.array(height, np.float32)
    image_scale_x = np.array(desired_width, np.float32) / np.array(width, np.float32)
    image_scale = min(image_scale_x, image_scale_y)
    scaled_height = int(np.array(height, np.float32) * image_scale)
    scaled_width = int(np.array(width, np.float32) * image_scale)

    if resize_method in ["tensorflow", "tensorflow-random"]:
        # This how the original training code did resizing, it can produce slightly different
        # results then using torch resize so we keep it just in case
        import tensorflow as tf
        if resize_method == "tensorflow-random" and is_training:
            resize_methods = sorted([k for k in tf.image.ResizeMethod.__dict__.keys() if k.isupper()])
            mode = resize_methods[rng.randint(len(resize_methods))]
            mode = getattr(tf.image.ResizeMethod, mode)
        else:
            mode = tf.image.ResizeMethod.BILINEAR
        image = tf.image.convert_image_dtype(tf.constant(image), dtype=tf.float32)
        image = tf.image.resize(
            image,
            [scaled_height, scaled_width],
            method=mode,
            antialias=True,
        )
        image = tf.clip_by_value(image, 0.0, 1.0)
        image = image.numpy()
    elif resize_method in ["torch-bilinear", "torch-rng"]:
        image = torch.permute(torch.from_numpy(image), [2, 0, 1])
        image = convert_image_dtype(image)  # resize in float32 to match the training code
        if resize_method == "torch-rng"  and is_training:
            options = [InterpolationMode.BILINEAR, InterpolationMode.NEAREST_EXACT,
                       InterpolationMode.BICUBIC, InterpolationMode.LANCZOS, InterpolationMode.HAMMING]
            mode = options[rng.randint(len(options))]
        else:
            mode = InterpolationMode.BILINEAR
        image = torchvision.transforms.Resize([scaled_height, scaled_width], mode, antialias=True)(image)
        image = torch.clip(image, 0.0, 1.0)
        image = torch.permute(image, [1, 2, 0]).numpy()
    else:
        raise NotImplementedError(resize_method)

    top_pad = (desired_height - scaled_height) // 2
    left_pad = (desired_width - scaled_width) // 2
    padding = [
        [top_pad, desired_height - scaled_height - top_pad],
        [left_pad, desired_width - scaled_width - left_pad],
        [0, 0]
    ]
    image_mask = np.pad(np.ones_like(image[:, :, 0], dtype=bool), padding[:2])
    image = np.pad(image, padding, constant_values=pad_value)
    return image, image_mask


def metaclip_resize(image, desired_output_size):
    image = torch.permute(torch.from_numpy(image), [2, 0, 1])
    if torch.is_floating_point(image):
        image = torchvision.transforms.Resize(
            desired_output_size, InterpolationMode.BICUBIC, antialias=True)(image)
        image = torch.clip(image, 0.0, 1.0)
    else:
        assert image.dtype == torch.uint8, "Expected float images or uint8 images, but got {}".format(image.dtype)
        image = torchvision.transforms.Resize(
            desired_output_size, InterpolationMode.BICUBIC, antialias=True)(image)
        image = image.to(torch.float32)
        image = torch.clip(image, 0, 255)
        image = image / 255.0
    resized = torch.permute(image, [1, 2, 0]).numpy()
    image_mask = np.ones_like(resized[:, :, 0], dtype=np.bool_)
    return resized, image_mask


def siglip_resize_and_pad(
    image: np.ndarray,
    desired_output_size: Tuple[int, int],
    float32=True
) -> Tuple[np.ndarray, np.ndarray]:
    in_min = 0.0
    in_max = 255.0

    if len(image.shape) == 3:
        is_video = False
        image = torch.permute(torch.from_numpy(image), [2, 0, 1])
    else:
        is_video = True
        image = torch.permute(torch.from_numpy(image), [0, 3, 1, 2])
    dtype = image.dtype
    if torch.is_floating_point(image):
        resized = torchvision.transforms.Resize(
            desired_output_size,
            InterpolationMode.BILINEAR,
            antialias=False,
        )(image)
        resized = torch.clip(resized, 0.0, 1.0).to(dtype)
    else:
        assert image.dtype == torch.uint8, "SigLIP expects float images or uint8 images, but got {}".format(image.dtype)
        resized = torchvision.transforms.Resize(
            desired_output_size,
            InterpolationMode.BILINEAR,
            antialias=False,
        )(image)
        resized = torch.clip(resized, 0, 255).to(dtype)

    if float32:
        resized = resized.to(torch.float32)
        resized = (resized - in_min) / (in_max - in_min)

    if is_video:
        resized = torch.permute(resized, [0, 2, 3, 1]).numpy()
        image_mask = None
    else:
        resized = torch.permute(resized, [1, 2, 0]).numpy()
        image_mask = np.ones_like(resized[:, :, 0], dtype=np.bool_)

    return resized, image_mask


def dino_resize_and_pad(
    image: np.ndarray,
    desired_output_size: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    image = torch.permute(torch.from_numpy(image), [2, 0, 1])
    dtype = image.dtype
    if torch.is_floating_point(image):
        resized = torchvision.transforms.Resize(
            desired_output_size,
            InterpolationMode.BICUBIC,
            antialias=True,
        )(image)
        resized = torch.clip(resized, 0.0, 1.0).to(torch.float32)
    else:
        assert image.dtype == torch.uint8, "DINOv2 expects float images or uint8 images, but got {}".format(image.dtype)
        resized = torchvision.transforms.Resize(
            desired_output_size,
            InterpolationMode.BICUBIC,
            antialias=True,
        )(image)
        resized = torch.clip(resized, 0, 255).to(torch.float32)
        resized = resized / 255.0

    resized = torch.permute(resized, [1, 2, 0]).numpy()
    image_mask = np.ones_like(resized[:, :, 0], dtype=np.bool_)

    return resized, image_mask


def select_tiling(h, w, patch_size, max_num_crops, min_crops=None):
    """Divide in image of size [w, h] in up to max_num_patches of size patch_size"""
    original_size = np.stack([h, w])  # [1, 2]
    original_res = h * w
    tilings = []
    for i in range(1, max_num_crops + 1):
        for j in range(1, max_num_crops + 1):
            if i*j <= max_num_crops:
                tilings.append((i, j))
    # sort so argmin and argmax favour smaller tilings in the event of a tie
    tilings.sort(key=lambda x: (x[0]*x[1], x[0]))
    if min_crops:
        # a lower bound on the crop count (0 is the maximize-resizing signal below)
        tilings = [t for t in tilings if t[0] * t[1] >= min_crops] or tilings[-1:]
    candidate_tilings = np.array(tilings, dtype=np.int32)  # [n_resolutions, 2]
    candidate_resolutions = candidate_tilings * patch_size  # [n_resolutions, 2]

    # How much we would need to scale the image to fit exactly in each tiling
    original_size = np.stack([h, w], dtype=np.float32)  # [1, 2]

    # The original size can be zero in rare cases if the image is smaller than the margin
    # In those cases letting the scale become infinite means the tiling is based on the
    # other side, or falls back to the smallest tiling
    with np.errstate(divide='ignore'):
        required_scale_d = candidate_resolutions.astype(np.float32) / original_size,
    required_scale = np.min(required_scale_d, axis=-1, keepdims=True)  # [n_resolutions, 1]
    if min_crops == 0:  # Signal to maximize resizing
        ix = np.argmax(required_scale)
    elif np.all(required_scale < 1):
        # We are forced to downscale, so try to minimize the amount of downscaling
        ix = np.argmax(required_scale)
    else:
        # Pick the resolution that required the least upscaling so that it most closely fits the image
        required_scale = np.where(required_scale < 1.0, 10e9, required_scale)
        ix = np.argmin(required_scale)
    return candidate_tilings[ix]


@dataclasses.dataclass
class ImagePreprocessor:
    """Preprocesses an image, usually matching the pre-processing used by a pre-trained ViT"""
    normalize: str = "siglip"
    resize: str = "siglip"
    pad_value: float = 0
    image_patch_size: int = 14
    base_image_input_size: Tuple[int, int] = (336, 336)
    use_image_mask: bool = False
    normalize_on_gpu: bool = False
    resize_factor: int = 14 * 2
    """Pixel quantum for the `dynamic` crop mode, passed to `get_smart_size` as `factor`.

    Must be `image_patch_size * pooling_size` so that the resulting patch grid divides evenly by
    the pooling window; `MolmoVisionBackboneConfig.build_preprocessor` sets it from those.
    """

    def unnormalize_image(self, image: np.ndarray):
        if self.normalize_on_gpu:
            return image
        if self.normalize == "openai":
            return (image * np.array(OPENAI_CLIP_STD, dtype=np.float32)[None, None, :] +
                    np.array(OPENAI_CLIP_MEAN, dtype=np.float32)[None, None, :])
        elif self.normalize == "siglip":
            return (image + 1) / np.asarray(2.0, dtype=np.float32)
        elif self.normalize == "dino":
            return (image * np.array((0.229, 0.224, 0.225), dtype=np.float32)[None, None, :] +
                    np.array((0.485, 0.456, 0.406), dtype=np.float32)[None, None, :])
        else:
            raise NotImplementedError()

    def normalize_image_tensor(self, image):
        if self.normalize == "siglip":
            if image.dtype == torch.uint8:
                image = image.float() / 255.0
            return image * 2 - 1
        else:
            raise NotImplementedError(self.normalize)

    def normalize_image(self, image):
        if self.normalize_on_gpu:
            return image
        if self.normalize == "openai":
            image -= np.array(OPENAI_CLIP_MEAN, dtype=np.float32)[None, None, :]
            image /= np.array(OPENAI_CLIP_STD, dtype=np.float32)[None, None, :]
        elif self.normalize == "siglip":
            image = np.asarray(-1.0, dtype=np.float32) + image * np.asarray(2.0, dtype=np.float32)
        elif self.normalize == "dino":
            image -= np.array([0.485, 0.456, 0.406], dtype=np.float32)[None, None, :]
            image /= np.array([0.229, 0.224, 0.225], dtype=np.float32)[None, None, :]
        else:
            raise NotImplementedError(self.normalize)
        return image

    def _normalize_keeping_query_plane(self, arr):
        """Normalize RGB only, leaving any 4th (query-marker) plane untouched.

        The plane is an alpha in [0, 1]. Normalizing it would map its empty background to the
        normalizer's low value (-1 for siglip), turning "no marker" into a large constant that
        every patch would carry -- a silent global bias. Split, normalize, re-attach.
        """
        if arr.shape[-1] != 4:
            return self.normalize_image(arr)
        rgb, plane = arr[..., :3], arr[..., 3:]
        return np.concatenate([self.normalize_image(rgb), plane], -1)

    def resize_image(self, image, output_size, is_training, rng):
        # `VitConfig.resize_mode` carries a "-dynamic" suffix to tell the ViT to interpolate its
        # position embeddings per image; the resizer itself is unaffected by it.
        resize = self.resize.replace("-dynamic", "")
        if resize == "siglip":
            crop_arr, mask_arr = siglip_resize_and_pad(image, output_size, float32=not self.normalize_on_gpu)
        elif resize == "dino":
            crop_arr, mask_arr = dino_resize_and_pad(image, output_size)
        elif resize == "metaclip":
            crop_arr, mask_arr = metaclip_resize(image, output_size)
        else:
            resize = "torch-bilinear" if resize == "default" else resize
            crop_arr, mask_arr = resize_and_pad(
                image, output_size, pad_value=self.pad_value, rng=rng, is_training=is_training,
                resize_method=resize)
        return crop_arr, mask_arr

    def resize_depth_code(
        self, depth_code: Optional[np.ndarray], output_size: Tuple[int, int],
    ) -> Optional[np.ndarray]:
        """Nearest-neighbor resize of depth codes, matching the RGB resize and padding."""
        if depth_code is None:
            return None
        if depth_code.dtype != np.uint8 or depth_code.ndim != 2:
            raise ValueError("depth must be a two-dimensional uint8 range-code map")
        resize = self.resize.replace("-dynamic", "")
        depth_tensor = torch.from_numpy(depth_code)[None]
        if resize in ("siglip", "dino"):
            return torchvision.transforms.Resize(
                output_size, InterpolationMode.NEAREST_EXACT, antialias=False)(depth_tensor)[0].numpy()
        if resize == "metaclip":
            raise NotImplementedError("depth input does not support the metaclip center crop")
        desired_height, desired_width = output_size
        height, width = depth_code.shape
        scale = min(np.float32(desired_height) / np.float32(height),
                    np.float32(desired_width) / np.float32(width))
        scaled_height = int(np.float32(height) * scale)
        scaled_width = int(np.float32(width) * scale)
        scaled = torchvision.transforms.Resize(
            [scaled_height, scaled_width], InterpolationMode.NEAREST_EXACT,
            antialias=False)(depth_tensor)[0].numpy()
        top_pad = (desired_height - scaled_height) // 2
        left_pad = (desired_width - scaled_width) // 2
        return np.pad(scaled, [
            [top_pad, desired_height - scaled_height - top_pad],
            [left_pad, desired_width - scaled_width - left_pad],
        ], constant_values=0)

    def build_single_crop(self, image, is_training, rng, image_size=None, depth=None):
        image_size = image_size or self.base_image_input_size
        resized, resized_mask = self.resize_image(image, image_size, is_training, rng)
        resized = self._normalize_keeping_query_plane(resized)
        if len(resized.shape) == 3:
            resized = np.expand_dims(resized, 0)
        resized_mask = np.expand_dims(resized_mask, 0)
        crop_patch_w = image_size[1] // self.image_patch_size
        crop_patch_h = image_size[0] // self.image_patch_size
        resize_idx = np.arange(crop_patch_w*crop_patch_h).reshape([crop_patch_h, crop_patch_w])
        if not self.use_image_mask:
            resized_mask = None
        depth_arr = self.resize_depth_code(depth, image_size)
        if depth_arr is not None:
            depth_arr = np.expand_dims(depth_arr, 0)
        return resized, resized_mask, resize_idx, depth_arr

    def build_dynamic_crop(self, image, is_training, rng, min_area, max_area, depth=None):
        """Resize an image to (close to) its native aspect ratio as a single crop.

        Unlike `build_overlapping_crops` this produces exactly one crop, whose size -- and so the
        number of patches -- varies per image.

        :return crop_arr: [1, h, w, 3] The crop
        :return mask_arr: [1, h, w] The padding mask, or None
        :return patch_idx: [Hp, Wp] For each patch of the crop, its index in `crop_arr`
        """
        if len(image.shape) == 3:
            height, width = image.shape[:2]
        else:
            height, width = image.shape[1:3]

        output_size = get_smart_size(
            height, width, self.resize_factor, min_area, max_area)
        resized, resized_mask = self.resize_image(image, output_size, is_training, rng)
        resized = self.normalize_image(resized)
        if len(resized.shape) == 3:
            resized = np.expand_dims(resized, 0)
        resized_mask = np.expand_dims(resized_mask, 0)
        crop_patch_h = output_size[0] // self.image_patch_size
        crop_patch_w = output_size[1] // self.image_patch_size
        patch_idx = np.arange(crop_patch_h*crop_patch_w).reshape([crop_patch_h, crop_patch_w])
        if not self.use_image_mask:
            resized_mask = None
        depth_arr = self.resize_depth_code(depth, output_size)
        if depth_arr is not None:
            depth_arr = np.expand_dims(depth_arr, 0)
        return resized, resized_mask, patch_idx, depth_arr

    def build_overlapping_crops(self, image, is_training, rng, max_crops, overlap_margins,
                                min_crops=None, depth=None):
        """Decompose an image into a set of overlapping crops

        :return crop_arr: [n_crops, h, w, 3] The crops
        :return mask_arr: [n_crops, h, w] The padding masks
        :return patch_idx: [overlap_patch_h, overlap_patch_w] For each patch in the resized image
                           the crops were extracted from, what patch in `crop_arr` it corresponds to
        """
        original_image_h, original_image_w = image.shape[:2]
        base_image_input_size = self.base_image_input_size
        image_patch_size = self.image_patch_size
        crop_size = base_image_input_size[0]
        assert base_image_input_size[0] == base_image_input_size[1]

        left_margin, right_margin = overlap_margins
        total_margin_pixels = image_patch_size*(right_margin + left_margin)  # pixels removed per dim
        crop_patches = base_image_input_size[0] // image_patch_size  # patches per crop dim
        crop_window_patches = crop_patches - (right_margin + left_margin)  # usable patches
        crop_window_size = crop_window_patches * image_patch_size
        crop_patch_w = base_image_input_size[1] // image_patch_size
        crop_patch_h = base_image_input_size[0] // image_patch_size
        original_image_h, original_image_w = image.shape[:2]
        crop_size = base_image_input_size[0]

        # Decide how to tile the image, to account for the overlap margins we compute the tiling
        # as if we had an image without the margins and were using a crop size without the margins
        tiling = select_tiling(
            max(original_image_h - total_margin_pixels, 1),
            max(original_image_w - total_margin_pixels, 1),
            crop_window_size,
            max_crops,
            min_crops
        )

        resized_to = [tiling[0]*crop_window_size+total_margin_pixels, tiling[1]*crop_window_size+total_margin_pixels]
        src, img_mask = self.resize_image(image, resized_to, is_training, rng)
        src = self._normalize_keeping_query_plane(src)
        depth_src = self.resize_depth_code(depth, resized_to)

        # Now we have to split the image into crops, and track what patches came from
        # where in `patch_idx_arr`
        n_crops = tiling[0] * tiling[1]
        # channels from `src`, not a literal 3: a 4th query-marker plane must be carved up by THIS
        # loop, not a re-derived one, or a point near a crop seam gets marked in the wrong subset of
        # the 2-4 crops it appears in.
        crop_arr = np.zeros([n_crops, crop_size, crop_size, src.shape[-1]], dtype=src.dtype)
        mask_arr = np.zeros([n_crops, crop_size, crop_size], dtype=img_mask.dtype)
        depth_arr = (None if depth_src is None else
                     np.zeros([n_crops, crop_size, crop_size], dtype=np.uint8))
        patch_idx_arr = np.zeros([n_crops, crop_patch_h, crop_patch_w], dtype=np.int32)
        on = 0
        on_crop = 0
        for i in range(tiling[0]):
            # Slide over `src` by `crop_window_size` steps, but extract crops of size `crops_size`
            # which results in overlapping crop windows
            y0 = i*crop_window_size
            for j in range(tiling[1]):
                x0 = j*crop_window_size
                crop_arr[on_crop] = src[y0:y0+crop_size, x0:x0+crop_size]
                mask_arr[on_crop] = img_mask[y0:y0+crop_size, x0:x0+crop_size]
                if depth_arr is not None:
                    depth_arr[on_crop] = depth_src[y0:y0+crop_size, x0:x0+crop_size]
                patch_idx = np.arange(crop_patch_w*crop_patch_h).reshape(crop_patch_h, crop_patch_w)
                patch_idx += on_crop * crop_patch_h * crop_patch_w

                # Mask out idx that are in the overlap region
                if i != 0:
                    patch_idx[:left_margin, :] = -1
                if j != 0:
                    patch_idx[:, :left_margin] = -1
                if i != tiling[0]-1:
                    patch_idx[-right_margin:, :] = -1
                if j != tiling[1]-1:
                    patch_idx[:, -right_margin:] = -1
                patch_idx_arr[on_crop] = patch_idx
                on_crop += 1

        # `patch_idx_arr` is ordered crop-by-crop, here we transpose `patch_idx_arr`
        # so it is ordered left-to-right order
        patch_idx_arr = np.reshape(
            patch_idx_arr,
            [tiling[0], tiling[1], crop_patch_h, crop_patch_w]
        )
        patch_idx_arr = np.transpose(patch_idx_arr, [0, 2, 1, 3])
        patch_idx_arr = np.reshape(patch_idx_arr, [-1])

        # Now get the parts not in the overlap region, so it should map each patch in `src`
        # to the correct patch it should come from in `crop_arr`
        patch_idx_arr = patch_idx_arr[patch_idx_arr >= 0].reshape(
            src.shape[0]//image_patch_size,
            src.shape[1]//image_patch_size,
            )
        if not self.use_image_mask:
            mask_arr = None
        return crop_arr, mask_arr, patch_idx_arr, resized_to[::-1], depth_arr
