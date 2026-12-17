import dataclasses
import logging
import math
import os
import time
from functools import partial
from typing import Callable, List, Optional, Tuple

import torch
import torch.backends.cuda
import torch.distributed.checkpoint.state_dict as dist_cp_sd
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.fsdp import fully_shard
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.activations import get_activation

from olmo.config import BaseConfig, StrEnum, D
from olmo.nn.llm import AttentionType, ActivationType
from olmo.torch_util import get_global_rank
from olmo.nn.flash_attention_api import (
    has_flash_attn_2,
    has_flash_attn_3,
    has_flash_attn_4,
    dispatch_flash_attn,
    dispatch_flash_attn_3,
    dispatch_flash_attn_4,
)
from olmo.util import resource_path

log = logging.getLogger(__name__)


class VisionBackboneType(StrEnum):
    openai = "openai"
    siglip = "siglip"
    dino = "dino"
    # Packed variants encode one variable-sized crop per image, for `crop_mode="dynamic"`. They
    # always use flash-attn varlen attention and interpolate position embeddings per image.
    openai_packed = "openai_packed"
    siglip_packed = "siglip_packed"
    dino_packed = "dino_packed"


PACKED_BACKBONES = {
    VisionBackboneType.openai_packed: VisionBackboneType.openai,
    VisionBackboneType.siglip_packed: VisionBackboneType.siglip,
    VisionBackboneType.dino_packed: VisionBackboneType.dino,
}
"""Packed backbone type -> the family it shares parameter names (and checkpoints) with."""


class SdpaBackendType(StrEnum):
    """SDPA backend to use"""
    math = "math"
    efficient = "efficient"
    cudnn = "cudnn"
    flash = "flash"
    all = "all"


def _expand_token(token, batch_size: int):
    return token.view(1, 1, -1).expand(batch_size, -1, -1)


class VitConfig(BaseConfig):
    """Config for a vision transformer"""
    image_model_type: VisionBackboneType = VisionBackboneType.openai
    image_default_input_size: Tuple[int, int] = (336, 336)
    image_patch_size: int = 14
    image_emb_dim: int = 1024
    image_num_heads: int = 16
    image_num_key_value_heads: int = 16
    image_num_layers: int = 24
    image_head_dim: int = 64
    image_mlp_dim: int = 4096
    image_mlp_activations: ActivationType = ActivationType.gelu
    image_num_pos: int = 577
    image_norm_eps: float = 1e-5
    attention_dropout: float = 0.0
    residual_dropout: float = 0.0
    initializer_range: float = 0.02

    float32_attention: bool = True

    attention_type: AttentionType = AttentionType.sdpa

    sdpa_backend: SdpaBackendType = SdpaBackendType.all

    activation_checkpointing: bool = True
    """Allow activation checkpointing for each layer"""

    fsdp_blocks_per_group: int = 1
    """How many transformer blocks share one FSDP group.
    
    Since this blocks are small in improve performance to put them in one group
    """

    init_path: Optional[str] = None
    """Path to initialize the ViT with"""

    resize_mode: str = "default"
    """How to resize images for this ViT"""

    pad_value: float = 0
    """Value to pad images with if the resize model pads image"""

    normalize: str = "openai"
    """How to normalize images for this ViT"""

    max_patches: int = 4 * 1408
    """Packed backbones only: the largest patch count a single image can have.

    Should match the preprocessor's budget, `4 * MultiCropConfig.max_area` for 2x2 pooling.
    """

    def __post_init__(self):
        self.image_default_input_size = tuple(self.image_default_input_size)  # type: ignore[assignment]
        if self.is_packed:
            # Packed ViTs only implement the varlen flash path; there is no masked fallback
            assert self.attention_type == AttentionType.flash, (
                f"{self.image_model_type} requires attention_type=flash, got "
                f"{self.attention_type}: packed ViTs only support flash-attn varlen attention")
            # Position embeddings are resampled from a square grid, so the table has to be one
            n_spatial = self.image_num_pos - self.num_prefix_tokens
            side = int(round(n_spatial ** 0.5))
            assert side * side == n_spatial, (
                f"{self.image_model_type} needs a square position table to resample from, but "
                f"image_num_pos={self.image_num_pos} leaves {n_spatial} spatial positions")

    @classmethod
    def update_legacy_settings(cls, config: D) -> D:
        for key in ["truncate_pos_ids", "image_pos_patch_size", "image_dropout_rate"]:
            config.pop(key, None)
        return config

    @property
    def is_packed(self) -> bool:
        return self.image_model_type in PACKED_BACKBONES

    @property
    def packed_family(self) -> VisionBackboneType:
        """The non-packed family this backbone shares parameter names with."""
        return PACKED_BACKBONES[self.image_model_type]

    @property
    def num_prefix_tokens(self) -> int:
        """Number of non-patch tokens the backbone prepends (a class token, or none)."""
        family = PACKED_BACKBONES.get(self.image_model_type, self.image_model_type)
        return 0 if family == VisionBackboneType.siglip else 1

    def as_pooling_config(self) -> "VitConfig":
        """Config for the connector's pooling attention, which is not a ViT.

        The pooler borrows the ViT's dimensions but attends over the handful of patches making up one
        visual token, never over an image -- so it runs plain sdpa in fp32 and is never packed.
        Clearing the packed type matters: otherwise a packed backbone would drag its
        flash-attn-only requirement onto a module that deliberately does not use flash.
        """
        return dataclasses.replace(
            self,
            image_model_type=PACKED_BACKBONES.get(self.image_model_type, self.image_model_type),
            attention_type=AttentionType.sdpa,
            float32_attention=True,
        )

    @property
    def image_num_patch(self):
        h, w = self.image_default_input_size
        return h // self.image_patch_size, w // self.image_patch_size

    def build(self, device):
        if self.is_packed:
            return PackedVisionTransformer(self, device)
        elif self.image_model_type == VisionBackboneType.openai:
            return VisionTransformer(self)
        elif self.image_model_type == VisionBackboneType.siglip:
            return SiglipVisionTransformer(self)
        elif self.image_model_type == VisionBackboneType.dino:
            return DinoVisionTransformer(self)
        else:
            raise NotImplementedError(f"Unknown image model type: {self.image_model_type}")


def vit_activation_checkpoint_function(cfg: VitConfig):
    preserve_rng_state = (
        (cfg.attention_dropout != 0.0) or (cfg.residual_dropout != 0.0)
    )
    from torch.utils.checkpoint import checkpoint

    return partial(
        checkpoint,
        preserve_rng_state=preserve_rng_state,
        use_reentrant=False,
    )


class PatchPackingUtils:
    """Converts between a right-padded batch of patches and one flat packed sequence.

    The `dynamic` crop mode gives every image its own patch grid, so a batch of them can only be
    stored right-padded to the largest. Running attention on that padding would be wrong (there is
    no mask in the flash path) and wasteful, so the packed ViT gathers the real patches into a
    single sequence and runs varlen attention over it.

    **Each image is its own attention segment.** `cu_seqlens` therefore has one entry per image, not
    per batch row. That matters once several images share a row -- which is exactly what
    `olmo.data.dynamic_packer` does -- because a per-row segment would let separately packed
    examples attend to each other inside the ViT, while the LLM side deliberately isolates them via
    `subsegment_ids`. Per-image segments make a sample's ViT output independent of how it was packed,
    matching the multi-crop modes where every crop is encoded on its own.
    """

    @staticmethod
    def to_packed(
        x: torch.Tensor,
        vit_patch_grids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
        """Gather the real patches of a padded batch into one sequence.

        :param x: (batch_size, max_patches, dim) right-padded patch features
        :param vit_patch_grids: (batch_size, n_images, 2) or (batch_size, 2) of (Hp, Wp) per image,
            with padding images marked by a non-positive grid
        :return x_packed: (total_patches, dim)
        :return cu_seqlens: (n_segments + 1,) int32 segment boundaries, one segment per image
        :return max_seqlen: longest segment, which flash-attn needs as a Python int
        :return mask: (batch_size, max_patches) bool marking which inputs were kept, for `to_padded`
        """
        if vit_patch_grids.ndim == 2:
            vit_patch_grids = vit_patch_grids[:, None, :]
        batch_size, n_images, _ = vit_patch_grids.shape
        assert x.shape[0] == batch_size, (x.shape, vit_patch_grids.shape)

        # Non-positive grids are padding; `clamp` turns them into zero-length images
        per_image = vit_patch_grids.clamp(min=0).prod(-1)  # (batch_size, n_images)
        # Padding images must be trailing within a row, otherwise a row's real patches would not be
        # contiguous and the flat gather below would interleave them with padding. Equivalently,
        # real-ness must be non-increasing along the image axis.
        is_real = (per_image > 0).int()
        if n_images > 1:
            assert bool((is_real[:, :-1] >= is_real[:, 1:]).all()), \
                "padding images must come after all real images in a row"

        row_lens = per_image.sum(-1)  # (batch_size,)
        max_patches = x.shape[1]
        assert int(row_lens.max()) <= max_patches, \
            f"a row needs {int(row_lens.max())} patches but only {max_patches} are padded for"

        mask = torch.arange(max_patches, device=x.device)[None, :] < row_lens[:, None]
        x_packed = x[mask]

        seg_lens = per_image.reshape(-1)
        seg_lens = seg_lens[seg_lens > 0]
        cu_seqlens = torch.cat([
            torch.zeros(1, dtype=torch.int32, device=x.device),
            seg_lens.cumsum(0, dtype=torch.int32),
        ])
        # Defaults to 1 rather than 0 so an all-padding batch does not trip the kernel
        max_seqlen = int(seg_lens.max()) if seg_lens.numel() > 0 else 1
        return x_packed, cu_seqlens, max_seqlen, mask

    @staticmethod
    def prepend_per_segment(
        x_packed: torch.Tensor,
        cu_seqlens: torch.Tensor,
        token: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Insert `token` at the start of every segment, e.g. a CLS token per image.

        One prefix token per *segment* rather than per batch row: with per-image segments a single
        row-level CLS could only belong to one of the images, and the others would have none.

        :return x_out: (total_patches + n_segments, dim)
        :return cu_seqlens: boundaries updated for the inserted tokens
        :return is_patch: (total_patches + n_segments,) bool, False at the inserted positions, so
            `x_out[is_patch]` recovers the patches in their original order
        """
        seg_lens = cu_seqlens[1:] - cu_seqlens[:-1]
        n_segments = seg_lens.numel()
        total = x_packed.shape[0] + n_segments

        cu_out = torch.cat([
            torch.zeros(1, dtype=torch.int32, device=x_packed.device),
            (seg_lens + 1).cumsum(0, dtype=torch.int32),
        ])
        is_patch = torch.ones(total, dtype=torch.bool, device=x_packed.device)
        is_patch[cu_out[:-1].long()] = False

        x_out = x_packed.new_empty((total, x_packed.shape[-1]))
        x_out[~is_patch] = token.to(x_out.dtype)
        x_out[is_patch] = x_packed
        return x_out, cu_out, is_patch

    @staticmethod
    def to_padded(
        x_packed: torch.Tensor,
        mask: torch.Tensor,
        pad_value: float = 0.0,
    ) -> torch.Tensor:
        """Scatter a packed sequence back to the right-padded batch layout.

        The connector consumes the padded layout, and `token_pooling` indexes the flat patch axis of
        the *original* `images` tensor, so features have to go back exactly where they came from.
        `x_packed` must therefore hold only patches -- strip any prefix tokens first with the
        `is_patch` mask from `prepend_per_segment`.

        :param mask: the (batch_size, max_patches) mask returned by `to_packed`
        """
        assert x_packed.shape[0] == int(mask.sum()), \
            f"{x_packed.shape[0]} packed rows for {int(mask.sum())} valid positions"
        out = x_packed.new_full(tuple(mask.shape) + (x_packed.shape[-1],), pad_value)
        out[mask] = x_packed
        return out


def interpolate_position_embedding(
    pos_table: torch.Tensor,
    vit_patch_grids: torch.Tensor,
) -> torch.Tensor:
    """Bilinearly resample a square position-embedding table onto each image's own patch grid.

    Returns one embedding per patch, flat, in the order `PatchPackingUtils.to_packed` produces --
    row-major within an image, images ordered row-major over (batch row, image). So the packed
    result can simply be added to the packed patches, with no mask or scatter.

    Equivalent to `F.interpolate(mode="bilinear", align_corners=True)` applied per image (verified
    against it, including degenerate 1xN grids), but done as a single fused gather over the whole
    batch rather than one call per image -- which is what makes heterogeneous grids affordable.

    Note it is bilinear and un-antialiased, so it does **not** match the `add_pos_emb` used by the
    non-packed ViTs (bicubic + antialias) except when the grid already equals the table, where both
    are exactly the identity.

    :param pos_table: (n_pos, dim) spatial embeddings, `n_pos` a perfect square. Any prefix/CLS row
        must already be stripped -- prefix tokens get their own embedding, not an interpolated one.
    :param vit_patch_grids: (batch_size, n_images, 2) or (batch_size, 2) of (Hp, Wp); non-positive
        grids are padding and contribute nothing
    :return: (total_patches, dim)
    """
    n_pos, dim = pos_table.shape
    side = int(round(n_pos ** 0.5))
    assert side * side == n_pos, \
        f"position table of {n_pos} is not square, so it has no 2D grid to resample from"

    grids = vit_patch_grids.reshape(-1, 2).clamp(min=0)
    heights, widths = grids[:, 0], grids[:, 1]
    per_image = heights * widths
    total = int(per_image.sum())
    if total == 0:
        return pos_table.new_zeros((0, dim))

    # Index of each patch within its own image. Images with zero patches drop out here, since
    # `repeat_interleave` repeats their start offset zero times.
    starts = per_image.cumsum(0) - per_image
    local = torch.arange(total, device=pos_table.device) - starts.repeat_interleave(per_image)
    grid_h = heights.repeat_interleave(per_image)
    grid_w = widths.repeat_interleave(per_image)
    row, col = local // grid_w, local % grid_w

    # Corner-aligned map onto the table. A single-row (or single-column) image has no extent to
    # spread over, so it takes the first row (column) of the table.
    y = row.float() * (side - 1) / (grid_h - 1).clamp(min=1).float()
    x = col.float() * (side - 1) / (grid_w - 1).clamp(min=1).float()
    y0, x0 = y.floor().long(), x.floor().long()
    y1, x1 = (y0 + 1).clamp(max=side - 1), (x0 + 1).clamp(max=side - 1)
    dy, dx = (y - y0).unsqueeze(-1), (x - x0).unsqueeze(-1)

    top = pos_table[y0*side + x0] * (1 - dx) + pos_table[y0*side + x1] * dx
    bottom = pos_table[y1*side + x0] * (1 - dx) + pos_table[y1*side + x1] * dx
    return (top * (1 - dy) + bottom * dy).to(pos_table.dtype)


class ViTMultiHeadDotProductAttention(nn.Module):
    """MDPA for the image ViT"""

    def __init__(self, config: VitConfig, use_bias: bool = True,
                 input_dim=None, query_dim=None, out_dim=None, device=None):
        super().__init__()
        self.config = config
        self.use_bias = use_bias
        self.query_dim = query_dim

        self.embed_dim = config.image_emb_dim
        self.num_heads = config.image_num_heads
        self.head_dim = config.image_head_dim
        self.num_key_value_heads = config.image_num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.initializer_range = config.initializer_range

        if input_dim is None:
            input_dim = self.embed_dim

        self.wq = nn.Linear(
            query_dim or input_dim,
            self.num_heads * self.head_dim,
            bias=use_bias,
            device=device,
            )
        self.wk = nn.Linear(
            input_dim,
            self.num_key_value_heads * self.head_dim,
            bias=use_bias,
            device=device,
            )
        self.wv = nn.Linear(
            input_dim,
            self.num_key_value_heads * self.head_dim,
            bias=use_bias,
            device=device,
        )
        if out_dim == -1:
            self.wo = None
        else:
            self.wo = nn.Linear(
                self.num_heads * self.head_dim,
                out_dim or self.embed_dim,
                bias=use_bias,
                device=device,
                )
        self.attention_dropout: Optional[nn.Dropout] = None
        if config.attention_dropout > 0:
            self.attention_dropout = nn.Dropout(config.attention_dropout)
        self.residual_dropout = nn.Dropout(config.residual_dropout)
        sdpa_backend_list = []
        if config.sdpa_backend in [SdpaBackendType.all, SdpaBackendType.flash]:
            sdpa_backend_list.append(SDPBackend.FLASH_ATTENTION)
        if config.sdpa_backend in [SdpaBackendType.all, SdpaBackendType.cudnn]:
            sdpa_backend_list.append(SDPBackend.CUDNN_ATTENTION)
        if config.sdpa_backend in [SdpaBackendType.all, SdpaBackendType.efficient]:
            sdpa_backend_list.append(SDPBackend.EFFICIENT_ATTENTION)
        if config.sdpa_backend in [SdpaBackendType.all, SdpaBackendType.math]:
            sdpa_backend_list.append(SDPBackend.MATH)
        self.sdpa_backend_list = sdpa_backend_list

        self.flash_attn = None
        self.needs_fa4_pad = False
        if config.attention_type == AttentionType.flash:
            if has_flash_attn_4():
                self.flash_attn = dispatch_flash_attn_4
            elif has_flash_attn_3():
                self.flash_attn = dispatch_flash_attn_3
            elif has_flash_attn_2():
                self.flash_attn = dispatch_flash_attn
            else:
                raise ValueError(f"Flash-attn 2, 3, or 4 is required for attention type {AttentionType.flash}")

            supported_fa4_headdims = [64, 96, 128, 192, 256]
            # Triggered only when using FA4 and head_dim is not supported by FA4 tile sizes
            self.needs_fa4_pad = has_flash_attn_4() and (self.head_dim not in supported_fa4_headdims)
            if self.needs_fa4_pad:
                target_headdim = next(
                    (d for d in supported_fa4_headdims if d >= self.head_dim), None)
                if target_headdim is None:
                    raise ValueError(
                        f"head_dim {self.head_dim} exceeds the largest head dim flash-attn 4 "
                        f"supports ({supported_fa4_headdims[-1]}), so it cannot be padded up to one")
                self.fa4_pad_size = target_headdim - self.head_dim
            else:
                self.fa4_pad_size = 0

    def reset_parameters(self):
        nn.init.normal_(self.wq.weight, std=self.initializer_range)
        nn.init.normal_(self.wk.weight, std=self.initializer_range)
        nn.init.normal_(self.wv.weight, std=self.initializer_range)
        if self.wo is not None:
            nn.init.normal_(self.wo.weight, std=self.initializer_range)
        if self.use_bias:
            nn.init.constant_(self.wq.bias, 0)
            nn.init.constant_(self.wk.bias, 0)
            nn.init.constant_(self.wv.bias, 0)
            if self.wo is not None:
                nn.init.constant_(self.wo.bias, 0)

    # Indexed from the end so the same code works for the usual (batch, seq, dim) layout and for the
    # packed (total_tokens, dim) one the packed ViTs use. Identical for 3-D input.
    def _split_heads(self, hidden_states, num_heads) -> torch.Tensor:
        return hidden_states.reshape(hidden_states.shape[:-1] + (num_heads, self.head_dim))

    def _merge_heads(self, hidden_states) -> torch.Tensor:
        return hidden_states.reshape(hidden_states.shape[:-2] + (self.embed_dim,))

    def forward(self, inputs_q: torch.Tensor, inputs_kv: Optional[torch.Tensor] = None, attn_mask=None) -> torch.Tensor:

        if inputs_kv is not None:
            inputs_k = inputs_kv
            inputs_v = inputs_kv
        else:
            inputs_k = inputs_q
            inputs_v = inputs_q

        xq, xk, xv = self.wq(inputs_q), self.wk(inputs_k), self.wv(inputs_v)

        xq = self._split_heads(xq, self.num_heads)
        xk = self._split_heads(xk, self.num_key_value_heads)
        xv = self._split_heads(xv, self.num_key_value_heads)

        if self.num_heads != self.num_key_value_heads:
            # dim=-2 is the head axis for both the (batch, seq, heads, dim) and packed
            # (total_tokens, heads, dim) layouts
            xk = xk.repeat_interleave(self.num_key_value_groups, dim=-2, output_size=self.num_heads)
            xv = xv.repeat_interleave(self.num_key_value_groups, dim=-2, output_size=self.num_heads)

        og_dtype = xq.dtype

        if self.config.attention_type != AttentionType.flash and self.config.float32_attention:
            xq = xq.to(torch.float)
            xk = xk.to(torch.float)

        if self.config.attention_type == AttentionType.direct:
            assert attn_mask is None
            attn_weights = torch.einsum("...qhd,...khd->...hqk", xq / math.sqrt(xq.size(-1)), xk)
            attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(xq.dtype)
            if self.attention_dropout is not None:
                attn_weights = self.attention_dropout(attn_weights)
            attn_output = torch.einsum("...hqk,...khd->...qhd", attn_weights.to(xv.dtype), xv)

        elif self.config.attention_type == AttentionType.sdpa:
            if self.config.float32_attention:
                xv = xv.to(torch.float32)
            if inputs_kv is not None:
                with sdpa_kernel(self.sdpa_backend_list):
                    attn_output = F.scaled_dot_product_attention(
                        xq.transpose(1, 2).contiguous(),
                        xk.transpose(1, 2).contiguous(),
                        xv.transpose(1, 2).contiguous(),
                        attn_mask=attn_mask,
                        is_causal=False,
                        dropout_p=self.config.attention_dropout
                    ).transpose(1, 2)
            else:
                attn_output = F.scaled_dot_product_attention(
                    xq.transpose(1, 2).contiguous(),
                    xk.transpose(1, 2).contiguous(),
                    xv.transpose(1, 2).contiguous(),
                    attn_mask=attn_mask,
                    is_causal=False,
                    dropout_p=self.config.attention_dropout
                ).transpose(1, 2)
        else:
            if self.needs_fa4_pad:
                # Zero-pad only the last dimension (headdim): 0 on the left, pad_size on the right
                # Shape change: (batch_size, seqlen, nheads, headdim) -> (batch_size, seqlen, nheads, supported_fa4_headdim)
                xq = F.pad(xq, (0, self.fa4_pad_size))
                xk = F.pad(xk, (0, self.fa4_pad_size))
                xv = F.pad(xv, (0, self.fa4_pad_size))

            attn_output = self.flash_attn(
                xq,
                xk,
                xv,
                causal=False,
                softmax_scale=self.head_dim ** -0.5 if self.needs_fa4_pad else None,
            )

            if self.needs_fa4_pad:
                # Slice the tensor to revert to the original head_dim size
                # Shape change: (batch_size, seqlen, nheads, supported_fa4_headdim) -> (batch_size, seqlen, nheads, headdim)
                attn_output = attn_output[..., :self.head_dim]

        attn_output = attn_output.to(og_dtype)
        attn_output = self._merge_heads(attn_output)
        if self.wo is not None:
            attn_output = self.wo(attn_output)
        attn_output = self.residual_dropout(attn_output)
        return attn_output


class ViTPackedMultiHeadDotProductAttention(ViTMultiHeadDotProductAttention):
    """Self-attention over a packed sequence, with one attention segment per image.

    Subclasses rather than duplicates: the projections, the flash-attn backend selection and the
    FA4 head-dim padding are all inherited, so there is one place where those live. Only `forward`
    differs -- it takes a 2-D `(total_tokens, dim)` sequence plus varlen metadata instead of a
    padded batch.

    Packed ViTs always use flash-attn, which `VitConfig.__post_init__` enforces by requiring
    `attention_type=flash` for the packed backbone types.
    """

    def __init__(self, config: VitConfig, **kwargs):
        assert config.attention_type == AttentionType.flash, \
            "packed ViTs require attention_type=flash; VitConfig should have enforced this"
        super().__init__(config, **kwargs)

    def forward(
        self,
        x_packed: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        """
        :param x_packed: (total_tokens, dim)
        :param cu_seqlens: (n_segments + 1,) int32 segment boundaries from `PatchPackingUtils`
        :param max_seqlen: longest segment
        """
        assert x_packed.ndim == 2, f"expected a packed 2-D sequence, got {tuple(x_packed.shape)}"
        # The dispatchers only take their varlen path when cu_seqlens *and* max_seqlen are both
        # given; passing just one silently falls back to dense attention over the whole sequence,
        # which would let every image attend to every other.
        assert cu_seqlens is not None and max_seqlen is not None, \
            "varlen attention needs both cu_seqlens and max_seqlen"

        xq, xk, xv = self.wq(x_packed), self.wk(x_packed), self.wv(x_packed)
        xq = self._split_heads(xq, self.num_heads)
        xk = self._split_heads(xk, self.num_key_value_heads)
        xv = self._split_heads(xv, self.num_key_value_heads)
        if self.num_heads != self.num_key_value_heads:
            xk = xk.repeat_interleave(self.num_key_value_groups, dim=-2, output_size=self.num_heads)
            xv = xv.repeat_interleave(self.num_key_value_groups, dim=-2, output_size=self.num_heads)

        og_dtype = xq.dtype
        if self.needs_fa4_pad:
            xq = F.pad(xq, (0, self.fa4_pad_size))
            xk = F.pad(xk, (0, self.fa4_pad_size))
            xv = F.pad(xv, (0, self.fa4_pad_size))

        attn_output = self.flash_attn(
            xq,
            xk,
            xv,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            causal=False,
            # Padding the head dim changes what the kernel would infer, so pin the true scale
            softmax_scale=self.head_dim ** -0.5 if self.needs_fa4_pad else None,
        )

        if self.needs_fa4_pad:
            attn_output = attn_output[..., :self.head_dim]

        attn_output = attn_output.to(og_dtype)
        attn_output = self._merge_heads(attn_output)
        if self.wo is not None:
            attn_output = self.wo(attn_output)
        return self.residual_dropout(attn_output)


class ViTMLP(nn.Module):

    def __init__(self, config: VitConfig, device=None):
        super().__init__()
        self.config = config

        self.w1 = nn.Linear(
            config.image_emb_dim,
            config.image_mlp_dim,
            bias=True,
            device=device,
        )
        # Activation function.
        self.act = get_activation(config.image_mlp_activations)
        self.w2 = nn.Linear(
            config.image_mlp_dim,
            config.image_emb_dim,
            bias=True,
            device=device,
        )

    def reset_parameters(self):
        v_cfg = self.config
        nn.init.normal_(self.w1.weight, std=math.sqrt(1 / v_cfg.image_emb_dim))
        nn.init.normal_(self.w2.weight, std=math.sqrt(1 / v_cfg.image_mlp_dim))
        nn.init.zeros_(self.w1.bias)
        nn.init.zeros_(self.w2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.w1(x)
        x = self.act(x)
        x = self.w2(x)
        return x


class BlockCollection(nn.Module):

    def __init__(self, config: VitConfig, device=None):
        super().__init__()
        self.config = config
        self._activation_checkpoint_fn: Optional[Callable] = None
        self.resblocks = nn.ModuleList([
            ResidualAttentionBlock(config, device) for _ in range(config.image_num_layers)
        ])

    def reset_parameters(self):
        for r in self.resblocks:
            r.reset_parameters()

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        hidden_states = []
        for r in self.resblocks:
            if self._activation_checkpoint_fn:
                x = self._activation_checkpoint_fn(r, x)
            else:
                x = r(x)
            hidden_states.append(x)
        return hidden_states


class DinoBlockCollection(nn.Module):

    def __init__(self, config: VitConfig):
        super().__init__()
        self.config = config
        self._activation_checkpoint_fn: Callable = vit_activation_checkpoint_function(self.config)

        self.resblocks = nn.ModuleList([
            DinoResidualAttentionBlock(config) for _ in range(config.image_num_layers)
        ])

    def reset_parameters(self):
        for r in self.resblocks:
            r.reset_parameters()

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        hidden_states = []
        for r in self.resblocks:
            if self._activation_checkpoint_fn is not None:
                x = self._activation_checkpoint_fn(r, x)
            else:
                x = r(x)
            hidden_states.append(x)
        return hidden_states


class ResidualAttentionBlock(nn.Module):

    def __init__(self, config: VitConfig, device=None):
        super().__init__()
        self.config = config
        self.attention = ViTMultiHeadDotProductAttention(config)
        self.feed_forward = ViTMLP(config)
        self.attention_norm = nn.LayerNorm(
            config.image_emb_dim,
            eps=config.image_norm_eps,
            device=device,
        )
        self.ffn_norm = nn.LayerNorm(
            config.image_emb_dim,
            eps=config.image_norm_eps,
            device=device,
        )

    def reset_parameters(self):
        self.attention.reset_parameters()
        self.feed_forward.reset_parameters()
        self.attention_norm.reset_parameters()
        self.ffn_norm.reset_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        x = x + self.feed_forward(self.ffn_norm(x))
        return x


class DinoResidualAttentionBlock(nn.Module):

    def __init__(self, config: VitConfig, device=None):
        super().__init__()
        self.config = config
        self.attention = ViTMultiHeadDotProductAttention(config)
        self.feed_forward = ViTMLP(config)
        self.attention_norm = nn.LayerNorm(
            config.image_emb_dim,
            eps=config.image_norm_eps,
            device=device,
        )
        self.ffn_norm = nn.LayerNorm(
            config.image_emb_dim,
            eps=config.image_norm_eps,
            device=device,
        )
        self.lambda1 = nn.Parameter(
            torch.ones(config.image_emb_dim, device=device),
        )
        self.lambda2 = nn.Parameter(
            torch.ones(config.image_emb_dim, device=device),
        )

    def reset_parameters(self):
        self.attention.reset_parameters()
        self.feed_forward.reset_parameters()
        self.attention_norm.reset_parameters()
        self.ffn_norm.reset_parameters()
        nn.init.ones_(self.lambda1)
        nn.init.ones_(self.lambda2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x)) * self.lambda1
        x = x + self.feed_forward(self.ffn_norm(x)) * self.lambda2
        return x


def load_pretrained_vit_weights(vit: nn.Module) -> None:
    """Load `vit.config.init_path` into `vit`, or fall back to random init.

    Shared by every ViT variant. Keys must match module paths exactly -- there is no remapping --
    which is why the packed ViTs keep the separate `wq`/`wk`/`wv` projections the checkpoints on
    disk are written with, and so load the same files as the non-packed ones.
    """
    config = vit.config
    if not config.init_path:
        vit.reset_parameters()
        return

    t0 = time.perf_counter()
    log.info(f"Loading ViT parameters from {config.init_path}")
    is_sharded = hasattr(vit.transformer.resblocks[0], "unshard")

    if config.init_path.startswith("model:"):
        path = config.init_path[len("model:"):].rstrip("/") + "/model_and_optim"
        import torch.distributed.checkpoint as dist_cp
        from olmo.train.remote_filesystem import RemoteFileSystemReader
        assert is_sharded
        sd_options = dist_cp_sd.StateDictOptions(
            full_state_dict=False, cpu_offload=False, strict=False)
        state_dict = dist_cp_sd.get_model_state_dict(vit, options=sd_options)
        state_dict = {f"model.vision_backbone.image_vit.{k}": v for k, v in state_dict.items()}
        dist_cp.load(
            state_dict,
            checkpoint_id=path,
            storage_reader=RemoteFileSystemReader(path),
        )
        state_dict = {
            k[len("model.vision_backbone.image_vit."):]: v for k, v in state_dict.items()}
        dist_cp_sd.set_model_state_dict(
            model=vit,
            model_state_dict=state_dict,
            options=dist_cp_sd.StateDictOptions(strict=False)
        )
        log.info(f"Done in {time.perf_counter()-t0:0.1} seconds")
        return

    if not is_sharded or get_global_rank() == 0:
        parent, name = config.init_path.rsplit("/", 1)
        state_dict_path = resource_path(parent, name, cache_dir=os.environ.get("MOLMO_CACHE_DIR"))
        assert state_dict_path.is_file(), f"Model file {str(state_dict_path)} not found"
        state_dict = torch.load(state_dict_path, map_location="cpu")
    else:
        state_dict = {}

    if is_sharded:
        key_errors = dist_cp_sd.set_model_state_dict(
            model=vit,
            model_state_dict=state_dict,
            options=dist_cp_sd.StateDictOptions(
                full_state_dict=True, broadcast_from_rank0=True, strict=False)
        )
    else:
        key_errors = vit.load_state_dict(state_dict, strict=False)

    assert len(key_errors.missing_keys) == 0
    # Unexpected keys are okay since we might have loaded fewer layers then in the checkpoint,
    # But sanity check them just in case
    for key in key_errors.unexpected_keys:
        assert key.startswith("transformer.resblocks.")
    log.info(f"Done in {time.perf_counter()-t0:0.1} seconds")


class PackedResidualAttentionBlock(nn.Module):
    """Pre-norm block over a packed sequence, threading the varlen metadata to attention.

    Covers both the plain and the DINO-style layer-scaled variant: `layer_scale` registers the
    `lambda1`/`lambda2` parameters DINO checkpoints carry and leaves them absent otherwise, so the
    state dict matches either backbone without needing two classes.
    """

    def __init__(self, config: VitConfig, device=None, layer_scale: bool = False):
        super().__init__()
        self.config = config
        # `device` is threaded into the submodules here, unlike the non-packed blocks
        self.attention = ViTPackedMultiHeadDotProductAttention(config, device=device)
        self.feed_forward = ViTMLP(config, device=device)
        self.attention_norm = nn.LayerNorm(
            config.image_emb_dim, eps=config.image_norm_eps, device=device)
        self.ffn_norm = nn.LayerNorm(
            config.image_emb_dim, eps=config.image_norm_eps, device=device)
        if layer_scale:
            self.lambda1 = nn.Parameter(torch.ones(config.image_emb_dim, device=device))
            self.lambda2 = nn.Parameter(torch.ones(config.image_emb_dim, device=device))
        else:
            self.lambda1 = None
            self.lambda2 = None

    def reset_parameters(self):
        self.attention.reset_parameters()
        self.feed_forward.reset_parameters()
        self.attention_norm.reset_parameters()
        self.ffn_norm.reset_parameters()
        if self.lambda1 is not None:
            nn.init.ones_(self.lambda1)
            nn.init.ones_(self.lambda2)

    def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int) -> torch.Tensor:
        attended = self.attention(self.attention_norm(x), cu_seqlens, max_seqlen)
        x = x + (attended if self.lambda1 is None else attended * self.lambda1)
        fed = self.feed_forward(self.ffn_norm(x))
        return x + (fed if self.lambda2 is None else fed * self.lambda2)


def _fsdp_block_groups(blocks, per_group: int):
    """Split transformer blocks into the units `fully_shard` is applied to."""
    blocks = list(blocks)
    if per_group <= 0:
        return [blocks] if blocks else []
    if per_group == 1:
        return blocks
    return [blocks[i:i + per_group] for i in range(0, len(blocks), per_group)]


class PackedBlockCollection(nn.Module):
    """`BlockCollection` for packed sequences; also returns every layer's hidden state."""

    def __init__(self, config: VitConfig, device=None, layer_scale: bool = False):
        super().__init__()
        self.config = config
        self._activation_checkpoint_fn: Optional[Callable] = None
        self.resblocks = nn.ModuleList([
            PackedResidualAttentionBlock(config, device, layer_scale=layer_scale)
            for _ in range(config.image_num_layers)
        ])

    def reset_parameters(self):
        for r in self.resblocks:
            r.reset_parameters()

    def forward(
        self, x: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int
    ) -> List[torch.Tensor]:
        hidden_states = []
        for r in self.resblocks:
            if self._activation_checkpoint_fn:
                x = self._activation_checkpoint_fn(r, x, cu_seqlens, max_seqlen)
            else:
                x = r(x, cu_seqlens, max_seqlen)
            hidden_states.append(x)
        return hidden_states


class VisionTransformer(nn.Module):

    def __init__(self, config: VitConfig, device=None):
        super().__init__()
        self.config = config
        # class embeddings and positional embeddings
        self.scale = config.image_emb_dim ** -0.5
        self.class_embedding = nn.Parameter(
            torch.zeros(config.image_emb_dim, device=device),
        )
        self.num_prefix_tokens: int = 1
        self.positional_embedding = nn.Parameter(
            torch.zeros(config.image_num_pos, config.image_emb_dim, device=device),
        )

        image_patch_size = config.image_patch_size
        self.patch_embedding = nn.Linear(
            image_patch_size * image_patch_size * 3,
            config.image_emb_dim,
            bias=False,
            device=device,
            )

        self.pre_ln = nn.LayerNorm(
            config.image_emb_dim,
            eps=config.image_norm_eps,
            device=device,
        )

        self.transformer = BlockCollection(config)

    def reset_with_pretrained_weights(self):
        load_pretrained_vit_weights(self)

    def reset_parameters(self):
        nn.init.normal_(self.class_embedding, std=self.scale)
        nn.init.normal_(self.positional_embedding, std=self.scale)
        nn.init.normal_(self.patch_embedding.weight, std=0.02)
        self.pre_ln.reset_parameters()
        self.transformer.reset_parameters()

    def apply_fsdp2(self, *args, **kwargs):
        for group in _fsdp_block_groups(self.transformer.resblocks,
                                        self.config.fsdp_blocks_per_group):
            fully_shard(group, *args, **kwargs)
        fully_shard(self, *args, **kwargs)

    def apply_activation_checkpointing(self):
        fn = vit_activation_checkpoint_function(self.config)
        if self.config.activation_checkpointing:
            self.transformer.resblocks = nn.ModuleList([
                checkpoint_wrapper(x, checkpoint_fn=fn) for x in self.transformer.resblocks])

    def add_pos_emb(self, x: torch.Tensor, patch_num: int) -> torch.Tensor:
        cls_emb = self.positional_embedding[0:1]
        pos_emb = self.positional_embedding[1:]

        pos_emb = pos_emb.reshape(
            (int(math.sqrt(pos_emb.shape[0])), int(math.sqrt(pos_emb.shape[0])), pos_emb.shape[1])
        )

        (patch_num_0, patch_num_1) = patch_num

        if pos_emb.shape[0] != patch_num_0 or pos_emb.shape[1] != patch_num_1:
            # Dervied from https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py
            # antialias: default True in jax.image.resize
            pos_emb = pos_emb.unsqueeze(0).permute(0, 3, 1, 2)
            pos_emb = F.interpolate(
                pos_emb, size=(patch_num_0, patch_num_1), mode="bicubic", align_corners=False, antialias=True,
            )
            pos_emb = pos_emb.permute(0, 2, 3, 1).squeeze(0)

        pos_emb = pos_emb.reshape(-1, pos_emb.shape[-1])
        x = x + torch.cat([cls_emb[None, :, :], pos_emb[None, :, :]], dim=1).to(x.dtype)
        return x

    def forward(self, x: torch.Tensor, patch_num: int = None, patch_bias: torch.Tensor = None) -> List[torch.Tensor]:
        """
        : param x: (batch_size, num_patch, n_pixels)
        : param patch_bias: (batch_size, num_patch, emb_dim) added to the patch embeddings before
            positional embeddings and the first block, so an extra input channel (e.g. a query
            marker plane) is seen by the encoder itself. None -> byte-identical to before.
        """
        if patch_num is None:
            patch_num = self.config.image_num_patch
        B, N, D = x.shape

        x = self.patch_embedding(x)
        if patch_bias is not None:
            x = x + patch_bias.to(x.dtype)

        # class embeddings and positional embeddings
        x = torch.cat([_expand_token(self.class_embedding, x.shape[0]).to(x.dtype), x], dim=1)
        x = self.add_pos_emb(x, patch_num)

        x = self.pre_ln(x)

        hidden_states = self.transformer(x)
        return hidden_states


class SiglipVisionTransformer(nn.Module):

    def __init__(self, config: VitConfig, device=None):
        super().__init__()
        self.config = config
        # positional embeddings
        self.scale = config.image_emb_dim ** -0.5
        self.num_prefix_tokens: int = 0 # no class embeddings
        self.positional_embedding = nn.Parameter(
            torch.zeros(config.image_num_pos, config.image_emb_dim, device=device),
        )

        image_patch_size = config.image_patch_size
        self.patch_embedding = nn.Linear(
            image_patch_size * image_patch_size * 3,
            config.image_emb_dim,
            bias=True,
            device=device,
        )

        self.transformer = BlockCollection(config, device)

    def apply_activation_checkpointing(self):
        fn = vit_activation_checkpoint_function(self.config)
        if self.config.activation_checkpointing:
            self.transformer.resblocks = nn.ModuleList([
                checkpoint_wrapper(x, checkpoint_fn=fn) for x in self.transformer.resblocks])

    def reset_with_pretrained_weights(self):
        load_pretrained_vit_weights(self)

    def reset_parameters(self):
        nn.init.normal_(self.positional_embedding, std=self.scale)
        nn.init.normal_(self.patch_embedding.weight, std=0.02)
        nn.init.zeros_(self.patch_embedding.bias)
        self.transformer.reset_parameters()

    def apply_fsdp2(self, *args, **kwargs):
        for group in _fsdp_block_groups(self.transformer.resblocks,
                                        self.config.fsdp_blocks_per_group):
            fully_shard(group, *args, **kwargs)
        fully_shard(self, *args, **kwargs)

    def add_pos_emb(self, x: torch.Tensor, patch_num: int) -> torch.Tensor:
        pos_emb = self.positional_embedding

        pos_emb = pos_emb.reshape(
            (int(math.sqrt(pos_emb.shape[0])), int(math.sqrt(pos_emb.shape[0])), pos_emb.shape[1])
        )

        (patch_num_0, patch_num_1) = patch_num

        if pos_emb.shape[0] != patch_num_0 or pos_emb.shape[1] != patch_num_1:
            # Dervied from https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py
            # antialias: default True in jax.image.resize
            pos_emb = pos_emb.unsqueeze(0).permute(0, 3, 1, 2)
            pos_emb = F.interpolate(
                pos_emb, size=(patch_num_0, patch_num_1), mode="bicubic", align_corners=False, antialias=True,
            )
            pos_emb = pos_emb.permute(0, 2, 3, 1).squeeze(0)

        pos_emb = pos_emb.reshape(-1, pos_emb.shape[-1])
        x = x + pos_emb[None, :, :].to(x.dtype)
        return x

    def forward(self, x: torch.Tensor, patch_num: int = None, patch_bias: torch.Tensor = None) -> List[torch.Tensor]:
        """
        : param x: (batch_size, num_patch, n_pixels)
        : param patch_bias: (batch_size, num_patch, emb_dim) added to the patch embeddings before
            positional embeddings and the first block, so an extra input channel (e.g. a query
            marker plane) is seen by the encoder itself. None -> byte-identical to before.
        """
        if patch_num is None:
            patch_num = self.config.image_num_patch
        B, N, D = x.shape

        x = self.patch_embedding(x)
        if patch_bias is not None:
            x = x + patch_bias.to(x.dtype)

        # class embeddings and positional embeddings
        x = self.add_pos_emb(x, patch_num)

        hidden_states = self.transformer(x)
        return hidden_states


class DinoVisionTransformer(nn.Module):

    def __init__(self, config: VitConfig, device=None):
        super().__init__()
        self.config = config
        # class embeddings and positional embeddings
        self.scale = config.image_emb_dim ** -0.5
        self.class_embedding = nn.Parameter(
            torch.zeros(config.image_emb_dim, device=device),
        )
        self.num_prefix_tokens: int = 1
        self.positional_embedding = nn.Parameter(
            torch.zeros(config.image_num_pos, config.image_emb_dim, device=device),
        )

        image_patch_size = config.image_patch_size
        self.patch_embedding = nn.Linear(
            image_patch_size * image_patch_size * 3,
            config.image_emb_dim,
            bias=True,
            device=device,
        )

        self.transformer = DinoBlockCollection(config)

    def apply_activation_checkpointing(self):
        fn = vit_activation_checkpoint_function(self.config)
        if self.config.activation_checkpointing:
            self.transformer.resblocks = nn.ModuleList([
                checkpoint_wrapper(x, checkpoint_fn=fn) for x in self.transformer.resblocks])

    def reset_with_pretrained_weights(self):
        load_pretrained_vit_weights(self)

    def reset_parameters(self):
        nn.init.normal_(self.class_embedding, std=self.scale)
        nn.init.normal_(self.positional_embedding, std=self.scale)
        nn.init.normal_(self.patch_embedding.weight, std=0.02)
        self.transformer.reset_parameters()

    def apply_fsdp2(self, *args, **kwargs):
        for group in _fsdp_block_groups(self.transformer.resblocks,
                                        self.config.fsdp_blocks_per_group):
            fully_shard(group, *args, **kwargs)
        fully_shard(self, *args, **kwargs)

    def add_pos_emb(self, x: torch.Tensor, patch_num: int) -> torch.Tensor:
        cls_emb = self.positional_embedding[0:1]
        pos_emb = self.positional_embedding[1:]

        pos_emb = pos_emb.reshape(
            (int(math.sqrt(pos_emb.shape[0])), int(math.sqrt(pos_emb.shape[0])), pos_emb.shape[1])
        )

        (patch_num_0, patch_num_1) = patch_num

        if pos_emb.shape[0] != patch_num_0 or pos_emb.shape[1] != patch_num_1:
            # Dervied from https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py
            # antialias: default True in jax.image.resize
            pos_emb = pos_emb.unsqueeze(0).permute(0, 3, 1, 2)
            pos_emb = F.interpolate(
                pos_emb, size=(patch_num_0, patch_num_1), mode="bicubic", align_corners=False, antialias=True,
            )
            pos_emb = pos_emb.permute(0, 2, 3, 1).squeeze(0)

        pos_emb = pos_emb.reshape(-1, pos_emb.shape[-1])
        x = x + torch.cat([cls_emb[None, :, :], pos_emb[None, :, :]], dim=1).to(x.dtype)
        return x

    def forward(self, x: torch.Tensor, patch_num: int = None, patch_bias: torch.Tensor = None) -> List[torch.Tensor]:
        """
        : param x: (batch_size, num_patch, n_pixels)
        : param patch_bias: (batch_size, num_patch, emb_dim) added to the patch embeddings before
            positional embeddings and the first block, so an extra input channel (e.g. a query
            marker plane) is seen by the encoder itself. None -> byte-identical to before.
        """
        if patch_num is None:
            patch_num = self.config.image_num_patch
        B, N, D = x.shape

        x = self.patch_embedding(x)
        if patch_bias is not None:
            x = x + patch_bias.to(x.dtype)

        # class embeddings and positional embeddings
        x = torch.cat([_expand_token(self.class_embedding, x.shape[0]).to(x.dtype), x], dim=1)
        x = self.add_pos_emb(x, patch_num)

        hidden_states = self.transformer(x)
        return hidden_states


class PackedVisionTransformer(nn.Module):
    """ViT for the `dynamic` crop mode, where every image has its own patch grid.

    Differs from the non-packed transformers in three ways:

    1. The position-embedding table is resampled **per image** onto that image's grid, instead of
       once per batch onto a single global grid.
    2. Patches are packed into one flat sequence and attention runs varlen, so a batch of differing
       grids costs no padding compute and padding cannot leak into attention. Each image is its own
       segment (see `PatchPackingUtils`).
    3. Layers are selected inside `forward`, because un-padding is per-layer and un-padding all of
       them to keep two would be wasted work.

    One class covers all three backbone families, since they differ only in whether they carry a
    class token, whether the patch embedding has a bias, whether there is a `pre_ln`, and whether
    the blocks are layer-scaled. Parameter names match the non-packed classes, so the packed ViT
    loads the same pretrained checkpoints.
    """

    def __init__(self, config: VitConfig, device=None):
        super().__init__()
        self.config = config
        family = config.packed_family
        self.num_prefix_tokens: int = 1 if family in (
            VisionBackboneType.openai, VisionBackboneType.dino) else 0
        self.scale = config.image_emb_dim ** -0.5

        if self.num_prefix_tokens:
            self.class_embedding = nn.Parameter(
                torch.zeros(config.image_emb_dim, device=device))
        self.positional_embedding = nn.Parameter(
            torch.zeros(config.image_num_pos, config.image_emb_dim, device=device))
        self.patch_embedding = nn.Linear(
            config.image_patch_size * config.image_patch_size * 3,
            config.image_emb_dim,
            bias=family != VisionBackboneType.openai,
            device=device,
        )
        self.pre_ln = nn.LayerNorm(
            config.image_emb_dim, eps=config.image_norm_eps, device=device,
        ) if family == VisionBackboneType.openai else None
        self.transformer = PackedBlockCollection(
            config, device, layer_scale=family == VisionBackboneType.dino)

    def reset_parameters(self):
        if self.num_prefix_tokens:
            nn.init.normal_(self.class_embedding, std=self.scale)
        nn.init.normal_(self.positional_embedding, std=self.scale)
        nn.init.normal_(self.patch_embedding.weight, std=0.02)
        if self.patch_embedding.bias is not None:
            nn.init.zeros_(self.patch_embedding.bias)
        if self.pre_ln is not None:
            self.pre_ln.reset_parameters()
        self.transformer.reset_parameters()

    def reset_with_pretrained_weights(self):
        load_pretrained_vit_weights(self)

    def apply_activation_checkpointing(self):
        if self.config.activation_checkpointing:
            fn = vit_activation_checkpoint_function(self.config)
            self.transformer.resblocks = nn.ModuleList([
                checkpoint_wrapper(x, checkpoint_fn=fn) for x in self.transformer.resblocks])

    def apply_fsdp2(self, *args, **kwargs):
        for group in _fsdp_block_groups(self.transformer.resblocks,
                                        self.config.fsdp_blocks_per_group):
            fully_shard(group, *args, **kwargs)
        fully_shard(self, *args, **kwargs)

    def spatial_position_embedding(self) -> torch.Tensor:
        """The position table with any prefix-token row removed, ready to resample."""
        return self.positional_embedding[self.num_prefix_tokens:]

    def forward(
        self,
        x: torch.Tensor,
        vit_patch_grids: torch.Tensor,
        vit_layers: List[int],
    ) -> List[torch.Tensor]:
        """
        :param x: (batch_size, max_patches, n_pixels) right-padded patches
        :param vit_patch_grids: (batch_size, n_images, 2) of (Hp, Wp), padding images non-positive
        :param vit_layers: which layers to return; un-padding is per-layer so this is not optional
        :return: one (batch_size, max_patches, dim) tensor per requested layer, in that order.
            Prefix tokens are already stripped, so the result lines up with the input patches and
            `token_pooling` can index it directly.
        """
        assert vit_layers, \
            "vit_layers must be given: the packed ViT only un-pads the layers that are asked for"
        batch_size, max_patches, _ = x.shape

        x = self.patch_embedding(x)
        x_packed, cu_seqlens, max_seqlen, mask = PatchPackingUtils.to_packed(x, vit_patch_grids)
        # Interpolating in packed space means a plain add: no scatter, and no work on padding
        x_packed = x_packed + interpolate_position_embedding(
            self.spatial_position_embedding(), vit_patch_grids).to(x_packed.dtype)

        is_patch = None
        if self.num_prefix_tokens:
            # One class token per image, not per batch row: with per-image segments a single
            # row-level token would belong to only one of the images
            cls_token = self.class_embedding + self.positional_embedding[0]
            x_packed, cu_seqlens, is_patch = PatchPackingUtils.prepend_per_segment(
                x_packed, cu_seqlens, cls_token)
            max_seqlen += 1
        if self.pre_ln is not None:
            x_packed = self.pre_ln(x_packed)

        hidden_states = self.transformer(x_packed, cu_seqlens, max_seqlen)

        out = []
        for layer in vit_layers:
            features = hidden_states[layer]
            if is_patch is not None:
                features = features[is_patch]
            out.append(PatchPackingUtils.to_padded(features, mask))
        return out
