import dataclasses
import logging
import math
from dataclasses import field
from functools import cached_property
from typing import (
    Optional,
    Sequence,
    Tuple,
    Iterable,
    Iterator,
    List,
    Dict,
    Union, Any, ClassVar,
)

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.fsdp import fully_shard
from torch.nn import init

from olmo.models.molmo3.molmo3_grounding_formatter import PointLabel, GROUNDING_TOKENS as _GROUNDING_TOKENS
from olmo.models.molmo3.molmo3_preprocessor import Molmo3PreprocessorConfig
from olmo import tokenizer
from olmo.config import D, REGISTRY, StrEnum
from olmo.data.data_formatter import DataFormatter
from olmo.data.dynamic_packer import EXAMPLE_SUBSEGMENT_INCREMENT, pack
from olmo.models.model import (
    OLMoOutput,
    OLMoGenerateOutput,
    ModelBase,
)
from olmo.models.model_config import BaseModelConfig
from olmo.models.molmo3.modules import FlatRotaryEmbedding, PadWithLearnedVector, \
    AddPositionId, NDSinusoidalLinearPositionalEmbedding, PadWithLearnedValue, MLP, MlpMerge
from olmo.models.molmo3.connector import ConnectorConfig
from olmo.models.molmo3.molmo3_mask_modules import (
    MaskAffinity, SubpatchConv, diffuse_mask)
from olmo.nn.segmention_loss import SegmentationLossConfig
from olmo.nn.beam_search import BeamSearch, Constraint, FinalSequenceScorer, Sampler
from olmo.nn.cross_entropy_loss import CrossEntropyLossConfig
from olmo.nn.image_vit import VisionTransformer, VitConfig
from olmo.nn.llm import LlmConfig, Llm, RMSLayerNorm, AttentionType
from olmo.preprocessing.multimodal_collator import MMCollator
from olmo.tokenizer import get_special_token_ids, build_tokenizer, EXTRA_TOKENS, numeric_token_ids
from olmo.torch_util import BufferCache, get_default_device, build_dense, build_block_mask

log = logging.getLogger(__name__)


SMALL_VALUE = -1000000


@dataclasses.dataclass
class MolmoPointOutput(OLMoOutput):
    image_data_cache: Optional = None
    """Used by MolmoPoint models for extra data that needs to be cached for inference"""

    previous_patch_id: Optional[torch.LongTensor] = None
    """Used by MolmoPoint models for tracking the last patch id used"""


class RotaryType(StrEnum):
    none = "none"
    one_d = "one_d"
    one_d_last_two = "one_d_last_two"
    twh = "twh"
    t_wh_ordered = "t_wh_ordered"

    @classmethod
    def uses_3d_pos_ids(cls):
        return cls in [RotaryType.t_wh_ordered, RotaryType.twh]


@dataclasses.dataclass
class MolmoPointDev2Output(OLMoOutput):
    image_data_cache: Optional = None
    """Used by MolmoPoint models for extra data that needs to be cached for inference"""

    segmentation_scores_mask: Optional[torch.Tensor] = None
    segmentation_scores: Optional[torch.Tensor] = None
    patch_logits: Optional[torch.Tensor] = None
    point_scores: Optional[torch.Tensor] = None
    point_subpatch_logits: Optional[torch.Tensor] = None
    point_loc_logits: Optional[torch.Tensor] = None

    previous_patch_id: Optional[torch.LongTensor] = None
    """Used by MolmoPoint models for tracking the last patch id used"""


@dataclasses.dataclass
class MolmoPointDevGenerateOutput(OLMoGenerateOutput):
    token_target_ids: Optional[torch.LongTensor] = None
    internal: Optional[Dict] = None
    segmentation_scores: Optional[torch.Tensor] = None
    point_target_ids: Optional[torch.Tensor] = None
    first_no_point_probs: Optional[List[Optional[float]]] = None
    """Per batch element, P(stop) at the first patch token that could have ended the list, under
    whichever rule `keep_pointing_bias` selects. None if no such token was generated."""

    segmentation_anchors: Optional[List] = None
    """Patch id each predicted mask was anchored to, parallel to `segmentation_scores`.

    A seg anchor is a <|POINT_PATCH|> with no following <|POINT_LOC|>, so it never reaches
    `token_target_ids`. It is the only signal for which image a mask belongs to when several are
    in the message, so it is recorded separately."""


@dataclasses.dataclass
class ImageCache:
    """Extra stuff we need to cache when doing autoregressive generation"""

    patch_k: torch.FloatTensor
    """K values of the image tokens"""

    patch_k_mask: torch.BoolTensor
    """Mask over image tokens that can be selected"""

    subpatch_k: torch.FloatTensor
    """K values of the ViT patches before pooling"""

    loc_k: torch.FloatTensor
    """K vectors for patch locations"""

    token_pooling: torch.LongTensor
    """token pooling array mapping image_patch_id -> ViT patches pooled for that patch"""

    vit_features: torch.FloatTensor
    """Features before pooling, used for building input embeddings"""

    diffusion_weights: Optional[torch.Tensor] = None
    """Affinity edge weights per full-resolution location; query-independent, so computed once"""

    image_pos_ids: Optional[torch.LongTensor] = None
    """Position ids of the image tokens if need for rotary embeddings"""

    image_features0: Optional[torch.FloatTensor] = None
    """"Image features, might be needed to embed new patch prediction tokens"""

    image_token_offset: Optional[torch.LongTensor] = None
    """Cached for indexing uses"""


def point_row_weights(row_weights: torch.Tensor, token_weights: torch.Tensor) -> torch.Tensor:
    """Loss weight of each point-label row from its weight column (col 3) and its token's weight.

    A negative row weight is absolute (`segmentation_stop_unweighted`), but still zero on tokens without loss.
    """
    return torch.where(row_weights < 0, -row_weights * (token_weights != 0), token_weights * row_weights)


def _sparse_to_dense_matmul(sparse_q, dense_k, mask):
    q = build_dense(mask, sparse_q)
    if len(dense_k.shape) == 3:
        tok_scores = torch.einsum("bqd,bkd->bqk", q, dense_k)
    elif len(dense_k.shape) == 4:
        tok_scores = torch.einsum("bqd,bkld->bqkl", q, dense_k)
    elif len(dense_k.shape) == 5:
        tok_scores = torch.einsum("bqd,bklzd->bqklz", q, dense_k)
    else:
        raise NotImplementedError()
    tok_scores = tok_scores / math.sqrt(dense_k.shape[-1])
    return tok_scores.flatten(0, 1)[mask.view(-1)]


def _grouped_mm(sparse_q, dense_k, offsets):
    k_dims = dense_k.shape[1:-1]
    if sparse_q.shape[0] == 0:
        # `grouped_mm` doesn't like shape 0 inputs so special case it here
        # We use `sum` so there is still a gradient path for autograd to track
        return (sparse_q.sum(-1) + dense_k.flatten(1).sum(-1)).reshape([0] + list(k_dims))

    k = dense_k.reshape(dense_k.shape[0], -1, dense_k.shape[-1])
    r = k.shape[1] % 16
    if r:
        # Currently requires a multiple of 16
        k = F.pad(k, [0, 0, 0, 16-r, 0, 0], mode="constant")
    k = torch.permute(k, (0, 2, 1))
    out = torch.nn.functional.grouped_mm(sparse_q, k, offs=offsets)
    if r:
        out = out[:, :-(16-r)]
    out = torch.reshape(out, sparse_q.shape[:1] + k_dims)
    return out / math.sqrt(dense_k.shape[-1])


@dataclasses.dataclass
class MolmoPointDevPackFn:
    """Function to use when packing MolmoPoint examples"""

    def __call__(self, *examples):
        point_labels, segmentation_labels, patch_regions = [], [], []
        for ex in examples:
            point_labels.append(ex.pop("point_labels", None))
            segmentation_labels.append(ex.pop("segmentation_labels", None))
            patch_regions.append(ex.pop("patch_regions", None))

        out = pack(*examples)

        if "token_pooling" not in out:
            assert all(x is None for x in point_labels+patch_regions+segmentation_labels)
            return out

        # Update so the regions include the vision tokens of other images packed into this sequence
        packed_segmentation_labels = []
        packed_regions = []
        n_patches, n_subpatches = out["token_pooling"].shape
        offset = 0
        for ix in range(len(point_labels)):
            ex_labels = segmentation_labels[ix]
            if ex_labels is not None:
                l_pad = offset
                r_pad = n_patches - ex_labels.shape[1] - offset
                pad_subpatch = n_subpatches - ex_labels.shape[2]
                ex_labels = np.pad(ex_labels, [[0, 0], [l_pad, r_pad], [0, pad_subpatch], [0, 0]],
                                   constant_values=-1)
                packed_segmentation_labels.append(ex_labels)
            ex_regions = patch_regions[ix]
            if ex_regions is not None:
                l_pad = offset
                r_pad = n_patches - ex_regions.shape[1] - offset
                ex_regions = np.pad(ex_regions, [[0, 0], [l_pad, r_pad]], constant_values=-1)
                packed_regions.append(ex_regions)
            offset += examples[ix]["token_pooling"].shape[0]
        if packed_segmentation_labels:
            out["segmentation_labels"] = np.concatenate(packed_segmentation_labels, axis=0)
        if packed_regions:
            out["patch_regions"] = np.concatenate(packed_regions, axis=0)

        # Update so the offest account for the other images
        packed_labels = []
        offset = 0
        for ex_labels, ex in zip(point_labels, examples):
            if ex_labels is not None:
                # col 0 (patch id) and col 4 (rotate_by) both index this example's image tokens
                for col in [0, 4]:
                    ex_labels[:, col] = np.where(
                        ex_labels[:, col] >= 0, ex_labels[:, col] + offset, ex_labels[:, col])
            else:
                ex_labels = np.zeros([0, 6], dtype=np.int64)
            if "token_pooling" in ex:
                n_image_tokens = np.any(ex["token_pooling"] >= 0, -1).sum()
                offset += n_image_tokens
            packed_labels.append(ex_labels)
        out["point_labels"] = np.concatenate(packed_labels, axis=0)
        return out


def novel_mass_stop(patch_logits: torch.Tensor, seen: Iterable[int]) -> None:
    """In place, mask `seen` patches (EoP last) and let EoP win unless the unseen patch mass beats it."""
    probs = torch.softmax(patch_logits.float(), dim=-1)
    idx = torch.tensor(sorted(seen), device=patch_logits.device, dtype=torch.long)
    novel = probs[:-1].sum() - probs[idx].sum()
    patch_logits[idx] = -100000
    patch_logits[-1] = -100000 if novel > probs[-1] else 100000


class Molmo3Config(BaseModelConfig, name="molmo3"):

    GROUNDING_TOKENS: ClassVar[list] = list(_GROUNDING_TOKENS)

    data_formatter: DataFormatter = field(default_factory=DataFormatter)
    """How to prompt the model for different tasks"""

    llm: LlmConfig = field(default_factory=LlmConfig)

    vit: Optional[VitConfig] = field(default_factory=VitConfig)
    """Builds patch-level features from input crops"""

    query_channel_mode: str = "learned"
    """How the query plane becomes a ViT patch bias.

    ``learned``  a trained Linear(patch_px -> vit_emb), initialized from ``phantom``. The normal
                 training path, and the mode every banked query-plane result was measured in.
    ``phantom``  PARAMETER-FREE: the pretrained patch embedding contracted with the marker's
                 normalized colour, i.e. what an ADDITIVE painted marker would do. Nothing trains
                 here except the ViT patch embedding itself, at ViT LR.
    ``exact``    phantom MINUS patch_embedding(ink * pixels), reproducing what painting ONE colour
                 would do. It does NOT reproduce the frozen eval marker, which is a DOUBLE ring
                 (black halo under a magenta annulus) that a single-valued plane cannot carry.
    """

    connector: ConnectorConfig = field(default_factory=ConnectorConfig)
    """Map the ViT patch-feature to features for the LLM"""

    mm_preprocessor: Molmo3PreprocessorConfig = field(default_factory=Molmo3PreprocessorConfig)
    """How to crop images and encoding jointly with text"""

    message_format: str = "qwen3"

    bi_directional_attn: Optional[str] = None
    """Allow bidirectional attention for some tokens"""

    shared_low_high_embedding: bool = True
    """Share initial embedding indexable and non-indexable image features"""

    add_image_features: bool = True

    autocast_embeddings: bool = True
    """False keeps token embeddings FP32 under autocast, as older checkpoints were evaluated."""

    patch_location: int = 4
    """How to include within patch location predictions"""

    embed_location: bool = True

    subpatch_hidden: Optional[int] = None

    weighted_region_loss: bool = False
    """Weight the segmentation region loss by the token/message loss weights, as the patch loss
    (and so a mask's absent-or-present first patch) already is"""

    support_segmentation: bool = True

    point_query_dims: Tuple[int] = (512, 512, 32)
    """"Dim to use when selecting image tokens or ViT patches"""

    patch_locations_as_classifier: bool = True

    subpatch_k_predictor: str = "linear"
    """How the subpatch/location keys are read off the ViT features.

    ``linear``    a per-patch Linear.
    ``mlp``       `MlpMerge`, which also folds in the LLM state of the patch's pooled token.
    ``mlp_conv``  `mlp`, plus a `SubpatchConv` residual so each key also sees its neighbours.
    """

    subpatch_conv_kernel: int = 3
    """Receptive field of `mlp_conv`, in ViT patches."""

    mask_diffusion_steps: int = 0
    """Steps of learned affinity diffusion over the mask logits; 0 disables it.

    Better features only sharpen each location's own marginal. This couples the decisions, so the
    model can express that a location should be taken only if its neighbours are. See
    `MaskAffinity` and `diffuse_mask`.
    """

    rotate_segment_q: str = "to_token"

    mask_patches: bool = False
    """Mask patches during inference and training to enforce sorted order"""

    use_grouped_mm: bool = False

    end_of_points_class: Optional[str] = "from_q"

    token_prediction_rotary: RotaryType = RotaryType.one_d
    """How to rotate token keys/queries"""

    token_prediction_rotary_theta: Optional[float] = 50000
    """Theta for token keys/queries rotations"""

    token_prediction_rotary_dims: Optional[List[int]] = None
    """How to split up position ids if using 3D rotations"""

    add_image_pos_ids: str = ""
    """Add image position ids to the image feautres"""

    subpatch_pos_embed: bool = False
    """Add a learned (t, h, w) sinusoid projection to ViT patch features before pooling"""

    loss_function: CrossEntropyLossConfig = field(default_factory=CrossEntropyLossConfig)

    keep_pointing_bias: Optional[float] = 0

    segmentation_loss: SegmentationLossConfig = field(default_factory=lambda: SegmentationLossConfig(dice_weight=5))

    force_first_point: bool = False
    """At inference, forbid end-of-points on the first patch token of a generation so the model
    always emits at least one point. The reported no-point probability is read before this is
    applied, so it still reflects what the model would have done."""


    mask_after_eop: bool = True

    forbid_repeated_center_patch: bool = True
    """At inference, forbid a `<|CENTER_PATCH|>` right after a completed center point."""

    pointer_rotary_max_pos: Optional[int] = None
    """Interpolate patch-pointer rotary positions into [0, this) when the input has more image positions"""

    eop_on_unsorted_patch: bool = False
    """End a point list when the argmax patch precedes the last one; training lists are sorted"""

    continuation_stop_argmax: bool = True
    """With `keep_pointing_bias=0`, keep the mass rule for a point list's first patch (the
    presence decision) but decide every later stop by argmax over the patches and EoP"""

    continuation_stop_novel_mass: bool = False
    """With `continuation_stop_argmax`, stop and pick later patches by the mass outside emitted ones"""

    depth_input: bool = False
    """Add a projection of quantized depth maps to the ViT features."""

    bidir_attn_on_frame_tokens: bool = True

    def __post_init__(self):
        super().__post_init__()
        # Settings `build_preprocessor` forces, applied here too so a saved config matches a fresh one
        self.mm_preprocessor.grounding.patch_location = self.patch_location
        self.data_formatter.zero_points_as_empty_list = True

    @classmethod
    def update_legacy_settings(cls, config: D) -> D:
        config.llm = LlmConfig.update_legacy_settings(config.llm)
        if config.get("vit") is not None:
            config.vit = VitConfig.update_legacy_settings(config.vit)
        # New flags that now default to True
        if "embed_location" not in config:
            config.embed_location = False
        if "bidir_attn_on_frame_tokens" not in config:
            config.bidir_attn_on_frame_tokens = False
        if "segmentation_text" in config:
            assert config.pop("segmentation_text") == "mask"
        if "use_legacy_segmentation_patches" in config:
            del config["use_legacy_segmentation_patches"]
        if "mask_diffusion_gate" in config:
            assert not config.pop("mask_diffusion_gate"), "the mask diffusion gate was removed"
        for key, default in [("seg_patch_loss", "default"), ("debug", ""), ("center_patch_can_be_eop", False),
                             ("mask_diffusion_owned_only", False), ("joint_motion_decoding", False),
                             ("forbid_repeated_subpatch", False)]:
            if key in config:
                assert config.pop(key) == default, f"{key} is no longer supported"
        config.mm_preprocessor = Molmo3PreprocessorConfig.update_legacy_settings(config.mm_preprocessor)
        config.data_formatter = DataFormatter.update_legacy_settings(config.data_formatter)
        config.connector = ConnectorConfig.update_legacy_settings(config.connector)
        return config

    @cached_property
    def tokenizer(self) -> Any:
        assert self.llm.fix_pad_tokenizer or (self.llm.embedding_size == self.llm.vocab_size)
        extra_tokens = list(EXTRA_TOKENS) + self.GROUNDING_TOKENS
        extra_tokens += [f"<|EXTRA_{k}|>" for k in range(self.llm.additional_vocab_size - len(extra_tokens))]
        tokenizer = build_tokenizer(
            self.llm.tokenizer.identifier,
            tokenizer_dir=self.llm.tokenizer.tokenizer_dir,
            pad_tokenizer_to=self.llm.vocab_size,
            extra_tokens=tuple(extra_tokens),
        )

        return tokenizer

    def build_tokenizer(self):
        """Tokenizer this model uses"""
        return self.tokenizer

    def build_preprocessor(
        self,
        for_inference,
        is_training=True,
        text_seq_len: Optional[int] = None,
        max_seq_len: Optional[int] = None,
        include_image=False
    ):
        """
        Build a preprocessor that converts 'raw' image/text data from various tasks into tensors
        inputs/targets that can be passed to the model's forward/generate methods
        """
        if self.token_prediction_rotary == RotaryType.t_wh_ordered:
            image_pos_ids = "t-wh-ordered"
        elif self.token_prediction_rotary == RotaryType.twh or self.add_image_pos_ids:
            image_pos_ids = "twh"
        else:
            image_pos_ids = "one_d"
        assert text_seq_len is None

        tok = self.build_tokenizer()
        vit_preprocessor = self.connector.build_preprocessor(
            self.vit, pooling_size=self.mm_preprocessor.image.pooling_h)
        self.mm_preprocessor.grounding.patch_location = self.patch_location
        if self.mm_preprocessor.grounding.input_points_as_patches:
            # Routing a GIVEN point through the patch tokens is worth doing because the model reads the
            # image feature at that location. `<|POINT_LOC|>` is where the sub-cell arrives, and only
            # `embed_location` consumes it on the way IN; without that the query is addressed no finer
            # than the enclosing ViT patch, which is coarser than the text form it replaced.
            assert self.embed_location, \
                "input_points_as_patches needs embed_location=True, or the location token is " \
                "emitted but never read as input"
        self.data_formatter.zero_points_as_empty_list = True

        return self.mm_preprocessor.build(
            self.data_formatter, tok, vit_preprocessor, image_pos_ids,
            max_seq_len, for_inference, is_training, include_image,
            use_multimodal_rope=self.llm.use_multimodal_rope,
            mrope_spatial_reset=self.llm.mrope_spatial_reset,
            mrope=self.llm.mrope_section is not None and not self.llm.use_multimodal_rope,
            depth_input=self.depth_input,
        )

    def build_packer(self):
        return MolmoPointDevPackFn()

    def build_collator(self, output_shapes, pad_mode: str, include_metadata=True) -> MMCollator:
        """Collators for tensors the preprocessor produces"""
        return MMCollator(
            get_special_token_ids(self.build_tokenizer()),
            output_shapes,
            include_metadata=include_metadata,
            pad=pad_mode,
        )

    def build_model(self, device=None):
        return Molmo3(self, device)

    @property
    def max_sequence_length(self):
        return self.llm.max_sequence_length

    def post_process(self, batch, generation_outputs: MolmoPointDevGenerateOutput, metadata):
        tok = self.build_tokenizer()
        token_ids = generation_outputs.token_ids[:, 0].detach().cpu()
        out = []
        anchors = generation_outputs.segmentation_anchors
        if anchors is None:
            anchors = [None] * len(metadata)
        no_point_probs = generation_outputs.first_no_point_probs
        if no_point_probs is None:
            no_point_probs = [None] * len(metadata)
        for tokens, meta, target_ids, mask_scores, mask_anchors, no_point in zip(
                token_ids, metadata, generation_outputs.token_target_ids,
                generation_outputs.segmentation_scores, anchors, no_point_probs):
            text = tok.decode(tokens[tokens >= 0])
            message = self.mm_preprocessor.grounding.extract_grounding(
                text, meta["mm_metadata"], target_ids, mask_scores, mask_anchors)
            # The first patch token decides whether the answer grounds anything at all, so its
            # complement is the confidence of the first grounding the answer produced.
            if no_point is not None and message.multi_modal:
                message.multi_modal[0].confidence = 1.0 - no_point
            out.append(message)
        return dict(
            messages=out,
            predictions=token_ids.numpy(),
            prompts=batch["input_ids"].detach().cpu().numpy(),
            first_no_point_probs=no_point_probs,
        )


# For backwards compatibility with the molmo_point_dev3 name
REGISTRY[Molmo3Config.subclass_type + "/molmo_point_dev3"] = Molmo3Config


class Molmo3(ModelBase):

    def __init__(self, config: Molmo3Config, device=None):
        super().__init__()
        self.config = config
        self.__cache = BufferCache()
        self.transformer: Llm = self.config.llm.build(self.__cache, device)
        assert self.config.llm.can_predict_extra_tokens or self.config.llm.weight_tying
        self.connector = self.config.connector.build(
            self.config.llm, self.config.vit.as_pooling_config(), device)

        self.vit_layers = []
        for layer in config.connector.vit_layers:
            if layer >= 0:
                self.vit_layers.append(layer)
            else:
                self.vit_layers.append(config.vit.image_num_layers + layer)
        last_layer_needed = (max(self.vit_layers)+1)

        vit_cfg = self.config.vit
        if last_layer_needed < config.vit.image_num_layers:
            vit_cfg = dataclasses.replace(vit_cfg, image_num_layers=last_layer_needed)
            self.vit: VisionTransformer = vit_cfg.build(device)
        else:
            self.vit: VisionTransformer = vit_cfg.build(device)
        self.image_preprocessor = self.config.connector.build_preprocessor(
            self.config.vit, pooling_size=config.mm_preprocessor.image.pooling_h)

        if (self.config.mm_preprocessor.query_channel
                and self.config.query_channel_mode == "learned"):
            patch_px = self.config.vit.image_patch_size ** 2
            self.query_channel_embedding = nn.Linear(
                patch_px, self.config.vit.image_emb_dim, bias=False, device=device)
        else:
            # phantom/exact are computed from the ViT's own weights -- no parameters, no state-dict
            # entry, so an existing checkpoint loads unchanged
            self.query_channel_embedding = None

        d_vit = self.config.vit.image_emb_dim * len(self.config.connector.vit_layers)
        pooling_size = config.mm_preprocessor.image.pooling_w * config.mm_preprocessor.image.pooling_h
        if config.mm_preprocessor.video is not None:
            pooling_size = max(
                pooling_size,
                config.mm_preprocessor.video.pooling_w * config.mm_preprocessor.video.pooling_h
            )

        self.x_norm = RMSLayerNorm(self.config.llm)

        if self.config.add_image_pos_ids == "percent":
            self.add_image_pos_ids = AddPositionId(self.config.llm.d_model)
        elif self.config.add_image_pos_ids == "embed_sinsoid":
            self.add_image_pos_ids = NDSinusoidalLinearPositionalEmbedding(
                self.config.llm.d_model, 3, self.__cache,
                max_positions=16384, sinusoid_dim=512
            )
        else:
            self.add_image_pos_ids = None

        if self.config.subpatch_pos_embed:
            self.subpatch_pos_embed = NDSinusoidalLinearPositionalEmbedding(
                d_vit, 3, self.__cache, sinusoid_dim=512,
            )
            init.zeros_(self.subpatch_pos_embed.proj.weight)
            init.zeros_(self.subpatch_pos_embed.proj.bias)
        else:
            self.subpatch_pos_embed = None

        self.n_locations = self.config.patch_location**2
        q, s, l = self.config.point_query_dims

        if self.config.subpatch_k_predictor == "mlp_conv":
            # The conv needs the ViT raster, which `dynamic` does not have: its crops vary in size
            assert self.config.mm_preprocessor.image.crop_mode != "dynamic", \
                "subpatch_k_predictor=mlp_conv needs a fixed crop grid, which `dynamic` lacks"
            self.subpatch_conv = SubpatchConv(
                d_vit, self.config.subpatch_hidden or d_vit,
                self.config.subpatch_conv_kernel, device=device)
        else:
            self.subpatch_conv = None

        if self.config.mask_diffusion_steps > 0:
            assert self.config.mm_preprocessor.image.crop_mode != "dynamic", \
                "mask_diffusion needs a fixed crop grid, which `dynamic` lacks"
            self.mask_affinity = MaskAffinity(d_vit, self.n_locations, device=device)
        else:
            self.mask_affinity = None

        if self.config.subpatch_hidden:
            self.subpatch_hidden = nn.Linear(d_vit, self.config.subpatch_hidden, device=device)
            subpatch_dim = self.config.subpatch_hidden
        else:
            subpatch_dim = d_vit
            self.subpatch_hidden = None

        # patch query linear layers
        self.patch_k = nn.Linear(self.config.llm.d_model, q, device=device)
        if self.config.support_segmentation:
            if self.config.subpatch_k_predictor in ("mlp", "mlp_conv"):
                self.subpatch_loc_k = MlpMerge(subpatch_dim, self.config.llm.d_model, subpatch_dim*2, s+l*self.n_locations)
            else:
                assert self.config.subpatch_k_predictor == "linear"
                self.subpatch_loc_k = nn.Linear(subpatch_dim, s+l*self.n_locations, device=device)
        else:
            self.subpatch_loc_k = nn.Linear(subpatch_dim, s, device=device)
        if self.config.end_of_points_class == "from_key":
            self.add_no_point_class_embed = PadWithLearnedVector(config.point_query_dims[0])
        elif self.config.end_of_points_class == "constant":
            self.add_no_point_class_embed = PadWithLearnedValue()
        else:
            self.add_no_point_class_embed = None

        # Point query linear layers
        q_dim = q + int(self.config.end_of_points_class == "from_q")
        self.patch_q = nn.Linear(self.config.llm.d_model, q_dim, device=device)
        self.subpatch_q = nn.Linear(self.config.llm.d_model, s, device=device)
        if config.patch_locations_as_classifier:
            self.loc_q = nn.Linear(self.config.llm.d_model, self.n_locations, device=device)
        else:
            self.loc_q = nn.Linear(self.config.llm.d_model, l, device=device)

        if self.config.support_segmentation:
            self.mask_q = nn.Linear(
                self.config.llm.d_model, sum(self.config.point_query_dims), device=device)
        else:
            self.mask_q = None
        self.loss = self.config.loss_function.build()

        # For embedding
        self.build_subpatch_embeddings = nn.Linear(subpatch_dim, self.config.llm.d_model, device=device, bias=True)

        if self.config.embed_location:
            self.build_location_embeddings = nn.Embedding(self.n_locations, self.config.llm.d_model, device=device)
        else:
            self.build_location_embeddings = None

        if self.config.depth_input:
            patch_pixels = self.config.vit.image_patch_size ** 2
            self.depth_embed = nn.Linear(2 * patch_pixels, d_vit, bias=False, device=device)
            init.zeros_(self.depth_embed.weight)
        else:
            self.depth_embed = None

        self.seg_loss_fn = self.config.segmentation_loss.build(summed=True)

        if self.config.token_prediction_rotary == RotaryType.none:
            self.patch_rotary = None
        else:
            theta = self.config.token_prediction_rotary_theta or self.config.llm.rope_theta
            if self.config.token_prediction_rotary == RotaryType.one_d:
                self.patch_rotary = FlatRotaryEmbedding(
                    theta, self.config.point_query_dims[0], "patch", self.__cache, self.config.llm.max_sequence_length, device)
            elif self.config.token_prediction_rotary == RotaryType.one_d_last_two:
                self.patch_rotary = FlatRotaryEmbedding(
                    theta, self.config.token_prediction_rotary_dims, "patch", self.__cache, self.config.llm.max_sequence_length, device)
            elif self.config.token_prediction_rotary in [RotaryType.t_wh_ordered, RotaryType.twh]:
                self.patch_rotary = FlatRotaryEmbedding(
                    theta, self.config.token_prediction_rotary_dims, "patch", self.__cache, self.config.llm.max_sequence_length, device)
            else:
                raise NotImplementedError()

        self.special_ids = tokenizer.get_special_token_ids(self.config.build_tokenizer())
        self._image_low_res_id = self.special_ids[tokenizer.IMAGE_LOW_RES_TOKEN]
        self._image_high_res_id = self.special_ids[tokenizer.IMAGE_PATCH_TOKEN]
        self._frame_start_token = self.special_ids[tokenizer.FRAME_START_TOKEN]

        if self.config.bi_directional_attn:
            image_tokens = [
                tokenizer.IMAGE_PATCH_TOKEN,
                tokenizer.IM_COL_TOKEN,
                tokenizer.IM_START_TOKEN,
                tokenizer.LOW_RES_IMAGE_START_TOKEN,
                tokenizer.IM_END_TOKEN,
                tokenizer.IMAGE_LOW_RES_TOKEN,
            ]
            if self.config.bidir_attn_on_frame_tokens:
                image_tokens += [tokenizer.FRAME_START_TOKEN, tokenizer.FRAME_END_TOKEN]
            # Tokens that could have bi-directional attention
            self.__cache["image_tokens"] = torch.as_tensor(
                [self.special_ids[x] for x in image_tokens],
                dtype=torch.long, device=get_default_device())

        special_tokens = self.config.build_tokenizer().encode("".join(self.config.GROUNDING_TOKENS))
        assert len(special_tokens) == 6
        self.__cache["grounding_tokens"] = torch.as_tensor(special_tokens, dtype=torch.long, device=get_default_device())
        (
            self.point_patch_id, self.point_subpatch_id, self.point_loc_id, self.seg_mask_id,
            self.center_point_id, self.corresponding_patch_id
        ) = special_tokens

    def get_legacy_key_mapping(self):
        return {f"connector.{k}": f"connectors.0.{k}" for k in self.connector.state_dict().keys()}

    def get_pointing_modules(self):
        for mod in [
            self.patch_q, self.subpatch_q, self.loc_q, self.subpatch_hidden,
            self.add_no_point_class_embed, self.patch_k, self.subpatch_loc_k,
            self.x_norm, self.mask_q, self.subpatch_conv, self.mask_affinity,
            self.build_subpatch_embeddings, self.build_location_embeddings,
            self.subpatch_pos_embed, self.query_channel_embedding,
        ]:
            if mod is not None:
                yield mod

    def reset_parameters(self):
        """Re-initialize the weights from scratch"""
        self.transformer.reset_parameters()
        self.vit.reset_parameters()
        self.connector.reset_parameters()
        self._reset_point_predictors()
        self._init_query_channel_from_ring()
        if self.depth_embed is not None:
            init.zeros_(self.depth_embed.weight)

    def reset_with_pretrained_weights(self):
        """Re-initialize the weights, possibly loading pretrained weights for the LLM and ViT"""
        self.transformer.reset_with_pretrained_weights()
        self.vit.reset_with_pretrained_weights()
        self.connector.reset_parameters()
        self._reset_point_predictors()
        # AFTER the ViT loads: this contracts the ViT's own patch embedding, so running it before
        # the pretrained weights land would seed the channel from noise.
        self._init_query_channel_from_ring()

        if self.depth_embed is not None:
            init.zeros_(self.depth_embed.weight)

    def _init_query_channel_from_ring(self):
        """Phantom-ring init: start the query channel already speaking the encoder's own language.

        Instead of asking a fresh parameter to rediscover the marker's effect at ViT LR, contract
        the pretrained patch embedding with the ring's own normalized colour, so a marked plane
        produces (approximately) the embedding delta that painting the ring would produce, at
        step 0. From there the learned matrix adapts at the connector LR rather than the ViT's.

        `patch_embedding` is Linear(patch*patch*3 -> emb), pixel-major/channel-minor (column 3p+c),
        so the contraction is over the channel axis of a (emb, px, 3) view.
        """
        if self.query_channel_embedding is None:
            return
        from torch.distributed.tensor import DTensor, distribute_tensor

        # This runs AFTER apply_fsdp2, so both weights are DTensors in production. They live in
        # DIFFERENT shard groups (the ViT vs the pointing modules), so their shard boundaries do NOT
        # have to line up -- doing the contraction shard-local would silently pair the wrong rows.
        # Materialize the ViT weight, contract densely, then redistribute onto the TARGET's own
        # placements. One all-gather, once, at init.
        w = self.vit.patch_embedding.weight
        w = w.full_tensor() if isinstance(w, DTensor) else w.detach()
        emb, in_dim = w.shape
        px = in_dim // 3
        # (255, 0, 255) under siglip normalization (x/255 * 2 - 1) -> (+1, -1, +1)
        magenta = torch.tensor([1.0, -1.0, 1.0], device=w.device, dtype=w.dtype)
        with torch.no_grad():
            phantom = torch.einsum("epc,c->ep", w.view(emb, px, 3), magenta)
            tgt = self.query_channel_embedding.weight
            assert tgt.shape == (emb, px), f"query channel {tuple(tgt.shape)} != {(emb, px)}"
            src = phantom.to(tgt.dtype)
            if isinstance(tgt, DTensor):
                src = distribute_tensor(src, tgt.device_mesh, tgt.placements)
            tgt.copy_(src)

    def _reset_point_predictors(self):
        for mod in self.get_pointing_modules():
            if isinstance(mod, (RMSLayerNorm, PadWithLearnedVector, AddPositionId, PadWithLearnedValue, MLP, MlpMerge, SubpatchConv, MaskAffinity)):
                mod.reset_parameters()
            elif isinstance(mod, NDSinusoidalLinearPositionalEmbedding):
                init.zeros_(mod.proj.weight)
                init.zeros_(mod.proj.bias)
            elif isinstance(mod, nn.Embedding):
                init.zeros_(mod.weight)
            else:
                if mod.bias is not None:
                    init.zeros_(mod.bias)
                init.normal_(mod.weight, 0, 0.02)

    def apply_activation_checkpointing(self):
        """Enable activation checkpointing"""
        self.transformer.apply_activation_checkpointing()
        self.vit.apply_activation_checkpointing()
        self.connector.apply_activation_checkpointing()

    def apply_compile(self, **compile_kwargs):
        """Compile the model with `torch.compile`"""
        self.transformer.apply_compile(**compile_kwargs)
        # Packed sequences have a different length every step, and `max_seqlen` is a Python int, so
        # static shapes would recompile constantly. The connector's visual-token count varies for the
        # same reason, and it cannot check this itself: it is built from `as_pooling_config()`, which
        # clears the packed type on purpose.
        vit_kwargs = dict(compile_kwargs, dynamic=True) if self.config.vit.is_packed else compile_kwargs
        for block in self.vit.transformer.resblocks:
            block.compile(**vit_kwargs)
        self.connector.apply_compile(**vit_kwargs)
        if self.config.subpatch_k_predictor != "linear":
            vit_kwargs["dynamic"] = True
            self.subpatch_loc_k.compile(**vit_kwargs)

    def warmup_cache(self, device):
        """Pre-fill the buffer-cache"""
        if self.transformer.blocks[0].rotary_emb is not None:
            self.transformer.blocks[0].rotary_emb.warmup_cache(device)
        if self.patch_rotary is not None:
            self.patch_rotary.warmup_cache(device)
        if self.subpatch_pos_embed is not None:
            self.subpatch_pos_embed.warmup_cache(device)
        self._grounding_token_mask(device)
        if self.config.mm_preprocessor.any_numeric_filler_loss:
            self._numerics_mask(device)
        self.__cache["grounding_tokens"].to(device)

    def apply_fsdp2(self, llm_mesh=None, vit_mesh=None, **fully_shard_kwargs):
        """Fully shard this model using `fully_shard`

        `llm_mesh` / `vit_mesh` come from `FSDPConfig.llm_sharding` / `vit_sharding` and let the
        two towers be distributed differently (see `ShardMode`); None means `fully_shard`'s
        default full-shard mesh. The connector takes the ViT's mesh, since it consumes ViT
        features, and the grounding heads take the LLM's.

        Every submodule has to be given its mesh explicitly rather than left unwrapped: the
        trailing `fully_shard(self)` claims any parameter no child has taken, so anything skipped
        here would be sharded by the root regardless.
        """
        def kw(mesh):
            return dict(fully_shard_kwargs, mesh=mesh) if mesh is not None else fully_shard_kwargs
        self.transformer.apply_fsdp2(**kw(llm_mesh))
        self.connector.apply_fsdp2(**kw(vit_mesh))
        self.vit.apply_fsdp2(**kw(vit_mesh))
        if self.depth_embed is not None:
            fully_shard(self.depth_embed, **kw(vit_mesh))

        qk = [self.patch_q, self.subpatch_q, self.loc_q,
              self.patch_k, self.subpatch_loc_k, self.add_no_point_class_embed,
              self.x_norm, self.mask_q, self.subpatch_conv, self.mask_affinity]
        fully_shard([x for x in qk if x is not None], **kw(llm_mesh))
        fully_shard([x for x in [self.subpatch_hidden, self.build_subpatch_embeddings,
                                 self.build_location_embeddings, self.query_channel_embedding]
                    if x is not None], **kw(llm_mesh))
        fully_shard(self, **kw(llm_mesh))

    def get_frame_selection_parameters(self) -> Union[List, Iterator[torch.Tensor]]:
        parameters = []
        for mod in self.get_pointing_modules():
            parameters += list(mod.parameters())
        return parameters

    def get_connector_parameters(self) -> Iterator[torch.Tensor]:
        parameters = list(self.connector.parameters())
        if self.config.llm.additional_vocab_size:
            parameters.append(self.transformer.wte.new_embedding)
        if not self.config.llm.weight_tying:
            parameters.append(self.transformer.ff_out.new_weight)
        if self.depth_embed is not None:
            parameters.extend(self.depth_embed.parameters())
        return parameters

    def get_vit_parameters(self) -> Iterator[torch.Tensor]:
        return self.vit.parameters()

    def get_llm_parameters(self) -> Iterator[torch.Tensor]:
        c_params = set(self.get_connector_parameters())
        return [p for p in self.transformer.parameters() if p not in c_params]

    def get_parameter_groups(self) -> Dict[str, List[torch.Tensor]]:
        return {
            "llm": list(self.get_llm_parameters()),
            "connector": list(self.get_connector_parameters()),
            "vit": list(self.get_vit_parameters()),
            "frame_selector": list(self.get_frame_selection_parameters()),
        }

    def get_non_weight_decay_params(self) -> Iterator[torch.Tensor]:
        exclude_list = {
            "wte", "attn_norm", "ff_norm",
            "pre_attn_norm", "post_attn_norm",
            "pre_ff_norm", "post_ff_norm",
            "ln_f",
            "pre_ln",
            "attention_norm", "ffn_norm",
            "lambda1", "lambda2",
            "positional_embedding", "class_embedding", "patch_embedding",
        }
        return (param for name, param in self.named_parameters() if
                any(part in exclude_list for part in name.split(".")))

    @property
    def device(self) -> torch.device:
        return self.transformer.ln_f.weight.device

    def num_params(self, include_embedding: bool = True) -> int:
        """Get the total number of parameters."""
        params = (np for np in self.named_parameters())
        if not include_embedding:
            params = filter(  # type: ignore
                lambda np: ".wte." not in np[0] and ".wpe." not in np[0],
                params,
            )
        return sum(p.numel() for _, p in params)

    def _build_attention_mask(
        self,
        input_ids: Optional[torch.LongTensor],
        subsegment_ids: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        """Return a boolean attention mask [B, 1, seq_len, seq_len]."""
        dev = input_ids.device if input_ids is not None else device
        if padding_mask is None:
            assert input_ids is not None
            padding_mask = input_ids != -1
        padding_mask_2d = padding_mask[:, None, :]  # [B, 1, seq_len]
        attention_mask_len = padding_mask_2d.shape[-1]

        if "casual_mask" not in self.__cache or self.__cache["casual_mask"].shape[-1] < attention_mask_len:
            self.__cache["casual_mask"] = torch.tril(
                torch.ones(attention_mask_len, attention_mask_len, device=dev, dtype=torch.bool)
            )[None, :, :]
        casual_mask = self.__cache["casual_mask"].to(dev)[:, :attention_mask_len, :attention_mask_len]

        bidir_mask = None
        if input_ids is not None:
            if self.config.bi_directional_attn == "image_tokens":
                is_image_token = self.__cache["image_tokens"].to(dev)
                c = torch.any(input_ids[:, :, None] == is_image_token[None, None, :], -1)
                bidir_mask = c[:, :, None] & c[:, None, :]
            elif self.config.bi_directional_attn == "continuous_image_tokens":
                # Any continuous span of image tokens can cross-attend
                # Note we assume multiple images are separated by text (currently always true in
                # the pre-processor) and that video frames are separated by text or
                # self._frame_start_token).
                is_image_token = self.__cache["image_tokens"].to(dev)
                c = torch.any(input_ids[:, :, None] == is_image_token[None, None, :], -1)
                span_break = ~c
                if self.config.bidir_attn_on_frame_tokens:
                    span_break |= input_ids == self._frame_start_token
                non_image_index = torch.cumsum(span_break, -1)
                bidir_mask = (c[:, :, None] & c[:, None, :]) & (non_image_index[:, :, None] == non_image_index[:, None, :])
            elif self.config.bi_directional_attn is not None:
                raise NotImplementedError(self.config.bi_directional_attn)

        if bidir_mask is not None:
            assert bidir_mask.shape == (padding_mask.shape[0], attention_mask_len, attention_mask_len)
            if subsegment_ids is not None:
                example_id = subsegment_ids // EXAMPLE_SUBSEGMENT_INCREMENT
                bidir_mask = bidir_mask & (example_id[:, None] == example_id[:, :, None])
            attention_mask = padding_mask_2d & (casual_mask | bidir_mask)
        else:
            attention_mask = padding_mask_2d & casual_mask

        if subsegment_ids is not None:
            subsegment_mask = subsegment_ids.unsqueeze(2) <= subsegment_ids.unsqueeze(1)
            attention_mask = attention_mask & subsegment_mask

        return attention_mask.unsqueeze(1)  # [B, 1, seq_len, seq_len]

    def _diffuse_scores(self, scores, query_mask, token_pooling, weights, grid):
        """Diffuse `[n_queries, n_patches, n_subpatches, n_locs]` mask logits.

        The scores are indexed by pooled token; diffusion needs the ViT raster, so they are
        scattered onto it crop by crop, diffused, and read back. Locations no pooled token owns
        stay untouched.
        """
        n_q, _, _, n_locs = scores.shape
        batch, n_masks = query_mask.shape
        n_crops = weights.shape[0] // batch
        n_vit = n_crops * grid * grid
        r = self.mask_affinity.upscale

        # Which [batch, n_masks] slot each query row occupies -- the same order the scores were
        # gathered in, so `nonzero` reproduces it exactly
        slots = torch.nonzero(query_mask.reshape(-1)).flatten()
        pooling = token_pooling[torch.div(slots, n_masks, rounding_mode="floor")]
        keep = pooling >= 0
        q_ix = torch.arange(n_q, device=scores.device)[:, None, None].expand_as(pooling)

        raster = scores.new_zeros(batch * n_masks, n_vit, n_locs)
        placed = scores.new_zeros(n_q, n_vit, n_locs)
        placed[q_ix[keep], pooling[keep]] = scores[keep]
        raster[slots] = placed

        m = raster.reshape(batch, n_masks, n_crops, grid, grid, r, r)
        m = m.permute(0, 2, 1, 3, 5, 4, 6).reshape(batch * n_crops, n_masks, grid * r, grid * r)
        m = diffuse_mask(m, weights, self.config.mask_diffusion_steps)
        m = m.reshape(batch, n_crops, n_masks, grid, r, grid, r)
        m = m.permute(0, 2, 1, 3, 5, 4, 6).reshape(batch * n_masks, n_vit, n_locs)

        out = scores.clone()
        out[keep] = m[slots][q_ix[keep], pooling[keep]]
        return out

    def _compute_logits(self, x):
        if self.config.llm.weight_tying:
            tokn_logits = self.transformer.wte(x, logits_with_new_embedding=True)
        else:
            tokn_logits = self.transformer.ff_out(x)  # type: ignore
        if self.config.llm.scale_logits:
            tokn_logits.mul_(1 / math.sqrt(self.config.llm.d_model))
        return tokn_logits

    def forward(
        self,
        input_ids: torch.LongTensor,
        input_embeddings: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        subsegment_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        loss_masks: Optional[torch.Tensor] = None,
        response_logits_only = False,

        # Image data
        images: Optional[torch.Tensor] = None,
        image_masks: Optional[torch.Tensor] = None,
        image_pos_ids: Optional[torch.Tensor] = None,
        token_pooling: Optional[torch.Tensor] = None,
        vit_patch_grids: Optional[torch.Tensor] = None,
        patch_pos_ids: Optional[torch.Tensor] = None,
        query_masks: Optional[torch.Tensor] = None,
        depth_patches: Optional[torch.Tensor] = None,

        # grounding labels
        point_labels=None,
        patch_regions=None,
        segmentation_labels=None,

        # Generation args
        past_input_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        last_logits_only: bool = False,
        output_hidden_states: Optional[bool] = None,
        append_last_valid_logits: Optional[torch.Tensor] = None,
        image_data: Optional[ImageCache]= None,
    ) -> MolmoPointOutput:
        output_hidden_states = output_hidden_states if output_hidden_states is not None else False

        if past_key_values:
            assert len(past_key_values) == self.config.llm.n_layers
        has_image = images is not None

        assert not (
            has_image and input_embeddings is not None
        ), "Cannot provide both images and input embeddings."
        assert not (
            has_image and past_key_values is not None
        ), "Cached key and values should not be used with images."

        batch_size, seq_len = input_ids.size() if input_embeddings is None else input_embeddings.size()[:2]
        dim = self.config.llm.d_model
        dev = input_ids.device

        doing_inference = past_key_values is not None
        doing_prefilling = append_last_valid_logits is not None

        # Build position_ids and attention_mask
        if input_ids is not None:
            is_padding = input_ids != -1
            input_ids = input_ids * is_padding.to(input_ids.dtype)
            if position_ids is None:
                if subsegment_ids is not None:
                    raise ValueError("Positioned ids must be given if using subsegment_ids")
                # Falling back here under multimodal RoPE would build flat 1-D positions and quietly
                # train without it, so require the caller to pass the ids the preprocessor built
                assert not self.config.llm.use_multimodal_rope, (
                    "use_multimodal_rope requires position_ids to be passed in: they encode each "
                    "image's (t, h, w) grid and cannot be recovered from the padding mask")
                position_ids = torch.clamp(
                    torch.cumsum(is_padding.to(torch.int32), dim=-1) - 1,
                    min=0,
                ).broadcast_to((batch_size, seq_len))
                if self.config.llm.mrope_section is not None:
                    position_ids = position_ids.unsqueeze(-1).expand(-1, -1, 3).contiguous()
            if subsegment_ids is not None:
                assert not use_cache, "Subsegment_ids cannot be used with cache."
            if past_key_values is None:
                # Prefill / training: build the full causal + padding + bidir mask
                attention_mask = self._build_attention_mask(
                    input_ids, subsegment_ids,
                    padding_mask=is_padding, device=dev,
                    use_cache=use_cache,
                )
                if self.config.llm.attention_type == AttentionType.flex:
                    attention_mask = build_block_mask(attention_mask.squeeze(1), dev)
            # else decode: caller supplies attention_mask as [B, 1, 1, kv_len]
        else:
            assert attention_mask is not None
            assert position_ids is not None

        if image_data is not None:
            token_pooling = image_data.token_pooling

        if input_embeddings is not None:
            x = input_embeddings
        else:
            to_embed = input_ids
            if self.config.shared_low_high_embedding:
                to_embed = torch.where(to_embed == self._image_low_res_id, self._image_high_res_id, to_embed)
            x = self.transformer.wte(to_embed)
            if self.config.autocast_embeddings and x.device.type == "cuda" and torch.is_autocast_enabled():
                x = x.to(torch.get_autocast_gpu_dtype())

        diffusion_weights = None
        batch_idx = torch.arange(0, batch_size, device=dev)
        is_indexable_image_token = input_ids == self._image_high_res_id
        is_non_indexable_image_token = input_ids == self._image_low_res_id
        is_image_token = is_indexable_image_token | is_non_indexable_image_token

        # Extract the image features or load them from the cache
        if images is not None:
            cfg = self.config
            if depth_patches is not None:
                if self.depth_embed is None:
                    raise ValueError("depth_patches requires depth_input=True")
                if depth_patches.shape[:-1] != images.shape[:-1]:
                    raise ValueError("depth_patches must match the image crop/patch layout")
            if images.ndim == 3:
                # `crop_mode="dynamic"`: one variable-sized crop per image, so there is no crop axis
                # and features stay 3-D. That keeps the gather below unchanged, since with a single
                # crop `token_pooling` already indexes the patch axis absolutely.
                assert vit_patch_grids is not None, \
                    "dynamic images need vit_patch_grids to encode"
                assert cfg.vit.is_packed, (
                    f"got 3-D images but the ViT is {cfg.vit.image_model_type}; dynamic images need "
                    "a packed backbone (e.g. siglip_packed)")
                # The packed ViT takes no `patch_bias`, so a query plane would be silently
                # dropped here rather than reaching the encoder. The preprocessor already
                # refuses 4-channel input in dynamic mode; this catches the same combination
                # arriving by any other route.
                assert not cfg.mm_preprocessor.query_channel, (
                    "query_channel is not supported with the packed ViT; patch_bias is only "
                    "threaded through the non-packed forwards")
                if cfg.connector.normalize_on_gpu:
                    images = self.image_preprocessor.normalize_image_tensor(images)
                # Layer selection happens inside the packed ViT, since un-padding is per-layer
                vit_features = torch.cat(
                    self.vit(images, vit_patch_grids, self.vit_layers), dim=-1)
            else:
                B, T, N, D = images.shape
                images = images.view(B * T, N, D)
                if cfg.connector.normalize_on_gpu:
                    images = self.image_preprocessor.normalize_image_tensor(images)
                patch_bias = None
                if cfg.mm_preprocessor.query_channel and query_masks is not None:
                    # [B, T, N, px] -> [B*T, N, px]; /255 puts the marker on the same O(1) scale as
                    # the normalized pixels (the amplitude contract, pinned by a smoke test).
                    qm = query_masks.view(B * T, N, -1).to(images.dtype) / 255.0
                    mode = cfg.query_channel_mode
                    if mode == "learned":
                        patch_bias = self.query_channel_embedding(qm)
                    else:
                        w = self.vit.patch_embedding.weight
                        emb, in_dim = w.shape
                        px = in_dim // 3
                        magenta = torch.tensor([1.0, -1.0, 1.0], device=w.device, dtype=w.dtype)
                        phantom_w = torch.einsum("epc,c->ep", w.view(emb, px, 3), magenta)
                        patch_bias = qm @ phantom_w.t().to(qm.dtype)
                        if mode == "exact":
                            # painting REPLACES pixels: delta = W(ink*colour) - W(ink*pixels). The
                            # second term is the content the marker destroys, computable at runtime.
                            content = (images.view(B * T, N, px, 3) * qm[..., None]).view(
                                B * T, N, in_dim)
                            patch_bias = patch_bias - self.vit.patch_embedding(content)
                vit_layer_features = self.vit(images, patch_bias=patch_bias)
                features = []
                for layer in self.vit_layers:
                    features.append(vit_layer_features[layer])
                vit_features = torch.cat(features, dim=-1)
                del vit_layer_features, features

            # Gather the features that should be pooled to build patch embeddings
            vit_features = vit_features.reshape(batch_size, -1, vit_features.shape[-1])
            if depth_patches is not None:
                code = depth_patches.reshape(batch_size, -1, depth_patches.shape[-1])
                valid = (code > 0).to(vit_features.dtype)
                depth = ((code.to(vit_features.dtype) - 1) / 127.0 - 1.0) * valid
                vit_features = vit_features + self.depth_embed(torch.cat([depth, valid], -1))
            if self.subpatch_pos_embed is not None:
                if patch_pos_ids is None:
                    raise ValueError("subpatch_pos_embed requires patch_pos_ids")
                pos = self.subpatch_pos_embed(
                    None, patch_pos_ids.reshape(batch_size, -1, 3).clamp(min=0))
                vit_features = vit_features + pos.to(dtype=vit_features.dtype)
            # Neighbourhood mixing has to happen here, while the patches are still a raster:
            # the gather below reorders them by pooled token
            conv_features = None
            vit_grid = self.config.vit.image_default_input_size[0] // self.config.vit.image_patch_size
            if self.mask_affinity is not None:
                # Query-independent, so one set of weights serves every mask on the image
                diffusion_weights = self.mask_affinity(vit_features, vit_grid, vit_grid)
            if self.subpatch_conv is not None:
                conv_features = self.subpatch_conv(vit_features, vit_grid, vit_grid)
                conv_features = conv_features[
                    batch_idx[:, None, None], torch.clip(token_pooling, 0)]
                conv_features = conv_features * (token_pooling >= 0).float()[:, :, :, None]
            vit_features = vit_features[
                batch_idx[:, None, None], torch.clip(token_pooling, 0)]
            vit_features = vit_features * (token_pooling >= 0).float()[:, :, :, None]
            vit_features_mask = token_pooling >= 0

            # Build the sparse version which will be passed to the connector
            # Now shape [num_image_tokens_in_batch, pooling_dim, dim]
            image_features_mask = torch.any(vit_features_mask, -1)
            vit_features_flat = vit_features.reshape([-1, token_pooling.shape[-1], vit_features.shape[-1]])
            vit_features_flat = vit_features_flat[image_features_mask.view(-1)]
            vit_features_to_flat_mask = vit_features_mask.view(-1, token_pooling.shape[-1])[image_features_mask.view(-1)]

            # Finally apply the connector and add to input embeddings
            image_features = self.connector(vit_features_flat, vit_features_to_flat_mask)
            image_features = image_features.squeeze(1)
            del vit_features_flat

            if self.add_image_pos_ids:
                llm_image_feature = self.add_image_pos_ids(
                    image_features.view(-1, dim),
                    None if subsegment_ids is None else subsegment_ids.view(-1)[is_image_token.view(-1)],
                    image_pos_ids.view(-1, image_pos_ids.shape[-1])[image_pos_ids[:, :, 0].view(-1) >= 0],
                )
            else:
                llm_image_feature = image_features

            if self.config.subpatch_hidden:
                vit_features = self.subpatch_hidden(vit_features)
            # Only the keys see the neighbours; the features fed back into the sequence and
            # cached for generation stay exactly as they were
            subpatch_key_features = vit_features
            if conv_features is not None:
                subpatch_key_features = vit_features + conv_features

            if self.config.add_image_features:
                x.view(-1, dim)[is_image_token.view(-1)] += llm_image_feature.view(-1, dim)
            else:
                x.view(-1, dim)[is_image_token.view(-1)] = llm_image_feature.view(-1, dim)
        else:
            if token_pooling is not None:
                vit_features = image_data.vit_features
                diffusion_weights = image_data.diffusion_weights
                vit_features_mask = token_pooling >= 0
                image_features_mask = torch.any(vit_features_mask, -1)
            else:
                vit_features = None
                image_features_mask = None
                vit_features_mask = None
            subpatch_key_features = vit_features
            image_features = image_data.image_features0
            image_pos_ids = image_data.image_pos_ids

        valid_point_labels = point_labels[:, :, -1] >= 0
        point_labels_flat = point_labels[valid_point_labels]
        if token_pooling is not None:
            n_patches, n_subpatches = token_pooling.shape[1:]
            assert segmentation_labels is not None
            grounding_tokens = self.__cache["grounding_tokens"].to(dev)
            is_grounding_token = input_ids[:, :, None] == grounding_tokens[None, None, :]

            # Identify different kinds of grounding tokens
            # The last kind, <|CORRESPONDING_PATCH|>, is never rendered or generated
            is_point_patch, is_point_subpatch, is_point_loc, is_seg_mask, is_center_patch, _ = (
                torch.unbind(is_grounding_token, -1))
            is_patch = is_point_patch | is_center_patch

            if not doing_inference:
                # For each token, its fine-grained `PatchLabel` type, or -1 if its not a patch
                patch_kind = torch.full([batch_size, seq_len], fill_value=-1, dtype=torch.long, device=dev)
                patch_kind[is_patch] = point_labels[:, :, -1][valid_point_labels]
        else:
            n_patches, n_subpatches = 0, 0
            empty = torch.zeros([batch_size, seq_len], dtype=torch.bool, device=dev)
            is_patch = is_point_subpatch = is_point_loc = is_seg_mask = is_center_patch = empty

        # Offsets to use when indexing into flattened image feature tensors
        if image_data is not None:
            image_token_offsets_sparse = image_data.image_token_offset
        else:
            num_image_tokens = image_features_mask.sum(-1)
            image_token_offsets_sparse = torch.cumsum(num_image_tokens[:-1], 0)
            image_token_offsets_sparse = F.pad(image_token_offsets_sparse, [1, 0])

        if point_labels is not None and image_features is not None:
            # Embed point patches into the subsequence tokens
            # This take a bit tricky indexing we only have the ragged image features
            ix = (point_labels[:, :, 0] + image_token_offsets_sparse[:, None])
            if doing_inference:
                after_patch = (
                    (past_input_ids == self.point_patch_id)
                    | (past_input_ids == self.center_point_id)
                ) & (point_labels[:, :, -1] >= 1)
                ix = ix[after_patch]
            else:
                ix = ix[point_labels[:, :, -1] >= 1]
                after_patch = F.pad((patch_kind > PointLabel.stop_pointing)[:, :-1], [1, 0])
            x = x.clone()
            x.view(-1, dim)[after_patch.view(-1)] += image_features[ix].view(-1, dim)

            # Embed subpatch selections into the point locations tokens
            ix = torch.concatenate([
                batch_idx[:, None, None].expand(batch_size, point_labels.shape[1], 1),
                point_labels[:, :, :2]
            ], -1).view(-1, 3)

            if doing_inference:
                ix = ix[(past_input_ids == self.point_subpatch_id).view(-1)]
                after_subpatch = (past_input_ids == self.point_subpatch_id)
            else:
                ix = ix[point_labels[:, :, 1].view(-1) >= 0]
                after_subpatch = F.pad(is_point_subpatch[:, :-1], [1, 0])

            subpatch_features = vit_features[ix.unbind(-1)]
            subpatch_features = self.build_subpatch_embeddings(subpatch_features)
            x = x.clone()
            x.view(-1, dim)[after_subpatch.view(-1)] += subpatch_features.view(-1, dim)

            if self.build_location_embeddings is not None:
                if doing_inference:
                    locs = point_labels[(past_input_ids == self.point_loc_id).view(-1), 0, 2]
                    after_loc = (past_input_ids == self.point_loc_id)
                else:
                    # Scatter the location labels onto their `<|POINT_LOC|>` token positions before
                    # shifting, so mask and values stay aligned. `<|POINT_LOC|>` is the last token of
                    # a grounding block, so unlike the patch/subpatch shifts this one targets a
                    # position *outside* the block, which truncation can cut away. Shifting the
                    # values alongside the mask drops that location instead of misaligning the two.
                    locs_at_tok = point_labels.new_full(is_point_loc.shape, -1)
                    locs_at_tok[is_point_loc] = point_labels_flat[point_labels_flat[:, 2].view(-1) >= 0, 2]
                    locs_at_tok = F.pad(locs_at_tok[:, :-1], [1, 0], value=-1)
                    after_loc = locs_at_tok >= 0
                    locs = locs_at_tok[after_loc]
                loc_features = self.build_location_embeddings(locs)
                x = x.clone()
                x.view(-1, dim)[after_loc.view(-1)] += loc_features.view(-1, dim)

        num_masks = is_seg_mask.sum(-1)
        n_queries = num_masks.amax()
        if not doing_inference:
            # Handles a case where micro-batch splitting leaves unneeded padding
            segmentation_labels = segmentation_labels[:, :n_queries].contiguous()
        has_segmentation = num_masks > 0
        if doing_inference:
            segment_query_mask = has_segmentation[:, None]
        else:
            segment_query_mask = torch.arange(n_queries, device=num_masks.device).unsqueeze(0) < num_masks.unsqueeze(1)

        if not self.config.llm.rope or self.config.llm.normalize_input_embeds:
            raise NotImplementedError()

        x = self.transformer.emb_drop(x)
        attn_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = (
            [] if use_cache else None
        )
        all_hidden_states = []
        if labels is not None:
            response_mask = loss_masks > 0
        else:
            response_mask = None
        drop_mask = response_mask
        for block_idx, block in enumerate(self.transformer.blocks):
            layer_past = None if past_key_values is None else past_key_values[block_idx]
            x, cache = block(
                x,
                attention_bias=attention_mask,
                position_ids=position_ids,
                drop_mask=drop_mask,
                layer_past=layer_past,
                use_cache=use_cache,
            )
            if attn_key_values is not None:
                assert cache is not None
                attn_key_values.append(cache)

        x_norm = self.x_norm(x)
        max_image_pos_id = 0 if image_pos_ids.numel() == 0 else image_pos_ids.max() + 1
        pos_scale = None
        if self.config.pointer_rotary_max_pos and max_image_pos_id > self.config.pointer_rotary_max_pos:
            pos_scale = self.config.pointer_rotary_max_pos / float(max_image_pos_id)

        # Build the image keys, or get them from the cache
        if image_data is not None:
            patch_k, subpatch_k, loc_k = image_data.patch_k, image_data.subpatch_k, image_data.loc_k
            patch_k_mask = image_data.patch_k_mask
        else:
            patch_k_flat = self.patch_k(x_norm.view(-1, dim)[is_image_token.view(-1)])
            if self.patch_rotary is not None:
                image_pos_ids_flat = image_pos_ids.view(-1, image_pos_ids.shape[-1])[(image_pos_ids[:, :, 0] >= 0).view(-1)]
                patch_k_flat = self.patch_rotary(patch_k_flat, image_pos_ids_flat, max_len=max_image_pos_id,
                                                 pos_scale=pos_scale)
            patch_k = torch.zeros([batch_size, image_features_mask.shape[1], patch_k_flat.shape[-1]], dtype=x.dtype, device=dev)
            patch_k.view(-1, patch_k_flat.shape[-1])[image_features_mask.flatten()] = patch_k_flat.to(dtype=x.dtype)

            patch_k_mask = (token_pooling >= 0).clone()
            patch_k_mask.view(-1, n_subpatches)[image_features_mask.view(-1)] &= (
                is_indexable_image_token.view(-1)[is_image_token.view(-1)])[:, None]
            if isinstance(self.subpatch_loc_k, MlpMerge):
                x_for_subpatch = x_norm.view(-1, dim)[is_image_token.view(-1)]
                x_for_subpatch = build_dense(image_features_mask, x_for_subpatch, val=0)
                subpatch_k = self.subpatch_loc_k(subpatch_key_features, torch.unsqueeze(x_for_subpatch, 2))
            else:
                subpatch_k = self.subpatch_loc_k(subpatch_key_features)
            if self.config.support_segmentation:
                subpatch_k, loc_k = torch.split(subpatch_k, [
                    self.config.point_query_dims[1], self.config.point_query_dims[2]*self.n_locations], -1)
                loc_k = loc_k.reshape(batch_size, n_patches, n_subpatches, self.n_locations, self.config.point_query_dims[2])
            else:
                loc_k = None

        # Build patch logits [n_patch_tokens, n_patches+1]
        patch_q_flat = self.patch_q(x_norm.view(-1, dim)[is_patch.view(-1)])

        if self.config.end_of_points_class == "from_q":
            patch_q_flat, eop_logit = patch_q_flat[..., :-1], patch_q_flat[..., -1]
        else:
            eop_logit = None

        joint_batch_ix = torch.repeat_interleave(batch_idx, is_patch.sum(-1))

        mask_patches = self.config.mask_patches
        if self.patch_rotary or mask_patches:
            # col 4 is the pre-computed rotary source id (formatter for training, carried in the
            # generate loop for inference); jitter/center_patch points are already skipped there.
            if doing_inference:
                previous_patch_id = torch.clip(point_labels[is_patch.view(-1), 0, 4], min=0)
            elif patch_q_flat.shape[0] == 0:
                previous_patch_id = torch.zeros([0], dtype=torch.long, device=dev)
            else:
                previous_patch_id = torch.clip(point_labels[:, :, 4][valid_point_labels], min=0)

            if self.patch_rotary:
                rotate_by = image_pos_ids[joint_batch_ix, previous_patch_id]
                patch_q_flat = self.patch_rotary(patch_q_flat,  rotate_by, max_len=max_image_pos_id, pos_scale=pos_scale)

        counts = is_patch.view(batch_size, -1).sum(-1)
        patch_q_mask = torch.arange(counts.max(), device=dev).unsqueeze(0) < counts.unsqueeze(1)

        if self.config.end_of_points_class == "from_key":
            point_patch_k = self.add_no_point_class_embed(patch_k)
        else:
            point_patch_k = patch_k

        if self.config.use_grouped_mm:
            joint_patch_logits = _grouped_mm(patch_q_flat, point_patch_k, torch.cumsum(counts, 0).to(dtype=torch.int32))
        else:
            patch_q = build_dense(patch_q_mask, patch_q_flat, 0)
            joint_patch_logits = torch.einsum("bqd,bkd->bqk", patch_q, point_patch_k)
            joint_patch_logits = joint_patch_logits.flatten(0, 1)[patch_q_mask.view(-1)]
            joint_patch_logits = joint_patch_logits / math.sqrt(patch_k.shape[-1])

        mask = torch.any(patch_k_mask, -1)

        if subsegment_ids is not None:
            # Mask out patches in images from different examples
            patch_subegments = torch.zeros(patch_q_mask.shape, device=dev, dtype=subsegment_ids.dtype)
            patch_subegments.view(-1)[patch_q_mask.view(-1)] = subsegment_ids.view(-1)[is_patch.view(-1)]

            image_subsegment = torch.zeros([batch_size, image_features_mask.shape[1]], device=dev, dtype=subsegment_ids.dtype)
            image_subsegment.view(-1)[image_features_mask.view(-1)] = subsegment_ids.view(-1)[is_image_token.view(-1)]

            patch_example = patch_subegments // EXAMPLE_SUBSEGMENT_INCREMENT
            image_example = image_subsegment // EXAMPLE_SUBSEGMENT_INCREMENT
            same_segment = (patch_example[:, :, None] == image_example[:, None, :])
            mask = mask[:, None] & same_segment
            mask = mask.flatten(0, 1)[patch_q_mask.view(-1)]
        else:
            mask = torch.repeat_interleave(mask, counts, 0)

        if mask_patches and joint_patch_logits.shape[0] > 0:
            # Point patches cannot predict a previous patch token
            candidates = torch.arange(n_patches, device=dev)
            forward_patch = candidates[None, :] >= previous_patch_id[:, None]
            mask = mask & forward_patch

        if self.config.end_of_points_class == "from_key":
            mask = F.pad(mask, [0, 1], value=True)

        joint_patch_logits = torch.where(mask, joint_patch_logits, SMALL_VALUE)
        if eop_logit is not None:
            joint_patch_logits = torch.cat([joint_patch_logits, eop_logit[:, None]], 1)
        elif self.config.end_of_points_class == "zero":
            joint_patch_logits = F.pad(joint_patch_logits, [0, 1])
        elif self.config.end_of_points_class == "constant":
            joint_patch_logits = self.add_no_point_class_embed(joint_patch_logits)

        # The center-point patches can never be end-of-points
        is_center_at_patch = is_center_patch.view(-1)[is_patch.view(-1)]
        joint_patch_logits[is_center_at_patch, -1] = SMALL_VALUE

        # build pointing subpatch logits [n_subpatch_tokens, n_subpatches]
        point_subpatch_q = self.subpatch_q(x_norm.view(-1, dim)[is_point_subpatch.view(-1)])
        flat_ix = batch_idx[:, None] * patch_k.shape[1] + point_labels[:, :, 0]
        if doing_inference:
            subpatch_ix = flat_ix.view(-1)[is_point_subpatch.view(-1)]
        else:
            subpatch_ix = flat_ix.view(-1)[point_labels[:, :, 1].view(-1) >= 0]
        k = subpatch_k.flatten(0, 1)[subpatch_ix]
        point_subpatch_logits = torch.einsum("pd,pcd->pc", point_subpatch_q, k)
        point_subpatch_logits = point_subpatch_logits / math.sqrt(k.shape[-1])

        # build pointing location logits, [n_location_tokens, n_locations]
        flat_ix = flat_ix * n_subpatches + point_labels[:, :, 1]
        if doing_inference:
            loc_ix = flat_ix.view(-1)[is_point_loc.view(-1)]
        else:
            loc_ix = flat_ix.view(-1)[point_labels[:, :, 2].view(-1) >= 0]
        point_loc_q = self.loc_q(x_norm.view(-1, dim)[is_point_loc.view(-1)])
        if self.config.patch_locations_as_classifier:
            point_loc_logits = point_loc_q
        else:
            k = loc_k.flatten(0, 2)[loc_ix]
            point_loc_logits = torch.einsum("pd,pcd->pc", point_loc_q, k)
            point_loc_logits = point_loc_logits / math.sqrt(k.shape[-1])

        subpatch_point_q = self.mask_q(x_norm.view(-1, x.shape[-1])[is_seg_mask.view(-1)])
        tok_q, vit_q, loc_q = torch.split(subpatch_point_q, self.config.point_query_dims, -1)

        if self.config.rotate_segment_q == "to_token":
            if self.patch_rotary is not None and tok_q.shape[0] != 0:
                if doing_inference:
                    rotate_to = point_labels[:, 0, 0][is_seg_mask.view(-1)]
                    rotate_by = image_pos_ids[batch_idx[is_seg_mask.view(-1)], rotate_to]
                else:
                    is_for_mask = (point_labels_flat[:, -1] == PointLabel.region_for_mask).view(-1)
                    rotate_to = point_labels_flat[:, 0][is_for_mask]
                    rotate_by = image_pos_ids[joint_batch_ix[is_for_mask], rotate_to]
                tok_q = self.patch_rotary(tok_q,  rotate_by, max_len=max_image_pos_id, pos_scale=pos_scale)
        elif self.config.rotate_segment_q:
            raise NotImplementedError(self.config.rotate_segment_q)

        if self.config.use_grouped_mm:
            offset = torch.cumsum(num_masks[num_masks > 0], 0).to(dtype=torch.int32)
            tok_scores = _grouped_mm(tok_q, patch_k[has_segmentation], offset)
            vit_scores = _grouped_mm(vit_q, subpatch_k[has_segmentation], offset)
            loc_scores = _grouped_mm(loc_q, loc_k[has_segmentation], offset)
        else:
            q_mask = segment_query_mask[has_segmentation]
            tok_scores = _sparse_to_dense_matmul(tok_q, patch_k[has_segmentation], q_mask)
            vit_scores = _sparse_to_dense_matmul(vit_q, subpatch_k[has_segmentation], q_mask)
            loc_scores = _sparse_to_dense_matmul(loc_q, loc_k[has_segmentation], q_mask)

        segmentation_scores = tok_scores[:, :, None, None] + vit_scores[:, :, :, None] + loc_scores
        if self.mask_affinity is not None and segmentation_scores.shape[0] > 0:
            vit_grid = self.config.vit.image_default_input_size[0] // self.config.vit.image_patch_size
            segmentation_scores = self._diffuse_scores(
                segmentation_scores, segment_query_mask, token_pooling, diffusion_weights,
                vit_grid)

        x = self.transformer.ln_f(x)  # type: ignore

        if output_hidden_states:
            all_hidden_states.append(x)

        if labels is None:
            # Inference or pre-filling, skip computing losses
            segmentation_scores = F.sigmoid(segmentation_scores)
            segment_scores_mask = torch.repeat_interleave(patch_k_mask, num_masks, dim=0)

            if last_logits_only:
                if append_last_valid_logits is not None:
                    last_valid_output = x[batch_idx, append_last_valid_logits.to(x.device)]
                    x = last_valid_output.unsqueeze(1)
                else:
                    x = x[:, -1, :].unsqueeze(1)
            logits = self._compute_logits(x)
            if doing_prefilling:
                image_data = ImageCache(
                    # keys for future point/mask queries
                    patch_k=patch_k,
                    subpatch_k=subpatch_k,
                    loc_k=loc_k,
                    patch_k_mask=patch_k_mask,

                    # Image data for embedding future grounding tokens
                    vit_features=vit_features,
                    diffusion_weights=diffusion_weights,
                    token_pooling=token_pooling,
                    image_pos_ids=image_pos_ids,
                    image_features0=image_features,
                    image_token_offset=image_token_offsets_sparse,
                )
            return MolmoPointDev2Output(
                logits=logits,
                image_data_cache=image_data,
                segmentation_scores=segmentation_scores,
                segmentation_scores_mask=segment_scores_mask,
                point_subpatch_logits=point_subpatch_logits,
                patch_logits=joint_patch_logits,
                point_loc_logits=point_loc_logits,
                attn_key_values=attn_key_values,
                hidden_states=None,
            )

        metrics = {}
        total_loss = 0

        # token loss
        x = x.view(-1, x.shape[-1])
        if response_logits_only:
            x = x[response_mask.view(-1)]
        token_logits = self._compute_logits(x)

        if self.config.mask_after_eop:
            is_eop = patch_kind == PointLabel.stop_pointing
            is_non_eop = patch_kind > PointLabel.stop_pointing
            if response_logits_only:
                is_eop = is_eop[response_mask]
                is_non_eop = is_non_eop[response_mask]
            else:
                is_eop = is_eop.view(-1)
                is_non_eop = is_non_eop.view(-1)
            mask = self._grounding_token_mask(dev)
            token_logits[is_non_eop[:, None] & ~mask[None, :]] = SMALL_VALUE
            token_logits[is_eop[:, None] & mask[None, :]] = SMALL_VALUE

        numeric_mask = (self._numerics_mask(dev)
                        if self.config.mm_preprocessor.any_numeric_filler_loss else None)
        loss, loss_metric = self.loss(token_logits, labels, loss_masks, response_logits_only,
                                      numeric_mask=numeric_mask)
        total_loss = loss + total_loss
        metrics.update(loss_metric)

        has_point_loss = (
            (point_labels_flat[:, -1] == PointLabel.patch) |
            (point_labels_flat[:, -1] == PointLabel.stop_pointing) |
            (point_labels_flat[:, -1] == PointLabel.center_patch)
        )
        if not self.config.mm_preprocessor.grounding.segmentation_region_loss:
            has_point_loss |= (point_labels_flat[:, -1] == PointLabel.region_for_mask)

        point_patch_logits = joint_patch_logits[has_point_loss]
        patch_labels = torch.where(
            point_labels_flat[:, -1] == PointLabel.stop_pointing,
            n_patches,
            torch.where(has_point_loss, point_labels_flat[:, 0], -1)
        )

        is_patch_target = (
            (labels == self.point_patch_id)
            | (labels == self.center_point_id)
        )
        is_patch_with_point_loss = torch.zeros_like(is_patch)
        is_patch_with_point_loss[is_patch_target] = has_point_loss
        row_weights = point_labels_flat[:, 3].to(loss_masks.dtype)
        patch_row_weights = point_row_weights(row_weights, loss_masks.view(-1)[is_patch_target.view(-1)])

        for name, logits, labels, mask in [
            ("patch", point_patch_logits, patch_labels, is_patch_with_point_loss),
            ("subpatch", point_subpatch_logits, point_labels_flat[:, 1], labels == self.point_subpatch_id),
            ("loc", point_loc_logits, point_labels_flat[:, 2], labels == self.point_loc_id)
        ]:
            if name == "patch":
                weights = patch_row_weights[has_point_loss]
            else:
                weights = point_row_weights(
                    row_weights[labels.view(-1) >= 0], loss_masks.view(-1)[mask.view(-1)])
            labels = labels.view(-1)[labels.view(-1) >= 0]

            # Note autocast will up-cast to float32 for us
            losses = F.cross_entropy(logits, labels, reduction='none')
            loss = torch.dot(losses, weights.float())
            total_loss = total_loss + loss
            acc = torch.argmax(logits, dim=-1).eq(labels).float()
            metrics[f"{name}_loss"] = loss, weights.sum()
            metrics[f"{name}_acc"] = torch.dot(acc, weights), weights.sum()

        # point region losses
        is_region_row = PointLabel.is_region(point_labels_flat[:, -1])
        region_patch_logits = joint_patch_logits[is_region_row]
        if patch_regions is not None and region_patch_logits.shape[0] > 0:
            patch_regions = patch_regions.flatten(0, 1)[torch.any(patch_regions >= 0, -1).view(-1)]
            positive = F.pad(patch_regions == 1, [0, 1], value=False)
            valid = F.pad(patch_regions >= 0, [0, 1], value=True)
            with torch.autocast(enabled=False, device_type=dev.type):
                region_patch_logits = region_patch_logits.float()
                denom = torch.logsumexp(torch.where(valid, region_patch_logits, SMALL_VALUE), -1)
                num = torch.logsumexp(torch.where(positive, region_patch_logits, SMALL_VALUE), -1)
                if self.config.weighted_region_loss:
                    region_loss = torch.dot(denom - num, patch_row_weights[is_region_row].float())
                else:
                    has_loss = patch_row_weights[is_region_row] != 0
                    region_loss = torch.where(has_loss, denom - num, 0).sum()
            selected_ix = torch.arange(len(positive), device=dev), torch.argmax(region_patch_logits, -1)
            metrics["region_patch_loss"] = region_loss, len(patch_regions)
            metrics["region_patch_acc"] = positive[selected_ix].float().sum(), len(patch_regions)
            total_loss = total_loss + region_loss
        else:
            z = torch.zeros((), device=dev, dtype=torch.float)
            metrics["region_patch_loss"] = z, 0
            metrics["region_patch_acc"] = z, 0
            total_loss = total_loss + region_patch_logits.sum() * 0

        # segment mask loss
        if segmentation_labels is not None and torch.any(is_seg_mask):
            flat_labels = segmentation_labels.view(-1)[(segmentation_labels.view(-1) >= 0)]
            counts = (segmentation_labels >= 0).flatten(2, 4).sum(-1).view(-1)
            counts = counts[counts > 0]
            segment_scores_mask = segmentation_labels[has_segmentation].flatten(0, 1)[q_mask.view(-1)][..., 0] >= 0
            flat_scores = segmentation_scores.view(-1, self.config.patch_location**2)[segment_scores_mask.view(-1)].view(-1)
            seg_loss, losses = self.seg_loss_fn(flat_scores, flat_labels, counts.view(-1), loss_masks.view(-1)[is_seg_mask.view(-1)])
            total_loss = total_loss + seg_loss
            metrics.update(losses)
        else:
            z = torch.zeros((), device=dev, dtype=torch.float)
            metrics["loss_focal"] = z, 0
            metrics["loss_dice"] = z, 0
            metrics["segmentation_iou"] = z, 0
            total_loss = total_loss + segmentation_scores.sum()*0
            if diffusion_weights is not None:
                # `_diffuse_scores` is the only consumer of these weights and it is skipped when
                # the batch has no masks, so `MaskAffinity` would run in the forward and receive
                # no gradient. FSDP reduces per parameter, so a rank that skips it goes out of
                # step with the ranks that did not, and the collectives hang.
                total_loss = total_loss + diffusion_weights.sum()*0

        return MolmoPointDev2Output(
            loss=total_loss, logits=token_logits, metrics=metrics,
            attn_key_values=None, hidden_states=None
        )

    def _grounding_token_mask(self, device):
        if "gt_mask" in self.__cache:
            return self.__cache["gt_mask"].to(device)
        else:
            n_voc = self.config.llm.vocab_size + 128
            gt_mask = torch.zeros([n_voc], device=device, dtype=torch.bool)
            gt_mask[self.__cache["grounding_tokens"].to(device=device)] = True
            return gt_mask

    def _numerics_mask(self, device):
        """[vocab] mask of the tokens `ANY_NUMERIC_TOKEN` targets can be"""
        if "numerics_mask" not in self.__cache:
            n_voc = self.config.llm.vocab_size + 128
            numerics_mask = torch.zeros([n_voc], dtype=torch.bool)
            numerics_mask[torch.from_numpy(numeric_token_ids(self.config.build_tokenizer()))] = True
            self.__cache["numerics_mask"] = numerics_mask.to(device)
        return self.__cache["numerics_mask"].to(device)

    def generate(
        self,
        batch,
        max_steps: int = 10,
        beam_size: int = 1,
        per_node_beam_size: Optional[int] = None,
        sampler: Optional[Sampler] = None,
        min_steps: Optional[int] = None,
        final_sequence_scorer: Optional[FinalSequenceScorer] = None,
        constraints: Optional[List[Constraint]] = None,
        is_distributed: bool=False,
        min_points: int = None
    ) -> OLMoGenerateOutput:
        if beam_size != 1:
            raise NotImplementedError()

        input_ids: torch.LongTensor = batch["input_ids"]
        dev = input_ids.device
        attention_mask: Optional[torch.Tensor] = batch.get("attention_mask")
        image_args = dict(
            images=batch.get("images"),
            image_masks=batch.get("image_masks"),
            token_pooling=batch.get("token_pooling"),
            image_pos_ids=batch.get("image_pos_ids"),
            vit_patch_grids=batch.get("vit_patch_grids"),
            patch_pos_ids=batch.get("patch_pos_ids"),
            query_masks=batch.get("query_masks"),
            depth_patches=batch.get("depth_patches"),
        )
        grounding_token_mask = self._grounding_token_mask(dev)
        batch_size = input_ids.shape[0]
        # P(no more points) at each element's first EoP-capable patch token, kept for the caller.
        first_no_point_probs: List[Optional[float]] = [None for _ in range(batch_size)]
        last_patch: List[Optional[int]] = [None for _ in range(batch_size)]
        # patches the current point list has emitted, for `continuation_stop_novel_mass`
        emitted: List[set] = [set() for _ in range(batch_size)]
        llm_cfg = self.config.llm

        beam_search = BeamSearch(
            llm_cfg.build_tokenizer().eos_token_id,
            max_steps=max_steps,
            beam_size=beam_size,
            per_node_beam_size=per_node_beam_size,
            sampler=sampler,
            min_steps=min_steps,
            final_sequence_scorer=final_sequence_scorer,
            constraints=constraints,
            distributed_model=is_distributed
        )

        # Validate inputs.
        batch_size, seq_len = input_ids.shape
        mask_len = seq_len + max_steps if llm_cfg.use_position_ids else seq_len
        position_ids: Optional[torch.Tensor] = None
        next_pos: Optional[torch.Tensor] = None
        append_last_valid_logits: Optional[torch.Tensor] = None
        image_data = None
        if llm_cfg.use_position_ids:
            if attention_mask is None:
                attention_mask = input_ids != -1
                append_last_valid_logits = attention_mask.long().sum(dim=-1) - 1
                attention_mask = torch.cat(
                    [attention_mask, attention_mask.new_ones((batch_size, max_steps))],
                    dim=1,
                )
            # Prefer batch-provided positions (required for correct M-RoPE geometry).
            # Do not rebuild from cumsum — that destroys image (t,h,w) structure.
            if llm_cfg.use_multimodal_rope:
                position_ids = batch.get("position_ids")
                assert position_ids is not None, (
                    "use_multimodal_rope needs position_ids in the batch to generate; "
                    "the preprocessor builds them from the image grids"
                )
            elif "position_ids" in batch and batch["position_ids"] is not None:
                position_ids = batch["position_ids"]
            else:
                valid = input_ids != -1
                position_ids = torch.clamp(
                    torch.cumsum(valid.to(torch.int32), dim=-1) - 1,
                    min=0,
                )
                if llm_cfg.mrope_section is not None:
                    position_ids = position_ids.unsqueeze(-1).expand(-1, -1, 3).contiguous()
            if llm_cfg.use_multimodal_rope:
                assert position_ids.ndim == 3 and position_ids.shape[1] == 3, (
                    "use_multimodal_rope expects position_ids shaped [batch, 3, seq_len], "
                    f"got {tuple(position_ids.shape)}"
                )
                next_pos = position_ids.amax(dim=-1, keepdim=True) + 1
            elif position_ids.dim() == 3:
                assert position_ids.shape[-1] == 3, (
                    "Molmo3 tiled M-RoPE expects position_ids shaped [batch, seq_len, 3], "
                    f"got {tuple(position_ids.shape)}"
                )
                next_pos = position_ids.amax(dim=(1, 2), keepdim=True) + 1
            else:
                next_pos = position_ids.amax(dim=-1, keepdim=True) + 1
        if attention_mask is not None:
            assert attention_mask.shape == (batch_size, mask_len)

        tokens_generated = 0
        batch_segmentations = [[] for _ in range(batch_size)]
        batch_seg_anchors = [[] for _ in range(batch_size)]
        point_target_ids = [[] for _ in range(batch_size)]
        last_patch_token = [None for _ in range(batch_size)]

        if "token_pooling" in batch:
            n_patches, n_subpatches = batch["token_pooling"].shape[1:3]

        def flatten_past_key_values(
            past_key_values: List[Tuple[torch.Tensor, torch.Tensor]],
        ) -> Dict[str, torch.Tensor]:
            out = {}
            for i, (key, value) in enumerate(past_key_values):
                out[f"past_key_{i}"] = key
                out[f"past_value_{i}"] = value
            return out

        def unflatten_past_key_values(
            past_key_values: Dict[str, torch.Tensor],
        ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
            out = []
            for i in range(self.config.llm.n_layers):
                past_key = past_key_values[f"past_key_{i}"]
                past_value = past_key_values[f"past_value_{i}"]
                out.append((past_key, past_value))
            return out

        def step(
            last_predictions: torch.Tensor, state: Dict[str, torch.Tensor]
        ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            nonlocal tokens_generated
            nonlocal next_pos
            nonlocal image_data
            attention_mask = state.get("attention_mask")

            if tokens_generated > 0:
                point_labels = state["point_labels"]
                segmentation_labels = state["segmentation_labels"]

                past_key_values = unflatten_past_key_values(state)
                input_ids = last_predictions.unsqueeze(1)
                if attention_mask is not None:
                    group_size = input_ids.shape[0]
                    attention_mask = torch.cat((attention_mask, attention_mask.new_ones((group_size, 1))), dim=-1)
                    _input_mask = attention_mask[:, None, None, :]
                else:
                    _input_mask = None
                if llm_cfg.use_position_ids:
                    # amax-based next position — safe with -1 pad (unlike [:, -1:] + 1).
                    if llm_cfg.use_multimodal_rope:
                        step_pos = next_pos
                    elif next_pos.dim() == 3:
                        step_pos = next_pos.expand(-1, 1, 3)
                    else:
                        step_pos = next_pos
                    _, *last_dims = step_pos.size()
                    _position_ids = (
                        step_pos.unsqueeze(1)
                        .expand(batch_size, beam_size, *last_dims)
                        .reshape(batch_size * beam_size, *last_dims)
                    )
                    next_pos = next_pos + 1
                else:
                    _position_ids = None
                _image_args = {}
                _append_last_valid_logits = None
            else:
                point_labels = batch.get("point_labels")
                segmentation_labels = batch.get("segmentation_labels")

                input_ids = state["input_ids"]
                # We assume don't prefill half-way through a point a sequence
                # FIXME we should at least have an assert to check
                past_key_values = None
                _image_args = image_args
                _position_ids = position_ids
                _append_last_valid_logits = append_last_valid_logits
                # Let forward() build the mask internally (handles bidir attention)
                _input_mask = None

            tokens_generated += 1
            output: MolmoPointDev2Output = self(
                input_ids,
                attention_mask=_input_mask,
                position_ids=_position_ids,
                past_key_values=past_key_values,
                use_cache=True,
                last_logits_only=True,
                append_last_valid_logits=_append_last_valid_logits,
                image_data=image_data,
                point_labels=point_labels,
                segmentation_labels=segmentation_labels,
                past_input_ids=state.get("past_input_ids"),
                **_image_args
            )
            if tokens_generated == 1:
                # Cache image data in case we need compute token logits
                image_data = output.image_data_cache
                if "token_pooling" in _image_args:
                    sh = _image_args["token_pooling"].shape
                    # Labels that track the last mask/point generated
                    segmentation_labels = torch.zeros(
                        [batch_size, 1, sh[1], sh[2], self.n_locations],
                        device=dev, dtype=torch.float
                    )
                    point_labels = torch.full(
                        [batch_size, 1, 6], fill_value=-1,
                        device=dev, dtype=torch.long
                    )

            # Create new state.
            state = flatten_past_key_values(output.attn_key_values)
            on_patch, on_subpatch, on_loc, on_mask, = 0, 0, 0, 0

            # Read the stop probability before the blocks below rewrite that logit. Match it to
            # the rule in force, so a 0.5 threshold reproduces the unforced decision.
            if output.patch_logits is not None and output.patch_logits.shape[0]:
                logits = output.patch_logits.float()
                bias = self.config.keep_pointing_bias
                if bias == 0:
                    # Rule is a 0.5 cut on total patch mass, so EoP's share is the statistic.
                    stop_prob = F.softmax(logits, dim=-1)[:, -1]
                else:
                    # Argmax rule: only the best patch competes with EoP. Right boundary, but a
                    # poorer presence estimate -- the other patches' mass drops out.
                    margin = (logits[:, :-1].max(dim=-1).values - logits[:, -1]
                              + (bias if bias is not None else 0.0))
                    stop_prob = torch.sigmoid(-margin)
                no_point_prob = stop_prob.detach().cpu().tolist()
            else:
                no_point_prob = []

            if self.config.keep_pointing_bias is not None and output.patch_logits.shape[0]:
                if min_points:
                    for b_id, tgt in enumerate(point_target_ids):
                        if (len(tgt) // 2) < min_points:
                            output.patch_logits[b_id, -1] = -100000
                        else:
                            output.patch_logits[b_id, -1] = 100000
                else:
                    if self.config.keep_pointing_bias == 0:
                        log_probs = F.log_softmax(output.patch_logits, dim=-1)
                        any_patch_prob = torch.exp(torch.logsumexp(log_probs[:, :-1], dim=-1))
                        should_be_point = any_patch_prob > 0.5
                        if self.config.continuation_stop_argmax:
                            # one row per batch entry on a patch token, in batch order
                            is_continuation = torch.tensor(
                                [input_id == self.point_patch_id and last_patch[b_id] is not None
                                 for b_id, input_id in enumerate(input_ids[:, 0].cpu())
                                 if input_id in [self.point_patch_id, self.center_point_id]],
                                dtype=torch.bool, device=should_be_point.device)
                            # rows also cover prompt points on the prefill step; keep the mass rule there
                            if is_continuation.shape == should_be_point.shape:
                                should_be_point &= ~is_continuation
                                if self.config.continuation_stop_novel_mass:
                                    rows = [b_id for b_id, input_id in enumerate(input_ids[:, 0].cpu())
                                            if input_id in [self.point_patch_id, self.center_point_id]]
                                    for row, b_id in enumerate(rows):
                                        if is_continuation[row] and emitted[b_id]:
                                            novel_mass_stop(output.patch_logits[row], emitted[b_id])
                        output.patch_logits[should_be_point, -1] = -100000
                    else:
                        output.patch_logits[:, -1] -= self.config.keep_pointing_bias

            for b_id, input_id in enumerate(input_ids[:, 0].cpu()):
                if input_id in [self.point_patch_id, self.center_point_id]:
                    last_patch_token[b_id] = int(input_id)
                    # A center patch has its EoP logit masked out in forward(), so its no-point
                    # probability is meaningless -- skip it.
                    can_be_eop = input_id != self.center_point_id
                    is_first = can_be_eop and first_no_point_probs[b_id] is None
                    if is_first:
                        first_no_point_probs[b_id] = no_point_prob[on_patch]
                    if not can_be_eop or (is_first and self.config.force_first_point):
                        # Cannot (or must not) predict EoP here
                        ix = torch.argmax(output.patch_logits[on_patch, :-1])
                    else:
                        ix = torch.argmax(output.patch_logits[on_patch])
                        if (self.config.eop_on_unsorted_patch and input_id == self.point_patch_id
                                and ix != n_patches and last_patch[b_id] is not None
                                and ix < last_patch[b_id]):
                            ix = torch.tensor(n_patches)
                    if input_id == self.point_patch_id:
                        last_patch[b_id] = None if ix == n_patches else int(ix)
                        if ix == n_patches:
                            emitted[b_id] = set()
                        else:
                            emitted[b_id].add(int(ix))
                    if ix == n_patches:
                        point_labels[b_id, 0, :] = 0  # reset patch labels
                        point_labels[b_id, 0, -1] = -1
                        output.logits[b_id, :, grounding_token_mask] = SMALL_VALUE
                    else:
                        point_labels[b_id, 0, 0] = ix
                        point_labels[b_id, 0, -1] = PointLabel.patch
                        if input_id == self.point_patch_id:
                            # only patch_id rotates future tokens (pointing chain)
                            point_labels[b_id, 0, 4] = ix
                        output.logits[b_id, :, ~grounding_token_mask] = SMALL_VALUE
                    on_patch += 1
                elif input_id == self.seg_mask_id:
                    segmentation_labels[b_id, 0] = torch.where(
                        output.segmentation_scores_mask[on_mask, :, :, None],
                        output.segmentation_scores[on_mask], -1
                    )
                    batch_segmentations[b_id].append(segmentation_labels[b_id, 0])
                    # The patch id the preceding <|POINT_PATCH|> chose; identifies the image
                    batch_seg_anchors[b_id].append(int(point_labels[b_id, 0, 0]))
                    on_mask += 1
                elif input_id == self.point_subpatch_id:
                    ix = torch.argmax(output.point_subpatch_logits[on_subpatch])
                    point_labels[b_id, 0, 1] = ix
                    on_subpatch += 1
                    output.logits[b_id, :, self.point_loc_id] = 100000
                elif input_id == self.point_loc_id:
                    ix = torch.argmax(output.point_loc_logits[on_loc])
                    point_labels[b_id, 0, 2] = ix
                    on_loc += 1
                    point_target_ids[b_id].append(point_labels[b_id, 0][:3].cpu().numpy())
                    if (self.config.forbid_repeated_center_patch
                            and last_patch_token[b_id] == self.center_point_id):
                        output.logits[b_id, :, self.center_point_id] = SMALL_VALUE
                else:
                    # These tokens can only be predicted after PATCH token
                    output.logits[b_id, :, self.seg_mask_id] = SMALL_VALUE
                    output.logits[b_id, :, self.point_subpatch_id] = SMALL_VALUE
                    output.logits[b_id, :, self.point_loc_id] = SMALL_VALUE

            # Never trained to be emitted
            output.logits[:, :, self.corresponding_patch_id] = SMALL_VALUE

            if attention_mask is not None:
                state["attention_mask"] = attention_mask
            state["point_labels"] = point_labels
            state["segmentation_labels"] = segmentation_labels
            state["past_input_ids"] = input_ids[:, -1:]

            log_probs = F.log_softmax(output.logits[:, -1, :], dim=-1)
            return log_probs, state

        initial_preds = input_ids.new_zeros((batch_size,))  # This is arbitrary, we won't use this.
        state: dict[str, torch.Tensor] = {"input_ids": input_ids}
        if attention_mask is not None:
            state["attention_mask"] = attention_mask

        # Collect predicted points
        with torch.inference_mode():
            token_ids, scores = beam_search.search(initial_preds, state, step)
        return MolmoPointDevGenerateOutput(
            token_ids=token_ids,  # type: ignore[arg-type]
            scores=scores,  # type: ignore[arg-type]
            token_target_ids=point_target_ids,
            segmentation_scores=batch_segmentations,
            segmentation_anchors=batch_seg_anchors,
            first_no_point_probs=first_no_point_probs,
        )
