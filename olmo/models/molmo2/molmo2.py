import logging
import math
from dataclasses import field
from typing import (
    Optional,
    Sequence,
    Tuple,
    Iterator,
    List,
    Dict,
)

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.distributed.fsdp import fully_shard

from olmo import tokenizer
from olmo.config import D
from olmo.data.data_formatter import DataFormatter
from olmo.data.dynamic_packer import EXAMPLE_SUBSEGMENT_INCREMENT
from olmo.models.model import (
    FSDPWrapStrategy,
    OLMoOutput,
    OLMoGenerateOutput,
    ModelBase,
)
from olmo.models.model_config import BaseModelConfig
from olmo.models.molmo2.example_preprocessor import \
    Molmo2PreprocessorConfig
from olmo.models.molmo2.grounding_formatter import GroundingPreprocessor
from olmo.nn.beam_search import BeamSearch, Constraint, FinalSequenceScorer, Sampler
from olmo.nn.image_vit import ResidualAttentionBlock, VisionTransformer
from olmo.nn.llm import LlmConfig, Llm, OLMoBlock, AttentionType
from olmo.nn.vision_backbone import MolmoVisionBackbone, MolmoVisionBackboneConfig
from olmo.preprocessing.multimodal_collator import MMCollator
from olmo.tokenizer import get_special_token_ids
from olmo.torch_util import BufferCache, get_default_device, build_block_mask

log = logging.getLogger(__name__)


class Molmo2Config(BaseModelConfig, name="video_olmo"):
    """VideoOlmo model configuration"""

    data_formatter: DataFormatter = field(default_factory=DataFormatter)
    """How to prompt the model for different tasks"""

    llm: LlmConfig = field(default_factory=LlmConfig)
    """LLM to use for generation"""

    vision_backbone: Optional[MolmoVisionBackboneConfig] = field(default_factory=MolmoVisionBackboneConfig)
    """Vision embedding module to get image features"""

    mm_preprocessor: Molmo2PreprocessorConfig = field(default_factory=Molmo2PreprocessorConfig)
    """Preprocessor config"""

    bi_directional_attn: Optional[str] = None
    """Allow bidirectional attention for some tokens"""

    shared_low_high_embedding: bool = True

    keep_pointing_bias: float = 0.0
    """Inference-time bias toward generating more points"""

    debug: Optional[str] = None

    @classmethod
    def update_legacy_settings(cls, config: D) -> D:
        # configs saved before `prompt_version` existed were trained on the Molmo2 templates
        molmo2_prompts = "prompt_version" not in config.get("data_formatter", {})
        # Context parallelism was removed
        config.pop("cp_enabled", None)
        config.pop("apply_cp_to_vision_backbone", None)
        if "image_as_video" in config:
            if config.image_as_video is None:
                del config["image_as_video"]
            else:
                raise ValueError()
        config.llm = LlmConfig.update_legacy_settings(config.llm)
        if config.vision_backbone is not None:
            config.vision_backbone = MolmoVisionBackboneConfig.update_legacy_settings(config.vision_backbone)

        if "grounding" not in config["mm_preprocessor"]:
            # Update from LegacyDataFormatter style
            df = config["data_formatter"]
            preprocessor = config["mm_preprocessor"]
            msg_format = df.pop("message_format")
            if msg_format == "qwen3":
                msg_format = "molmo2"
            else:
                raise NotImplementedError(msg_format)
            assert not df.pop("always_start_with_space")
            seconds_decimal_places = df.pop("seconds_decimal_places")
            assert df.pop("format_message_list") is None
            assert not df.pop("p_one_message")
            assert not df.pop("image_last")
            max_images = config["mm_preprocessor"]["image"].pop("max_images")
            max_images = 1 if max_images is None else max_images
            config.mm_preprocessor = Molmo2PreprocessorConfig.build_from_legacy_config(
                config.mm_preprocessor,
                msg_format,
                OmegaConf.structured(GroundingPreprocessor.build(df.pop("pointing_format"), seconds_decimal_places=seconds_decimal_places))
            )
            config.data_formatter = DataFormatter(**df, max_images=max_images)
        else:
            config.mm_preprocessor = Molmo2PreprocessorConfig.update_legacy_settings(config.mm_preprocessor)
            config.data_formatter = DataFormatter.update_legacy_settings(config.data_formatter)
        if molmo2_prompts:
            config.data_formatter.prompt_version = "molmo2"
        return config

    def build_tokenizer(self):
        """Tokenizer this model uses"""
        return self.llm.build_tokenizer()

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
        tokenizer = self.build_tokenizer()
        vit_preprocessor = self.vision_backbone.build_preprocessor(
            pooling_size=self.mm_preprocessor.image.pooling_h)
        return self.mm_preprocessor.build(
            self.data_formatter, tokenizer, vit_preprocessor,
            max_seq_len, for_inference, is_training, include_image,
            use_multimodal_rope=self.llm.use_multimodal_rope,
            mrope_spatial_reset=self.llm.mrope_spatial_reset,
        )

    def build_collator(self, output_shapes, pad_mode: str, include_metadata=True) -> MMCollator:
        """Collators for tensors from the preprocessor produces"""
        return MMCollator(
            get_special_token_ids(self.build_tokenizer()),
            output_shapes,
            include_metadata=include_metadata,
            pad=pad_mode,
        )

    def build_model(self, device=None):
        return Molmo2(self, device)

    @property
    def max_sequence_length(self):
        return self.llm.max_sequence_length

    def post_process(self, batch, generation_outputs, metadata):
        tok = self.build_tokenizer()
        input_tokens = generation_outputs.token_ids[:, 0].detach().cpu().numpy()
        out = []
        for tokens, meta in zip(input_tokens, metadata):
            text = tok.decode(tokens[tokens >= 0])
            out.append(self.mm_preprocessor.grounding.extract_grounding(text, meta["mm_metadata"]))
        return dict(
            messages=out,
            predictions_text=[x.text for x in out],
            predictions=generation_outputs.token_ids[:, 0].detach().cpu().numpy(),
            prompts=batch["input_ids"].detach().cpu().numpy()
        )


class Molmo2(ModelBase):

    def __init__(self, config: Molmo2Config, device=None):
        super().__init__()
        self.config = config
        self.__cache = BufferCache()
        self.transformer: Llm = self.config.llm.build(self.__cache, device)
        self.vision_backbone: Optional[MolmoVisionBackbone] = None
        if self.config.vision_backbone is not None:
            self.vision_backbone = self.config.vision_backbone.build(self.config.llm, device)
        self.special_ids = tokenizer.get_special_token_ids(self.config.build_tokenizer())
        if self.config.bi_directional_attn:
            self.__cache["image_tokens"] = torch.as_tensor([self.special_ids[x] for x in [
                tokenizer.IMAGE_PATCH_TOKEN,
                tokenizer.IM_COL_TOKEN,
                tokenizer.IM_START_TOKEN,
                tokenizer.LOW_RES_IMAGE_START_TOKEN,
                tokenizer.FRAME_START_TOKEN,
                tokenizer.IM_END_TOKEN,
                tokenizer.FRAME_END_TOKEN,
                tokenizer.IMAGE_LOW_RES_TOKEN,
            ]], dtype=torch.long, device=get_default_device())

        if self.config.bi_directional_attn == "within_image":
            if self.config.mm_preprocessor.image:
                assert self.config.mm_preprocessor.image.use_single_crop_start_token
            assert self.config.mm_preprocessor.use_frame_special_tokens
        self._low_res_image_start = self.special_ids[tokenizer.LOW_RES_IMAGE_START_TOKEN]
        self._frame_end = self.special_ids[tokenizer.FRAME_END_TOKEN]
        self._frame_start = self.special_ids[tokenizer.FRAME_START_TOKEN]
        self._image_end_token_id = self.special_ids[tokenizer.IM_END_TOKEN]
        self._image_start_token_id = self.special_ids[tokenizer.IM_START_TOKEN]
        self._image_low_res_id = self.special_ids[tokenizer.IMAGE_LOW_RES_TOKEN]
        self._image_high_res_id = self.special_ids[tokenizer.IMAGE_PATCH_TOKEN]
        self._image_patch_id = self.special_ids[tokenizer.IMAGE_PATCH_TOKEN]
        self._image_col_token_id = self.special_ids[tokenizer.IM_COL_TOKEN]

        tok = self.config.build_tokenizer()
        ids = []
        for k, v in tok.tokenizer.vocab.items():
            if k.startswith("\">"):
                ids.append(v)
        self.end_of_points_tokens = np.array(ids, dtype=np.int64)


    def reset_parameters(self):
        """Re-initialize the weights from scratch"""
        self.transformer.reset_parameters()
        if self.vision_backbone is not None:
            self.vision_backbone.reset_parameters()

    def reset_with_pretrained_weights(self):
        """Re-initialize the weights, possibly loading pretrained weights for the LLM and ViT"""
        self.transformer.reset_with_pretrained_weights()
        if self.vision_backbone is not None:
            self.vision_backbone.reset_with_pretrained_weights()

    def apply_activation_checkpointing(self):
        """Enable activation checkpointing"""
        self.transformer.apply_activation_checkpointing()
        if self.vision_backbone is not None:
            self.vision_backbone.apply_activation_checkpointing()

    def apply_compile(self, **compile_kwargs):
        """Compile the model with `torch.compile`"""
        self.transformer.apply_compile(**compile_kwargs)
        self.vision_backbone.apply_compile(**compile_kwargs)

    def warmup_cache(self, device):
        """Pre-fill the buffer-cache"""
        if self.transformer.blocks[0].rotary_emb is not None:
            self.transformer.blocks[0].rotary_emb.warmup_cache(device)

    def apply_fsdp2(self, llm_mesh=None, vit_mesh=None, **fully_shard_kwargs):
        """Fully shard this model using `fully_shard`

        `llm_mesh` / `vit_mesh` come from `FSDPConfig.llm_sharding` / `vit_sharding` and let the
        two towers be distributed differently (see `ShardMode`); None means `fully_shard`'s
        default full-shard mesh. The connector lives inside the vision backbone, so it follows
        the ViT.
        """
        def kw(mesh):
            return dict(fully_shard_kwargs, mesh=mesh) if mesh is not None else fully_shard_kwargs
        if self.vision_backbone is not None:
            self.vision_backbone.apply_fsdp2(**kw(vit_mesh))
        self.transformer.apply_fsdp2(**kw(llm_mesh))
        fully_shard(self, **kw(llm_mesh))

    def get_fsdp_wrap_policy(self, wrap_strategy: Optional[FSDPWrapStrategy] = None):
        """Get a FSDP1 wrap policy for this model."""
        if wrap_strategy is None:
            return None

        # The 'recurse' mode for the wrap function does not behave like you'd expect.
        # Even if we return False, it may still recurse because PyTorch does what it wants,
        # not what you want. This causes issues when, for example, we want to wrap 'ff_out' (a linear layer)
        # but not other linear layers within a block.
        # So we have to explicitly tell PyTorch which linear layers to wrap, and we also just
        # return True in 'recurse' mode for simplicity.
        size_based_module_to_wrap = {self.transformer.wte}
        if hasattr(self.transformer, "ff_out"):
            size_based_module_to_wrap.add(self.transformer.ff_out)
        if hasattr(self.transformer, "ln_f"):
            size_based_module_to_wrap.add(self.transformer.ln_f)
        if self.vision_backbone is not None:
            size_based_module_to_wrap.add(self.vision_backbone.image_pooling_2d)
            size_based_module_to_wrap.add(self.vision_backbone.image_projector)

        wrap_layer_names = (OLMoBlock, ResidualAttentionBlock, MolmoVisionBackbone, VisionTransformer)

        if wrap_strategy == FSDPWrapStrategy.by_block:

            def fsdp_wrap_fn(module, recurse: bool = True, nonwrapped_numel: int = 0):
                del nonwrapped_numel
                wrap = isinstance(module, wrap_layer_names)
                if recurse:
                    return True
                else:
                    return wrap

            return fsdp_wrap_fn
        elif wrap_strategy == FSDPWrapStrategy.by_block_and_size:

            def fsdp_wrap_fn(module, recurse: bool = True, nonwrapped_numel: int = 0):
                del nonwrapped_numel
                wrap = isinstance(module, wrap_layer_names) or module in size_based_module_to_wrap
                if recurse:
                    return True
                else:
                    return wrap

            return fsdp_wrap_fn

        elif wrap_strategy == FSDPWrapStrategy.size_based:
            from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy

            return size_based_auto_wrap_policy
        else:
            raise NotImplementedError(wrap_strategy)

    def get_connector_parameters(self) -> Iterator[torch.Tensor]:
        parameters = list(self.vision_backbone.get_connector_parameters())
        if self.config.llm.additional_vocab_size:
            parameters.append(self.transformer.wte.new_embedding)
        return parameters

    def get_vit_parameters(self) -> Iterator[torch.Tensor]:
        if self.vision_backbone is None:
            return []
        else:
            return self.vision_backbone.image_vit.parameters()

    def get_llm_parameters(self) -> Iterator[torch.Tensor]:
        if self.config.llm.additional_vocab_size:
            return (
                param for param in self.transformer.parameters() if
                param is not self.transformer.wte.new_embedding
            )
        else:
            return self.llm.parameters()

    def get_parameter_groups(self) -> Dict[str, List[torch.Tensor]]:
        return {
            "llm": list(self.get_llm_parameters()),
            "connector": list(self.get_connector_parameters()),
            "vit": list(self.get_vit_parameters()),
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
        input_ids: torch.LongTensor,
        subsegment_ids: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return a boolean attention mask of shape [batch, 1, attention_mask_len, attention_mask_len]."""
        batch_size, seq_len = input_ids.shape
        dev = input_ids.device

        if padding_mask is None:
            padding_mask = (input_ids != -1)
        attention_mask_len = padding_mask.shape[-1]
        padding_mask = padding_mask[:, None, :]  # [batch, 1, attention_mask_len]

        if "casual_mask" not in self.__cache or self.__cache["casual_mask"].shape[-1] < attention_mask_len:
            self.__cache["casual_mask"] = torch.tril(
                torch.ones(attention_mask_len, attention_mask_len, device=dev, dtype=torch.bool)
            )[None, :, :]
        casual_mask = self.__cache["casual_mask"].to(dev)[:, :attention_mask_len, :attention_mask_len]

        bidir_mask = None
        if self.config.bi_directional_attn == "image_tokens":
            image_tokens = self.__cache["image_tokens"].to(dev)
            c = torch.any(input_ids[:, :, None] == image_tokens[None, None, :], -1)
            bidir_mask = c[:, :, None] & c[:, None, :]
        elif self.config.bi_directional_attn == "within_image":
            is_frame_start = (input_ids == self._frame_start) | (input_ids == self._low_res_image_start)
            frame_id = torch.cumsum(is_frame_start, dim=-1)
            same_frame = frame_id[:, None] <= frame_id[:, :, None]
            image_tokens = self.__cache["image_tokens"].to(dev)
            c = torch.any(input_ids[:, :, None] == image_tokens[None, None, :], -1)
            bidir_mask = (c[:, :, None] & c[:, None, :]) & same_frame
        elif self.config.bi_directional_attn is not None:
            raise NotImplementedError(self.config.bi_directional_attn)

        if bidir_mask is not None:
            if subsegment_ids is not None:
                example_id = subsegment_ids // EXAMPLE_SUBSEGMENT_INCREMENT
                bidir_mask = bidir_mask & (example_id[:, None] == example_id[:, :, None])
            attention_mask = padding_mask & (casual_mask | bidir_mask)
        else:
            attention_mask = padding_mask & casual_mask

        if subsegment_ids is not None:
            subsegment_mask = subsegment_ids.unsqueeze(2) <= subsegment_ids.unsqueeze(1)
            attention_mask = attention_mask & subsegment_mask

        return attention_mask.unsqueeze(1)  # add head dimension → [batch, 1, attn_len, attn_len]

    def forward(
        self,
        input_ids: torch.LongTensor,
        input_embeddings: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        subsegment_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        loss_masks: Optional[torch.Tensor] = None,
        # Image data
        images: Optional[torch.Tensor] = None,
        image_masks: Optional[torch.Tensor] = None,
        token_pooling: Optional[torch.Tensor] = None,
        low_res_token_pooling: Optional[torch.Tensor] = None,
        # Named explicitly rather than left to `**kwargs`: a batch key this signature does not list is
        # dropped without error, which for the patch grids would mean training on `dynamic` data with
        # the fixed-crop code path and no sign of it.
        vit_patch_grids: Optional[torch.Tensor] = None,

        response_logits_only = False,
        past_key_values: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        last_logits_only: bool = False,
        output_hidden_states: Optional[bool] = None,
        append_last_valid_logits: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> OLMoOutput:
        """
        :param input_ids: A tensor of shape `(batch_size, seq_len)`.
        :param input_embeddings: A tensor of shape `(batch_size, seq_len, d_model)` with input
            embeddings. When provided, it is treated as the output of the input embedding layer.
        :param attention_mask: A tensor of shape `(batch_size, seq_len)` that indicates
            which input IDs are masked. A `1` value in the mask means that
            the corresponding input ID should *not* be ignored. A `0` means
            that the corresponding input ID is masked.

            This has the same meaning as the `attention_mask` in HuggingFace's `transformers`
            library.
        :param attention_bias: A tensor of shape `(batch_size, 1, seq_len, seq_len)`,
            `(1, 1, seq_len, seq_len)`, or `(seq_len, seq_len)`. This is used
            to introduce causal or other biases.

            If the tensor is a bool or byte tensor, a `True` or `1` at `attention_bias[:, :, i, j]`
            indicates that the i-th element in the sequence is allowed to attend to the j-th
            element in the sequence.

            If the tensor is a float tensor, it will just be added to the attention
            scores before the softmax.

            The default is causal, which corresponds to a lower-diagonal byte matrix of ones.
        :param past_key_values: Pre-computed keys and values for each attention block.
            Can be used to speed up sequential decoding. The `input_ids` which have
            their past given to this model should not be passed as `input_ids` as they have already been computed.
        :param use_cache: If `True`, return key and value tensors for each block.
        :param last_logits_only: If `True`, only compute the logits for the last token of each sequence.
            This can speed up decoding when you only care about the next token.
        """
        output_hidden_states = output_hidden_states if output_hidden_states is not None else False
        response_mask = (None if loss_masks is None else loss_masks > 0)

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
        dev = input_ids.device

        # Build attention_mask
        if input_ids is not None:
            is_padding_token = input_ids != -1
            input_ids = input_ids * is_padding_token.to(input_ids.dtype)
            if subsegment_ids is not None:
                assert not use_cache, "Subsegment_ids cannot be used with cache."
            if past_key_values is None:
                # Prefill / training: build the full causal + padding + bidir mask
                attention_mask = self._build_attention_mask(input_ids, subsegment_ids, padding_mask=is_padding_token)
                if self.config.llm.attention_type == AttentionType.flex:
                    attention_mask = build_block_mask(attention_mask.squeeze(1), dev)
            else:
                past_length = past_key_values[0][0].size(-2)
                attention_mask = attention_mask[:, :, :, :past_length + 1]
        else:
            assert attention_mask is not None

        if input_embeddings is not None:
            x = input_embeddings
        elif self.config.shared_low_high_embedding:
            x = self.transformer.wte(torch.where(input_ids == self._image_low_res_id, self._image_high_res_id, input_ids))
        else:
            x = self.transformer.wte(input_ids)

        deepstack_image_features: Optional[List[List[torch.Tensor]]] = None
        deepstack_masks: Optional[List[torch.Tensor]] = None
        image_pos_masks: Optional[List[torch.Tensor]] = None
        if images is not None:
            if low_res_token_pooling is None:
                vision_backbone_output = self.vision_backbone(
                    images, image_masks, token_pooling, vit_patch_grids)
                if isinstance(vision_backbone_output, list):
                    image_features = vision_backbone_output[0]
                    deepstack_image_features = [[features] for features in vision_backbone_output[1:]]
                    deepstack_masks = [None]
                else:
                    image_features = vision_backbone_output
                is_high_res_patch = input_ids.view(-1) == self._image_high_res_id
                if any(is_high_res_patch):
                    x.view(-1, x.shape[-1])[is_high_res_patch] += image_features
                    if deepstack_image_features is not None:
                        image_pos_masks = [is_high_res_patch]
                else:
                    is_image_patch = input_ids.view(-1) == self._image_patch_id
                    x.view(-1, x.shape[-1])[is_image_patch] += image_features
                    if deepstack_image_features is not None:
                        image_pos_masks = [is_image_patch]
            else:
                # The second pooling is the low-res GLOBAL crop, which `dynamic` does not produce --
                # it emits one crop per image and no global one, so there is nothing to pool twice.
                assert vit_patch_grids is None, \
                    "low_res_token_pooling is a global-crop feature and has no dynamic counterpart"
                all_image_features = self.vision_backbone(
                    images,
                    image_masks,
                    [low_res_token_pooling, token_pooling],
                )
                if isinstance(all_image_features[0][0], list):
                    deepstack_image_features = [[None] * 2 for _ in range(len(all_image_features[0][0]) - 1)]
                    deepstack_masks = [None] * 2
                    image_pos_masks = [None] * 2
                for i, input_id in enumerate([self._image_low_res_id, self._image_high_res_id]):
                    image_features, mask = all_image_features[i]
                    if isinstance(image_features, list):
                        for j, features in enumerate(image_features[1:]):
                            deepstack_image_features[j][i] = features
                        image_features = image_features[0]
                    is_image_patch = input_ids.view(-1) == input_id
                    if deepstack_image_features is not None:
                        image_pos_masks[i] = is_image_patch
                        deepstack_masks[i] = mask
                    x = x.clone()
                    x.view(-1, x.shape[-1])[is_image_patch] += image_features.view(
                        -1, image_features.shape[-1]
                    )[mask.view(-1)]

        if images is not None and self.config.debug == "delta_masking1":
            batch_idx = torch.arange(0, batch_size, device=x.device)
            n_patches = token_pooling.shape[-1]
            patch_deltas = images - torch.nn.functional.pad(images[:, :-1], [0, 0, 0, 0, 1, 0])
            high_res_diff = patch_deltas.reshape(batch_size, -1, 588)[
                batch_idx[:, None, None],
                torch.clamp(token_pooling, min=0)
            ].reshape(batch_size, -1, n_patches, 588)
            high_res_diff = high_res_diff * (token_pooling >= 0).unsqueeze(-1)
            high_res_deltas = high_res_diff.square()
            high_res_deltas = high_res_deltas.reshape(batch_size, -1, n_patches*588).sum(-1) / torch.clamp((token_pooling != -1).sum(-1), min=1)
            high_res_deltas = torch.sqrt(high_res_deltas)
            raise ValueError()

        if not self.config.llm.rope:
            # Get positional embeddings.
            # shape: (1, seq_len)
            pos = torch.arange(past_length, past_length + seq_len, dtype=torch.long, device=x.device).unsqueeze(0)
            # shape: (1, seq_len, d_model)
            pos_emb = self.transformer.wpe(pos)  # type: ignore
            x = pos_emb + x

        # Add input + positional embeddings and apply dropout.
        # shape: (batch_size, seq_len, d_model)
        x = self.transformer.emb_drop(x)  # type: ignore

        # normalized
        if self.config.llm.normalize_input_embeds:
            x = x * (self.config.llm.d_model ** 0.5)

        attn_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = (
            [] if use_cache else None
        )
        all_hidden_states = []
        for block_idx, block in enumerate(self.transformer.blocks):
            if output_hidden_states:
                # add hidden states
                all_hidden_states.append(x)
            layer_past = None if past_key_values is None else past_key_values[block_idx]
            x, cache = block(
                x,
                attention_bias=attention_mask,
                position_ids=position_ids,
                drop_mask=response_mask,
                layer_past=layer_past,
                use_cache=use_cache,
            )
            if deepstack_image_features is not None and block_idx in range(len(deepstack_image_features)):
                for i, (is_image_patch, mask) in enumerate(zip(image_pos_masks, deepstack_masks)):
                    image_features = deepstack_image_features[block_idx][i]
                    x = x.clone()
                    if mask is not None:
                        added_features = image_features.view(-1, image_features.shape[-1])[mask.view(-1)]
                    else:
                        added_features = image_features
                    x.view(-1, x.shape[-1])[is_image_patch] += added_features

            if attn_key_values is not None:
                assert cache is not None
                attn_key_values.append(cache)

        if last_logits_only:
            # shape: (batch_size, 1, d_model)
            if append_last_valid_logits is not None:
                last_valid_output = x[
                    torch.arange(x.shape[0], device=x.device), append_last_valid_logits.to(x.device)]
                x = last_valid_output.unsqueeze(1)
            else:
                x = x[:, -1, :].unsqueeze(1)

        # Apply final layer norm.
        # shape: (batch_size, seq_len or 1, d_model)
        x = self.transformer.ln_f(x)  # type: ignore
        if output_hidden_states:
            # add final hidden state post-final-layernorm, following HuggingFace's convention
            all_hidden_states.append(x)

        if response_logits_only:
            assert not append_last_valid_logits
            x = x.view(-1, x.shape[-1])[response_mask.view(-1)]
            if self.config.llm.weight_tying:
                logits = self.transformer.wte(x, logits=True)
            else:
                logits = self.transformer.ff_out(x)  # type: ignore
            if self.config.llm.scale_logits:
                logits.mul_(1 / math.sqrt(self.config.llm.d_model))
        else:
            if self.config.llm.weight_tying:
                logits = self.transformer.wte(x, logits=True)
            else:
                logits = self.transformer.ff_out(x)  # type: ignore
            if self.config.llm.scale_logits:
                logits.mul_(1 / math.sqrt(self.config.llm.d_model))

            if not last_logits_only and append_last_valid_logits is not None:
                last_valid_logit = logits[
                    torch.arange(logits.shape[0], device=logits.device), append_last_valid_logits]
                logits = torch.cat([logits[:, :-1], last_valid_logit[:, None]], dim=1)

        return OLMoOutput(
            logits=logits,
            attn_key_values=attn_key_values,
            hidden_states=tuple(all_hidden_states) if output_hidden_states else None,
        )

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
        is_distributed: bool=False
    ) -> OLMoGenerateOutput:
        """
        Generate token IDs using beam search.

        Note that by default ``beam_size`` is set to 1, which is greedy decoding.

        :param input_ids: A tensor of shape `(batch_size, seq_len)`.
        :param attention_mask: A optional tensor of shape `(batch_size, seq_len)`, the same
            as for the forward method.
        :param attention_bias: A tensor of shape
            `(batch_size, 1, seq_len + tokens_to_generate, seq_len + tokens_to_generate)`,
            the same as for the forward method except only one shape is excepted here.

        For an explanation of the other arguments, see :class:`BeamSearch`.
        """
        input_ids: torch.LongTensor = batch["input_ids"]
        attention_mask: Optional[torch.Tensor] = batch.get("attention_mask")
        image_args = dict(
            images=batch.get("images"),
            image_masks=batch.get("image_masks"),
            low_res_token_pooling=batch.get("low_res_token_pooling"),
            token_pooling=batch.get("token_pooling"),
            vit_patch_grids=batch.get("vit_patch_grids"),
            num_images=batch.get("num_images"),
            multimodal_type=batch.get("multimodal_type"),
            num_image_starts=batch.get("num_image_starts"),
        )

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
        append_last_valid_logits: Optional[torch.Tensor] = None
        if llm_cfg.use_position_ids:
            attention_mask = attention_mask.bool() if attention_mask is not None else (input_ids != -1)
            if llm_cfg.use_multimodal_rope:
                # Multimodal RoPE positions cannot be recovered from the mask: an image advances them
                # by its pooled grid extent, not by its token count. Use the ones the preprocessor
                # laid out from the patch grids.
                position_ids = batch.get("position_ids")
                assert position_ids is not None, (
                    "use_multimodal_rope needs position_ids in the batch to generate; the "
                    "preprocessor builds them from the image grids")
                assert position_ids.ndim == 3, (
                    f"expected 3-axis position ids, got {tuple(position_ids.shape)}")
            else:
                position_ids = torch.clamp(
                    torch.cumsum(attention_mask.to(torch.int32), dim=-1) - 1,
                    min=0
                )
            append_last_valid_logits = attention_mask.long().sum(dim=-1) - 1
            attention_mask = torch.cat(
                [attention_mask, attention_mask.new_ones((batch_size, max_steps))],
                dim=1,
            )
        if attention_mask is not None:
            assert attention_mask.shape == (batch_size, mask_len)

        tokens_generated = 0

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
            nonlocal position_ids
            nonlocal image_args
            nonlocal append_last_valid_logits
            attention_mask = state.get("attention_mask")

            if tokens_generated > 0:
                past_key_values = unflatten_past_key_values(state)
                input_ids = last_predictions.unsqueeze(1)
                if llm_cfg.use_position_ids:
                    # Reduce over the *sequence* axis, which is last: `[:, -1:]` would cut the axis
                    # dimension of multimodal RoPE's (batch, n_axes, seq_len) ids, keeping only the
                    # `w` row. Generated tokens are text, so all axes advance together.
                    #
                    # `max` rather than `[..., -1:]` because the two paths pad differently: the 1-D
                    # `cumsum` above plateaus over padding (so its last element *is* the last real
                    # position), while the preprocessor's multimodal ids pad with -1, which would
                    # restart generation at position 0.
                    position_ids = position_ids.max(dim=-1, keepdim=True).values + 1
                    _, *last_dims = position_ids.size()
                    _position_ids = (
                        position_ids.unsqueeze(1)
                        .expand(batch_size, beam_size, *last_dims)
                        .reshape(batch_size * beam_size, *last_dims)
                    )
                else:
                    _position_ids = None
                # Since only new tokens do any attending, we can use simplified mask that only
                # masks out padding tokens
                attention_mask = torch.cat((attention_mask, attention_mask.new_ones((input_ids.shape[0], 1))), dim=-1)
                _input_mask = attention_mask[:, None, None, :]
                _image_args = {}
                _append_last_valid_logits = None
            else:
                # No attention mask, we let the model build it internally to handle
                # bi-directional attention or the use of flex attention
                _input_mask = None
                past_key_values = None
                input_ids = state["input_ids"]
                _image_args = image_args
                _position_ids = position_ids
                _append_last_valid_logits = append_last_valid_logits

            tokens_generated += 1

            # Run forward pass of model to get logits, then normalize to get log probs.
            # We allow the pre-fill stage to compile, but generation is not compiled
            # since it would require recompiling for each step as the KV cache grows
            output = self(
                input_ids,
                position_ids=_position_ids,
                past_key_values=past_key_values,
                use_cache=True,
                last_logits_only=True,
                append_last_valid_logits=_append_last_valid_logits,
                attention_mask=_input_mask,
                **_image_args
            )

            if self.config.keep_pointing_bias:
                output.logits[:, :, torch.as_tensor(self.end_of_points_tokens, device=output.logits.device)] -= self.config.keep_pointing_bias

            log_probs = F.log_softmax(output.logits[:, -1, :], dim=-1)

            # Create new state.
            state = flatten_past_key_values(output.attn_key_values)
            if attention_mask is not None:
                state["attention_mask"] = attention_mask
            return log_probs, state

        initial_preds = input_ids.new_zeros((batch_size,))  # This is arbitrary, we won't use this.
        state: dict[str, torch.Tensor] = {"input_ids": input_ids}
        if attention_mask is not None:
            state["attention_mask"] = attention_mask
        with torch.inference_mode():
            token_ids, scores = beam_search.search(initial_preds, state, step)

        return OLMoGenerateOutput(
            token_ids=token_ids,  # type: ignore[arg-type]
            scores=scores,  # type: ignore[arg-type]
        )
