import logging
from typing import Optional, Tuple

import torch
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.fsdp import fully_shard
from torch.nn import init

from olmo.models.molmo3.modules import MultiHeadDotProductAttention
from olmo.config import BaseConfig
from olmo.nn.llm import LlmConfig, LayerNormBase
from olmo.nn.vision_backbone import ImageProjectorMLP
from olmo.preprocessing.image_preprocessor import ImagePreprocessor

log = logging.getLogger(__name__)


class ConnectorConfig(BaseConfig):
    """The Image/Language connector"""

    pooling_attention_mask: bool = True
    """Use an attention mask when pooling instead setting masked embeddings to 0"""

    image_projector: str = "mlp"
    """Layer to project pooled image features to the LLM embedding space"""

    pooling_out_layer: bool = True

    pooling: str = "attention_direct"
    """Which attention implementation the pooler uses: "attention_direct" (hand-rolled einsums)
    or "attention_sdpa" (`F.scaled_dot_product_attention`).

    Both compute the same pooling; see `MolmoPointConnector.__init__`.
    """

    post_norm: bool = False

    connector_dim: Optional[int] = None
    connector_heads: int = 16

    vit_layers: Tuple[int] = (-1,)
    """What layers to use from the VIT"""

    skip_unused_layers: bool = True
    """Don't load layers we don't need from the ViT"""

    positional_embeddings: Optional[int] = 9

    connector_activation_checkpointing: bool = True
    """Allow activation checkpoint on the connector components"""

    compile_connector: Optional[str] = "dynamic"
    """Compile the connector"""

    normalize_on_gpu: bool = False
    """Run image normalization on the GPU
    
    Does this will allow image loading to keep the images in uint8 which will reduce 
    RAM/shared memory usage significantly
    """

    @classmethod
    def update_legacy_settings(cls, config):
        if config.positional_embeddings is True:
            if "share_pooler" in config:
                config.positional_embeddings = 16
            else:
                config.positional_embeddings = 9
        for k in ["share_pooler", "image_padding_embed", "share_projector", "image_feature_dropout"]:
            if k in config:
                assert not config.pop(k)
        if "shared" in config:
            config.pop("shared")
        if "query" in config:
            assert config.pop("query") == "mean"

        if "pooling" not in config:
            # Legacy config before non-SPDA pooling
            log.info('connector has no `pooling` set; default to "attention_direct" with hand-rolled attention pooling')
            config.pooling = "attention_direct"
            if config.get("compile_connector") is None:
                # Compiling is important with pooling = "attention_direct", so default it on as well
                config.compile_connector = "dynamic"
        return config

    def __post_init__(self):
        self.vit_layers = tuple(self.vit_layers)  # type: ignore[assignment]

    def build_preprocessor(self, vit, pooling_size: int = 2):
        return ImagePreprocessor(
            normalize=vit.normalize,
            resize=vit.resize_mode,
            pad_value=vit.pad_value,
            image_patch_size=vit.image_patch_size,
            base_image_input_size=vit.image_default_input_size,
            normalize_on_gpu=self.normalize_on_gpu,
            use_image_mask=False,
            # `dynamic` sizes images in multiples of this so the patch grid divides evenly by the
            # pooling window; derived rather than relying on the default, which only happens to be
            # right for patch 14 with 2x2 pooling
            resize_factor=vit.image_patch_size * pooling_size,
        )

    def build(self, llm_config, vit_config, device):
        return MolmoPointConnector(self, llm_config, vit_config, device)


class AddPosEmbed(nn.Module):

    def __init__(self, in_features: int, n_pos: int) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros([n_pos, in_features]))

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return input + self.bias[None, :input.shape[-2], :]


class MolmoPointConnector(nn.Module):
    def __init__(self, config: ConnectorConfig, llm_config: LlmConfig, vit_config, device):
        super().__init__()
        self.config = config
        self.vit_config = vit_config
        self.image_preprocessor = config.build_preprocessor(vit_config)
        vit_cfg = self.vit_config
        self.n_vit_layers = len(config.vit_layers)
        pool_dim = vit_cfg.image_emb_dim * self.n_vit_layers

        if self.config.connector_dim is None:
            pool_out_dim: int = self.vit_config.image_emb_dim
        else:
            pool_out_dim = self.config.connector_dim

        if self.config.image_projector == "mlp":
            self.image_projector = ImageProjectorMLP(llm_config, pool_out_dim, device=device)
        else:
            raise NotImplementedError(self.config.image_projector)

        if self.config.post_norm:
            self.post_norm = LayerNormBase.build(llm_config)
        else:
            self.post_norm = None

        # Both options build the same pooler and differ only in how the attention itself is
        # computed: hand-rolled einsums, or `F.scaled_dot_product_attention`.
        if self.config.pooling == "attention_direct":
            attention = "direct"
        elif self.config.pooling == "attention_sdpa":
            attention = "sdpa"
        else:
            raise ValueError(self.config.pooling)

        if self.config.connector_dim is None:
            # Pull settings from the `ViTMultiHeadDotProductAttention`, we use merged_kv=False
            # to be checkpoint compatible with models that used `ViTMultiHeadDotProductAttention`
            self.image_pooling_2d = MultiHeadDotProductAttention(
                input_dim=pool_dim, query_dim=pool_dim,
                hidden_dim=vit_cfg.image_num_heads * vit_cfg.image_head_dim,
                out_dim=pool_out_dim if config.pooling_out_layer else None,
                num_heads=vit_cfg.image_num_heads,
                num_key_value_heads=vit_cfg.image_num_key_value_heads,
                merged_kv=False,
                float32_attention=vit_cfg.float32_attention,
                attention_dropout=vit_cfg.attention_dropout,
                residual_dropout=vit_cfg.residual_dropout,
                initializer_range=vit_cfg.initializer_range,
                use_bias=True,
                attention=attention,
            )
        else:
            # Sized from the connector_dim instead, with the kv projections fused.
            assert not config.pooling_out_layer
            self.image_pooling_2d = MultiHeadDotProductAttention(
                input_dim=pool_dim, hidden_dim=self.config.connector_dim,
                out_dim=None, num_heads=self.config.connector_heads, use_bias=True,
                merged_kv=True,
                attention=attention,
            )

        if self.config.positional_embeddings:
            self.positional_embeddings = AddPosEmbed(pool_dim, self.config.positional_embeddings)
        else:
            self.positional_embeddings = None

    def apply_compile(self, **kwargs):
        if self.config.compile_connector:
            if self.config.compile_connector == "dynamic":
                connect_kwargs = dict(kwargs, dynamic=True)
            elif self.config.compile_connector == "default":
                connect_kwargs = kwargs
            else:
                raise NotImplementedError(self.config.compile_connector)
            self.image_pooling_2d.compile(**connect_kwargs)
            self.image_projector.compile(**connect_kwargs)

    def apply_activation_checkpointing(self):
        if self.config.connector_activation_checkpointing:
            self.image_projector = checkpoint_wrapper(self.image_projector)
            self.image_pooling_2d = checkpoint_wrapper(self.image_pooling_2d)

    def apply_fsdp2(self, **fully_shard_kwargs):
        """Fully shard this model using `fully_shard`"""
        to_shard = [self.positional_embeddings, self.image_projector, self.image_pooling_2d, self.post_norm]
        fully_shard([x for x in to_shard if x is not None], **fully_shard_kwargs)
        fully_shard(self, **fully_shard_kwargs)

    def reset_parameters(self):
        self.image_pooling_2d.reset_parameters()
        if isinstance(self.image_projector, nn.Linear):
            if self.image_projector.bias is not None:
                init.constant_(self.image_projector.bias, 0)
            init.normal_(self.image_projector.weight, std=0.02)
        else:
            self.image_projector.reset_parameters()
        if self.positional_embeddings is not None:
            init.zeros_(self.positional_embeddings.bias)
        if self.post_norm is not None:
            torch.nn.init.ones_(self.post_norm.weight)  # type: ignore
            # torch.nn.init.constant_(self.post_norm.weight, 0.02)  # type: ignore
            if self.post_norm.bias is not None:
                torch.nn.init.zeros_(self.post_norm.bias)  # type: ignore

    def __call__(self, to_pool, to_pool_mask):
        """
        to_pool: [n_to_pool, pooling_dim, vit_dim]
        to_pool_mask: [n_to_pool, pooling_dim]

        returns:
        pooled_features: [n_to_pool, llm_dim]
        """
        cfg = self.config

        if self.config.positional_embeddings:
            to_pool = self.positional_embeddings(to_pool)

        if self.config.pooling_attention_mask:
            attn_mask = to_pool_mask.reshape([-1, 1, 1, to_pool_mask.shape[-1]])
        else:
            attn_mask = None
            to_pool = to_pool * to_pool_mask.float()[:, :, None]

        denom = to_pool_mask.view(-1, to_pool.shape[-2]).float().sum(-1)
        denom = torch.where(denom == 0, 1, denom)
        query = to_pool.sum(-2, keepdim=True) / denom[:, None, None]

        pooled_features = self.image_pooling_2d(query, to_pool, attn_mask=attn_mask)
        pooled_features = self.image_projector(pooled_features)
        if self.post_norm is not None:
            pooled_features = self.post_norm(pooled_features)
        return pooled_features
