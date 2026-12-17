import math
from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import init
import torch.nn.functional as F
from olmo.data.dynamic_packer import EXAMPLE_SUBSEGMENT_INCREMENT
from olmo.nn.llm import RopeType
from olmo.torch_util import BufferCache


class PadWithLearnedVector(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.vector = nn.Parameter(torch.zeros([dim]))

    def reset_parameters(self):
        init.zeros_(self.vector)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        vector = torch.tile(self.vector[None, :], [x.shape[0], 1])
        return torch.concatenate([x, vector[:, None, :]], dim=1)


class PadWithLearnedValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.zeros([1]))

    def reset_parameters(self):
        init.zeros_(self.value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        right = self.value.expand(x.shape[0])[:, None]
        return torch.cat([x, right], dim=-1)


class AddPositionId(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.vec = nn.Parameter(torch.zeros([dim, 3]))

    def reset_parameters(self):
        init.normal_(self.vec, std=0.02)

    def warmup_cache(self, device):
        pass

    def forward(self, subsegment_ids, pos_ids: torch.Tensor) -> torch.Tensor:
        if subsegment_ids is not None:
            example_id = (subsegment_ids // EXAMPLE_SUBSEGMENT_INCREMENT)[:, None]
            pos_id_max = torch.zeros_like(pos_ids, dtype=torch.float32)
            for i in range(torch.amax(example_id) + 1):
                m = torch.where(example_id == i, pos_ids, 0).amax(0, keepdim=True)
                pos_id_max = torch.where(example_id == i, m, pos_id_max)
        else:
            pos_id_max = pos_ids.amax(dim=0, keepdim=True)

        pos_ids_f = (pos_ids.float() / torch.clip(pos_id_max.float(), 1))
        return (pos_ids_f[:, None, :] * self.vec[None, :, :]).sum(-1)


class NDSinusoidalLinearPositionalEmbedding(nn.Module):
    def __init__(
        self,
        d_model: int,
        ndim: int,
        buffer_cache,
        sinusoid_dim: int = None,
        max_positions: int | list[int] = 4096,
    ):
        super().__init__()

        self.ndim = ndim
        self.d_model = d_model
        self.sinusoid_dim = sinusoid_dim or d_model
        self.__cache = buffer_cache

        if isinstance(max_positions, int):
            max_positions = [max_positions] * ndim
        assert len(max_positions) == ndim
        self.max_positions = max_positions

        self.proj = nn.Linear(self.sinusoid_dim * ndim, d_model, bias=True)

    def reset_parameters(self):
        init.zeros_(self.proj.bias)
        init.normal_(self.proj.weight, std=0.02)

    def warmup_cache(self, device):
        for i, max_pos in enumerate(self.max_positions):
            self.__cache[f"pe_{i}"] = self._sinusoidal_table(max_pos, self.sinusoid_dim).to(device)
        # Linear projection: (sinusoid_dim * ndim or sinusoid_dim) -> d_model

    def _sinusoidal_table(self, max_pos: int, dim_size: int) -> torch.Tensor:
        pe = torch.zeros(max_pos, dim_size)
        pos = torch.arange(max_pos).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, dim_size, 2).float() * (-math.log(10000.0) / dim_size)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe

    def _lookup(self, position_ids: torch.Tensor, dim: int) -> torch.Tensor:
        """
        Look up sinusoidal features for a given dimension.
        Falls back to on-the-fly computation for positions beyond the cached table.
        """
        if f"pe_{dim}" not in self.__cache:
            self.warmup_cache(position_ids.device)
        cache = self.__cache[f"pe_{dim}"]
        max_cached = cache.shape[0]
        max_pos = position_ids.max().item()

        if max_pos < max_cached:
            return cache[position_ids]  # fast path: pure indexing, no compute

        # Slow path: extend the table on the fly for out-of-range positions
        needed = int(max_pos) + 1
        extended = self._sinusoidal_table(needed, self.sinusoid_dim).to(cache.device)
        return extended[position_ids]

    def forward(self, subsegment_ids, position_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:            [batch, seq_len, d_model]
            position_ids: [batch, seq_len, ndim]  — arbitrary non-negative integers

        Returns:
            [batch, seq_len, d_model]
        """
        assert position_ids.shape[-1] == self.ndim

        per_dim = [self._lookup(position_ids[..., i], i) for i in range(self.ndim)]
        combined = torch.cat(per_dim, dim=-1)
        return self.proj(combined)


class FlatRotaryEmbedding(nn.Module):
    """Rotary embedding module that operates on an individual [batch, seq_len] array

    This is used for rotating patch key/queries in MolmoPoint
    """

    def __init__(self, rope_theta, dim, cache_prefix, cache: BufferCache, max_len=None, device=None):
        super().__init__()
        self.dim = dim
        self.cache_prefix = cache_prefix
        self.rope_theta = rope_theta
        self.max_len = max_len
        self.__cache = cache

    def warmup_cache(self, device):
        if self.max_len is not None:
            if isinstance(self.dim, (tuple, list)):
                for dim in self.dim:
                    self.get_rotary_embedding(dim, self.max_len, device)
            else:
                self.get_rotary_embedding(self.dim, self.max_len, device)

    def compute_inv_frequency(
        self,
        seq_len: int,
        dim: int,
        device: torch.device,
        rope_type: RopeType,
    ) -> torch.Tensor:
        return 1.0 / (
            self.rope_theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float) / dim)
        )

    def get_rotary_embedding(
        self,
        dim: int,
        seq_len: int,
        device: torch.device,
        rope_type: Optional[RopeType] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sin_key = f"{self.cache_prefix}rope_pos_sin{dim}"
        cos_key = f"{self.cache_prefix}rope_pos_cos{dim}"
        if (
            (pos_sin := self.__cache.get(sin_key)) is not None
            and (pos_cos := self.__cache.get(cos_key)) is not None
            and pos_sin.shape[-2] >= seq_len
            and pos_cos.shape[-2] >= seq_len
        ):
            if pos_sin.device != device:
                pos_sin = pos_sin.to(device)
                # This guard seems to prevent certain kinds of compiling errors and graphs breaks,
                # presumably due to the buffer cache modification confusing the compiler,
                # but it is hard to pin down why its sometimes needed and sometimes isn't
                if not torch.compiler.is_compiling():
                    self.__cache[sin_key] = pos_sin
            if pos_cos.device != device:
                pos_cos = pos_cos.to(device)
                if not torch.compiler.is_compiling():
                    self.__cache[cos_key] = pos_cos
            return pos_sin[:seq_len, :], pos_cos[:seq_len, :]

        with torch.autocast(device.type, enabled=False):
            inv_freq = self.compute_inv_frequency(seq_len, dim, device, rope_type)
            seq = torch.arange(seq_len, device=device, dtype=torch.float)
            freqs = torch.einsum("i , j -> i j", seq, inv_freq)
            positions = torch.cat((freqs, freqs), dim=-1)
            pos_sin, pos_cos = positions.sin(), positions.cos()
        self.__cache[sin_key] = pos_sin
        self.__cache[cos_key] = pos_cos
        return pos_sin, pos_cos

    def rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        B, hs = x.size()
        x = x.view(B, 2, hs // 2)
        x1, x2 = x.unbind(dim=-2)
        return torch.cat((-x2, x1), dim=-1)

    def apply_rotary_pos_emb(self, pos_sin: torch.Tensor, pos_cos: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return ((t * pos_cos) + (self.rotate_half(t) * pos_sin)).to(t.dtype)

    def forward(
        self,
        q: torch.Tensor,
        pos_ids: torch.Tensor,
        max_len: int,
        pos_scale: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_ = q.float()
        with torch.autocast(q.device.type, enabled=False):
            seq_len = q_.shape[0]
            if isinstance(self.dim, int) and pos_scale is not None:
                # Interpolated positions are fractional, so they cannot index the cached table
                inv_freq = self.compute_inv_frequency(max_len, self.dim, q_.device, None)
                freqs = (pos_ids.squeeze(-1).float() * pos_scale)[:, None] * inv_freq[None, :]
                freqs = torch.cat((freqs, freqs), dim=-1)
                q_ = self.apply_rotary_pos_emb(freqs.sin(), freqs.cos(), q_)
            elif isinstance(self.dim, int):
                pos_ids = pos_ids.squeeze(-1)
                pos_sin, pos_cos = self.get_rotary_embedding(self.dim, max_len, q_.device)
                pos_sin = pos_sin.type_as(q_)[pos_ids]
                pos_cos = pos_cos.type_as(q_)[pos_ids]
                q_ = self.apply_rotary_pos_emb(pos_sin, pos_cos, q_,)
            else:
                parts = []
                for q_part, dim, pos_ids_part in zip(torch.split(q, self.dim, -1), self.dim, torch.unbind(pos_ids, -1)):
                    pos_sin, pos_cos = self.get_rotary_embedding(dim, max_len, q_.device)
                    pos_sin = pos_sin.type_as(q_)[pos_ids_part]
                    pos_cos = pos_cos.type_as(q_)[pos_ids_part]
                    parts.append(self.apply_rotary_pos_emb(pos_sin, pos_cos, q_part))
                q_ = torch.cat(parts, dim=-1)
        return q_.type_as(q)


class MlpMerge(nn.Module):
    def __init__(self, in_fe1, in_fe2, hidden_size, out_dim, bias=True):
        super().__init__()
        self.w_in1 = nn.Linear(
            in_fe1,
            hidden_size*2,
            bias=False,
        )
        self.w_in2 = nn.Linear(
            in_fe2,
            hidden_size*2,
            bias=False,
        )
        self.w_out = nn.Linear(
            hidden_size,
            out_dim,
            bias=bias,
        )

    def reset_parameters(self):
        nn.init.normal_(self.w_in1.weight, std=0.02)
        nn.init.normal_(self.w_in2.weight, std=0.02)
        nn.init.normal_(self.w_out.weight, std=0.02)
        if self.w_out.bias is not None:
            nn.init.zeros_(self.w_out.bias)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        # We allow x1 and x2 to be different but broadcastable shapes
        x = self.w_in1(x1) + self.w_in2(x2)
        x, gate = x.chunk(2, dim=-1)
        x = x * F.silu(gate)
        x = self.w_out(x)
        return x


class MLP(nn.Module):

    def __init__(self, in_fe, hidden_size, out_dim, scale: float=None, bias=True,
                 dropout=0):
        super().__init__()
        self.scale = scale
        self.dropout = dropout
        self.w1 = nn.Linear(
            in_fe,
            hidden_size*2,
            bias=False,
            )
        self.w2 = nn.Linear(
            hidden_size,
            out_dim,
            bias=bias,
        )

    def reset_parameters(self):
        nn.init.normal_(self.w1.weight, std=0.02)
        nn.init.normal_(self.w2.weight, std=0.02)
        if self.w2.bias is not None:
            nn.init.zeros_(self.w2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.w1(x)
        x, gate = x.chunk(2, dim=-1)
        x = x * F.silu(gate)
        x = self.w2(x)
        if self.scale:
            x *= self.scale
        return x


class MultiHeadDotProductAttention(nn.Module):
    """MDPA for the image ViT

    `merged_kv=False` gives separate `wk`/`wv` instead of one fused `wkv`, which is the parameter
    layout `ViTMultiHeadDotProductAttention` uses, so a checkpoint trained with that class loads
    here unchanged.
    """

    def __init__(self,
                 input_dim, hidden_dim, out_dim, num_heads, query_dim=None, use_bias: bool = True,
                 device=None, merged_kv: bool = True, num_key_value_heads: Optional[int] = None,
                 float32_attention: bool = False, attention_dropout: float = 0.0,
                 residual_dropout: float = 0.0, initializer_range: float = 0.02,
                 attention="sdpa"
                 ):
        super().__init__()
        self.attention = attention
        self.use_bias = use_bias
        self.query_dim = query_dim
        self.num_heads = num_heads
        self.initializer_range = initializer_range
        self.head_dim = hidden_dim // num_heads
        assert self.head_dim * num_heads == hidden_dim, "hidden_dim must be divisible by num_heads"
        self.hidden_dim = hidden_dim
        self.merged_kv = merged_kv
        self.num_key_value_heads = num_key_value_heads or num_heads
        assert self.num_heads % self.num_key_value_heads == 0, \
            "num_heads must be divisible by num_key_value_heads"
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        if merged_kv and self.num_key_value_groups != 1:
            raise ValueError("the fused wkv has no room for grouped-query attention; "
                             "use merged_kv=False")
        self.float32_attention = float32_attention
        kv_dim = self.num_key_value_heads * self.head_dim
        self.wq = nn.Linear(
            query_dim or input_dim,
            hidden_dim,
            bias=use_bias,
            device=device,
        )
        if merged_kv:
            self.wkv = nn.Linear(
                input_dim,
                kv_dim*2,
                bias=use_bias,
                device=device,
            )
        else:
            self.wk = nn.Linear(input_dim, kv_dim, bias=use_bias, device=device)
            self.wv = nn.Linear(input_dim, kv_dim, bias=use_bias, device=device)
        if out_dim is None:
            self.wo = None
        else:
            self.wo = nn.Linear(
                hidden_dim,
                out_dim,
                bias=use_bias,
                device=device,
            )
        self.attention_dropout_p = attention_dropout
        self.attention_dropout: Optional[nn.Dropout] = None
        self.residual_dropout = nn.Dropout(residual_dropout) if residual_dropout else None

    def _kv_projections(self):
        return [self.wkv] if self.merged_kv else [self.wk, self.wv]

    def reset_parameters(self):
        for layer in [self.wq] + self._kv_projections() + ([] if self.wo is None else [self.wo]):
            nn.init.normal_(layer.weight, std=self.initializer_range)
            if self.use_bias:
                nn.init.constant_(layer.bias, 0)

    def _split_heads(self, hidden_states, num_heads) -> torch.Tensor:
        return hidden_states.reshape(hidden_states.shape[:2] + (num_heads, self.head_dim))

    def forward(self, inputs_q: torch.Tensor, inputs_kv: Optional[torch.Tensor] = None, attn_mask=None) -> torch.Tensor:
        inputs_kv = inputs_q if inputs_kv is None else inputs_kv
        xq = self.wq(inputs_q)
        if self.merged_kv:
            kv_dim = self.num_key_value_heads * self.head_dim
            xk, xv = torch.split(self.wkv(inputs_kv), [kv_dim, kv_dim], -1)
        else:
            xk, xv = self.wk(inputs_kv), self.wv(inputs_kv)

        xq = self._split_heads(xq, self.num_heads)
        xk = self._split_heads(xk, self.num_key_value_heads)
        xv = self._split_heads(xv, self.num_key_value_heads)
        if self.num_key_value_groups != 1:
            xk = xk.repeat_interleave(self.num_key_value_groups, dim=-2, output_size=self.num_heads)
            xv = xv.repeat_interleave(self.num_key_value_groups, dim=-2, output_size=self.num_heads)

        og_dtype = xq.dtype
        if self.float32_attention:
            xq, xk, xv = xq.float(), xk.float(), xv.float()
        if self.attention == "direct":
            # q_len is 1 and kv_len ~9 here, so SDPA's contiguous (B, H, S, D) copies of q/k/v
            # cost more than the attention itself; einsum keeps the (B, S, H, D) layout instead.
            attn_weights = torch.einsum(
                "...qhd,...khd->...hqk", xq / math.sqrt(self.head_dim), xk)
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    attn_weights = attn_weights.masked_fill(
                        ~attn_mask, torch.finfo(attn_weights.dtype).min)
                else:
                    attn_weights = attn_weights + attn_mask
            attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(xv.dtype)
            if self.attention_dropout_p:
                attn_weights = F.dropout(attn_weights, self.attention_dropout_p, self.training)
            attn_output = torch.einsum("...hqk,...khd->...qhd", attn_weights, xv)
        elif self.attention == "sdpa":
            attn_output = F.scaled_dot_product_attention(
                xq.transpose(1, 2).contiguous(),
                xk.transpose(1, 2).contiguous(),
                xv.transpose(1, 2).contiguous(),
                attn_mask=attn_mask,
                is_causal=False,
                dropout_p=self.attention_dropout_p,
            ).transpose(1, 2)
        else:
            raise ValueError(self.attention)

        attn_output = attn_output.to(og_dtype)
        attn_output = attn_output.reshape(attn_output.shape[:2] + (self.hidden_dim,))
        if self.wo is not None:
            attn_output = self.wo(attn_output)
        if self.residual_dropout is not None:
            attn_output = self.residual_dropout(attn_output)
        return attn_output
