import logging

import torch


# A version-mismatched backend can raise AttributeError from its import (flash_attn.cute reads
# cutlass attributes at module scope); a tuple, not `Exception`, so a real bug stays loud.
_OPTIONAL_IMPORT_ERRORS = (ImportError, AttributeError)

try:
    import flash_attn as flash_attn_2  # type: ignore
except _OPTIONAL_IMPORT_ERRORS:
    flash_attn_2 = None  # type: ignore

try:
    # NOTE: The flash-attn 3 API might be available under the name 'flash_attn_3.flash_attn_interface'
    # or just 'flash_attn_interface', depending on how it was built.
    import flash_attn_3.flash_attn_interface as flash_attn_3  # type: ignore
except _OPTIONAL_IMPORT_ERRORS:
    try:
        import flash_attn_interface as flash_attn_3  # type: ignore
    except _OPTIONAL_IMPORT_ERRORS:
        flash_attn_3 = None  # type: ignore

try:
    import flash_attn.cute as flash_attn_4  # type: ignore
except _OPTIONAL_IMPORT_ERRORS:
    flash_attn_4 = None  # type: ignore

log = logging.getLogger(__name__)


def has_flash_attn_2() -> bool:
    return flash_attn_2 is not None


def has_flash_attn_3() -> bool:
    if flash_attn_3 is not None:
        if torch.cuda.is_available():
            compute_capability = torch.cuda.get_device_capability()
            is_supported = (9, 0) <= compute_capability < (10, 0)  # H100 / H800
            return is_supported
        return True
    return False


def has_flash_attn_4() -> bool:
    if flash_attn_4 is not None:
        if torch.cuda.is_available():
            compute_capability = torch.cuda.get_device_capability()
            return (9, 0) < compute_capability <= (10, 3)  # Hopper, Blackwell
        return True
    return False


def _flatten_batch_dim(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 3:
        return x
    B, T, *other = x.shape
    return x.view(B * T, *other)


def dispatch_flash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen: int | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    if flash_attn_2 is None:
        raise RuntimeError("flash-attn 2 is required!")

    if cu_seqlens is not None:
        cu_seqlens_q = cu_seqlens if cu_seqlens_q is None else cu_seqlens_q
        cu_seqlens_k = cu_seqlens if cu_seqlens_k is None else cu_seqlens_k
    if max_seqlen is not None:
        max_seqlen_q = max_seqlen if max_seqlen_q is None else max_seqlen_q
        max_seqlen_k = max_seqlen if max_seqlen_k is None else max_seqlen_k

    varlen = all(x is not None for x in (cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k))

    if varlen:
        return flash_attn_2.flash_attn_varlen_func(
            _flatten_batch_dim(q),
            _flatten_batch_dim(k),
            _flatten_batch_dim(v),
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
        )
    else:
        return flash_attn_2.flash_attn_func(
            q,
            k,
            v,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
        )


def dispatch_flash_attn_3(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen: int | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    if flash_attn_3 is None:
        raise RuntimeError("flash-attn 3 is required!")

    if cu_seqlens is not None:
        cu_seqlens_q = cu_seqlens if cu_seqlens_q is None else cu_seqlens_q
        cu_seqlens_k = cu_seqlens if cu_seqlens_k is None else cu_seqlens_k
    if max_seqlen is not None:
        max_seqlen_q = max_seqlen if max_seqlen_q is None else max_seqlen_q
        max_seqlen_k = max_seqlen if max_seqlen_k is None else max_seqlen_k

    varlen = all(x is not None for x in (cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k))

    if varlen:
        return flash_attn_3.flash_attn_varlen_func(
            _flatten_batch_dim(q),
            _flatten_batch_dim(k),
            _flatten_batch_dim(v),
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
        )
    else:
        return flash_attn_3.flash_attn_func(
            q,
            k,
            v,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
        )


def dispatch_flash_attn_qkvpacked(
    qkv: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: int | None = None,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    if flash_attn_2 is None:
        raise RuntimeError("flash-attn 2 is required!")

    if cu_seqlens is not None and max_seqlen is not None:
        return flash_attn_2.flash_attn_varlen_qkvpacked_func(
            _flatten_batch_dim(qkv),
            cu_seqlens,
            max_seqlen,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
        )
    else:
        return flash_attn_2.flash_attn_qkvpacked_func(
            qkv,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
        )


def dispatch_flash_attn_3_qkvpacked(
    qkv: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: int | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    if flash_attn_3 is None:
        raise RuntimeError("flash-attn 3 is required!")

    if cu_seqlens is not None and max_seqlen is not None:
        return flash_attn_3.flash_attn_varlen_qkvpacked_func(
            _flatten_batch_dim(qkv),
            cu_seqlens,
            max_seqlen,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
        )
    else:
        return flash_attn_3.flash_attn_qkvpacked_func(
            qkv,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
        )


@torch._dynamo.disable()
def dispatch_flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | None = None,
    cache_leftpad: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    if flash_attn_2 is None:
        raise RuntimeError("flash-attn 2 is required!")

    return flash_attn_2.flash_attn_with_kvcache(
        q,
        k_cache,  # updated in-place if k/v are provided
        v_cache,  # updated in-place if k/v are provided
        k=k,
        v=v,
        cache_seqlens=cache_seqlens,
        cache_leftpad=cache_leftpad,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
    )


@torch._dynamo.disable()
def dispatch_flash_attn_3_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | None = None,
    cache_leftpad: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    if flash_attn_3 is None:
        raise RuntimeError("flash-attn 3 is required!")

    return flash_attn_3.flash_attn_with_kvcache(
        q,
        k_cache,  # updated in-place if k/v are provided
        v_cache,  # updated in-place if k/v are provided
        k=k,
        v=v,
        cache_seqlens=cache_seqlens,
        cache_leftpad=cache_leftpad,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
    )


@torch._dynamo.disable()
def dispatch_flash_attn_4(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen: int | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    if flash_attn_4 is None:
        raise RuntimeError("flash-attn 4 (CUTE implementation) is required!")

    if cu_seqlens is not None:
        cu_seqlens_q = cu_seqlens if cu_seqlens_q is None else cu_seqlens_q
        cu_seqlens_k = cu_seqlens if cu_seqlens_k is None else cu_seqlens_k
    if max_seqlen is not None:
        max_seqlen_q = max_seqlen if max_seqlen_q is None else max_seqlen_q
        max_seqlen_k = max_seqlen if max_seqlen_k is None else max_seqlen_k

    varlen = all(x is not None for x in (cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k))

    if window_size == (-1, -1) or (window_size == (-1, 0) and causal):
        window_size = (None, None)  # type: ignore

    if varlen:
        return flash_attn_4.flash_attn_varlen_func(
            _flatten_batch_dim(q),
            _flatten_batch_dim(k),
            _flatten_batch_dim(v),
            # Keyword, not positional: the cute API's 4th positional parameter is `qv`, so passing
            # the varlen metadata positionally shifts every argument down by one slot.
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
        )[0]
    else:
        return flash_attn_4.flash_attn_func(
            q,
            k,
            v,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
        )[0]
