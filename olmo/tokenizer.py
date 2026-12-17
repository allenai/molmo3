from __future__ import annotations

import logging
import re
import time
from os import environ
from typing import List, Optional

import numpy as np
import requests
from transformers import AutoTokenizer

from .config import BaseConfig
from .torch_util import get_local_rank, barrier
from .util import is_url

try:
    from functools import cache
except ImportError:
    from functools import lru_cache as cache

# Special tokens, these should be present in any tokenizer we use since the preprocessor uses them
IMAGE_PATCH_TOKEN = f"<im_patch>"  # Where to insert high-res tokens
IMAGE_LOW_RES_TOKEN = f"<im_low>"  # Where to insert low-res tokens
IM_START_TOKEN = f"<im_start>"
LOW_RES_IMAGE_START_TOKEN = f"<low_res_im_start>"
FRAME_START_TOKEN = f"<frame_start>"
IM_END_TOKEN = f"<im_end>"
FRAME_END_TOKEN= f"<frame_end>"
IM_COL_TOKEN = f"<im_col>"
IMAGE_PROMPT = "<|image|>"
VIDEO_PROMPT = "<|video|>"
POINT_PROMPT = "<|points|>"
TOKEN_INDEX_TOKEN = "<|token_index|>"
SUBPATCH_INDEX_TOKEN = "<|vit_index|>"
LOCATION_CLS_TOKEN = "<|vit_loc|>"

EXTRA_TOKENS = (IM_START_TOKEN, IM_END_TOKEN, IMAGE_PATCH_TOKEN, IM_COL_TOKEN, LOW_RES_IMAGE_START_TOKEN,
                IMAGE_PROMPT, IMAGE_LOW_RES_TOKEN, FRAME_START_TOKEN, FRAME_END_TOKEN, VIDEO_PROMPT,
                POINT_PROMPT, TOKEN_INDEX_TOKEN, SUBPATCH_INDEX_TOKEN, LOCATION_CLS_TOKEN)

ANY_NUMERIC_TOKEN = -2
"""Target id meaning "any token in `numeric_token_ids`", trained with the summed probability of that
group. Distinct from the -1 padding and the -100 ignore index."""

# Byte-level BPE that splits digits into single tokens (Qwen): one digit, `.` or `-`, optionally
# after the `Ġ` space marker, or a bare space
_NUMERIC_TOKEN_RE = re.compile(r"Ġ?[0-9.\-]|Ġ")


def numeric_token_ids(tokenizer) -> np.ndarray:
    """Sorted ids of every token that can be part of a formatted number like ` -0.4512`"""
    hf = tokenizer.tokenizer if isinstance(tokenizer, HfTokenizerWrapper) else tokenizer
    ids = np.array(sorted(ix for tok, ix in hf.get_vocab().items() if _NUMERIC_TOKEN_RE.fullmatch(tok)),
                   dtype=np.int64)
    sample = hf.encode(" -0.4512 12.30 1 0.0080 -7.5", add_special_tokens=False)
    missing = sorted(set(sample) - set(ids.tolist()))
    assert not missing, f"tokenizer splits numbers into tokens outside the group: {hf.convert_ids_to_tokens(missing)}"
    return ids


class HfTokenizerWrapper:
    """Tokenizer wrapper

    This exists mostly for legacy reasons since we used to support other kinds of tokenizers
    with different APIs
    """
    def __init__(self, tokenizer, bos_token_id=None, adds_space=False):
        self.adds_space = adds_space
        self.tokenizer = tokenizer
        if bos_token_id is None:
            self.bos_token_id = tokenizer.bos_token_id
            self.bos_token = self.tokenizer.bos_token
        else:
            self.bos_token_id = bos_token_id
            self.bos_token = None
        self.eos_token = self.tokenizer.eos_token
        self.eos_token_id = self.tokenizer.eos_token_id
        self.pad_id = -1
        special_tokens = get_special_token_ids(self)
        self.image_end_token_id = special_tokens[IM_END_TOKEN]
        self.image_start_token_id = special_tokens[IM_START_TOKEN]
        self.low_res_image_start_token_id = special_tokens[LOW_RES_IMAGE_START_TOKEN]
        self.frame_start_token_id = special_tokens[FRAME_START_TOKEN]
        self.frame_end_token_id = special_tokens[FRAME_END_TOKEN]
        self.image_col_token_id = special_tokens[IM_COL_TOKEN]
        self.image_patch_token_id = special_tokens[IMAGE_PATCH_TOKEN]
        self.image_low_res_token_id = special_tokens[IMAGE_LOW_RES_TOKEN]
        self.image_prompt_token_id = special_tokens[IMAGE_PROMPT]
        self.frame_start_token_id = special_tokens[FRAME_START_TOKEN]
        self.frame_end_token_id = special_tokens[FRAME_END_TOKEN]
        self.video_prompt_token_id = special_tokens[VIDEO_PROMPT]
        self.token_index_token_id = special_tokens[TOKEN_INDEX_TOKEN]
        self.subpatch_index_token_id = special_tokens[SUBPATCH_INDEX_TOKEN]
        self.subpatch_loc_token_id = special_tokens[SUBPATCH_INDEX_TOKEN]

        self.token_index_token_id = special_tokens[TOKEN_INDEX_TOKEN]
        self.subpatch_index_token_id = special_tokens[SUBPATCH_INDEX_TOKEN]
        self.subpatch_loc_token_id = special_tokens[LOCATION_CLS_TOKEN]

    def encode(self, x: str):
        return self.tokenizer.encode(x, add_special_tokens=False)

    def decode(self, x: List[int], truncate_at_eos=True):
        x = [int(t) for t in x]

        if self.eos_token_id == self.bos_token_id and (len(x) > 0 and x[0] == self.eos_token_id):
            # Assume an EOS at the start is functioning as BOS
            x = x[1:]

        if truncate_at_eos:
            # Follow seqio and automatically cut off at EOS
            try:
                eos_ix = x.index(self.eos_token_id)
                x = x[:eos_ix]
            except ValueError:
                pass
        else:
            # Keep our special tokens, but skip BOS/EOS
            x = [t for t in x if t != self.eos_token_id and t != self.bos_token_id]
        return self.tokenizer.decode(x)

    def vocab_size(self):
        return len(self.tokenizer)


# Internal copies of HF tokenizers that older configs point at; verified identical to the HF ones
LEGACY_TOKENIZER_PATHS = {
    "/weka/oe-training-default/mm-olmo/tokenizer/Qwen3-4B": "Qwen/Qwen3-4B",
    "/weka/oe-training-default/mm-olmo/tokenizer/Qwen3-8B": "Qwen/Qwen3-8B",
}


def build_tokenizer(
    tokenizer_type, has_extra_token=True,
    tokenizer_dir=None,
    pad_tokenizer_to=None,
    extra_tokens=None,
    memory_cache={}
) -> HfTokenizerWrapper:
    tokenizer_type = LEGACY_TOKENIZER_PATHS.get(tokenizer_type, tokenizer_type)
    cache_key = (tokenizer_type, has_extra_token, pad_tokenizer_to, extra_tokens)
    if cache_key in memory_cache:
        return memory_cache[cache_key]

    cache_dir = None if tokenizer_dir is None or is_url(tokenizer_dir) else tokenizer_dir

    # Stop multiple processes on one node trying to download and cache the tokenizer
    # files, which seems to rarely cause an error
    if get_local_rank() == 0:
        for i in range(3):
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    tokenizer_type,
                    token=environ.get("HF_ACCESS_TOKEN"),
                    cache_dir=cache_dir,
                )
                break
            except requests.exceptions.ReadTimeout as e:
                logging.warning(f"Failed to download tokenizer, re-trying. Exception: {e}")
                time.sleep(1)
    barrier()

    if extra_tokens is None:
        extra_tokens = list(EXTRA_TOKENS)
    if pad_tokenizer_to is not None:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_type, token=environ.get("HF_ACCESS_TOKEN"), cache_dir=cache_dir)
        assert len(tokenizer) <= pad_tokenizer_to
        n_extra_tokens = pad_tokenizer_to - len(tokenizer)
        # This handles a case where the LLM embedding matrix is larger than the vocab size
        # We need the extra tokens in `EXTRA_TOKENS` to be assigned id's higher than the embedding
        # matrix size, not the vocab size, since we will concat the embedding and matrix with
        # the special token embedding matrix, so we pad the vocab with additional special tokens
        if n_extra_tokens > 0:
            logging.info(f"Padding tokenizer with {n_extra_tokens} tokens")
            extra_tokens = [f"|<EXTRA_TOKENS_{i}>|" for i in range(n_extra_tokens)] + list(extra_tokens)

    bos_token_id = None

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_type, additional_special_tokens=extra_tokens,
        token=environ.get("HF_ACCESS_TOKEN"),
        cache_dir=cache_dir,
    )
    if tokenizer.bos_token_id is None:
        # These tokenizers do not have a BOS, and instead use EOS as a generic seperator token.
        # In this case we will use EOS as BOS
        bos_token_id = tokenizer.eos_token_id

    if pad_tokenizer_to is not None:
        for ix, tok in enumerate(EXTRA_TOKENS):
            ids = tokenizer.encode(tok, add_special_tokens=False)
            assert ids == [pad_tokenizer_to + ix]

    tok = HfTokenizerWrapper(tokenizer, bos_token_id=bos_token_id, adds_space=False)
    memory_cache[cache_key] = tok
    return tok


def get_special_token_ids(tokenizer):
    if isinstance(tokenizer, HfTokenizerWrapper):
        ids = tokenizer.encode("".join(EXTRA_TOKENS))
        if len(ids) == len(EXTRA_TOKENS) + 1:
            ids = ids[1:]
    else:
        ids = tokenizer.encode(" ".join(EXTRA_TOKENS))

    assert len(ids) == len(EXTRA_TOKENS)
    return {k: i for k, i in zip(EXTRA_TOKENS, ids)}


class TokenizerConfig(BaseConfig):
    identifier: str = "gpt2"
    tokenizer_dir: Optional[str] = None

    def build(self, pad_tokenizer_to):
        return build_tokenizer(
            self.identifier,
            tokenizer_dir=self.tokenizer_dir,
            pad_tokenizer_to=pad_tokenizer_to
        )
