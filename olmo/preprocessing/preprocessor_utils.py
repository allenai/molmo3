import dataclasses
from dataclasses import dataclass
from typing import Optional, Dict, Tuple, List, Any, Union

import numpy as np
from einops import einops

from olmo.message import MessageTree, Role, AssistantMessage, SystemMessage, UserMessage, ImageMsg, \
    VideoMsg, PLACEHOLDER
from olmo.util import get_all_keys

TOKEN_POOLING_KEYS = ["token_pooling", "low_res_token_pooling"]
# Keys indexed PER IMAGE rather than per token. `dynamic_packer.pack` gives text-only examples an
# empty block for each of these so the concatenate lines up; a per-image key missing from this list
# raises KeyError the moment a text-only example is packed beside an image one.
# `query_masks` belongs here for that reason -- the NLP leg carries no images at all, so the
# preprocessor's per-part zero-fill (which only covers image parts WITHIN an example that has
# images) never runs for it.
DYNAMIC_CROP_KEYS = ["vit_patch_grids", "query_masks"]


def patch_coord_grid(vit_patch_grid, patch_location):
    """``(cells_x, cells_y)`` an emitted patch-token point can land on.

    A point-token model addresses a pixel as (pooled patch, ViT patch, sub-cell), so the finest unit
    it can name is one sub-cell: the ViT patch grid subdivided ``patch_location`` ways per axis. The
    grid is a property of the IMAGE (it grows with the crop tiling until `max_crops` caps it), so this
    has to be computed per image rather than fixed per model.

    Scorers need it because a coordinate's precision floor is `image_dim / cells`, which is a very
    different number here than on the text path -- 1000 cells vs 81..336 -- and different again for
    each image. Comparing an echoed coordinate against a fixed pixel tolerance therefore penalizes a
    correct point-token answer for the address format alone.

    ``patch_location`` follows the model config: ``None``/0 means no sub-cell level, so the ViT patch
    itself is the floor.
    """
    if vit_patch_grid is None:
        return None
    n = 1 if not patch_location else (3 if str(patch_location) == "3x3" else int(patch_location))
    grid_h, grid_w = vit_patch_grid
    return int(grid_w) * n, int(grid_h) * n


@dataclasses.dataclass
class TokenizedVisionData:
    """Data for visual input that has been converted into tokens"""

    tokens: Union[str, "MaskedText", np.ndarray]
    """text, text with a per-segment loss mask, or token ids to use in the LLM"""

    images: Optional[np.ndarray] = None
    """[n_images, n_patches, patch_size] for the multi-crop modes, or [n_patches, patch_size] for
    the `dynamic` mode, which has a single variable-sized crop and so drops the crop axis"""

    image_masks: Optional[np.ndarray] = None
    """[n_images, n_patches], or [n_patches] for `dynamic` (see `images`)"""

    depth_patches: Optional[np.ndarray] = None
    """uint8 depth codes (0 = invalid), [n_images, n_patches, pixels_per_patch], or
    [n_patches, pixels_per_patch] for `dynamic`"""

    token_pooling: Optional[np.ndarray] = None
    """[n_visual_tokens, pooling_dim] array of of how to pool ViT patches for patch_id tokens"""

    patch_pos_ids: Optional[np.ndarray] = None
    """Per-ViT-patch (t, h, w) lattice coords, shaped like ``images``: [n_crops, n_patches, 3] int32"""

    low_res_token_pooling: Optional[np.ndarray] = None
    """[n_visual_tokens, pooling_dim] array of of how to pool ViT patches for low_res tokens"""

    position_ids: Optional[np.ndarray] = None
    """Position id for each token if not sequential"""

    vit_patch_grids: Optional[np.ndarray] = None
    """[n_images, 2] of (Hp, Wp), the ViT patch grid of each image, i.e. *before* pooling.
    Used for ViT-level position embeddings
    """

    query_masks: Optional[np.ndarray] = None
    """[n_images, n_patches, pixels_per_patch] opt-in query-marker ink, in [0, 1].

    Marks which pixel is being asked about, in the same patch raster as `images`, so the query
    reaches the vision encoder without overwriting image content. None unless the query channel is
    enabled. NOT normalized -- 0 means "no marker".
    """

    token_mapping: Optional[np.ndarray] = None
    """
    Maps patches in the originally shared visual inputs into `tokens`
    """

    other_data: Optional[Dict[str, np.ndarray]] = None
    """Any extra data that needs to be passed to the model"""

    metadata: Optional[Dict[str, Any]] = None


@dataclasses.dataclass
class MaskedText:
    """Text with a per-token loss mask."""

    segments: List[Tuple[str, bool]]
    """(text, is_masked) pieces, in order. Concatenating the text gives the rendered string."""

    @property
    def text(self) -> str:
        return "".join(text for text, _ in self.segments)


def encode_masked_text(masked: MaskedText, tokenizer) -> TokenizedVisionData:
    """Tokenize a `MaskedText` in a `TokenizedVisionData` with a `null_labels` field set
    If a word piece in `masked` would cross a supervision boundary, throws an error.
    """
    merged: List[Tuple[str, bool]] = []
    for text, is_masked in masked.segments:
        if not text:
            continue
        if merged and merged[-1][1] == is_masked:
            merged[-1] = (merged[-1][0] + text, is_masked)
        else:
            merged.append((text, is_masked))
    tokens, nulls = [], []
    for text, is_masked in merged:
        enc = np.asarray(tokenizer.encode(text), dtype=np.int64)
        tokens.append(enc)
        nulls.append(np.full(len(enc), is_masked, dtype=bool))
    ids = np.concatenate(tokens) if tokens else np.zeros([0], dtype=np.int64)
    if len(merged) > 1:
        joined = np.asarray(tokenizer.encode("".join(t for t, _ in merged)), dtype=np.int64)
        if not np.array_equal(ids, joined):
            raise ValueError(
                "a mask boundary splits a word piece, so these tokens are not the ones the text "
                f"decodes to; the spans are {[t for t, _ in merged]}")
    null_labels = np.concatenate(nulls) if nulls else np.zeros([0], dtype=bool)
    return TokenizedVisionData(ids, other_data=dict(null_labels=null_labels))


@dataclasses.dataclass
class TensorSpec:
    """The expected shape and dtype of a tensor"""
    shape: Tuple[int]
    dtype: np.dtype

    def __post_init__(self):
        assert all(x >= 0 for x in self.shape if x is not None)

    def extend(self, n, dim=0):
        shape = list(self.shape)
        shape[dim] += n
        return TensorSpec(tuple(shape), self.dtype)

    def __mul__(self, other):
        assert isinstance(other, int)
        return TensorSpec(tuple(s*other for s in self.shape), dtype=self.dtype)

    @classmethod
    def build(cls, data):
        if data is None:
            return None
        return TensorSpec(data.shape, data.dtype)

    @classmethod
    def get_spec(cls, src: TokenizedVisionData) -> Dict[str, 'TensorSpec']:
        spec = {} if src.other_data is None else src.other_data
        for k in [
            "tokens", "images", "image_masks", "depth_patches", "token_pooling", "low_res_token_pooling", "patch_pos_ids",
        ] + DYNAMIC_CROP_KEYS:
            v = getattr(src, k)
            if v is not None:
                spec[k] = TensorSpec.build(getattr(src, k))
        return spec

    @staticmethod
    def max(*other: 'TensorSpec'):
        other = [o for o in other if o is not None]
        if not other:
            return None
        rank = len(other[0].shape)
        dtype = other[0].dtype
        # Ranks differ mainly when a `crop_mode="dynamic"` image spec (2-D, the crop axis is dropped)
        # is merged with a fixed-crop video spec (3-D). Spell that out: the bare assertion is a long
        # way from the config that caused it.
        assert all(rank == len(o.shape) for o in other), (
            f"cannot merge tensor specs of differing rank: {[tuple(o.shape) for o in other]}. "
            "A 2-D spec is the `dynamic` crop mode (one variable-sized crop per image) and a 3-D one "
            "is a fixed-crop image/video preprocessor; they cannot share a tensor. Dynamic resolution "
            "is image-only for now, so the video preprocessor has to be disabled or ported too.")
        assert all(dtype == o.dtype for o in other), (
            f"cannot merge tensor specs of differing dtype: {[o.dtype for o in other]}")
        return TensorSpec(
            [max([o.shape[i] for o in other]) for i in range(rank)],
            dtype
        )

    def max_dictionaries(*other: Dict[str, 'TensorSpec']):
        return {k: TensorSpec.max(*(o[k] for o in other if k in o)) for k in get_all_keys(other)}


@dataclasses.dataclass
class VariablePaddingSpec:
    """Indicates a key can have a variable shape after collation"""

    shape: Tuple[int]
    """Shape of padding tensor if key is not in batch and padding is required"""

    dtype: np.dtype
    """dtype of padding tensor if the key is not in batch and padding is required"""


def batch_pixels_to_patches(array, patch_size):
    """Reshape images of [n_images, h, w, 3] -> [n_images, n_patches, pixels_per_patch]"""
    if len(array.shape) == 3:
        n_crops, h, w = array.shape
        h_patches = h//patch_size
        w_patches = w//patch_size
        array = np.reshape(array, [n_crops, h_patches, patch_size, w_patches, patch_size])
        array = np.transpose(array, [0, 1, 3, 2, 4])
        array = np.reshape(array, [n_crops, h_patches*w_patches, patch_size*patch_size])
        return array
    else:
        n_crops, h, w, c = array.shape
        h_patches = h//patch_size
        w_patches = w//patch_size
        array = np.reshape(array, [n_crops, h_patches, patch_size, w_patches, patch_size, c])
        array = np.transpose(array, [0, 1, 3, 2, 4, 5])
        array = np.reshape(array, [n_crops, h_patches*w_patches, patch_size*patch_size*c])
        return array


def n_vit_patches(images: np.ndarray) -> int:
    """Number of ViT patches in an `images` array, for either layout.

    `token_pooling` indexes the flattened patch axis, so this is what its offsets must be shifted
    by when several images are concatenated. Multi-crop `images` are
    `[n_crops, n_patches_per_crop, patch_dim]` and so need both leading dims; `dynamic` images are
    `[n_patches, patch_dim]` and need only the first.
    """
    return int(np.prod(images.shape[:2])) if images.ndim == 3 else int(images.shape[0])


def arange_for_pooling(idx_arr, pool_h, pool_w):
    h_pad = pool_h * ((idx_arr.shape[0] + pool_h - 1) // pool_h) - idx_arr.shape[0]
    w_pad = pool_w * ((idx_arr.shape[1] + pool_w - 1) // pool_w) - idx_arr.shape[1]
    idx_arr = np.pad(idx_arr, [[h_pad//2, (h_pad+1)//2], [w_pad//2, (w_pad+1)//2]],
                     mode='constant',constant_values=-1)
    return einops.rearrange(
        idx_arr, "(h dh) (w dw) -> h w (dh dw)", dh=pool_h, dw=pool_w)


def patch_pos_ids_from_mapping(
    n_crops: int,
    n_patches: int,
    crop_patch_w: int,
    token_mapping: Optional[np.ndarray] = None,
    global_crop: bool = False,
) -> np.ndarray:
    """Build a per-ViT-patch ``(t, h, w)`` table shaped ``[n_crops, n_patches, 3]``.

    Overlap-margin patches that never appear in ``token_mapping`` stay ``0``. Do not
    fill with ``-1``: the sinusoid lookup indexes the table directly, so a negative
    would wrap rather than error.
    """
    pos = np.zeros((n_crops, n_patches, 3), dtype=np.int32)
    if global_crop or token_mapping is None:
        hh, ww = np.divmod(np.arange(n_patches, dtype=np.int32), np.int32(crop_patch_w))
        pos[0, :, 1] = hh
        pos[0, :, 2] = ww
    if token_mapping is None:
        return pos

    if token_mapping.ndim == 2:
        gh, gw = token_mapping.shape
        hh = np.broadcast_to(np.arange(gh, dtype=np.int32)[:, None], (gh, gw)).reshape(-1)
        ww = np.broadcast_to(np.arange(gw, dtype=np.int32)[None, :], (gh, gw)).reshape(-1)
        t_ids = np.full(hh.shape, 1 if global_crop else 0, dtype=np.int32)
        flat = token_mapping.reshape(-1)
    elif token_mapping.ndim == 3:
        ts, gh, gw = token_mapping.shape
        t_ids = np.broadcast_to(
            np.arange(ts, dtype=np.int32)[:, None, None], token_mapping.shape).reshape(-1)
        hh = np.broadcast_to(
            np.arange(gh, dtype=np.int32)[None, :, None], token_mapping.shape).reshape(-1)
        ww = np.broadcast_to(
            np.arange(gw, dtype=np.int32)[None, None, :], token_mapping.shape).reshape(-1)
        flat = token_mapping.reshape(-1)
    else:
        raise ValueError(f"token_mapping rank {token_mapping.ndim} is not supported")

    crop = flat // n_patches
    within = flat % n_patches
    pos[crop, within, 0] = t_ids
    pos[crop, within, 1] = hh
    pos[crop, within, 2] = ww
    return pos


def shuffle_branches(messages: MessageTree, rng):
    if messages.branches:
        rng.shuffle(messages.branches)
        for branch in messages.branches:
            shuffle_branches(branch, rng)


@dataclass
class TokenizedMessage:
    role: Role
    tokenized: List[TokenizedVisionData]
    weight: Optional[float] = None
    """Per-message loss multiplier, or None to use the tree weight unscaled.

    `None`, not 0: `flatten_tree` multiplies this into the tree weight, so a `0` default would zero
    the loss of every assistant message built without an explicit weight -- which is every message
    from the molmo2 and molmo3 preprocessors.
    """

    @property
    def n_tokens(self):
        return sum(len(tok.tokens) for tok in self.tokenized)

    @property
    def n_assistant_tokens(self):
        # Zero-weight messages are context, so they don't dilute root-length weighting
        if self.role == Role.ASSISTANT and self.weight != 0:
            return self.n_tokens
        return 0


@dataclass
class TokenizedMessageTree:
    prefix: List[TokenizedMessage]
    branches: List['TokenizedMessageTree'] = dataclasses.field(default_factory=list)

    @property
    def n_prefix_tokens(self):
        return sum(msg.n_tokens for msg in self.prefix)

    @property
    def n_prefix_assistant_tokens(self):
        return sum(msg.n_assistant_tokens for msg in self.prefix)


def count_branches(tree):
    return 1 + sum(count_branches(x) for x in tree.branches)


ROOT_SUBSEGMENT_ID = 10000
"""`subsegment_id` for the shared prefix of a branched tree.

Above every branch index, so a consumer comparing ids can tell the prefix -- which every branch can
see -- from a sibling branch, which none of them may.
"""


def flatten_tree(tree: TokenizedMessageTree, root_length, min_val=0):
    weight = 1
    if not tree.branches:
        if root_length:
            n_tokens = tree.n_prefix_assistant_tokens + 1  # +1 for EOS
            weight = 2 * weight / np.sqrt(n_tokens) if n_tokens else 0
        parts = [[tree.prefix, True, 0, weight, None]]
    else:
        parts = [[tree.prefix, False, 0, weight, ROOT_SUBSEGMENT_ID]]

        if any(br.prefix[0].role == Role.ASSISTANT for br in tree.branches):
            # A tricky aspect of message trees is that tokens that gets "forked" will have multiple
            # labels (since it branches into multiple responses). To handle this, we replicate that
            # token into each branch as a non-loss token so each copy has one of the labels
            if tree.prefix[-1].role == Role.ASSISTANT:
                raise NotImplementedError()
            start_position = tree.n_prefix_tokens - 1
            carry_over_tokens = tree.prefix[-1].tokenized[-1].tokens[-1:]
            tree.prefix[-1].tokenized[-1].tokens = tree.prefix[-1].tokenized[-1].tokens[:-1]
            carry_over = [TokenizedMessage(tree.prefix[-1].role, [TokenizedVisionData(carry_over_tokens, None)])]
        else:
            carry_over = []
            start_position = tree.n_prefix_tokens
        for ix, br in enumerate(tree.branches):
            assert not br.branches
            if root_length:
                n_tokens = br.n_prefix_assistant_tokens  # +1 for EOS
                branch_weight = 2 * weight / np.sqrt(n_tokens) if n_tokens else 0
            else:
                branch_weight = weight
            parts.append([carry_over + br.prefix, True, start_position, branch_weight, ix])

    for (msgs, last_part, start_position, weight, subsegment_id) in parts:
        for msg_ix, part in enumerate(msgs):
            if part.role == Role.ASSISTANT:
                part_weight = weight
            else:
                part_weight = 0
            for tok_ix, tok in enumerate(part.tokenized):
                is_leaf_message = (last_part and tok_ix == len(part.tokenized) - 1
                                   and msg_ix == len(msgs) - 1)
                msg_weight = part_weight if part.weight is None else part.weight*part_weight
                yield tok, start_position, subsegment_id, msg_weight, is_leaf_message
                start_position += len(tok.tokens)


def apply_chat_template(tokenizer, message_format, message_tree: MessageTree,
                        last_role=None):
    new_prefix = []
    bos = (tokenizer.bos_token or tokenizer.eos_token)
    for ix, message in enumerate(message_tree.prefix):
        if message_format in ["qwen3", "molmo2"]:
            text = message.content.text
            if isinstance(message, AssistantMessage):
                if message_format == "molmo2":
                    is_last_message = ix == len(message_tree.prefix) - 1 and not message_tree.branches
                    if is_last_message:
                        new_prefix.append(message)
                    else:
                        next_msg = message_tree.prefix[ix+1] if ix < len(message_tree.prefix) - 1 else message_tree.branches[0].prefix[0]
                        assert next_msg.role != Role.ASSISTANT
                        new_prefix.append(message.replace_text(message.content.text + tokenizer.eos_token))
                else:
                    new_prefix.append(message)
            elif isinstance(message, SystemMessage):
                assert last_role is None
                new_prefix.append(message.replace_text(f"<|im_start|>system\n{text}\n<|im_end|>\n"))
            elif isinstance(message, UserMessage):
                # We put all the formatting in the user message since the model does
                # not need to learn to produce it
                if last_role == Role.USER:
                    prefix = ""  # Consecutive user messages
                elif last_role == Role.ASSISTANT:
                    # End the assistant message and start user message
                    prefix = "<|im_end|>\n<|im_start|>user\n"
                else:
                    prefix = f"<|im_start|>user\n"  # start a new user message
                if ix < len(message_tree.prefix) - 1:
                    is_assistant_next = isinstance(message_tree.prefix[ix+1], AssistantMessage)
                elif len(message_tree.branches) > 0:
                    is_assistant_next = isinstance(message_tree.branches[0].prefix[0], AssistantMessage)
                else:
                    is_assistant_next = True
                # Might have to start the next assistant message
                suffix = "<|im_end|>\n<|im_start|>assistant\n" if is_assistant_next else ""
                if message_format == "molmo2":
                    # images/videos were before the first user tag and there is an additional BOS token
                    if last_role is None:
                        if any(isinstance(x, (ImageMsg, VideoMsg)) for x in message.content.multi_modal):
                            mm_ix = max(i for i, g in enumerate(message.content.multi_modal) if isinstance(g, (ImageMsg, VideoMsg)))
                            parts = text.split(PLACEHOLDER)
                            new_text = bos + PLACEHOLDER.join(parts[:mm_ix+1]) + PLACEHOLDER + prefix + PLACEHOLDER.join(parts[mm_ix+1:]) + suffix
                        else:
                            new_text = bos + prefix + text + suffix
                    else:
                        new_text = prefix + text + suffix
                else:
                    new_text = prefix + text + suffix
                new_prefix.append(message.replace_text(new_text))
            last_role = message.role
        else:
            raise NotImplementedError(message_format)

    new_branches = []
    for branch in message_tree.branches:
        new_branches.append(apply_chat_template(tokenizer, message_format, branch, last_role))
    return MessageTree(new_prefix, new_branches)