import dataclasses
from typing import Dict, List

import numpy as np

from olmo.config import BaseConfig
from olmo.preprocessing.preprocessor_utils import DYNAMIC_CROP_KEYS, TOKEN_POOLING_KEYS, \
    n_vit_patches

EXAMPLE_SUBSEGMENT_INCREMENT = 100000


def pack(*examples: Dict) -> Dict:
    keys = set()
    for ex in examples:
        keys.update(ex)
    keys = {k for k in keys if "metadata" != k}
    if "subsegment_ids" not in keys:
        keys.add("subsegment_ids")
    patch_keys = [
        k for k in TOKEN_POOLING_KEYS if k in keys]
    if "images" in keys:
        assert len(patch_keys) > 0, "Example had images but no image->token mapping idx"
    image_offset = 0
    for example_ix, example in enumerate(examples):
        # Patch indices need to be offset by total number of images patches
        if "images" in example:
            n_patches = n_vit_patches(example["images"])
            for k in patch_keys:
                if k in example:
                    assert np.all(example[k] < n_patches)
                    example[k] = np.where(example[k] >= 0, example[k] + image_offset, example[k])
            image_offset += n_patches
            assert "position_ids" in example
        n_tokens = len(example["input_tokens"])

        # Modify or add subsegment ids to prevent intra-example attention
        # Tokens can only attend to subsegments >= then their subsegment, so
        # we give example increasing subsegments to prevent cross-example attention
        example_subsegemnt_id = example_ix*EXAMPLE_SUBSEGMENT_INCREMENT
        if "subsegment_ids" not in example:
            example["subsegment_ids"] = np.full([n_tokens], example_subsegemnt_id)
        else:
            example["subsegment_ids"] += example_subsegemnt_id

    if "images" in keys:
        img = next(iter(ex for ex in examples if "images" in ex))["images"]
        for ex in examples:
            if "images" not in ex:
                ex["images"] = np.zeros([0]+list(img.shape[1:]), dtype=img.dtype)
    if "patch_pos_ids" in keys:
        ref = next(iter(ex for ex in examples if "patch_pos_ids" in ex))["patch_pos_ids"]
        for ex in examples:
            if "patch_pos_ids" not in ex:
                ex["patch_pos_ids"] = np.zeros([0] + list(ref.shape[1:]), dtype=ref.dtype)

    if "depth_patches" in keys:
        ref = next(ex["depth_patches"] for ex in examples if "depth_patches" in ex)
        for ex in examples:
            if "depth_patches" not in ex:
                # zero codes: no depth for RGB-only images
                shape = ex["images"].shape[:-1] + (ref.shape[-1],)
                ex["depth_patches"] = np.zeros(shape, dtype=ref.dtype)

    for ex in examples:
        for key in patch_keys:
            max_pooling_shape = max(ex[key].shape[1] for ex in examples if key in ex)
            if key not in ex:
                ex[key] = np.full([0, max_pooling_shape], -1)
            elif ex[key].shape[1] < max_pooling_shape:
                delta = max_pooling_shape - ex[key].shape[1]
                ex[key] = np.pad(ex[key], [[0, 0], [0, delta]], constant_values=-1)

    # The `dynamic` crop mode keys are indexed per-image rather than per-token, so text-only
    # examples have to contribute an empty block for the concatenate below to line up.
    for key in DYNAMIC_CROP_KEYS:
        if key not in keys:
            continue
        present = next(ex[key] for ex in examples if key in ex)
        for ex in examples:
            if key not in ex:
                ex[key] = np.zeros([0] + list(present.shape[1:]), dtype=present.dtype)

    out = {}
    for k in keys:
        if k == "metadata":
            continue
        parts = [ex[k] for ex in examples]
        axis = 0
        if k == "position_ids" and parts[0].ndim == 2:
            if all(part.shape[-1] == 3 for part in parts):
                # Molmo3 tiled M-RoPE: [seq_len, n_axes].
                axis = 0
            elif all(part.shape[0] == 3 for part in parts):
                # Legacy dynamic M-RoPE: [n_axes, seq_len].
                axis = 1
            else:
                raise ValueError(
                    "2-D position_ids must consistently use [seq_len, 3] or [3, seq_len]"
                )
        out[k] = np.concatenate(parts, axis=axis)
    return out


class PackingConfig(BaseConfig):
    buffer_size: int = 32
    mode: str = "dynamic_solver"

    text_weight: float = 1.0
    """Text token weight for the dynamic solver"""

    image_weight: float = 10.0
    """Image token weight for the dynamic solver"""

    shortcut_max_len_images: bool = False
    """Don't buffer examples that have the max number of images"""

    track_packing_state: bool = True

    def bulid(self, text_max_len, image_max_len, pack_function=pack, image_factor: int = 1):
        """
        :param image_factor: granularity for the image constraint. The knapsack DP table is
            `(buffer_size, max_text_len/text_factor, image_max_len/image_factor)`, so this has to
            grow with `image_max_len`. It is 1 for the multi-crop modes, where the budget counts
            crops and is a handful; `crop_mode="dynamic"` budgets *patches* instead (thousands), and
            leaving it at 1 makes the DP hundreds of MB and ~100x slower per pack decision. Rounding
            each example up is safe: `sum(ceil(n_i/f)) <= max/f` implies `sum(n_i) <= max`.
        """
        if self.mode == "dynamic_solver":
            text_c = Constraint("input_tokens", text_max_len, True, self.text_weight, max(1, text_max_len//512))
            image_c = Constraint(
                "images", image_max_len, self.shortcut_max_len_images, self.image_weight,
                image_factor)
            return DynamicSolver(self.buffer_size, [text_c, image_c], pack_fn=pack_function)
        else:
            raise ValueError(self.mode)


def select_subset_2d_knapsack(t_values, i_values, max_t, max_i, obj_vals):
    """Vectorized 2D knapsack dynamic program solver"""
    M = len(t_values)

    # DP table with quantized dimensions
    dp = np.zeros((M + 1, max_t + 1, max_i + 1), dtype=np.float32)

    # Vectorized DP fill
    for item in range(1, M + 1):
        t_val_q = t_values[item - 1]
        i_val_q = i_values[item - 1]
        obj_val = obj_vals[item - 1]

        # Copy previous layer
        dp[item] = dp[item - 1]

        # Vectorized update where item can fit
        if t_val_q <= max_t and i_val_q <= max_i:
            # Create shifted view for the "take item" case
            take_val = dp[item - 1, :max_t + 1 - t_val_q, :max_i + 1 - i_val_q] + obj_val

            # Update positions where taking item is better
            dp[item, t_val_q:, i_val_q:] = np.maximum(
                dp[item, t_val_q:, i_val_q:],
                take_val
            )

    # Backtrack to find solution
    selected_indices = []
    t_rem_q, i_rem_q = max_t, max_i

    for item in range(M, 0, -1):
        t_val_q = t_values[item - 1]
        i_val_q = i_values[item - 1]

        if (t_val_q <= t_rem_q and i_val_q <= i_rem_q and
            dp[item, t_rem_q, i_rem_q] != dp[item - 1, t_rem_q, i_rem_q]):
            selected_indices.append(item - 1)
            t_rem_q -= t_val_q
            i_rem_q -= i_val_q
    return selected_indices


@dataclasses.dataclass
class Constraint:
    key: str
    """Key in example dictionaries to contain"""

    max_len: int
    """Max total length of `key` tensors in the packed examples"""

    allow_shortcut: bool
    """Don't buffer examples that are at `max_len` on their own"""

    weight: float
    """Value to put on this example in the solver"""

    granularity: int
    """Granularity to run the solver at"""

    def get_quantized_value(self, val: int):
        """An example's cost, rounded **up**: overstating a cost can only under-fill a row."""
        return (val + self.granularity - 1) // self.granularity

    def get_quantized_max_len(self):
        """The budget, rounded **down**.

        Rounding the budget up would let the solver overspend whenever `max_len` is not a multiple of
        `granularity`: `sum(ceil(n_i/g)) <= ceil(max/g)` only bounds `sum(n_i)` by
        `g*ceil(max/g)`, which is above `max_len`. The collator pads to `max_len` with
        `allow_truncate=False`, so that surfaces as a hard failure at collate time.

        Flooring costs at most `granularity - 1` units of budget, and is a no-op at granularity 1
        (the multi-crop modes).
        """
        return self.max_len // self.granularity


@dataclasses.dataclass
class BufferedExample:
    example_id: int
    value: float
    quantized_lens: Dict[str, int]
    example: Dict


class DynamicSolver:
    """Pack examples by running a dynamic program to optimize what examples to pack"""

    def __init__(self, max_buffer_size: int, constraints: List[Constraint], verbosity=0,
                 pack_fn=None):
        self.max_buffer_size = max_buffer_size
        self._buffer: List[BufferedExample] = []
        self.verbosity = verbosity
        self.constraints = constraints
        self.pack_fn = pack_fn

    def _example_str(self, example):
        return ' '.join(f"{c.key}={len(example.get(c.key, []))}" for c in self.constraints)

    def get_buffered_example_ids(self):
        return [x.example_id for x in self._buffer]

    def __call__(self, example_id: int, example: Dict) -> List:
        # Maybe short-cut the example
        for constraint in self.constraints:
            if constraint.allow_shortcut:
                m = len(example[constraint.key])
                if constraint.get_quantized_value(m) >= constraint.get_quantized_max_len():
                    if self.verbosity > 1:
                        print(f"Example already at constraints: {self._example_str(example)}")
                    return self.pack_fn(example)

        # Build the `BufferedExample` with cached values/lengths
        quantized_lens = {}
        value = 0
        for c in self.constraints:
            if c.key in example:
                quantized_lens[c.key] = c.get_quantized_value(len(example[c.key]))
                value += len(example[c.key])*c.weight
            else:
                quantized_lens[c.key] = 0
        buffered_example = BufferedExample(
            example_id, quantized_lens=quantized_lens, value=value, example=example)

        if len(self._buffer) < self.max_buffer_size:
            self._buffer.append(buffered_example)
            if self.verbosity > 1:
                print(f"Add to pool: {self._example_str(example)}, buffer_sz{len(self._buffer)}")
            return None
        # else Buffer is full so we need to run the solver to make room

        if self.verbosity > 1:
            for c in self.constraints:
                print(f"{c.key}: {[len(x.example.get(c.key, [])) for x in self._buffer]}")

        # Run the solver on the full buffer
        if len(self.constraints) != 2:
            raise NotImplementedError("Solver currently only supports exactly 2 constraints")

        c1, c2 = list(self.constraints)
        indices = select_subset_2d_knapsack(
            [ex.quantized_lens[c1.key] for ex in self._buffer],
            [ex.quantized_lens[c2.key] for ex in self._buffer],
            c1.get_quantized_max_len(),
            c2.get_quantized_max_len(),
            [ex.value for ex in self._buffer]
        )
        if len(indices) == 0:
            raise RuntimeError("No indices returned by select_subset_2d_knapsack")

        if self.verbosity > 0:
            print(f"Yield {indices}")
            for c in self.constraints:
                vals = [len(self._buffer[i].example.get(c.key, ())) for i in indices]
                print(f"{c.key}: {sum(vals)} {vals}")

        # Pack and remove the selected example
        out = self.pack_fn(*(self._buffer[i].example for i in indices))
        for ix in sorted(indices, reverse=True):
            self._buffer.pop(ix)
        self._buffer.append(buffered_example)
        return out
