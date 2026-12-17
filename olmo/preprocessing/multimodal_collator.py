from typing import Dict, Any, List, Optional, Union

import numpy as np
import torch

from olmo import tokenizer
from olmo.preprocessing.preprocessor_utils import TensorSpec, VariablePaddingSpec

numpy_to_torch_dtype_dict = {
    np.dtype("bool"): torch.bool,
    np.dtype("uint8"): torch.uint8,
    np.dtype("int8"): torch.int8,
    np.dtype("int16"): torch.int16,
    np.dtype("int32"): torch.int32,
    np.dtype("int64"): torch.int64,
    np.dtype("float16"): torch.float16,
    np.dtype("float32"): torch.float32,
    np.dtype("float64"): torch.float64,
    np.dtype("complex64"): torch.complex64,
    np.dtype("complex128"): torch.complex128,
    np.bool: torch.bool,
    np.uint8: torch.uint8,
    np.int8: torch.int8,
    np.int16: torch.int16,
    np.int32: torch.int32,  
    np.int64: torch.int64,
    np.float16: torch.float16,
    np.float32: torch.float32,
    np.float64: torch.float64,
    np.complex64: torch.complex64,
    np.complex128: torch.complex128,
}


def _collate(tensors, max_shape=None, dtype=None, pad=None, pad_value=-1, allow_truncate=True,
             transpose=None):
    """Stack `tensors` into a batch, right-padding each to a common shape.

    :param transpose: axis permutation to apply before padding and undo afterwards. Padding and
        truncation always act on axis 0, so this is how a key whose sequence axis is not axis 0
        (multimodal RoPE `position_ids`, which are `[n_axes, seq_len]`) gets padded along the right
        axis. `max_shape` must be given in transposed order.
    """
    if transpose is not None:
        tensors = [x.transpose(transpose) if x is not None else None for x in tensors]
    batch_shape = np.stack([x.shape for x in tensors if x is not None], 0).max(0)
    if pad == "to_max":
        row_shape = np.array(max_shape)
        assert np.all(batch_shape[1:] <= row_shape[1:])
        if not allow_truncate:
            if batch_shape[0] > row_shape[0]:
                raise ValueError(f"Shape {batch_shape[0]} exceeds max shape {row_shape[0]}")
            assert batch_shape[0] <= row_shape[0]
    elif pad is None:
        row_shape = batch_shape
    else:
        raise NotImplementedError(pad)

    # get the max per dim for all the dims in [1:] in tensor
    tensor = [x for x in tensors if x is not None][0]
    arr = np.full([len(tensors)] + row_shape.tolist(), pad_value,
                  dtype=dtype or tensor.dtype)
    for ix, tensor in enumerate(tensors):
        if tensor is not None:
            t = tensor[:row_shape[0]]
            slices = tuple(slice(None, dim) for dim in t.shape)
            arr[(ix,) + slices] = t
    if transpose is not None:
        # Undo the permutation, keeping the new batch dim in front
        arr = arr.transpose((0,) + tuple(np.argsort(transpose) + 1))
    return torch.from_numpy(np.ascontiguousarray(arr))


class MMCollator:
    """Converts list of examples from our datasets into a tensor batch"""
    TEXT_KEYS = ["input_tokens", "target_tokens", "loss_masks", "subsegment_ids", "position_ids"]

    def __init__(self, special_tokens,
                 shapes_to_pad_to: Optional[Dict[str, Union[VariablePaddingSpec, TensorSpec]]]=None,
                 include_metadata=True, pad=None, skip_padding=None):
        """
        :param max_text_len: truncate examples longer than this length
        :param include_metadata: whether to include the metadata in the out batch
        :param pad: how to pad the tensors
        :param max_crops: max number of crops to use if padding to the max sequence length
        """
        if pad:
            assert shapes_to_pad_to is not None
        self.shapes_to_pad_to = shapes_to_pad_to
        self.include_metadata = include_metadata
        self.pad = pad
        self._special_tokens = np.array([
            special_tokens[tokenizer.IM_END_TOKEN],
            special_tokens[tokenizer.IM_START_TOKEN],
            special_tokens[tokenizer.IM_COL_TOKEN],
            special_tokens[tokenizer.IMAGE_LOW_RES_TOKEN],
            special_tokens[tokenizer.IMAGE_PATCH_TOKEN],
        ])[None, :]

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        assert len(batch) > 0, "Given an empty batch"
        keys = batch[0].keys()
        if self.pad is not None:
            max_sequence_len = self.shapes_to_pad_to["tokens"].shape[0]
            # Sanity checks
            for ex in batch:
                if np.any(self._special_tokens == ex["input_tokens"][max_sequence_len:][:, None]):
                    raise ValueError("An image would have gotten truncated!")
                if np.any(ex["loss_masks"] != 0) and np.all(ex["loss_masks"][:max_sequence_len] == 0):
                    raise ValueError("All loss tokens truncated!")
        else:
            max_sequence_len = None

        # Collate text fields
        out = {}
        for key in self.TEXT_KEYS:
            # If one example has subsegment_ids, all examples need it as well
            # Note it is okay if some batches have subsegment_ids and some (for different devices)
            # don't since it only used to modify the attention mask
            if key == "subsegment_ids":
                if any(key in ex for ex in batch):
                    for ex in batch:
                        if "subsegment_ids" not in ex:
                            ex["subsegment_ids"] = np.ones_like(ex["input_tokens"])
                else:
                    continue
            dtype = np.float32 if key == "loss_masks" else np.int64
            if key == "loss_masks":
                pad_value = 0
            else:
                pad_value = -1
            tensors = [ex.get(key) for ex in batch]
            max_shape = None if max_sequence_len is None else [max_sequence_len]
            transpose = None
            if key == "position_ids":
                sample = next((x for x in tensors if x is not None), None)
                if sample is not None and sample.ndim == 2:
                    if sample.shape[-1] == 3:
                        # Molmo3 tiled M-RoPE emits [seq_len, n_axes].
                        max_shape = (
                            None if max_sequence_len is None
                            else [max_sequence_len, sample.shape[-1]]
                        )
                    else:
                        # The dynamic-resolution path emits [n_axes, seq_len].
                        max_shape = (
                            None if max_sequence_len is None
                            else [max_sequence_len, sample.shape[0]]
                        )
                        transpose = (1, 0)
            out[key] = _collate(
                tensors, max_shape, dtype, pad_value=pad_value, pad=self.pad, transpose=transpose)

        # Collate any other fields
        for key, spec in self.shapes_to_pad_to.items():
            if key == "tokens":
                continue
            tensors = [ex.get(key) for ex in batch]
            if all(x is None for x in tensors):
                if self.pad is not None:
                    # Create an all-padding input, we might need this to make sure each device
                    # in a FSDP setup gets the same inputs
                    pad_value = 0 if spec.dtype == np.uint8 else -1
                    out[key] = torch.full(
                        [len(tensors)] + list(spec.shape), pad_value,
                        dtype=numpy_to_torch_dtype_dict[spec.dtype],
                    )
            else:
                if isinstance(spec, VariablePaddingSpec):
                    pad = None
                else:
                    pad = self.pad
                pad_value = 0 if spec.dtype == np.uint8 else -1
                out[key] = _collate([ex.get(key) for ex in batch], spec.shape,
                                        dtype=spec.dtype, pad=pad, pad_value=pad_value, allow_truncate=False)

        if any("n_truncated" in ex for ex in batch):
            out["n_truncated"] = _collate([
                ex.get("n_truncated") for ex in batch],
                None, dtype=np.int64, allow_truncate=False)

        out["input_ids"] = out.pop("input_tokens")
        if "target_tokens" in out:
            out["labels"] = out.pop("target_tokens")

        # Maybe add metdata or worker state
        if "data_worker_state" in batch[0]:
            out["data_worker_state"] = [ex["data_worker_state"] for ex in batch]
        if self.include_metadata:
            out["metadata"] = [ex.get("metadata", {}) for ex in batch]
        return out
