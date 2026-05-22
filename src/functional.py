from typing import Literal

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence


def apply_pooling(tensor: torch.Tensor, pooling: str = "mean", dim: int = None, mask: torch.Tensor = None):
    if mask is not None:
        tensor = torch.masked_select(tensor, mask)
        if tensor.numel() == 0:
            raise ValueError("Tensor is empty after masking.")

    if pooling == "mean":
        pooled = torch.mean(tensor, dim=dim)
    elif pooling == "sum":
        pooled = torch.sum(tensor, dim=dim)
    else:
        raise ValueError(f"Unsupported pooling method: {pooling}.")
    return pooled


def pad2width(
    tensor: torch.Tensor, width: int, padding_value: int = 0, padding_side: Literal["left", "right"] = "right"
) -> torch.Tensor:
    assert tensor.shape[-1] <= width, f"{tensor.shape=} > {width=}"
    if tensor.shape[-1] < width:
        pad_amount = width - tensor.shape[-1]
        if padding_side == "left":
            padding = (pad_amount, 0)
        elif padding_side == "right":
            padding = (0, pad_amount)
        else:
            raise ValueError(f"Unsupported padding side: {padding_side}. Use 'left' or 'right'.")
        return torch.nn.functional.pad(tensor, padding, value=padding_value)
    return tensor


def numpy2tensors(data, dtype: str = None, device: str = None):
    """Convert numpy array or list to tensor."""
    return [torch.as_tensor(list(d) if isinstance(d, np.ndarray) else d, dtype=dtype, device=device) for d in data]


def numpy2tensor(
    data,
    dtype=None,
    device=None,
    batch_first: bool = True,
    padding_value: int = 0,
    padding_side: Literal["left", "right"] = "right",
    padding_width: int = None,
):
    tensors = numpy2tensors(data, dtype=dtype, device=device)
    tensors = pad_sequence(tensors, batch_first=batch_first, padding_value=padding_value, padding_side=padding_side)
    if padding_width is not None:
        tensors = pad2width(tensors, padding_width, padding_value=padding_value, padding_side=padding_side)
    return tensors


def select_tensors(tensor1: torch.Tensor, tensor2: torch.Tensor, selector: torch.Tensor):
    """
    根据01向量选择tensor

    Args:
        tensor1: [batch_size, sequence_length]
        tensor2: [batch_size, sequence_length]
        selector: [batch_size] 或 [batch_size, sequence_length] 01向量

    Returns:
        result: [batch_size, sequence_length]
    """
    # selector为0时选tensor1，为1时选tensor2
    if selector.dim() == 1:
        # 如果是[batch_size]，扩展为[batch_size, 1]以便广播
        selector = selector.unsqueeze(1)
    return torch.where(selector.bool(), tensor2, tensor1)
