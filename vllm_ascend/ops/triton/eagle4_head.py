# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Selected LM-head dot products without a [batch, candidates, hidden] gather."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_candidates"])
def _gather_dot_kernel(
    weight_ptr,
    hidden_ptr,
    indices_ptr,
    output_ptr,
    weight_row_stride,
    weight_col_stride,
    hidden_row_stride,
    hidden_col_stride,
    index_row_stride,
    index_col_stride,
    num_candidates,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    candidate = tl.program_id(1)
    token = tl.load(indices_ptr + row * index_row_stride + candidate * index_col_stride)
    columns = tl.arange(0, BLOCK_SIZE)
    weight = tl.load(
        weight_ptr + token.to(tl.int64) * weight_row_stride + columns * weight_col_stride,
        mask=columns < HIDDEN_SIZE,
        other=0,
    )
    hidden = tl.load(
        hidden_ptr + row * hidden_row_stride + columns * hidden_col_stride,
        mask=columns < HIDDEN_SIZE,
        other=0,
    )
    score = tl.sum(weight.to(tl.float32) * hidden.to(tl.float32), axis=0)
    tl.store(output_ptr + row * num_candidates + candidate, score)


def gather_dot(weight: torch.Tensor, hidden: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Return [batch, candidates] FP32 logits; inputs are not modified.

    Inputs use ND storage and may have noncontiguous logical strides. Indices
    must refer to valid weight rows; callers ensure this without a device sync.
    """
    if weight.ndim != 2 or hidden.ndim != 2 or indices.ndim != 2:
        raise ValueError("EAGLE4 gather_dot expects three two-dimensional tensors.")
    if hidden.shape[1] == 0 or hidden.shape[1] != weight.shape[1] or indices.shape[0] != hidden.shape[0]:
        raise ValueError("EAGLE4 gather_dot hidden sizes and batch dimensions must match.")
    if hidden.dtype not in (torch.float16, torch.bfloat16, torch.float32) or weight.dtype != hidden.dtype:
        raise TypeError("EAGLE4 gather_dot requires matching FP16, BF16 or FP32 hidden and weight tensors.")
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("EAGLE4 gather_dot indices must be int32 or int64.")
    if weight.device != hidden.device or indices.device != hidden.device:
        raise ValueError("EAGLE4 gather_dot inputs must be on the same device.")
    rows, candidates = indices.shape
    # Store in the draft dtype before promotion. Triton-Ascend can eliminate
    # an in-register FP32 -> BF16/FP16 -> FP32 cast pair, losing the required
    # head-output rounding even though the results pass a loose tolerance.
    output = torch.empty((rows, candidates), device=hidden.device, dtype=hidden.dtype)
    if rows and candidates:
        _gather_dot_kernel[(rows, candidates)](
            weight,
            hidden,
            indices,
            output,
            *weight.stride(),
            *hidden.stride(),
            *indices.stride(),
            candidates,
            HIDDEN_SIZE=hidden.shape[1],
            BLOCK_SIZE=triton.next_power_of_2(hidden.shape[1]),
        )
    return output.float()
