# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""EAGLE4 low-rank candidate selection and exact selected-row scoring."""

import torch
import torch.nn.functional as F

# Bound the temporary FP32 full-head gather used by the CPU reference path.
_MAX_GATHER_ELEMENTS = 1 << 20
_CANDIDATE_TILE = 64


def local_candidates(
    hidden: torch.Tensor,
    down_proj: torch.Tensor,
    score_head: torch.Tensor,
    weight: torch.Tensor,
    num_candidates: int,
    vocab_start: int,
    vocab_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select candidates per vocabulary shard, excluding its padded rows.

    The low-rank projection selects candidates only; returned logits come from
    the draft's full trained head. IDs are in the target's global vocabulary.
    """
    if not 0 < num_candidates <= vocab_rows <= min(score_head.shape[0], weight.shape[0]):
        raise ValueError("EAGLE4 requires 0 < num_candidates <= vocab_rows <= head shard rows.")
    if vocab_start < 0:
        raise ValueError("EAGLE4 vocabulary shard start must be nonnegative.")
    projected = F.linear(hidden, down_proj).to(score_head.dtype)
    scores = F.linear(projected, score_head)
    indices = torch.topk(scores[:, :vocab_rows], num_candidates, dim=-1, sorted=False).indices
    logits = rescore_candidates(weight, hidden, indices)
    return logits, indices + vocab_start


def rescore_candidates(weight: torch.Tensor, hidden: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Dot each hidden row with its selected full-head rows in FP32.

    Round to the hidden dtype before returning FP32 logits. The NPU path reads
    ND storage directly; prepare the static head's ND layout after loading.
    """
    if hidden.device.type == "npu":
        from vllm_ascend.ops.triton.eagle4_head import gather_dot

        return gather_dot(weight, hidden, indices)
    rows, candidates = indices.shape
    output = torch.empty((rows, candidates), dtype=torch.float32, device=hidden.device)
    if rows == 0 or candidates == 0:
        return output
    candidate_tile = min(candidates, _CANDIDATE_TILE)
    row_tile = max(1, _MAX_GATHER_ELEMENTS // (candidate_tile * hidden.shape[1]))
    for start in range(0, rows, row_tile):
        x = hidden[start : start + row_tile].float().unsqueeze(-1)
        for col in range(0, candidates, candidate_tile):
            selected = weight[indices[start : start + row_tile, col : col + candidate_tile]].float()
            scores = torch.bmm(selected, x).squeeze(-1)
            output[start : start + row_tile, col : col + candidate_tile] = scores.to(hidden.dtype).float()
    return output


def pack_candidates(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Pack FP32 logit bits and integer IDs for one int32 TP all-gather."""
    return torch.cat((logits.contiguous().view(torch.int32), ids.to(torch.int32)), dim=1)


def unpack_candidates(packed: torch.Tensor, tp_size: int, candidates: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Undo rank-major packing without interleaving different batch rows."""
    rows = packed.shape[0]
    shards = packed.reshape(rows, tp_size, 2 * candidates)
    logits = shards[:, :, :candidates].contiguous().view(torch.float32).reshape(rows, tp_size * candidates)
    ids = shards[:, :, candidates:].to(torch.int64).reshape(rows, tp_size * candidates)
    return logits, ids


def candidates_to_logits(logits: torch.Tensor, ids: torch.Tensor, vocab_size: int, num_candidates: int) -> torch.Tensor:
    """Keep the global best candidates and expose their proposal to vLLM.

    Each TP rank contributes its local candidates, but the final proposal has
    only ``num_candidates`` entries, ranked by the rescored full-head logits.
    """
    if logits.shape[1] > num_candidates:
        logits, selected = torch.topk(logits, num_candidates, dim=-1, sorted=False)
        ids = ids.gather(1, selected)
    output = logits.new_full((logits.shape[0], vocab_size), -float("inf"))
    return output.scatter_(1, ids, logits)
