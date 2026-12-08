# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import pytest
import torch

from vllm_ascend.worker.v2.spec_decode.eagle4.head import (
    candidates_to_logits,
    local_candidates,
    pack_candidates,
    rescore_candidates,
    unpack_candidates,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch,candidates,hidden_size", [(1, 1, 17), (3, 128, 5120), (0, 128, 5120), (2, 0, 31)])
def test_rescore_matches_full_head(dtype, batch, candidates, hidden_size):
    generator = torch.Generator().manual_seed(12)
    weight = torch.randn(257, hidden_size, generator=generator).to(dtype)
    hidden = torch.randn(batch, hidden_size, generator=generator).to(dtype)
    indices = torch.randint(257, (batch, candidates), generator=generator)
    expected = (hidden.float() @ weight.float().T).gather(1, indices).to(dtype).float()
    actual = rescore_candidates(weight, hidden, indices)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0.008 if dtype == torch.bfloat16 else 1e-3, atol=1e-4)


def test_strided_inputs_and_repeated_candidates():
    generator = torch.Generator().manual_seed(3)
    weight = torch.randn(17, 62, generator=generator)[:, ::2]
    hidden = torch.randn(4, 62, generator=generator)[::2, ::2]
    indices = torch.tensor([[5, 99, 5, 99, 16, 99], [0, 99, 16, 99, 16, 99]], dtype=torch.int32)[:, ::2]
    actual = rescore_candidates(weight, hidden, indices)
    expected = (hidden @ weight.T).gather(1, indices.long())
    torch.testing.assert_close(actual, expected)


def test_local_selection_excludes_padding_and_uses_full_head_scores():
    # Low-rank row 2 ranks first but its full-head score is smaller than row 1.
    hidden = torch.tensor([[1.0, 2.0], [2.0, 1.0]])
    down_proj = torch.tensor([[1.0, 1.0]])
    score_head = torch.tensor([[0.0], [1.0], [2.0], [1e6]])
    weight = torch.tensor([[0.0, 0.0], [4.0, 2.0], [-1.0, 1.0], [1e6, 1e6]])
    logits, ids = local_candidates(hidden, down_proj, score_head, weight, 2, 11, 3)
    assert ids.sort(-1).values.tolist() == [[12, 13], [12, 13]]
    expected = (hidden @ weight.T).gather(1, ids - 11)
    torch.testing.assert_close(logits, expected)


@pytest.mark.parametrize("vocab_rows,candidates", [(0, 1), (3, 0), (3, 4), (5, 1)])
def test_invalid_candidate_dimensions(vocab_rows, candidates):
    with pytest.raises(ValueError, match="num_candidates"):
        local_candidates(
            torch.ones(1, 2), torch.ones(1, 2), torch.ones(4, 1), torch.ones(4, 2), candidates, 0, vocab_rows
        )


def test_tp_packing_preserves_bits_large_ids_and_batch_rows():
    scores = [torch.tensor([[1.25, -float("inf")], [-0.0, 7.0]]), torch.tensor([[3.0, -5.0], [8.5, float("inf")]])]
    # IDs above 2**24 must survive without an intermediate FP32 conversion.
    ids = [torch.tensor([[1, 2**24 + 1], [21, 22]]), torch.tensor([[2**24 + 3, 7], [31, 32]])]
    gathered = torch.cat([pack_candidates(s, i) for s, i in zip(scores, ids)], dim=1)
    actual_scores, actual_ids = unpack_candidates(gathered, tp_size=2, candidates=2)
    torch.testing.assert_close(actual_scores.view(torch.int32), torch.cat(scores, dim=1).view(torch.int32))
    torch.testing.assert_close(actual_ids, torch.cat(ids, dim=1))


def test_tp_proposal_selects_global_candidates_by_exact_scores():
    logits = torch.tensor([[1.0, 4.0, 3.0, 2.0], [8.0, 7.0, 5.0, 6.0]])
    ids = torch.tensor([[0, 2, 5, 7], [1, 3, 4, 6]])
    actual = candidates_to_logits(logits, ids, vocab_size=8, num_candidates=2)
    expected = torch.full((2, 8), -float("inf"))
    expected[0, 2], expected[0, 5] = 4.0, 3.0
    expected[1, 1], expected[1, 3] = 8.0, 7.0
    torch.testing.assert_close(actual, expected)
    assert torch.isfinite(actual).sum(-1).tolist() == [2, 2]
    torch.testing.assert_close(actual.softmax(-1).sum(-1), torch.ones(2))


def test_all_candidates_recovers_full_draft_distribution():
    generator = torch.Generator().manual_seed(42)
    hidden = torch.randn(3, 17, generator=generator)
    weight = torch.randn(31, 17, generator=generator)
    down = torch.randn(4, 17, generator=generator)
    score = torch.randn(31, 4, generator=generator)
    logits, ids = local_candidates(hidden, down, score, weight, 31, 0, 31)
    actual = candidates_to_logits(logits, ids, 31, 31)
    torch.testing.assert_close(actual.softmax(-1), (hidden @ weight.T).softmax(-1))


def test_empty_batch_tp_roundtrip():
    scores = torch.empty(0, 128, dtype=torch.float32)
    ids = torch.empty(0, 128, dtype=torch.int64)
    packed = torch.cat([pack_candidates(scores, ids)] * 2, dim=1)
    scores, ids = unpack_candidates(packed, 2, 128)
    actual = candidates_to_logits(scores, ids, 248320, 128)
    assert actual.shape == (0, 248320)
