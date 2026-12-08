# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.eagle4_head import gather_dot


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("batch,candidates,hidden_size", [(1, 128, 5120), (16, 128, 5120), (3, 7, 129), (0, 128, 5120)])
@torch.inference_mode()
def test_eagle4_selected_head_accuracy(dtype, batch, candidates, hidden_size):
    # Real Qwen3.8 draft dimensions are H=5120, C=128. V is reduced because
    # unselected rows do not participate in this operator or its specialization.
    generator = torch.Generator().manual_seed(123)
    weight = (torch.randn(257, hidden_size, generator=generator) / hidden_size**0.5).to(dtype)
    hidden = torch.randn(batch, hidden_size, generator=generator).to(dtype)
    indices = torch.randint(257, (batch, candidates), generator=generator)
    golden = (weight[indices].double() * hidden.double().unsqueeze(1)).sum(-1).to(dtype).float()
    actual = gather_dot(weight.npu(), hidden.npu(), indices.npu()).cpu()
    assert actual.dtype == torch.float32
    # A float->draft->float cast inside a Triton kernel can be optimized away;
    # tolerance alone cannot detect the missing rounding step.
    torch.testing.assert_close(actual, actual.to(dtype).float(), rtol=0, atol=0)
    if actual.numel() == 0:
        assert actual.shape == golden.shape
        return
    # The result is FP32 storage with draft-dtype rounding, so apply the
    # repository accuracy criteria for the underlying draft dtype.
    rtol, atol, max_error = {
        torch.bfloat16: (2**-6, 2**-6, 1.0),
        torch.float16: (2**-9, 2**-9, 0.1),
        torch.float32: (2**-10, 2**-16, 0.01),
    }[dtype]
    error = (actual - golden).abs()
    assert (error <= atol + rtol * golden.abs()).float().mean() >= 0.99
    assert error.max() <= max_error


@torch.inference_mode()
def test_eagle4_strided_inputs_and_graph_replay():
    generator = torch.Generator().manual_seed(89)
    weight = torch.randn(257, 258, generator=generator, dtype=torch.float32).npu()[:, ::2]
    hidden = torch.randn(6, 258, generator=generator, dtype=torch.float32).npu()[::2, ::2]
    indices = torch.randint(257, (3, 14), generator=generator, dtype=torch.int32).npu()[:, ::2]
    gather_dot(weight, hidden, indices)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = gather_dot(weight, hidden, indices)
    for offset in (1.0, 2.0):
        hidden.add_(offset)
        graph.replay()
        expected = (hidden.cpu().double() @ weight.cpu().double().T).gather(1, indices.cpu().long()).float()
        torch.testing.assert_close(output.cpu(), expected, rtol=2**-10, atol=2**-16)
