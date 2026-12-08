# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real-weight EAGLE4 chain verification and request-slot reuse on two NPUs."""

import pytest
from vllm import SamplingParams
from vllm.transformers_utils.utils import maybe_model_redirect

from tests.e2e.conftest import VllmRunner


@pytest.mark.parametrize("enforce_eager", [True, False])
def test_eagle4_chain_matches_target(enforce_eager):
    # Resolve existing local redirects before EngineArgs performs its offline
    # HF-cache lookup, which precedes ModelConfig's redirect handling.
    target_model = maybe_model_redirect("Qwen/Qwen3.8-27B")
    draft_model = maybe_model_redirect("EAGLE-Corp/Qwen3.8-27B-EAGLE4")
    sequence = "11,22,33,44,55,66,77,88,99,110,121,132,143,154,165,176"
    alternate_sequence = "21,42,63,84,105,126,147,168"
    questions = [
        ("What is 12 times 7? Give only the number.", "84"),
        ("Compute 56 minus 19. Give only the number.", "37"),
        ("A box holds 4 balls. How many balls are in 6 boxes? Give only the number.", "24"),
        (
            "Copy this sequence exactly once. Do not add spaces, markdown, explanations, or any other text:\n"
            + sequence,
            sequence,
        ),
    ]
    # Exercise long-context cache handling without using the model's ability
    # to solve a long-context arithmetic problem as the correctness oracle.
    background = "The following notes are background records.\n" + "".join(
        f"Record {i}: The blue crate has seven marbles and the red crate has nine.\n" for i in range(247)
    )
    for expected in (sequence, alternate_sequence):
        questions.append(
            (
                background + "\nIgnore the background records. Copy the following sequence exactly once. "
                "Do not calculate anything. Do not add spaces, markdown, explanations, or any other text:\n" + expected,
                expected,
            )
        )
    kwargs = dict(
        tensor_parallel_size=2,
        dtype="bfloat16",
        block_size=128,
        seed=42,
        language_model_only=True,
        max_model_len=8192,
        max_num_seqs=4,
        max_num_batched_tokens=1024,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
        async_scheduling=False,
        enforce_eager=enforce_eager,
        disable_log_stats=False,
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "decode_cudagraph_capture_request_sizes": [1, 2, 4],
        },
    )
    sampling = SamplingParams(temperature=0, max_tokens=128)
    with VllmRunner(target_model, **kwargs) as runner:
        tokenizer = runner.model.get_tokenizer()
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": question}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for question, _ in questions
        ]
        assert all(len(tokenizer.encode(prompt, add_special_tokens=False)) > 4096 for prompt in prompts[-2:])
        target = runner.model.generate(prompts, sampling)
        assert len(target) == len(questions)
        for (_, expected), output in zip(questions, target):
            assert output.outputs[0].text.strip() == expected
        target_ids = [list(output.outputs[0].token_ids) for output in target]
    with VllmRunner(
        target_model,
        speculative_config={
            "method": "eagle4",
            "model": draft_model,
            "num_speculative_tokens": 7,
        },
        **kwargs,
    ) as runner:
        # Reuse slots with different batch sizes after requests have completed.
        for indices in ([0, 1, 2, 3], [4], [5], [4, 3], [5, 0]):
            outputs = runner.model.generate([prompts[i] for i in indices], sampling)
            assert len(outputs) == len(indices)
            for index, output in zip(indices, outputs):
                assert output.outputs[0].text.strip() == questions[index][1]
                assert list(output.outputs[0].token_ids) == target_ids[index]
        counters = {metric.name: metric.value for metric in runner.model.get_metrics() if hasattr(metric, "value")}
        assert counters["vllm:spec_decode_num_draft_tokens"] > 0
        assert counters["vllm:spec_decode_num_accepted_tokens"] > 0
