# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import sys
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml


@pytest.fixture
def harness(monkeypatch):
    # Load the actual harness without importing optional lm-eval model backends
    # or the E2E conftest. Evaluation is replaced only at its public call boundary.
    monkeypatch.setitem(sys.modules, "lm_eval", ModuleType("lm_eval"))
    path = Path(__file__).resolve().parents[1] / "e2e/models/test_lm_eval_correctness.py"
    spec = importlib.util.spec_from_file_location("lm_eval_model_args_under_test", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_existing_model_argument_defaults_are_unchanged(harness):
    assert harness.build_model_args({"model_name": "fixture/target"}, 2) == {
        "pretrained": "fixture/target",
        "tensor_parallel_size": 2,
        "dtype": "auto",
        "trust_remote_code": False,
        "max_model_len": 4096,
    }


def test_explicit_none_does_not_override_wrapper_or_engine_defaults(harness):
    fields = (
        "speculative_config",
        "language_model_only",
        "enable_prefix_caching",
        "async_scheduling",
        "max_num_seqs",
        "max_num_batched_tokens",
        "compilation_config",
        "seed",
        "max_gen_toks",
    )
    model_args = harness.build_model_args({"model_name": "fixture/target", "serve": dict.fromkeys(fields)}, 2)
    assert all(field not in model_args for field in fields)


def test_evaluation_receives_speculation_and_generation_settings(harness, monkeypatch, tmp_path):
    serve = {
        "tensor_parallel_size": 2,
        "dtype": "bfloat16",
        "max_model_len": 8192,
        "speculative_config": {
            "method": "eagle4",
            "model": "fixture/draft",
            "num_speculative_tokens": 7,
        },
        "language_model_only": True,
        "enable_prefix_caching": False,
        "async_scheduling": False,
        "max_num_seqs": 32,
        "max_num_batched_tokens": 2048,
        "compilation_config": {
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "decode_cudagraph_capture_request_sizes": [1, 2, 4, 8, 16, 32],
        },
        "seed": 0,
        "enable_thinking": False,
        "max_gen_toks": 1024,
    }
    config = {
        "model_name": "fixture/target",
        "serve": serve,
        "tasks": [{"name": "gsm8k", "metrics": [{"name": "exact_match,strict-match", "value": 1.0}]}],
        "num_fewshot": 8,
        "apply_chat_template": True,
        "fewshot_as_multiturn": True,
    }
    before = deepcopy(config)
    harness.build_model_args(config, 1)
    assert config == before
    config_file = tmp_path / "model.yaml"
    config_file.write_text(yaml.safe_dump(config))
    calls = []

    def evaluate(**kwargs):
        calls.append(kwargs)
        return {"results": {"gsm8k": {"exact_match,strict-match": 1.0, "exact_match_stderr,strict-match": 0.0}}}

    monkeypatch.setattr(harness.lm_eval, "simple_evaluate", evaluate, raising=False)
    monkeypatch.setattr(harness, "generate_report", lambda *args: None)
    # Exercise YAML loading -> build_model_args -> simple_evaluate, including
    # the existing precedence of serve.tensor_parallel_size over the fixture.
    harness.test_lm_eval_correctness_param(config_file, 1, tmp_path, SimpleNamespace())
    assert len(calls) == 1
    actual = calls[0]
    assert actual["model"] == "vllm"
    assert actual["model_args"] == {"pretrained": "fixture/target", "trust_remote_code": False, **serve}
    assert isinstance(actual["model_args"]["speculative_config"], dict)
    assert isinstance(actual["model_args"]["compilation_config"], dict)
    assert actual["num_fewshot"] == 8
    assert actual["apply_chat_template"] is True
    assert actual["fewshot_as_multiturn"] is True
    assert actual["tasks"] == ["gsm8k"]
    assert actual["batch_size"] == "auto"
    assert actual["limit"] is None
