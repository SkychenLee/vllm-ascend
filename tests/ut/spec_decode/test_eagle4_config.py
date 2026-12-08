# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from transformers import PreTrainedConfig, Qwen3_5Config
from vllm.config import ModelConfig
from vllm.transformers_utils.config import get_config
from vllm.v1.worker.gpu.spec_decode.speculator_config import get_custom_speculator_config_class

from vllm_ascend.worker.v2.spec_decode.eagle4.config import (
    Eagle4SpeculatorConfig,
    normalize_eagle4_config,
    register_eagle4,
    validate_eagle4_runtime,
)


def checkpoint():
    return SimpleNamespace(
        architectures=["LlamaForCausalLMEagle4"],
        num_hidden_layers=1,
        hidden_size=5120,
        target_hidden_size=5120,
        vocab_size=248320,
        draft_vocab_size=248320,
        efficient_lm_head_config={"type": "low_rank", "rank": 128, "num_candidates": 128},
        eagle_config={"use_aux_hidden_state": True, "eagle_aux_hidden_state_layer_ids": [3, 31, 59]},
        fc_norm=True,
        norm_output=True,
        sliding_window=4096,
        use_sliding_window=True,
    )


def normalize(config):
    return normalize_eagle4_config(config, lambda value: value)


def test_hf_parser_model_type_probe_preserves_upstream_override():
    probe = PreTrainedConfig(architectures=[""], model_type="dummy_llama")
    calls = []

    def upstream(config):
        calls.append(config)
        return config

    assert normalize_eagle4_config(probe, upstream) is probe
    assert calls == [probe]
    assert probe.model_type == "dummy_llama"
    assert not hasattr(probe, "eagle_aux_hidden_state_layer_ids")


@pytest.mark.parametrize(
    ("model_type", "architectures"),
    [("llama", [""]), ("dummy_llama", ["LlamaForCausalLM"]), ("dummy_llama", [])],
)
def test_only_the_exact_parser_probe_bypasses_early_validation(model_type, architectures):
    config = PreTrainedConfig(model_type=model_type, architectures=architectures)
    with pytest.raises(ValueError, match="requires a LlamaForCausalLMEagle4 checkpoint"):
        normalize(config)


def test_real_hf_parser_invokes_override_before_and_after_loading(tmp_path):
    config = {
        **vars(checkpoint()),
        "model_type": "llama",
        "num_attention_heads": 40,
        "num_key_value_heads": 40,
        "head_dim": 128,
        "intermediate_size": 16384,
        "max_position_embeddings": 262144,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    spec = SimpleNamespace(target_model_config=SimpleNamespace(hf_overrides={}))
    # Exercise the same parser and composed callable used by the draft's
    # ModelConfig, not just a manually constructed approximation of its probe.
    parsed = get_config(
        str(tmp_path),
        trust_remote_code=False,
        config_format="hf",
        hf_overrides_fn=Eagle4SpeculatorConfig.draft_hf_overrides(spec),
    )
    assert parsed.model_type == "llama"
    assert parsed.architectures == ["LlamaForCausalLMEagle4"]
    assert parsed.eagle_aux_hidden_state_layer_ids == (4, 32, 60)
    assert parsed.sliding_window == 4096


def test_adaptation_never_accepts_the_parser_probe_as_a_checkpoint():
    spec = SimpleNamespace(
        draft_model_config=SimpleNamespace(hf_config=PreTrainedConfig(architectures=[""], model_type="dummy_llama")),
        target_model_config=SimpleNamespace(),
    )
    with pytest.raises(ValueError, match="requires a LlamaForCausalLMEagle4 checkpoint"):
        Eagle4SpeculatorConfig.adapt_draft_model_config(spec)


def test_adaptation_revalidates_checkpoint_fields():
    config = normalize(checkpoint())
    config.efficient_lm_head_config["rank"] = 0
    spec = SimpleNamespace(draft_model_config=SimpleNamespace(hf_config=config), target_model_config=SimpleNamespace())
    with pytest.raises(ValueError, match="rank must be a positive integer"):
        Eagle4SpeculatorConfig.adapt_draft_model_config(spec)


def test_checkpoint_output_layers_are_converted_once():
    config = normalize(checkpoint())
    assert config.eagle_aux_hidden_state_layer_ids == (4, 32, 60)
    assert config.eagle_config["eagle_aux_hidden_state_layer_ids"] == [3, 31, 59]
    before = deepcopy(vars(config))
    normalize(config)
    assert vars(config) == before
    assert config.layer_types == ["sliding_attention"]
    assert config.sliding_window == 4096
    assert config.fc_norm and config.norm_output


@pytest.mark.parametrize("layers", [[3, 59, 31], [3, 3, 59], [-1, 31, 59], [True, 31, 59], [3, 31], None])
def test_invalid_aux_layers(layers):
    config = checkpoint()
    config.eagle_config["eagle_aux_hidden_state_layer_ids"] = layers
    with pytest.raises(ValueError, match="auxiliary output layer"):
        normalize(config)


@pytest.mark.parametrize("field", ["rank", "num_candidates"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "128", None])
def test_invalid_candidate_dimensions(field, value):
    config = checkpoint()
    config.efficient_lm_head_config[field] = value
    with pytest.raises(ValueError, match="positive integer"):
        normalize(config)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("architectures", ["LlamaForCausalLMEagle3"]),
        ("num_hidden_layers", 2),
        ("draft_vocab_size", 32000),
        ("sliding_window", 1),
        ("quantization_config", {"quant_method": "fp8"}),
        ("attn_norm", True),
        ("enable_moe", True),
        ("enable_post_mlp_norm", True),
        ("enable_2hs", True),
        ("use_rope", False),
        ("logit_scale", 2.0),
        ("num_aux_hidden_states", 2),
        ("layer_types", ["full_attention"]),
    ],
)
def test_unsupported_checkpoints(field, value):
    config = checkpoint()
    setattr(config, field, value)
    with pytest.raises(ValueError):
        normalize(config)


def test_explicit_full_attention_and_legacy_fc_norm():
    config = checkpoint()
    config.use_sliding_window = False
    config.fc_norm = False
    config.enable_fc_norm = True
    normalize(config)
    assert config.sliding_window is None
    assert config.layer_types == ["full_attention"]
    assert config.fc_norm


def test_registers_custom_method_on_eagle3_execution_contract():
    register_eagle4()
    register_eagle4()
    config_class = get_custom_speculator_config_class("eagle4")
    assert config_class is Eagle4SpeculatorConfig
    assert config_class.base_method == "eagle3"
    assert config_class.uses_target_hidden_states
    assert config_class.one_token_draft_decodes
    spec = SimpleNamespace(draft_model_config=SimpleNamespace(hf_config=checkpoint()))
    assert config_class(spec).uses_aux_hidden_states


def spec_config(**updates):
    config = SimpleNamespace(
        rejection_sample_method="standard",
        quantization=None,
        draft_lm_head_quantization=None,
        parallel_drafting=False,
        use_local_argmax_reduction=False,
        enable_adaptive_verification=False,
        num_speculative_tokens_per_batch_size=None,
        draft_tensor_parallel_size=2,
        target_parallel_config=SimpleNamespace(tensor_parallel_size=2),
    )
    for key, value in updates.items():
        setattr(config, key, value)
    return config


def test_fixed_chain_options():
    Eagle4SpeculatorConfig.apply_options(spec_config())


@pytest.mark.parametrize(
    ("vocab", "hidden", "layers", "valid"),
    [(248320, 5120, 64, True), (151936, 5120, 64, False), (248320, 4096, 64, False), (248320, 5120, 60, False)],
)
def test_checkpoint_target_compatibility(vocab, hidden, layers, valid):
    spec = SimpleNamespace(
        draft_model_config=SimpleNamespace(hf_config=normalize(checkpoint())),
        target_model_config=SimpleNamespace(
            get_vocab_size=lambda: vocab,
            get_hidden_size=lambda: hidden,
            get_total_num_hidden_layers=lambda: layers,
        ),
    )
    if valid:
        Eagle4SpeculatorConfig.adapt_draft_model_config(spec)
    else:
        with pytest.raises(ValueError):
            Eagle4SpeculatorConfig.adapt_draft_model_config(spec)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rejection_sample_method", "synthetic"),
        ("quantization", "fp8"),
        ("draft_lm_head_quantization", "fp8"),
        ("parallel_drafting", True),
        ("use_local_argmax_reduction", True),
        ("enable_adaptive_verification", True),
        ("num_speculative_tokens_per_batch_size", {1: 3}),
        ("draft_tensor_parallel_size", 1),
    ],
)
def test_unsupported_execution_options(field, value):
    with pytest.raises(ValueError):
        Eagle4SpeculatorConfig.apply_options(spec_config(**{field: value}))


def runtime_config(model_config):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_dbo=False,
        ),
        model_config=model_config,
        lora_config=None,
        kv_transfer_config=None,
        cache_config=SimpleNamespace(cache_dtype="auto"),
    )


@pytest.mark.parametrize(
    ("options", "supports_multimodal_inputs"),
    [
        ({"language_model_only": True}, False),
        ({"language_model_only": False}, True),
        ({"limit_mm_per_prompt": {"image": 0, "video": 0}}, False),
        ({"language_model_only": True, "enable_mm_embeds": True}, True),
    ],
)
def test_runtime_uses_real_model_config_multimodal_capability(tmp_path, options, supports_multimodal_inputs):
    # Exercise ModelConfig.__post_init__, its InitVar-to-MultiModalConfig
    # transfer and the real capability property. A Namespace with a stored
    # language_model_only attribute hides the production regression.
    Qwen3_5Config(
        architectures=["Qwen3_5ForConditionalGeneration"],
        text_config={
            "vocab_size": 128,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "max_position_embeddings": 128,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        },
    ).save_pretrained(tmp_path)
    model_config = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        enforce_eager=True,
        max_model_len=128,
        dtype="bfloat16",
        **options,
    )
    assert model_config.is_multimodal_model
    assert model_config.language_model_only is False  # InitVar's class default.
    assert model_config.multimodal_config.language_model_only is options.get("language_model_only", False)
    assert model_config.supports_multimodal_inputs is supports_multimodal_inputs
    config = runtime_config(model_config)
    if supports_multimodal_inputs:
        with pytest.raises(ValueError, match="language-model-only"):
            validate_eagle4_runtime(config)
    else:
        validate_eagle4_runtime(config)


def test_runtime_rejects_pipeline_parallelism():
    config = runtime_config(None)
    config.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(ValueError, match="TP only"):
        validate_eagle4_runtime(config)
