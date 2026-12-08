# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EAGLE4's autoregressive chain uses the existing EAGLE3 execution contract."""

from functools import partial
from typing import Any

from transformers import PreTrainedConfig
from vllm.v1.worker.gpu.spec_decode.eagle.config import Eagle3SpeculatorConfig

EAGLE4_ARCH = "LlamaForCausalLMEagle4"


def normalize_eagle4_config(config: Any, upstream_override: Any) -> Any:
    # The HF parser first calls a callable override on this exact sentinel to
    # discover a model_type rewrite, before loading the real checkpoint config.
    # Preserve the upstream transform, but defer checkpoint-only validation.
    is_model_type_probe = (
        type(config) is PreTrainedConfig
        and getattr(config, "model_type", None) == "dummy_llama"
        and getattr(config, "architectures", None) == [""]
    )
    config = upstream_override(config)
    if is_model_type_probe:
        return config
    return _normalize_eagle4_checkpoint(config)


def _normalize_eagle4_checkpoint(config: Any) -> Any:
    if EAGLE4_ARCH not in (config.architectures or ()):
        raise ValueError("method='eagle4' requires a LlamaForCausalLMEagle4 checkpoint.")
    if config.num_hidden_layers != 1:
        raise ValueError("Ascend EAGLE4 currently supports one draft decoder layer.")
    for name in ("attn_norm", "enable_moe", "enable_post_mlp_norm", "enable_2hs"):
        if getattr(config, name, False):
            raise ValueError(f"Ascend EAGLE4 does not support {name} checkpoints.")
    if not getattr(config, "use_rope", True):
        raise ValueError("Ascend EAGLE4 requires rotary position embeddings.")
    if getattr(config, "logit_scale", 1.0) != 1.0:
        raise ValueError("Ascend EAGLE4 requires logit_scale=1.")
    head = getattr(config, "efficient_lm_head_config", None)
    if not isinstance(head, dict) or head.get("type") != "low_rank":
        raise ValueError("EAGLE4 requires an efficient_lm_head_config of type 'low_rank'.")
    for name in ("rank", "num_candidates"):
        value = head.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"efficient_lm_head_config.{name} must be a positive integer.")
    if head["rank"] > min(config.hidden_size, config.vocab_size):
        raise ValueError("EAGLE4 head rank exceeds the hidden or vocabulary dimension.")
    if getattr(config, "draft_vocab_size", config.vocab_size) != config.vocab_size:
        raise ValueError("EAGLE4 requires the full target vocabulary.")
    eagle = getattr(config, "eagle_config", None) or {}
    layers = eagle.get("eagle_aux_hidden_state_layer_ids")
    if (
        not eagle.get("use_aux_hidden_state", True)
        or not isinstance(layers, (list, tuple))
        or len(layers) != 3
        or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in layers)
        or list(layers) != sorted(set(layers))
    ):
        raise ValueError("EAGLE4 requires three distinct, increasing auxiliary output layer IDs.")
    # Checkpoints name zero-based decoder outputs; vLLM captures entry states.
    config.eagle_aux_hidden_state_layer_ids = tuple(i + 1 for i in layers)
    if getattr(config, "num_aux_hidden_states", len(layers)) != len(layers):
        raise ValueError("EAGLE4 num_aux_hidden_states must match its auxiliary output layers.")
    config.num_aux_hidden_states = len(layers)
    config.fc_norm = getattr(config, "fc_norm", False) or getattr(config, "enable_fc_norm", False)
    window = getattr(config, "sliding_window", None)
    uses_window = getattr(config, "use_sliding_window", window is not None)
    expected_layer_types = ["sliding_attention" if uses_window else "full_attention"]
    if getattr(config, "layer_types", expected_layer_types) != expected_layer_types:
        raise ValueError("EAGLE4 layer_types conflicts with its sliding-window configuration.")
    if uses_window:
        if isinstance(window, bool) or not isinstance(window, int) or window < 2:
            raise ValueError("EAGLE4 sliding_window must be an integer of at least 2.")
        config.layer_types = ["sliding_attention"]
    else:
        config.sliding_window = None
        config.layer_types = ["full_attention"]
    if getattr(config, "quantization_config", None):
        raise ValueError("Ascend EAGLE4 currently requires unquantized draft weights.")
    return config


class Eagle4SpeculatorConfig(Eagle3SpeculatorConfig):
    speculator_class = "vllm_ascend.worker.v2.spec_decode.eagle4.speculator.AscendEagle4Speculator"
    supported_options = frozenset()

    @classmethod
    def draft_hf_overrides(cls, spec):
        return partial(normalize_eagle4_config, upstream_override=super().draft_hf_overrides(spec))

    @classmethod
    def adapt_draft_model_config(cls, spec) -> None:
        # Do not wrap as EAGLEConfig: that would rename the EAGLE4 architecture.
        # This boundary always receives an actual draft. Revalidate here too so
        # the parser sentinel cannot exempt a real checkpoint from the checks.
        draft = _normalize_eagle4_checkpoint(spec.draft_model_config.hf_config)
        target = spec.target_model_config
        if draft.vocab_size != target.get_vocab_size():
            raise ValueError("EAGLE4 and the target must have the same vocabulary size.")
        if (
            draft.hidden_size != target.get_hidden_size()
            or getattr(draft, "target_hidden_size", draft.hidden_size) != target.get_hidden_size()
        ):
            raise ValueError("EAGLE4 and the target must have matching hidden dimensions.")
        if draft.eagle_aux_hidden_state_layer_ids[-1] >= target.get_total_num_hidden_layers():
            raise ValueError("EAGLE4 auxiliary layers must precede the target's final normalization.")

    @classmethod
    def apply_options(cls, spec) -> None:
        if spec.rejection_sample_method != "standard":
            raise ValueError("EAGLE4 requires standard lossless verification.")
        if spec.quantization is not None or spec.draft_lm_head_quantization is not None:
            raise ValueError("Ascend EAGLE4 currently requires unquantized draft weights and heads.")
        if (
            spec.parallel_drafting
            or spec.use_local_argmax_reduction
            or spec.enable_adaptive_verification
            or spec.num_speculative_tokens_per_batch_size is not None
        ):
            raise ValueError("Ascend EAGLE4 currently supports fixed-length autoregressive chains only.")
        if spec.draft_tensor_parallel_size != spec.target_parallel_config.tensor_parallel_size:
            raise ValueError("EAGLE4 draft and target tensor parallel sizes must match.")


def validate_eagle4_runtime(config: Any) -> None:
    parallel = config.parallel_config
    if (
        any(
            getattr(parallel, name) != 1
            for name in (
                "pipeline_parallel_size",
                "data_parallel_size",
                "decode_context_parallel_size",
                "prefill_context_parallel_size",
            )
        )
        or parallel.enable_dbo
    ):
        raise ValueError("Ascend EAGLE4 currently supports TP only, without PP, DP, CP or DBO.")
    if config.lora_config is not None or config.kv_transfer_config is not None:
        raise ValueError("Ascend EAGLE4 does not yet support LoRA or disaggregated KV transfer.")
    # ModelConfig.language_model_only is an InitVar: reading it after
    # construction returns its class default, not the CLI setting. Use the
    # effective capability, which also accounts for disabled modality limits
    # and precomputed multimodal embeddings.
    if config.model_config.supports_multimodal_inputs:
        raise ValueError("Ascend EAGLE4 currently requires --language-model-only for multimodal targets.")
    if config.cache_config.cache_dtype not in ("auto", "float16", "bfloat16"):
        raise ValueError("Ascend EAGLE4 currently requires an unquantized KV cache.")


def register_eagle4() -> None:
    from vllm.v1.worker.gpu.spec_decode.speculator_config import register_speculative_method

    register_speculative_method("eagle4", "vllm_ascend.worker.v2.spec_decode.eagle4.config.Eagle4SpeculatorConfig")
