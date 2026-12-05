# SPDX-License-Identifier: Apache-2.0
from importlib.util import find_spec
from typing import TYPE_CHECKING

import torch
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dmtp.config import DMTP_ARCHITECTURE, DMTP_BLOCK_SIZE, DMTP_NUM_SPECULATIVE_TOKENS
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config

from vllm_ascend.device.hardware_profile import FlashAttentionNpu3Model, get_current_hardware_profile

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig, VllmConfig


class AscendExternalDFlash2Config(DFlash2SpeculatorConfig):
    """Use native MTP for T1 and a standard DFlash2 checkpoint for the suffix."""

    speculator_class = "vllm_ascend.worker.v2.spec_decode.dmtp.speculator.AscendExternalDFlash2Speculator"

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        super().apply_options(spec)
        draft = spec.draft_model_config
        if draft is None or "DFlash2DraftModel" not in (draft.architectures or ()):
            raise ValueError("method='mtp_dflash2' requires a DFlash2DraftModel draft.")
        hf = draft.hf_config
        if spec.num_speculative_tokens != DMTP_NUM_SPECULATIVE_TOKENS:
            raise ValueError("mtp_dflash2 requires num_speculative_tokens=7.")
        if cls(spec).sample_from_anchor:
            raise ValueError(
                "mtp_dflash2 requires a fill-in DFlash2 draft, but the draft sets sample_from_anchor=True."
            )
        # Standard DFlash2 exports may omit the training block size. The
        # proposer and grouped convolutions take their width from num_query_tokens.
        block_size = hf.dflash_config.get("block_size")
        if block_size is None:
            block_size = getattr(hf, "block_size", None)
        if block_size is not None and block_size != DMTP_BLOCK_SIZE:
            raise ValueError(f"mtp_dflash2 expects a DFlash2 block_size of {DMTP_BLOCK_SIZE}, got {block_size!r}.")
        if spec.draft_sample_method != "greedy" or spec.enable_adaptive_verification:
            raise ValueError("mtp_dflash2 requires greedy drafting with adaptive verification disabled.")
        target = spec.target_model_config
        if getattr(target.hf_text_config, "mtp_use_dedicated_embeddings", False):
            raise ValueError("mtp_dflash2 requires native MTP to share the target embeddings.")
        if target.quantization or draft.quantization:
            raise ValueError("mtp_dflash2 requires unquantized target and draft weights.")
        if getattr(hf, "draft_vocab_size", None) not in (None, target.hf_text_config.vocab_size):
            raise ValueError("mtp_dflash2 requires the full target token vocabulary.")


def _validate_dmtp_model_pair(spec: "SpeculativeConfig", max_model_len: int) -> None:
    target = spec.target_model_config
    draft = spec.draft_model_config
    cfg = target.hf_text_config
    hf = draft.hf_config
    if cfg.model_type != "qwen3_5_text" or getattr(cfg, "mtp_num_hidden_layers", 0) != 1:
        raise ValueError("DMTP on Ascend requires a dense Qwen3.5/3.6 target with one native MTP layer.")
    fc_input_width = getattr(hf, "target_hidden_size", None) or hf.hidden_size
    if cfg.hidden_size != hf.hidden_size or cfg.hidden_size != fc_input_width:
        raise ValueError("DMTP target, draft embeddings and context projection must agree on the target hidden size.")
    if cfg.vocab_size != hf.vocab_size:
        raise ValueError("DMTP target and draft must share a vocabulary.")
    layout = hf.dflash_config
    if getattr(hf, "num_target_layers", cfg.num_hidden_layers) != cfg.num_hidden_layers:
        raise ValueError("DMTP draft must match the target depth.")
    if spec.custom_method == "dmtp":
        if layout.get("native_hidden_layer", -1) not in (-1, cfg.num_hidden_layers - 1):
            raise ValueError("DMTP draft must use the final target hidden state for native MTP.")
        rank = layout.get("mtp_prefix_rank")
        if type(rank) is not int or rank < 1:
            raise ValueError("DMTP mtp_prefix_rank must be a positive integer.")
    # DFlash IDs name decoder layers; explicit Eagle capture slots can also
    # include the input embedding (slot zero). Eagle slots take precedence.
    layers = layout.get("target_layer_ids")
    if layers and not getattr(hf, "eagle_aux_hidden_state_layer_ids", None):
        last_layer = cfg.num_hidden_layers - 1
    else:
        layers = get_eagle3_aux_layers_from_config(spec)
        last_layer = cfg.num_hidden_layers
    if layers is None:
        # The Qwen target defaults to three taps. Without explicit taps, the
        # DFlash context projection is sized using the number of draft layers.
        if hf.num_hidden_layers != 3:
            raise ValueError("Specify target layers for the DMTP draft context projection.")
    elif (
        not isinstance(layers, (list, tuple))
        or any(type(layer) is not int or not 0 <= layer <= last_layer for layer in layers)
        or sorted(set(layers)) != list(layers)
    ):
        raise ValueError("DMTP target capture layers must be in range, unique and increasing.")
    if max_model_len > draft.max_model_len:
        raise ValueError(f"DMTP requires --max-model-len <= the draft context limit ({draft.max_model_len}).")
    # The DFlash backend does not apply the export's per-layer context windows.
    # A window covering the entire served context is equivalent to full attention.
    windows = layout.get("draft_layer_context_windows")
    if windows is not None and (
        not isinstance(windows, (list, tuple))
        or len(windows) != hf.num_hidden_layers
        or any(type(w) is not int or w < max_model_len for w in windows)
    ):
        raise ValueError("DMTP draft_layer_context_windows must cover --max-model-len for every draft layer.")
    if target.dtype != torch.bfloat16 or draft.dtype != torch.bfloat16:
        raise ValueError("DMTP currently requires BF16 target and draft weights.")


def validate_dmtp_engine_config(config: "VllmConfig") -> None:
    spec = config.speculative_config
    if getattr(spec, "custom_method", None) not in ("dmtp", "mtp_dflash2"):
        if (
            spec is not None
            and spec.draft_model_config is not None
            and DMTP_ARCHITECTURE in spec.draft_model_config.architectures
        ):
            raise ValueError("Use method='dmtp' with a DMTP draft checkpoint.")
        return
    if spec.rejection_sample_method != "standard" or spec.num_speculative_tokens_per_batch_size is not None:
        raise ValueError("DMTP on Ascend requires standard verification and a fixed draft length.")
    _validate_dmtp_model_pair(spec, config.model_config.max_model_len)
    if config.scheduler_config.async_scheduling:
        raise ValueError("DMTP requires --no-async-scheduling.")
    if not config.model_config.enforce_eager and find_spec("flash_attn_npu_3") is None:
        raise ValueError("DMTP without --enforce-eager requires flash_attn_npu_3 for batched native MTP attention.")
    if (
        not config.model_config.enforce_eager
        and FlashAttentionNpu3Model.QWEN not in get_current_hardware_profile().flash_attn_npu_3_models
    ):
        raise ValueError("DMTP without --enforce-eager requires hardware supported by the Qwen FA3 backend.")
    if config.cache_config.cache_dtype not in ("auto", "bfloat16") or spec.kv_cache_dtype not in (
        None,
        "auto",
        "bfloat16",
    ):
        raise ValueError("DMTP currently requires a BF16 KV cache.")
    if config.cache_config.enable_prefix_caching:
        raise ValueError("DMTP requires --no-enable-prefix-caching.")
    parallel = config.parallel_config
    if (
        parallel.pipeline_parallel_size != 1
        or parallel.data_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or spec.draft_parallel_config.tensor_parallel_size != parallel.tensor_parallel_size
        or parallel.tensor_parallel_size != 2
    ):
        raise ValueError("DMTP currently requires TP2 for both models and PP/DP/PCP/DCP of 1.")
    mm_config = config.model_config.multimodal_config
    if mm_config is not None and not mm_config.language_model_only:
        raise ValueError("DMTP accepts text inputs only. Set --language-model-only.")
    if getattr(parallel, "enable_batch_sharded_sampling", False):
        raise ValueError("DMTP does not support batch-sharded sampling.")
    if config.kv_transfer_config is not None or config.lora_config is not None:
        raise ValueError("DMTP does not support KV transfer or LoRA.")
