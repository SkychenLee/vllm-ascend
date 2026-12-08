# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Exercise the real EAGLE3 loader and EAGLE4 model integration on CPU."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.model_executor.layers.attention import attention as attention_module
from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM, LlamaModel
from vllm.v1.attention.backend import AttentionType

from vllm_ascend.models import llama_eagle4 as eagle4

_HIDDEN = 10
_INTERMEDIATE = 32
_VOCAB = 32
_RANK = 4


class _Weight(nn.Module):
    def __init__(self, *shape):
        super().__init__()
        self.weight = nn.Parameter(torch.full(shape, torch.nan), requires_grad=False)


class _PackedWeight(_Weight):
    """Small storage consumer of the real mapper's q/k/v or gate/up shard IDs."""

    def __init__(self, rows, columns, shards):
        super().__init__(rows * len(shards), columns)
        self.rows = rows
        self.shards = shards
        self.weight.weight_loader = self.load_shard

    def load_shard(self, parameter, value):
        shard = self.shards.index(value.shard_id)
        parameter.data[shard * self.rows : (shard + 1) * self.rows].copy_(value)


def _small_draft():
    """Replace large parameter storage, keeping both production load_weights methods."""
    model = eagle4.AscendEagle4ForCausalLM.__new__(eagle4.AscendEagle4ForCausalLM)
    nn.Module.__init__(model)
    inner = LlamaModel.__new__(LlamaModel)
    nn.Module.__init__(inner)
    inner.use_aux_hidden_state = True
    inner.norm_before_fc = False
    inner.embed_tokens = _Weight(_VOCAB, _HIDDEN)
    inner.fc = _Weight(_HIDDEN, 3 * _HIDDEN)
    inner.fc_norm = nn.ModuleList([_Weight(_HIDDEN) for _ in range(3)])
    inner.norm = _Weight(_HIDDEN)
    layer = nn.Module()
    layer.hidden_norm = _Weight(_HIDDEN)
    layer.input_layernorm = _Weight(_HIDDEN)
    layer.post_attention_layernorm = _Weight(_HIDDEN)
    layer.self_attn = nn.Module()
    layer.self_attn.qkv_proj = _PackedWeight(_HIDDEN, 2 * _HIDDEN, ("q", "k", "v"))
    layer.self_attn.o_proj = _Weight(_HIDDEN, _HIDDEN)
    layer.mlp = nn.Module()
    layer.mlp.gate_up_proj = _PackedWeight(_INTERMEDIATE, _HIDDEN, (0, 1))
    layer.mlp.down_proj = _Weight(_HIDDEN, _INTERMEDIATE)
    inner.layers = nn.ModuleList([layer])
    model.model = inner
    model.lm_head = _Weight(_VOCAB, _HIDDEN)
    model.efficient_lm_head = _Weight(_VOCAB, _RANK)
    model.efficient_lm_head_down_proj = _Weight(_RANK, _HIDDEN)
    model.draft_id_to_target_id = None
    return model


def _checkpoint():
    # These are all 19 tensor names and dimension relationships in the public
    # EAGLE-Corp/Qwen3.8-27B-EAGLE4 safetensors header, scaled down for CPU.
    shapes = {
        "efficient_lm_head.weight": (_VOCAB, _RANK),
        "efficient_lm_head_down_proj.weight": (_RANK, _HIDDEN),
        "embed_tokens.weight": (_VOCAB, _HIDDEN),
        "fc.weight": (_HIDDEN, 3 * _HIDDEN),
        "fc_norm.0.weight": (_HIDDEN,),
        "fc_norm.1.weight": (_HIDDEN,),
        "fc_norm.2.weight": (_HIDDEN,),
        "layers.0.hidden_norm.weight": (_HIDDEN,),
        "layers.0.input_layernorm.weight": (_HIDDEN,),
        "layers.0.mlp.down_proj.weight": (_HIDDEN, _INTERMEDIATE),
        "layers.0.mlp.gate_proj.weight": (_INTERMEDIATE, _HIDDEN),
        "layers.0.mlp.up_proj.weight": (_INTERMEDIATE, _HIDDEN),
        "layers.0.post_attention_layernorm.weight": (_HIDDEN,),
        "layers.0.self_attn.k_proj.weight": (_HIDDEN, 2 * _HIDDEN),
        "layers.0.self_attn.o_proj.weight": (_HIDDEN, _HIDDEN),
        "layers.0.self_attn.q_proj.weight": (_HIDDEN, 2 * _HIDDEN),
        "layers.0.self_attn.v_proj.weight": (_HIDDEN, 2 * _HIDDEN),
        "lm_head.weight": (_VOCAB, _HIDDEN),
        "norm.weight": (_HIDDEN,),
    }
    return {
        name: torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape) / 100 + index
        for index, (name, shape) in enumerate(shapes.items())
    }


@pytest.mark.parametrize("reverse", [False, True])
def test_real_eagle3_loader_maps_all_eagle4_checkpoint_tensors(reverse):
    model = _small_draft()
    weights = _checkpoint()
    pairs = list(weights.items())
    model.load_weights(iter(reversed(pairs) if reverse else pairs))

    expected = {
        "lm_head.weight": weights["lm_head.weight"],
        "efficient_lm_head.weight": weights["efficient_lm_head.weight"],
        "efficient_lm_head_down_proj.weight": weights["efficient_lm_head_down_proj.weight"],
        "model.embed_tokens.weight": weights["embed_tokens.weight"],
        "model.fc.weight": weights["fc.weight"],
        "model.norm.weight": weights["norm.weight"],
        "model.layers.0.hidden_norm.weight": weights["layers.0.hidden_norm.weight"],
        "model.layers.0.input_layernorm.weight": weights["layers.0.input_layernorm.weight"],
        "model.layers.0.post_attention_layernorm.weight": weights["layers.0.post_attention_layernorm.weight"],
        "model.layers.0.self_attn.o_proj.weight": weights["layers.0.self_attn.o_proj.weight"],
        "model.layers.0.mlp.down_proj.weight": weights["layers.0.mlp.down_proj.weight"],
        "model.layers.0.self_attn.qkv_proj.weight": torch.cat(
            [weights[f"layers.0.self_attn.{projection}_proj.weight"] for projection in ("q", "k", "v")]
        ),
        "model.layers.0.mlp.gate_up_proj.weight": torch.cat(
            [weights["layers.0.mlp.gate_proj.weight"], weights["layers.0.mlp.up_proj.weight"]]
        ),
        **{f"model.fc_norm.{index}.weight": weights[f"fc_norm.{index}.weight"] for index in range(3)},
    }
    parameters = dict(model.named_parameters())
    assert parameters.keys() == expected.keys()
    for name, parameter in parameters.items():
        torch.testing.assert_close(parameter, expected[name], rtol=0, atol=0)
    assert model.has_own_lm_head
    assert model.has_own_embed_tokens


@pytest.mark.parametrize(
    "missing", ["lm_head.weight", "efficient_lm_head.weight", "efficient_lm_head_down_proj.weight"]
)
def test_missing_trained_heads_are_rejected_after_real_loading(missing):
    weights = _checkpoint()
    del weights[missing]
    with pytest.raises(ValueError, match="missing trained head weights") as error:
        _small_draft().load_weights(iter(weights.items()))
    assert missing in str(error.value)


@pytest.fixture
def build_adapter(monkeypatch):
    def build(*, window=None, backend=None, vocab=8, local_vocab=4, vocab_start=0, tp_size=2):
        config = SimpleNamespace(
            sliding_window=window,
            vocab_size=vocab,
            hidden_size=2,
            efficient_lm_head_config={"rank": 1, "num_candidates": 2},
        )
        layer = attention_module.Attention.__new__(attention_module.Attention)
        nn.Module.__init__(layer)
        layer.sliding_window = window
        layer.impl = backend or object.__new__(eagle4.AscendAttentionBackendImpl)
        layer.impl.sliding_window = window
        layer.attn_type = AttentionType.DECODER
        layer.kv_cache_dtype = "auto"
        layer.num_kv_heads = 40
        layer.head_size = layer.head_size_v = 128
        layer.kv_cache_torch_dtype = torch.bfloat16
        layer.layer_name = "draft.model.layers.64.self_attn.attn"
        layer.is_draft_layer = True
        layer.attn_backend = SimpleNamespace(is_mla=lambda: False, customize_spec=lambda spec: spec)

        def parent_init(self, **kwargs):
            nn.Module.__init__(self)
            self.config = config
            self.model = nn.Module()
            decoder = nn.Module()
            decoder.self_attn = nn.Module()
            decoder.self_attn.attn = layer
            self.model.layers = nn.ModuleList([decoder])
            self.lm_head = _Weight(local_vocab, config.hidden_size)
            self.lm_head.shard_indices = SimpleNamespace(
                org_vocab_start_index=vocab_start, org_vocab_end_index=vocab_start + local_vocab
            )

        monkeypatch.setattr(Eagle3LlamaForCausalLM, "__init__", parent_init)
        monkeypatch.setattr(eagle4, "ParallelLMHead", lambda vocab, hidden, **kwargs: _Weight(local_vocab, hidden))
        monkeypatch.setattr(eagle4, "get_tensor_model_parallel_world_size", lambda: tp_size)
        vllm_config = SimpleNamespace(speculative_config=SimpleNamespace(custom_method="eagle4"))
        return eagle4.AscendEagle4ForCausalLM(vllm_config=vllm_config), layer

    return build


def test_sliding_window_changes_fia_radius_but_preserves_cache_window(build_adapter, monkeypatch):
    model, attention = build_adapter(window=4096)
    assert model.config.sliding_window == attention.sliding_window == 4096
    mask = torch.ones(1, 1, dtype=torch.bool)
    metadata = SimpleNamespace(causal=True, attn_mask=mask)
    actual_mask, sparse_mode, pre_tokens, next_tokens = attention.impl._get_fia_mask_params(
        metadata, torch.device("cpu")
    )
    assert actual_mask is mask
    assert (sparse_mode, pre_tokens, next_tokens) == (4, 4095, 0)

    # Use the real Attention-to-cache-manager conversion; only hardware-specific
    # kernel block-size selection is outside this CPU test's scope.
    monkeypatch.setattr(attention_module, "_largest_kernel_block_within", lambda *args, **kwargs: 128)
    cache_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=128, skip_page_size_padded=None),
        speculative_config=SimpleNamespace(speculator_config=SimpleNamespace(projects_context_kv=False)),
    )
    cache = attention.get_kv_cache_config(cache_config)
    assert cache.manager_config.params.sliding_window == 4096


def test_windowed_model_rejects_other_attention_backends(build_adapter):
    with pytest.raises(ValueError, match="Ascend FIA"):
        build_adapter(window=4096, backend=SimpleNamespace())


def test_model_logits_merge_tp_candidates_then_keep_global_topk(build_adapter, monkeypatch):
    model, _ = build_adapter()
    model.efficient_lm_head_down_proj.weight.data.copy_(torch.tensor([[1.0, 1.0]]))
    model.efficient_lm_head.weight.data.copy_(torch.tensor([[4.0], [3.0], [2.0], [1.0]]))
    model.candidate_weight = torch.tensor([[7.0, 1.0], [2.0, 8.0], [0.0, 0.0], [0.0, 0.0]])
    calls = []

    def all_gather(local, dim):
        assert dim == 1 and local.dtype == torch.int32
        calls.append(local)
        remote_logits = torch.tensor([[6.0, 5.0], [4.0, 9.0]])
        remote_ids = torch.tensor([[4, 5], [4, 5]], dtype=torch.int32)
        return torch.cat((local, remote_logits.view(torch.int32), remote_ids), dim=1)

    monkeypatch.setattr(eagle4, "tensor_model_parallel_all_gather", all_gather)
    logits = model.compute_logits(torch.eye(2))
    expected = torch.full((2, 8), -float("inf"))
    expected[0, 0], expected[0, 4] = 7.0, 6.0
    expected[1, 1], expected[1, 5] = 8.0, 9.0
    torch.testing.assert_close(logits, expected)
    assert len(calls) == 1
    assert torch.isfinite(logits).sum(-1).tolist() == [2, 2]


def test_model_logits_require_prepared_nd_weights(build_adapter):
    model, _ = build_adapter()
    with pytest.raises(RuntimeError, match="prepared before drafting"):
        model.compute_logits(torch.ones(1, 2))
