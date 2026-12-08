# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Adapted from https://github.com/vllm-project/vllm-ascend/pull/19458

import torch
import torch_npu
from torch import nn
from vllm.config import VllmConfig

from vllm_ascend.device.hardware_profile import AttentionBackendFamily, get_current_hardware_profile
from vllm_ascend.utils import lmhead_tp_enable
from vllm_ascend.worker.v2.spec_decode.eagle.speculator import AscendEagleSpeculator
from vllm_ascend.worker.v2.spec_decode.eagle4.config import validate_eagle4_runtime


class AscendEagle4Speculator(AscendEagleSpeculator):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        validate_eagle4_runtime(vllm_config)
        if (
            get_current_hardware_profile().attention_backend_family is AttentionBackendFamily.COMPATIBILITY
            or lmhead_tp_enable()
        ):
            raise ValueError("EAGLE4 does not yet support 310P or a separate lm_head TP group.")
        super().__init__(vllm_config, device)

    def load_draft_model(self, target_model: nn.Module, target_attn_layer_names: set[str]) -> nn.Module:
        draft = super().load_draft_model(target_model, target_attn_layer_names)
        # Selected-row Triton loads require ND storage; convert once, before capture.
        draft.candidate_weight = torch_npu.npu_format_cast(draft.lm_head.weight.detach(), 2)
        return draft
