# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import pytest
import torch

from fairseq2.models.llama4.config import Llama4Config, Llama4ExpertsConfig
from fairseq2.models.llama4.factory import create_llama4_model
from fairseq2.models.llama4.moe import MoE
from fairseq2.models.transformer import GroupedExpertNetwork
from fairseq2.nn import BatchLayout
from fairseq2.nn.utils.module import reset_parameters


class TestGroupedExpertNetwork:
    def test_parameters_are_initialized(self) -> None:
        experts = GroupedExpertNetwork(num_experts=4, model_dim=64, inner_dim=256)

        for weight, fan_in in [
            (experts.gate_proj, 64),
            (experts.inner_proj, 64),
            (experts.output_proj, 256),
        ]:
            assert torch.isfinite(weight).all()

            std = fan_in**-0.5

            assert weight.abs().max() <= 3 * std

            assert weight.std().item() == pytest.approx(std, rel=0.1)

    def test_reset_parameters_reinitializes_weights(self) -> None:
        experts = GroupedExpertNetwork(num_experts=2, model_dim=8, inner_dim=16)

        with torch.no_grad():
            for p in experts.parameters():
                p.fill_(torch.nan)

        reset_parameters(experts)

        for p in experts.parameters():
            assert torch.isfinite(p).all()


class TestMoE:
    def test_parameters_are_initialized(self) -> None:
        moe = MoE(
            model_dim=64,
            inner_dim=256,
            use_shared_expert=True,
            num_experts=4,
            capacity_factor=1.0,
            top_k=1,
        )

        with torch.no_grad():
            for p in moe.parameters():
                p.fill_(torch.nan)

        reset_parameters(moe)

        for name, p in moe.named_parameters():
            assert torch.isfinite(p).all(), name

        assert moe.router.abs().max() <= 3 * 64**-0.5

    def test_new_llama4_model_has_finite_output(self) -> None:
        config = Llama4Config(
            model_dim=64,
            max_seq_len=64,
            vocab_size=128,
            pad_idx=0,
            num_layers=2,
            num_attn_heads=4,
            num_key_value_heads=2,
            ffn_inner_dim=128,
            attention_chunk_size=4,
            experts=Llama4ExpertsConfig(num_experts=2),
        )

        model = create_llama4_model(config)

        for name, p in model.named_parameters():
            assert torch.isfinite(p).all(), name

        tokens = torch.randint(1, 128, (2, 8))

        with torch.no_grad():
            logits = model(tokens, BatchLayout.of(tokens))

        assert torch.isfinite(logits).all()
