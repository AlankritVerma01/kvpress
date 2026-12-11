# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from transformers import DynamicCache

from kvpress.presses.decoding_press import DecodingPress
from kvpress.presses.expected_attention_press import ExpectedAttentionPress
from kvpress.presses.expected_attention_with_stats import ExpectedAttentionStatsPress


@pytest.mark.parametrize("press_type", [ExpectedAttentionPress, ExpectedAttentionStatsPress])
def test_decoding_uses_next_logical_position(press_type):
    press = press_type(n_sink=0, n_future_positions=1, use_vnorm=False)
    if isinstance(press, ExpectedAttentionStatsPress):
        press.mu = torch.tensor([[[1.0, 0.0]]])
        press.cov = torch.zeros(1, 1, 2, 2)

    positions = []

    def rotary_emb(x, position_ids):
        positions.extend(position_ids[0].tolist())
        phase = position_ids % 4
        cos = x.new_tensor([1, 0, -1, 0])[phase]
        sin = x.new_tensor([0, 1, 0, -1])[phase]
        return cos.unsqueeze(-1).expand(-1, -1, 2), sin.unsqueeze(-1).expand(-1, -1, 2)

    module = SimpleNamespace(
        config=SimpleNamespace(num_attention_heads=1),
        head_dim=2,
        layer_idx=0,
        q_proj=torch.nn.Identity(),
        rotary_emb=rotary_emb,
    )
    # The cache has one retained prefix key and the key for the current token.
    keys = torch.tensor([[[[1.0, -1.0], [-1.0, 1.0]]]])
    cache = DynamicCache()
    cache.update(keys, torch.ones_like(keys), 0)
    kwargs = {
        "past_key_values": cache,
        "hidden_states": torch.tensor([[[1.0, 0.0]]]),
        "position_ids": torch.tensor([[3]]),
        "position_embeddings": (torch.ones(1, 1, 2), torch.zeros(1, 1, 2)),
        "cache_position": torch.tensor([1]),
    }

    decoding = DecodingPress(base_press=press, target_size=1, compression_interval=1)
    decoding.forward_hook(module, [], kwargs, (None, None))

    assert positions == [4]
    torch.testing.assert_close(cache.layers[0].keys, keys[:, :, :1])
