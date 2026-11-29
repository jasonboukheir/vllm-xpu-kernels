# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

import vllm_xpu_kernels._xpu_C  # noqa: F401
from test_causal_conv1d import _assert_conv_intermediates, ref_causal_conv1d


@pytest.mark.parametrize(
    "num_tokens,num_k_heads,num_v_heads,head_dim,use_bias",
    [(162, 16, 48, 128, False), (17, 2, 2, 64, True)],
    ids=["qwen38", "partial-feature-tile-with-bias"],
)
@torch.inference_mode()
def test_qwen38_fresh_prefill_replay_is_exact(
    num_tokens, num_k_heads, num_v_heads, head_dim, use_bias
):
    """Fresh Qwen3.8 prefills must ignore recycled convolution state.

    Both prompts exceed the tiled kernel's eight-token threshold. Recycled
    cache contents must leave every output and the final cache bitwise identical.
    """
    device = "xpu"
    dtype = torch.bfloat16
    torch.manual_seed(20260829)

    head_k_dim = head_v_dim = head_dim
    width, tp_size = 4, 1
    state_id = 1

    mixed_qkvz_size = num_k_heads * (
        2 * head_k_dim + 2 * head_v_dim * num_v_heads // num_k_heads
    )
    mixed_ba_size = 2 * num_v_heads
    mixed_qkv_size = num_k_heads * (
        2 * head_k_dim + head_v_dim * num_v_heads // num_k_heads
    )

    projected_states_qkvz = torch.randn(
        (num_tokens, mixed_qkvz_size), dtype=dtype, device=device
    )
    projected_states_ba = torch.randn(
        (num_tokens, mixed_ba_size), dtype=dtype, device=device
    )
    conv_weights = torch.randn(
        (mixed_qkv_size, width), dtype=dtype, device=device
    )
    conv_bias = (
        torch.randn(mixed_qkv_size, dtype=dtype, device=device)
        if use_bias
        else None
    )
    query_start_loc = torch.tensor(
        [0, num_tokens], dtype=torch.int32, device=device
    )
    state_indices = torch.tensor([state_id], dtype=torch.int32, device=device)
    has_initial_state = torch.tensor([False], dtype=torch.bool, device=device)

    def run_once(poison):
        conv_state = torch.full(
            (2, width - 1, mixed_qkv_size),
            poison,
            dtype=dtype,
            device=device,
        )
        z = torch.empty(
            (num_tokens, num_v_heads, head_v_dim),
            dtype=dtype,
            device=device,
        )
        intermediates = torch.ops._xpu_C.causal_conv1d_non_spec(
            z,
            projected_states_qkvz,
            projected_states_ba,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            conv_state=conv_state,
            conv_weights=conv_weights,
            conv_bias=conv_bias,
            activation="silu",
            num_prefills=1,
            num_decodes=0,
            num_spec_decodes=0,
            has_initial_state=has_initial_state,
            non_spec_query_start_loc=query_start_loc,
            non_spec_token_indx=None,
            non_spec_state_indices_tensor=state_indices,
            num_actual_tokens=num_tokens,
            tp_size=tp_size,
            reorder_input=True,
        )
        torch.xpu.synchronize()
        return tuple(t.cpu() for t in intermediates) + (
            z.cpu(),
            conv_state[state_id].cpu(),
        )

    expected = run_once(0.0)
    reference_z = torch.empty_like(expected[-2])
    reference_state = torch.zeros(2, width - 1, mixed_qkv_size, dtype=dtype)
    cpu_starts = query_start_loc.cpu()
    oracle = ref_causal_conv1d(
        reference_z,
        reference_state,
        projected_states_qkvz.cpu(),
        projected_states_ba.cpu(),
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        conv_weights.cpu(),
        None if conv_bias is None else conv_bias.cpu(),
        "silu",
        1,
        0,
        has_initial_state.cpu(),
        cpu_starts,
        state_indices.cpu(),
        num_tokens,
        tp_size,
        True,
    )
    _assert_conv_intermediates(
        expected[:5], *oracle, num_tokens, cpu_starts, atol=5e-2, rtol=5e-2
    )
    torch.testing.assert_close(expected[-2], reference_z, rtol=0, atol=0)
    torch.testing.assert_close(
        expected[-1], reference_state[state_id], rtol=0, atol=0
    )
    for poison in (0.0, 3.25, -1.75):
        for _ in range(3):
            actual = run_once(poison)
            for expected_tensor, actual_tensor in zip(expected, actual):
                torch.testing.assert_close(
                    actual_tensor, expected_tensor, atol=0, rtol=0
                )
