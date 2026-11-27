# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Jetson Thor (SM110) Breeze component and Qwen3.8 integration tests."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from ignition.declaration import BREEZE_CAPABILITIES
from ignition.preparation.tuning import RecordedPreparationSession


def _require_sm110():
    if not (os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()):
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1 on an SM110 CUDA device")
    if torch.cuda.get_device_capability(0) != (11, 0):
        pytest.skip("requires an SM110 CUDA device")


def _session(effort: str = "off") -> RecordedPreparationSession:
    return RecordedPreparationSession(
        device="cuda:0",
        checkpoint="test-sm110",
        workload_schema="test-sm110",
        numerical_policy="test-sm110",
        autotune_effort=effort,
    )


def test_qwen38_recipe_declares_breeze_capabilities():
    from hyperflare_recipes.recipes.qwen38.recipe import RECIPE

    assert set(BREEZE_CAPABILITIES) <= set(RECIPE.capabilities)


def test_breeze_projections_and_mlp_swiglu_match_reference():
    _require_sm110()
    from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection, prepare_bf16_linear
    from hyperflare_recipes.components.mlp import PreparedMLP
    from hyperflare_recipes.components.weights import MLPWeights

    device = torch.device("cuda:0")
    x = torch.randn((8, 128), dtype=torch.bfloat16, device=device)
    gate_up_w = torch.randn((256, 128), dtype=torch.bfloat16, device=device) * 0.05
    down_w = torch.randn((128, 128), dtype=torch.bfloat16, device=device) * 0.05
    gate_up = torch.empty((8, 256), dtype=torch.bfloat16, device=device)
    inter = torch.empty((8, 128), dtype=torch.bfloat16, device=device)
    out = torch.empty((8, 128), dtype=torch.bfloat16, device=device)

    with _session("off") as session:
        unq = UnquantizedProjection(x, gate_up_w, gate_up, session=session, name="unq")
        qnt = QuantizedProjection(x, prepare_bf16_linear(gate_up_w, max_rows=16), gate_up, session=session, name="qnt")
        mlp = PreparedMLP(
            x,
            MLPWeights(gate_up_w, down_w),
            gate_up,
            inter,
            out,
            session=session,
            name="mlp",
            workspace=None,
            round_silu=True,
        )
        assert isinstance(unq, UnquantizedProjection) and isinstance(qnt, QuantizedProjection)
        assert mlp._breeze_swiglu is not None
        session.tune()
        unq.functional(session=session)
        qnt.functional(session=session)
        mlp.functional(session=session)
        unq_out = unq(x)
        qnt_out = qnt(x)
        mlp_out = mlp(x)

    ref = x @ gate_up_w.T
    torch.testing.assert_close(unq_out, ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(qnt_out, ref, atol=2e-2, rtol=2e-2)
    g_ref, u_ref = ref.chunk(2, dim=-1)
    inter_ref = (torch.nn.functional.silu(g_ref.float()).to(torch.bfloat16).float() * u_ref.float()).to(torch.bfloat16)
    torch.testing.assert_close(mlp_out, inter_ref @ down_w.T, atol=3e-2, rtol=3e-2)


def test_breeze_conv_prefill_with_speculative_state_width_updates_non_speculatively():
    _require_sm110()
    from hyperflare_recipes.components.recurrent import PreparedShortConv

    device = torch.device("cuda:0")
    channels, width, spec_cols = 64, 4, 10
    conv_w = torch.randn((channels, width), dtype=torch.bfloat16, device=device) * 0.1
    state = torch.zeros((4, channels, spec_cols), dtype=torch.bfloat16, device=device)
    x = torch.randn((5, channels), dtype=torch.bfloat16, device=device)
    cu = torch.tensor([0, 5], dtype=torch.int32, device=device)
    slots = torch.tensor([1], dtype=torch.int64, device=device)
    has_state = torch.tensor([False], dtype=torch.bool, device=device)

    with _session("off") as session:
        op = PreparedShortConv(
            conv_w,
            state_shape=tuple(state.shape),
            rows=5,
            session=session,
            dilation=1,
            index_dtype=torch.int64,
            has_state_dtype=torch.bool,
            accepted_dtype=None,
            null_slot=0,
        )
        session.tune()
        y = op(x, state, cu_seqlens=cu, slots=slots, has_state=has_state)

    # Non-speculative prefill stores the last width-1=3 inputs in columns 0..2.
    torch.testing.assert_close(state[1, :, :3], x[-3:].T, atol=0, rtol=0)
    assert y.shape == x.shape and torch.isfinite(y).all()


def test_breeze_embedding_and_varlen_attention_match_reference():
    _require_sm110()
    from hyperflare_recipes.components.embedding import PreparedEmbedding
    from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention

    device = torch.device("cuda:0")
    table = torch.randn((64, 32), dtype=torch.bfloat16, device=device)
    ids = torch.tensor([3, -1, 7, 100], dtype=torch.int64, device=device)
    num_rows = torch.tensor([3], dtype=torch.int32, device=device)
    emb_out = torch.empty((4, 32), dtype=torch.bfloat16, device=device)

    q = torch.randn((8, 4, 72), dtype=torch.bfloat16, device=device) * 0.1
    k = torch.randn((8, 4, 72), dtype=torch.bfloat16, device=device) * 0.1
    v = torch.randn((8, 4, 72), dtype=torch.bfloat16, device=device) * 0.1
    out = torch.empty_like(q)
    cu = torch.tensor([0, 5, 8], dtype=torch.int32, device=device)

    with _session("off") as session:
        emb = PreparedEmbedding(table, ids, emb_out, session=session, name="emb", num_rows=num_rows)
        attn = PreparedVarlenAttention(q, k, v, cu, out, session=session, workspace=None, name="varlen", sequences=2)
        assert isinstance(attn, PreparedVarlenAttention) and attn._breeze
        session.tune()
        emb.functional(session=session, dynamic_inputs=True)
        attn.functional(session=session)
        got_emb = emb(ids, num_rows=num_rows)
        got_attn = attn(q, k, v, cu)

    expected_emb = torch.zeros_like(emb_out)
    expected_emb[0] = table[3]
    expected_emb[2] = table[7]
    torch.testing.assert_close(got_emb, expected_emb, atol=0, rtol=0)

    ref_parts = []
    for s0, s1 in ((0, 5), (5, 8)):
        qs = q[s0:s1].transpose(0, 1).float()
        ks = k[s0:s1].transpose(0, 1).float()
        vs = v[s0:s1].transpose(0, 1).float()
        scores = (qs @ ks.transpose(-2, -1)) * (72 ** -0.5)
        probs = torch.softmax(scores, dim=-1)
        ref_parts.append((probs @ vs).transpose(0, 1).to(torch.bfloat16))
    ref_attn = torch.cat(ref_parts, dim=0)
    torch.testing.assert_close(got_attn, ref_attn, atol=2e-2, rtol=2e-2)


def _dummy_qsa_module(device: torch.device):
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm

    eps = 1e-6
    return SimpleNamespace(
        config=SimpleNamespace(rms_norm_eps=eps),
        q_norm=Qwen4ExpTextRMSNorm(256, eps=eps).to(device=device, dtype=torch.bfloat16),
        k_norm=Qwen4ExpTextRMSNorm(256, eps=eps).to(device=device, dtype=torch.bfloat16),
        indexer=SimpleNamespace(
            q_layernorm=SimpleNamespace(weight=torch.zeros(128, dtype=torch.bfloat16, device=device)),
            k_layernorm=SimpleNamespace(weight=torch.zeros(128, dtype=torch.bfloat16, device=device)),
        ),
    )


def _dummy_qsa_weights(device: torch.device):
    return {
        "qkv_proj": torch.randn((24 * 512 + 2 * 256 * 2, 2560), dtype=torch.bfloat16, device=device) * 0.02,
        "indexer.index_qk_proj": torch.randn((640, 2560), dtype=torch.bfloat16, device=device) * 0.02,
        "o_proj": torch.randn((2560, 24 * 256), dtype=torch.bfloat16, device=device) * 0.02,
    }


def test_breeze_qsa_fp8_mrope_inactive_b1_and_b4_holes():
    _require_sm110()
    from hyperflare_recipes.recipes.qwen38.attention import (
        PreparedAttention,
        QSAMetadata,
        QSAScratch,
        QSAState,
        RotaryTables,
    )

    device = torch.device("cuda:0")
    cfg = SimpleNamespace(
        head_dim=256,
        rope_parameters={"partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10], "rope_theta": 10000000},
    )
    rotary = RotaryTables.allocate(cfg, 256, device)
    module = _dummy_qsa_module(device)
    weights = _dummy_qsa_weights(device)

    state = QSAState.allocate(pages=8, slots=5, device=device, page_size=64, draft_tokens=7, kv_heads=2)
    assert state.main_k_cache.dtype == torch.float8_e4m3fn
    assert state.main_v_cache.dtype == torch.float8_e4m3fn
    assert state.raw_k_ring.shape == (5, 11, 128)
    assert state.raw_rope_positions.shape == (5, 11, 3) and state.raw_rope_positions.dtype == torch.int32

    src_b1 = torch.randn((6, 2560), dtype=torch.bfloat16, device=device) * 0.05
    scratch_b1 = QSAScratch.allocate(6, device)
    meta_b1 = QSAMetadata.allocate(tokens=6, batch=1, context=256, device=device)

    src_b4 = torch.randn((8, 2560), dtype=torch.bfloat16, device=device) * 0.05
    scratch_b4 = QSAScratch.allocate(8, device)
    meta_b4 = QSAMetadata.allocate(tokens=8, batch=4, context=256, device=device)

    with _session("off") as session:
        qsa_b1 = PreparedAttention(
            module, weights, src_b1, scratch_b1, state, meta_b1, rotary,
            session=session, name="qsa_b1", draft_tokens=7, fixed_stride=True,
        )
        qsa_b4 = PreparedAttention(
            module, weights, src_b4, scratch_b4, state, meta_b4, rotary,
            session=session, name="qsa_b4", draft_tokens=7, fixed_stride=True,
        )
        assert isinstance(qsa_b1, PreparedAttention) and qsa_b1._breeze_mode
        assert isinstance(qsa_b4, PreparedAttention) and qsa_b4._breeze_mode
        session.tune()
        qsa_b1.functional(session=session)
        qsa_b4.functional(session=session)

        # Active B=1 with 3-axis mRoPE positions (5 tokens, crossing block=4 boundary).
        meta_b1.main_block_table[0, 0] = 0
        meta_b1.raw_state_slot_ids[0] = 1
        meta_b1.request_ids[:5] = 0
        meta_b1.request_ids[5] = -1
        meta_b1.sequence_lengths[0] = 5
        meta_b1.slot_mapping[:5] = torch.arange(5, dtype=torch.int64, device=device)
        meta_b1.slot_mapping[5] = -1
        meta_b1.rope_positions[:5, 0] = torch.arange(5, dtype=torch.int64, device=device)
        meta_b1.rope_positions[:5, 1] = torch.tensor([0, 2, 2, 3, 4], dtype=torch.int64, device=device)
        meta_b1.rope_positions[:5, 2] = torch.tensor([0, 1, 3, 3, 5], dtype=torch.int64, device=device)
        meta_b1.rope_positions[5] = -1
        out_active = qsa_b1(src_b1, meta_b1)
        assert torch.isfinite(out_active[:5]).all()
        assert torch.equal(out_active[5], torch.zeros_like(out_active[5]))
        assert state.compressed_k_cache[0, 0].abs().sum().item() > 0
        assert state.raw_rope_positions[1, 4].tolist() == [4, 4, 5]

        # Inactive B=1 frame after EOS (stale sequence_lengths, all request_ids == -1).
        meta_b1.request_ids.fill_(-1)
        meta_b1.slot_mapping.fill_(-1)
        meta_b1.rope_positions.fill_(-1)
        out_eos = qsa_b1(src_b1, meta_b1)
        assert torch.equal(out_eos, torch.zeros_like(out_eos))

        # B=4 with holes at requests 1 and 3 (2 tokens each for req 0 and req 2).
        meta_b4.main_block_table[0, 0] = 1
        meta_b4.main_block_table[2, 0] = 2
        meta_b4.raw_state_slot_ids.copy_(torch.tensor([2, -1, 3, -1], dtype=torch.int64, device=device))
        meta_b4.sequence_lengths.copy_(torch.tensor([2, 0, 2, 0], dtype=torch.int32, device=device))
        meta_b4.request_ids.copy_(torch.tensor([0, 0, -1, -1, 2, 2, -1, -1], dtype=torch.int64, device=device))
        meta_b4.slot_mapping.copy_(torch.tensor([64, 65, -1, -1, 128, 129, -1, -1], dtype=torch.int64, device=device))
        meta_b4.rope_positions.fill_(-1)
        meta_b4.rope_positions[0] = torch.tensor([0, 0, 0], device=device)
        meta_b4.rope_positions[1] = torch.tensor([1, 1, 1], device=device)
        meta_b4.rope_positions[4] = torch.tensor([0, 0, 0], device=device)
        meta_b4.rope_positions[5] = torch.tensor([1, 2, 3], device=device)
        out_b4 = qsa_b4(src_b4, meta_b4)
        assert torch.isfinite(out_b4).all()
        for inactive_row in (2, 3, 6, 7):
            assert torch.equal(out_b4[inactive_row], torch.zeros_like(out_b4[inactive_row]))
        assert state.raw_rope_positions[3, 1].tolist() == [1, 2, 3]


def test_breeze_qsa_checkpoint_raw_ring_snapshot_restore_and_reset():
    _require_sm110()
    from hyperflare_recipes.recipes.qwen38.attention import QSAState
    from hyperflare_recipes.recipes.qwen38.state import (
        COPY,
        QSA_LAYERS,
        RESET,
        HybridStatePool,
        PreparedCheckpointCaches,
        StateTransferMetadata,
    )

    device = torch.device("cuda:0")
    pool = HybridStatePool.allocate(slots=6, device=device, speculative_tokens=7, world_size=1, breeze_ring=True)
    states = [
        QSAState.allocate(pages=4, slots=3, device=device, page_size=64, draft_tokens=7, kv_heads=2, breeze=True)
        for _ in QSA_LAYERS
    ]
    tables = torch.zeros((2, 4), dtype=torch.int32, device=device)
    meta = StateTransferMetadata.allocate(2, device)
    caches = PreparedCheckpointCaches(pool, meta, states, tables, state_rows=5)

    # Request slot 0 (raw slot 1) at endpoint=14 (tail=2 at positions 12, 13 -> ring indices 1, 2)
    # plus rejected speculative position 14 -> ring index 3.
    ring = states[0].raw_k_ring.shape[1]
    assert ring == 11
    states[0].raw_k_ring[1, 1] = 1.5
    states[0].raw_k_ring[1, 2] = 2.5
    states[0].raw_k_ring[1, 3] = 9.0
    states[0].raw_rope_positions[1, 1] = torch.tensor([12, 12, 12], dtype=torch.int32, device=device)
    states[0].raw_rope_positions[1, 2] = torch.tensor([13, 14, 15], dtype=torch.int32, device=device)
    states[0].raw_rope_positions[1, 3] = torch.tensor([99, 99, 99], dtype=torch.int32, device=device)

    meta.num_ops.fill_(1)
    meta.operation[0] = COPY
    meta.request_slots[0] = 0
    meta.source_slots[0] = 1
    meta.destination_slots[0] = 4
    meta.qsa_slots[0] = -1
    meta.expected_consumed[0] = 14
    meta.errors.zero_()
    caches()

    meta.operation[0] = RESET
    meta.destination_slots[0] = 1
    meta.expected_consumed[0] = 0
    caches()
    assert states[0].raw_k_ring[1].abs().sum().item() == 0
    assert states[0].raw_rope_positions[1].abs().sum().item() == 0

    meta.operation[0] = COPY
    meta.request_slots[0] = 1
    meta.source_slots[0] = 4
    meta.destination_slots[0] = 2
    meta.qsa_slots[0] = 1
    meta.expected_consumed[0] = 14
    caches()

    torch.testing.assert_close(states[0].raw_k_ring[2, 1], torch.full((128,), 1.5, dtype=torch.bfloat16, device=device))
    torch.testing.assert_close(states[0].raw_k_ring[2, 2], torch.full((128,), 2.5, dtype=torch.bfloat16, device=device))
    assert states[0].raw_k_ring[2, 3].abs().sum().item() == 0
    assert states[0].raw_rope_positions[2, 1].tolist() == [12, 12, 12]
    assert states[0].raw_rope_positions[2, 2].tolist() == [13, 14, 15]
    assert states[0].raw_rope_positions[2, 3].tolist() == [0, 0, 0]


def test_breeze_qsa_routing_dense_and_large_verification_holes():
    _require_sm110()
    from hyperflare_recipes.recipes.qwen38.attention import (
        QSAMetadata,
        prepare_breeze_qsa_routing,
    )

    device = torch.device("cuda:0")

    # Dense decode (fixed_stride=False): passes query_start_loc straight through with no compaction.
    dense = QSAMetadata.allocate(tokens=4, batch=4, context=128, device=device)
    dense.query_start_loc.copy_(torch.tensor([0, 1, 1, 2, 2], dtype=torch.int32, device=device))
    dense.sequence_lengths.copy_(torch.tensor([10, 99, 20, 99], dtype=torch.int32, device=device))
    dense.raw_state_slot_ids.copy_(torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device))
    dense_routing = prepare_breeze_qsa_routing(dense, batch=4, tokens=4, fixed_stride=False)
    assert dense_routing.gather_idx is None and dense_routing.dest is None
    assert dense_routing.cu_seqlens.tolist() == [0, 1, 1, 2, 2]
    assert dense_routing.seq_lens.tolist() == [10, 0, 20, 0]
    assert dense_routing.raw_slots.tolist() == [1, -1, 3, -1]

    # Fixed-stride verification past 128 tokens (batch=32, width=6 -> 192 tokens) with holes.
    batch, width = 32, 6
    tokens = batch * width
    verify = QSAMetadata.allocate(tokens=tokens, batch=batch, context=128, device=device)
    expected_counts = []
    for row in range(batch):
        active_len = 0 if row % 3 == 1 else (3 if row % 5 == 0 else width)
        expected_counts.append(active_len)
        verify.sequence_lengths[row] = 10 + active_len if active_len > 0 else 0
        verify.raw_state_slot_ids[row] = row + 1 if active_len > 0 else -1
        base = row * width
        for offset in range(active_len):
            verify.request_ids[base + offset] = row
            verify.slot_mapping[base + offset] = base + offset
            verify.rope_positions[base + offset] = offset
    verify_routing = prepare_breeze_qsa_routing(verify, batch=batch, tokens=tokens, fixed_stride=True)
    assert verify_routing.gather_idx is not None and verify_routing.dest is not None
    expected_cu = [0]
    for count in expected_counts:
        expected_cu.append(expected_cu[-1] + count)
    assert verify_routing.cu_seqlens.tolist() == expected_cu
    total_active = expected_cu[-1]
    assert bool((verify_routing.slots_in[:total_active] >= 0).all())
    # Round-trip active tokens through gather_idx and dest.
    marker = torch.arange(tokens, dtype=torch.int64, device=device)
    packed = marker.index_select(0, verify_routing.gather_idx)
    restored = torch.where(verify_routing.active, packed.index_select(0, verify_routing.dest), -1)
    expected_restored = torch.where(verify.request_ids >= 0, marker, -1)
    assert torch.equal(restored, expected_restored)


def test_breeze_rms_norm_non_functional_and_qwen38_sm110_option_guards():
    from dataclasses import replace
    from ignition.errors import UsageError
    from ignition.parameters import MixedPrefillParameters, ParameterContext, SpeculationParameters
    from ignition.planning import Gpu
    from hyperflare_recipes.parameters import NativeDenseActivationsParameters, OnlineMXFP8Parameters
    from hyperflare_recipes.recipes.qwen38.recipe import RECIPE, Qwen38Parameters, prepare as prepare_qwen38

    thor = Gpu(0, "NVIDIA Thor", "GPU-thor", 122 << 30, 118 << 30, (11, 0))
    base_params: Qwen38Parameters = RECIPE.parameters
    for gpus, world_size, param_updates, pattern in (
        ((thor, thor), 2, {}, "TP1"),
        ((thor,), 1, {"speculation": SpeculationParameters(draft_tokens=5, max_draft_tokens=7, token_capacity=128, method="dflash2", supported_methods=("mtp", "dflash2"))}, "dflash2"),
        ((thor,), 1, {"mixed_prefill": MixedPrefillParameters(enabled=True)}, "--mixed-prefill"),
        ((thor,), 1, {"online_mxfp8": OnlineMXFP8Parameters(enabled=True), "speculation": SpeculationParameters(draft_tokens=5, max_draft_tokens=7, token_capacity=128, method="dflash2", supported_methods=("mtp", "dflash2"))}, "dflash2|--online-mxfp8"),
        ((thor,), 1, {"shard_hyperconnections": True}, "tensor parallelism|--shard-hyperconnections"),
        ((thor,), 1, {"native_dense_activations": NativeDenseActivationsParameters(enabled=True)}, "--native-dense-activations"),
    ):
        params = replace(base_params, **param_updates)
        ctx = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], gpus=gpus, world_size=world_size)
        with pytest.raises(UsageError, match=pattern):
            params.validate(ctx)
        fake_plan = SimpleNamespace(
            gpus=gpus, world_size=world_size, speculation=params.speculation, parameters=params,
        )
        with pytest.raises(UsageError, match=pattern):
            prepare_qwen38(None, fake_plan, compile_forwards=False, kernel_cache=None, progress=None)
    assert (11, 0) in RECIPE.capabilities

    _require_sm110()
    from hyperflare_recipes.components.rms_norm import PreparedRMSNorm

    device = torch.device("cuda:0")
    x = torch.randn((8, 256), dtype=torch.bfloat16, device=device)
    w = torch.randn((256,), dtype=torch.bfloat16, device=device) * 0.1
    out = torch.full_like(x, float("nan"))
    with _session("off") as session:
        norm = PreparedRMSNorm(x, w, out, eps=1e-6, session=session, name="norm", zero_centered=True)
        session.tune()
        result = norm(x)
        assert result.data_ptr() == out.data_ptr()
        assert torch.isfinite(out).all()
        norm.functional(session=session)
        functional_result = norm(x)
        assert functional_result.data_ptr() != out.data_ptr()
        torch.testing.assert_close(functional_result, out, atol=0, rtol=0)
        with pytest.raises(ValueError, match="unsupported Breeze norm form"):
            PreparedRMSNorm(x, w, out, eps=1e-6, residual=x, session=session, name="norm_full")
        with pytest.raises(ValueError, match="unsupported Breeze norm form"):
            PreparedRMSNorm(x, w, out, eps=1e-6, form_name="full", session=session, name="norm_full2")
        with pytest.raises(ValueError, match="plain Breeze RMSNorm does not accept a residual"):
            PreparedRMSNorm(x, w, out, eps=1e-6, form_name="plain", residual=x, session=session, name="norm_plain_res")
        with pytest.raises(ValueError, match="BF16 activations"):
            PreparedRMSNorm(x.float(), w, out, eps=1e-6, session=session, name="norm_fp32")
        with pytest.raises(ValueError, match="plain Breeze RMSNorm does not accept residual or scale_logits"):
            norm(x, residual=x)
        with pytest.raises(ValueError, match="plain Breeze RMSNorm does not accept residual or scale_logits"):
            norm(x, scale_logits=x)

        from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
        q = torch.randn((8, 4, 64), dtype=torch.bfloat16, device=device)
        k_gqa = torch.randn((8, 2, 64), dtype=torch.bfloat16, device=device)
        v_gqa = torch.randn((8, 2, 64), dtype=torch.bfloat16, device=device)
        cu = torch.tensor([0, 8], dtype=torch.int32, device=device)
        out_attn = torch.empty_like(q)
        with pytest.raises(ValueError, match="equal Q/K/V head counts"):
            PreparedVarlenAttention(q, k_gqa, v_gqa, cu, out_attn, workspace=None, session=session, name="varlen_gqa")
        with pytest.raises(ValueError, match="math_mode='flash'"):
            PreparedVarlenAttention(q, q, q, cu, out_attn, workspace=None, math_mode="exact", session=session, name="varlen_math")

    from hyperflare_recipes.components.weights import DirectWeightLoader
    fake_loader = object.__new__(DirectWeightLoader)
    fake_loader.device = device
    fake_loader._session = object()
    fake_loader._sources = {}
    fake_loader.max_rows = 64
    with pytest.raises(ValueError, match="dual a4_prefill"):
        fake_loader.load_fp4_experts(("e0",), hidden_size=256, intermediate_size=128, format="nvfp4",
                                     activation_mode="a4", a4_prefill=True, top_k=2)
    with pytest.raises(ValueError, match="activation_mode 'a4' or 'a16'"):
        fake_loader.load_fp4_experts(("e0",), hidden_size=256, intermediate_size=128, format="nvfp4",
                                     activation_mode="bogus", top_k=2)
    with pytest.raises(ValueError, match="weight and activation scale vectors"):
        fake_loader.load_fp4_experts(("e0",), hidden_size=256, intermediate_size=128, format="nvfp4",
                                     activation_mode="a4", scale_vectors=None, top_k=2)
    with pytest.raises(ValueError, match="Breeze CSF routed experts require activation_mode 'a4'"):
        fake_loader.load_nvfp4_experts(("e0",), hidden_size=256, intermediate_size=128,
                                       scale_vectors=(torch.ones(1),) * 4, activation_mode="a16", top_k=2)
    with pytest.raises(ValueError, match="four positive finite CPU float32 vectors"):
        fake_loader.load_nvfp4_experts(("e0",), hidden_size=256, intermediate_size=128,
                                       scale_vectors=(torch.zeros(1),) * 4, activation_mode="a4", top_k=2)

    # Verify PreparedHyperconnection does not mutate standalone module weights in place,
    # and reuses loader-preprepared _breeze_mix without duplicating `up`.
    from hyperflare_recipes.recipes.qwen38.hyperconnection import (
        HyperconnectionScratch,
        PreparedHyperconnection,
        prepare_breeze_mix,
    )

    up_w = torch.randn((10240, 320), dtype=torch.bfloat16, device=device) * 0.02
    up_before = up_w.clone()
    hc_mod = SimpleNamespace(
        hc_count=4,
        hidden_size=2560,
        hc_norm=SimpleNamespace(weight=torch.zeros((10240,), dtype=torch.float32, device=device), eps=1e-6),
        input_mix_weight_down=SimpleNamespace(weight=torch.randn((320, 10240), dtype=torch.bfloat16, device=device) * 0.02),
        input_mix_weight_up=SimpleNamespace(weight=up_w),
        block_inject_weight=SimpleNamespace(weight=torch.randn((4, 10240), dtype=torch.bfloat16, device=device) * 0.02),
    )
    hc_scratch = HyperconnectionScratch.allocate(8, device)
    with _session("off") as session:
        PreparedHyperconnection(
            hc_mod, hc_scratch, priming_state=torch.zeros((8, 10240), dtype=torch.bfloat16, device=device),
            session=session, name="hc",
        )
        session.tune()
    assert torch.equal(up_w, up_before)

    pre = prepare_breeze_mix(hc_mod, max_rows=64)
    assert pre.up.data_ptr() == up_w.data_ptr()
    with _session("off") as session:
        hc_reused = PreparedHyperconnection(
            hc_mod, hc_scratch, priming_state=torch.zeros((8, 10240), dtype=torch.bfloat16, device=device),
            session=session, name="hc_reused",
        )
        assert hc_reused._mix is pre
        session.tune()
    # Refuses larger tokens on an already-packed module instead of double-permuting `up`.
    with _session("off") as session:
        with pytest.raises(ValueError, match="exceed loader-prepared Breeze max_rows"):
            PreparedHyperconnection(
                hc_mod, HyperconnectionScratch.allocate(128, device),
                priming_state=torch.zeros((128, 10240), dtype=torch.bfloat16, device=device),
                session=session, name="hc_too_big",
            )


class _PLEForward:
    def __init__(self, lookup, progress):
        self.lookup, self.progress = lookup, progress

    def __call__(self):
        self.lookup.publish()
        self.progress.add_(1)
        self.lookup(self.progress)


def test_breeze_ple_delivery_matches_reference_through_cuda_graph(tmp_path):
    _require_sm110()
    import threading
    import time
    from b12x.sequence import ple_embedding
    from b12x.sequence._shared.disk_table import MappedHostAllocation
    from b12x.sequence.ple_embedding.reference import lookup as reference_lookup
    from b12x.sequence.ple_hash.reference import ple_hash_packed_reference
    from cuda.bindings import driver
    from hyperflare_recipes.recipes.qwen38.ple import PLEMetadata
    from ignition.components.ngram_delivery import PreparedPLELookup
    from ignition.components.readiness import ReadinessTimings
    from ignition.preparation.compile_pool import CompilePool

    device = torch.device("cuda:0")
    tokens, max_seqs, eos = 12, 3, 2
    caps = ple_embedding.Caps(
        device=device, max_tokens=tokens, max_seqs=max_seqs,
        vocab_size=256, eos_token_id=eos, max_order=3, heads_per_order=8,
        dense_layer_ordinal=0, base_table_size=101, embedding_dim=2560, tp_size=1, tp_rank=0,
        quant_mode="nvfp4_group16", table_memory="io_uring",
    )
    layout = ple_embedding.storage_layout(caps)
    rows, heads = layout.geometry.padded_vocab_size, caps.head_count
    weight = torch.arange(rows * 80).remainder(256).byte().view(rows, 80)
    scales = torch.arange(rows * 10).remainder(5).add(1).float().to(torch.float8_e4m3fn).view(rows, 10)
    mailbox = MappedHostAllocation((tokens * heads + 1,), torch.int64, device)
    flag = MappedHostAllocation((1,), torch.int32, device)
    progress = MappedHostAllocation((1,), torch.int32, device)
    for region in (mailbox, flag, progress):
        region.host_view.zero_()
    ready = torch.cuda.Event(external=True)
    ready.record()
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    table = SimpleNamespace(
        layout=layout,
        geometry=ple_embedding.allocate_geometry(layout.geometry, device=device),
        hashes=torch.full((tokens, heads), -1, dtype=torch.int64, device=device),
        weights=torch.zeros((tokens * heads, 80), dtype=torch.uint8, device=device),
        scales=torch.zeros((tokens * heads, 10), dtype=torch.uint8, device=device),
        scale=torch.tensor([0.25], dtype=torch.float32, device=device),
        mailbox=mailbox,
        ready=ready,
        sequence=torch.zeros(1, dtype=torch.int64, device=device),
        timings=ReadinessTimings.allocate(frame, 1),
    )
    metadata = PLEMetadata.allocate(tokens, max_seqs, device, eos_token_id=eos)
    output = torch.empty((tokens, 2560), dtype=torch.bfloat16, device=device)
    staging_w = torch.empty_like(table.weights, device="cpu", pin_memory=True)
    staging_s = torch.empty_like(table.scales, device="cpu", pin_memory=True)

    try:
        with _session("off") as session:
            lookup = PreparedPLELookup(table, metadata, output, caps, session=session, name="ple")
            assert lookup._breeze
            session.tune()
            forward = _PLEForward(lookup, progress.device_view)
            artifact = tmp_path / "ple_compiled.bin"
            with CompilePool(device) as pool:
                pool.submit(forward, artifact).result()
            with artifact.open("rb") as source:
                compiled = torch.compiler.load_compiled_function(source)
            compiled(forward)
            torch.cuda.synchronize()

            compute, copies = torch.cuda.Stream(), torch.cuda.Stream()
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph, stream=compute):
                compiled(forward)
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated()

            cases = [
                # Multi-seq with mid-sequence EOS clamping (index 2 == eos) and non-EOS history on seq 1.
                (
                    torch.tensor([11, 22, eos, 33, 44, 55, 66, 77, 88, 99, 100, 101], dtype=torch.int64),
                    torch.tensor([0, 5, 9, 9], dtype=torch.int32),
                    torch.tensor([[eos, eos], [7, 13], [eos, eos]], dtype=torch.int64),
                ),
                # Partial single-seq batch with inactive tail (tests tail masking).
                (
                    torch.tensor([eos, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115], dtype=torch.int64),
                    torch.tensor([0, 4, 4, 4], dtype=torch.int32),
                    torch.tensor([[5, 9], [eos, eos], [eos, eos]], dtype=torch.int64),
                ),
                # Empty batch (cu == [0, 0, 0, 0]).
                (
                    torch.arange(tokens, dtype=torch.int64),
                    torch.tensor([0, 0, 0, 0], dtype=torch.int32),
                    torch.full((max_seqs, 2), eos, dtype=torch.int64),
                ),
            ]
            for generation, (tok_ids, cu, hist) in enumerate(cases, 1):
                live = int(cu[-1].item())
                frame.fill_(generation % 2)
                metadata.token_ids.copy_(tok_ids)
                metadata.query_start_loc.copy_(cu)
                metadata.committed_history.copy_(hist)
                metadata.num_seqs.fill_(int((cu[1:] > cu[:-1]).sum().item()))
                metadata.num_tokens.fill_(live)
                table.sequence.fill_(generation)
                progress.host_view.zero_()
                output.fill_(float("nan"))
                torch.cuda.synchronize()
                errors, actual_ids = [], []

                def _gather():
                    try:
                        deadline = time.monotonic() + 10
                        while mailbox.host_view[-1].item() != generation:
                            if time.monotonic() > deadline:
                                raise RuntimeError("GPU did not publish PLE requests")
                            time.sleep(0.0001)
                        requested = mailbox.host_view[:-1].clone().reshape(tokens, heads)
                        actual_ids.append(requested)
                        while progress.host_view.item() != 1:
                            if time.monotonic() > deadline:
                                raise RuntimeError("GPU did not advance progress while awaiting PLE delivery")
                            time.sleep(0.0001)
                        # Fill inactive rows with non-zero bytes to prove ngram_dequant ignores them.
                        staging_w.fill_(0xFF)
                        staging_s.fill_(0x7F)
                        flat = requested.flatten()
                        valid = flat >= 0
                        if bool(valid.any()):
                            staging_w[valid] = weight[flat[valid]]
                            staging_s[valid] = scales.view(torch.uint8)[flat[valid]]
                    except BaseException as error:
                        errors.append(error)
                    finally:
                        flag.host_view.fill_(generation)

                with torch.cuda.stream(copies):
                    (status,) = driver.cuStreamWaitValue32(
                        driver.CUstream(copies.cuda_stream),
                        flag.device_view.data_ptr(),
                        generation,
                        driver.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ,
                    )
                    assert int(status) == 0
                    table.weights.copy_(staging_w, non_blocking=True)
                    table.scales.copy_(staging_s, non_blocking=True)
                    ready.record(copies)
                reader = threading.Thread(target=_gather)
                reader.start()
                with torch.cuda.stream(compute):
                    graph.replay()
                compute.synchronize()
                reader.join()
                if errors:
                    raise errors[0]
                assert progress.host_view.item() == 1
                assert torch.cuda.memory_allocated() == allocated
                got_ids = actual_ids[0]
                if live > 0:
                    active_seqs = int((cu[1:] > cu[:-1]).sum().item())
                    expected_ids = ple_hash_packed_reference(
                        tok_ids[:live], cu[: active_seqs + 1], hist[:active_seqs], eos_token_id=eos,
                        multipliers=table.geometry.multipliers.cpu(),
                        prime_sizes=table.geometry.prime_sizes.cpu(),
                        table_offsets=table.geometry.table_offsets.cpu(),
                        heads_per_order=8,
                    )
                    torch.testing.assert_close(got_ids[:live], expected_ids, atol=0, rtol=0)
                assert bool((got_ids[live:] == -1).all())
                expected_out = reference_lookup(
                    weight, scales, got_ids, quant_mode="nvfp4_group16",
                    weight_scale_2=table.scale.cpu(), shard_start=0, embedding_dim=2560, num_tokens=live,
                )
                torch.testing.assert_close(output.cpu(), expected_out, atol=0, rtol=0)
            graph.reset()
    finally:
        for region in (mailbox, flag, progress):
            region.close()


def test_breeze_padding_rows_zeroed_and_rebind_validation():
    _require_sm110()
    from dataclasses import replace
    from hyperflare_recipes.components.recurrent import PreparedShortConv
    from hyperflare_recipes.recipes.qwen38.attention import (
        PreparedAttention,
        QSAMetadata,
        QSAScratch,
        QSAState,
        RotaryTables,
    )

    device = torch.device("cuda:0")
    # PreparedShortConv must leave skipped/null_slot padding rows defined as zero.
    w_conv = torch.randn((128, 4), dtype=torch.bfloat16, device=device) * 0.1
    conv_state = torch.zeros((4, 128, 3), dtype=torch.bfloat16, device=device)
    x = torch.randn((6, 128), dtype=torch.bfloat16, device=device)
    cu = torch.tensor([0, 3, 6], dtype=torch.int32, device=device)
    slots = torch.tensor([1, 0], dtype=torch.int64, device=device)  # seq 1 is null_slot=0 (padding)
    has_state = torch.tensor([False, False], dtype=torch.bool, device=device)
    with _session("off") as session:
        conv = PreparedShortConv(
            w_conv, state_shape=tuple(conv_state.shape), rows=6, session=session,
            dilation=1, index_dtype=torch.int64, has_state_dtype=torch.bool,
            accepted_dtype=None, residual=False, null_slot=0,
        )
        session.tune()
        out = conv(x, conv_state, cu_seqlens=cu, slots=slots, has_state=has_state)
        assert torch.isfinite(out[:3]).all()
        assert torch.equal(out[3:], torch.zeros_like(out[3:]))

    # rebind_pages_for_preparation must validate raw selector storage and cache ABI on Breeze.
    cfg = SimpleNamespace(
        head_dim=256,
        rope_parameters={"partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10], "rope_theta": 10000000},
    )
    rotary = RotaryTables.allocate(cfg, 256, device)
    state = QSAState.allocate(pages=4, slots=3, device=device, page_size=64, draft_tokens=7, kv_heads=2)
    meta = QSAMetadata.allocate(tokens=4, batch=1, context=256, device=device)
    scratch = QSAScratch.allocate(4, device)
    src = torch.randn((4, 2560), dtype=torch.bfloat16, device=device) * 0.05
    with _session("off") as session:
        qsa = PreparedAttention(
            _dummy_qsa_module(device), _dummy_qsa_weights(device), src, scratch, state, meta, rotary,
            session=session, name="qsa_rebind", draft_tokens=7, max_cache_pages=8,
        )
        session.tune()
        resized = state.resize_pages_for_preparation(6)
        qsa.rebind_pages_for_preparation(resized)
        bad_raw = replace(resized, raw_k_ring=resized.raw_k_ring.clone())
        with pytest.raises(ValueError, match="raw selector state"):
            qsa.rebind_pages_for_preparation(bad_raw)
        bad_dtype = replace(resized, main_k_cache=torch.zeros_like(resized.main_k_cache, dtype=torch.bfloat16))
        with pytest.raises(ValueError, match="cache ABI"):
            qsa.rebind_pages_for_preparation(bad_dtype)


def test_weight_loader_cpu_only_init_and_subclass_load_linear_without_max_rows():
    from hyperflare_recipes.components.weights import DirectWeightLoader
    from hyperflare_recipes.recipes.qwen38.weights import QwenWeightLoader

    # Constructing QwenWeightLoader with an unavailable CUDA ordinal must remain CPU-only.
    dummy_manifest = SimpleNamespace(tensors={})
    loader = QwenWeightLoader(dummy_manifest, "cuda:99")
    assert loader.device == "cuda:99"

    # Subclasses like BlockFP8WeightLoader override load_linear_group without max_rows;
    # load_linear(..., max_rows=None) must not forward max_rows.
    seen = []

    class _BlockFP8LikeLoader(DirectWeightLoader):
        def load_linear_group(self, prefixes, *, row_ranges=None, column_range=None, temporary=False):
            seen.append((prefixes, row_ranges, column_range, temporary))
            return "loaded"

    sub = _BlockFP8LikeLoader(dummy_manifest, "cpu")
    sub._session = object()
    assert sub.load_linear("layer.0.proj") == "loaded"
    assert seen == [(("layer.0.proj",), (None,), None, False)]


def test_breeze_gdn_moe_shared_add_and_hyperconnection_match_reference():
    _require_sm110()
    from breeze import moe as breeze_moe
    from hyperflare_recipes.components.gated_delta import DeltaMetadata, GDNScratch, GDNState, PreparedGDN
    from hyperflare_recipes.components.moe import PreparedRoutedExperts, prepare_breeze_nvfp4_experts
    from hyperflare_recipes.recipes.qwen38.hyperconnection import (
        HyperconnectionScratch,
        PreparedHyperconnection,
    )

    device = torch.device("cuda:0")

    # 1. Breeze MoE with fused routing + gated shared-expert add matches direct breeze.moe.run.
    num_experts, hidden, inter, top_k, rows = 8, 256, 128, 2, 4
    w13 = torch.randint(0, 256, (num_experts, 2 * inter, hidden // 2), dtype=torch.uint8, device=device)
    s13 = torch.ones((num_experts, 2 * inter, hidden // 16), dtype=torch.float8_e4m3fn, device=device)
    w2 = torch.randint(0, 256, (num_experts, hidden, inter // 2), dtype=torch.uint8, device=device)
    s2 = torch.ones((num_experts, hidden, inter // 16), dtype=torch.float8_e4m3fn, device=device)
    gs13 = torch.full((num_experts, 2), 0.1, dtype=torch.float32, device=device)
    gs2 = torch.full((num_experts,), 0.1, dtype=torch.float32, device=device)
    experts = prepare_breeze_nvfp4_experts(
        w13=w13, s13=s13, w2=w2, s2=s2, global_scale_w13=gs13, global_scale_w2=gs2,
        top_k=top_k, max_rows=16, renormalize=True, shared_add=True, in_place=True,
    )
    src = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.1
    logits = torch.randn((rows, num_experts), dtype=torch.bfloat16, device=device)
    shared_rows = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.1
    shared_gate = torch.randn((rows, 1), dtype=torch.bfloat16, device=device)
    out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    ids = torch.empty((rows, top_k), dtype=torch.int32, device=device)
    weights = torch.empty((rows, top_k), dtype=torch.float32, device=device)
    with _session("off") as session:
        routed = PreparedRoutedExperts(src, experts, ids, weights, out, session=session, name="moe_test")
        session.tune()
        routed.functional(session=session)
        actual = routed(src, router_logits=logits, shared_rows=shared_rows, shared_gate=shared_gate)
        ws, st = routed._breeze_buffers.get()
        expected = torch.empty_like(actual)
        breeze_moe.run(
            experts.experts,
            breeze_moe.Inputs(
                x=src, out=expected, workspace=ws, state=st, logits=logits,
                shared=breeze_moe.SharedAdd(rows=shared_rows, gate=shared_gate),
            ),
        )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    # 2. Breeze Hyperconnection mix_runtime + combine_norm_runtime numerics.
    hc_tokens = 4
    def _make_hc_mod():
        return SimpleNamespace(
            hc_count=4,
            hidden_size=2560,
            hc_norm=SimpleNamespace(weight=torch.randn((10240,), dtype=torch.float32, device=device) * 0.05, eps=1e-6),
            input_mix_weight_down=SimpleNamespace(weight=torch.randn((320, 10240), dtype=torch.bfloat16, device=device) * 0.02),
            input_mix_weight_up=SimpleNamespace(weight=torch.randn((10240, 320), dtype=torch.bfloat16, device=device) * 0.02),
            block_inject_weight=SimpleNamespace(weight=torch.randn((4, 10240), dtype=torch.bfloat16, device=device) * 0.02),
        )

    m0, m1 = _make_hc_mod(), _make_hc_mod()
    hc_scratch = HyperconnectionScratch.allocate(hc_tokens, device)
    priming = torch.zeros((hc_tokens, 10240), dtype=torch.bfloat16, device=device)
    with _session("off") as session:
        hc0 = PreparedHyperconnection(m0, hc_scratch, priming_state=priming, session=session, name="hc0")
        hc1 = PreparedHyperconnection(m1, hc_scratch, priming_state=priming, session=session, name="hc1")
        hc0.prepare_combine_norm(hc1, priming_state=priming, session=session, name="hc0.combine")
        session.tune()
        hc0.functional(session=session)
        hc1.functional(session=session)
        res = torch.randn((hc_tokens, 10240), dtype=torch.bfloat16, device=device) * 0.1
        mixed, inj = hc0.mix_runtime(res)
        assert mixed.shape == (hc_tokens, 2560) and inj.shape == (hc_tokens, 4)
        assert torch.isfinite(mixed).all() and torch.isfinite(inj).all()
        blk = torch.randn((hc_tokens, 2560), dtype=torch.bfloat16, device=device) * 0.1
        comb_res, comb_norm = hc0.combine_norm_runtime(res, blk, inj)
        ref_comb = hc0.combine_runtime(res, blk, inj)
        torch.testing.assert_close(comb_res.float(), ref_comb.float(), atol=2e-2, rtol=2e-2)
        assert torch.isfinite(comb_norm).all()

    # 3. Breeze GDN prefill & decode (including width-1 accepted and zeroed padding rows).
    gdn_mod = SimpleNamespace(
        hidden_size=2560, num_k_heads=16, num_v_heads=48, head_k_dim=128, head_v_dim=128,
        key_dim=2048, value_dim=6144, conv_dim=10240, conv_kernel_size=4,
        activation="silu",
        conv1d=SimpleNamespace(weight=torch.randn((10240, 1, 4), dtype=torch.bfloat16, device=device) * 0.05, bias=None),
        A_log=torch.randn((48,), dtype=torch.bfloat16, device=device) * 0.1,
        dt_bias=torch.randn((48,), dtype=torch.bfloat16, device=device) * 0.1,
        norm=SimpleNamespace(
            weight=torch.ones((128,), dtype=torch.bfloat16, device=device),
            variance_epsilon=1e-6, activation="silu",
        ),
    )
    gdn_weights = {
        "in_proj_qkvz": torch.randn((16384, 2560), dtype=torch.bfloat16, device=device) * 0.02,
        "in_proj_ba": torch.randn((96, 2560), dtype=torch.bfloat16, device=device) * 0.02,
        "out_proj": torch.randn((2560, 6144), dtype=torch.bfloat16, device=device) * 0.02,
    }
    gdn_state = GDNState(
        torch.zeros((4, 10240, 10), dtype=torch.bfloat16, device=device),
        torch.zeros((4, 48, 128, 128), dtype=torch.float32, device=device),
    )
    gdn_src = torch.randn((4, 2560), dtype=torch.bfloat16, device=device) * 0.05
    gdn_scratch = GDNScratch.allocate(4, device)
    meta_pre = DeltaMetadata.allocate(2, device)
    meta_dec = DeltaMetadata.allocate(2, device, verification_columns=6)
    with _session("off") as session:
        gdn_pre = PreparedGDN(
            gdn_mod, gdn_weights, gdn_src, gdn_scratch, gdn_state, meta_pre,
            mode="prefill", session=session, name="gdn_pre", checkpoint_export=False,
        )
        gdn_dec = PreparedGDN(
            gdn_mod, gdn_weights, gdn_src[:2], gdn_scratch.rows(2), gdn_state, meta_dec,
            mode="decode", session=session, name="gdn_dec", checkpoint_export=False, in_place=True,
        )
        gdn_pre.functional(session=session, dynamic_metadata=True)
        gdn_dec.functional(session=session, dynamic_metadata=True)
        session.tune()

        # Prefill with seq 0 active (2 tokens) and seq 1 padding (null_slot=0, 2 tokens).
        meta_pre.query_start_loc.copy_(torch.tensor([0, 2, 4], dtype=torch.int32, device=device))
        meta_pre.convolution_slots.copy_(torch.tensor([1, 0], dtype=torch.int64, device=device))
        meta_pre.final_state_indices.copy_(torch.tensor([1, 0], dtype=torch.int64, device=device))
        meta_pre.fresh.copy_(torch.tensor([True, True], dtype=torch.bool, device=device))
        meta_pre.num_seqs.fill_(2)
        meta_pre.num_tokens.fill_(4)
        out_pre = gdn_pre(gdn_src, metadata=meta_pre)
        assert torch.isfinite(out_pre[:2]).all()
        assert torch.equal(out_pre[2:], torch.zeros_like(out_pre[2:]))

        # Width-1 accepted decode (tests dynamic state_indices.shape[1] == 6, not hardcoded 8).
        meta_dec.query_start_loc.copy_(torch.tensor([0, 1, 2], dtype=torch.int32, device=device))
        meta_dec.state_indices.zero_()
        meta_dec.state_indices[0, 0] = 1
        meta_dec.accepted_tokens.copy_(torch.tensor([1, 1], dtype=torch.int32, device=device))
        meta_dec.num_seqs.fill_(2)
        meta_dec.num_tokens.fill_(2)
        out_dec = gdn_dec(gdn_src[:2], metadata=meta_dec)
        assert torch.isfinite(out_dec[0]).all()
        assert torch.equal(out_dec[1], torch.zeros_like(out_dec[1]))


def test_breeze_gdn_width_transitions_and_commit_parity():
    """Width-1 Breeze decode and wider Breeze verification + commit match in FP32 beta & norm arithmetic."""
    _require_sm110()
    from hyperflare_recipes.components.gated_delta import GDNScratch, GDNState, PreparedGDN
    from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
    from hyperflare_recipes.components.gdn_recovery import (
        GDNLayerRecords,
        PreparedGDNCommit,
        PreparedRecoveredRecurrence,
    )
    from hyperflare_recipes.components.recurrent import DeltaMetadata

    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(1234)
    gdn_mod = SimpleNamespace(
        hidden_size=2560, num_k_heads=16, num_v_heads=48, head_k_dim=128, head_v_dim=128,
        key_dim=2048, value_dim=6144, conv_dim=10240, conv_kernel_size=4,
        activation="silu",
        conv1d=SimpleNamespace(weight=torch.randn((10240, 1, 4), generator=gen, dtype=torch.bfloat16, device=device) * 0.5, bias=None),
        A_log=torch.randn((48,), generator=gen, dtype=torch.bfloat16, device=device) * 0.2,
        dt_bias=torch.randn((48,), generator=gen, dtype=torch.bfloat16, device=device) * 0.2,
        norm=SimpleNamespace(
            # Non-unit BF16 norm weights exercise FP32 vs BF16-rounded weighting differences.
            weight=(1.0 + 0.4 * torch.randn((128,), generator=gen, dtype=torch.bfloat16, device=device)),
            variance_epsilon=1e-6, activation="silu",
        ),
    )
    gdn_weights = {
        "in_proj_qkvz": torch.randn((16384, 2560), generator=gen, dtype=torch.bfloat16, device=device) * 0.04,
        "in_proj_ba": torch.randn((96, 2560), generator=gen, dtype=torch.bfloat16, device=device) * 0.04,
        "out_proj": torch.randn((2560, 6144), generator=gen, dtype=torch.bfloat16, device=device) * 0.02,
    }
    prefill_x = torch.randn((2, 2560), generator=gen, dtype=torch.bfloat16, device=device) * 1.5
    step_x = torch.randn((4, 2560), generator=gen, dtype=torch.bfloat16, device=device) * 1.5

    def _make_state():
        slots = 2
        region = 48 * 128 * 128 * 4
        backing = torch.zeros((slots, region + 4096), dtype=torch.uint8, device=device)
        recurrent = backing[:, :region].view(torch.float32).view(slots, 48, 128, 128)
        conv = torch.zeros((slots, 10240, 8), dtype=torch.bfloat16, device=device)
        return backing, GDNState(conv, recurrent)

    backing_a, state_a = _make_state()
    backing_b, state_b = _make_state()
    backing_c, state_c = _make_state()
    backing_neg_beta, state_neg_beta = _make_state()
    backing_neg_norm, state_neg_norm = _make_state()
    backing_bound, state_bound = _make_state()

    meta_pre = DeltaMetadata.allocate(1, device)
    meta_w1 = DeltaMetadata.allocate(1, device, verification_columns=4)
    meta_w4 = DeltaMetadata.allocate(1, device, verification_columns=4)
    records = GDNLayerRecords.allocate((0,), 1, device, key_heads=16, value_heads=48, width=4)
    counts = torch.zeros((1,), dtype=torch.int32, device=device)

    with _session("off") as session:
        pre = PreparedGDN(
            gdn_mod, gdn_weights, prefill_x, GDNScratch.allocate(2, device), state_a, meta_pre,
            mode="prefill", session=session, name="gdn_pre", checkpoint_export=False,
        )
        w1_a = PreparedGDN(
            gdn_mod, gdn_weights, step_x[:1], GDNScratch.allocate(1, device), state_a, meta_w1,
            mode="decode", session=session, name="gdn_w1_a", checkpoint_export=False, in_place=True,
        )
        w1_b = PreparedGDN(
            gdn_mod, gdn_weights, step_x[:1], GDNScratch.allocate(1, device), state_b, meta_w1,
            mode="decode", session=session, name="gdn_w1_b", checkpoint_export=False, in_place=True,
        )
        w4_b = PreparedGDN(
            gdn_mod, gdn_weights, step_x[:4], GDNScratch.allocate(4, device), state_b, meta_w4,
            mode="decode", session=session, name="gdn_w4_b", checkpoint_export=False, records=records[0],
        )
        commit_b = PreparedGDNCommit(
            backing_b, {0: state_b.recurrent}, records, meta_w4, counts, key_heads=16, value_heads=48,
        )
        w1_c = PreparedGDN(
            gdn_mod, gdn_weights, step_x[:1], GDNScratch.allocate(1, device), state_c, meta_w1,
            mode="decode", session=session, name="gdn_w1_c", checkpoint_export=False, in_place=True,
        )
        w4_c = PreparedGDN(
            gdn_mod, gdn_weights, step_x[:4], GDNScratch.allocate(4, device), state_c, meta_w4,
            mode="decode", session=session, name="gdn_w4_c", checkpoint_export=False, records=records[0],
        )
        commit_c = PreparedGDNCommit(
            backing_c, {0: state_c.recurrent}, records, meta_w4, counts, key_heads=16, value_heads=48,
        )
        # Negative control 1 (beta-only): BF16 beta with FP32 norm must fail the tight state bound.
        neg_beta_scratch = GDNScratch.allocate(4, device)
        w4_neg_beta = PreparedGDN(
            gdn_mod, gdn_weights, step_x[:4], neg_beta_scratch, state_neg_beta, meta_w4,
            mode="decode", session=session, name="gdn_w4_neg_beta", checkpoint_export=False, records=records[0],
        )
        w4_neg_beta.recovered = PreparedRecoveredRecurrence(
            mixed_qkv=neg_beta_scratch.convolved_qkv, a=neg_beta_scratch.a, b=neg_beta_scratch.b, A_log=gdn_mod.A_log,
            dt_bias=gdn_mod.dt_bias, state=state_neg_beta.recurrent, metadata=meta_w4, output=neg_beta_scratch.recurrence,
            records=records[0], key_heads=16, value_heads=48, convolution=None, round_beta=True,
        )
        commit_neg_beta = PreparedGDNCommit(
            backing_neg_beta, {0: state_neg_beta.recurrent}, records, meta_w4, counts, key_heads=16, value_heads=48,
        )

        # Negative control 2 (norm-only): FP32 beta with BF16-rounded output norm must fail the output bound.
        neg_norm_scratch = GDNScratch.allocate(4, device)
        w4_neg_norm = PreparedGDN(
            gdn_mod, gdn_weights, step_x[:4], neg_norm_scratch, state_neg_norm, meta_w4,
            mode="decode", session=session, name="gdn_w4_neg_norm", checkpoint_export=False, records=records[0],
        )
        w4_neg_norm.output_norm = PreparedGatedRMSNorm(
            neg_norm_scratch.recurrence.view(4, 48, 128), neg_norm_scratch.z.view(4, 48, 128), gdn_mod.norm.weight,
            neg_norm_scratch.gated.view(4, 48, 128), meta_w4.num_tokens,
            eps=gdn_mod.norm.variance_epsilon, round_normalized=True, activation=gdn_mod.norm.activation,
        )

        # Bound (non-functional) width-4 verification path via run_sequence().
        bound_scratch = GDNScratch.allocate(4, device)
        w4_bound = PreparedGDN(
            gdn_mod, gdn_weights, step_x[:4], bound_scratch, state_bound, meta_w4,
            mode="decode", session=session, name="gdn_w4_bound", checkpoint_export=False, records=records[0],
        )

        assert w4_b.recovered.options["BETA_BF16"] is False
        assert w4_b.recovered.beta_dtype is torch.float32
        assert w4_b.output_norm.options["ROUND_NORMALIZED"] is False

        for op in (pre, w1_a, w1_b, w4_b, w1_c, w4_c, w4_neg_beta, w4_neg_norm):
            op.functional(session=session, dynamic_metadata=True)
        for commit in (commit_b, commit_c, commit_neg_beta):
            commit.functional(session=session, dynamic_metadata=True)
        session.tune()

        # Prefill identical starting state into state_a, then clone into all test paths.
        meta_pre.query_start_loc.copy_(torch.tensor([0, 2], dtype=torch.int32, device=device))
        meta_pre.convolution_slots.copy_(torch.tensor([1], dtype=torch.int64, device=device))
        meta_pre.final_state_indices.copy_(torch.tensor([1], dtype=torch.int64, device=device))
        meta_pre.fresh.copy_(torch.tensor([True], dtype=torch.bool, device=device))
        meta_pre.num_seqs.fill_(1)
        meta_pre.num_tokens.fill_(2)
        pre(prefill_x, metadata=meta_pre)
        for dst in (state_b, state_c, state_neg_beta, state_neg_norm, state_bound):
            dst.convolution.copy_(state_a.convolution)
            dst.recurrent.copy_(state_a.recurrent)

        # Path A (reference): three sequential width-1 Breeze decode steps (t0, t1, t2).
        meta_w1.query_start_loc.copy_(torch.tensor([0, 1], dtype=torch.int32, device=device))
        meta_w1.state_indices.zero_()
        meta_w1.state_indices[0, 0] = 1
        meta_w1.accepted_tokens.fill_(1)
        meta_w1.num_seqs.fill_(1)
        meta_w1.num_tokens.fill_(1)
        out_a = [w1_a(step_x[i:i + 1], metadata=meta_w1) for i in range(3)]
        # Verify non-degenerate O(1) magnitudes so tight bounds are meaningful.
        assert float(state_a.recurrent[1].abs().max()) > 0.5
        assert float(out_a[0].abs().max()) > 0.5

        # Path B (width-4 -> width-1): verify [t0, t1, t2, t3], accept 2 (t0, t1), commit, then width-1 on t2.
        meta_w4.query_start_loc.copy_(torch.tensor([0, 4], dtype=torch.int32, device=device))
        meta_w4.convolution_slots.copy_(torch.tensor([1], dtype=torch.int64, device=device))
        meta_w4.state_indices.zero_()
        meta_w4.state_indices[0, 0] = 1
        meta_w4.accepted_tokens.fill_(1)
        meta_w4.num_seqs.fill_(1)
        meta_w4.num_tokens.fill_(4)
        out_b_verify = w4_b(step_x[:4], records=records[0], metadata=meta_w4)
        counts.fill_(2)
        commit_b(counts, records=records, metadata=meta_w4)
        meta_w1.accepted_tokens.fill_(2)
        out_b_t2 = w1_b(step_x[2:3], metadata=meta_w1)

        # Bound width-4 verification must match functional width-4 exactly.
        out_bound_verify = w4_bound(step_x[:4])
        torch.testing.assert_close(out_bound_verify, out_b_verify, atol=0, rtol=0)

        # Path C (width-1 -> width-4): width-1 on t0, then verify [t1, t2, t3, t0], accept 2 (t1, t2), commit.
        meta_w1.accepted_tokens.fill_(1)
        out_c_t0 = w1_c(step_x[0:1], metadata=meta_w1)
        verify_c_in = torch.cat([step_x[1:4], step_x[0:1]], dim=0)
        meta_w4.accepted_tokens.fill_(1)
        out_c_verify = w4_c(verify_c_in, records=records[0], metadata=meta_w4)
        counts.fill_(2)
        commit_c(counts, records=records, metadata=meta_w4)

        # Negative control 1 (BF16 beta only) and 2 (BF16-rounded norm only).
        meta_w4.accepted_tokens.fill_(1)
        w4_neg_beta(step_x[:4], records=records[0], metadata=meta_w4)
        counts.fill_(3)
        commit_neg_beta(counts, records=records, metadata=meta_w4)
        out_neg_norm = w4_neg_norm(step_x[:4], records=records[0], metadata=meta_w4)

        def _rel_l2(actual, expected):
            return float((actual.float() - expected.float()).norm() / expected.float().norm())

        # Tight FP32 state parity across both transition directions, and beta-only negative control fails it.
        state_rel_b = _rel_l2(state_b.recurrent[1], state_a.recurrent[1])
        state_rel_c = _rel_l2(state_c.recurrent[1], state_a.recurrent[1])
        state_rel_neg = _rel_l2(state_neg_beta.recurrent[1], state_a.recurrent[1])
        assert state_rel_b < 1e-4, f"width-4->1 state rel_l2={state_rel_b}"
        assert state_rel_c < 1e-4, f"width-1->4 state rel_l2={state_rel_c}"
        assert state_rel_neg > 5e-4, f"negative control BF16 beta should exceed state bound (got {state_rel_neg})"

        # Tight BF16 output parity across all 3 tokens and both transitions, and norm-only negative control fails it.
        for label, actual, expected in (
            ("b_t0", out_b_verify[0], out_a[0][0]),
            ("b_t1", out_b_verify[1], out_a[1][0]),
            ("b_t2", out_b_t2[0], out_a[2][0]),
            ("c_t0", out_c_t0[0], out_a[0][0]),
            ("c_t1", out_c_verify[0], out_a[1][0]),
            ("c_t2", out_c_verify[1], out_a[2][0]),
        ):
            rel = _rel_l2(actual, expected)
            assert rel < 3e-3, f"{label} output rel_l2={rel}"
        neg_norm_rel = _rel_l2(out_neg_norm[1], out_a[1][0])
        assert neg_norm_rel > 3e-3, f"negative control round_normalized=True should exceed output bound (got {neg_norm_rel})"
