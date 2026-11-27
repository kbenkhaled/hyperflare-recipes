# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Qwen hyperconnection mixing and residual injection."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch
from b12x.norm.hyperconnection import api as hc
from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall

from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate, PreparedShardedHyperconnectionGate
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.fixtures import hyperconnection as hc_fixtures
from ignition.preparation.tuning import declare, register_finalizer
from ignition.preparation.persistent import persistent_copy, persistent_zeros


def hyperconnection_extents(shard, sharded: bool):
    """Partition the lowrank axis while retaining normalization and injection weights."""
    if not sharded:
        return {}
    if shard.world_size < 2:
        raise ValueError("hyperconnection sharding requires tensor parallelism")
    lowrank = slice(*shard.partition(320, alignment=16))
    return {"input_mix_weight_down.weight": lowrank,
            "input_mix_weight_up.weight": (slice(None), lowrank)}


def normalization_gain(module):
    """Retain one FP32 gain for every prepared use of an immutable mixer."""
    gain = getattr(module, "_flare_norm_gain", None)
    if gain is None:
        gain = persistent_copy((1.0 + module.hc_norm.weight.detach().float()).contiguous())
        module._flare_norm_gain = gain
    return gain


def packed_down_projection(module: torch.nn.Module) -> torch.Tensor:
    if module.block_inject_weight is None:
        return module.input_mix_weight_down.weight
    packed = getattr(module, "packed_down_injection", None)
    if packed is None:
        down = module.input_mix_weight_down.weight
        injection = module.block_inject_weight.weight
        rows = down.shape[0] + injection.shape[0]
        packed = persistent_zeros(((rows + 15) // 16 * 16, down.shape[1]), dtype=down.dtype, device=down.device)
        with torch.no_grad():
            packed[:down.shape[0]].copy_(down)
            packed[down.shape[0]:rows].copy_(injection)
        module.input_mix_weight_down.weight = torch.nn.Parameter(packed[:down.shape[0]], requires_grad=False)
        module.block_inject_weight.weight = torch.nn.Parameter(packed[down.shape[0]:rows], requires_grad=False)
        module.register_buffer("packed_down_injection", packed, persistent=False)
    return packed


def prepare_breeze_mix(module: torch.nn.Module, *, max_rows: int) -> object:
    """Prepare one Breeze ``Mix`` in place on a loader-owned hyperconnection module."""
    existing = getattr(module, "breeze_mix", None)
    if existing is not None:
        if existing.max_rows < max_rows:
            raise ValueError(
                f"requested Breeze mix max_rows {max_rows} exceeds already-packed capacity {existing.max_rows}"
            )
        return existing
    from breeze import mix
    from ignition.preparation.tensor_metadata import record_numeric_tensor

    down = module.input_mix_weight_down.weight.detach()
    up = module.input_mix_weight_up.weight.detach()
    inject = None if module.block_inject_weight is None else module.block_inject_weight.weight.detach()
    for tensor in (module.hc_norm.weight.detach(), down, up, inject):
        if tensor is not None:
            record_numeric_tensor(tensor)
    prepared = mix.prepare(down, up, inject, streams=int(module.hc_count), max_rows=int(max_rows), in_place=True)
    record_numeric_tensor(prepared.up)
    module.breeze_mix = prepared
    return prepared


@dataclass(frozen=True)
class HyperconnectionScratch:
    """Shared activations and transient storage for serialized mixers.

    Gate workspace holds local partial logits for sharded mixers and private
    scratch for fused replicated mixers. Reduced logits have separate storage.
    """

    normalized: torch.Tensor
    projected_down: torch.Tensor
    bottleneck: torch.Tensor
    gate_workspace: torch.Tensor
    injection_logits: torch.Tensor
    block_input: torch.Tensor
    down_and_injection: torch.Tensor
    gate_logits: torch.Tensor | None = None

    @classmethod
    def allocate(cls, tokens: int, device: torch.device, *, projected=None,
                 block_input=None, lowrank: int = 320) -> HyperconnectionScratch:
        if tokens <= 0:
            raise ValueError("hyperconnection token capacity must be positive")
        if lowrank not in (80, 160, 320):
            raise ValueError("Qwen hyperconnection lowrank must be 320, 160 or 80")
        def zeros(width):
            return torch.zeros((tokens, width), device=device, dtype=torch.bfloat16)
        normalized = zeros(10240)
        projected = zeros((lowrank + 4 + 15) // 16 * 16) if projected is None else projected
        bottleneck, gate_workspace = zeros(lowrank), zeros(10240)
        block_input = zeros(2560) if block_input is None else block_input
        return cls(normalized, projected[:, :lowrank], bottleneck, gate_workspace,
                   projected[:, lowrank:lowrank + 4], block_input, projected,
                   zeros(10240) if lowrank < 320 else None)

    def rows(self, tokens: int) -> HyperconnectionScratch:
        if not 0 < tokens <= self.normalized.shape[0]:
            raise ValueError("hyperconnection rows exceed scratch capacity")
        return HyperconnectionScratch(*(None if (value := getattr(self, field)) is None else value[:tokens]
                                       for field in self.__dataclass_fields__))

    def priming_arguments(self, source: torch.Tensor, norm_gain: torch.Tensor):
        """Borrow a zero-initialized source kept unchanged until preparation ends."""
        if (source.shape != self.normalized.shape or source.stride() != self.normalized.stride()
                or source.dtype != torch.bfloat16 or source.device != self.normalized.device
                or not source.is_contiguous()):
            raise ValueError("hyperconnection priming source must match normalized shape, stride, dtype and device")
        start, end = source.data_ptr(), source.data_ptr() + source.nbytes
        def overlaps(tensor):
            if tensor is None:
                return False
            extent = (1 + sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride()))) * tensor.element_size()
            return tensor.numel() > 0 and start < tensor.data_ptr() + extent and tensor.data_ptr() < end
        if any(overlaps(getattr(self, field)) for field in self.__dataclass_fields__):
            raise ValueError("hyperconnection priming source requires storage separate from scratch outputs")
        return {
            "grouped_rmsnorm": (source, norm_gain, self.normalized),
            "scaled_silu": (self.projected_down, self.bottleneck),
            "combine": (source, self.block_input, self.injection_logits, self.normalized),
        }


class PreparedHyperconnection:
    """Use one shared scratch region during serialized decoder execution.

    ``mix`` returns the next block's input. Its injection logits remain live
    until ``combine``; another mixer must not overwrite the scratch in between.
    The final model mixer has no residual injection projection.
    """

    def __init__(
        self,
        module: torch.nn.Module,
        scratch: HyperconnectionScratch,
        *,
        priming_state: torch.Tensor,
        session: PreparationSession,
        name: str,
        runtime=None,
        coordinator=None,
    ) -> None:
        if module.hc_count != 4 or module.hidden_size != 2560:
            raise ValueError("Qwen hyperconnection requires four streams of width 2560")
        self.tokens = scratch.normalized.shape[0]
        self.eps = float(module.hc_norm.eps)
        breeze = getattr(session, "breeze", None)
        self._breeze = breeze is not None
        if self._breeze:
            from breeze import mix
            from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
            from ignition.preparation.breeze import BreezeBuffers, breeze_op_key
            from ignition.preparation.persistent import persistent_copy
            from ignition.preparation.tensor_metadata import record_numeric_tensor

            self.streams = int(module.hc_count)
            self.hidden_size = int(module.hidden_size)
            self.hc_norm_weight = module.hc_norm.weight.detach()
            self.has_injection = module.block_inject_weight is not None
            down = module.input_mix_weight_down.weight.detach()
            up = module.input_mix_weight_up.weight.detach()
            inject = None if not self.has_injection else module.block_inject_weight.weight.detach()
            for tensor in (self.hc_norm_weight, down, up, inject):
                if tensor is not None:
                    record_numeric_tensor(tensor)
            mix_key = ("mix", down.data_ptr(), up.data_ptr(), 0 if inject is None else inject.data_ptr())
            preprepared = getattr(module, "breeze_mix", None)
            if preprepared is not None:
                if self.tokens > preprepared.max_rows:
                    raise ValueError(
                        f"hyperconnection tokens {self.tokens} exceed loader-prepared Breeze max_rows "
                        f"{preprepared.max_rows}"
                    )
                self._mix = preprepared
            else:
                keep = (down, up) if inject is None else (down, up, inject)
                self._mix = breeze.get_or_prepare_rows(
                    mix_key,
                    self.tokens,
                    lambda max_rows: mix.prepare(
                        down, persistent_copy(up), inject, streams=self.streams, max_rows=max_rows, in_place=True
                    ),
                    keep=keep,
                )
            record_numeric_tensor(self._mix.up)
            self._mix_key = breeze_op_key(self._mix)
            declare(session, (mix.tune_entry(self._mix, (self.tokens,)),))
            self._mix_buffers = BreezeBuffers(
                breeze,
                session,
                lambda m=self._mix: ((sz := mix.sizes(m)).workspace, sz.state),
            )
            self._plain_norm = PreparedRMSNorm(
                scratch.normalized, self.hc_norm_weight, scratch.normalized,
                eps=self.eps, session=session, name=f"{name}.norm",
                zero_centered=True, group=self.hidden_size, rows=self.tokens * self.streams,
            )
            self._combine_norm = None
            return
        self.scratch = scratch
        self.norm_gain = normalization_gain(module)
        device = scratch.normalized.device
        if self.norm_gain.device != device or device.type != "cuda":
            raise ValueError("hyperconnection weights and scratch must share a CUDA device")
        if tuple(self.norm_gain.shape) != (10240,):
            raise ValueError("hyperconnection norm weight must have 10240 elements")
        self.lowrank = module.input_mix_weight_down.weight.shape[0]
        if scratch.bottleneck.shape[1] != self.lowrank:
            raise ValueError("hyperconnection weights and scratch have different lowrank widths")
        sharded = self.lowrank < 320
        if sharded and (runtime is None or self.lowrank * runtime.world_size != 320):
            raise ValueError("sharded hyperconnections require a matching TP collective")
        if sharded != (scratch.gate_logits is not None):
            raise ValueError("sharded hyperconnections require separate reduced-logit storage")
        caps = hc.Caps(device=device, max_tokens=self.tokens, hidden_size=2560, streams=4, lowrank=self.lowrank)
        self.plans = {}
        self.bindings = {}
        priming_arguments = scratch.priming_arguments(priming_state, self.norm_gain)
        invocations = {
            "grouped_rmsnorm": {"eps": self.eps, "zero_centered": False, "weight_dtype": "float32"},
            "scaled_silu": {},
        }
        if module.block_inject_weight is not None:
            invocations["combine"] = {"output_mode": "provided"}
        for operation, options in invocations.items():
            plan = hc.plan(caps, invocation=FrozenMapping({"operation": operation, **options}))
            arguments = priming_arguments[operation]
            kwargs = {"eps": self.eps} if operation == "grouped_rmsnorm" else {}
            declare(session, (plan.request(
                name=f"{name}.{operation}",
                prepare_call=lambda state, args=arguments, kw=kwargs: PreparedCall(run=lambda: state.launch(*args, **kw)),
                benchmark_call=partial(hc_fixtures.benchmark_call, operation=operation,
                                       arguments=arguments, kwargs=kwargs),
            ),))
            self.plans[operation] = plan
            if operation == "combine":
                continue

            def finalize(op=operation, selected_plan=plan):
                self.bindings[op] = hc.bind(selected_plan, tokens=self.tokens,
                    normalized=scratch.normalized, bottleneck=scratch.bottleneck, block_input=scratch.block_input)

            register_finalizer(session, finalize)

        self.injection = None if module.block_inject_weight is None else scratch.injection_logits
        down_output = scratch.projected_down if self.injection is None else scratch.down_and_injection
        self.down = UnquantizedProjection(scratch.normalized, packed_down_projection(module),
            down_output, session=session, name=f"{name}.down")
        if sharded:
            self.gate = PreparedShardedHyperconnectionGate(scratch.bottleneck, module.input_mix_weight_up.weight,
                scratch.normalized, scratch.block_input, scratch.gate_workspace, scratch.gate_logits,
                runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.gate")
        else:
            self.gate = PreparedHyperconnectionGate(scratch.bottleneck, module.input_mix_weight_up.weight,
                scratch.normalized, scratch.block_input, scratch.gate_workspace,
                session=session, name=f"{name}.gate")

    def prepare_combine_norm(self, following: PreparedHyperconnection, *,
                             priming_state: torch.Tensor, session: PreparationSession,
                             name: str) -> None:
        if self._breeze:
            from hyperflare_recipes.components.rms_norm import PreparedRMSNorm

            if not self.has_injection:
                raise ValueError("the final hyperconnection mixer has no residual injection")
            self._combine_norm = PreparedRMSNorm(
                priming_state, following.hc_norm_weight, priming_state,
                eps=following.eps, session=session, name=name,
                zero_centered=True, group=self.hidden_size, form_name="gated", rows=self.tokens * self.streams,
            )
            return
        if self.injection is None:
            raise ValueError("the final hyperconnection mixer has no residual injection")
        self.following = following
        caps = hc.Caps(device=self.scratch.normalized.device, max_tokens=self.tokens,
                       hidden_size=2560, streams=4, lowrank=self.lowrank)
        plan = hc.plan(caps, invocation=FrozenMapping({"operation": "combine_norm",
            "eps": following.eps, "zero_centered": False, "weight_dtype": "float32",
            "output_mode": "provided"}))
        arguments = (priming_state, self.scratch.block_input, self.scratch.injection_logits,
                     following.norm_gain, self.scratch.gate_workspace,
                     following.scratch.normalized[:self.tokens])
        kwargs = {"eps": following.eps}
        declare(session, (plan.request(name=name,
            prepare_call=lambda state: PreparedCall(run=lambda: state.launch(*arguments, **kwargs)),
            benchmark_call=partial(hc_fixtures.benchmark_call, operation="combine_norm",
                                   arguments=arguments, kwargs=kwargs)),))
        self.plans["combine_norm"] = plan

    def functional(self, *, session):
        if self._breeze:
            self._plain_norm.functional(session=session)
            if self._combine_norm is not None:
                self._combine_norm.functional(session=session)
            return self
        self.has_injection = self.injection is not None
        self.down.functional(session=session)
        self.gate.functional(session=session)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.bindings.clear()
        self.scratch = self.injection = None

    def mix_runtime(self, residual, normalized=None):
        if self._breeze:
            if normalized is None:
                normalized = self._plain_norm(residual)
            out = torch.empty((self.tokens, self.hidden_size), dtype=torch.bfloat16, device=residual.device)
            inject_out = (
                torch.empty((self.tokens, self.streams), dtype=torch.bfloat16, device=residual.device)
                if self.has_injection
                else None
            )
            ws, st = self._mix_buffers.get()
            torch.ops.breeze.mix(normalized, self._mix_key, out, inject_out=inject_out, workspace=ws, state=st)
            return out, inject_out
        if normalized is None:
            normalized = torch.empty((self.tokens, 10240), dtype=torch.bfloat16, device=residual.device)
            torch.ops.b12x.hyperconnection_grouped_rmsnorm(
                residual, self.norm_gain, normalized, float(self.eps),
                self.plans["grouped_rmsnorm"].handle, False)
        projected = self.down(normalized)
        injection = projected[:, self.lowrank:self.lowrank + 4] if self.has_injection else None
        bottleneck = torch.empty((self.tokens, self.lowrank), dtype=torch.bfloat16, device=residual.device)
        torch.ops.b12x.hyperconnection_scaled_silu(projected[:, :self.lowrank], bottleneck,
                                                  self.plans["scaled_silu"].handle)
        return self.gate(bottleneck, normalized), injection

    def combine_runtime(self, residual, block_output, injection):
        if self._breeze:
            scale = 2.0 * torch.sigmoid(injection.float() * (1.0 / self.streams))
            combined = residual.view(self.tokens, self.streams, self.hidden_size).float()
            combined = combined + block_output.float().unsqueeze(1) * scale.unsqueeze(-1)
            return combined.to(torch.bfloat16).flatten(1)
        combined = torch.empty_like(residual)
        return hc.run_combine(residual, block_output, injection, plan=self.plans["combine"], out=combined)

    def combine_norm_runtime(self, residual, block_output, injection):
        if self._breeze:
            if self._combine_norm is None:
                raise RuntimeError("prepare_combine_norm must precede combine_norm_runtime")
            return self._combine_norm(block_output, residual, scale_logits=injection)
        combined = torch.empty_like(residual)
        normalized = torch.empty_like(residual)
        return hc.run_combine_norm(residual, block_output, injection, self.following.norm_gain,
            eps=self.following.eps, zero_centered=False, plan=self.plans["combine_norm"],
            out=(combined, normalized))
