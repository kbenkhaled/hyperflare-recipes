# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared variable-length attention with explicit compiler-visible storage."""

from functools import partial

import torch
from b12x.attention import varlen
from b12x.preparation import PreparedCall

from hyperflare_recipes.fixtures import varlen_attention as fixtures
from ignition.preparation.scratch import planned_scratch, prime_owners
from ignition.preparation.tuning import declare, register_finalizer


class PreparedVarlenAttention:
    def __init__(self, q, k, v, cu, out, *, session, workspace, name, window=None, sink=None, max_seqlen=None,
                 math_mode="flash", sequences=1, max_rows=None):
        breeze = getattr(session, "breeze", None)
        if breeze is not None:
            if math_mode != "flash":
                raise ValueError(f"Breeze varlen attention requires math_mode='flash' (got {math_mode!r})")
            if window is not None or sink is not None:
                raise ValueError("Breeze varlen attention does not support sliding windows or attention sinks")
            from breeze import attention
            from ignition.preparation.breeze import breeze_op_key

            self._breeze = True
            self.q, self.k, self.v, self.cu, self.out = q, k, v, cu, out
            if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
                raise ValueError("Breeze varlen attention requires 3D [tokens, heads, head_dim] Q/K/V tensors")
            self.tokens = int(q.shape[0])
            self.q_heads = int(q.shape[1])
            self.head_dim = int(q.shape[2])
            if (int(k.shape[1]) != self.q_heads or int(v.shape[1]) != self.q_heads
                    or int(k.shape[2]) != self.head_dim or int(v.shape[2]) != self.head_dim):
                raise ValueError("Breeze varlen attention requires equal Q/K/V head counts and head dimensions")
            self.padded_dim = ((self.head_dim + 15) // 16) * 16
            self.scale = float(self.head_dim ** -0.5)
            self.scratch = None
            target_rows = self.tokens if max_rows is None else max(self.tokens, int(max_rows))
            cache_key = ("attention.varlen", self.q_heads, self.padded_dim, q.dtype, self.scale)
            self._breeze_prepared = breeze.get_or_prepare_rows(
                cache_key,
                target_rows,
                lambda prepared_rows: attention.prepare_varlen(
                    q_heads=self.q_heads,
                    kv_heads=self.q_heads,
                    head_dim=self.padded_dim,
                    dtype=q.dtype,
                    max_rows=prepared_rows,
                    sequences=sequences,
                    scale=self.scale,
                    device=q.device,
                ),
            )
            self._breeze_key = breeze_op_key(self._breeze_prepared)
            declare(session, (attention.tune_entry(self._breeze_prepared, (self.tokens,)),))
            return
        self._breeze = False
        self.q, self.k, self.v, self.cu, self.out = q, k, v, cu, out
        self.workspace = workspace
        self.sink = sink
        self.max_seqlen = q.shape[0] if max_seqlen is None else max_seqlen
        if type(self.max_seqlen) is not int or not 0 < self.max_seqlen <= q.shape[0]:
            raise ValueError("maximum attention sequence must fit the prepared query capacity")
        arithmetic = {} if math_mode == "flash" else {"math_mode": math_mode}
        self.plan = varlen.plan(q, k, v, cu, max_seqlen_q=self.max_seqlen, max_seqlen_k=self.max_seqlen,
                               causal=False, window_size=window, attention_sink_bias=sink, **arithmetic)
        arguments = {
            "out": out,
            "q": q,
            "k": k,
            "v": v,
            "cu_seqlens_q": cu,
            "max_seqlen_q": self.max_seqlen,
            "max_seqlen_k": self.max_seqlen,
            "softmax_scale": q.shape[-1] ** -0.5,
            "causal": False,
            "attention_sink_bias": sink,
        }

        def prepare(state):
            scratch = planned_scratch(state.scratch_plan.scratch_specs(), workspace)
            binding = state.bind(scratch=scratch, **{**arguments, "cu_seqlens_q": torch.zeros_like(cu)})
            return PreparedCall(
                run=lambda: state.run(binding), owners=prime_owners(workspace, scratch, binding)
            )

        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=prepare,
                    benchmark_call=partial(fixtures.benchmark_call, arguments=arguments, workspace=workspace,
                        inputs=fixtures.input_factory(arguments, storage=getattr(session, "benchmark_storage", None),
                                                      session=session)),
                ),
            ),
        )
        register_finalizer(session, self.rebind, workspace=workspace)

    def rebind(self):
        self.scratch = planned_scratch(self.plan.scratch_specs(), self.workspace)

    def functional(self, *, session):
        if self._breeze:
            self.q = self.k = self.v = self.cu = self.out = None
            return self
        self.output_layout = (tuple(self.out.shape), tuple(self.out.stride()), self.out.dtype)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs())
        self.q = self.k = self.v = self.cu = self.out = self.workspace = self.scratch = None

    def __call__(self, q=None, k=None, v=None, cu=None):
        if self._breeze:
            q = self.q if q is None else q
            k = self.k if k is None else k
            v = self.v if v is None else v
            cu = self.cu if cu is None else cu
            if self.padded_dim == self.head_dim:
                out = torch.zeros_like(q) if self.out is None else self.out.zero_()
                torch.ops.breeze.attention_varlen(q, self._breeze_key, k, v, cu, out)
                return out
            pad = self.padded_dim - self.head_dim
            q_pad = torch.nn.functional.pad(q, (0, pad))
            k_pad = torch.nn.functional.pad(k, (0, pad))
            v_pad = torch.nn.functional.pad(v, (0, pad))
            out_pad = torch.zeros_like(q_pad)
            torch.ops.breeze.attention_varlen(q_pad, self._breeze_key, k_pad, v_pad, cu, out_pad)
            result = out_pad[..., :self.head_dim].contiguous()
            if self.out is not None:
                self.out.copy_(result)
                return self.out
            return result
        if self.out is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=q.device).zero_()
            scratch, = (torch.empty(shape, dtype=dtype, device=q.device) for shape, dtype in self.scratch_layout)
        else:
            q, k, v, cu, output, scratch = self.q, self.k, self.v, self.cu, self.out, self.scratch
        varlen.run_out(q, k, v, cu, out=output,
            scratch=scratch, plan=self.plan, attention_sink_bias=self.sink,
            max_seqlen_q=self.max_seqlen, max_seqlen_k=self.max_seqlen)
        return output
