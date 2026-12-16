"""a1 stack: a2's fused zero-pad MoE-input DP gather (23cfa2c0, verbatim)
+ a1's FP8 target lm_head (a0050043, verbatim). Forward = stock forward with
the lm_head GEMM in rowwise FP8; the zero-pad rebind is module-level."""

# ---- a2 zero-pad gather ----

from typing import Optional

import torch
import triton

import sglang.srt.models.deepseek_common.moe_transport as _mt
from sglang.srt.layers import dp_attention as _dpa
from sglang.srt.runtime_context import get_parallel


def _zero_pad_gather(global_tokens, local_tokens, forward_batch) -> bool:
    n_real = forward_batch.num_token_non_padded
    mode = forward_batch.dp_padding_mode
    if (
        n_real is None
        or not isinstance(n_real, torch.Tensor)
        or mode is None
        or not mode.is_max_len()
        or get_parallel().attn_cp_size > 1
        or get_parallel().attn_tp_size != 1
        or _dpa.world_dp_gather_enabled()
        or local_tokens.dim() != 2
        or local_tokens.shape[0] == 0
    ):
        return False
    hidden = local_tokens.shape[1]
    block = min(1024, triton.next_power_of_2(hidden))
    kernel = _dpa._copy_rows_zero_pad_kernel

    def stage(dst, src):
        kernel[(src.shape[0], triton.cdiv(hidden, block))](
            src, dst, n_real, HIDDEN=hidden, BLOCK=block
        )

    _dpa._note_dp_gather_in_prefill_graph()
    return get_parallel().tp_group.aiter_all_gather_staged(
        global_tokens, local_tokens, stage
    )


_mt.dp_gather_replicate_zero_pad = _zero_pad_gather


# ---- a1 FP8 lm_head ----

import torch

from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.layers.logits_processor import LogitsMetadata

_FP8 = torch.float8_e4m3fn
_FP8_MAX = 448.0
_CACHE = {}

try:
    import aiter as _aiter

    _AITER_FP8 = _aiter.dtypes.fp8
    _HAVE_AITER_QUANT = _AITER_FP8 == _FP8
except Exception:  # pragma: no cover
    _aiter = None
    _HAVE_AITER_QUANT = False


def _quant_rows(x):
    amax = x.abs().amax(dim=-1, keepdim=True).to(torch.float32).clamp_(min=1e-6)
    scale = amax / _FP8_MAX
    q = (x.to(torch.float32) / scale).clamp_(-_FP8_MAX, _FP8_MAX).to(_FP8)
    return q, scale


def _weight_fp8(weight):
    key = (weight.data_ptr(), tuple(weight.shape))
    hit = _CACHE.get(key)
    if hit is None:
        with torch.no_grad():
            w_q, w_s = _quant_rows(weight)  # [N,K] fp8, [N,1] fp32
        hit = (w_q, w_s.reshape(1, -1).contiguous())
        _CACHE.clear()
        _CACHE[key] = hit
    return hit


class _Fp8LmHeadMethod:
    """Duck-typed quant method; LogitsProcessor calls apply(lm_head, h, bias)."""

    def apply(self, layer, hidden, bias=None):
        weight = layer.weight
        if hidden.shape[0] == 0 or hidden.dim() != 2:
            out = torch.matmul(hidden.to(weight.dtype), weight.T)
        else:
            w_q, w_s = _weight_fp8(weight)
            h = hidden if hidden.dtype == torch.bfloat16 else hidden.to(torch.bfloat16)
            h = h.contiguous()
            if _HAVE_AITER_QUANT:
                h_q, h_s = _aiter.per_token_quant_hip(h, quant_dtype=_AITER_FP8)
                h_s = h_s.reshape(-1, 1).to(torch.float32)
            else:
                h_q, h_s = _quant_rows(h)
            out = torch._scaled_mm(
                h_q,
                w_q.t(),
                scale_a=h_s,
                scale_b=w_s,
                out_dtype=weight.dtype,
            )
        if bias is not None:
            out = out + bias
        return out


_METHOD = _Fp8LmHeadMethod()


class _Fp8LmHeadProxy:
    """Delegates every attribute to the real lm_head but its quant_method."""

    def __init__(self, inner):
        object.__setattr__(self, "_inner", inner)

    @property
    def quant_method(self):
        return _METHOD

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_inner"), name)

    def __call__(self, *a, **k):
        return object.__getattribute__(self, "_inner")(*a, **k)


_PROXIES = {}


def _proxy(lm_head):
    p = _PROXIES.get(id(lm_head))
    if p is None or object.__getattribute__(p, "_inner") is not lm_head:
        p = _Fp8LmHeadProxy(lm_head)
        _PROXIES.clear()
        _PROXIES[id(lm_head)] = p
    return p


def _postprocess_output(self, hidden_states, input_ids, forward_batch):
    aux_hidden_states = None
    if self.capture_aux_hidden_states:
        hidden_states, aux_hidden_states = hidden_states
    hidden_states, pre_hc_head = hidden_states

    logits_metadata = forward_batch
    tail = self._get_dspark_prefill_tail(forward_batch)
    token_indices = None
    if tail is not None:
        token_indices = tail.global_token_indices
        input_ids = (
            input_ids[token_indices]
            if token_indices is not None
            else tail.rows(input_ids)
        )
        if token_indices is None:
            token_indices = tail.token_indices
        if tail.real_rows_count is not None:
            n = tail.real_rows_count
            input_ids = input_ids[:n]
            hidden_states = hidden_states[:n]
            pre_hc_head = pre_hc_head[:n]
            token_indices = token_indices[:n]
            if aux_hidden_states is not None:
                aux_hidden_states = aux_hidden_states[:n]
        logits_metadata = LogitsMetadata.from_forward_batch(forward_batch)
        logits_metadata.extend_seq_lens = tail.extend_seq_lens
        logits_metadata.extend_seq_lens_cpu = tail.extend_seq_lens_cpu
        logits_metadata.extend_logprob_start_lens_cpu = (
            [
                min(start, t)
                for start, t in zip(
                    forward_batch.extend_logprob_start_lens_cpu,
                    tail.extend_seq_lens_cpu,
                )
            ]
            if forward_batch.return_logprob
            else tail.extend_seq_lens_cpu
        )

    lm_head = self.lm_head
    if getattr(lm_head, "quant_method", None) is None or type(
        lm_head.quant_method
    ).__name__ in ("UnquantizedEmbeddingMethod", "UnquantizedLinearMethod"):
        w = getattr(lm_head, "weight", None)
        if (
            w is not None
            and w.dtype == torch.bfloat16
            and w.dim() == 2
            and w.shape[-1] % 16 == 0
            and w.shape[0] % 16 == 0
        ):
            lm_head = _proxy(lm_head)

    output = self.logits_processor(
        input_ids,
        hidden_states,
        lm_head,
        logits_metadata,
        aux_hidden_states,
        hidden_states_before_norm=(
            None if aux_hidden_states is not None else pre_hc_head
        ),
    )
    if tail is not None:
        output.hidden_states_token_indices = token_indices
    return output


def forward(
    self,
    input_ids,
    positions,
    forward_batch,
    input_embeds=None,
    pp_proxy_tensors=None,
):
    input_ids, input_embeds = self.prepare_language_model_inputs(
        input_ids, forward_batch, input_embeds
    )
    with get_attn_tp_context().maybe_input_scattered(forward_batch):
        hidden_states = self.model.forward(
            input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
        )
    if not self.pp_group.is_last_rank:
        return hidden_states
    return _postprocess_output(self, hidden_states, input_ids, forward_batch)


# ---- a3: MoE output written straight into the aiter registered pool, so the
# equal-chunk DP reduce-scatter reads it in place (no per-layer copy-in) ----

import contextlib as _ctxlib

from sglang.srt.distributed import parallel_state as _ps
from sglang.srt.layers import zero_copy_context as _zcc
from sglang.srt.models import deepseek_v2 as _dv2

_ZC = {"on": False}


def _pool_tensor(group):
    ca = getattr(group, "ca_comm", None)
    if ca is None or getattr(ca, "disabled", True):
        return None
    try:
        return ca._pool["input"].tensor
    except (AttributeError, KeyError, RuntimeError, TypeError):
        return None


def _moe_out_ctx(hidden_states, forward_batch):
    if not _ZC["on"] or forward_batch is None:
        return _ctxlib.nullcontext()
    mode = forward_batch.dp_padding_mode
    par = get_parallel()
    if (
        mode is None
        or not mode.is_max_len()
        or hidden_states.dim() != 2
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.shape[0] == 0
        or par.attn_tp_size != 1
        or par.attn_cp_size > 1
        or par.tp_size != par.attn_dp_size
        or par.tp_size < 2
        or hidden_states.shape[0] % par.tp_size
        or _dpa.world_dp_gather_enabled()
    ):
        return _ctxlib.nullcontext()
    pool = _pool_tensor(par.tp_group)
    if pool is None:
        return _ctxlib.nullcontext()
    nbytes = hidden_states.numel() * hidden_states.element_size()
    if nbytes > pool.numel():
        return _ctxlib.nullcontext()
    out = pool[:nbytes].view(torch.bfloat16).view(hidden_states.shape)
    return _zcc.set_moe_output(out)


_ORIG_MOE_FORWARD = _dv2.DeepseekV2MoE.forward


def _moe_forward(self, hidden_states, forward_batch=None, *args, **kwargs):
    with _moe_out_ctx(hidden_states, forward_batch):
        return _ORIG_MOE_FORWARD(self, hidden_states, forward_batch, *args, **kwargs)


_dv2.DeepseekV2MoE.forward = _moe_forward

_ORIG_RS = _ps.GroupCoordinator._maybe_aiter_reduce_scatter


def _maybe_aiter_reduce_scatter(self, output, input):
    if _ZC["on"]:
        pool = _pool_tensor(self)
        if (
            pool is not None
            and input.data_ptr() == pool.data_ptr()
            and input.is_contiguous()
            and output.is_contiguous()
            and input.dtype == torch.bfloat16
            and input.shape[0] == output.shape[0] * self.world_size
            and _ps.envs.SGLANG_DP_USE_REDUCE_SCATTER.get()
            and self._has_aiter_custom_reduce_scatter()
            and self.ca_comm.should_custom_ar(input)
        ):
            ca = self.ca_comm
            if (
                getattr(ca, "_IS_CAPTURING", False)
                and not torch.cuda.is_current_stream_capturing()
                and not _ps.is_in_tc_piecewise_cuda_graph()
            ):
                output.zero_()
                return True
            # The pool is the communicator's registered input buffer: peers read it
            # in place, with no copy-in.
            ca.reduce_scatter(input, output, registered=True)
            return True
    return _ORIG_RS(self, output, input)


_ps.GroupCoordinator._maybe_aiter_reduce_scatter = _maybe_aiter_reduce_scatter

_A1_FORWARD = forward


def forward(
    self,
    input_ids,
    positions,
    forward_batch,
    input_embeds=None,
    pp_proxy_tensors=None,
):
    prev = _ZC["on"]
    _ZC["on"] = True
    try:
        return _A1_FORWARD(
            self, input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
        )
    finally:
        _ZC["on"] = prev


# ---- a2 dense MXFP8 GEMM retune ----
# The aiter route's small-M dense linears (gemm_a8w8_blockscale on group32 operands)
# run aiter's Triton _gemm_afp8wfp8 with its default config. At the first eager call
# per (M, N, K) outside graph capture (the warmups before a capture), time a few tile /
# split-K configs against aiter's own pick and keep the fastest; capture then records it.

import sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 as _mxa

_ORIG_GEMM = getattr(_mxa, "_a2_orig_gemm", None) or _mxa.gemm_a8w8_blockscale
_mxa._a2_orig_gemm = _ORIG_GEMM
_TUNE_MAX_M = 512
_PICK = {}  # (M, N, K) -> config dict, or None for aiter's own call
_FAILED = set()

import collections as _coll
import json as _json
import os as _os
import traceback as _tb

_DIAG = {"calls": _coll.Counter(), "tuned": {}, "errors": {}}


def _diag_dump():
    try:
        root = _os.environ.get("NEXUS_COMPILER_ENGINE_CONTROL_DIR")
        if not root:
            return
        path = _os.path.join(root, f"a2_gemmtune_{_os.getpid()}.json")
        with open(path, "w") as f:
            _json.dump(
                {
                    "calls": dict(_DIAG["calls"]),
                    "tuned": _DIAG["tuned"],
                    "errors": _DIAG["errors"],
                    "g32": _g32 is not None,
                },
                f,
                default=str,
            )
    except Exception:
        pass

try:
    from aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale_group32 import (
        gemm_a8w8_blockscale_group32 as _g32,
    )
    from aiter.ops.triton._triton_kernels.gemm.basic.gemm_afp8wfp8 import (
        _get_config as _aiter_get_config,
    )
except Exception as _e:  # pragma: no cover
    _g32 = None
    _G32_ERR = repr(_e)


def _candidates(M, N, K, base):
    out = []
    seen = set()

    def add(bm, bn, bk, splits, warps=4, stages=2, nonk=16, cache=None, waves=0):
        if K % bk or splits < 1 or K // splits < bk:
            return
        key = (bm, bn, bk, splits, warps, stages, nonk, cache, waves)
        if key in seen:
            return
        seen.add(key)
        c = dict(base)
        c.pop("packed", None)
        c.update(
            BLOCK_SIZE_M=bm,
            BLOCK_SIZE_N=bn,
            BLOCK_SIZE_K=bk,
            GROUP_SIZE_M=1,
            NUM_KSPLIT=splits,
            N_FIRST=0,
            FUSED_SPLITK=True,
            num_warps=warps,
            num_stages=stages,
            waves_per_eu=waves,
            matrix_instr_nonkdim=nonk,
            cache_modifier=cache,
        )
        c.setdefault("REDUCE_BLOCK_SIZE_M", 16)
        c.setdefault("REDUCE_BLOCK_SIZE_N", 128)
        out.append(c)

    bm = 16 if M <= 16 else (32 if M <= 32 else 64)
    for bn in (64, 128):
        tiles = -(-M // bm) * -(-N // bn)
        want = max(1, min(8, -(-256 // tiles)))
        for bk in (256, 512):
            steps = K // bk
            for s in sorted({1, want}):
                s = min(s, steps)
                add(bm, bn, bk, s, warps=4 if bn == 64 else 8)
                add(bm, bn, bk, s, warps=4 if bn == 64 else 8, cache=".cg")
    return out


_FLUSH = []


def _graph_ms(body, reps=4, replays=5):
    """Device time of `reps` x body() replayed from a CUDA graph."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        body()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode="thread_local"):
        for _ in range(reps):
            body()
    g.replay()
    torch.cuda.synchronize()
    best = None
    for _ in range(replays):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        g.replay()
        end.record()
        end.synchronize()
        t = start.elapsed_time(end)
        best = t if best is None else min(best, t)
    del g
    return best / reps


def _time(fn):
    """In-graph device time per call with the MALL flushed before each call, as in
    serving where every layer's weights stream from HBM."""
    if not _FLUSH:
        _FLUSH.append(torch.empty(320 << 20, dtype=torch.uint8, device="cuda"))
    buf = _FLUSH[0]
    if len(_FLUSH) == 1:
        _FLUSH.append(_graph_ms(buf.zero_))
    return _graph_ms(lambda: (buf.zero_(), fn())) - _FLUSH[1]


_SHUF = {}  # WQ.data_ptr() -> (16,16)-preshuffled copy
try:
    import importlib.util as _ilu

    _HAS_PRESHUF = _ilu.find_spec("aiter.ops.flydsl.batched_gemm_a8w8") is not None
    from aiter.ops.shuffle import shuffle_weight as _shuffle_weight
except Exception as _e:  # pragma: no cover
    _HAS_PRESHUF = False
    _DIAG["errors"]["import"] = [repr(_e)]


def _shuffled(wq):
    key = (wq.data_ptr(), tuple(wq.shape))
    hit = _SHUF.get(key)
    if hit is None:
        hit = _shuffle_weight(wq.contiguous(), (16, 16))
        _SHUF[key] = hit
    return hit


_SHAPE_WIN = {}  # (N, K) -> bool: preshuffled beat the default in-graph by >5%
_WPICK = {}  # (WQ.data_ptr(), shape) -> preshuffled copy, or None for the default; decided once


def _shape_wins(xq, wq, wsh, xs, ws, dtype):
    N, K = wq.shape
    hit = _SHAPE_WIN.get((N, K))
    if hit is not None:
        return hit
    base_t = _time(lambda: _ORIG_GEMM(xq, wq, xs, ws, dtype=dtype))
    t = _time(lambda: _ORIG_GEMM(xq, wsh, xs, ws, dtype=dtype, isBpreshuffled=True))
    win = t < 0.95 * base_t
    _SHAPE_WIN[(N, K)] = win
    _DIAG["tuned"][str((xq.shape[0], N, K))] = ["base", round(base_t * 1000, 2), "shuf", round(t * 1000, 2), "win", win]
    _diag_dump()
    return win


def _decide(xq, wq, xs, ws, dtype):
    """Once per weight, at its first eager call: a permanent preshuffled copy when its
    output is bit-identical to the default and its shape wins in-graph; else None."""
    wkey = (wq.data_ptr(), tuple(wq.shape))
    choice = None
    try:
        if _HAS_PRESHUF and ws.shape[0] == -(-wq.shape[0] // 32):
            wsh = _shuffle_weight(wq.contiguous(), (16, 16))
            ref = _ORIG_GEMM(xq, wq, xs, ws, dtype=dtype)
            got = _ORIG_GEMM(xq, wsh, xs, ws, dtype=dtype, isBpreshuffled=True)
            if torch.equal(got, ref) and _shape_wins(xq, wq, wsh, xs, ws, dtype):
                choice = wsh  # kept for the process lifetime: captured graphs may read it
            else:
                _DIAG["errors"].setdefault("not_identical_or_slower", []).append(str(wkey[1]))
                del wsh
    except Exception as e:
        _DIAG["errors"].setdefault(str(wkey[1]), []).append(_tb.format_exc()[-1200:])
        choice = None
    _WPICK[wkey] = choice
    _DIAG["calls"]["weights_shuf" if choice is not None else "weights_default"] += 1
    return choice


def _gemm(XQ, WQ, x_scale, w_scale, dtype=torch.bfloat16, isBpreshuffled=False, **k):
    if (
        isBpreshuffled
        or k
        or dtype != torch.bfloat16
        or XQ.dim() != 2
        or WQ.dim() != 2
        or XQ.shape[0] == 0
    ):
        return _ORIG_GEMM(XQ, WQ, x_scale, w_scale, dtype=dtype, isBpreshuffled=isBpreshuffled, **k)
    wkey = (WQ.data_ptr(), tuple(WQ.shape))
    if wkey in _WPICK:
        wsh = _WPICK[wkey]
    elif torch.cuda.is_current_stream_capturing():
        wsh = None  # undecided weights stay on the default inside a capture
    else:
        wsh = _decide(XQ, WQ, x_scale, w_scale, dtype)
    if wsh is None:
        return _ORIG_GEMM(XQ, WQ, x_scale, w_scale, dtype=dtype)
    return _ORIG_GEMM(XQ, wsh, x_scale, w_scale, dtype=dtype, isBpreshuffled=True)


_mxa.gemm_a8w8_blockscale = _gemm


# ---- a3: mHC sublayer-boundary partial kernel, launch tuned per row bucket ----
# hc_boundary_fused_deferred calls the module global _hc_boundary_partials; for the
# Triton (non-prefill) regime we pick BLOCK_M / BLOCK_K / warps / stages per row
# bucket by in-graph, cache-flushed timing at the first eager call outside capture.
# residual_out and y must be bitwise the default's; the mixing partials, reduced over
# slices, must match to fp32 rounding (a different BLOCK_K changes the slice count,
# which HcCoefficients reads from part_sq.shape[0]).

import sglang.kernels.ops.layernorm.mhc_boundary_hip as _mbh

_ORIG_PARTIALS = getattr(_mbh, "_a3_orig_partials", None) or _mbh._hc_boundary_partials
_mbh._a3_orig_partials = _ORIG_PARTIALS
_HC_PICK = {}  # (bucket, has_post, has_combine) -> launch dict or None (default)
_HC_MAX_M = 1023
_HC_DIAG = {"picked": {}, "errors": []}


def _hc_bucket(m):
    for b in (8, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 256, 320, 384, 512, 768):
        if m <= b:
            return b
    return 1024


def _hc_configs():
    out = []
    for bm in (16, 32, 64):
        for bk in (64, 128):
            for warps in (2, 4, 8):
                for stages in (1, 2):
                    if (bm == 64 and warps == 2) or (bm == 16 and warps == 8):
                        continue
                    c = dict(BLOCK_M=bm, BLOCK_K=bk, num_warps=warps, num_stages=stages,
                             enable_fp_fusion=False)
                    if bm >= 32:
                        c.update(kpack=2, matrix_instr_nonkdim=16)
                    out.append(c)
    return out


def _hc_launch(x, residual, post_in, comb_in, pre_prev, hc_fn, residual_out, y, cfg):
    m, _, h = residual.shape
    mix = hc_fn.shape[0]
    bk = cfg["BLOCK_K"]
    num_slices = h // bk
    dev = residual.device
    part_mix = torch.empty((num_slices, m, mix), dtype=torch.float32, device=dev)
    part_sq = torch.empty((num_slices, m), dtype=torch.float32, device=dev)
    has_post = x is not None
    has_combine = pre_prev is not None
    placeholder = part_sq
    launch = {k: v for k, v in cfg.items() if k != "BLOCK_K"}
    grid = (triton.cdiv(m, cfg["BLOCK_M"]), num_slices)
    _mbh._hc_boundary_partial_kernel[grid](
        x if has_post else residual,
        residual,
        post_in if has_post else placeholder,
        comb_in if has_post else placeholder,
        pre_prev if has_combine else placeholder,
        hc_fn,
        residual_out if has_post else placeholder,
        y if has_combine else placeholder,
        part_mix,
        part_sq,
        m,
        h,
        x.stride(0) if has_post else residual.stride(0),
        residual.stride(0),
        hc_fn.stride(0),
        HC=4,
        MIX=mix,
        MIX_PAD=max(16, triton.next_power_of_2(mix)),
        BLOCK_K=bk,
        DOT_PRECISION=_mbh._HC_MIX_DOT_PRECISION,
        HAS_POST=has_post,
        HAS_COMBINE=has_combine,
        **launch,
    )
    return part_mix, part_sq


def _hc_tune(key, x, residual, post_in, comb_in, pre_prev, hc_fn, residual_out, y, hc_mult):
    m = residual.shape[0]
    ro_ref = torch.empty_like(residual_out) if residual_out is not None else None
    y_ref = torch.empty_like(y) if y is not None else None
    pm_ref, ps_ref = _ORIG_PARTIALS(x, residual, post_in, comb_in, pre_prev, hc_fn,
                                    ro_ref, y_ref, hc_mult=hc_mult, prefill=False)
    mix_ref = pm_ref.double().sum(0)
    sq_ref = ps_ref.double().sum(0)
    base_t = _time(lambda: _ORIG_PARTIALS(x, residual, post_in, comb_in, pre_prev, hc_fn,
                                          ro_ref, y_ref, hc_mult=hc_mult, prefill=False))
    best, best_t = None, base_t * 0.95
    for cfg in _hc_configs():
        try:
            ro = torch.empty_like(residual_out) if residual_out is not None else None
            yy = torch.empty_like(y) if y is not None else None
            pm, ps = _hc_launch(x, residual, post_in, comb_in, pre_prev, hc_fn, ro, yy, cfg)
            if ro is not None and not torch.equal(ro, ro_ref):
                continue
            if yy is not None and not torch.equal(yy, y_ref):
                continue
            if not torch.allclose(pm.double().sum(0), mix_ref, rtol=1e-5, atol=1e-4):
                continue
            if not torch.allclose(ps.double().sum(0), sq_ref, rtol=1e-5, atol=1e-4):
                continue
            t = _time(lambda: _hc_launch(x, residual, post_in, comb_in, pre_prev, hc_fn,
                                         ro, yy, cfg))
            if t < best_t:
                best, best_t = cfg, t
        except Exception as e:  # a config that fails to compile is skipped
            if len(_HC_DIAG["errors"]) < 8:
                _HC_DIAG["errors"].append(repr(e)[:300])
    _HC_DIAG["picked"][str((m,) + key[1:])] = [round(base_t * 1000, 2),
                                               round(best_t * 1000, 2), str(best)]
    try:
        root = _os.environ.get("NEXUS_COMPILER_ENGINE_CONTROL_DIR")
        if root:
            with open(_os.path.join(root, f"a3_hctune_{_os.getpid()}.json"), "w") as f:
                _json.dump(_HC_DIAG, f, default=str)
    except Exception:
        pass
    return best


def _hc_boundary_partials(x, residual, post_in, comb_in, pre_prev, hc_fn, residual_out, y,
                          *, hc_mult, prefill=None):
    m = residual.shape[0]
    if (
        prefill is not None
        or m == 0
        or m > _HC_MAX_M
        or hc_mult != 4
        or _mbh._hc_boundary_use_prefill(m, x is not None, pre_prev is not None, x)
    ):
        return _ORIG_PARTIALS(x, residual, post_in, comb_in, pre_prev, hc_fn, residual_out,
                              y, hc_mult=hc_mult, prefill=prefill)
    key = (_hc_bucket(m), x is not None, pre_prev is not None)
    if key in _HC_PICK:
        cfg = _HC_PICK[key]
    elif torch.cuda.is_current_stream_capturing():
        cfg = None
    else:
        try:
            cfg = _hc_tune(key, x, residual, post_in, comb_in, pre_prev, hc_fn,
                           residual_out, y, hc_mult)
        except Exception as e:
            _HC_DIAG["errors"].append(repr(e)[:300])
            cfg = None
        _HC_PICK[key] = cfg
    if cfg is None:
        return _ORIG_PARTIALS(x, residual, post_in, comb_in, pre_prev, hc_fn, residual_out,
                              y, hc_mult=hc_mult, prefill=prefill)
    return _hc_launch(x, residual, post_in, comb_in, pre_prev, hc_fn, residual_out, y, cfg)


_mbh._hc_boundary_partials = _hc_boundary_partials
