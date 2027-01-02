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


_ORIG_ZERO_PAD = _mt.dp_gather_replicate_zero_pad
_mt.dp_gather_replicate_zero_pad = _zero_pad_gather


# ---- a1 FP8 lm_head ----

import torch
import torch.nn.functional as _F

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
        or hidden_states.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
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
    # a1: with the routed-MXFP8 gather the MoE input is fp8 rows; its output is bf16.
    nbytes = hidden_states.numel() * 2
    if nbytes > pool.numel():
        return _ctxlib.nullcontext()
    out = pool[:nbytes].view(torch.bfloat16).view(hidden_states.shape)
    return _zcc.set_moe_output(out)


_ORIG_MOE_FORWARD = _dv2.DeepseekV2MoE.forward


def _moe_out_tensor(hidden_states, forward_batch):
    if not _ZC["on"] or forward_batch is None:
        return None
    mode = forward_batch.dp_padding_mode
    par = get_parallel()
    if (
        mode is None
        or not mode.is_max_len()
        or hidden_states.dim() != 2
        or hidden_states.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
        or hidden_states.shape[0] == 0
        or par.attn_tp_size != 1
        or par.attn_cp_size > 1
        or par.tp_size != par.attn_dp_size
        or par.tp_size < 2
        or hidden_states.shape[0] % par.tp_size
        or _dpa.world_dp_gather_enabled()
    ):
        return None
    pool = _pool_tensor(par.tp_group)
    if pool is None:
        return None
    nbytes = hidden_states.numel() * 2
    if nbytes > pool.numel():
        return None
    return pool[:nbytes].view(torch.bfloat16).view(hidden_states.shape)


def _moe_forward(self, hidden_states, forward_batch=None, *args, **kwargs):
    if _ZC["on"] and forward_batch is not None:
        out = _moe_out_tensor(hidden_states, forward_batch)
        if out is not None:
            with _zcc.set_moe_output(out):
                return _ORIG_MOE_FORWARD(
                    self, hidden_states, forward_batch, *args, **kwargs
                )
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
_WPICK_ID = {}  # id(WQ) -> (WQ, preshuffled copy or None): fast per-call lookup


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
    hit = _WPICK_ID.get(id(WQ))
    if hit is not None and hit[0] is WQ:
        wsh = hit[1]
    elif torch.cuda.is_current_stream_capturing():
        wsh = None  # undecided weights stay on the default inside a capture
    else:
        wsh = _decide(XQ, WQ, x_scale, w_scale, dtype)
        if len(_WPICK_ID) > 512:
            _WPICK_ID.clear()
        _WPICK_ID[id(WQ)] = (WQ, wsh)
    if wsh is None:
        return _ORIG_GEMM(XQ, WQ, x_scale, w_scale, dtype=dtype)
    return _ORIG_GEMM(XQ, wsh, x_scale, w_scale, dtype=dtype, isBpreshuffled=True)


_mxa.gemm_a8w8_blockscale = _gemm


# ---- a2 (#48): MXFP8 wire format for the prefill (SUM_LEN) MoE-input DP gatherv ----
# On a prefill pass one DP rank extends ~2.9K rows, and every MoE layer's gatherv
# broadcasts them in bf16 (~29 MB, ~0.48 ms on the link, ~40% of the prefill step with
# the reduce-scatterv). Send them as MXFP8 instead (fp8 e4m3 + e8m0 group-32 scales, the
# same quantization the MXFP8-activation MoE applies to its input), then dequantize into
# the bf16 global buffer: the MoE's own requant gives back the same fp8 rows. Only the
# MoE transport's gather is rebound; the logits and other gathers stay bf16. Every branch
# condition is rank-uniform, so every rank issues the same collectives.

import triton.language as _tl

from sglang.srt.layers.dp_attention import dp_slot_in as _dp_slot_in
from sglang.srt.layers.dp_attention import (
    get_dp_global_num_tokens as _get_dp_global_num_tokens,
)

_MX_GROUP = 32
_ORIG_MT_GATHER = _mt.dp_gather_replicate
try:
    from aiter import dtypes as _aiter_dtypes
    from aiter.ops.quant import dynamic_per_group_scaled_quant as _mx_quant

    _MX_OK = _aiter_dtypes.fp8 == torch.float8_e4m3fn
except Exception:  # pragma: no cover
    _MX_OK = False


@triton.jit
def _mx_dequant_kernel(
    q_ptr, s_ptr, out_ptr, H: _tl.constexpr, G: _tl.constexpr, BLOCK: _tl.constexpr
):
    row = _tl.program_id(0).to(_tl.int64)
    offs = _tl.program_id(1) * BLOCK + _tl.arange(0, BLOCK)
    m = offs < H
    qb = _tl.load(q_ptr + row * H + offs, mask=m, other=0)
    q = qb.to(_tl.float8e4nv, bitcast=True).to(_tl.float32)
    e = _tl.load(s_ptr + row * G + offs // 32, mask=m, other=127).to(_tl.int32)
    scale = _tl.exp2((e - 127).to(_tl.float32))
    _tl.store(out_ptr + row * H + offs, (q * scale).to(_tl.bfloat16), mask=m)


def _mx_gatherv_applies(global_tokens, local_tokens, forward_batch, cp_shard_counts):
    mode = forward_batch.dp_padding_mode
    if (
        not _MX_OK
        or cp_shard_counts is not None
        or mode is None
        or mode.is_max_len()
        or not _dpa.is_dp_gatherv_active()
        or get_parallel().attn_cp_size > 1
        or global_tokens.dtype != torch.bfloat16
        or local_tokens.dtype != torch.bfloat16
        or global_tokens.dim() != 2
        or global_tokens.shape[1] % _MX_GROUP
        or not global_tokens.is_contiguous()
    ):
        return None
    sizes = _get_dp_global_num_tokens()
    if not sizes or sum(sizes) != global_tokens.shape[0]:
        return None
    return [int(s) for s in sizes]


def _mx_gather(global_tokens, local_tokens, forward_batch, cp_shard_counts=None):
    sizes = _mx_gatherv_applies(
        global_tokens, local_tokens, forward_batch, cp_shard_counts
    )
    if sizes is None:
        return _ORIG_MT_GATHER(
            global_tokens, local_tokens, forward_batch, cp_shard_counts
        )
    _dpa._note_dp_gather_in_prefill_graph()
    hidden = global_tokens.shape[1]
    groups = hidden // _MX_GROUP
    slot = sizes[_dp_slot_in(sizes)]
    n = min(local_tokens.shape[0], slot)
    dev = global_tokens.device
    q = torch.empty((slot, hidden), dtype=torch.float8_e4m3fn, device=dev)
    s = torch.empty((slot, groups), dtype=torch.uint8, device=dev)
    if n > 0:
        _mx_quant(
            q[:n],
            local_tokens[:n].contiguous(),
            s[:n].view(_aiter_dtypes.fp8_e8m0),
            _MX_GROUP,
            shuffle_scale=False,
        )
    if n < slot:
        q[n:].view(torch.uint8).zero_()
        s[n:].zero_()
    g_q, g_s = get_parallel().tp_group.all_gatherv(
        [q.view(torch.uint8), s], sizes=sizes
    )
    total = global_tokens.shape[0]
    if total == 0:
        return
    block = 1024
    _mx_dequant_kernel[(total, triton.cdiv(hidden, block))](
        g_q, g_s, global_tokens, H=hidden, G=groups, BLOCK=block
    )


_mt.dp_gather_replicate = _mx_gather


# ---- a2 (#48): fp8 remote half for the prefill (SUM_LEN) MoE-output reduce-scatterv ----
# With 2 TP ranks, rank r's rows are its own bf16 partial plus the peer's partial for
# them. Each rank quantizes the partial it owes the peer (fp8 e4m3, fp32 scale per
# 32-element group), the two are exchanged in one grouped all_gatherv (each rank's
# entry sized to the PEER's rows), and one kernel adds the dequantized peer partial to
# the local bf16 partial. Half the bytes of the bf16 ncclReduce pair. Only the MoE
# transport's combine sets the flag; every condition is rank-uniform.

_RS = {"on": False}
_RS_GROUP = 32


@triton.jit
def _rs_quant_kernel(
    x_ptr, q_ptr, s_ptr, H: _tl.constexpr, G: _tl.constexpr, GB: _tl.constexpr
):
    row = _tl.program_id(0).to(_tl.int64)
    gblk = _tl.program_id(1)
    g = gblk * GB + _tl.arange(0, GB)
    c = _tl.arange(0, 32)
    offs = g[:, None] * 32 + c[None, :]
    m = (g < G)[:, None]
    x = _tl.load(x_ptr + row * H + offs, mask=m, other=0.0).to(_tl.float32)
    amax = _tl.max(_tl.abs(x), axis=1)
    scale = _tl.maximum(amax, 1e-30) / 448.0
    q = (x / scale[:, None]).to(_tl.float8e4nv)
    _tl.store(q_ptr + row * H + offs, q.to(_tl.uint8, bitcast=True), mask=m)
    _tl.store(s_ptr + row * G + g, scale, mask=g < G)


@triton.jit
def _rs_add_dequant_kernel(
    loc_ptr, q_ptr, s_ptr, out_ptr, H: _tl.constexpr, G: _tl.constexpr,
    BLOCK: _tl.constexpr,
):
    row = _tl.program_id(0).to(_tl.int64)
    offs = _tl.program_id(1) * BLOCK + _tl.arange(0, BLOCK)
    m = offs < H
    qb = _tl.load(q_ptr + row * H + offs, mask=m, other=0)
    q = qb.to(_tl.float8e4nv, bitcast=True).to(_tl.float32)
    s = _tl.load(s_ptr + row * G + offs // 32, mask=m, other=0.0)
    loc = _tl.load(loc_ptr + row * H + offs, mask=m, other=0.0).to(_tl.float32)
    _tl.store(out_ptr + row * H + offs, (loc + q * s).to(_tl.bfloat16), mask=m)


_ORIG_RSV = _ps.GroupCoordinator.reduce_scatterv


def _reduce_scatterv(self, input_, output=None, sizes=None):
    if (
        not _RS["on"]
        or sizes is None
        or self.world_size != 2
        or len(sizes) != 2
        or input_.dtype != torch.bfloat16
        or input_.dim() != 2
        or input_.shape[1] % _RS_GROUP
        or not input_.is_contiguous()
        or input_.shape[0] != sum(sizes)
        or self.pynccl_comm is None
        or _ps.envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
    ):
        return _ORIG_RSV(self, input_, output=output, sizes=sizes)
    r = self.rank_in_group
    peer = 1 - r
    sizes = [int(s) for s in sizes]
    hidden = input_.shape[1]
    groups = hidden // _RS_GROUP
    if output is None:
        output = input_.new_empty((sizes[r], hidden))
    starts = [0, sizes[0]]
    mine = input_[starts[r] : starts[r] + sizes[r]]
    owed = input_[starts[peer] : starts[peer] + sizes[peer]]
    dev = input_.device
    q = torch.empty((sizes[peer], hidden), dtype=torch.uint8, device=dev)
    s = torch.empty((sizes[peer], groups), dtype=torch.float32, device=dev)
    if sizes[peer] > 0:
        gb = 32
        _rs_quant_kernel[(sizes[peer], triton.cdiv(groups, gb))](
            owed, q, s, H=hidden, G=groups, GB=gb
        )
    # entry k of the gather is what rank k owes its peer: sized sizes[1 - k]
    xsizes = [sizes[1], sizes[0]]
    g_q, g_s = self.all_gatherv([q, s], sizes=xsizes)
    if sizes[r] == 0:
        return output
    off = xsizes[0] if peer == 1 else 0
    rq = g_q[off : off + sizes[r]]
    rs = g_s[off : off + sizes[r]]
    block = 1024
    _rs_add_dequant_kernel[(sizes[r], triton.cdiv(hidden, block))](
        mine, rq, rs, output, H=hidden, G=groups, BLOCK=block
    )
    return output


_ps.GroupCoordinator.reduce_scatterv = _reduce_scatterv




# ---- a1: routed-MXFP8 DP gather with FUSED shared experts (no local shared expert) ----
# The sglang routed-MXFP8 gather (route and MXFP8-quantize the LOCAL rows, then gather
# [fp8 | e8m0 scales | topk ids | weights] and feed the MoE pre-quantized) is gated on
# do_shared_local, i.e. a separate local shared expert. Here the shared expert is fused
# into the same aiter MoE (num_fused_shared_experts=1), so the gate is the only blocker:
# allow it when the shared expert is fused. Saves the bf16 gather bytes, the router/topk
# over the gathered rows, and the gather-dequant + MoE re-quant per layer.
import sglang.srt.models.deepseek_common.amd.routed_mxfp8_gather as _rmg
import sglang.srt.models.deepseek_common.moe_transport as _mtp

_ORIG_RMG_ENABLED = _rmg._ENABLED
_ORIG_RMG_PREFILL = _rmg._PREFILL_ENABLED
_rmg._ENABLED = True
_rmg._PREFILL_ENABLED = True
_ORIG_RMG_APPLIES = _mtp.routed_mxfp8_gather_applies


def _rmg_applies(moe, local, forward_batch, global_rows, do_shared_local):
    if (
        not do_shared_local
        and getattr(moe, "num_fused_shared_experts", 0) > 0
        and not getattr(moe, "is_nextn", False)
    ):
        try:
            return _rmg._skip_reason(moe, local, forward_batch, global_rows, True) == ""
        except Exception:
            return False
    return _ORIG_RMG_APPLIES(moe, local, forward_batch, global_rows, do_shared_local)


_mtp.routed_mxfp8_gather_applies = _rmg_applies



# ---- a2: one collective per MoE layer for the prefill MoE-input gather and output RS ----
# The SUM_LEN gatherv path issues one all_gatherv per tensor: [q(fp8), s(e8m0), meta]
# = 3 collectives (6 ncclBroadcast calls when the per-rank sizes differ), and 47111892's
# fp8 reduce-scatterv issues all_gatherv([q, s]) = 2 collectives. Pack each into one
# row-major uint8 buffer ([q | s | ids | weights] for the gather, [q | fp32 scales] for
# the RS) so each direction is ONE all_gatherv, then unpack/dequantize in one kernel.
# Same bytes, same math; only the collective count drops. Rank-uniform by construction.

import sglang.srt.models.deepseek_common.amd.routed_mxfp8_gather as _rmg2
import sglang.srt.models.deepseek_common.moe_transport as _mtp2
from sglang.srt.layers.dp_attention import dp_slot_in as _dp_slot_in2
from sglang.srt.layers.dp_attention import (
    get_dp_global_num_tokens as _get_dp_global_num_tokens2,
    _note_dp_gather_in_prefill_graph as _note_gather2,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput as _StdTopK2
from aiter import dtypes as _adtypes2
import gc as _gc2
from aiter.ops.quant import dynamic_per_group_scaled_quant as _dpgq2

_ORIG_VARLEN_MTP = _mtp2.gather_routed_mxfp8_varlen
_ORIG_VARLEN_RMG = _rmg2.gather_routed_mxfp8_varlen


@triton.jit
def _pk2_pack_kernel(
    q_ptr, s_ptr, ids_ptr, w_ptr, dst_ptr, n_rows,
    H: _tl.constexpr, G: _tl.constexpr, K4: _tl.constexpr,
    ROW: _tl.constexpr, BLOCK: _tl.constexpr,
):
    row = _tl.program_id(0).to(_tl.int64)
    offs = _tl.program_id(1) * BLOCK + _tl.arange(0, BLOCK)
    real = row < n_rows
    in_q = offs < H
    in_s = (offs >= H) & (offs < H + G)
    in_i = (offs >= H + G) & (offs < H + G + K4)
    in_w = (offs >= H + G + K4) & (offs < H + G + 2 * K4)
    v = _tl.load(q_ptr + row * H + offs, mask=in_q & real, other=0)
    v = _tl.where(
        in_s,
        _tl.load(s_ptr + row * G + (offs - H), mask=in_s & real, other=0),
        v,
    )
    v = _tl.where(
        in_i,
        _tl.load(ids_ptr + row * K4 + (offs - H - G), mask=in_i & real, other=0),
        v,
    )
    v = _tl.where(
        in_w,
        _tl.load(w_ptr + row * K4 + (offs - H - G - K4), mask=in_w & real, other=0),
        v,
    )
    _tl.store(dst_ptr + row * ROW + offs, v, mask=offs < ROW)


try:
    from sglang.srt.models.deepseek_common.amd import deepseek_v2_hip_moe as _hipm2_g
except Exception:  # pragma: no cover
    _hipm2_g = None

_PK_WS = {}
_PK_WS_MAX = 4
_PK_WS_MAX_ROWS = 4096


def _pk_alloc(device, slot, total, hidden, groups, topk, row_bytes):
    return (
        torch.empty((max(slot, 1), hidden), dtype=_adtypes2.fp8, device=device),
        torch.empty((max(slot, 1), groups), dtype=torch.uint8, device=device),
        torch.empty((slot, row_bytes), dtype=torch.uint8, device=device),
        torch.empty((total, row_bytes), dtype=torch.uint8, device=device),
        torch.empty((total, hidden), dtype=_adtypes2.fp8, device=device),
        torch.empty((total, groups), dtype=torch.uint8, device=device),
        torch.empty((total, topk), dtype=torch.int32, device=device),
        torch.empty((total, topk), dtype=torch.float32, device=device),
    )


def _pk_ws(device, slot, total, hidden, groups, topk, row_bytes):
    if slot + total > _PK_WS_MAX_ROWS:
        return _pk_alloc(device, slot, total, hidden, groups, topk, row_bytes)
    key = (
        device.index if getattr(device, "index", None) is not None else 0,
        slot,
        total,
        hidden,
        topk,
    )
    hit = _PK_WS.get(key)
    if hit is None:
        if len(_PK_WS) >= _PK_WS_MAX:
            _PK_WS.clear()
        hit = _pk_alloc(device, slot, total, hidden, groups, topk, row_bytes)
        _PK_WS[key] = hit
    return hit


def _packed_varlen_gather(moe, local, forward_batch, input_ids):
    sizes = _get_dp_global_num_tokens2()
    slot = sizes[_dp_slot_in2(sizes)]
    n = min(local.shape[0], slot)
    hidden = local.shape[1]
    groups = hidden // 32
    topk = moe.topk.topk_config.top_k
    device = local.device
    row_bytes = (hidden + groups + 8 * topk + 15) // 16 * 16
    block = 1024
    _note_gather2()
    total = sum(sizes)
    q, s, packed_local, g_buf, hidden_q, scale, g_ids, g_weights = _pk_ws(
        device, slot, total, hidden, groups, topk, row_bytes
    )
    if n > 0:
        x = local[:n].contiguous()
        _hipm2 = _hipm2_g
        use_vision_topk = (
            getattr(moe.gate, "e_score_correction_bias_vl", None) is not None
            and not moe.is_hash
            and _hipm2.batch_has_images(forward_batch)
        )
        ids, weights, _ = _rmg2._route_local(
            moe,
            x,
            input_ids[:n] if input_ids is not None else None,
            use_vision_topk,
        )
        assert ids.shape[1] == topk, f"topk width {ids.shape[1]} != {topk}"
        _dpgq2(
            q[:n],
            x,
            s[:n].view(_adtypes2.fp8_e8m0),
            32,
            shuffle_scale=False,
        )
    else:
        ids = weights = None
    if slot > 0:
        if ids is None:
            ids = torch.empty((slot, topk), dtype=torch.int32, device=device)
            weights = torch.empty((slot, topk), dtype=torch.float32, device=device)
        _pk2_pack_kernel[(slot, triton.cdiv(row_bytes, block))](
            q.view(torch.uint8),
            s,
            ids.view(torch.uint8),
            weights.view(torch.uint8),
            packed_local,
            n,
            H=hidden,
            G=groups,
            K4=4 * topk,
            ROW=row_bytes,
            BLOCK=block,
        )
    g_packed = get_parallel().tp_group.all_gatherv(
        packed_local, sizes=sizes, output=g_buf
    )[0]
    if total > 0:
        _rmg2._unpack_rows_kernel[(total, triton.cdiv(row_bytes, block))](
            g_packed.view(torch.uint8),
            hidden_q.view(torch.uint8),
            scale.view(torch.uint8),
            g_ids.view(torch.uint8),
            g_weights.view(torch.uint8),
            H=hidden,
            G=groups,
            K4=4 * topk,
            ROW=row_bytes,
            BLOCK=block,
        )
    return _rmg2.RoutedMxfp8(
        hidden_q,
        scale.view(_adtypes2.fp8_e8m0),
        _StdTopK2(g_weights, g_ids, router_logits=None),
    )


_mtp2.gather_routed_mxfp8_varlen = _packed_varlen_gather
_rmg2.gather_routed_mxfp8_varlen = _packed_varlen_gather


@triton.jit
def _rs2_pack_kernel(
    x_ptr, q_ptr, s_ptr,
    H: _tl.constexpr, G: _tl.constexpr, ROW: _tl.constexpr, GB: _tl.constexpr,
):
    row = _tl.program_id(0).to(_tl.int64)
    gblk = _tl.program_id(1)
    g = gblk * GB + _tl.arange(0, GB)
    c = _tl.arange(0, 32)
    offs = g[:, None] * 32 + c[None, :]
    m = (g < G)[:, None]
    x = _tl.load(x_ptr + row * H + offs, mask=m, other=0.0).to(_tl.float32)
    amax = _tl.max(_tl.abs(x), axis=1)
    scale = _tl.maximum(amax, 1e-30) / 448.0
    q = (x / scale[:, None]).to(_tl.float8e4nv)
    _tl.store(q_ptr + row * ROW + offs, q.to(_tl.uint8, bitcast=True), mask=m)
    _tl.store(s_ptr + row * (ROW // 4) + (H // 4) + g, scale, mask=g < G)


@triton.jit
def _rs2_add_kernel(
    loc_ptr, q_ptr, s_ptr, out_ptr, roff,
    H: _tl.constexpr, G: _tl.constexpr, ROW: _tl.constexpr, BLOCK: _tl.constexpr,
):
    row = _tl.program_id(0).to(_tl.int64)
    orow = row + roff
    offs = _tl.program_id(1) * BLOCK + _tl.arange(0, BLOCK)
    m = offs < H
    qb = _tl.load(q_ptr + orow * ROW + offs, mask=m, other=0)
    q = qb.to(_tl.float8e4nv, bitcast=True).to(_tl.float32)
    s = _tl.load(s_ptr + orow * (ROW // 4) + (H // 4) + offs // 32, mask=m, other=0.0)
    loc = _tl.load(loc_ptr + row * H + offs, mask=m, other=0.0).to(_tl.float32)
    _tl.store(out_ptr + row * H + offs, (loc + q * s).to(_tl.bfloat16), mask=m)


# ---- a1: e8m0 per-32 scales for the prefill MoE-output exchange ----
# Row layout [fp8 hidden (H) | e8m0 group-32 scales (G)] = H + G bytes instead of
# H + 4G with fp32 scales: 5280 vs 5760 B/row at H=5120, G=160 (-8.3% on the wire).
# Same MXFP8 format the MoE-input gather already uses.
@triton.jit
def _rs3_pack_kernel(
    x_ptr, dst_ptr,
    H: _tl.constexpr, G: _tl.constexpr, ROW: _tl.constexpr, GB: _tl.constexpr,
):
    row = _tl.program_id(0).to(_tl.int64)
    gblk = _tl.program_id(1)
    g = gblk * GB + _tl.arange(0, GB)
    c = _tl.arange(0, 32)
    offs = g[:, None] * 32 + c[None, :]
    m = (g < G)[:, None]
    x = _tl.load(x_ptr + row * H + offs, mask=m, other=0.0).to(_tl.float32)
    amax = _tl.max(_tl.abs(x), axis=1)
    scale = _tl.maximum(amax, 1e-30) / 448.0
    e = _tl.ceil(_tl.log2(scale)).to(_tl.int32) + 127
    # round the power of two up so 448 * 2^(e-127) >= amax (no fp8 overflow)
    ok = _tl.exp2((e - 127).to(_tl.float32)) * 448.0
    e = _tl.where(ok < amax, e + 1, e)
    e = _tl.minimum(_tl.maximum(e, 0), 254)
    inv = _tl.exp2((127 - e).to(_tl.float32))
    q = _tl.clamp(x * inv[:, None], -448.0, 448.0).to(_tl.float8e4nv)
    _tl.store(dst_ptr + row * ROW + offs, q.to(_tl.uint8, bitcast=True), mask=m)
    _tl.store(dst_ptr + row * ROW + H + g, e.to(_tl.uint8), mask=g < G)


@triton.jit
def _rs3_add_kernel(
    loc_ptr, g_ptr, out_ptr, roff,
    H: _tl.constexpr, G: _tl.constexpr, ROW: _tl.constexpr, BLOCK: _tl.constexpr,
):
    row = _tl.program_id(0).to(_tl.int64)
    orow = row + roff
    offs = _tl.program_id(1) * BLOCK + _tl.arange(0, BLOCK)
    m = offs < H
    qb = _tl.load(g_ptr + orow * ROW + offs, mask=m, other=0)
    q = qb.to(_tl.float8e4nv, bitcast=True).to(_tl.float32)
    e = _tl.load(g_ptr + orow * ROW + H + offs // 32, mask=m, other=127).to(_tl.int32)
    sc = _tl.exp2((e - 127).to(_tl.float32))
    loc = _tl.load(loc_ptr + row * H + offs, mask=m, other=0.0).to(_tl.float32)
    _tl.store(out_ptr + row * H + offs, (loc + q * sc).to(_tl.bfloat16), mask=m)


_ORIG_RSV2 = _ORIG_RSV
_RSV2 = {"on": False}


def _reduce_scatterv_packed(self, input_, output=None, sizes=None):
    if (
        not _RSV2["on"]
        or sizes is None
        or self.world_size != 2
        or len(sizes) != 2
        or input_.dtype != torch.bfloat16
        or input_.dim() != 2
        or input_.shape[1] % _RS_GROUP
        or not input_.is_contiguous()
        or input_.shape[0] != sum(int(s) for s in sizes)
        or self.pynccl_comm is None
        or _ps.envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
    ):
        return _ORIG_RSV2(self, input_, output=output, sizes=sizes)
    r = self.rank_in_group
    peer = 1 - r
    sizes = [int(s) for s in sizes]
    hidden = input_.shape[1]
    groups = hidden // _RS_GROUP
    row = hidden + groups
    if output is None:
        output = input_.new_empty((sizes[r], hidden))
    starts = [0, sizes[0]]
    mine = input_[starts[r] : starts[r] + sizes[r]]
    owed = input_[starts[peer] : starts[peer] + sizes[peer]]
    dev = input_.device
    packed = torch.empty((sizes[peer], row), dtype=torch.uint8, device=dev)
    if sizes[peer] > 0:
        gb = 32
        _rs3_pack_kernel[(sizes[peer], triton.cdiv(groups, gb))](
            owed, packed, H=hidden, G=groups, ROW=row, GB=gb,
        )
    # Exchange: rank r needs the peer's partial for its own rows (sizes[r] rows),
    # and sends its partial for the peer's rows (sizes[peer] rows).
    #  - equal sizes: one ncclAllGather (one broadcast-free kernel per rank),
    #  - unequal sizes: one grouped ncclSend + ncclRecv per rank, so no zero-size
    #    broadcast and no redundant local block (the common solo-rank prefill
    #    step is one one-way 1923-row transfer).
    if sizes[0] == sizes[1]:
        xsizes = [sizes[1], sizes[0]]
        g = self.all_gatherv(packed, sizes=xsizes)[0]
        off = xsizes[0] if peer == 1 else 0
    else:
        recv = torch.empty((sizes[r], row), dtype=torch.uint8, device=dev)
        pynccl = self.pynccl_comm
        with pynccl.change_state(enable=True):
            pynccl.group_start()
            if sizes[peer] > 0:
                pynccl.send(packed, dst=peer)
            if sizes[r] > 0:
                pynccl.recv(recv, src=peer)
            pynccl.group_end()
        g = recv
        off = 0
    if sizes[r] == 0:
        return output
    block = 1024
    _rs3_add_kernel[(sizes[r], triton.cdiv(hidden, block))](
        mine,
        g,
        output,
        off,
        H=hidden, G=groups, ROW=row, BLOCK=block,
    )
    return output


_ps.GroupCoordinator.reduce_scatterv = _reduce_scatterv_packed


# c3c47527: the SUM_LEN MoE combine calls layer_boundary.exit.dp_reduce_scatterv
# (MoeRowTransport._use_reduce_scatterv no longer exists). Gate the packed fp8
# reduce-scatterv on that call only.
_RSV_WRAPPED = []


def _wrap_dp_rsv(fn):
    def _wrapped(local_hidden_states, hidden_states, forward_batch):
        prev = _RSV2["on"]
        _RSV2["on"] = True
        try:
            return fn(local_hidden_states, hidden_states, forward_batch)
        finally:
            _RSV2["on"] = prev

    _wrapped._a4_orig = fn
    return _wrapped


try:
    from sglang.srt.layers.layer_boundary import exit as _lb_exit
    from sglang.srt.layers.layer_boundary import ops as _lb_ops
except Exception:
    _lb_exit = _lb_ops = None

for _mod in (_lb_exit, _lb_ops):
    if _mod is None:
        continue
    _orig = getattr(_mod, "dp_reduce_scatterv", None)
    if _orig is None or getattr(_orig, "_a4_orig", None) is not None:
        continue
    _mod.dp_reduce_scatterv = _wrap_dp_rsv(_orig)
    _RSV_WRAPPED.append((_mod, _orig))


# a4: MoE kernel-pick retune (a2's _RT3) disabled in this variant (a5's prior data:
# p9+packed+moetune4 decode 7.25% vs p9+packed 7.77%, prefill 9.25 vs 8.93).
_fm2 = None
_ORIG_FM3 = None
_ORIG_CFG3 = None
_CARGS3 = {}
_PICK3 = {}
_LOG3 = {}
_RT3 = {"on": False, "meta": None, "token": None}


# ---- a4: runtime env flags / module patches for gfx950 optimizations ----
_ENV_SAVED = {}
_CACHE_CLEARERS = {}
_MOD_PATCHES = []


def _set_env(name, value="1"):
    if name not in _ENV_SAVED:
        _ENV_SAVED[name] = _os.environ.get(name)
    _os.environ[name] = str(value)


def _try_import(mod, attr=None):
    try:
        m = __import__(mod, fromlist=[attr] if attr else ["*"])
        return getattr(m, attr) if attr else m
    except Exception:
        return None


def _patch(obj, name, value):
    try:
        _MOD_PATCHES.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)
    except Exception:
        pass



# ---- a3: prewarm the new Triton kernels at swap (no first-prefill-window compile stall) ----
def _a3_prewarm():
    try:
        import torch as _t

        if not _t.cuda.is_available():
            return
        H, BLOCK = 5120, 1024
        G = H // 32
        RS_ROW = H + 4 * G
        rows = 4
        dev = _t.device("cuda")
        x = _t.zeros((rows, H), dtype=_t.bfloat16, device=dev)
        packed = _t.empty((rows, RS_ROW), dtype=_t.uint8, device=dev)
        _rs2_pack_kernel[(rows, triton.cdiv(G, 32))](
            x, packed, packed.view(_t.float32), H=H, G=G, ROW=RS_ROW, GB=32,
        )
        g2 = _t.empty((rows * 2, RS_ROW), dtype=_t.uint8, device=dev)
        out = _t.empty((rows, H), dtype=_t.bfloat16, device=dev)
        _rs2_add_kernel[(rows, triton.cdiv(H, 1024))](
            x, g2, g2.view(_t.float32), out, 0, H=H, G=G, ROW=RS_ROW, BLOCK=1024,
        )
        src = _t.empty((rows, H), dtype=_t.uint8, device=dev)
        s2 = _t.empty((rows, G), dtype=_t.uint8, device=dev)
        gbf = _t.empty((rows, H), dtype=_t.bfloat16, device=dev)
        _mx_dequant_kernel[(rows, triton.cdiv(H, 1024))](
            src, s2, gbf, H=H, G=G, BLOCK=1024,
        )
        for TOPK in (6, 7):
            ROW = (H + G + 8 * TOPK + 15) // 16 * 16
            q = _t.empty((rows, H), dtype=_t.float8_e4m3fn, device=dev)
            sc = _t.empty((rows, G), dtype=_t.uint8, device=dev)
            ids = _t.empty((rows, TOPK), dtype=_t.int32, device=dev)
            w = _t.empty((rows, TOPK), dtype=_t.float32, device=dev)
            dst = _t.empty((rows, ROW), dtype=_t.uint8, device=dev)
            _pk2_pack_kernel[(rows, triton.cdiv(ROW, BLOCK))](
                q.view(_t.uint8), sc, ids.view(_t.uint8), w.view(_t.uint8), dst,
                rows, H=H, G=G, K4=4 * TOPK, ROW=ROW, BLOCK=BLOCK,
            )
            gq = _t.empty((rows, H), dtype=_t.float8_e4m3fn, device=dev)
            gs = _t.empty((rows, G), dtype=_t.uint8, device=dev)
            gids = _t.empty((rows, TOPK), dtype=_t.int32, device=dev)
            gw = _t.empty((rows, TOPK), dtype=_t.float32, device=dev)
            _rmg2._unpack_rows_kernel[(rows, triton.cdiv(ROW, BLOCK))](
                dst, gq.view(_t.uint8), gs, gids.view(_t.uint8), gw.view(_t.uint8),
                H=H, G=G, K4=4 * TOPK, ROW=ROW, BLOCK=BLOCK,
            )
        _t.cuda.synchronize()
    except Exception:
        pass

_a3_prewarm()

_set_env("SGLANG_OPT_ENGRAM_EXTEND_HASH", "1")
_set_env("SGLANG_OPT_DSV41_LARGE_PREFILL_SCORE_BUDGET", "1")
_set_env('SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH', '1')
# ---- setup-env candidate: kernel-written MLP-sync metadata counts ----
try:
    if torch.cuda.is_available():
        from sglang.kernels.ops.memory.small_copy import write_host_ints as _whi
        _md_a = torch.zeros(2, dtype=torch.int64, device="cuda")
        _md_b = torch.zeros(2, dtype=torch.int64, device="cuda")
        _md_c = torch.zeros(2, dtype=torch.int64, device="cuda")
        _whi((_md_a, _md_b), ([1, 2], [1, 2]))
        _whi((_md_a, _md_b, _md_c), ([1, 2], [1, 2], [1, 2]))
        torch.cuda.synchronize()
        _set_env("SGLANG_ENABLE_MLP_SYNC_METADATA_FILL", "1")
except Exception:
    pass
_set_env("SGLANG_OPT_SCHEDULER_SHM_SYNC", "1")

# ---- a2: enable aiter radix topk for the compact candidate topk (width 16384) ----
_set_env("SGLANG_HIP_DSV41_RADIX_TOPK_MIN_WIDTH", "4096")
try:
    if torch.cuda.is_available():
        from aiter.ops.flydsl.topk.topk_per_row import flydsl_radix_topk_one_block as _rtk
        _r_rows, _r_w = 512, 16384
        _r_scores = torch.zeros((_r_rows, _r_w), dtype=torch.float32, device="cuda")
        _r_lens = torch.full((_r_rows,), _r_w, dtype=torch.int32, device="cuda")
        _r_raw = torch.empty((_r_rows, 512), dtype=torch.int32, device="cuda")
        _rtk(_r_scores, None, _r_lens, _r_raw, None, _r_rows, _r_w, 1,
             k=512, stable=True, is_decode=True, next_n=1, plane_width=_r_w)
        torch.cuda.synchronize()
except Exception:
    pass

# ---- a2: skip zero-size ranks in pynccl variable-size all_gather/reduce_scatter ----
# In the solo-rank prefill regime ([1923, 0]) the sizes loop issues one broadcast
# per rank including a count=0 root; NCCL still launches a kernel for it.
# sizes is identical on every rank, so skipping split_size==0 is rank-uniform
# and writes exactly the same bytes (zero rows).
_PC = None
_PYNC_ORIG_AG = None
_PYNC_ORIG_RS = None
try:
    from sglang.srt.distributed.device_communicators import pynccl as _pyc

    _PC = _pyc.PyNcclCommunicator
    _PYNC_ORIG_AG = _PC.all_gather
    _PYNC_ORIG_RS = _PC.reduce_scatter

    def _skipzero_all_gather(self, output_tensor, input_tensor, sizes=None):
        if sizes is None or self.disabled or not any(int(v) == 0 for v in sizes):
            return _PYNC_ORIG_AG(self, output_tensor, input_tensor, sizes=sizes)
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        stream = self._resolve_stream()
        split_offset = 0
        self.nccl.ncclGroupStart()
        for root, split_size in enumerate(sizes):
            split_size = int(split_size)
            if split_size > 0:
                dst_slice = output_tensor[split_offset : split_offset + split_size]
                self.nccl.ncclBroadcast(
                    _pyc.buffer_type(input_tensor.data_ptr()),
                    _pyc.buffer_type(dst_slice.data_ptr()),
                    dst_slice.numel(),
                    _pyc.ncclDataTypeEnum.from_torch(input_tensor.dtype),
                    root,
                    self.comm,
                    _pyc.cudaStream_t(stream.cuda_stream),
                )
            split_offset += split_size
        self.nccl.ncclGroupEnd()

    def _skipzero_reduce_scatter(
        self, output_tensor, input_tensor, op=None, sizes=None
    ):
        if sizes is None or self.disabled or not any(int(v) == 0 for v in sizes):
            if op is None:
                return _PYNC_ORIG_RS(self, output_tensor, input_tensor, sizes=sizes)
            return _PYNC_ORIG_RS(
                self, output_tensor, input_tensor, op=op, sizes=sizes
            )
        if op is None:
            op = _pyc.ReduceOp.SUM
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        stream = self._resolve_stream()
        split_offset = 0
        self.nccl.ncclGroupStart()
        for root, split_size in enumerate(sizes):
            split_size = int(split_size)
            if split_size > 0:
                chunk = input_tensor[split_offset : split_offset + split_size, ...]
                self.nccl.ncclReduce(
                    _pyc.buffer_type(chunk.data_ptr()),
                    _pyc.buffer_type(output_tensor.data_ptr()),
                    chunk.numel(),
                    _pyc.ncclDataTypeEnum.from_torch(input_tensor.dtype),
                    _pyc.ncclRedOpTypeEnum.from_torch(op),
                    root,
                    self.comm,
                    _pyc.cudaStream_t(stream.cuda_stream),
                )
            split_offset += split_size
        self.nccl.ncclGroupEnd()

    _PC.all_gather = _skipzero_all_gather
    _PC.reduce_scatter = _skipzero_reduce_scatter
except Exception:
    _PC = None

# ---- a2: hostfast ----
# 1) Memoize EnvField.get() (os.environ lookup + parse per read) for the model
# process. Opt-in via the flag, then freeze after our env setup.
_sgenv = None
try:
    import sglang.srt.environ as _sgenv

    _sgenv._frozen_reads = None
    _set_env("SGLANG_OPT_FREEZE_ENV_READS", "1")
    _sgenv.freeze_env_reads()
except Exception:
    _sgenv = None

# 2) bf16 gemm_a16w16: aiter's tuned_gemm wrapper resolves the arch/config and
# calls the torch backend for every untuned shape (the MoE gate: N=384, K=5120
# has no tuned row on gfx950, so each layer pays the whole wrapper). Cache the
# resolved config per shape and call F.linear directly for the torch backend,
# which is exactly what torch_gemm does for bf16->bf16 with no scales.
_A16_ORIG = None
_A16_PICK = {}
_A16_MOD = None
try:
    import aiter.tuned_gemm as _A16_MOD

    _A16_ORIG = getattr(_A16_MOD, "_a2_orig_gemm", None) or _A16_MOD.gemm_a16w16
    _A16_MOD._a2_orig_gemm = _A16_ORIG
except Exception:
    _A16_MOD = None

_A16_ARCH = None
try:
    from aiter.ops.opus._arch import (
        SUPPORTED_OPUS_ARCHES as _A16_ARCHES,
        _device_arch_and_cu as _a16_arch_cu,
    )

    _A16_ARCH = (_A16_ARCHES, _a16_arch_cu)
except Exception:
    _A16_ARCH = None


def _a16_fast(A, B, bias=None, otype=None, scale_a=None, scale_b=None, scale_c=None):
    if (
        _A16_ORIG is not None
        and scale_a is None
        and scale_b is None
        and scale_c is None
        and not hasattr(B, "is_shuffled")
        and A.dim() == 2
        and B.dim() == 2
        and A.dtype is torch.bfloat16
        and B.dtype is torch.bfloat16
        and (otype is None or otype is torch.bfloat16)
        and A.shape[0] > 0
        and A.shape[1] == B.shape[1]
    ):
        key = (A.shape[0], B.shape[0], B.shape[1], bias is not None)
        pick = _A16_PICK.get(key)
        if pick is None:
            ok = False
            try:
                if _A16_ARCH is not None:
                    arches, arch_cu = _A16_ARCH
                    gfx, cu_num = arch_cu(A.device)
                    if gfx not in arches:
                        gfx = _A16_MOD.get_gfx_runtime()
                        cu_num = _A16_MOD.get_cu_num()
                else:
                    gfx = _A16_MOD.get_gfx_runtime()
                    cu_num = _A16_MOD.get_cu_num()
                cfg = _A16_MOD.get_GEMM_A16W16_config(
                    M=key[0],
                    N=key[1],
                    K=key[2],
                    bias=key[3],
                    dtype=str(A.dtype),
                    otype=str(torch.bfloat16),
                    scaleAB=False,
                    bpreshuffle=False,
                    gfx=gfx,
                    cu_num=cu_num,
                )
                ok = cfg.get("libtype") == "torch" and cfg.get("solidx", 0) == 0
            except Exception:
                ok = False
            if len(_A16_PICK) > 256:
                _A16_PICK.clear()
            pick = (ok,)
            _A16_PICK[key] = pick
        if pick[0]:
            return _F.linear(A, B, bias)
    return _A16_ORIG(
        A, B, bias=bias, otype=otype, scale_a=scale_a, scale_b=scale_b, scale_c=scale_c
    )


if _A16_MOD is not None and _A16_ORIG is not None:
    _A16_MOD.gemm_a16w16 = _a16_fast

# 3) aiter.moe_sorting_opus_get_workspace_size is a pure int function of
# (tokens, experts, topk, policy, device) called per MoE layer; cache it.
_MSO_ORIG = None
_MSO_CACHE = {}
try:
    import aiter as _aiter_pkg

    _MSO_ORIG = getattr(_aiter_pkg, "moe_sorting_opus_get_workspace_size", None)
    if callable(_MSO_ORIG):

        def _mso_cached(
            tokens, num_experts, topk, dispatch_policy=0, device_id=-1, **kw
        ):
            if kw:
                return _MSO_ORIG(
                    tokens, num_experts, topk, dispatch_policy, device_id, **kw
                )
            key = (tokens, num_experts, topk, dispatch_policy, device_id)
            hit = _MSO_CACHE.get(key)
            if hit is None:
                hit = _MSO_ORIG(
                    tokens, num_experts, topk, dispatch_policy, device_id
                )
                if len(_MSO_CACHE) > 256:
                    _MSO_CACHE.clear()
                _MSO_CACHE[key] = hit
            return hit

        _aiter_pkg.moe_sorting_opus_get_workspace_size = _mso_cached
    else:
        _MSO_ORIG = None
except Exception:
    _MSO_ORIG = None
    _aiter_pkg = None


# ---- a1: d53 FP8 draft LM head ----
try:
    import sglang.srt.models.dspark as _dspark_mod
    import sglang.srt.models.deepseek_v4_dspark as _dv4d_mod
except Exception:
    _dspark_mod = _dv4d_mod = None


def _a4_fp8_head_wrap(orig_fn):
    def _wrapped(hidden, lm_head):
        try:
            w = getattr(lm_head, "weight", None)
            qm = getattr(lm_head, "quant_method", None)
            if (
                w is not None
                and w.dtype == torch.bfloat16
                and w.dim() == 2
                and (
                    qm is None
                    or type(qm).__name__
                    in ("UnquantizedEmbeddingMethod", "UnquantizedLinearMethod")
                )
                and hidden.dim() == 2
                and hidden.shape[0] > 0
                and hidden.shape[1] == w.shape[1]
                and w.shape[1] % 16 == 0
                and w.shape[0] % 16 == 0
            ):
                return _METHOD.apply(lm_head, hidden, None)
        except Exception:
            pass
        return orig_fn(hidden, lm_head)

    return _wrapped


if _dspark_mod is not None and hasattr(_dspark_mod, "project_through_lm_head"):
    _ORIG_PTLH_DSPARK = _dspark_mod.project_through_lm_head
    _dspark_mod.project_through_lm_head = _a4_fp8_head_wrap(_ORIG_PTLH_DSPARK)
else:
    _ORIG_PTLH_DSPARK = None
if _dv4d_mod is not None and hasattr(_dv4d_mod, "project_through_lm_head"):
    _ORIG_PTLH_DV4D = _dv4d_mod.project_through_lm_head
    _dv4d_mod.project_through_lm_head = _a4_fp8_head_wrap(_ORIG_PTLH_DV4D)
else:
    _ORIG_PTLH_DV4D = None


def _rs3_prewarm():
    try:
        if not torch.cuda.is_available():
            return
        H, G, BLOCK = 5120, 160, 1024
        ROW = H + G
        rows = 4
        dev = torch.device("cuda")
        x = torch.zeros((rows, H), dtype=torch.bfloat16, device=dev)
        dst = torch.empty((rows, ROW), dtype=torch.uint8, device=dev)
        _rs3_pack_kernel[(rows, triton.cdiv(G, 32))](
            x, dst, H=H, G=G, ROW=ROW, GB=32,
        )
        out = torch.empty((rows, H), dtype=torch.bfloat16, device=dev)
        _rs3_add_kernel[(rows, triton.cdiv(H, BLOCK))](
            x, dst, out, 0, H=H, G=G, ROW=ROW, BLOCK=BLOCK,
        )
        torch.cuda.synchronize()
    except Exception:
        pass


_rs3_prewarm()


def teardown():
    try:
        if _PC is not None and _PYNC_ORIG_AG is not None:
            _PC.all_gather = _PYNC_ORIG_AG
        if _PC is not None and _PYNC_ORIG_RS is not None:
            _PC.reduce_scatter = _PYNC_ORIG_RS
    except Exception:
        pass
    for obj, name, val in (
        (_mtp2, "gather_routed_mxfp8_varlen", _ORIG_VARLEN_MTP),
        (_rmg2, "gather_routed_mxfp8_varlen", _ORIG_VARLEN_RMG),
        (_ps.GroupCoordinator, "reduce_scatterv", _ORIG_RSV),
        (_ps.GroupCoordinator, "_maybe_aiter_reduce_scatter", _ORIG_RS),
        (_mt, "dp_gather_replicate", _ORIG_MT_GATHER),
        (_mt, "dp_gather_replicate_zero_pad", _ORIG_ZERO_PAD),
        (_dv2.DeepseekV2MoE, "forward", _ORIG_MOE_FORWARD),
        (_mtp, "routed_mxfp8_gather_applies", _ORIG_RMG_APPLIES),
        (_rmg, "_ENABLED", _ORIG_RMG_ENABLED),
        (_rmg, "_PREFILL_ENABLED", _ORIG_RMG_PREFILL),
        (_mxa, "gemm_a8w8_blockscale", _ORIG_GEMM),
    ):
        try:
            setattr(obj, name, val)
        except Exception:
            pass
    if _fm2 is not None:
        for name, val in (("fused_moe", _ORIG_FM3), ("get_2stage_cfgs", _ORIG_CFG3)):
            if val is not None:
                try:
                    setattr(_fm2, name, val)
                except Exception:
                    pass
    for _obj, _name, _val in list(_MOD_PATCHES):
        try:
            setattr(_obj, _name, _val)
        except Exception:
            pass
    try:
        _hfm.aiter_sparse_decode_fwd = _ORIG_SPARSE
    except Exception:
        pass
    try:
        if _dspark_mod is not None and _ORIG_PTLH_DSPARK is not None:
            _dspark_mod.project_through_lm_head = _ORIG_PTLH_DSPARK
        if _dv4d_mod is not None and _ORIG_PTLH_DV4D is not None:
            _dv4d_mod.project_through_lm_head = _ORIG_PTLH_DV4D
    except Exception:
        pass
    for _mod, _orig in list(_RSV_WRAPPED):
        try:
            _mod.dp_reduce_scatterv = _orig
        except Exception:
            pass
    _RSV_WRAPPED.clear()
    for name in ("_CACHE", "_PROXIES", "_SHUF", "_WPICK", "_SHAPE_WIN", "_PICK",
                 "_FAILED", "_FLUSH"):
        v = globals().get(name)
        if v is not None:
            try:
                v.clear()
            except Exception:
                pass
    for d in (_CARGS3, _PICK3, _LOG3):
        try:
            d.clear()
        except Exception:
            pass
    _RS["on"] = False
    _RSV2["on"] = False
    _RT3["on"] = False
    _RT3["meta"] = None
    if _A16_MOD is not None and _A16_ORIG is not None:
        try:
            _A16_MOD.gemm_a16w16 = _A16_ORIG
        except Exception:
            pass
    if _MSO_ORIG is not None:
        try:
            _aiter_pkg.moe_sorting_opus_get_workspace_size = _MSO_ORIG
        except Exception:
            pass
    for _d in (_WPICK_ID, _PK_WS, _A16_PICK, _MSO_CACHE):
        try:
            _d.clear()
        except Exception:
            pass
    for _k in list(_ENV_SAVED):
        try:
            if _ENV_SAVED[_k] is None:
                _os.environ.pop(_k, None)
            else:
                _os.environ[_k] = _ENV_SAVED[_k]
        except Exception:
            pass
    _ENV_SAVED.clear()
    if _sgenv is not None:
        try:
            _sgenv._frozen_reads = None
        except Exception:
            pass
    for _fns in _CACHE_CLEARERS.values():
        for _fn in _fns:
            try:
                _fn()
            except Exception:
                pass
    try:
        _gc2.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    except Exception:
        pass


# ---- lead: shared-memory exchange for per-pass CPU collectives (hardened) ----
# Replaces CPU int64 all_gather_single calls in scheduler/forward hot paths and
# the control-request broadcast with the engine's ShmTagExchange over shared
# memory on the same host. Values are packed into two 32-bit words so any int64
# is in range; non-int64/non-CPU/non-2-rank calls fall back to gloo.
try:
    from sglang.srt.managers.scheduler_components import shm_tag_exchange as _L2_SHM
except Exception:
    _L2_SHM = None

_L2_EX_TAG = 0


def _l2_get_ex(group, kind, width):
    if _L2_SHM is None or group is None:
        return None
    key = (id(group), kind)
    ex = _L2_SHM._EXCHANGES.get(key)
    if ex is None:
        try:
            ex = _L2_SHM.get_shm_exchange(group, kind, multihost=False, width=width)
        except Exception:
            ex = None
    return ex


def _l2_make_ag(orig, prefix):
    def _ag(output_tensor, input_tensor, group=None, **kw):
        ex = None
        n = 0
        if (
            not kw
            and group is not None
            and isinstance(input_tensor, torch.Tensor)
            and isinstance(output_tensor, torch.Tensor)
            and input_tensor.device.type == "cpu"
            and output_tensor.device.type == "cpu"
            and input_tensor.dtype == torch.int64
            and output_tensor.dtype == torch.int64
            and input_tensor.is_contiguous()
            and output_tensor.is_contiguous()
        ):
            try:
                n = int(input_tensor.numel())
                world = torch.distributed.get_world_size(group=group)
                if (
                    world == 2
                    and n > 0
                    and int(output_tensor.numel()) == n * world
                ):
                    ex = _l2_get_ex(
                        group, "l2_%s_%d" % (prefix, n), max(8, 2 * n)
                    )
            except Exception:
                ex = None
        if ex is not None:
            words = []
            for v in input_tensor.reshape(-1).tolist():
                u = int(v) & 0xFFFFFFFFFFFFFFFF
                words.append(u & 0xFFFFFFFF)
                words.append((u >> 32) & 0xFFFFFFFF)
            rows = ex.allgather(words)
            flat = []
            for row in rows:
                for i in range(0, 2 * n, 2):
                    u = row[i] | (row[i + 1] << 32)
                    if u >= (1 << 63):
                        u -= (1 << 64)
                    flat.append(u)
            if len(flat) == output_tensor.numel():
                output_tensor.reshape(-1).copy_(
                    torch.tensor(flat, dtype=torch.int64)
                )
                return None
        return orig(output_tensor, input_tensor, group=group, **kw)

    return _ag


for _l2_modname, _l2_prefix in (
    ("sglang.srt.managers.scheduler_components.dp_attn", "dpattn"),
    ("sglang.srt.managers.prefill_delayer", "pdelayer"),
    ("sglang.srt.model_executor.forward_batch_info", "fbinfo"),
    ("sglang.srt.models.deepseek_common.decoder_swa_bounded_replay", "swareplay"),
    ("sglang.srt.models.deepseek_v4_replay_tail", "replaytail"),
    ("sglang.srt.speculative.dspark_components.dspark_planner", "dspark"),
):
    try:
        _l2_m = __import__(_l2_modname, fromlist=["all_gather_single"])
        _l2_orig = getattr(_l2_m, "all_gather_single", None)
        if _l2_orig is not None:
            _patch(_l2_m, "all_gather_single", _l2_make_ag(_l2_orig, _l2_prefix))
    except Exception:
        pass


# Control-request object broadcast in the attn-DP request receiver: send the
# payload length through shared memory and skip gloo entirely for empty lists.
try:
    import pickle as _l2_pickle
    from sglang.srt.managers.scheduler_components import (
        request_receiver as _L2_RR,
    )
    from sglang.srt.runtime_context import get_parallel as _l2_get_parallel
except Exception:
    _L2_RR = None


if _L2_RR is not None and _L2_SHM is not None:
    _L2_ORIG_BCAST = _L2_RR.broadcast_pyobj

    def _l2_broadcast_pyobj(
        data,
        rank,
        dist_group=None,
        src=0,
        force_cpu_device=True,
        codec=_l2_pickle,
    ):
        ex = None
        par = _l2_get_parallel()
        if (
            dist_group is not None
            and type(data) is list
            and par.attn_dp_enabled
            and par.attn_tp_size == 1
            and par.attn_cp_size == 1
            and par.tp_size == 2
        ):
            try:
                ex = _l2_get_ex(dist_group, "l2_ctrl_bcast", 8)
            except Exception:
                ex = None
        if ex is None:
            return _L2_ORIG_BCAST(
                data,
                rank,
                dist_group=dist_group,
                src=src,
                force_cpu_device=force_cpu_device,
                codec=codec,
            )
        is_src = rank == src
        if is_src:
            if len(data) == 0:
                code = 1
                payload = b""
            else:
                payload = codec.dumps(data)
                code = len(payload) + 2
        else:
            code = 0
            payload = b""
        rows = ex.allgather([code])
        src_code = rows[0][0]
        if src_code == 0 or src_code == 1:
            return data if is_src else []
        size = src_code - 2
        if is_src:
            buf = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
            torch.distributed.broadcast(buf, src=src, group=dist_group)
            return data
        buf = torch.empty(size, dtype=torch.uint8)
        torch.distributed.broadcast(buf, src=src, group=dist_group)
        return codec.loads(buf.numpy())

    try:
        _patch(_L2_RR, "broadcast_pyobj", _l2_broadcast_pyobj)
    except Exception:
        _L2_RR = None


_l2_orig_teardown = teardown


def teardown():
    try:
        if _L2_SHM is not None:
            for _k in list(_L2_SHM._EXCHANGES):
                _kind = _k[1]
                if isinstance(_kind, str) and (
                    _kind.startswith("l2_") or "l2_" in _kind
                ):
                    _ex = _L2_SHM._EXCHANGES.get(_k)
                    if _ex is not None and hasattr(_ex, "close"):
                        try:
                            _ex.close()
                        except Exception:
                            pass
                    try:
                        _L2_SHM._EXCHANGES.pop(_k, None)
                    except Exception:
                        pass
    except Exception:
        pass
    try:
        _l2_orig_teardown()
    except Exception:
        pass


# ---- prefillhost: RadixKey / checkpoint zero-copy host patches ----
# 1) RadixKey.page_aligned: carry the aligned length in `limit` instead of
#    slicing (copying) the whole long-context token array on every match probe
#    and checkpoint insert. 2) RadixKey.match_at: compare with memoryview slices
#    instead of allocating two array copies per gallop window.
# 3) UnifiedRadixCache._checkpoint_into_tree: avoid two more full-context array
#    copies when passing the key/limit through; guarded fallback to original.
try:
    from array import array as _PH_ARRAY
except Exception:
    _PH_ARRAY = None

try:
    from sglang.srt.mem_cache.radix_cache import RadixKey as _PH_RK
except Exception:
    _PH_RK = None

if _PH_RK is not None and _PH_ARRAY is not None:
    _PH_ORIG_PAGE_ALIGNED = _PH_RK.page_aligned

    def _ph_page_aligned(self, page_size):
        if (
            page_size == 1
            or self.is_bigram
            or self.media_identity.boundaries
            or not isinstance(self.token_ids, _PH_ARRAY)
        ):
            return _PH_ORIG_PAGE_ALIGNED(self, page_size)
        n = len(self)
        if n == 0:
            return _PH_ORIG_PAGE_ALIGNED(self, page_size)
        aligned = (n // page_size) * page_size
        if aligned == 0:
            return _PH_ORIG_PAGE_ALIGNED(self, page_size)
        return _PH_RK(
            self.token_ids,
            self.extra_key,
            False,
            aligned,
            self.cache_salt,
            self.request_cache_salt,
            self.media_identity,
        )

    _patch(_PH_RK, "page_aligned", _ph_page_aligned)

    def _ph_match_at(self, other, offset=0, page_size=1):
        self._check_compatible(other)
        if self.is_bigram != other.is_bigram:
            raise ValueError("RadixKey operations require matching bigram modes")
        if offset < 0 or offset > len(other):
            raise IndexError(f"RadixKey offset out of range: {offset}")
        t0, t1 = self.token_ids, other.token_ids
        assert type(t0) is type(t1), (type(t0), type(t1))
        n = min(self._raw_len(), other._raw_len() - offset)
        if self.media_identity.boundaries or other.media_identity.boundaries:
            n = self.media_identity.common_prefix(other.media_identity, offset, n)
        matched_tokens = n
        if isinstance(t0, _PH_ARRAY) and isinstance(t1, _PH_ARRAY):
            mv0 = memoryview(t0)
            mv1 = memoryview(t1)

            def _eq(a, b, c, d):
                return mv0[a:b] == mv1[c:d]
        else:

            def _eq(a, b, c, d):
                return t0[a:b] == t1[c:d]

        lo = 0
        step = 1
        while lo < n:
            hi = lo + step if lo + step < n else n
            if not _eq(lo, hi, offset + lo, offset + hi):
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if _eq(lo, mid, offset + lo, offset + mid):
                        lo = mid
                    else:
                        hi = mid
                matched_tokens = lo
                break
            lo = hi
            step *= 2
        if self.is_bigram:
            matched = max(0, min(matched_tokens - 1, len(self), len(other) - offset))
            return (matched // page_size) * page_size if page_size > 1 else matched
        matched_tokens = min(matched_tokens, len(self), len(other) - offset)
        if page_size == 1:
            return matched_tokens
        return (matched_tokens // page_size) * page_size

    _patch(_PH_RK, "match_at", _ph_match_at)

_PH_URC = None
if _PH_RK is not None and _PH_ARRAY is not None:
    try:
        from dataclasses import replace as _PH_dc_replace
        from sglang.srt.environ import envs as _PH_ENVS
        from sglang.srt.mem_cache.base_prefix_cache import (
            InsertParams as _PH_InsertParams,
        )
        from sglang.srt.managers.mm_cache_proof import (
            is_mm_page_proof_namespace as _PH_is_mm_ns,
        )
        from sglang.srt.mem_cache.unified_cache.component_type import (
            BASE_COMPONENT_TYPE as _PH_BASE_COMPONENT_TYPE,
            ComponentType as _PH_ComponentType,
        )
        from sglang.srt.mem_cache.kv.plan import TREE_STATE as _PH_TREE_STATE
        from sglang.srt.mem_cache.unified_radix_cache import (
            UnifiedRadixCache as _PH_URC,
        )
    except Exception:
        _PH_URC = None

if _PH_URC is not None and _PH_RK is not None and _PH_ARRAY is not None:
    _PH_ORIG_CHECKPOINT = _PH_URC._checkpoint_into_tree

    def _ph_checkpoint_into_tree(self, req, *, up_to, **kwargs):
        full = req.full_untruncated_fill_ids
        if (
            kwargs
            or self.disable
            or self.linker is not None
            or req.bidir_prefix_len >= 0
            or self.tree_core.is_eagle
            or _PH_is_mm_ns(req.cache_salt)
            or not isinstance(full, _PH_ARRAY)
            or up_to <= 0
            or up_to > len(full)
        ):
            return _PH_ORIG_CHECKPOINT(self, req, up_to=up_to, **kwargs)
        is_finished = req.finished()
        n_tokens = up_to
        kv_indices_orig = self.req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, :n_tokens
        ]
        insert_params = _PH_InsertParams(
            prev_prefix_len=req.kv.cache_protected_len,
            inserted_len=req.kv.cache_inserted_len,
            priority=req.priority or 0,
            session_id=req.session_id,
            rotation_base=req.kv_rotation_base,
        )
        effective_cache_len = n_tokens
        for comp in self._components_tuple:
            cl = comp.prepare_for_caching_req(
                req=req,
                insert_params=insert_params,
                token_ids_len=n_tokens,
                is_finished=is_finished,
            )
            if cl is not None:
                effective_cache_len = min(effective_cache_len, cl)
        for comp in self._components_tuple:
            effective_cache_len = comp.floor_cache_len(effective_cache_len)
        cleanup_params = insert_params
        radix_key = _PH_RK.from_req(
            req, full, is_bigram=False, limit=effective_cache_len
        )
        if (
            not is_finished
            and _PH_ENVS.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.get()
        ):
            frontier = len(radix_key) - 1
            if insert_params.mamba_checkpoint_dropped:
                frontier = n_tokens - 1
            for comp in self._components_tuple:
                comp.free_out_of_window_slots(req, frontier, insert_params)
        if effective_cache_len <= 0:
            for comp in self._components_tuple:
                comp.cleanup_after_caching_req(
                    req=req, is_finished=is_finished, insert_params=insert_params
                )
            return
        kv_indices = kv_indices_orig[:effective_cache_len]
        radix_key = radix_key.page_aligned(self.page_size)
        page_aligned_len = len(radix_key)
        values = kv_indices[:page_aligned_len].to(dtype=torch.int64, copy=True)
        insert_params.key = radix_key
        insert_params.value = values
        if insert_params.mamba_reuse_value is not None:
            insert_params = _PH_dc_replace(
                insert_params, mamba_value=insert_params.mamba_reuse_value
            )
        reuse_existing_mamba = False
        if self._mamba_host_only_checkpoint():
            mamba = self.components.get(_PH_ComponentType.MAMBA)
            if mamba is not None:
                reuse_existing_mamba = mamba.materialize_host_only_checkpoint(
                    insert_params, radix_key
                )
        if reuse_existing_mamba:
            insert_params.allow_missing_mamba = True
        try:
            with self._linker_offload_skip_prefix(req, full):
                result = self.insert(insert_params)
        finally:
            if reuse_existing_mamba:
                insert_params.allow_missing_mamba = False
        if result.rotation_tail_declined:
            for comp in self._components_tuple:
                comp.cleanup_after_caching_req(
                    req=req, is_finished=is_finished, insert_params=cleanup_params
                )
            return
        req.kv.record_insert(page_aligned_len, result.prefix_len)
        last_node = result.last_device_node
        if is_finished and page_aligned_len < req.bidir_prefix_len <= n_tokens:
            page_aligned_len, last_node = self._keep_bidir_state_block(
                req=req,
                token_ids=full,
                kv_indices=kv_indices_orig,
                insert_params=insert_params,
                page_aligned_len=page_aligned_len,
                last_node=last_node,
            )
        if (
            len(self._components_tuple) == 1
            and self._components_tuple[0].component_type
            == _PH_BASE_COMPONENT_TYPE
        ):
            prompt_key = _PH_RK.from_req(
                req, req.origin_input_ids, is_bigram=False
            ).page_aligned(self.page_size)
            if 0 < len(prompt_key) < len(radix_key):
                self.insert(
                    _PH_dc_replace(
                        insert_params,
                        key=prompt_key,
                        value=values[: len(prompt_key)],
                        prev_prefix_len=len(prompt_key),
                        inserted_len=len(prompt_key),
                        priority=min(
                            insert_params.priority + 1,
                            torch.iinfo(torch.int64).max,
                        ),
                    )
                )
        new_last_node = last_node
        new_indices = self.path_device_indices(new_last_node)
        new_prefix_len = result.prefix_len
        assert req.kv.cache_protected_len <= len(new_indices) + self.page_size - 1, (
            f"{req.kv.cache_protected_len=}, {len(new_indices)=}, {page_aligned_len=}"
        )
        assert (
            new_prefix_len <= len(new_indices) and len(new_indices) == page_aligned_len
        ), f"{new_prefix_len=}, {len(new_indices)=}, {page_aligned_len=}"
        self.req_to_token_pool.write(
            (req.kv.req_pool_idx, slice(req.kv.cache_protected_len, len(new_indices))),
            new_indices[req.kv.cache_protected_len :],
        )
        self.unlock(req.lock)
        req.lock = self.lock(
            new_last_node,
            skip_lock_components=(
                (self.slot_id(_PH_TREE_STATE),)
                if _PH_ENVS.SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK.get()
                and self.slot_id(_PH_TREE_STATE) is not None
                else ()
            ),
        )
        req.kv.protect_prefix(len(new_indices))
        req.last_node = new_last_node
        for comp in self._components_tuple:
            comp.cleanup_after_caching_req(
                req=req,
                is_finished=is_finished,
                insert_result=result,
                insert_params=cleanup_params,
            )
        if (
            is_finished
            and result.swa_branch_inserted
            and effective_cache_len < n_tokens
        ):
            self._checkpoint_into_tree(req, up_to=up_to, **kwargs)
            return
        if (
            not is_finished
            and result.swa_branch_inserted
            and effective_cache_len < n_tokens
            and up_to >= len(req.origin_input_ids)
        ):
            self.checkpoint_into_tree(req, up_to=up_to, **kwargs)

    _patch(_PH_URC, "_checkpoint_into_tree", _ph_checkpoint_into_tree)


def teardown():
    try:
        if _PC is not None and _PYNC_ORIG_AG is not None:
            _PC.all_gather = _PYNC_ORIG_AG
        if _PC is not None and _PYNC_ORIG_RS is not None:
            _PC.reduce_scatter = _PYNC_ORIG_RS
    except Exception:
        pass
    for obj, name, val in (
        (_mtp2, "gather_routed_mxfp8_varlen", _ORIG_VARLEN_MTP),
        (_rmg2, "gather_routed_mxfp8_varlen", _ORIG_VARLEN_RMG),
        (_ps.GroupCoordinator, "reduce_scatterv", _ORIG_RSV),
        (_ps.GroupCoordinator, "_maybe_aiter_reduce_scatter", _ORIG_RS),
        (_mt, "dp_gather_replicate", _ORIG_MT_GATHER),
        (_mt, "dp_gather_replicate_zero_pad", _ORIG_ZERO_PAD),
        (_dv2.DeepseekV2MoE, "forward", _ORIG_MOE_FORWARD),
        (_mtp, "routed_mxfp8_gather_applies", _ORIG_RMG_APPLIES),
        (_rmg, "_ENABLED", _ORIG_RMG_ENABLED),
        (_rmg, "_PREFILL_ENABLED", _ORIG_RMG_PREFILL),
        (_mxa, "gemm_a8w8_blockscale", _ORIG_GEMM),
    ):
        try:
            setattr(obj, name, val)
        except Exception:
            pass
    if _fm2 is not None:
        for name, val in (("fused_moe", _ORIG_FM3), ("get_2stage_cfgs", _ORIG_CFG3)):
            if val is not None:
                try:
                    setattr(_fm2, name, val)
                except Exception:
                    pass
    for _obj, _name, _val in list(_MOD_PATCHES):
        try:
            setattr(_obj, _name, _val)
        except Exception:
            pass
    try:
        _hfm.aiter_sparse_decode_fwd = _ORIG_SPARSE
    except Exception:
        pass
    try:
        if _dspark_mod is not None and _ORIG_PTLH_DSPARK is not None:
            _dspark_mod.project_through_lm_head = _ORIG_PTLH_DSPARK
        if _dv4d_mod is not None and _ORIG_PTLH_DV4D is not None:
            _dv4d_mod.project_through_lm_head = _ORIG_PTLH_DV4D
    except Exception:
        pass
    for _mod, _orig in list(_RSV_WRAPPED):
        try:
            _mod.dp_reduce_scatterv = _orig
        except Exception:
            pass
    _RSV_WRAPPED.clear()
    for name in ("_CACHE", "_PROXIES", "_SHUF", "_WPICK", "_SHAPE_WIN", "_PICK",
                 "_FAILED", "_FLUSH"):
        v = globals().get(name)
        if v is not None:
            try:
                v.clear()
            except Exception:
                pass
    for d in (_CARGS3, _PICK3, _LOG3):
        try:
            d.clear()
        except Exception:
            pass
    _RS["on"] = False
    _RSV2["on"] = False
    _RT3["on"] = False
    _RT3["meta"] = None
    if _A16_MOD is not None and _A16_ORIG is not None:
        try:
            _A16_MOD.gemm_a16w16 = _A16_ORIG
        except Exception:
            pass
    if _MSO_ORIG is not None:
        try:
            _aiter_pkg.moe_sorting_opus_get_workspace_size = _MSO_ORIG
        except Exception:
            pass
    for _d in (_WPICK_ID, _PK_WS, _A16_PICK, _MSO_CACHE):
        try:
            _d.clear()
        except Exception:
            pass
    for _k in list(_ENV_SAVED):
        try:
            if _ENV_SAVED[_k] is None:
                _os.environ.pop(_k, None)
            else:
                _os.environ[_k] = _ENV_SAVED[_k]
        except Exception:
            pass
    _ENV_SAVED.clear()
    if _sgenv is not None:
        try:
            _sgenv._frozen_reads = None
        except Exception:
            pass
    for _fns in _CACHE_CLEARERS.values():
        for _fn in _fns:
            try:
                _fn()
            except Exception:
                pass
    try:
        _gc2.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    except Exception:
        pass
