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
    na = max(n, 1)
    q = torch.empty((na, hidden), dtype=_adtypes2.fp8, device=device)
    s = torch.empty((na, groups), dtype=torch.uint8, device=device)
    ids = torch.empty((na, topk), dtype=torch.int32, device=device)
    weights = torch.empty((na, topk), dtype=torch.float32, device=device)
    if n > 0:
        x = local[:n].contiguous()
        from sglang.srt.models.deepseek_common.amd import deepseek_v2_hip_moe as _hipm2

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
        _dpgq2(q, x, s.view(_adtypes2.fp8_e8m0), 32, shuffle_scale=False)
    packed_local = torch.empty((slot, row_bytes), dtype=torch.uint8, device=device)
    if slot > 0:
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
    g_packed = get_parallel().tp_group.all_gatherv(packed_local, sizes=sizes)[0]
    total = g_packed.shape[0]
    hidden_q = torch.empty((total, hidden), dtype=_adtypes2.fp8, device=device)
    scale = torch.empty((total, groups), dtype=torch.uint8, device=device)
    g_ids = torch.empty((total, topk), dtype=torch.int32, device=device)
    g_weights = torch.empty((total, topk), dtype=torch.float32, device=device)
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
    row = hidden + 4 * groups
    if output is None:
        output = input_.new_empty((sizes[r], hidden))
    starts = [0, sizes[0]]
    mine = input_[starts[r] : starts[r] + sizes[r]]
    owed = input_[starts[peer] : starts[peer] + sizes[peer]]
    dev = input_.device
    packed = torch.empty((sizes[peer], row), dtype=torch.uint8, device=dev)
    if sizes[peer] > 0:
        gb = 32
        _rs2_pack_kernel[(sizes[peer], triton.cdiv(groups, gb))](
            owed,
            packed,
            packed.view(torch.float32),
            H=hidden, G=groups, ROW=row, GB=gb,
        )
    xsizes = [sizes[1], sizes[0]]
    g = self.all_gatherv(packed, sizes=xsizes)[0]
    if sizes[r] == 0:
        return output
    off = xsizes[0] if peer == 1 else 0
    block = 1024
    _rs2_add_kernel[(sizes[r], triton.cdiv(hidden, block))](
        mine,
        g,
        g.view(torch.float32),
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
        H, TOPK, BLOCK = 5120, 6, 1024
        G = H // 32
        ROW = (H + G + 8 * TOPK + 15) // 16 * 16
        RS_ROW = H + 4 * G
        rows = 4
        dev = _t.device("cuda")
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
        _t.cuda.synchronize()
    except Exception:
        pass


_a3_prewarm()

def teardown():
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
    for _k in list(_ENV_SAVED):
        try:
            if _ENV_SAVED[_k] is None:
                _os.environ.pop(_k, None)
            else:
                _os.environ[_k] = _ENV_SAVED[_k]
        except Exception:
            pass
    _ENV_SAVED.clear()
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
