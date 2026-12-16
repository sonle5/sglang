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

_ORIG_RET = _mt.MoeRowTransport.return_output


def _return_output(self, hidden_states):
    prev = _RS["on"]
    _RS["on"] = bool(getattr(self, "_use_reduce_scatterv", False))
    try:
        return _ORIG_RET(self, hidden_states)
    finally:
        _RS["on"] = prev


_mt.MoeRowTransport.return_output = _return_output


# ---- a2 (#48): MXFP4 wire for the prefill MoE-input gatherv (replaces the MXFP8 one) ----
# e2m1 values packed two per byte (even element in the low nibble) with an e8m0 scale
# per 32 elements, a quarter of the bf16 bytes; dequantized into the bf16 global buffer.


@triton.jit
def _fp4_code(y):
    a = _tl.abs(y)
    m = _tl.where(a < 0.25, 0, _tl.where(a < 0.75, 1, _tl.where(a < 1.25, 2,
        _tl.where(a < 1.75, 3, _tl.where(a < 2.5, 4, _tl.where(a < 3.5, 5,
        _tl.where(a < 5.0, 6, 7)))))))
    return (m + _tl.where(y < 0, 8, 0)).to(_tl.uint8)


@triton.jit
def _fp4_quant_kernel(
    x_ptr, q_ptr, s_ptr, n_ptr, H: _tl.constexpr, G: _tl.constexpr,
    GB: _tl.constexpr,
):
    row = _tl.program_id(0).to(_tl.int64)
    real = row < _tl.load(n_ptr)
    g = _tl.program_id(1) * GB + _tl.arange(0, GB)
    j = _tl.arange(0, 16)
    gm = (g < G)[:, None]
    base = g[:, None] * 32 + 2 * j[None, :]
    xe = _tl.load(x_ptr + row * H + base, mask=gm & real, other=0.0).to(_tl.float32)
    xo = _tl.load(x_ptr + row * H + base + 1, mask=gm & real, other=0.0).to(_tl.float32)
    amax = _tl.maximum(_tl.max(_tl.abs(xe), axis=1), _tl.max(_tl.abs(xo), axis=1))
    e = _tl.ceil(_tl.log2(_tl.maximum(amax, 1e-30) / 6.0))
    e = _tl.minimum(_tl.maximum(e, -127.0), 127.0)
    inv = _tl.exp2(-e)
    lo = _fp4_code(xe * inv[:, None])
    hi = _fp4_code(xo * inv[:, None])
    byte = lo | (hi << 4)
    _tl.store(q_ptr + row * (H // 2) + g[:, None] * 16 + j[None, :], byte, mask=gm)
    _tl.store(s_ptr + row * G + g, (e + 127.0).to(_tl.uint8), mask=g < G)


@triton.jit
def _fp4_val(c):
    m = (c & 7).to(_tl.float32)
    mi = (c & 7).to(_tl.int32)
    big = (1.0 + (mi & 1).to(_tl.float32) * 0.5) * _tl.exp2(((mi >> 1) - 1).to(_tl.float32))
    v = _tl.where(mi < 2, m * 0.5, big)
    return _tl.where((c & 8) != 0, -v, v)


@triton.jit
def _fp4_dequant_kernel(
    q_ptr, s_ptr, out_ptr, H: _tl.constexpr, G: _tl.constexpr, BLOCK: _tl.constexpr
):
    row = _tl.program_id(0).to(_tl.int64)
    b = _tl.program_id(1) * BLOCK + _tl.arange(0, BLOCK)  # byte index in the row
    m = b < H // 2
    byte = _tl.load(q_ptr + row * (H // 2) + b, mask=m, other=0).to(_tl.int32)
    e = _tl.load(s_ptr + row * G + b // 16, mask=m, other=127).to(_tl.int32)
    sc = _tl.exp2((e - 127).to(_tl.float32))
    lo = _fp4_val(byte & 15) * sc
    hi = _fp4_val(byte >> 4) * sc
    _tl.store(out_ptr + row * H + 2 * b, lo.to(_tl.bfloat16), mask=m)
    _tl.store(out_ptr + row * H + 2 * b + 1, hi.to(_tl.bfloat16), mask=m)


def _fp4_gather(global_tokens, local_tokens, forward_batch, cp_shard_counts=None):
    sizes = _mx_gatherv_applies(
        global_tokens, local_tokens, forward_batch, cp_shard_counts
    )
    if sizes is None:
        return _ORIG_MT_GATHER(
            global_tokens, local_tokens, forward_batch, cp_shard_counts
        )
    _dpa._note_dp_gather_in_prefill_graph()
    hidden = global_tokens.shape[1]
    groups = hidden // 32
    slot = sizes[_dp_slot_in(sizes)]
    n = min(local_tokens.shape[0], slot)
    dev = global_tokens.device
    q = torch.empty((slot, hidden // 2), dtype=torch.uint8, device=dev)
    s = torch.empty((slot, groups), dtype=torch.uint8, device=dev)
    if slot > 0:
        src = local_tokens if local_tokens.is_contiguous() else local_tokens.contiguous()
        if src.shape[0] < slot:
            pad = src.new_zeros((slot, hidden))
            pad[:n].copy_(src[:n])
            src = pad
        n_t = torch.full((1,), n, dtype=torch.int32, device=dev)
        gb = 32
        _fp4_quant_kernel[(slot, triton.cdiv(groups, gb))](
            src, q, s, n_t, H=hidden, G=groups, GB=gb
        )
    g_q, g_s = get_parallel().tp_group.all_gatherv([q, s], sizes=sizes)
    total = global_tokens.shape[0]
    if total == 0:
        return
    block = 512
    _fp4_dequant_kernel[(total, triton.cdiv(hidden // 2, block))](
        g_q, g_s, global_tokens, H=hidden, G=groups, BLOCK=block
    )


_mt.dp_gather_replicate = _fp4_gather


# ---- a2 (#48): MXFP4 wire for the prefill reduce-scatterv's remote half too ----


@triton.jit
def _fp4_add_dequant_kernel(
    loc_ptr, q_ptr, s_ptr, out_ptr, H: _tl.constexpr, G: _tl.constexpr,
    BLOCK: _tl.constexpr,
):
    row = _tl.program_id(0).to(_tl.int64)
    b = _tl.program_id(1) * BLOCK + _tl.arange(0, BLOCK)
    m = b < H // 2
    byte = _tl.load(q_ptr + row * (H // 2) + b, mask=m, other=0).to(_tl.int32)
    e = _tl.load(s_ptr + row * G + b // 16, mask=m, other=127).to(_tl.int32)
    sc = _tl.exp2((e - 127).to(_tl.float32))
    l0 = _tl.load(loc_ptr + row * H + 2 * b, mask=m, other=0.0).to(_tl.float32)
    l1 = _tl.load(loc_ptr + row * H + 2 * b + 1, mask=m, other=0.0).to(_tl.float32)
    _tl.store(out_ptr + row * H + 2 * b, (l0 + _fp4_val(byte & 15) * sc).to(_tl.bfloat16), mask=m)
    _tl.store(out_ptr + row * H + 2 * b + 1, (l1 + _fp4_val(byte >> 4) * sc).to(_tl.bfloat16), mask=m)


def _reduce_scatterv_fp4(self, input_, output=None, sizes=None):
    if (
        not _RS["on"]
        or sizes is None
        or self.world_size != 2
        or len(sizes) != 2
        or input_.dtype != torch.bfloat16
        or input_.dim() != 2
        or input_.shape[1] % 32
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
    groups = hidden // 32
    if output is None:
        output = input_.new_empty((sizes[r], hidden))
    starts = [0, sizes[0]]
    mine = input_[starts[r] : starts[r] + sizes[r]]
    owed = input_[starts[peer] : starts[peer] + sizes[peer]]
    dev = input_.device
    q = torch.empty((sizes[peer], hidden // 2), dtype=torch.uint8, device=dev)
    s = torch.empty((sizes[peer], groups), dtype=torch.uint8, device=dev)
    if sizes[peer] > 0:
        n_t = torch.full((1,), sizes[peer], dtype=torch.int32, device=dev)
        gb = 32
        _fp4_quant_kernel[(sizes[peer], triton.cdiv(groups, gb))](
            owed, q, s, n_t, H=hidden, G=groups, GB=gb
        )
    xsizes = [sizes[1], sizes[0]]
    g_q, g_s = self.all_gatherv([q, s], sizes=xsizes)
    if sizes[r] == 0:
        return output
    off = xsizes[0] if peer == 1 else 0
    block = 512
    _fp4_add_dequant_kernel[(sizes[r], triton.cdiv(hidden // 2, block))](
        mine, g_q[off : off + sizes[r]], g_s[off : off + sizes[r]], output,
        H=hidden, G=groups, BLOCK=block,
    )
    return output


_ps.GroupCoordinator.reduce_scatterv = _reduce_scatterv_fp4


# ---- a2 (#48): both prefill legs on persistent, packed MXFP4 wire buffers ----
# Turn 9 (p4) OOMed on a 512 MiB attention allocation with 2.9 GiB reserved-but-free:
# the per-layer torch.empty of differently sized wire tensors fragments the caching
# allocator. Here each row is packed as [H/2 fp4 bytes | H/32 e8m0 bytes] in one uint8
# tensor, sent with ONE all_gatherv into a grow-only persistent output, so the wire
# path allocates nothing per layer once warmed to the largest batch.

_WB = {}


def _wbuf(name, rows, cols, dev):
    t = _WB.get(name)
    if t is None or t.shape[0] < rows or t.shape[1] != cols or t.device != dev:
        cap = max(rows, 1)
        if t is not None and t.shape[1] == cols:
            cap = max(cap, int(t.shape[0] * 1.5))
        cap = ((cap + 1023) // 1024) * 1024
        _WB.pop(name, None)
        t = torch.empty((cap, cols), dtype=torch.uint8, device=dev)
        _WB[name] = t
    return t[:rows]


@triton.jit
def _pk_quant_kernel(
    x_ptr, w_ptr, n_real, H: _tl.constexpr, G: _tl.constexpr, W: _tl.constexpr,
    GB: _tl.constexpr,
):
    row = _tl.program_id(0).to(_tl.int64)
    real = row < n_real
    g = _tl.program_id(1) * GB + _tl.arange(0, GB)
    j = _tl.arange(0, 16)
    gm = (g < G)[:, None]
    base = g[:, None] * 32 + 2 * j[None, :]
    xe = _tl.load(x_ptr + row * H + base, mask=gm & real, other=0.0).to(_tl.float32)
    xo = _tl.load(x_ptr + row * H + base + 1, mask=gm & real, other=0.0).to(_tl.float32)
    amax = _tl.maximum(_tl.max(_tl.abs(xe), axis=1), _tl.max(_tl.abs(xo), axis=1))
    e = _tl.ceil(_tl.log2(_tl.maximum(amax, 1e-30) / 6.0))
    e = _tl.minimum(_tl.maximum(e, -127.0), 127.0)
    inv = _tl.exp2(-e)
    byte = _fp4_code(xe * inv[:, None]) | (_fp4_code(xo * inv[:, None]) << 4)
    _tl.store(w_ptr + row * W + g[:, None] * 16 + j[None, :], byte, mask=gm)
    _tl.store(w_ptr + row * W + (H // 2) + g, (e + 127.0).to(_tl.uint8), mask=g < G)


@triton.jit
def _pk_dequant_kernel(
    w_ptr, loc_ptr, out_ptr, H: _tl.constexpr, G: _tl.constexpr, W: _tl.constexpr,
    ADD: _tl.constexpr, BLOCK: _tl.constexpr,
):
    row = _tl.program_id(0).to(_tl.int64)
    b = _tl.program_id(1) * BLOCK + _tl.arange(0, BLOCK)
    m = b < H // 2
    byte = _tl.load(w_ptr + row * W + b, mask=m, other=0).to(_tl.int32)
    e = _tl.load(w_ptr + row * W + (H // 2) + b // 16, mask=m, other=127).to(_tl.int32)
    sc = _tl.exp2((e - 127).to(_tl.float32))
    v0 = _fp4_val(byte & 15) * sc
    v1 = _fp4_val(byte >> 4) * sc
    if ADD:
        v0 += _tl.load(loc_ptr + row * H + 2 * b, mask=m, other=0.0).to(_tl.float32)
        v1 += _tl.load(loc_ptr + row * H + 2 * b + 1, mask=m, other=0.0).to(_tl.float32)
    _tl.store(out_ptr + row * H + 2 * b, v0.to(_tl.bfloat16), mask=m)
    _tl.store(out_ptr + row * H + 2 * b + 1, v1.to(_tl.bfloat16), mask=m)


def _pk_send(group, name, src, n_real, slot, sizes, hidden):
    """Quantize src[:n_real] (rows past it zero) into this rank's `slot` packed rows
    and all_gatherv every rank's rows (`sizes`) into a persistent buffer."""
    groups = hidden // 32
    w = hidden // 2 + groups
    dev = src.device
    mine = _wbuf(name + "_in", slot, w, dev)
    if slot > 0:
        _pk_quant_kernel[(slot, triton.cdiv(groups, 32))](
            src, mine, n_real, H=hidden, G=groups, W=w, GB=32
        )
    out = _wbuf(name + "_out", sum(sizes), w, dev)
    group.all_gatherv(mine, sizes=sizes, output=out)
    return out, w


def _pk_gather(global_tokens, local_tokens, forward_batch, cp_shard_counts=None):
    sizes = _mx_gatherv_applies(
        global_tokens, local_tokens, forward_batch, cp_shard_counts
    )
    if sizes is None:
        return _ORIG_MT_GATHER(
            global_tokens, local_tokens, forward_batch, cp_shard_counts
        )
    _dpa._note_dp_gather_in_prefill_graph()
    hidden = global_tokens.shape[1]
    slot = sizes[_dp_slot_in(sizes)]
    n = min(local_tokens.shape[0], slot)
    src = local_tokens if local_tokens.is_contiguous() else local_tokens.contiguous()
    if n == 0:
        src = global_tokens  # never read: every row is masked as padding
    out, w = _pk_send(
        get_parallel().tp_group, "g", src, n, slot, sizes, hidden
    )
    total = global_tokens.shape[0]
    if total:
        _pk_dequant_kernel[(total, triton.cdiv(hidden // 2, 512))](
            out, out, global_tokens, H=hidden, G=hidden // 32, W=w, ADD=False,
            BLOCK=512,
        )


def _pk_reduce_scatterv(self, input_, output=None, sizes=None):
    if (
        not _RS["on"]
        or sizes is None
        or self.world_size != 2
        or len(sizes) != 2
        or input_.dtype != torch.bfloat16
        or input_.dim() != 2
        or input_.shape[1] % 32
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
    if output is None:
        output = input_.new_empty((sizes[r], hidden))
    starts = [0, sizes[0]]
    mine = input_[starts[r] : starts[r] + sizes[r]]
    owed = input_[starts[peer] : starts[peer] + sizes[peer]]
    # entry k of the exchange is what rank k owes its peer: sized sizes[1 - k]
    xsizes = [sizes[1], sizes[0]]
    out, w = _pk_send(self, "rs", owed, sizes[peer], sizes[peer], xsizes, hidden)
    if sizes[r]:
        off = xsizes[0] if peer == 1 else 0
        _pk_dequant_kernel[(sizes[r], triton.cdiv(hidden // 2, 512))](
            out[off : off + sizes[r]], mine, output, H=hidden, G=hidden // 32, W=w,
            ADD=True, BLOCK=512,
        )
    return output


_mt.dp_gather_replicate = _pk_gather
_ps.GroupCoordinator.reduce_scatterv = _pk_reduce_scatterv


# ---- b2 (#48): runtime tune of aiter's FlyDSL gfx950 batched mxfp8 BMM pick ----
# wo_a (b=8) and the preshuffled dense linears (b=1) run FlyDSL's bmm_a8w8_mxscale
# with pick_bmm_kernel_name's untuned heuristic tile (aiter's dsv41 tuned table has
# gfx1250 rows only). At the first eager call per (shape, M bucket) with M <= 512,
# outside graph capture, a coordinate search over tile / waves / stages / split-K /
# B options is timed in-graph with the MALL flushed, on synthetic operands of the
# same shape; a config replaces the heuristic only if it is >=7% faster and its
# output on those operands matches the heuristic's to fp32-sum-order noise. Graph
# capture then records the pick. Larger M (prefill) keeps the heuristic.

try:
    import aiter.ops.flydsl.batched_gemm_a8w8_gfx950 as _bg

    _BG_ORIG_PICK = getattr(_bg, "_b2_orig_pick", None) or _bg.pick_bmm_kernel_name
    _bg._b2_orig_pick = _BG_ORIG_PICK
    _BG_RUN = _bg.run_bmm_a8w8_mxfp8_gfx950
except Exception as _e:  # pragma: no cover
    _bg = None
    _DIAG["errors"]["b2_import"] = [repr(_e)]

_BT_MAX_M = 512
_BT_BUCKETS = (16, 32, 48, 64, 80, 96, 128, 160, 192, 256, 320, 384, 512)
_BT_PICK = {}  # (b, n, k, scale_args, bucket) -> name
_BT_TOP = {}  # (b, n, k, scale_args) -> shortlist from the first full search
_BT_DIAG = {}
_BT_BAD = set()


def _bt_dump():
    try:
        root = _os.environ.get("NEXUS_COMPILER_ENGINE_CONTROL_DIR")
        if root:
            with open(_os.path.join(root, f"b2_bmmtune_{_os.getpid()}.json"), "w") as f:
                _json.dump(_BT_DIAG, f, default=str)
    except Exception:
        pass


def _bt_bucket(m):
    for b in _BT_BUCKETS:
        if m <= b:
            return b
    return None


def _bt_operands(b, m, n, k, sa):
    xk, wn, wk, _xt = sa
    dev = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=dev)
    g.manual_seed(1234)
    f8 = torch.float8_e4m3fn
    xq = (torch.randn((m, b, k), device=dev, generator=g) * 0.5).to(f8)
    wq = (torch.randn((b, n, k), device=dev, generator=g) * 0.5).to(f8)
    xs = torch.randint(123, 131, (m, b, k // xk), device=dev, generator=g, dtype=torch.int32).to(torch.uint8)
    wrows = n if wn == 1 else n // wn
    ws = torch.randint(123, 131, (b, wrows, k // wk), device=dev, generator=g, dtype=torch.int32).to(torch.uint8)
    return xq, wq, xs, ws


def _bt_runner(ops, name, xt):
    xq, wq, xs, ws = ops
    m, b, _ = xq.shape
    out = torch.empty((m, b, wq.shape[1]), dtype=torch.bfloat16, device=xq.device)

    def run():
        _BG_RUN(xq, wq, xs, ws, out, kernel_name=name, x_scale_transposed=xt)

    return run, out


def _bt_neighbors(cfg, m):
    """One-coordinate moves around cfg."""
    out = []
    def mv(**kw):
        c = dict(cfg)
        c.update(kw)
        out.append(c)
    for tm in (16, 32, 48, 64, 96, 128):
        if tm != cfg["tile_m"] and tm <= max(16, -(-m // 16) * 16 + 16):
            for mw in (1, 2, 4):
                if tm % (mw * 16) == 0 and cfg["n_warp"] * mw in (2, 4):
                    mv(tile_m=tm, m_warp=mw)
    for tn in (32, 64, 128, 256):
        if tn != cfg["tile_n"]:
            for nw in (1, 2, 4):
                if tn % (nw * 16) == 0 and cfg["m_warp"] * nw in (2, 4):
                    mv(tile_n=tn, n_warp=nw)
    for tk in (128, 256, 512):
        if tk != cfg["tile_k"]:
            mv(tile_k=tk)
    for nb in (2, 3, 4, 5, 6):
        if nb != cfg["num_buffers"]:
            mv(num_buffers=nb)
    for s in (1, 2, 4, 8, 16):
        if s != cfg["splits"]:
            mv(splits=s, xcd_order=False if s > 1 else cfg["xcd_order"], xcd_swizzle=0 if s > 1 else cfg["xcd_swizzle"])
    mv(b_nt=not cfg["b_nt"])
    if cfg["b_direct"]:
        mv(b_direct=False, b_ahead=1)
    else:
        for ba in (1, 2):
            if ba <= cfg["num_buffers"] - 1:
                mv(b_direct=True, b_ahead=ba)
    if cfg["splits"] == 1:
        mv(xcd_order=not cfg["xcd_order"], xcd_swizzle=0)
    mv(scale_preload=not cfg["scale_preload"])
    return out


def _bt_search(b, m, n, k, sa, base_name):
    xk, wn, wk, xt = sa
    scale_args = {"x_scale_k": xk, "w_scale_n": wn, "w_scale_k": wk, "x_scale_transposed": xt}
    runs = lambda c: _bg.bmm_config_runs(b, n, k, scale_args, c)
    ops = _bt_operands(b, m, n, k, sa)
    base_run, base_out = _bt_runner(ops, base_name, xt)
    base_run()
    ref = base_out.float().clone()
    scale = ref.abs().max().item() + 1e-6
    times = {}

    def measure(name):
        if name in times:
            return times[name]
        t = None
        try:
            run, out = _bt_runner(ops, name, xt)
            run()
            torch.cuda.synchronize()
            err = (out.float() - ref).abs().max().item() / scale
            if err <= 2e-2:
                t = _time(run)
            else:
                _BT_BAD.add(name)
        except Exception as e:
            _BT_DIAG.setdefault("errors", {})[name] = repr(e)[:300]
        times[name] = t
        return t

    t_base = measure(base_name)
    key = (b, n, k, sa)
    top = _BT_TOP.get(key)
    if top is None:
        best_name, best_t = base_name, t_base
        cfg = _bg.parse_bmm_kernel_name(base_name)
        evals = 0
        for _round in range(2):
            improved = False
            for c in _bt_neighbors(cfg, m):
                if evals >= 28:
                    break
                if not runs(c):
                    continue
                try:
                    name = _bg.bmm_kernel_name(**c)
                except Exception:
                    continue
                if _bg.parse_bmm_kernel_name(name) is None or name in times:
                    continue
                evals += 1
                t = measure(name)
                if t is not None and (best_t is None or t < best_t):
                    best_name, best_t, cfg = name, t, c
                    improved = True
            if not improved:
                break
        ranked = sorted((v, n_) for n_, v in times.items() if v is not None)
        _BT_TOP[key] = [n_ for _, n_ in ranked[:6]]
    else:
        for name in top:
            measure(name)
    ranked = sorted((v, n_) for n_, v in times.items() if v is not None)
    pick = base_name
    if ranked and t_base is not None and ranked[0][0] < 0.93 * t_base:
        pick = ranked[0][1]
    _BT_DIAG[str((b, m, n, k, sa))] = {
        "base": [base_name, None if t_base is None else round(t_base * 1000, 2)],
        "pick": pick,
        "top": [[n_, round(v * 1000, 2)] for v, n_ in ranked[:5]],
        "evals": len(times),
    }
    _bt_dump()
    del ops
    return pick


def _bt_pick(b, m, n, k, x_scale_k=32, w_scale_n=32, w_scale_k=32, x_scale_transposed=False):
    base = _BG_ORIG_PICK(b, m, n, k, x_scale_k, w_scale_n, w_scale_k, x_scale_transposed)
    cnt = _BT_DIAG.setdefault("calls", {})
    ck = str((b, m, n, k, bool(torch.cuda.is_current_stream_capturing())))
    first = ck not in cnt
    cnt[ck] = cnt.get(ck, 0) + 1
    if first:
        _bt_dump()
    if m > _BT_MAX_M:
        return base
    sa = (x_scale_k, w_scale_n, w_scale_k, bool(x_scale_transposed))
    bucket = _bt_bucket(m)
    key = (b, n, k, sa, bucket)
    hit = _BT_PICK.get(key)
    if hit is not None:
        return hit
    if torch.cuda.is_current_stream_capturing():
        return base
    try:
        pick = _bt_search(b, m, n, k, sa, base)
    except Exception:
        _BT_DIAG.setdefault("search_errors", []).append(_tb.format_exc()[-1500:])
        _bt_dump()
        pick = base
    _BT_PICK[key] = pick
    return pick


if _bg is not None:
    _bg.pick_bmm_kernel_name = _bt_pick


# Decode BMMs are only ever called inside graph capture, so tune eagerly here, at
# load, for the shapes known up front: wo_a, [8, 1024, 4096] with 32x32 blocks.
_BT_PRETUNE = [((8, 1024, 4096), (32, 32, 32, False))]
_BT_PRE_M = (16, 32, 48, 64, 80, 96, 128, 160, 192, 256, 320)


def _bt_pretune():
    if _bg is None or not torch.cuda.is_available():
        return
    for (b, n, k), sa in _BT_PRETUNE:
        for m in _BT_PRE_M:
            key = (b, n, k, sa, _bt_bucket(m))
            if key in _BT_PICK:
                continue
            try:
                base = _BG_ORIG_PICK(b, m, n, k, *sa)
                _BT_PICK[key] = _bt_search(b, m, n, k, sa, base)
            except Exception:
                _BT_DIAG.setdefault("search_errors", []).append(_tb.format_exc()[-1500:])
    torch.cuda.synchronize()
    _bt_dump()


try:
    if not torch.cuda.is_current_stream_capturing():
        _bt_pretune()
except Exception:
    _BT_DIAG.setdefault("search_errors", []).append(_tb.format_exc()[-1500:])
    _bt_dump()
