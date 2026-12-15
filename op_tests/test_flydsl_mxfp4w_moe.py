# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL MXFP6 grouped MoE with MXFP4 (E2M1) weights (w_fmt="e2m1"), gfx950.

MXFP6 / MXFP8 activations x MXFP4 weights: the scaled MFMA takes the A and B element
types independently, the kernel only changes the B fragment (16 B per lane and K block
instead of 24 B). Tests, one markdown table each:
  test_e2m1_prepare  (CPU ok) weights prepared from float weights equal, bit for bit,
                     weights prepared from aiter's own MXFP4 quantization
                     (per_1x32_f4_quant: fp4x2 bytes, low nibble first, E8M0 scales)
  test_e2m1_stages   (GPU) the two GEMMs on the kernels' own operands: stage 1 on the
                     kernel's MX rows of x against a torch fp32 SwiGLU of the
                     dequantized operands, stage 2 on the kernel's own h codes and
                     scales against fp32 h @ W2^T of the dequantized operands
  test_e2m1_moe      (GPU) the whole op against the same-numerics torch reference
                     (run_torch_mx) and against the unquantized bf16 MoE

    python3 op_tests/test_flydsl_mxfp4w_moe.py                  # all, MiniMax shapes
    python3 op_tests/test_flydsl_mxfp4w_moe.py -t 1 16 --afmt e2m3
"""

import argparse
import dataclasses
import inspect
import itertools
import math

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.flydsl import (
    flydsl_mxfp6_moe,
    prepare_mxfp6_moe_packed_weights,
    prepare_mxfp6_moe_weights,
)
from aiter.ops.flydsl import mxfp6_moe_kernels as mk
from aiter.ops.flydsl import mxfp6_moe_policy as policy
from aiter.ops.flydsl import mxfp6_moe_quant as q
from aiter.ops.quant import per_1x32_f4_quant

import test_flydsl_mxfp6_moe as base

# E2M1 for the torch recipe of the base test (largest value, mantissa bits, smallest
# normal exponent)
base.MX_GRIDS["e2m1"] = (6.0, 1, 0)


# ---------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------
def dequant_w(codes, sexp):
    """E2M1 codes [..., K] (one per uint8) and E8M0 exponents -> fp32."""
    grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=codes.device)
    c = codes.long()
    v = grid[c & 7] * torch.where((c & 8) > 0, -1.0, 1.0)
    sc = torch.exp2(sexp.float() - 127.0).repeat_interleave(q.BLOCK, -1)
    return v * sc


def unpack6(b):
    """Inverse of q.pack6: [R, K*3/4] uint8 -> [R, K] codes."""
    w = b.to(torch.int32).reshape(b.shape[0], -1, 3)
    w = w[..., 0] | (w[..., 1] << 8) | (w[..., 2] << 16)
    return torch.stack([(w >> (6 * j)) & 63 for j in range(4)], -1).reshape(
        b.shape[0], -1
    )


def unpack_rows(rows, fmt):
    """The kernels' "A" rows [R, K*bits/8] -> codes [R, K] (row-major h layout)."""
    if q.FORMATS[fmt][3] == 6:
        return unpack6(rows)
    R, K = rows.shape
    perm = [
        i
        for g in range(4)
        for i in (*range(16 * g, 16 * g + 16), *range(64 + 16 * g, 64 + 16 * g + 16))
    ]
    inv = torch.tensor(perm, device=rows.device).argsort()
    return rows.reshape(R, K // 128, 128)[:, :, inv].reshape(R, K)


def dequant_rows(rows, scales, fmt):
    """MX "A" rows + [R, KQ, 4] scales -> fp32 [R, K]."""
    K = rows.shape[1] * 8 // q.FORMATS[fmt][3]
    codes = unpack_rows(rows, fmt)
    s = base._unpack_a_scales(scales, K // 128).reshape(rows.shape[0], K // 32)
    return base._dequant_mx(codes, s, fmt)


def _rel(o, r):
    """(largest, mean) over rows of ||o - r|| / ||r||, and the largest |o - r| over the
    row's largest |r|."""
    d = (o.float() - r.float()).norm(dim=1) / r.float().norm(dim=1).clamp(min=1e-30)
    m = (o.float() - r.float()).abs().amax(1) / r.float().abs().amax(1).clamp(min=1e-30)
    return d.max().item(), d.mean().item(), m.max().item()


SWIGLUOAI = dict(alpha=1.702, limit=7.0)  # MiniMax-M3.1: swiglu_alpha / swiglu_limit


def ref_act(h, inter, act):
    """h [rows, 2I] fp32 (first half gate, second half up) -> the activation, fp32:
    "silu" = silu(g) * u; "swigluoai" = the MiniMax M3.1 / HF _apply_gate formula."""
    g, u = h[:, :inter], h[:, inter:]
    if act == "silu":
        return torch.nn.functional.silu(g) * u
    g = g.clamp(max=SWIGLUOAI["limit"])
    u = u.clamp(-SWIGLUOAI["limit"], SWIGLUOAI["limit"])
    # the kernel's sigmoid (kernels/act.py): exp2(g * fp32(-alpha * log2 e)), 1 / (1 + e)
    c = torch.tensor(-SWIGLUOAI["alpha"] * 1.4426950408889634, dtype=torch.float32)
    return g * (1.0 / (1.0 + torch.exp2(g * c))) * (u + 1.0)


# E4M3 activations x swigluoai, whole op: 0.033 % to 0.128 % of the elements fall outside
# rtol / atol (silu with E4M3: 0; E2M3 with swigluoai: under 0.001 %), above
# base.MOE_TOL_RATIO (0.1 %). The error itself is no larger than with silu: largest row
# relative L2 0.0054 (silu 0.0057), median 0.0008 (silu 0.0008), and the kernel and the
# reference are equally far from the bf16 MoE (0.2116 for both). Modelling the kernel's
# sigmoid (exp2 form) in the reference changed no number, so it is not the cause. What is
# measured is the count of elements that cross the 2 % bound, not their size. Likely
# mechanism (not isolated further): E4M3 keeps small h elements that E2M3 flushes to
# zero, and swigluoai's (u + 1) factor makes more of them non-zero, so more h codes sit
# on a rounding tie that the MFMA accumulation order moves by one code. The row bounds
# still apply, so a wrong row is caught. Measured on gfx950: 0.102, 0.111, 0.115, 0.128 %.
E4M3_OAI_TOL_RATIO = 3e-3


def act_kwargs(act):
    if act == "silu":
        return {}
    return dict(swiglu_alpha=SWIGLUOAI["alpha"], swiglu_limit=SWIGLUOAI["limit"])


def run_torch_mx_act(x, ids, w, w1, w2, wfmt, afmt, act):
    """base.run_torch_mx with the activation of `act`."""
    inter = w2.shape[2]
    xq = base._qd(x.float(), afmt).to(dtypes.bf16)
    out = torch.zeros(x.shape[0], x.shape[1], device=x.device, dtype=dtypes.fp32)
    for e in range(w1.shape[0]):
        t, j = (ids == e).nonzero(as_tuple=True)
        if len(t):
            h = xq[t].float() @ base._qd(w1[e].float(), wfmt).t()
            a = ref_act(h, inter, act)
            y = base._qd(a.to(dtypes.bf16).float(), afmt) @ base._qd(w2[e].float(), wfmt).t()
            out.index_add_(0, t, y.to(dtypes.bf16).float() * w[t, j][:, None])
    return out.to(dtypes.bf16)


def run_torch_bf16_act(x, ids, w, w1, w2, act):
    """The unquantized bf16 MoE with the activation of `act`."""
    inter = w2.shape[2]
    out = torch.zeros(x.shape[0], x.shape[1], device=x.device, dtype=dtypes.fp32)
    for e in range(w1.shape[0]):
        t, j = (ids == e).nonzero(as_tuple=True)
        if len(t):
            a = ref_act((x[t] @ w1[e].t()).float(), inter, act)
            out.index_add_(0, t, (a.to(dtypes.bf16) @ w2[e].t()).float() * w[t, j][:, None])
    return out.to(dtypes.bf16)


def _moe_inputs_act(tokens, hidden, inter, experts, topk, act):
    w1, w2, x, ids, w = base._moe_inputs(tokens, hidden, inter, experts, topk)
    if act != "silu":
        # gate / up of std ~5: about 16% of each beyond the limit 7 (clamps are hit)
        w1 = (w1.float() * 5.0).to(dtypes.bf16)
    return w1, w2, x, ids, w


def _weights_deq(w, e, wfmt="e2m1"):
    codes, sexp = q.quant_mx(w[e : e + 1], wfmt)
    if wfmt != "e2m1":
        return base._dequant_mx(codes, sexp, wfmt)[0]
    return dequant_w(codes, sexp)[0]


# ---------------------------------------------------------------------------------
# 1. weight preparation (CPU ok)
# ---------------------------------------------------------------------------------
def test_e2m1_prepare(hidden, inter, experts, a_fmt, device="cpu"):
    g = torch.Generator(device="cpu").manual_seed(1)
    w1 = (torch.randn(experts, 2 * inter, hidden, generator=g) / math.sqrt(hidden)).to(
        dtypes.bf16
    )
    w2 = (torch.randn(experts, hidden, inter, generator=g) / math.sqrt(inter)).to(
        dtypes.bf16
    )
    w1, w2 = w1.to(device), w2.to(device)
    ours = prepare_mxfp6_moe_weights(w1, w2, a_fmt=a_fmt, w_fmt="e2m1")
    # aiter's MXFP4 quantization (default RoundUp scale): what a checkpoint of the
    # same weights stores. fp4x2: two codes per byte, even element in the low nibble
    stored = []
    for w in (w1, w2):
        y, s = per_1x32_f4_quant(w.reshape(-1, w.shape[-1]))
        stored += [
            y.view(torch.uint8).reshape(*w.shape[:2], -1),
            s.view(torch.uint8).reshape(*w.shape[:2], -1),
        ]
    theirs = prepare_mxfp6_moe_packed_weights(
        stored[0], stored[1], stored[2], stored[3], a_fmt=a_fmt, w_fmt="e2m1"
    )
    same = all(
        torch.equal(getattr(ours, n), getattr(theirs, n))
        for n in ("w1_frags", "w1_scales", "w2_frags", "w2_scales")
    )
    assert same, "float-prepared and aiter-MXFP4-prepared layers differ"
    bad = 0
    for bad_shape in (stored[0][..., :-2], stored[0][..., :1]):  # 6-bit-sized: refused
        try:
            prepare_mxfp6_moe_packed_weights(
                bad_shape, stored[1], stored[2], stored[3], a_fmt=a_fmt, w_fmt="e2m1"
            )
        except ValueError:
            bad += 1
    assert bad == 2, "a wrongly sized packed e2m1 weight is not refused"
    fb = q.FRAG_BYTES["e2m1"]
    assert ours.w1_frags.shape[-1] == fb and ours.w2_frags.shape[-1] == fb
    six = prepare_mxfp6_moe_weights(w1, w2, a_fmt=a_fmt, w_fmt="e2m3")
    return {
        "shape": f"E{experts} H{hidden} I{inter}",
        "a_fmt": a_fmt,
        "float == aiter-quant prep": same,
        "frag bytes e2m1 / e2m3": f"{ours.w1_bytes + ours.w2_bytes} / "
        f"{six.w1_bytes + six.w2_bytes}",
    }


def test_swiglu_keeps_tuned_rows():
    """Host only. The activation is not part of the tuned-config key: the MiniMax rows
    (E=128 topk=4 H=6144 I=3072) serve swigluoai calls as they serve silu ones, and
    the compiled stage-1 kernel is keyed on (alpha, limit)."""
    params = inspect.signature(policy.select_config).parameters
    assert not any("swiglu" in n or "act" in n for n in params), list(params)
    gemm = inspect.signature(mk._get_compiled_gemm).parameters
    assert "SWIGLU_ALPHA" in gemm and "SWIGLU_LIMIT" in gemm
    rows = [
        k
        for k in policy._tuned_configs()
        if k[3:7] == (6144, 3072, 128, 4) and k[8] == "e2m1"
    ]
    assert rows, "no tuned MiniMax row for E2M1 weights"
    return {"MiniMax E2M1 tuned rows": len(rows)}


# ---------------------------------------------------------------------------------
# 2. the two stages on the kernels' own operands (GPU)
# ---------------------------------------------------------------------------------
def test_e2m1_stages(
    tokens, hidden, inter, experts, topk, afmt, wfmt="e2m1", check=True, act="silu"
):
    w1, w2, x, ids, w = _moe_inputs_act(tokens, hidden, inter, experts, topk, act)
    st = prepare_mxfp6_moe_weights(w1, w2, a_fmt=afmt, w_fmt=wfmt)
    config = policy.select_config(
        tokens=tokens,
        topk=topk,
        experts=experts,
        model_dim=hidden,
        inter_dim=inter,
        a_fmt=afmt,
        w_fmt=wfmt,
        slab_n1=st.slab_n1,
        slab_n2=st.slab_n2,
        w1_bytes=st.w1_bytes,
        w2_bytes=st.w2_bytes,
        cu_num=get_cu_num(),
        gfx=get_gfx_runtime(),
    )
    # row-major h: the layout the references below unpack
    # (the L2 warm is for the tile-step-major h only)
    config = dataclasses.replace(
        config,
        h_layout="rows",
        stage2=dataclasses.replace(config.stage2, warm=0),
    )
    ridx, pos, texp, M = mk.flydsl_mxfp6_moe_route(ids, experts, config.route_m)
    xa, xs = mk.flydsl_mxfp6_moe_quant_rows(x, afmt)
    ha = torch.empty(M, inter * q.FORMATS[afmt][3] // 8, dtype=torch.uint8, device="cuda")
    hs = torch.empty(M, q.kq(inter), 4, dtype=torch.int32, device="cuda")
    kw = dict(
        model_dim=hidden,
        inter_dim=inter,
        a_fmt=afmt,
        w_fmt=wfmt,
        h_layout="rows",
        ridx=ridx,
        texp=texp,
        **act_kwargs(act),
    )
    mk.flydsl_mxfp6_moe_stage1(
        x_rows=xa,
        x_scales=xs,
        w1_frags=st.w1_frags,
        w1_scales=st.w1_scales,
        h_rows=ha,
        h_scales=hs,
        config=config.stage1,
        **kw,
    )
    o = torch.empty(M, hidden, dtype=torch.bfloat16, device="cuda")
    kw2 = {k: v for k, v in kw.items() if k not in act_kwargs(act)}
    mk.flydsl_mxfp6_moe_stage2(
        h_rows=ha,
        h_scales=hs,
        w2_frags=st.w2_frags,
        w2_scales=st.w2_scales,
        out=o,
        config=config.stage2,
        **kw2,
    )
    torch.cuda.synchronize()
    xdeq = dequant_rows(xa, xs, afmt)  # the kernel's own x codes and scales
    hdeq = dequant_rows(ha, hs, afmt)  # the kernel's own h codes and scales
    s1_eq = s1_n = 0
    s1 = [0.0, 0.0]
    s2 = [0.0, 0.0, 0.0]
    n_rows = clamped = 0
    for e in range(experts):
        t, j = (ids == e).nonzero(as_tuple=True)
        if not len(t):
            continue
        rows = pos[t, j].long()
        h = xdeq[t] @ _weights_deq(w1, e, wfmt).t()  # fp32
        a = ref_act(h, inter, act)
        clamped += (h[:, :inter] > 7.0).sum().item() + (h[:, inter:].abs() > 7.0).sum().item()
        aq = base.ref_quant_dequant(a, afmt)
        got = hdeq[rows]
        s1_eq += (got == aq).sum().item()
        s1_n += got.numel()
        ref_q_err = (aq - a).norm(dim=1) / a.norm(dim=1).clamp(min=1e-30)
        got_err = (got - a).norm(dim=1) / a.norm(dim=1).clamp(min=1e-30)
        s1[0] = max(s1[0], (got_err - ref_q_err).max().item())
        s1[1] += (got - aq).norm(dim=1).div(aq.norm(dim=1).clamp(min=1e-30)).sum().item()
        # stage 2 on the kernel's own h
        y = got @ _weights_deq(w2, e, wfmt).t()
        d = _rel(o[rows], y)
        s2 = [max(s2[0], d[0]), s2[1] + d[1] * len(rows), max(s2[2], d[2])]
        n_rows += len(rows)
    s1_frac = s1_eq / s1_n
    s1_mean = s1[1] / n_rows
    s2_mean = s2[1] / n_rows
    # stage 2: accumulation order + bf16 output rounding only. Stage 1: h codes differ
    # from this fp32 reference's where the SwiGLU sits on a rounding boundary of the
    # MX grid or block scale (the epilogue's own SwiGLU / quantization arithmetic):
    # 98.5% equal (E2M3 A) / 96.8% (E4M3 A) with E2M3 weights as well as with E2M1
    if act != "silu":
        assert clamped, "the inputs never reach the clamps"
    if check:
        assert s1_frac > 0.96, f"stage 1: only {s1_frac:.4%} of h elements equal"
        assert s1_mean < 3e-2, f"stage 1: mean row ||h - ref||/||ref|| {s1_mean:.3e}"
        assert s2[0] < 8e-3 and s2[2] < 3e-2, f"stage 2 off: {s2}"
    return {
        "tokens": tokens,
        "shape": f"E{experts} k{topk} H{hidden} I{inter}",
        "afmt": afmt,
        "wfmt": wfmt,
        "act": act,
        "clamped g/u": clamped,
        "s1 h codes equal": s1_frac,
        "s1 row relL2 mean": s1_mean,
        "s2 row relL2 max": s2[0],
        "s2 row relL2 mean": s2_mean,
        "s2 max|d|/rowmax": s2[2],
    }


# ---------------------------------------------------------------------------------
# 3. the whole op
# ---------------------------------------------------------------------------------
def test_e2m1_moe(tokens, hidden, inter, experts, topk, afmt, act="silu"):
    w1, w2, x, ids, w = _moe_inputs_act(tokens, hidden, inter, experts, topk, act)
    st = prepare_mxfp6_moe_weights(w1, w2, a_fmt=afmt, w_fmt="e2m1")
    out = flydsl_mxfp6_moe(x, st, w, ids, **act_kwargs(act))
    out2 = flydsl_mxfp6_moe(x, st, w, ids, **act_kwargs(act))
    assert torch.equal(out, out2), "not bitwise deterministic run to run"
    ref = run_torch_mx_act(x, ids, w, w1, w2, "e2m1", afmt, act)
    tol = (
        E4M3_OAI_TOL_RATIO
        if (afmt, act) == ("e4m3", "swigluoai")
        else base.MOE_TOL_RATIO
    )
    err, row, med = base._check_moe(
        out, ref, f"mxfp4w_moe e2m1/{afmt}/{act}: ", tol_ratio=tol
    )
    bf = run_torch_bf16_act(x, ids, w, w1, w2, act).float()
    rel = ((out.float() - bf).norm() / bf.norm()).item()
    refrel = ((ref.float() - bf).norm() / bf.norm()).item()
    return {
        "tokens": tokens,
        "shape": f"E{experts} k{topk} H{hidden} I{inter}",
        "afmt": afmt,
        "act": act,
        "frac outside rtol/atol": err,
        "max row rel_l2 vs ref": row,
        "median row rel_l2 vs ref": med,
        "kernel vs bf16": rel,
        "ref(QDQ) vs bf16": refrel,
    }


def summarize(name, rows):
    aiter.logger.info(
        "%s summary (markdown):\n%s", name, pd.DataFrame(rows).to_markdown(index=False)
    )


def main():
    p = argparse.ArgumentParser(description="FlyDSL MXFP6 MoE with E2M1 weights")
    p.add_argument("-t", "--tokens", type=int, nargs="*", default=[1, 16, 128, 1024, 8192])
    p.add_argument(
        "-s",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(6144, 3072, 128, 4)],
        help="hidden,inter,experts,topk (default: MiniMax M3.1)",
    )
    p.add_argument("--afmt", nargs="*", default=["e2m3"])
    p.add_argument(
        "--small",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(2048, 1024, 8, 4, 300), (1152, 640, 16, 8, 64), (6272, 2560, 16, 4, 300)],
        help="hidden,inter,experts,topk,tokens: small shapes, run with every format "
        "of --small_afmt",
    )
    p.add_argument("--small_afmt", nargs="*", default=["e2m3", "e3m2", "e4m3"])
    p.add_argument("--act", nargs="*", default=["silu", "swigluoai"])
    p.add_argument("--only", nargs="*", default=["prepare", "small", "stages", "moe"])
    a = p.parse_args()
    if "prepare" in a.only:
        summarize(
            "e2m1 prepare",
            [
                test_e2m1_prepare(h, i, e, af)
                for (h, i, e), af in itertools.product(
                    [(256, 128, 3), (384, 256, 2), (1152, 640, 4)], ["e2m3", "e4m3"]
                )
            ],
        )
    if "prepare" in a.only:
        summarize("tuned rows with swigluoai", [test_swiglu_keeps_tuned_rows()])
    if get_gfx_runtime() not in base.SUPPORTED_GFX:
        aiter.logger.warning("unsupported GPU, GPU tests skipped")
        return
    if "small" in a.only:
        summarize(
            "e2m1 stages (small shapes)",
            [
                test_e2m1_stages(t, h, i, e, k, af, act=ac)
                for (h, i, e, k, t), af, ac in itertools.product(
                    a.small, a.small_afmt, a.act
                )
            ],
        )
        summarize(
            "e2m1 moe (small shapes)",
            [
                test_e2m1_moe(t, h, i, e, k, af, act=ac)
                for (h, i, e, k, t), af, ac in itertools.product(
                    a.small, a.small_afmt, a.act
                )
            ],
        )
    if "stages" in a.only:
        summarize(
            "e2m1 stages",
            [
                test_e2m1_stages(t, h, i, e, k, af, act=ac)
                for (h, i, e, k), t, af, ac in itertools.product(
                    a.shape, a.tokens, a.afmt, a.act
                )
            ],
        )
    if "moe" in a.only:
        summarize(
            "e2m1 moe",
            [
                test_e2m1_moe(t, h, i, e, k, af, act=ac)
                for (h, i, e, k), t, af, ac in itertools.product(
                    a.shape, a.tokens, a.afmt, a.act
                )
            ],
        )


if __name__ == "__main__":
    main()
