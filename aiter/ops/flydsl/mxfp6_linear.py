# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Dense MX linear layer on gfx950 with real kernels, for the MXFP4 / MXFP6 / MXFP8
weight x MXFP6 / MXFP8 activation pairs a quantized checkpoint can ship:

    y[M, N] = quant_a(x[M, K]) @ W[N, K]^T        (bf16 in, bf16 out, fp32 accumulate)

Weights   e2m1 (MXFP4), e2m3 / e3m2 (MXFP6), e4m3 (MXFP8), one E8M0 scale per 32 along K.
Activations  e2m3 / e3m2 (MXFP6) and e4m3 (MXFP8), quantized on the GPU per call with
the RoundUp rule: scale 2^ceil(log2(amax / fmt_max)), round-half-even onto the grid,
fmt_max 7.5 (E2M3), 28 (E3M2), 448 (E4M3). No Hadamard rotation, no weight
dequantization to bf16: every pair runs a scaled MFMA (V_MFMA_SCALE_F32_16X16X128_F8F6F4)
on the stored low-precision operands.

API
    mx_linear_supported(w_fmt, a_fmt)           -> bool
    prepare_mx_linear_weight(w_packed, w_scale, w_fmt=..., a_fmt=...) -> MxLinearWeight
    flydsl_mx_linear(x, weight, bias=None, out_dtype=torch.bfloat16) -> y

Routes (chosen per pair, MxLinearWeight.route; table in `_ROUTE`)
    "mxscale"   aiter's flydsl_mxscale_preshuffle_gemm (a_dtype fp6 / fp8, b_dtype fp4 /
                fp8, 1x32 E8M0 scales in the mfma_tile layout). Row tiles from 32, split-K.
                W4A6 and W8A6 (E2M3 activations), W4A8. Needs K % 256.
    "mxfp8"     the shipped MXFP8 GEMM (run_gemm_a8w8_mxfp8_gfx950, row-major scales).
                W8A8.
    "moe_gemm"  the FlyDSL MXFP6 MoE GEMM of aiter PR 8942 (mxfp6_moe_kernels, stage 2,
                "store" epilogue) run as one expert: A = rows quantized by
                flydsl_mxfp6_moe_quant_rows, B = weights in the MoE fragment layout.
                Every pair with MXFP6 / MXFP4 weights and MXFP6 / MXFP8 activations that
                the mxscale kernel cannot take (W6A6, W6A8, W4A6 with E3M2). Row tile
                128 or 256, no split-K. Needs K % 128, N % 128.
Not supported: e4m3 weights x e3m2 activations (no kernel reads an fp8 B with an E3M2 A:
the MoE GEMM has no fp8 weights, the mxscale kernel has no E3M2 A).

Weight storage (as amd-quark exports it; checked against quark.torch.utils.pack in
op_tests/test_flydsl_mx_linear.py):
    e2m1   uint8 [N, K/2]   two 4-bit codes per byte, element 2i in the low nibble
           (Pack_fp4 / aiter fp4x2)
    e2m3, e3m2  uint8 [N, 3K/4]   four 6-bit codes per three bytes: element j of the four
           at bits [6j, 6j + 6) of the little-endian 24-bit word (Pack_fp6); the code is
           sign << 5 | exponent << mantissa_bits | mantissa. (Not the "mx" in-band-scale
           packing of Pack_mxfp6, which carries no separate scale tensor.)
    e4m3   float8_e4m3fn (or its uint8 bytes) [N, K]
    scale  uint8 E8M0 (bias 127; float8_e8m0fnu accepted) [N, K/32]

CPU-safe at import: the kernels are imported when a GPU call is made.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import mxfp6_moe_quant as q
from .mxfp6_moe_policy import MALL_BYTES, Mxfp6StageConfig, stage2_gm_warm, stage_bn

__all__ = [
    "MxLinearWeight",
    "MxscaleConfig",
    "flydsl_mx_linear",
    "mx_linear_supported",
    "prepare_mx_linear_weight",
]

SUPPORTED_GFX = ("gfx950",)
W_FMTS = ("e2m1", "e2m3", "e3m2", "e4m3")
A_FMTS = ("e2m3", "e3m2", "e4m3")
ROUTES = ("mxscale", "mxfp8", "moe_gemm")

# (weight format, activation format) -> default route; a pair absent here is not
# supported. Rules: an MXFP6 A on the mxscale kernel is E2M3 only; its B is fp4 or fp8;
# the MoE GEMM takes every weight but fp8.
_ROUTE = {
    ("e2m1", "e2m3"): "mxscale",
    ("e4m3", "e2m3"): "mxscale",
    ("e2m1", "e4m3"): "mxscale",  # fp8 A x fp4 B: not run on a GPU yet (see report)
    ("e4m3", "e4m3"): "mxfp8",
    ("e2m1", "e3m2"): "moe_gemm",
    ("e2m3", "e2m3"): "moe_gemm",
    ("e2m3", "e3m2"): "moe_gemm",
    ("e2m3", "e4m3"): "moe_gemm",
    ("e3m2", "e2m3"): "moe_gemm",
    ("e3m2", "e3m2"): "moe_gemm",
    ("e3m2", "e4m3"): "moe_gemm",
}
# pairs a route can run when asked for explicitly (route=)
_ROUTE_PAIRS = {
    "mxscale": {k for k, r in _ROUTE.items() if r == "mxscale"},
    "mxfp8": {("e4m3", "e4m3")},
    "moe_gemm": {(w, a) for w in ("e2m1", "e2m3", "e3m2") for a in A_FMTS},
}
_MXSCALE_DTYPE = {"e2m1": "fp4", "e2m3": "fp6", "e4m3": "fp8"}  # kernel's dtype names

# the "A" quantizer of the mxscale route: "relayout" = flydsl_mxfp6_moe_quant_rows (the
# MoE row quantizer, verified bit-exact against quant_mx) + torch re-layout; "fused" =
# one kernel writing the mxscale layout (kernels/mxfp6_act_quant_mxscale.py)
ACT_QUANT_ENV = "AITER_MX_LINEAR_ACT_QUANT"


def mx_linear_supported(w_fmt: str, a_fmt: str, route: str | None = None) -> bool:
    """Whether a real kernel runs weights `w_fmt` x activations `a_fmt` (route None: the
    default route; else that route)."""
    if route is None:
        return (w_fmt, a_fmt) in _ROUTE
    return (w_fmt, a_fmt) in _ROUTE_PAIRS.get(route, ())


# ---------------------------------------------------------------------------------
# packing, decoding and the torch emulation (pure torch; the tests' reference)
# ---------------------------------------------------------------------------------


def _fmt_params(fmt: str):
    """(max, mantissa bits, bias, bits) of an element format."""
    return q.FORMATS[fmt] if fmt in q.FORMATS else q.W_ONLY_FORMATS[fmt]


def unpack6(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of mxfp6_moe_quant.pack6: bytes [..., 3K/4] -> 6-bit codes uint8 [..., K]."""
    b = packed.to(torch.int32).reshape(*packed.shape[:-1], -1, 3)
    w = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
    c = torch.stack([(w >> (6 * j)) & 0x3F for j in range(4)], -1)
    return c.to(torch.uint8).reshape(*packed.shape[:-1], packed.shape[-1] * 4 // 3)


def unpack4(packed: torch.Tensor) -> torch.Tensor:
    """fp4x2 bytes [..., K/2] (even element in the low nibble) -> 4-bit codes [..., K]."""
    p = packed.to(torch.uint8)
    return torch.stack([p & 15, p >> 4], -1).reshape(*p.shape[:-1], p.shape[-1] * 2)


def decode_codes(codes: torch.Tensor, fmt: str) -> torch.Tensor:
    """Element codes (one per uint8: sign | exponent | mantissa) -> float32 values."""
    _, mbits, bias, nbits = _fmt_params(fmt)
    c = codes.to(torch.int32)
    sign = (c >> (nbits - 1)) & 1
    ef = (c >> mbits) & ((1 << (nbits - 1 - mbits)) - 1)
    mf = (c & ((1 << mbits) - 1)).float()
    sub = mf * 2.0 ** (1 - bias - mbits)
    nrm = (1.0 + mf / 2**mbits) * torch.exp2(ef.float() - bias)
    v = torch.where(ef == 0, sub, nrm)
    return torch.where(sign == 1, -v, v)


def weight_codes(w_packed: torch.Tensor, w_fmt: str) -> torch.Tensor:
    """Stored weight bytes -> element codes [N, K] (uint8)."""
    if w_fmt == "e2m1":
        return unpack4(_as_u8(w_packed))
    if w_fmt == "e4m3":
        return _as_u8(w_packed)
    return unpack6(_as_u8(w_packed))


def dequant_weight(w_packed, w_scale, w_fmt: str) -> torch.Tensor:
    """Stored weight -> float32 [N, K] (value * 2^(scale - 127)); e4m3 through the
    float8 dtype (also codes the other formats' decode does not model: NaN)."""
    if w_fmt == "e4m3":
        v = _as_u8(w_packed).view(torch.float8_e4m3fn).float()
    else:
        v = decode_codes(weight_codes(w_packed, w_fmt), w_fmt)
    sc = torch.exp2(_as_u8(w_scale).float() - 127.0).repeat_interleave(q.BLOCK, -1)
    return v * sc


def quant_dequant_act(x: torch.Tensor, a_fmt: str) -> torch.Tensor:
    """The activation quantizer's numerics (RoundUp scale, RNE, clamp) as quant-dequant,
    float32 [M, K]: mxfp6_moe_quant.quant_mx, which the GPU kernels are tested against."""
    codes, sexp = q.quant_mx(x.float(), a_fmt)
    if a_fmt == "e4m3":
        v = codes.view(torch.float8_e4m3fn).float()
    else:
        v = decode_codes(codes, a_fmt)
    sc = torch.exp2(sexp.float() - 127.0).repeat_interleave(q.BLOCK, -1)
    return v * sc


def emulate_mx_linear(x, w_packed, w_scale, w_fmt: str, a_fmt: str, bias=None):
    """Torch reference of flydsl_mx_linear: quantize-dequantize x, dequantize W, fp32
    matmul, bf16 output."""
    y = quant_dequant_act(x, a_fmt) @ dequant_weight(w_packed, w_scale, w_fmt).t()
    if bias is not None:
        y = y + bias.float()
    return y.to(torch.bfloat16)


def _as_u8(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


# ---------------------------------------------------------------------------------
# operand layouts of the mxscale kernel (pure torch; bit-identical to aiter.ops.shuffle)
# ---------------------------------------------------------------------------------


def shuffle_weight_16x16(w: torch.Tensor) -> torch.Tensor:
    """[N, Kb] bytes (fp4x2 or fp8 as bytes) -> the 16x16 preshuffle the mxscale kernel's B
    operand reads. Equals aiter.ops.shuffle.shuffle_weight(w, (16, 16)) (K block of 16
    bytes, N lane 16: [N/16][Kb/32][2][16 n][16 B])."""
    n, kb = w.shape
    if n % 16 or kb % 32:
        raise ValueError(
            f"weight [{n}, {kb}] bytes: N % 16 and bytes-per-row % 32 needed"
        )
    return (
        w.contiguous()
        .view(n // 16, 16, kb // 32, 2, 16)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .view(n, kb)
    )


def shuffle_scale_mfma_tile(s: torch.Tensor, rows: int | None = None) -> torch.Tensor:
    """Row-major E8M0 scales [R, C] (uint8) -> the mfma_tile layout, rows padded to a
    multiple of `rows` (default 256) and columns to 8, pad value 0x7F (1.0). Equals
    aiter.ops.shuffle.shuffle_scale(s) for rows=256."""
    m, n = s.shape
    rp = (m + (rows or 256) - 1) // (rows or 256) * (rows or 256)
    cp = (n + 7) // 8 * 8
    p = torch.full((rp, cp), 0x7F, dtype=torch.uint8, device=s.device)
    p[:m, :n] = _as_u8(s)
    return (
        p.view(rp // 32, 2, 16, cp // 8, 2, 4)
        .permute(0, 3, 5, 2, 4, 1)
        .contiguous()
        .view(rp, cp)
    )


def mfma_tile_scale_offset(row: int, kb: int, cols: int) -> int:
    """Byte offset of the scale of (row, K-block kb) in the mfma_tile layout of a scale
    matrix with `cols` columns (a multiple of 8): the position shuffle_scale_mfma_tile
    gives it. The arithmetic of kernels/mxfp6_act_quant_mxscale.py."""
    d0, d1, d2 = row // 32, (row // 16) % 2, row % 16
    d3, d4, d5 = kb // 8, (kb // 4) % 2, kb % 4
    return ((((d0 * (cols // 8) + d3) * 4 + d5) * 16 + d2) * 2 + d4) * 2 + d1


def fp6_codes_to_mxscale_rows(packed_rows: torch.Tensor, k: int) -> torch.Tensor:
    """Packed 6-bit rows [R, 3K/4] (pack6 order: the MoE "A" rows of
    flydsl_mxfp6_moe_quant_rows) -> the mxscale fp6 A operand [R, K] bytes: per 32-element
    block its 24 packed bytes + 8 zero pad bytes."""
    r = packed_rows.shape[0]
    return F.pad(packed_rows.reshape(r, k // 32, 24), (0, 8)).reshape(r, k)


def moe_a_scales_to_rowmajor(s: torch.Tensor, k: int) -> torch.Tensor:
    """The MoE "A" scales int32 [R, KQ, 4] (byte j of dword b of quad q = block
    16q + 4j + b) -> row-major E8M0 bytes [R, K/32]."""
    r, kq_, _ = s.shape
    b = s.contiguous().view(torch.uint8).reshape(r, kq_, 4, 4)  # [q][b][j]
    return b.permute(0, 1, 3, 2).reshape(r, kq_ * 16)[:, : k // 32].contiguous()


# ---------------------------------------------------------------------------------
# configs and heuristics (pure python)
# ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class MxscaleConfig:
    """Kernel parameters of the mxscale route."""

    tile_m: int
    tile_n: int
    tile_k: int = 256
    split_k: int = 1


def pick_mxscale_config(M: int, N: int, K: int, cu_num: int = 256) -> MxscaleConfig:
    """Untuned heuristic of the mxscale route (rows of 32 / 64 / 128, columns of 128 or
    64 that fill the CUs, split-K where the grid stays under a quarter of the CUs).
    Measured nowhere: aiter has no tuned rows for fp6 A / fp8 B pairs."""
    tm = 32 if M <= 32 else 64 if M <= 128 else 128
    m_tiles = -(-M // tm)
    # 128 / 64 columns are the widths the fp6 / fp8 pairs were run with; 32 only when
    # nothing wider divides N
    cands = [t for t in (128, 64) if N % t == 0] or [32]
    if N % cands[-1]:
        raise ValueError(f"N {N} is not a multiple of 32")
    tn = next((t for t in cands if m_tiles * (N // t) >= cu_num), cands[-1])
    tk = 256
    sk = 1
    wg = m_tiles * (N // tn)
    if wg * 4 < cu_num:
        for s in (8, 4, 2):
            if K % s == 0 and (K // s) % 256 == 0 and wg * s <= cu_num:
                sk = s
                break
    return MxscaleConfig(tm, tn, tk, sk)


def pick_stage_config(M: int, N: int, a_fmt: str, slab_n: int, w_bytes: int):
    """Untuned heuristic of the moe_gemm route: 128-row tiles up to 1k rows else 256, the
    columns of the prepared slab, a group of up to 4 m-tiles (one expert owns them all)."""
    tile_m = 128 if M < 2048 else 256
    m_tiles = -(-M // tile_m)
    gm, _ = stage2_gm_warm(m_tiles, False)
    nt = not (tile_m == 128 and w_bytes <= MALL_BYTES)
    return Mxfp6StageConfig(
        tile_m=tile_m, tile_n=slab_n, ring=3, group_m=gm, nt_weights=nt
    )


def build_route_tables(m_tiles: int, tile_m: int, device) -> tuple:
    """(ridx, texp) for the single expert: stage 2 reads only texp (tile -> expert 0,
    texp[m_tiles] = tiles in use); ridx is passed for the signature, sized as the router's."""
    texp = torch.zeros(m_tiles + 1, dtype=torch.int32, device=device)
    texp[m_tiles] = m_tiles
    ridx = torch.zeros(m_tiles * tile_m, dtype=torch.int32, device=device)
    return ridx, texp


@functools.lru_cache(maxsize=64)
def _route_tables(m_tiles: int, tile_m: int, device_type: str, device_index):
    dev = torch.device(device_type, device_index)
    return build_route_tables(m_tiles, tile_m, dev)


# ---------------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class MxLinearWeight:
    """One layer's weight in the layout of its route.

    route "mxscale": w = shuffle_weight_16x16 of the stored bytes ([N, K/2] fp4x2 or [N, K]
        fp8), w_scale = shuffle_scale_mfma_tile uint8 [N padded to 256, K/32 padded to 8].
    route "mxfp8":   w = shuffle_weight_16x16 fp8 [N, K], w_scale uint8 [N, K/32] row-major.
    route "moe_gemm": w = fragments uint8 [1, N/slab, K/128, slab/16, 1536 (1024 for
        e2m1)], w_scale = int32 [1, N/16, KQ, 64] (mxfp6_moe_quant.preshuffle_b_packed).
    """

    route: str
    w_fmt: str
    a_fmt: str
    out_features: int
    in_features: int
    w: torch.Tensor
    w_scale: torch.Tensor
    slab_n: int = 0  # moe_gemm: the weight slab width

    @property
    def nbytes(self) -> int:
        return self.w.nbytes + self.w_scale.nbytes


def _check_fmt(w_fmt: str, a_fmt: str) -> None:
    if w_fmt not in W_FMTS or a_fmt not in A_FMTS:
        raise ValueError(
            f"w_fmt {w_fmt!r} must be one of {W_FMTS}, a_fmt {a_fmt!r} one of {A_FMTS}"
        )
    if (w_fmt, a_fmt) not in _ROUTE:
        raise ValueError(
            f"weights {w_fmt} x activations {a_fmt}: no real kernel (e4m3 weights run "
            "with e2m3 or e4m3 activations only)"
        )


def prepare_mx_linear_weight(
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    w_fmt: str,
    a_fmt: str,
    route: str | None = None,
) -> MxLinearWeight:
    """One-time weight preparation at load.

    w_packed, w_scale: the checkpoint tensors (module docstring). route: None = the
    default route of the pair; "mxscale" / "moe_gemm" / "mxfp8" force one that supports
    the pair (tests, A/B timing). Works on any device (the packing is torch); the kernels
    need a gfx950 GPU.

    Raises ValueError for an unsupported pair or a tensor of the wrong dtype / shape or
    a K / N the route cannot take."""
    _check_fmt(w_fmt, a_fmt)
    route = route or _ROUTE[(w_fmt, a_fmt)]
    if route not in ROUTES or not mx_linear_supported(w_fmt, a_fmt, route):
        raise ValueError(f"route {route!r} does not run weights {w_fmt} x acts {a_fmt}")
    if w_packed.dim() != 2 or w_scale.dim() != 2:
        raise ValueError("w_packed and w_scale must be 2-D [N, ...]")
    for name, t in (("w_packed", w_packed), ("w_scale", w_scale)):
        if t.element_size() != 1:
            raise ValueError(f"{name} must hold bytes (uint8 / float8), got {t.dtype}")
    if w_packed.device != w_scale.device:
        raise ValueError("w_packed and w_scale must be on one device")
    n, kb = w_packed.shape
    k = {"e2m1": kb * 2, "e4m3": kb}.get(w_fmt, kb * 4 // 3)
    if w_fmt in ("e2m3", "e3m2") and kb * 4 % 3:
        raise ValueError(f"w_packed [N, {kb}]: 6-bit rows hold 3 bytes per 4 elements")
    if k % q.BLOCK or tuple(w_scale.shape) != (n, k // q.BLOCK):
        raise ValueError(
            f"w_scale must be [N={n}, K/32={k // q.BLOCK}] for K={k}, got "
            f"{tuple(w_scale.shape)}"
        )
    kmod = 256 if route != "moe_gemm" else 128
    nmod = 32 if route != "moe_gemm" else 128
    if k % kmod or n % nmod:
        raise ValueError(
            f"route {route}: K {k} must be a multiple of {kmod} and N {n} of {nmod}"
        )
    wb, sb = _as_u8(w_packed), _as_u8(w_scale)
    if route == "moe_gemm":
        slab = stage_bn(n, a_fmt)
        frags, scales = q.preshuffle_b_packed(wb[None], sb[None], bn=slab, w_fmt=w_fmt)
        return MxLinearWeight(route, w_fmt, a_fmt, n, k, frags, scales, slab)
    w = shuffle_weight_16x16(wb)
    if route == "mxscale":
        s = shuffle_scale_mfma_tile(sb)
    else:  # mxfp8: raw row-major scales
        s = sb.contiguous()
    if w_fmt == "e4m3":
        w = w.view(torch.float8_e4m3fn)
    return MxLinearWeight(route, w_fmt, a_fmt, n, k, w, s)


# ---------------------------------------------------------------------------------
# the call (GPU)
# ---------------------------------------------------------------------------------


def _check_gpu(x: torch.Tensor) -> None:
    from aiter.jit.utils.chip_info import get_gfx

    if x.device.type != "cuda" or get_gfx() not in SUPPORTED_GFX:
        raise RuntimeError(
            f"flydsl_mx_linear needs a {SUPPORTED_GFX} GPU tensor, got {x.device} "
            f"({get_gfx() if x.device.type == 'cuda' else 'no gpu'})"
        )


def _cu_num() -> int:
    from aiter.jit.utils.chip_info import get_cu_num

    return get_cu_num()


def _quant_a_mxscale(x: torch.Tensor, a_fmt: str, rows: int):
    """x bf16 [M, K] contiguous -> (A operand, mfma_tile scales) for the mxscale GEMM,
    A rows padded to `rows` (a multiple of the tile)."""
    M, K = x.shape
    if a_fmt == "e4m3":
        from aiter import dtypes
        from aiter.ops.quant import per_1x32_mx_quant_hip

        # one HIP kernel: fp8 codes [rows, K] + shuffled scales [pad256(rows), pad8(K/32)];
        # the GEMM reads every row of its tiles, so the rows past M exist (zeros)
        if rows != M:
            x = F.pad(x, (0, 0, 0, rows - M))
        return per_1x32_mx_quant_hip(
            x, quant_dtype=dtypes.fp8, shuffle=True, scale_type=dtypes.fp8_e8m0
        )
    if os.environ.get(ACT_QUANT_ENV, "relayout") == "fused":
        from .kernels.mxfp6_act_quant_mxscale import compile_mxfp6_act_quant_mxscale
        from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

        y = torch.empty(rows, K, dtype=torch.uint8, device=x.device)
        cols = (K // 32 + 7) // 8 * 8
        s = torch.empty(rows, cols, dtype=torch.uint8, device=x.device)
        if rows != M:  # rows past M: finite codes (every fp6 code is) with scale 1.0
            s.fill_(0x7F)
        _run_compiled(
            _compiled_act_quant(K, a_fmt, x.device.index or 0),
            ptr_arg(x),
            ptr_arg(y),
            ptr_arg(s),
            M,
            current_stream_arg(x.device),
        )
        return y, s
    from .mxfp6_moe_kernels import flydsl_mxfp6_moe_quant_rows

    xp = x if rows == M else F.pad(x, (0, 0, 0, rows - M))
    rows_q, s_q = flydsl_mxfp6_moe_quant_rows(xp, a_fmt)
    y = fp6_codes_to_mxscale_rows(rows_q, K)
    return y, shuffle_scale_mfma_tile(moe_a_scales_to_rowmajor(s_q, K), rows=32)


@functools.lru_cache(maxsize=256)
def _compiled_act_quant(K: int, fmt: str, dev: int):
    from .kernels.mxfp6_act_quant_mxscale import compile_mxfp6_act_quant_mxscale

    return compile_mxfp6_act_quant_mxscale(K, fmt)


def _run_mxscale(x, w: MxLinearWeight, out_dtype, config):
    from .mxscale_preshuffle_kernels import flydsl_mxscale_preshuffle_gemm

    M, K = x.shape
    cfg = config or pick_mxscale_config(M, w.out_features, K, _cu_num())
    rows = -(-M // max(32, cfg.tile_m)) * max(32, cfg.tile_m)
    a, a_scale = _quant_a_mxscale(x, w.a_fmt, rows)
    # the kernel takes M from A (padded to `rows`) and writes every row of its tiles
    out = torch.empty(rows, w.out_features, dtype=out_dtype, device=x.device)
    flydsl_mxscale_preshuffle_gemm(
        a,
        w.w,
        a_scale,
        w.w_scale,
        out,
        a_dtype=_MXSCALE_DTYPE[w.a_fmt],
        b_dtype=_MXSCALE_DTYPE[w.w_fmt],
        tile_m=cfg.tile_m,
        tile_n=cfg.tile_n,
        tile_k=cfg.tile_k,
        split_k=cfg.split_k,
        a_scale_block="1x32",
        b_scale_block="1x32",
        a_scale_layout="mfma_tile",
        b_scale_layout="mfma_tile",
    )
    return out[:M]


def _run_mxfp8(x, w: MxLinearWeight, out_dtype):
    from aiter import dtypes
    from aiter.ops.quant import per_1x32_mx_quant_hip

    from .mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950

    xq, xs = per_1x32_mx_quant_hip(
        x, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
    out = torch.empty(x.shape[0], w.out_features, dtype=out_dtype, device=x.device)
    return run_gemm_a8w8_mxfp8_gfx950(xq, w.w, xs, w.w_scale, out)


def _run_moe_gemm(x, w: MxLinearWeight, config):
    from .mxfp6_moe_kernels import (
        flydsl_mxfp6_moe_quant_rows,
        flydsl_mxfp6_moe_stage2,
    )

    M, K = x.shape
    cfg = config or pick_stage_config(M, w.out_features, w.a_fmt, w.slab_n, w.w.nbytes)
    m_tiles = -(-M // cfg.tile_m)
    rows = m_tiles * cfg.tile_m
    xp = x if rows == M else F.pad(x, (0, 0, 0, rows - M))
    a_rows, a_scales = flydsl_mxfp6_moe_quant_rows(xp, w.a_fmt)
    ridx, texp = _route_tables(m_tiles, cfg.tile_m, x.device.type, x.device.index)
    out = torch.empty(rows, w.out_features, dtype=torch.bfloat16, device=x.device)
    flydsl_mxfp6_moe_stage2(
        h_rows=a_rows,
        h_scales=a_scales,
        ridx=ridx,
        texp=texp,
        w2_frags=w.w,
        w2_scales=w.w_scale,
        out=out,
        model_dim=w.out_features,
        inter_dim=K,
        a_fmt=w.a_fmt,
        w_fmt=w.w_fmt,
        config=cfg,
        h_layout="rows",
    )
    return out[:M]


def flydsl_mx_linear(
    x: torch.Tensor,
    weight: MxLinearWeight,
    *,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    config=None,
) -> torch.Tensor:
    """y = quant_a(x) @ W^T (+ bias): x bf16 [..., K] on a gfx950 GPU -> y [..., N].

    The activation is quantized on the GPU to weight.a_fmt (RoundUp rule) and the GEMM
    runs on the packed operands, fp32 accumulation, `out_dtype` (bf16 / fp16; the moe_gemm
    route writes bf16 and casts) output. bias is added in out_dtype by one more kernel.
    config: an MxscaleConfig (route mxscale) or Mxfp6StageConfig (route moe_gemm)
    replacing the heuristic.

    Raises ValueError for x not bf16 with K = weight.in_features, or an out_dtype other
    than bf16 / fp16; RuntimeError off gfx950."""
    if x.dtype != torch.bfloat16 or x.shape[-1] != weight.in_features:
        raise ValueError(
            f"x must be bf16 [..., {weight.in_features}], got {x.dtype} {tuple(x.shape)}"
        )
    if out_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"out_dtype {out_dtype}: bf16 or fp16")
    _check_gpu(x)
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    if x2.shape[0] == 0:
        return torch.empty(*lead, weight.out_features, dtype=out_dtype, device=x.device)
    if weight.route == "mxscale":
        y = _run_mxscale(x2, weight, out_dtype, config)
    elif weight.route == "mxfp8":
        y = _run_mxfp8(x2, weight, out_dtype)
    else:
        y = _run_moe_gemm(x2, weight, config)
        if out_dtype != torch.bfloat16:
            y = y.to(out_dtype)
    if bias is not None:
        y = y + bias.to(out_dtype)
    return y.reshape(*lead, weight.out_features)
