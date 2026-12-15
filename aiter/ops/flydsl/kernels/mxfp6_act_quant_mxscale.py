# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MXFP6 activation quantizer in the operand layout of the FlyDSL mxscale preshuffle
GEMM (aiter.ops.flydsl.mxscale_preshuffle_kernels, a_dtype="fp6"), gfx950.

bf16 [R, K] -> codes uint8 [R, K] and E8M0 scales uint8 [R_pad, C] in one launch.
  codes   per 32-element block a 32-byte slot: the 24 bytes of the block's 6-bit codes
          (element j at bits [6j, 6j + 6) of the 24, little-endian: mxfp6_moe_quant.pack6)
          followed by 8 pad bytes the GEMM never reads (this kernel does not write them).
  scales  the mfma_tile layout of aiter.ops.shuffle.shuffle_scale: the row-major
          [R_pad, C] scale matrix (C = K / 32 rounded up to 8) permuted by view
          (R_pad/32, 2, 16, C/8, 2, 4) -> permute (0, 3, 5, 2, 4, 1). R_pad is the
          caller's row count (a multiple of 32); rows >= R and columns >= K / 32 are
          not written.
Numerics = mxfp6_moe_quant.quant_mx(x, fmt) (scale 2^ceil(log2(amax / max)), RNE onto the
grid, clamp), by the same helpers as the MoE row quantizer
(mxfp6_moe_aux.mx6_quant_store_hw / mx6_quant_store_exact): only the addresses differ.

One thread per 32-block, one wave per (row, 64 blocks), as compile_mxfp6_moe_quant_rows.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr

from .mxfp6_moe_aux import (
    QFMT,
    mx6_nonfinite,
    mx6_quant_store_exact,
    mx6_quant_store_hw,
)
from .tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor


def _i64(p):
    return fx.Int64(fx.ptrtoint(p))


def compile_mxfp6_act_quant_mxscale(K: int, fmt: str):
    """launch(X, Y, S, rows, stream) quantizing bf16 rows X [rows, K] to MXFP6 `fmt`
    (e2m3 for the mxscale GEMM) into Y [rows, K] bytes and S (see module docstring)."""
    if fmt not in ("e2m3", "e3m2"):
        raise ValueError(f"fmt {fmt!r}: this layout is for the 6-bit formats")
    if QFMT[fmt][4] != 6 or K % 256:
        raise ValueError(f"K {K}: the mxscale GEMM needs K a multiple of 256")
    NB = K // 32
    C8 = (NB + 7) // 8  # scale columns / 8
    WPB = 64  # threads per block
    name = f"mxfp6_act_quant_mxscale_{fmt}_k{K}"

    @flyc.kernel(name=name, known_block_size=[WPB, 1, 1])
    def qk(X: fx.Pointer, Y: fx.Pointer, S: fx.Pointer):
        tid = fx.thread_idx.x
        row = fx.block_idx.y
        kb = fx.block_idx.x * fx.Int32(WPB) + tid

        def scale_store(s_base, s_row_off, kb_, sbyte):
            # mxfp6_linear.mfma_tile_scale_offset (host mirror, tested)
            d0 = row // fx.Int32(32)
            d1 = (row // fx.Int32(16)) % fx.Int32(2)
            d2 = row % fx.Int32(16)
            d3 = kb_ // fx.Int32(8)
            d4 = (kb_ // fx.Int32(4)) % fx.Int32(2)
            d5 = kb_ % fx.Int32(4)
            boff = (
                (((d0 * fx.Int32(C8) + d3) * fx.Int32(4) + d5) * fx.Int32(16) + d2)
                * fx.Int32(2)
                + d4
            ) * fx.Int32(2) + d1
            buf_copy_store(
                ptr_buf_tensor(s_base, fx.Int8), boff, fx.Int8(sbyte), fx.Int8, 1
            )

        if kb < fx.Int32(NB):
            xt = ptr_buf_tensor(
                _i64(X) + fx.Int64(row) * fx.Int64(K * 2),
                fx.Int32,
                unit_elems=4,
                unit_stride=1,
            )
            y_base = _i64(Y) + fx.Int64(row) * fx.Int64(K)  # 32 B slot per block
            words = []
            for c in range_constexpr(4):
                v = buf_copy_load(xt, kb * fx.Int32(16) + fx.Int32(4 * c), fx.Int32, 4)
                words += [fx.Int32(v[i]) for i in range(4)]
            y_dw = kb * fx.Int32(8)  # the block's slot, in dwords
            args = (y_base, fx.Int32(0), kb, _i64(S), fx.Int32(0), y_dw, y_dw + 4)
            if mx6_nonfinite(words):
                mx6_quant_store_exact(words, fmt, *args, scale_store=scale_store)
            else:
                # an exactly -0.0 bf16 to +0.0 (quant_mx gives it the +0 code), as
                # compile_mxfp6_moe_quant_rows
                keep = [
                    fx.Int32(0x7FFF7FFF)
                    | (
                        ((w & fx.Int32(0x7FFF7FFF)) + fx.Int32(0x7FFF7FFF))
                        & fx.Int32(-0x7FFF8000)
                    )
                    for w in words
                ]
                words = [w & m for w, m in zip(words, keep)]
                mx6_quant_store_hw(words, fmt, *args, scale_store=scale_store)

    @flyc.jit
    def launch(
        X: fx.Pointer, Y: fx.Pointer, S: fx.Pointer, rows: fx.Int32, stream: fx.Stream
    ):
        qk(X, Y, S).launch(
            grid=((NB + WPB - 1) // WPB, rows, 1), block=(WPB, 1, 1), stream=stream
        )

    return launch
