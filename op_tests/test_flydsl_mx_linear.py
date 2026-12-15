# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Dense MX linear (aiter.ops.flydsl.mxfp6_linear), gfx950.

CPU tests (run anywhere with torch; no aiter build, no FlyDSL):
  test_formats_and_routes      the supported (weight, activation) pairs and their routes
  test_pack_matches_quark      pack6 / pack4 against amd-quark's Pack_fp6 / Pack_fp4
                               (source read from the installed quark, if present)
  test_codec_roundtrip         unpack6 / unpack4 / decode_codes against quant_mx
  test_shuffles_match_aiter    shuffle_weight_16x16 / shuffle_scale_mfma_tile against the
                               shuffle_weight / shuffle_scale source of aiter/ops/shuffle.py
  test_scale_offset            mfma_tile_scale_offset against shuffle_scale_mfma_tile
  test_relayout                the MoE "A" rows / scales -> mxscale operand re-layout
  test_prepare_*               weight preparation of every pair: layouts inverted back to
                               the checkpoint bytes, refusals
  test_heuristics              the tile pickers only return legal kernels
  test_route_tables            the single-expert route tables
GPU tests (skipped without a gfx950 GPU and FlyDSL):
  test_linear                  every supported pair x MiniMax dense shapes x M in
                               {1, 16, 128, 256, 1024, 4096}: finite, relative L2 against
                               the torch emulation (same RoundUp quantizer, fp32 matmul,
                               bf16 out) <= 1e-2
  test_routes_agree            pairs two routes both run: the routes against each other
  test_act_quant_layouts       the mxscale fp6 operand from the relayout and the fused
                               kernel, bit-exact against quant_mx
  test_shuffles_match_aiter_gpu  the pure-torch shuffles against aiter.ops.shuffle

    python3 -m pytest op_tests/test_flydsl_mx_linear.py -q            # CPU + GPU tests
    MX_LINEAR_FULL=1 python3 -m pytest op_tests/test_flydsl_mx_linear.py -q -k test_linear
"""

import ast
import importlib.util
import itertools
import os
import sys
import types

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
FLYDSL_DIR = os.path.join(HERE, "..", "aiter", "ops", "flydsl")


def _load_modules():
    """(mxfp6_linear, mxfp6_moe_quant): the real package where it imports (a GPU host),
    else the two modules loaded under stub packages that skip aiter's __init__ chain (they
    need torch only)."""
    try:
        from aiter.ops.flydsl import mxfp6_linear as lin
        from aiter.ops.flydsl import mxfp6_moe_quant as mq

        return lin, mq
    except Exception:
        for k in [k for k in sys.modules if k == "aiter" or k.startswith("aiter.")]:
            del sys.modules[k]
    base = os.path.normpath(FLYDSL_DIR)
    for name, path in (
        ("aiter", os.path.dirname(os.path.dirname(base))),
        ("aiter.ops", os.path.dirname(base)),
        ("aiter.ops.flydsl", base),
    ):
        m = types.ModuleType(name)
        m.__path__ = [path]
        sys.modules[name] = m
    out = []
    for mod in ("mxfp6_linear", "mxfp6_moe_quant"):
        full = f"aiter.ops.flydsl.{mod}"
        spec = importlib.util.spec_from_file_location(
            full, os.path.join(base, mod + ".py")
        )
        m = importlib.util.module_from_spec(spec)
        sys.modules[full] = m
        spec.loader.exec_module(m)
        out.append(m)
    return out[0], out[1]


L, Q = _load_modules()

try:
    from aiter.jit.utils.chip_info import get_gfx

    HAVE_GPU = torch.cuda.is_available() and get_gfx() == "gfx950"
    import flydsl  # noqa: F401
except Exception:
    HAVE_GPU = False
needs_gpu = pytest.mark.skipif(not HAVE_GPU, reason="needs a gfx950 GPU and FlyDSL")

PAIRS = [(w, a) for w in L.W_FMTS for a in L.A_FMTS if L.mx_linear_supported(w, a)]

# MiniMax-M3.1-Flash dense linears (config.json of amd/MiniMax-M3.1-Flash-Quark-MXFP4:
# hidden 6144, 64 heads x 128, 4 kv heads, dense MLP 12288, shared expert 3072, sparse
# index 4 heads x 128): (name, N, K), TP1 and TP4 shards
SHAPES_TP1 = [
    ("qkv", 8192 + 2 * 512, 6144),
    ("o_proj", 6144, 8192),
    ("index_q", 4 * 128, 6144),
    ("index_k", 128, 6144),
    ("dense_gate_up", 2 * 12288, 6144),
    ("dense_down", 6144, 12288),
    ("shared_gate_up", 2 * 3072, 6144),
    ("shared_down", 6144, 3072),
]
SHAPES_TP4 = [
    ("qkv_tp4", 2048 + 2 * 128, 6144),
    ("o_proj_tp4", 6144, 2048),
    ("dense_gate_up_tp4", 2 * 3072, 6144),
    ("dense_down_tp4", 6144, 3072),
    ("shared_gate_up_tp4", 2 * 768, 6144),
    ("shared_down_tp4", 6144, 768),
]
MS = [1, 16, 128, 256, 1024, 4096]
# default GPU grid: one shape per class (wide N, wide K, narrow N, TP shard); all with
# MX_LINEAR_FULL=1
SHAPES_DEFAULT = [SHAPES_TP1[0], SHAPES_TP1[1], SHAPES_TP1[3], SHAPES_TP4[3]]
SHAPES = (
    SHAPES_TP1 + SHAPES_TP4
    if os.environ.get("MX_LINEAR_FULL") == "1"
    else SHAPES_DEFAULT
)


def _make_weight(n, k, w_fmt, seed=0, device="cpu"):
    """Random weight -> (packed, scale) with the kernel's RoundUp weight quantizer."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = (torch.randn(n, k, generator=g) * 0.05).to(device)
    codes, sexp = Q.quant_mx(w, w_fmt)
    if w_fmt == "e2m1":
        packed = Q.pack4(codes)
    elif w_fmt == "e4m3":
        packed = codes
    else:
        packed = Q.pack6(codes)
    return packed.contiguous(), sexp.contiguous()


def _make_x(m, k, seed=1, device="cpu"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(m, k, generator=g)
    ch = torch.randperm(k, generator=g)[: max(1, k // 200)]
    x[:, ch] *= 20.0  # outlier channels
    return x.to(torch.bfloat16).to(device)


def rel_l2(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp(min=1e-30)).item()


# ------------------------------------------------------------------------------------
# CPU
# ------------------------------------------------------------------------------------


def test_formats_and_routes():
    assert len(PAIRS) == 11
    assert not L.mx_linear_supported("e4m3", "e3m2")
    expect = {
        ("e2m1", "e2m3"): "mxscale",
        ("e4m3", "e2m3"): "mxscale",
        ("e2m1", "e4m3"): "mxscale",
        ("e4m3", "e4m3"): "mxfp8",
    }
    for (w, a), route in L._ROUTE.items():
        assert route == expect.get((w, a), "moe_gemm"), (w, a)
        assert L.mx_linear_supported(w, a, route)
    # every pair has a kernel route; the explicit routes are subsets of the pairs
    for route, pairs in L._ROUTE_PAIRS.items():
        assert pairs <= set(itertools.product(L.W_FMTS, L.A_FMTS)) - {("e4m3", "e3m2")}
    assert not L.mx_linear_supported("e3m2", "e3m2", "mxscale")
    assert L.mx_linear_supported("e2m1", "e2m3", "moe_gemm")  # forced A/B route


def _quark_pack_classes():
    """Pack_fp6 / Pack_fp4 of the installed amd-quark, read from source (importing quark
    needs a torch with torch.ao.quantization.pt2e)."""
    spec = importlib.util.find_spec("quark")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("amd-quark not installed")
    path = os.path.join(spec.submodule_search_locations[0], "torch", "utils", "pack.py")
    if not os.path.exists(path):
        pytest.skip("quark pack.py not found")
    tree = ast.parse(open(path).read())
    keep = [
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef)
        and n.name in ("PackMethod", "Pack_fp6", "Pack_fp4")
    ]
    ns = {"torch": torch, "Tensor": torch.Tensor, "TYPE_CHECKING": False}
    ns["T"] = None
    exec(compile(ast.Module(keep, []), path, "exec"), ns)
    return ns["Pack_fp6"], ns["Pack_fp4"]


@pytest.mark.parametrize("fmt", ["e2m3", "e3m2"])
def test_pack_matches_quark_fp6(fmt):
    pack_fp6, _ = _quark_pack_classes()
    eb, mb = {"e2m3": (2, 3), "e3m2": (3, 2)}[fmt]
    codes = torch.randint(0, 64, (8, 256), dtype=torch.uint8)
    vals = L.decode_codes(codes, fmt)
    # quark packs the grid values; -0 has the sign bit set in its code
    vals = torch.where((codes & 0x20) != 0, -vals.abs(), vals.abs())
    got = pack_fp6(None, f"fp6_{fmt}", eb, mb).pack(vals.float(), False)
    assert torch.equal(got, Q.pack6(codes)), fmt
    assert torch.equal(L.unpack6(got), codes)


def test_pack_matches_quark_fp4():
    _, pack_fp4 = _quark_pack_classes()
    codes = torch.randint(0, 16, (8, 256), dtype=torch.uint8)
    vals = L.decode_codes(codes, "e2m1")
    vals = torch.where((codes & 8) != 0, -vals.abs(), vals.abs())
    got = pack_fp4(None, "fp4").pack(vals.float(), False)
    assert torch.equal(got, Q.pack4(codes))
    assert torch.equal(L.unpack4(got), codes)


@pytest.mark.parametrize("fmt", ["e2m1", "e2m3", "e3m2", "e4m3"])
def test_codec_roundtrip(fmt):
    w = torch.randn(32, 512) * 3
    codes, sexp = Q.quant_mx(w, fmt)
    packed = {"e2m1": Q.pack4, "e4m3": lambda c: c}.get(fmt, Q.pack6)(codes)
    assert torch.equal(L.weight_codes(packed, fmt), codes)
    dq = L.dequant_weight(packed, sexp, fmt)
    # decode_codes on the codes, scale applied: every element of a block is on the grid
    # (value / scale in the format's value set)
    sc = torch.exp2(sexp.float() - 127).repeat_interleave(32, -1)
    grid = L.decode_codes(
        torch.arange(1 << L._fmt_params(fmt)[3], dtype=torch.uint8), fmt
    )
    if fmt == "e4m3":
        grid = grid[~grid.isnan()]
    assert torch.isin(dq / sc, grid).all()
    # quantization error bounded by half a step of the top binade (loose sanity)
    assert rel_l2(dq, w) < {"e2m1": 0.2, "e2m3": 0.05, "e3m2": 0.1, "e4m3": 0.05}[fmt]


def _aiter_shuffle_fns():
    """shuffle_weight / shuffle_scale of aiter/ops/shuffle.py, executed from source."""
    path = os.path.join(HERE, "..", "aiter", "ops", "shuffle.py")
    tree = ast.parse(open(path).read())
    keep = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("shuffle_weight", "shuffle_scale")
    ]
    import torch.nn.functional as F

    ns = {"torch": torch, "F": F}
    exec(compile(ast.Module(keep, []), path, "exec"), ns)
    return ns["shuffle_weight"], ns["shuffle_scale"]


def test_shuffles_match_aiter():
    shuffle_weight, shuffle_scale = _aiter_shuffle_fns()
    for n, kb in ((64, 96), (256, 3072), (128, 64)):
        w = torch.randint(0, 256, (n, kb), dtype=torch.uint8)
        assert torch.equal(L.shuffle_weight_16x16(w), shuffle_weight(w, (16, 16)))
    for m, c in ((1, 8), (32, 24), (100, 192), (256, 192), (300, 8)):
        s = torch.randint(0, 255, (m, c), dtype=torch.uint8)
        assert torch.equal(L.shuffle_scale_mfma_tile(s), shuffle_scale(s)), (m, c)
        assert L.shuffle_scale_mfma_tile(s, rows=32).shape[0] == (m + 31) // 32 * 32


def test_scale_offset():
    rows, cols = 64, 24
    s = torch.arange(rows * cols, dtype=torch.int32).remainder(251).to(torch.uint8)
    s = s.reshape(rows, cols)
    sh = L.shuffle_scale_mfma_tile(s, rows=32).reshape(-1)
    for r in range(rows):
        for kb in range(cols):
            assert sh[L.mfma_tile_scale_offset(r, kb, cols)] == s[r, kb], (r, kb)


def test_relayout():
    r, k = 5, 512
    kq_ = Q.kq(k)
    codes = torch.randint(0, 64, (r, k), dtype=torch.uint8)
    rows = Q.pack6(codes.reshape(r, k // 32, 32)).reshape(r, k // 32 * 24)
    a = L.fp6_codes_to_mxscale_rows(rows, k)
    assert a.shape == (r, k)
    # slot b of a row: bytes [32b, 32b + 24) = the block's packed codes, [32b + 24, 32b + 32) = 0
    slots = a.reshape(r, k // 32, 32)
    assert torch.equal(slots[..., :24], rows.reshape(r, k // 32, 24))
    assert (slots[..., 24:] == 0).all()
    # decoding the slots gives back the codes
    assert torch.equal(L.unpack6(slots[..., :24]).reshape(r, k), codes)
    # MoE A scales: block 4*(4q + j) + b is byte j of dword b of quad q (mxfp6_moe_quant)
    sexp = torch.randint(0, 255, (r, k // 32), dtype=torch.uint8)
    s_q = torch.zeros(r, kq_, 4, 4, dtype=torch.uint8)  # [row][q][dword b][byte j]
    for row in range(r):
        for blk in range(k // 32):
            step, b = divmod(blk, 4)
            qd, j = divmod(step, 4)
            s_q[row, qd, b, j] = sexp[row, blk]
    got = L.moe_a_scales_to_rowmajor(s_q.reshape(r, kq_, 16).view(torch.int32), k)
    assert torch.equal(got, sexp)


def test_prepare_all_pairs_small():
    n, k = 256, 768
    for w_fmt, a_fmt in PAIRS:
        wp, ws = _make_weight(n, k, w_fmt)
        for route in L.ROUTES:
            if not L.mx_linear_supported(w_fmt, a_fmt, route):
                with pytest.raises(ValueError):
                    L.prepare_mx_linear_weight(
                        wp, ws, w_fmt=w_fmt, a_fmt=a_fmt, route=route
                    )
                continue
            w = L.prepare_mx_linear_weight(
                wp, ws, w_fmt=w_fmt, a_fmt=a_fmt, route=route
            )
            assert (w.out_features, w.in_features, w.route) == (n, k, route)
            _check_layout(w, wp, ws)
        w = L.prepare_mx_linear_weight(wp, ws, w_fmt=w_fmt, a_fmt=a_fmt)
        assert w.route == L._ROUTE[(w_fmt, a_fmt)]


def _check_layout(w, wp, ws):
    """Invert the route's preshuffle by index arithmetic and compare with the checkpoint
    bytes and scales."""
    n, k = w.out_features, w.in_features
    wb = wp.view(torch.uint8)
    if w.route in ("mxscale", "mxfp8"):
        kb = wb.shape[1]
        wsh = w.w.view(torch.uint8)
        assert wsh.shape == wb.shape
        # byte (n0*16 + r, c) sits at [n0][c // 32][(c // 16) % 2][r][c % 16]
        inv = (
            wsh.reshape(n // 16, kb // 32, 2, 16, 16)
            .permute(0, 3, 1, 2, 4)
            .reshape(n, kb)
        )
        assert torch.equal(inv, wb)
        if w.route == "mxfp8":
            assert torch.equal(w.w_scale, ws)
        else:
            assert w.w_scale.shape == ((n + 255) // 256 * 256, k // 32)
            for r_ in (0, 1, 17, 33, n - 1):
                for c in (0, 3, 9, k // 32 - 1):
                    off = L.mfma_tile_scale_offset(r_, c, k // 32)
                    assert w.w_scale.reshape(-1)[off] == ws[r_, c]
        return
    # moe_gemm: [1, N/slab, KS, slab/16, FB] fragments; lane (16 g + r) of fragment (nf, s)
    # holds row 16 nf + r, K elements [128 s + 32 g, +32) as LB packed bytes
    fb = Q.FRAG_BYTES[w.w_fmt]
    lb = fb // 64
    ks, slab = k // 128, w.slab_n
    assert w.w.shape == (1, n // slab, ks, slab // 16, fb)
    assert (
        w.w_scale.shape == (1, n // 16, Q.kq(k), 64) and w.w_scale.dtype == torch.int32
    )
    frag = w.w[0].reshape(n // slab, ks, slab // 16, 4, 16, lb)  # [nb][s][nfl][g][r][B]
    rows = wb.reshape(n // slab, slab // 16, 16, ks, 4, lb)  # [nb][nfl][r][s][g][B]
    assert torch.equal(frag.permute(0, 2, 4, 1, 3, 5), rows)
    # scales: byte j of lane (16 b + r) of quad q of fragment nf = block 4*(4q + j) + b of row r
    sb = (
        w.w_scale[0].view(torch.uint8).reshape(n // 16, Q.kq(k), 4, 16, 4)
    )  # [nf][q][b][r][j]
    for nf, r_ in ((0, 0), (1, 5), (n // 16 - 1, 15)):
        for q_ in range(Q.kq(k)):
            for b in range(4):
                for j in range(4):
                    blk = 4 * (4 * q_ + j) + b
                    want = ws[16 * nf + r_, blk] if blk < k // 32 else 127
                    assert sb[nf, q_, b, r_, j] == want, (nf, q_, b, r_, j)


def test_prepare_refusals():
    wp, ws = _make_weight(256, 768, "e2m3")
    ok = dict(w_fmt="e2m3", a_fmt="e2m3")
    L.prepare_mx_linear_weight(wp, ws, **ok)
    bad = [
        (wp, ws[:, :-1], ok),  # scale shape
        (wp[:, :-1], ws, ok),  # packed rows not 3 bytes per 4
        (wp.float(), ws, ok),  # dtype
        (wp[None], ws, ok),  # dims
        (wp, ws, dict(w_fmt="e4m3", a_fmt="e3m2")),  # no kernel
        (wp, ws, dict(w_fmt="e2m3", a_fmt="e2m1")),  # act format
        (wp, ws, dict(w_fmt="e2m3", a_fmt="e2m3", route="mxscale")),  # route cannot
        (wp[:100], ws[:100], ok),  # N % 128
    ]
    for a, b, kw in bad:
        with pytest.raises(ValueError):
            L.prepare_mx_linear_weight(a, b, **kw)
    # K % 256 on the mxscale route
    wp4, ws4 = _make_weight(256, 384, "e2m1")
    with pytest.raises(ValueError):
        L.prepare_mx_linear_weight(wp4, ws4, w_fmt="e2m1", a_fmt="e2m3")
    L.prepare_mx_linear_weight(
        wp4, ws4, w_fmt="e2m1", a_fmt="e3m2"
    )  # moe_gemm: K % 128 only


def test_prepare_minimax_shapes_moe_route():
    """Weight preparation at real MiniMax shapes on the CPU (the moe_gemm route works for
    N and K multiples of 128): layer shapes and fragment sizes."""
    for _name, n, k in SHAPES_TP1[2:4] + SHAPES_TP4[1:2]:
        wp, ws = _make_weight(n, k, "e2m3")
        w = L.prepare_mx_linear_weight(wp, ws, w_fmt="e2m3", a_fmt="e2m3")
        assert w.w.numel() == n * k * 3 // 4 and w.slab_n == (
            256 if n % 256 == 0 else 128
        )


def test_heuristics():
    for _name, n, k in SHAPES_TP1 + SHAPES_TP4:
        for m in MS + [2, 3, 33, 100, 129, 2047, 2048, 100000]:
            c = L.pick_mxscale_config(m, n, k, 256)
            assert c.tile_m in (32, 64, 128) and n % c.tile_n == 0 and k % c.tile_k == 0
            assert c.tile_n in (32, 64, 128)
            if c.split_k > 1:
                assert k % c.split_k == 0 and (k // c.split_k) % 256 == 0
                assert (k // c.split_k) % c.tile_k == 0
            slab = 256 if n % 256 == 0 else 128
            for a_fmt in ("e2m3", "e4m3"):
                sl = 128 if a_fmt == "e4m3" else slab
                s = L.pick_stage_config(m, n, a_fmt, sl, n * k)
                assert (
                    s.tile_m in (128, 256)
                    and s.tile_n % sl == 0
                    and s.tile_n in (128, 256)
                )
                assert s.ring in (2, 3) and s.group_m >= 1 and not s.half_tiles


def test_route_tables():
    ridx, texp = L.build_route_tables(5, 128, "cpu")
    assert texp.tolist() == [0, 0, 0, 0, 0, 5] and texp.dtype == torch.int32
    assert ridx.numel() == 5 * 128 and ridx.dtype == torch.int32
    a = L._route_tables(5, 128, "cpu", None)
    assert a is L._route_tables(5, 128, "cpu", None)  # built once per shape


def test_emulation_is_plain_math():
    # emulate_mx_linear = quantize-dequantize x, dequantize W, fp32 matmul, bf16
    n, k, m = 128, 512, 4
    wp, ws = _make_weight(n, k, "e2m3")
    x = _make_x(m, k)
    y = L.emulate_mx_linear(x, wp, ws, "e2m3", "e3m2")
    ref = (
        L.quant_dequant_act(x, "e3m2") @ L.dequant_weight(wp, ws, "e2m3").t()
    ).bfloat16()
    assert torch.equal(y, ref) and y.shape == (m, n) and torch.isfinite(y.float()).all()
    # activation QDQ error ordering: more mantissa bits, smaller error
    e = {f: rel_l2(L.quant_dequant_act(x, f), x) for f in ("e2m3", "e3m2", "e4m3")}
    assert e["e4m3"] < e["e2m3"] < e["e3m2"], e


# ------------------------------------------------------------------------------------
# GPU
# ------------------------------------------------------------------------------------

_W_CACHE = {}


def _gpu_weight(n, k, w_fmt, a_fmt, route=None):
    key = (n, k, w_fmt, a_fmt, route)
    if key not in _W_CACHE:
        if len(_W_CACHE) > 12:
            _W_CACHE.clear()
        wp, ws = _make_weight(n, k, w_fmt, seed=n + k, device="cuda")
        _W_CACHE[key] = (
            wp,
            ws,
            L.prepare_mx_linear_weight(wp, ws, w_fmt=w_fmt, a_fmt=a_fmt, route=route),
        )
    return _W_CACHE[key]


@needs_gpu
@pytest.mark.parametrize("w_fmt,a_fmt", PAIRS)
@pytest.mark.parametrize("shape", SHAPES, ids=[s[0] for s in SHAPES])
@pytest.mark.parametrize("m", MS)
def test_linear(w_fmt, a_fmt, shape, m):
    _name, n, k = shape
    wp, ws, w = _gpu_weight(n, k, w_fmt, a_fmt)
    x = _make_x(m, k, seed=m, device="cuda")
    y = L.flydsl_mx_linear(x, w)
    ref = L.emulate_mx_linear(x, wp, ws, w_fmt, a_fmt)
    assert y.shape == (m, n) and y.dtype == torch.bfloat16
    assert torch.isfinite(y.float()).all(), "non-finite output"
    err = rel_l2(y, ref)
    assert err <= 1e-2, (
        f"{w_fmt} x {a_fmt} {shape} M={m}: relative L2 {err:.3e} ({w.route})"
    )


@needs_gpu
def test_linear_bias_and_dtypes():
    n, k, m = 512, 6144, 17
    for w_fmt, a_fmt in (("e2m1", "e2m3"), ("e2m3", "e3m2"), ("e4m3", "e4m3")):
        wp, ws, w = _gpu_weight(n, k, w_fmt, a_fmt)
        x = _make_x(m, k, device="cuda")
        b = torch.randn(n, device="cuda").bfloat16()
        y = L.flydsl_mx_linear(x, w, bias=b)
        ref = (
            L.emulate_mx_linear(x, wp, ws, w_fmt, a_fmt).float() + b.float()
        ).bfloat16()
        assert rel_l2(y, ref) <= 1e-2
        y16 = L.flydsl_mx_linear(x.reshape(1, m, k), w, out_dtype=torch.float16)
        assert y16.shape == (1, m, n) and y16.dtype == torch.float16
        with pytest.raises(ValueError):
            L.flydsl_mx_linear(x.float(), w)


@needs_gpu
@pytest.mark.parametrize(
    "w_fmt,a_fmt", [("e2m1", "e2m3"), ("e4m3", "e2m3"), ("e2m1", "e4m3")]
)
@pytest.mark.parametrize("m", [1, 33, 512])
def test_routes_agree(w_fmt, a_fmt, m):
    """The mxscale route against the moe_gemm route on the pairs both run."""
    n, k = 1024, 6144
    wp, ws, w1 = _gpu_weight(n, k, w_fmt, a_fmt)
    if not L.mx_linear_supported(w_fmt, a_fmt, "moe_gemm"):
        pytest.skip("pair has one route")
    _, _, w2 = _gpu_weight(n, k, w_fmt, a_fmt, route="moe_gemm")
    x = _make_x(m, k, device="cuda")
    assert rel_l2(L.flydsl_mx_linear(x, w1), L.flydsl_mx_linear(x, w2)) <= 3e-3


@needs_gpu
@pytest.mark.parametrize("m", [1, 7, 32, 100])
def test_act_quant_layouts(m):
    """The mxscale fp6 A operand: relayout of the MoE row quantizer and the fused kernel,
    both bit-exact against quant_mx."""
    k = 1024
    x = _make_x(m, k, device="cuda")
    codes, sexp = Q.quant_mx(x.float(), "e2m3")
    want_a = L.fp6_codes_to_mxscale_rows(
        Q.pack6(codes.reshape(m, k // 32, 32)).reshape(m, -1), k
    )
    rows = (m + 31) // 32 * 32
    for impl in ("relayout", "fused"):
        os.environ[L.ACT_QUANT_ENV] = impl
        try:
            a, s = L._quant_a_mxscale(x, "e2m3", rows)
        finally:
            os.environ.pop(L.ACT_QUANT_ENV, None)
        # pad bytes (never read) are not compared
        got = a[:m].reshape(m, k // 32, 32)[..., :24]
        assert torch.equal(got, want_a.reshape(m, k // 32, 32)[..., :24]), impl
        want_s = L.shuffle_scale_mfma_tile(sexp, rows=rows)
        ss, ws_ = s.reshape(-1), want_s.reshape(-1)
        for r in range(m):
            for kb in range(k // 32):
                off = L.mfma_tile_scale_offset(r, kb, k // 32)
                assert ss[off] == ws_[off], (impl, r, kb)


@needs_gpu
def test_shuffles_match_aiter_gpu():
    from aiter.ops.shuffle import shuffle_scale, shuffle_weight

    w = torch.randint(0, 256, (512, 3072), dtype=torch.uint8, device="cuda")
    assert torch.equal(L.shuffle_weight_16x16(w), shuffle_weight(w, (16, 16)))
    s = torch.randint(0, 255, (100, 192), dtype=torch.uint8, device="cuda")
    assert torch.equal(L.shuffle_scale_mfma_tile(s), shuffle_scale(s))


# no GPU, FlyDSL needed: aiter's dry run compiles every kernel the host code reaches
try:
    import flydsl  # noqa: F401
    from aiter.aot.flydsl.dry_run import dry_run

    HAVE_FLYDSL = True
except Exception:
    HAVE_FLYDSL = False


@pytest.mark.skipif(not HAVE_FLYDSL, reason="needs FlyDSL (compile only, no GPU)")
@pytest.mark.parametrize("w_fmt,a_fmt", PAIRS)
@pytest.mark.parametrize("impl", ["relayout", "fused"])
def test_dry_compile(w_fmt, a_fmt, impl):
    """Every kernel of a pair compiles (nothing launches): the mxscale / mxfp8 GEMM at
    decode and prefill M, the MoE stage-2 GEMM at both tile heights, the fused fp6 mxscale
    quantizer. Shapes: MiniMax o_proj (N 6144, K 8192) and index_k (N 128, K 6144)."""
    if impl == "fused" and not (
        a_fmt == "e2m3" and L._ROUTE[(w_fmt, a_fmt)] == "mxscale"
    ):
        pytest.skip("the fused quantizer is the mxscale route's fp6 operand")
    os.environ[L.ACT_QUANT_ENV] = impl
    try:
        with dry_run("gfx950", 256):
            for n, k in ((6144, 8192), (128, 6144)):
                kb = {"e2m1": k // 2, "e4m3": k}.get(w_fmt, k * 3 // 4)
                wp = torch.empty(n, kb, dtype=torch.uint8, device="cuda")
                ws = torch.empty(n, k // 32, dtype=torch.uint8, device="cuda")
                w = L.prepare_mx_linear_weight(wp, ws, w_fmt=w_fmt, a_fmt=a_fmt)
                for m in (1, 64, 3000):
                    x = torch.empty(m, k, dtype=torch.bfloat16, device="cuda")
                    y = L.flydsl_mx_linear(x, w)
                    assert tuple(y.shape) == (m, n)
    finally:
        os.environ.pop(L.ACT_QUANT_ENV, None)
        # tables and launchers built on FakeTensors must not serve a real run
        L._route_tables.cache_clear()
        L._compiled_act_quant.cache_clear()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"] + sys.argv[1:]))
