"""Narrow-channel conv3x3 for NHWC bf16 (padding=1): 2->16 and 16->2.

    conv(x, w, b, relu: bool) -> Tensor
    x: [1,H,W,CIN] bf16 contiguous, w: [COUT,CIN,3,3] bf16, b: [COUT] bf16

Why these are not cuDNN's friends: with CIN=2 (K = 9*2 = 18) or COUT=2 (N = 2) the
128x128 / 64x64 tiling of a tensor-core implicit GEMM is almost entirely padding.
Both layers do only 288 MACs per output pixel, so the practical limit is the
*element* bandwidth (a 16-channel feature map is 32 B/px), not the arithmetic.

The two kernels therefore avoid tl.dot entirely and use plain fp32 FMA with the
channel axis in registers:

  * 2->16: for each of the 9 taps, load the two input channels of a row block as a
    contiguous [BM,2] chunk, `tl.split` it into the two channels, and accumulate the
    2x16 outer product into a [BM,16] fp32 accumulator.  18 FMA lanes / pixel.
  * 16->2: for each tap, load the 16-channel [BM,16] chunk and reduce it against the
    two weight rows with tl.sum(axis=1) (the channel axis is per-thread, so this is
    a register reduction, no shuffles); the two results are `tl.join`ed into a
    [BM,2] store.

Same launch plumbing as w2_winograd/impl.py: per-weight-object cached weight packing,
compiled-kernel fast launch, optional output-buffer reuse, DEBUG + stats().
"""
import weakref

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

CIN_A, COUT_A = 2, 16
BMA = 128            # pixels per program, 2->16
WARPS_A = 2
BMB = 256            # pixels per program, 16->2
WARPS_B = 8

REUSE_OUT = True     # reuse one output buffer per shape (set False in a conv chain)
DEBUG = False
STATS = {"c2to16": 0, "c16to2": 0, "fallback": 0, "fastpath": 0,
         "weight_builds": 0, "plans": 0, "seen": set()}


def stats():
    return {k: (len(v) if k == "seen" else v) for k, v in STATS.items()}


def _note(kind, x, w, relu):
    key = (kind, x.shape[1], x.shape[2], x.shape[3], w.shape[0], bool(relu))
    if DEBUG and key not in STATS["seen"]:
        STATS["seen"].add(key)
        print(f"[narrow] path={kind} x={tuple(x.shape)} contig={x.is_contiguous()} "
              f"stride={x.stride()} w={tuple(w.shape)} relu={bool(relu)}", flush=True)


# --------------------------------------------------------------------------- #
# weight packing, cached per weight object (id + weakref + version)
# --------------------------------------------------------------------------- #
_WCACHE = {}


def _wver(w):
    return None if w.is_inference() else w._version


def _pack(w, kind):
    """both layouts are fp32 (the kernels do fp32 FMA):

    c2to16: [9, 32]   rows [tap][cin*16 + cout]    (kernel reads two 16-wide halves)
    c16to2: [2, 144]  rows [cout][tap*16 + cin]    (kernel reduces over the 16 lanes)
    """
    if kind == "c2to16":
        return w.detach().permute(2, 3, 1, 0).reshape(9, 32).contiguous()
    return w.detach().permute(0, 2, 3, 1).reshape(2, 144).contiguous()


def _weights(w, kind):
    key = (id(w), kind)
    ent = _WCACHE.get(key)
    if ent is not None:
        ref, val, ver = ent
        if ref() is w and ver == _wver(w):
            return val
    val = _pack(w, kind)
    STATS["weight_builds"] += 1
    if len(_WCACHE) > 64:
        _WCACHE.clear()
    _WCACHE[key] = (weakref.ref(w), val, _wver(w))
    return val


# --------------------------------------------------------------------------- #
# 2 -> 16
# --------------------------------------------------------------------------- #
@triton.jit
def _conv_2to16(X, WT, Bs, Y, H: tl.constexpr, W: tl.constexpr,
                BM: tl.constexpr, RELU: tl.constexpr):
    pid = tl.program_id(0)
    h = tl.program_id(1)
    offs = pid * BM + tl.arange(0, BM)
    oc = tl.arange(0, 16)
    mrow = offs < W
    acc = tl.zeros((BM, 16), dtype=tl.float32)
    for tap in tl.static_range(9):
        dy = tap // 3 - 1
        dx = tap % 3 - 1
        yy = h + dy
        okh = (yy >= 0) & (yy < H)
        yc = tl.minimum(tl.maximum(yy, 0), H - 1)
        xx = offs + dx
        msk = mrow & (xx >= 0) & (xx < W) & okh
        xc = tl.minimum(tl.maximum(xx, 0), W - 1)
        xv = tl.load(X + (yc * W + xc)[:, None] * 2 + tl.arange(0, 2)[None, :],
                     mask=msk[:, None], other=0.0)
        a, b = tl.split(xv)                       # each [BM] bf16
        w0 = tl.load(WT + tap * 32 + oc).to(tl.float32)
        w1 = tl.load(WT + tap * 32 + 16 + oc).to(tl.float32)
        acc += a.to(tl.float32)[:, None] * w0[None, :] + b.to(tl.float32)[:, None] * w1[None, :]
    bias = tl.load(Bs + oc).to(tl.float32)
    acc = acc + bias[None, :]
    if RELU:
        acc = tl.maximum(acc, 0.0)
    tl.store(Y + (h * W + offs)[:, None] * 16 + oc[None, :],
             acc.to(tl.bfloat16), mask=mrow[:, None])


# --------------------------------------------------------------------------- #
# 16 -> 2
# --------------------------------------------------------------------------- #
@triton.jit
def _conv_16to2(X, WT, Bs, Y, H: tl.constexpr, W: tl.constexpr,
                BM: tl.constexpr, RELU: tl.constexpr):
    pid = tl.program_id(0)
    h = tl.program_id(1)
    offs = pid * BM + tl.arange(0, BM)
    oc = tl.arange(0, 16)
    mrow = offs < W
    acc0 = tl.zeros((BM,), dtype=tl.float32)
    acc1 = tl.zeros((BM,), dtype=tl.float32)
    for tap in tl.static_range(9):
        dy = tap // 3 - 1
        dx = tap % 3 - 1
        yy = h + dy
        okh = (yy >= 0) & (yy < H)
        yc = tl.minimum(tl.maximum(yy, 0), H - 1)
        xx = offs + dx
        msk = mrow & (xx >= 0) & (xx < W) & okh
        xc = tl.minimum(tl.maximum(xx, 0), W - 1)
        xv = tl.load(X + (yc * W + xc)[:, None] * 16 + oc[None, :],
                     mask=msk[:, None], other=0.0).to(tl.float32)
        w0 = tl.load(WT + tap * 16 + oc).to(tl.float32)
        w1 = tl.load(WT + 144 + tap * 16 + oc).to(tl.float32)
        acc0 += tl.sum(xv * w0[None, :], axis=1)
        acc1 += tl.sum(xv * w1[None, :], axis=1)
    acc0 += tl.load(Bs + 0).to(tl.float32)
    acc1 += tl.load(Bs + 1).to(tl.float32)
    if RELU:
        acc0 = tl.maximum(acc0, 0.0)
        acc1 = tl.maximum(acc1, 0.0)
    out = tl.join(acc0, acc1)                     # [BM, 2]
    tl.store(Y + (h * W + offs)[:, None] * 2 + tl.arange(0, 2)[None, :],
             out.to(tl.bfloat16), mask=mrow[:, None])


# --------------------------------------------------------------------------- #
# launch plumbing
# --------------------------------------------------------------------------- #
_PLAN = {}
_OBUF = {}


def _plan(x, w, b, relu, kind):
    H, W = x.shape[1], x.shape[2]
    key = (H, W, bool(relu), kind)
    ent = _PLAN.get(key)
    if ent is not None:
        return ent
    if kind == "c2to16":
        kfn, bm, warps, cout = _conv_2to16, BMA, WARPS_A, 16
    else:
        kfn, bm, warps, cout = _conv_16to2, BMB, WARPS_B, 2
    gx, gy = triton.cdiv(W, bm), H
    y0 = torch.empty((1, H, W, cout), device=x.device, dtype=x.dtype)
    ck = kfn.warmup(x, _weights(w, kind), b, y0, H, W, bm, bool(relu),
                    grid=(gx, gy, 1), num_warps=warps)
    STATS["plans"] += 1
    ent = (ck, gx, gy)
    _PLAN[key] = ent
    return ent


def _out_buf(x, cout):
    if not REUSE_OUT:
        return torch.empty((x.shape[0], x.shape[1], x.shape[2], cout),
                           device=x.device, dtype=x.dtype)
    key = (x.shape[0], x.shape[1], x.shape[2], cout, x.dtype, x.device.index)
    y = _OBUF.get(key)
    if y is None:
        y = torch.empty((x.shape[0], x.shape[1], x.shape[2], cout),
                        device=x.device, dtype=x.dtype)
        _OBUF.clear()
        _OBUF[key] = y
    return y


def _fallback(x, w, b, relu):
    xc = x.permute(0, 3, 1, 2)
    if not xc.is_contiguous(memory_format=torch.channels_last):
        xc = xc.contiguous(memory_format=torch.channels_last)
    y = F.conv2d(xc, w, b, padding=1)
    if relu:
        y = F.relu(y)
    return y.permute(0, 2, 3, 1).contiguous()


_FAST = None


def conv(x, w, b, relu=True):
    global _FAST
    cin, cout = x.shape[3], w.shape[0]
    f = _FAST
    if f is not None and f[0] is x and f[1] is w and f[2] == _wver(w) and f[3] == relu:
        STATS["fastpath"] += 1
        kind, ck, gx, gy, WT, y, dev = f[4], f[5], f[6], f[7], f[8], f[9], f[10]
        if not REUSE_OUT:
            y = torch.empty_like(y)
    else:
        if (cin, cout) == (CIN_A, COUT_A):
            kind = "c2to16"
        elif (cin, cout) == (16, 2):
            kind = "c16to2"
        else:
            STATS["fallback"] += 1
            _note("fallback/cuDNN", x, w, relu)
            return _fallback(x, w, b, relu)
        if not x.is_contiguous():
            x = x.contiguous()
        _note("narrow-" + kind, x, w, relu)
        ck, gx, gy = _plan(x, w, b, relu, kind)
        WT = _weights(w, kind)
        y = _out_buf(x, cout)
        dev = torch.cuda.current_device()
        _FAST = (x, w, _wver(w), relu, kind, ck, gx, gy, WT, y, dev)
    STATS[kind] += 1
    ck.run(gx, gy, 1, torch._C._cuda_getCurrentRawStream(dev), ck.function,
           ck.packed_metadata, None, None, None, x, WT, b, y)
    return y
