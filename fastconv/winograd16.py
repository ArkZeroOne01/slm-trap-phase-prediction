"""Winograd F(2x2,3x3) conv3x3 for NHWC bf16, 16 -> 16 channels, fully fused.

Entry point
-----------
    conv(x, w, b, relu: bool) -> Tensor
    x : [1,H,W,16] bf16 contiguous NHWC,  w : [16,16,3,3] bf16,  b : [16] bf16
    padding = 1, output NHWC [1,H,W,16]

Why it is fast
--------------
Winograd F(2x2,3x3) replaces the 9x9 direct stencil by 16 point-wise products per
2x2 output tile (2.25x fewer MACs).  Everything is fused into one Triton kernel:

  * for each of the 4 input rows of a tile we load one *contiguous* 4x16 = 128 B
    slab (the 4x4 input patch, NHWC) -> perfectly coalesced, 4 load instructions
    per tile instead of 16 strided 32 B ones;
  * the row transform t = B^T d is element-wise on that slab (coefficients 0,+-1);
  * the column transform is folded into the pre-transformed weights, so each row
    becomes a single tl.dot([BM,64] x [64,32]): the 32 output columns are
    (S_i | T_i), i.e. the two output pixels of the tile side by side;
  * (y00|y01) = a0+a1+a2 and (y10|y11) = a1-a2-a3 are 64 B contiguous stores.

Numerics: only the tl.dot inputs are rounded to bf16, all sums run in fp32, so
max_abs_diff vs cuDNN bf16 is ~1 output-ulp (0.031 for this data).

Launch overhead matters at these sizes (~0.03 ms), so the kernel is launched
through the compiled-kernel object instead of the Triton dispatcher, and the
weight transform, output buffer and stream handle are cached.
"""
import weakref

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

BLOCK_M = 64          # 2x2 tiles per program (tile columns)
WARPS = 4
REUSE_OUT = True      # reuse one output buffer per shape (no per-call allocation).
                      # Set False to get a fresh tensor per call (+1-2 us/call).


# --------------------------------------------------------------------------- #
# host side: G g G^T with the column transform folded into the weights
#
# Cached per weight *object* (id + weakref + version) -- a conv chain cycles
# through N different weight tensors, so a single-entry cache would rebuild the
# transform on every call (and, during CUDA graph capture, the old version's
# host->device copy of G made capture fail).
# The transform itself uses only element-wise/stack ops on device tensors: no
# host->device copies, no fp64, no python-side slicing loop -> cheap and
# capture-safe.
# --------------------------------------------------------------------------- #
_WCACHE = {}                      # id(w) -> (weakref(w), W2, version)
_G = ((1.0, 0.0, 0.0),
      (0.5, 0.5, 0.5),
      (0.5, -0.5, 0.5),
      (0.0, 0.0, 1.0))


def _wver(w):
    """Version counter, or None for inference tensors (immutable -> identity is enough)."""
    if w.is_inference():
        return None
    return w._version


def _build_weights(w):
    """[CO,CI,3,3] -> [4,64,32] bf16.  G g G^T by hand (G rows are 0/1/+-1/2), then the
    column transform folded in.  W2[i][j*16:(j+1)*16, 0:16] weights output pixel 0 and
    columns 16:32 weight pixel 1 for transform point (i, column block j)."""
    g = w.detach().float()                                   # no host copy
    # G g : filter-row axis
    r0 = g[:, :, 0, :]
    r1 = 0.5 * (g[:, :, 0, :] + g[:, :, 1, :] + g[:, :, 2, :])
    r2 = 0.5 * (g[:, :, 0, :] - g[:, :, 1, :] + g[:, :, 2, :])
    r3 = g[:, :, 2, :]
    t = torch.stack((r0, r1, r2, r3), dim=2)                 # [co,ci,i,3]
    # (G g) G^T : filter-column axis
    c0 = t[:, :, :, 0]
    c1 = 0.5 * (t[:, :, :, 0] + t[:, :, :, 1] + t[:, :, :, 2])
    c2 = 0.5 * (t[:, :, :, 0] - t[:, :, :, 1] + t[:, :, :, 2])
    c3 = t[:, :, :, 2]
    U = torch.stack((c0, c1, c2, c3), dim=3)                 # [co,ci,i,j]
    U = U.permute(2, 3, 1, 0).contiguous()                   # [i,j,ci,co]
    U0, U1, U2, U3 = U[:, 0], U[:, 1], U[:, 2], U[:, 3]      # [i,ci,co]
    Z = torch.zeros_like(U0)
    # pixel 0: S_i = t0*U0 + t1*(U1-U2) + t2*(U1+U2-U0)   (V_i0..V_i2)
    # pixel 1: T_i = t1*(U1+U2-U3) + t2*(U1-U2) + t3*U3   (V_i1..V_i3)
    WS = torch.stack((U0, U1 - U2, U1 + U2 - U0, Z), dim=1)  # [i,j,ci,co]
    WT = torch.stack((Z, U1 + U2 - U3, U1 - U2, U3), dim=1)
    W2 = torch.cat((WS, WT), dim=-1)                         # [i,j,ci,32]
    return W2.reshape(4, 4 * w.shape[1], 32).contiguous().to(torch.bfloat16)


def _weights(w):
    """Cached [4,64,32] bf16 transform of w (multi-entry: one per weight object)."""
    key = id(w)
    ent = _WCACHE.get(key)
    if ent is not None:
        ref, W2, ver = ent
        if ref() is w and ver == _wver(w):
            return W2
    W2 = _build_weights(w)
    STATS["weight_builds"] += 1
    if len(_WCACHE) > 64:                # bounded; conv nets have few layers
        _WCACHE.clear()
    _WCACHE[key] = (weakref.ref(w), W2, _wver(w))
    return W2


@triton.jit
def _body(X, W2, Bs, Y, R, th, tw, k, nn, H: tl.constexpr, W: tl.constexpr,
          BLOCK_M: tl.constexpr, RELU: tl.constexpr, CC: tl.constexpr,
          MASKED: tl.constexpr, RESID: tl.constexpr):
    """One program: BLOCK_M 2x2 tiles of output rows (2th, 2th+1).

    MASKED is a compile-time flag: border programs need the zero padding handled
    with real masks, inner programs read a fully in-range window and use plain
    loads / plain stores (the compares + `other=0` selects were costing about as
    much ALU as the Winograd transform itself).
    """
    if MASKED:
        okw = tw < (W // 2)
        blk = k // CC
        cmask = okw[:, None] & (((2 * tw - 1)[:, None] + blk[None, :]) >= 0) \
            & (((2 * tw - 1)[:, None] + blk[None, :]) < W)
    d = ()
    for a in tl.static_range(4):                 # 4 input rows of the 4x4 patch
        hh = 2 * th - 1 + a
        if MASKED:
            okh = (hh >= 0) & (hh < H)
            hc = tl.minimum(tl.maximum(hh, 0), H - 1)
            off = ((hc * W + 2 * tw - 1)[:, None]) * CC + k[None, :]
            d = d + (tl.load(X + off, mask=cmask & okh, other=0.0),)
        else:
            off = ((hh * W + 2 * tw - 1)[:, None]) * CC + k[None, :]
            d = d + (tl.load(X + off),)

    y_top = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
    y_bot = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
    for i in tl.static_range(4):
        if i == 0:                               # t = B^T d, row i
            t = d[0] - d[2]
        elif i == 1:
            t = d[1] + d[2]
        elif i == 2:
            t = d[2] - d[1]
        else:
            t = d[1] - d[3]
        B = tl.load(W2 + i * 2048 + k[:, None] * 32 + nn[None, :])
        a = tl.dot(t.to(tl.bfloat16), B, out_dtype=tl.float32)
        if i == 0:
            y_top = a
        elif i == 1:
            y_top = y_top + a
            y_bot = a
        elif i == 2:
            y_top = y_top + a
            y_bot = y_bot - a
        else:
            y_bot = y_bot - a

    bias = tl.load(Bs + (nn % CC)).to(tl.float32)
    y_top = y_top + bias
    y_bot = y_bot + bias
    base = ((2 * th * W + 2 * tw)[:, None]) * CC + nn[None, :]
    if RESID:                                    # fused  relu(x + conv)  epilogue
        if MASKED:
            rm = (tw < (W // 2))[:, None]
            y_top = y_top + tl.load(R + base, mask=rm, other=0.0).to(tl.float32)
            y_bot = y_bot + tl.load(R + base + W * CC, mask=rm, other=0.0).to(tl.float32)
        else:
            y_top = y_top + tl.load(R + base).to(tl.float32)
            y_bot = y_bot + tl.load(R + base + W * CC).to(tl.float32)
    if RELU:
        y_top = tl.maximum(y_top, 0.0)
        y_bot = tl.maximum(y_bot, 0.0)
    if MASKED:
        msk = (tw < (W // 2))[:, None]
        tl.store(Y + base, y_top.to(tl.bfloat16), mask=msk)
        tl.store(Y + base + W * CC, y_bot.to(tl.bfloat16), mask=msk)
    else:
        tl.store(Y + base, y_top.to(tl.bfloat16))
        tl.store(Y + base + W * CC, y_bot.to(tl.bfloat16))


@triton.jit
def _wino_f2(X, W2, Bs, Y, R, H: tl.constexpr, W: tl.constexpr, TW: tl.constexpr,
             BLOCK_M: tl.constexpr, RELU: tl.constexpr, CC: tl.constexpr,
             NBLK: tl.constexpr, NROW: tl.constexpr, RESID: tl.constexpr):
    # th on the fast axis: consecutive CTAs are vertically adjacent tile rows, so the
    # two input rows a tile row shares with its neighbour stay hot (measured -0.3% end
    # to end; identical in isolation where everything is L2 resident anyway).
    th = tl.program_id(0)
    pid = tl.program_id(1)
    tw = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    k = tl.arange(0, 64)
    nn = tl.arange(0, 32)
    if (pid > 0) & (pid < NBLK - 1) & (th > 0) & (th < NROW - 1):
        _body(X, W2, Bs, Y, R, th, tw, k, nn, H, W, BLOCK_M, RELU, CC, False, RESID)
    else:
        _body(X, W2, Bs, Y, R, th, tw, k, nn, H, W, BLOCK_M, RELU, CC, True, RESID)


# --------------------------------------------------------------------------- #
# launch plumbing (cached plan / weight transform / output buffer)
# --------------------------------------------------------------------------- #
_PLAN = {}      # (H, W, relu, cin) -> (CompiledKernel, grid_x, grid_y)
_OBUF = {}      # (N, H, W, cout, dtype, device) -> out tensor

DEBUG = False   # True -> print which path each new (shape, kind) takes
STATS = {"kernel": 0, "fallback": 0, "fastpath": 0,
         "weight_builds": 0, "plans": 0, "seen": set()}


def stats():
    """Which path did conv() take?  {'kernel': n, 'fallback': n, ...}"""
    d = {k: (len(v) if k == "seen" else v) for k, v in STATS.items()}
    return d


def _note(kind, x, w, relu):
    """(DEBUG) announce a path once per (kind, shape, relu)."""
    key = (kind, x.shape[1], x.shape[2], x.shape[3], bool(relu))
    if DEBUG and key not in STATS["seen"]:
        STATS["seen"].add(key)
        print(f"[w2_winograd] path={kind} x={tuple(x.shape)} contig={x.is_contiguous()} "
              f"stride={x.stride()} dtype={x.dtype} w={tuple(w.shape)} "
              f"wcontig={w.is_contiguous()} relu={bool(relu)}", flush=True)


def _plan(x, w, b, relu, resid):
    H, W = x.shape[1], x.shape[2]
    cin = x.shape[3]
    key = (H, W, bool(relu), cin, bool(resid))
    ent = _PLAN.get(key)
    if ent is not None:
        return ent
    gx, gy = triton.cdiv(W // 2, BLOCK_M), H // 2
    y0 = torch.empty((1, H, W, w.shape[0]), device=x.device, dtype=x.dtype)
    ck = _wino_f2.warmup(x, _weights(w), b, y0, x, H, W, W // 2, BLOCK_M, bool(relu), cin,
                         gx, gy, bool(resid), grid=(gy, gx, 1), num_warps=WARPS)
    STATS["plans"] += 1
    ent = (ck, gy, gx)                       # launch order: g0 = tile rows, g1 = column blocks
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
    """cuDNN path for everything the kernel does not specialise (uses channels_last,
    so it runs the fast cuDNN algorithm, not a strided NCHW one)."""
    xc = x.permute(0, 3, 1, 2)
    if not xc.is_contiguous(memory_format=torch.channels_last):
        xc = xc.contiguous(memory_format=torch.channels_last)
    y = F.conv2d(xc, w, b, padding=1)
    if relu:
        y = F.relu(y)
    return y.permute(0, 2, 3, 1).contiguous()


_FAST = None      # (x, w, wver, relu, resid, ck, gx, gy, U, y, dev, r)


def conv(x, w, b, relu=True, r=None):
    """conv3x3(x) [+ bias] [+ r] [+ relu], NHWC bf16.

    r: optional NHWC residual of the same shape as the output; when given it is added
    inside the kernel epilogue (saves the separate `h + y` and `relu` kernels -- the
    usual residual-block pattern `h = relu(h + conv(y))` becomes one kernel).
    """
    global _FAST
    resid = r is not None
    f = _FAST
    if f is not None and f[0] is x and f[1] is w and f[2] == _wver(w) and f[3] == relu \
            and f[4] == resid and f[11] is r:
        STATS["fastpath"] += 1
        ck, gx, gy, U, y, dev = f[5], f[6], f[7], f[8], f[9], f[10]
        if not REUSE_OUT:
            y = torch.empty_like(y)
    else:
        H, W, cin = x.shape[1], x.shape[2], x.shape[3]
        if cin != 16 or w.shape[0] != 16 or H % 2 or W % 2:
            STATS["fallback"] += 1
            _note("fallback/cuDNN", x, w, relu)
            y = _fallback(x, w, b, relu)
            return y if not resid else (torch.relu(y + r) if relu else y + r)
        if not x.is_contiguous():
            x = x.contiguous()
        _note("winograd" + ("+resid" if resid else ""), x, w, relu)
        ck, gx, gy = _plan(x, w, b, relu, resid)
        U = _weights(w)
        y = _out_buf(x, w.shape[0])
        dev = torch.cuda.current_device()
        _FAST = (x, w, _wver(w), relu, resid, ck, gx, gy, U, y, dev, r)
    if r is not None and r is y:
        # REUSE_OUT handed us the same buffer we must read as the residual: writing it
        # in place would corrupt the epilogue.  Give this call a private buffer.
        y = torch.empty_like(y)
    STATS["kernel"] += 1
    ck.run(gx, gy, 1, torch._C._cuda_getCurrentRawStream(dev), ck.function,
           ck.packed_metadata, None, None, None, x, U, b, y, x if r is None else r)
    return y
