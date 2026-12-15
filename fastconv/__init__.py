"""Fast conv path: replace the cuDNN 3x3 convolutions of PaperCNN with two Triton kernels.

    from fastconv import make_fast
    make_fast(model)          # model is CNNFieldCausalTransformer, already loaded (weights in fp32)

What changes
------------
* BatchNorm layers are folded into the preceding conv (exact in fp32).
* The CNN front-end runs in NHWC (channels_last) instead of NCHW, so no nchw<->nhwc
  transposes per conv.
* The 8 x (16->16) convs use the fused Winograd F(2x2,3x3) kernel; the residual add
  and ReLU are fused into its epilogue.
* stem[0] (2->16) and head (16->2) use the narrow-channel kernels (cuDNN is very bad
  on these: 11x and 5x slowdown respectively).
* Everything else (attention, Mamba, FNO refiner, encode, to_mask) is untouched.

Measured on RTX 5090, 21 frames, batch 1, bf16 (graph replay, incl. to_mask):
    1024^2:  5.69 ms/frame (stock)  ->  1.78 ms/frame  (3.20x)
    256^2 :  0.70 ms/frame (stock)  ->  0.35 ms/frame  (2.00x, real weights)
Numerics: metrics identical to the stock path (slope -0.804 -> -0.810, phase 1.287,
CV 0.342 -> 0.344, eff 13.9%); per-pixel masks differ by ~0.11 rad (4 LSB) because of
bf16 rounding — validate on hardware before relying on exact masks.
"""
import importlib.util
import pathlib

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = pathlib.Path(__file__).resolve().parent


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, _HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.REUSE_OUT = False        # chained calls must not reuse one output buffer
    return mod


_WINO = None
_NARROW = None


def _kernels():
    global _WINO, _NARROW
    if _WINO is None:
        _WINO = _load("fastconv_winograd16", "winograd16.py")
        _NARROW = _load("fastconv_narrow", "narrow.py")
    return _WINO, _NARROW


def fold_bn(cnn):
    """Fold every BatchNorm2d in the residual blocks into the preceding conv (fp32 exact)."""
    for blk in cnn.blocks:
        branch = blk.branch
        for ci, bi in ((0, 1), (3, 4)):
            conv, bn = branch[ci], branch[bi]
            w = conv.weight.detach().clone()
            bias = conv.bias.detach().clone()
            s = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
            conv.weight.data = w * s[:, None, None, None]
            conv.bias.data = (bias - bn.running_mean) * s + bn.bias.detach()
            branch[bi] = nn.Identity()


def make_fast(model):
    """Patch `model.cnn.forward` to the NHWC + Triton-kernel path (in place). Returns model."""
    win, nar = _kernels()
    cnn = model.cnn
    fold_bn(cnn)

    # bf16 copies of every conv's weights/bias, built outside inference_mode
    wd = {}
    for c in ([cnn.stem[0], cnn.stem[2], cnn.stem[4], cnn.head] +
              [blk.branch[i] for blk in cnn.blocks for i in (0, 3)]):
        wd[id(c)] = (c.weight.detach().to(torch.bfloat16).clone(),
                     c.bias.detach().to(torch.bfloat16).clone())

    def conv16(h, conv, relu=True, r=None):          # 16 -> 16, Winograd (+ residual epilogue)
        w, b = wd[id(conv)]
        return win.conv(h.contiguous(), w, b, relu=relu,
                        r=None if r is None else r.contiguous())

    def conv_narrow(h, conv, relu):                  # 2 -> 16 (stem) / 16 -> 2 (head)
        w, b = wd[id(conv)]
        return nar.conv(h.contiguous(), w, b, relu)

    def forward(x):                                  # x: [B, 2, H, W] NCHW (stock input)
        h = x.permute(0, 2, 3, 1).contiguous()       # NHWC
        st = cnn.stem
        h = conv_narrow(h, st[0], True)              # 2 -> 16 + ReLU
        h = conv16(h, st[2])                         # 16 -> 16 + ReLU
        h = conv16(h, st[4])
        for blk in cnn.blocks:
            b = blk.branch
            y = conv16(h, b[0])                      # conv + ReLU
            h = conv16(y, b[3], relu=True, r=h)      # conv + residual + ReLU in one kernel
        h2 = conv_narrow(h, cnn.head, False)         # 16 -> 2, no ReLU
        return h2[..., 0].contiguous(), h2[..., 1].contiguous()

    cnn.forward = forward
    return model
