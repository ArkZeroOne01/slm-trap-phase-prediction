# fastconv — 用 Triton 卷积替换 PaperCNN 的 cuDNN 路径

## 用法（一行）

```python
from fastconv import make_fast
model = make_fast(model)      # model 是 CNNFieldCausalTransformer（权重已加载）
```

之后照常 `model(x)`。也可直接用 CLI：

```bash
python predict_fast.py example_input.npz --output out.npz --compare
```

## 改了什么（其余一律不动）

1. BatchNorm 折进前面的卷积（fp32 精确等价）；
2. CNN 前端走 NHWC，免掉每层 nchw↔nhwc 转置；
3. 8 层 16→16 卷积 → 融合 Winograd F(2×2,3×3) kernel（残差+ReLU 融进 epilogue）；
4. stem 首层 2→16、head 16→2 → 窄通道 kernel（cuDNN 在这两层分别慢 5× / 11×）；
5. attention / Mamba / FNO 精修 / encode / to_mask 完全未改。

## 实测（RTX 5090，21 帧，含 to_mask，graph 重放）

| 网格 | 原版 | fastconv | 加速 |
|---|---|---|---|
| 1024² | 5.69 ms/帧 | **1.78** | **3.20×** |
| 256²（真权重） | 0.70 | **0.35** | 2.00× |

逐阱相位/强度指标与原始路径一致（slope −0.804 → −0.810，phase 1.287→1.287，CV 0.342→0.344）；
**逐像素 mask 平均差 0.11 rad（≈4 LSB）**——bf16 舍入所致，要逐位一致就用原路径。

## 依赖

torch（CUDA 版）+ triton（3.x）。kernel 只支持 CIN=COUT=16、k=3、pad=1、NHWC bf16，
其它通道数自动退回 `F.conv2d`。
