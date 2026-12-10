# Mamba Spatial 光阱相位预测

用于从 20×20、80% 随机装载的初始阵列中选出的 256 条光阱轨迹，目标为居中的 16×16 方阵。模型使用 256×256 输入输出和原版全分辨率相位 FNO。需要支持 BF16 的 NVIDIA CUDA GPU、CUDA 版 PyTorch、NumPy，以及与 PyTorch 和 CUDA 兼容的 `mamba-ssm`。

## 运行示例

进入本目录运行：

```bash
python predict.py example_input.npz --output prediction.npz
```

默认加载本目录的 `weights.pt`，也可用 `--weights` 指定。输出路径应为新文件。Python 中也可以调用：

```python
from predict import predict
slm_phase = predict("example_input.npz")
```

## 输入格式

输入为 NPZ 文件，两项均为 float32，帧按时间排列，同一索引始终代表同一光阱。

| 键 | 形状 | 含义 |
|---|---|---|
| `q_xy` | `[21, 256, 2]` | 每帧 256 个目标光阱的位置，顺序为 x、y；以焦平面中心为原点，单位为傅里叶网格的一格 |
| `trap_phase` | `[21, 256]` | 对应位置的逐帧 WPGS 光阱相位，单位为弧度 |

示例中一格对应 0.48828125 μm。坐标的四像素编码邻域需在网格内，且同帧不同光阱的邻域不能重叠。示例文件已包含匹配后的轨迹和 WPGS 输入相位。脚本从这些数组开始预测。

## 输出格式

`prediction.npz` 中的 `slm_phase` 是 `[21, 256, 256]` 的 float32 数组，轴顺序为帧、行、列，值为 `[0, 2π)` 内的 SLM 相位（弧度）。
