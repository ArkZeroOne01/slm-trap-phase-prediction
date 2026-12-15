"""Fast-drop-in predictor: same CLI/interface as predict.py, but with the Triton conv path.

    python predict_fast.py example_input.npz --weights weights.pt --output out.npz
    python predict_fast.py example_input.npz --compare            # also prints stock vs fast
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from encoding import encode, to_mask
from model import CNNFieldCausalTransformer
from fastconv import make_fast

ROOT = Path(__file__).resolve().parent


@torch.inference_mode()
def predict(input_path, weights_path=ROOT / "weights.pt", fast=True, compare=False):
    with np.load(input_path, allow_pickle=False) as src:
        q = src["q_xy"].astype(np.float32)
        phase = src["trap_phase"].astype(np.float32)
    if q.shape != (21, 96, 2) or phase.shape != (21, 96):
        raise ValueError("Expected q_xy [21, 96, 2] and trap_phase [21, 96]")
    if not np.isfinite(q).all() or not np.isfinite(phase).all():
        raise ValueError("Inputs must be finite")
    device = torch.device("cuda")

    def build():
        m = CNNFieldCausalTransformer(size=256, patch=8, width=32, heads=4,
                                      memory_grid=4, history_frames=20).to(device).eval()
        m.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        return m

    x = encode(torch.from_numpy(q).to(device), torch.from_numpy(phase).to(device), 256).unsqueeze(0)

    m_fast = make_fast(build())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        amp, fph = m_fast(x)
    mask_fast = to_mask(amp[0], fph[0]).remainder(2 * torch.pi)

    if compare:
        m_ref = build()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            amp0, fph0 = m_ref(x)
        mask_ref = to_mask(amp0[0], fph0[0]).remainder(2 * torch.pi)
        d = torch.abs(torch.angle(torch.exp(1j * (mask_fast - mask_ref))))
        print(f"[compare] per-pixel phase diff: mean {float(d.mean()):.4f} rad, max {float(d.max()):.4f} rad")
        return mask_fast.cpu().numpy(), mask_ref.cpu().numpy()
    return mask_fast.cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("--weights", type=Path, default=ROOT / "weights.pt")
    ap.add_argument("--output", type=Path, default=Path("prediction_fast.npz"))
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    if a.compare:
        result, _ref = predict(a.input, a.weights, compare=True)
    else:
        result = predict(a.input, a.weights, compare=False)
    with a.output.open("xb") as f:
        np.savez_compressed(f, slm_phase=result)
    print(a.output)


if __name__ == "__main__":
    main()
