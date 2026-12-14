import argparse
from pathlib import Path

import numpy as np
import torch

from model import CNNFieldCausalTransformer
from paper_ops import check_inputs, encode, to_mask

ROOT = Path(__file__).resolve().parent


@torch.inference_mode()
def predict(input_path, weights_path=ROOT / "weights.pt"):
    with np.load(input_path, allow_pickle=False) as data:
        q = data["q_xy"].astype(np.float32)
        phase = data["trap_phase"].astype(np.float32)
    if q.shape != (21, 256, 2) or phase.shape != (21, 256):
        raise ValueError("Expected q_xy [21, 256, 2] and trap_phase [21, 256]")
    if not np.isfinite(q).all() or not np.isfinite(phase).all():
        raise ValueError("Input values must be finite")
    device = torch.device("cuda")
    model = CNNFieldCausalTransformer(
        size=256, patch=8, width=32, heads=4, memory_grid=4, history_frames=20
    ).to(device).eval()
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    q, phase = torch.from_numpy(q).to(device), torch.from_numpy(phase).to(device)
    check_inputs(q, phase, 256)      # 一次性校验（两次同步），逐帧不再校验
    history = None
    masks = []
    for frame in range(21):
        x = encode(q[frame:frame + 1], phase[frame:frame + 1], 256, validate=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            (amp, focal_phase), history = model.step(x, history)
        masks.append(to_mask(amp, focal_phase)[0].remainder(2 * torch.pi))
    return torch.stack(masks).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description="Predict 21 SLM phase maps.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights.pt")
    parser.add_argument("--output", type=Path, default=Path("prediction.npz"))
    args = parser.parse_args()
    result = predict(args.input, args.weights)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, slm_phase=result)


if __name__ == "__main__":
    main()
