"""Check that the shipped weights reproduce `+trap_phase` (not its conjugate).

    python verify_phase.py

Offline check, no SLM hardware: builds the model, runs it on example_input.npz,
propagates each mask to the focal plane and compares the per-trap phase with the
requested `trap_phase`.

Reported per variant:
  slope      regression slope of (measured pairwise phase difference) against
             (requested pairwise phase difference) -- +1 = correct, -1 = conjugated
  phase_err  mean |error| after removing one global offset per frame (rad)
  cv / eff   per-trap intensity spread and the energy fraction inside 5x5 ROIs;
             these must be identical for both variants (conjugation preserves |E|)
"""
import numpy as np
import torch

from encoding import encode, to_mask
from model import CNNFieldCausalTransformer

S = 256
HERE = __import__("pathlib").Path(__file__).resolve().parent


def propagate(mask):
    """SLM plane -> focal plane (inverse of the transform used by to_mask)."""
    return torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(mask, dim=(-2, -1)), norm="ortho"),
        dim=(-2, -1),
    )


def bilinear(field, q):
    xy = q + S / 2
    ij = np.floor(xy).astype(int)
    fr = xy - ij
    i0, i1 = ij[:, 1], ij[:, 1] + 1
    j0, j1 = ij[:, 0], ij[:, 0] + 1
    f = field
    return ((1 - fr[:, 0]) * (1 - fr[:, 1]) * f[i0, j0] + fr[:, 0] * (1 - fr[:, 1]) * f[i0, j1]
            + (1 - fr[:, 0]) * fr[:, 1] * f[i1, j0] + fr[:, 0] * fr[:, 1] * f[i1, j1])


@torch.inference_mode()
def main():
    with np.load(HERE / "example_input.npz", allow_pickle=False) as src:
        q = src["q_xy"].astype(np.float32)
        phi = src["trap_phase"].astype(np.float32)

    model = CNNFieldCausalTransformer(
        size=256, patch=8, width=32, heads=4, memory_grid=4, history_frames=20
    ).cuda().eval()
    model.load_state_dict(torch.load(HERE / "weights.pt", map_location="cpu", weights_only=True),
                          strict=True)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        amplitude, focal_phase = model(
            encode(torch.from_numpy(q).cuda(), torch.from_numpy(phi).cuda(), S).unsqueeze(0)
        )

    for tag, phase in (("raw   focal_phase", focal_phase[0]),
                       ("fixed -focal_phase", -focal_phase[0])):
        mask = to_mask(amplitude[0], phase)
        E = propagate(mask)
        slopes, errs, cvs, effs = [], [], [], []
        for t in range(q.shape[0]):
            ij = np.floor(q[t] + S / 2).astype(int)
            Et = E[t].cpu().numpy()
            ph = np.angle(bilinear(Et, q[t]))
            it = np.abs(bilinear(Et, q[t])) ** 2

            d = np.angle(np.exp(1j * (ph - phi[t])))
            off = np.angle(np.exp(1j * d).mean())
            errs.append(np.abs(np.angle(np.exp(1j * (d - off)))).mean())

            iu, ju = np.triu_indices(len(q[t]), 1)
            dp = np.angle(np.exp(1j * (ph[:, None] - ph[None, :])))[iu, ju]
            dr = np.angle(np.exp(1j * (phi[t][:, None] - phi[t][None, :])))[iu, ju]
            slopes.append(np.polyfit(dr, dp, 1)[0])

            I = np.abs(Et) ** 2
            cvs.append(it.std() / it.mean())
            near = np.zeros_like(I, bool)
            for (jj, ii) in ij:
                near[max(jj - 2, 0):jj + 3, max(ii - 2, 0):ii + 3] = True
            effs.append(I[near].sum() / I.sum())
        print(f"{tag}:  slope {np.mean(slopes):+.3f}   phase_err {np.mean(errs):.3f} rad   "
              f"cv {np.mean(cvs):.3f}   eff {np.mean(effs) * 100:.1f}%")


if __name__ == "__main__":
    main()
