"""Rectangular Mamba pilot with paired training-step timing."""
import argparse
import copy
import json
from pathlib import Path
import statistics
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch
from torch.utils.checkpoint import checkpoint

from model import CNNFieldCausalTransformer
from paper_ops import encode, fftc, ifftc, paper_loss, to_mask, teacher_from_crop

SHAPE = (512, 1024)
TRAPS = 2400
SEED = 20261217
ROOT = Path(__file__).resolve().parent


def grid(cols, rows):
    x, y = np.meshgrid((np.arange(cols)-(cols-1)/2)*8,
                       (np.arange(rows)-(rows-1)/2)*12)
    return np.stack((x.ravel(), y.ravel()), axis=-1)


def trajectory(index):
    rng = np.random.default_rng(SEED + index)
    sites = grid(90, 36)
    target = grid(80, 30)
    source = sites[rng.choice(len(sites), TRAPS, replace=False)]
    row, col = linear_sum_assignment(cdist(source, target, 'sqeuclidean'))
    t = np.linspace(0, 1, 21)[:, None, None]
    return np.rint(source[row]*(1-t)+target[col]*t).astype(np.float32)


@torch.no_grad()
def labels(q):
    generator = torch.Generator(device='cuda').manual_seed(SEED)
    mask = torch.rand(SHAPE, device='cuda', generator=generator)*torch.pi*2
    previous = None
    crops, phases, powers = [], [], []
    for points in q:
        x = points[:, 0].long()+SHAPE[1]//2
        y = points[:, 1].long()+SHAPE[0]//2
        weight = torch.ones_like(points[:, 0])
        for _ in range(5):
            field = fftc(torch.polar(torch.ones_like(mask), mask))
            spots = field[y, x]
            magnitude = spots.abs().clamp_min(1e-6)
            weight = weight * magnitude.mean()/magnitude
            weight = weight/weight.mean()
            focal = torch.zeros_like(field)
            focal[y, x] = torch.polar(weight, spots.angle() if previous is None else previous)
            mask = ifftc(focal).angle()
        spots = fftc(torch.polar(torch.ones_like(mask),mask.float()))[y, x]
        previous = spots.angle()
        crops.append(mask)
        phases.append(previous)
        powers.append(spots.abs().square())
    return torch.stack(crops), torch.stack(phases), torch.stack(powers)


def train_step(model, optimizer, q, x, teacher, reference):
    optimizer.zero_grad(set_to_none=True)
    state, outputs = None, []
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for frame in x:
            (amplitude, phase), state = checkpoint(model.step, frame[None], state, use_reentrant=False)
            state = dict(state, output_fields=state['output_fields'][-1:])
            outputs.append((amplitude[0], phase[0]))
    a, p = (torch.stack(z) for z in zip(*outputs))
    static = paper_loss(a, p, *teacher, q, dict(local_radius=2, amplitude_reduction='separate-means'))
    x_idx = q[...,0].long()+SHAPE[1]//2
    y_idx = q[...,1].long()+SHAPE[0]//2
    powers = []
    for at, pt, yt, xt in zip(a, p, y_idx, x_idx):
        mask = to_mask(at, pt)
        focal = fftc(torch.polar(torch.ones_like(mask), mask))
        powers.append(focal[yt, xt].abs().square())
    power = torch.stack(powers)
    intensity = (power/reference-1).abs().mean()
    loss = static + 5*intensity
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
    optimizer.step()
    return torch.stack((loss.detach(), static.detach(), intensity.detach(), norm.detach()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--frames', type=int, default=21, choices=(2,21))
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--vary-trajectories', action='store_true')
    args = parser.parse_args()
    torch.manual_seed(SEED)
    q = torch.from_numpy(trajectory(0)).cuda()
    crops, phases, powers = labels(q)
    x = encode(q, phases, SHAPE)
    torch.save(dict(q=q.cpu(), crop=crops.cpu(), phase=phases.cpu()), ROOT/'pilot_labels.pt')
    teacher = teacher_from_crop(crops[:args.frames], dict(slm_size=SHAPE,traps=TRAPS))
    q, x = q[:args.frames], x[:args.frames]
    ref = powers[0].clamp_min(1e-6)
    original = CNNFieldCausalTransformer(size=SHAPE).cuda()
    models = dict(nchw=original, nhwc=copy.deepcopy(original))
    models['nhwc'].cnn.to(memory_format=torch.channels_last)
    opts = {key:torch.optim.Adam(model.parameters(),lr=3e-4) for key,model in models.items()}
    times = {key:[] for key in models}
    for step in range(args.steps):
        if step and args.vary_trajectories:
            q = torch.from_numpy(trajectory(step)).cuda()
            crops, phases, powers = labels(q)
            x = encode(q, phases, SHAPE)[:args.frames]
            teacher = teacher_from_crop(crops[:args.frames], dict(slm_size=SHAPE, traps=TRAPS))
            q, ref = q[:args.frames], powers[0].clamp_min(1e-6)
        for key in (models if step%2==0 else reversed(models)):
            value = x if key=='nchw' else x.contiguous(memory_format=torch.channels_last)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            terms = train_step(models[key],opts[key],q,value,teacher,ref)
            torch.cuda.synchronize()
            ms = (time.perf_counter()-start)*1000
            values = terms.tolist()
            if not np.isfinite(values).all():
                raise RuntimeError(f'Nonfinite {key} training step')
            times[key].append(ms)
            print(json.dumps(dict(step=step,layout=key,frames=args.frames,ms=ms,
                                  peak_mib=torch.cuda.max_memory_allocated()/2**20,
                                  loss=values,)),flush=True)
    print(json.dumps({key:statistics.median(ms[1:] or ms) for key,ms in times.items()}),flush=True)
    tag = 'varied' if args.vary_trajectories else 'pilot'
    for key, model in models.items():
        torch.save(dict(model=model.state_dict(), optimizer=opts[key].state_dict(),
                        frames=args.frames, shape=SHAPE, seed=SEED), ROOT/f'{tag}_{args.frames}_{key}.pt')


if __name__ == '__main__':
    main()
