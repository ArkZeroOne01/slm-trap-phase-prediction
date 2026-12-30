"""Train rectangular Mamba and evaluate brightness on held-out trajectories."""
import argparse
import json
import os
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import torch

from train_pilot import SHAPE, SEED, TRAPS, trajectory, labels, train_step
from cnn_frontend import PaperCNN
from paper_ops import encode, fftc, teacher_from_crop, to_mask

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'training_cnn_nhwc'
LABELS = ROOT / 'training_nhwc' / 'labels'
GRID = dict(slm_size=SHAPE, traps=TRAPS)


class FramewiseCNN(torch.nn.Module):
    """PaperCNN with a trajectory interface for the shared loss."""
    def __init__(self):
        super().__init__()
        self.cnn = PaperCNN()

    def step(self, frame, state=None):
        return self.cnn(frame), {'output_fields': []}

    def forward(self, sequence):
        output = [self.cnn(frame.contiguous(memory_format=torch.channels_last))
                  for frame in sequence.unbind(1)]
        return tuple(torch.stack(channel, dim=1) for channel in zip(*output))


def sample(index):
    path = LABELS / f'{index}.pt'
    if path.exists():
        return tuple(z.cuda() for z in torch.load(path, weights_only=True))
    q = torch.from_numpy(trajectory(index)).cuda()
    crop, phase, power = labels(q)
    encode(q, phase, SHAPE)
    path.parent.mkdir(exist_ok=True)
    torch.save(tuple(z.cpu() for z in (q, crop, phase, power)), path.with_suffix('.pending'))
    path.with_suffix('.pending').replace(path)
    return q, crop, phase, power


def exact_power(mask, q):
    h, w = SHAPE
    y = (torch.arange(h, device=q.device)-h//2)/h
    x = (torch.arange(w, device=q.device)-w//2)/w
    wave = torch.polar(torch.ones_like(mask), mask)
    result = []
    for points in q.split(256):
        ey = torch.exp((-2j*torch.pi)*points[:,1,None]*y)
        ex = torch.exp((-2j*torch.pi)*points[:,0,None]*x)
        result.append(((ey @ wave)*ex).sum(-1).abs().square()/(h*w))
    return torch.cat(result)


def curves(mask, q, ref):
    mask = mask.remainder(2*torch.pi)
    rows = []
    for k in range(20):
        for frac in (0., .25, .5, .75):
            beta = np.expm1(-frac)/np.expm1(-1)
            rows.append(exact_power(mask[k].lerp(mask[k+1], float(beta)),
                                    q[k].lerp(q[k+1], frac))/ref)
    rows.append(exact_power(mask[-1],q[-1])/ref)
    return torch.stack(rows)


@torch.inference_mode()
def test(model):
    model.eval()
    rows = []
    for index in range(2000000, 2000010):
        q,crop,phase,power = sample(index)
        x = encode(q,phase,SHAPE).contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            a,p = model(x[None])
        result = {}
        for name, masks in [('cnn', to_mask(a[0],p[0])), ('wpgs', crop)]:
            v = curves(masks,q,power[0].clamp_min(1e-6))
            result[name] = dict(mean=v.mean().item(), cv=(v.std(0,unbiased=False)/v.mean(0).clamp_min(1e-8)).mean().item(),
                                trap_min_mean=v.amin(0).mean().item(), min=v.min().item())
        rows.append(result)
    aggregate = {method:{key:float(np.mean([x[method][key] for x in rows]))
                         for key in rows[0][method]} for method in rows[0]}
    (RUN/'test_metrics.json').write_text(json.dumps(dict(mean=aggregate,samples=rows),indent=2))
    print(json.dumps(dict(test=aggregate)),flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs',type=int,default=50)
    ap.add_argument('--trajectories',type=int,default=1000)
    ap.add_argument('--resume',action='store_true')
    args = ap.parse_args()
    RUN.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    model = FramewiseCNN().cuda()
    model.cnn.to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(),lr=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=3e-5)
    start, best = 1, float('inf')
    last = RUN/'last.pt'
    if last.exists():
        if not args.resume:
            raise RuntimeError('Use --resume to continue this run')
        ck = torch.load(last,weights_only=True,map_location='cpu')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        sched.load_state_dict(ck['scheduler'])
        start, best = ck['epoch']+1, ck['best']
    for epoch in range(start,args.epochs+1):
        model.train()
        order = np.random.default_rng(SEED+epoch).permutation(args.trajectories)
        for step,index in enumerate(order,1):
            q,crop,phase,power = sample(int(index))
            x = encode(q,phase,SHAPE).contiguous(memory_format=torch.channels_last)
            teacher = teacher_from_crop(crop,GRID)
            storage = torch.autograd.graph.save_on_cpu(pin_memory=True) if os.getenv('SLM_OFFLOAD') else nullcontext()
            with storage:
                value = train_step(model,opt,q,x,teacher,power[0].clamp_min(1e-6))
            if not bool(value.isfinite().all()):
                raise RuntimeError('Nonfinite loss')
            if step == 1 or step%25 == 0:
                print(json.dumps(dict(epoch=epoch,step=step,loss=value.tolist(),peak_mib=torch.cuda.max_memory_allocated()/2**20)),flush=True)
            del x, teacher, q, crop, phase, power, value
        vals = []
        model.eval()
        with torch.inference_mode():
            for index in range(1000000,1000010):
                q,crop,phase,power = sample(index)
                x = encode(q,phase,SHAPE).contiguous(memory_format=torch.channels_last)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    a,p = model(x[None])
                v = paper_loss_eval(a[0],p[0],q,crop,power)
                vals.append(v.item())
                del x,a,p,v,q,crop,phase,power
        score = float(np.mean(vals))
        sched.step()
        improved = score < best
        best = min(best,score)
        payload = dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),epoch=epoch,best=best)
        for path in ([last,RUN/'best.pt'] if improved else [last]):
            torch.save(payload,path.with_suffix('.pending'))
            path.with_suffix('.pending').replace(path)
        print(json.dumps(dict(epoch=epoch,validation=score,best=best)),flush=True)
    model.load_state_dict(torch.load(RUN/'best.pt',weights_only=True,map_location='cpu')['model'])
    test(model)


def paper_loss_eval(a,p,q,crop,power):
    from paper_ops import paper_loss
    teacher = teacher_from_crop(crop,GRID)
    static = paper_loss(a,p,*teacher,q,dict(local_radius=2,amplitude_reduction='separate-means'))
    mask = to_mask(a,p)
    focal = fftc(torch.polar(torch.ones_like(mask),mask))
    x = q[...,0].long()+SHAPE[1]//2
    y = q[...,1].long()+SHAPE[0]//2
    actual = focal[torch.arange(len(q),device=q.device)[:,None],y,x].abs().square()
    return static + 5*(actual/power[0].clamp_min(1e-6)-1).abs().mean()


if __name__ == '__main__':
    main()
