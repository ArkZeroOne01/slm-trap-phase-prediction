"""Shared full-resolution multi-trap optics, encoding and paper loss.

No analytic carrier is added to neural predictions. All four methods are
propagated through the SAME pupil and Fourier transform for comparison.
"""
import json
import math
import os
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent


def read_config(root=ROOT):
    return json.loads((Path(root)/'config.json').read_text(encoding='utf-8-sig'))


def save_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')
    tmp.replace(path)


def event(**values):
    import time
    print(json.dumps(dict(time=time.time(),**values)),flush=True)


def fftc(x):
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(x,dim=(-2,-1)),norm='ortho'),dim=(-2,-1))


def ifftc(x):
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(x,dim=(-2,-1)),norm='ortho'),dim=(-2,-1))


def wrap(x):
    return torch.remainder(x+math.pi,2*math.pi)-math.pi


def check_inputs(q,phase,size):
    """One-shot validation for a whole sequence: 2 device syncs total.

    Two syncs per *call* instead of two per *frame*; call this once before any
    per-frame loop (and before CUDA-graph capture, which cannot contain a
    host-side raise).
    """
    if q.ndim!=3 or q.shape[-1]!=2 or phase.shape!=q.shape[:2]:
        raise ValueError('Expected q_xy [T,N,2] and trap_phase [T,N]')
    ij=(q+size//2).floor().long()
    if ((ij<0)|(ij>=size-1)).any():
        raise ValueError('Trap outside input grid')
    lin=ij[...,1]*size+ij[...,0]
    s,_=torch.sort(lin,dim=1)
    if (s[:,1:]==s[:,:-1]).any():
        raise ValueError('Overlapping input phase pixels: ambiguous SM rasterization')


def encode(q,phase,size,validate=True):
    """[B,N,2], [B,N] -> [B,2,H,W]; SM4.1 four-pixel rasterization.

    `validate=False` skips the two host-side checks so the call is
    CUDA-graph capturable and costs ~2 syncs less per frame; run
    `check_inputs` once per sequence instead.
    """
    b,n,_=q.shape;xy=q+size//2;ij=xy.floor().long();frac=xy-ij
    if validate:
        if ((ij<0)|(ij>=size-1)).any():raise ValueError('Trap outside input grid')
    amp=torch.zeros(b,size*size,device=q.device);ph=torch.zeros_like(amp)
    # Non-overlapping four-pixel supports are required because the publication
    # does not specify a collision rule for assigning different trap phases.
    occupancy=torch.zeros_like(amp)
    for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
        index=(ij[...,1]+dy)*size+ij[...,0]+dx
        weight=(frac[...,0] if dx else 1-frac[...,0])*(frac[...,1] if dy else 1-frac[...,1])
        amp.scatter_add_(1,index,weight)
        ph.scatter_(1,index,phase)
        occupancy.scatter_add_(1,index,torch.ones_like(phase))
    if validate:
        if occupancy.max()>1:raise ValueError('Overlapping input phase pixels: ambiguous SM rasterization')
    return torch.stack((amp,ph),1).reshape(b,2,size,size)


def local_mask(q,size,radius=2):
    b=len(q);center=(q+size//2).round().long()
    mask=torch.zeros(b,size*size,device=q.device)
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            x=center[...,0]+dx;y=center[...,1]+dy
            valid=(x>=0)&(x<size)&(y>=0)&(y<size)
            mask.scatter_add_(1,y.clamp(0,size-1)*size+x.clamp(0,size-1),valid.float())
    return mask.clamp_max_(1).reshape(b,size,size)


def paper_loss(amp,phase,target_amp,target_phase,q,cfg):
    # SM4.2. Neighborhood and reductions are explicitly documented choices.
    amp=amp.float();phase=phase.float();size=amp.shape[-1]
    local=local_mask(q,size,cfg['local_radius']);delta=(amp-target_amp).abs()
    if cfg['amplitude_reduction']=='separate-means':
        al=(delta*local).sum((-2,-1))/local.sum((-2,-1)).clamp_min(1)+.001*delta.mean((-2,-1))
    else:
        weights=local+.001;al=(delta*weights).sum((-2,-1))/weights.sum((-2,-1))
    d=phase-target_phase
    return (10*al+wrap(d).square().mean((-2,-1))+.1*d.square().mean((-2,-1))).mean()


def field_scale(cfg):
    # Unit illuminated pupil: target amplitude order one for N equal traps.
    # One fixed scale for ALL frames; never per-frame renormalize predictions.
    return cfg['slm_size']/math.sqrt(cfg['traps'])


def teacher_from_crop(crop,cfg):
    field=fftc(torch.polar(torch.ones_like(crop),crop))/field_scale(cfg)
    return field.abs(),field.angle()


def to_mask(amp,phase):
    return ifftc(torch.polar(amp.float().clamp_min(0),phase.float())).angle()


def sample_field(field,q):
    """Bilinear complex focal field at continuous [B,N,2] native FFT bins."""
    b,h,w=field.shape;grid=q+q.new_tensor([w//2,h//2])
    grid=grid/q.new_tensor([w-1,h-1])*2-1
    channels=torch.stack([field.real,field.imag],1)
    sampled=F.grid_sample(channels,grid[:,None],mode='bilinear',align_corners=True)[:,:,0]
    return torch.complex(sampled[:,0],sampled[:,1])


def local_trap_power(field,q):
    # Local maximum over nine sample locations avoids calling intensity at
    # the exact prescribed coordinate a measured maximum. Same for all methods.
    values=[]
    for dy in (-.5,0.,.5):
        for dx in (-.5,0.,.5):
            values.append(sample_field(field,q+q.new_tensor([dx,dy])).abs().square())
    return torch.stack(values).amax(0)


def propagated(mask,cfg):
    return fftc(torch.polar(torch.ones_like(mask),mask))/field_scale(cfg)


def switching_loss(previous,current,q0,q1,reference0,reference1,cfg,fractions=None):
    """Physical SLM phase-voltage transition; no phase-smoothness penalty.

    Intensity is normalized by the WEAKER endpoint of the same trap, preventing
    equal-but-dark frames from satisfying a relative stability objective.
    Static teacher loss remains responsible for diffraction efficiency.
    """
    ss=cfg['switch_fractions'] if fractions is None else fractions
    losses=[];powers=[]
    with torch.no_grad():
        r0=local_trap_power(propagated(reference0,cfg),q0)
        r1=local_trap_power(propagated(reference1,cfg),q1)
        scale=torch.minimum(r0,r1).clamp_min(.05)
    for s in ss:
        # Normalized exponential between commanded endpoints, reset per step.
        # This approximation omits cumulative lag and is not a measured SLM
        # response or an exact solution of an unnormalized first-order ODE.
        beta=(1-math.exp(-float(s)))/(1-math.exp(-1))
        mixed=previous*(1-beta)+current*beta
        q=q0*(1-float(s))+q1*float(s)
        power=local_trap_power(propagated(mixed,cfg),q)/scale
        powers.append(power)
    power=torch.stack(powers)
    low=F.relu(.8-power).square().flatten()
    worst=low.topk(max(1,math.ceil(.1*len(low)))).values.mean()
    loss=power.var(0,unbiased=False).mean()+(power.mean(0)-1).square().mean()+5*worst
    return loss,power


def detach_state(value):
    if torch.is_tensor(value):return value.detach()
    if isinstance(value,dict):return {k:detach_state(v) for k,v in value.items()}
    if isinstance(value,list):return [detach_state(v) for v in value]
    if isinstance(value,tuple):return tuple(detach_state(v) for v in value)
    return value
