import argparse
from pathlib import Path
import numpy as np
import torch
from train_rect_cnn import FramewiseCNN
from model import CNNFieldCausalTransformer
from paper_ops import encode, to_mask

@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('input', type=Path)
    p.add_argument('--model', choices=('mamba','cnn'), default='mamba')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        q, phase = data['q_xy'], data['trap_phase']
    if q.shape != (21,2400,2) or phase.shape != (21,2400):
        p.error('Expected q_xy [21,2400,2] and trap_phase [21,2400]')
    if not np.isfinite(q).all() or not np.isfinite(phase).all():
        p.error('Input arrays must be finite')
    shape = (512,1024)
    model = CNNFieldCausalTransformer(size=shape) if args.model=='mamba' else FramewiseCNN()
    model.cuda().eval()
    model.cnn.to(memory_format=torch.channels_last)
    weights = Path(__file__).with_name(f'{args.model}_weights.pt')
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    q,phase = (torch.as_tensor(v,device='cuda',dtype=torch.float32) for v in (q,phase))
    x = encode(q,phase,shape).contiguous(memory_format=torch.channels_last)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        a,phi = model(x[None])
    np.savez_compressed(args.output,slm_phase=to_mask(a[0],phi[0]).remainder(2*torch.pi).cpu().numpy())

if __name__=='__main__':
    main()
