"""Run the public-weight transfer of the pinned live3 renderer."""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanVACETransformer3DModel
import live_egoctl as live
import live_step1 as sampler
from vace_aligned import encode_context, fixed_noise

ROOT = Path('/work')
WAN = ROOT/'models/vace'
CV = ROOT/'models/causvid/bidirectional_checkpoint2/model.pt'
DTYPE = torch.bfloat16
def codec():
    return AutoencoderKLWan.from_pretrained(WAN,subfolder='vae',torch_dtype=DTYPE,local_files_only=True).cuda().eval()

def stamp(name,start,directory=ROOT):
    torch.cuda.synchronize()
    p=directory/'timing.json'
    obj=json.loads(p.read_text()) if p.exists() else {}
    obj[name]=round(perf_counter()-start,3)
    p.write_text(json.dumps(obj,indent=2))
    print(name,obj[name],flush=True)

@torch.inference_mode()
def encode(directory=ROOT):
    vae=codec()
    with np.load(directory/'control.npz') as data:
        windows=live.joined_inputs(data['rgb'],data['coverage'])
    start=perf_counter()
    contexts=[]
    for k,window in enumerate(windows):
        contexts.append(encode_context(vae,*window).cpu())
        print('context',k+1,tuple(contexts[-1].shape),flush=True)
    torch.save(contexts,directory/'contexts.pt')
    stamp('encode_s',start,directory)

@torch.inference_mode()
def denoise():
    model=WanVACETransformer3DModel.from_pretrained(WAN,subfolder='transformer',torch_dtype=DTYPE,local_files_only=True).eval()
    # Both sources are pinned. A separately verified generator-only copy can
    # be used before the archive's unused critic finishes transferring.
    if CV.exists():
        payload=torch.load(CV,map_location='cpu',weights_only=True,mmap=True)['generator']
    else:
        payload=torch.load(ROOT/'generator.pt',map_location='cpu',weights_only=True,mmap=True)
    converted=sampler.convert_wan_state(payload)
    sampler.check_swap_names(sampler.base_parameters(model),converted)
    sampler.swap_backbone(model,converted)
    print('CausVid backbone names and shapes matched',len(converted),flush=True)
    del payload,converted
    gc.collect()
    model=model.cuda()
    noise=fixed_noise(live.WH,0)
    contexts=[v.cuda() for v in torch.load(ROOT/'contexts.pt',map_location='cpu',weights_only=True)]
    text=torch.zeros((1,1,model.config.text_dim),dtype=DTYPE,device='cuda')
    expected=len(contexts)*len(sampler.CAUSVID_TIMESTEPS)
    calls=0
    def count(module,args,result):
        nonlocal calls
        calls+=1
        if calls in (1,7,14,21): print('model forward',calls,'/',expected,flush=True)
    model.register_forward_hook(count)
    start=perf_counter()
    z=live.causvid_joined(model,contexts,text,noise,live.SCALE,0)
    assert calls==expected and torch.isfinite(z).all() and z.shape==(1,16,17,60,104)
    torch.save(z.cpu(),ROOT/'generated-latent.pt')
    stamp('denoise_s',start)

@torch.inference_mode()
def decode():
    vae=codec()
    z=torch.load(ROOT/'generated-latent.pt',weights_only=True).cuda()
    start=perf_counter()
    f=sampler.decode_rgb(vae,z)
    assert f.shape==(65,480,832,3) and f.dtype==np.uint8
    np.save(ROOT/'generated.npy',f)
    stamp('decode_s',start)

if __name__=='__main__':
    torch.manual_seed(0)
    torch.set_num_threads(4)
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['encode','denoise','decode'])
    parser.add_argument('--control-dir', type=Path, help='Directory containing control.npz for the encode stage')
    args = parser.parse_args()
    if args.stage == 'encode':
        encode(args.control_dir or ROOT)
    elif args.control_dir:
        parser.error('--control-dir is only valid with encode')
    else:
        {'denoise':denoise, 'decode':decode}[args.stage]()
