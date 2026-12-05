"""Prioritize the exact objects required for supervision. In a second process, render and encode as logs arrive."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

from av2_full_source import Mirror, read, write
from stage_av2_train import METADATA, CAMERAS, camera_timestamps, read_poses, select_pairs


def get_order(scratch, fit):
    state=scratch/'full'
    while not (fit/'split.json').exists(): time.sleep(3)
    groups=read(fit/'split.json')['routes']
    previous=(scratch/'scaled/train-logs.txt').read_text().splitlines()
    known=set(previous)
    def ordered(ids): return sorted(ids,key=lambda k:sha256(('av2-full-v1:'+k).encode()).digest())
    # Seed incremental training with new logs. Original clips from the 64 old logs can be reused immediately.
    new=ordered(set(groups['train'])-known)
    train=new[:16]+previous+new[16:]
    val=ordered(groups['val']); test=ordered(groups['test'])
    order=[]
    for i,log in enumerate(train):
        order.append(('train',log))
        if i>=12 and (i-12)%4==0 and (i-12)//4<len(val):
            j=(i-12)//4
            order.extend([('val',val[j]),('test',test[j])])
    assert len(order)==850 and len(set(k for _,k in order))==850
    return order,groups


def stage_log(args, task):
    split,log=task
    dst=args.state/'plans'/split/(log+'.json')
    if dst.exists(): return
    source=Mirror(args,'train' if split=='train' else 'val',log)
    missing=[key for key in METADATA if key not in source.records]
    if missing:
        write(args.state/'missing-supervision'/split/(log+'.json'),{'missing':missing})
        write(dst,[])
        return
    for key in METADATA: source.file(key)
    pose,xy=read_poses(source.root/METADATA[0])
    cams=camera_timestamps(source.records)
    count=12 if split=='train' else 4
    pairs=select_pairs(cams,pose,xy,count) if all(len(t) for t in cams.values()) else []
    old=args.scratch/'train'/log/'pairs.json'
    if split=='train' and old.exists():
        fixed=read(old)
        additional=[p for p in pairs if all(abs(p['start_index']-q['start_index'])>32 for q in fixed)]
        pairs=sorted(fixed+additional,key=lambda p:p['start_index'])
    keys=set()
    for pair in pairs:
        keys.update(f'sensors/cameras/{CAMERAS[0]}/{t}.jpg' for t in pair['target_ns'])
        for row in pair['source_exposures_ns']:
            keys.update(f'sensors/cameras/{c}/{t}.jpg' for c,t in zip(CAMERAS,row))
    with ThreadPoolExecutor(24) as pool: list(pool.map(source.file,sorted(keys)))
    write(dst,pairs)
    print('SUPERVISION',split,log,len(pairs),len(keys),flush=True)


def render(args,order):
    import numpy as np
    import av2_lora as fit
    import av2_pairs
    from realook_encode import latent_weight

    state=args.state
    sf=av2_pairs.frontend.load_frontend(wh=av2_pairs.SIZE)
    vae=fit.codec(Path('/work/models/vace'))
    while True:
        pending=False; progressed=False
        for split,log in order:
            marker=state/'prepared'/split/(log+'.json')
            if marker.exists(): continue
            pending=True
            plan=state/'plans'/split/(log+'.json')
            if not plan.exists(): continue
            pairs=read(plan); source=args.raw/('train' if split=='train' else 'val')/log
            out=state/'pairs'/split; cache=state/'cache'/split; reject=state/'excluded'/split
            for p in (out,cache,reject): p.mkdir(parents=True,exist_ok=True)
            files=[out/f"{log}_{p['target_ns'][0]}.npz" for p in pairs]
            eligible=[]; excluded=[]
            if pairs:
                # Reuse a prior render only when the observed target and every source exposure match.
                for p,path in zip(pairs,files):
                    if path.exists() or (reject/path.name).exists(): continue
                    for oldsplit in (['train'] if split=='train' else ['val','test']):
                        old=args.scratch/'scaled/pairs'/oldsplit/path.name
                        if not old.is_file(): continue
                        with np.load(old,allow_pickle=False) as z: meta=json.loads(str(z['meta']))
                        if all(meta.get(k)==p[k] for k in ('target_ns','source_ns','source_exposures_ns')):
                            os.link(old,path)
                            pt=args.scratch/'scaled/cache'/oldsplit/(path.stem+'.pt')
                            if pt.exists() and not (cache/pt.name).exists(): os.link(pt,cache/pt.name)
                            break
                if any(not f.exists() and not (reject/f.name).exists() for f in files):
                    av2_pairs.render_log(source,out,len(pairs),sf=sf,manifest_path=plan)
                for path in files:
                    if (reject/path.name).exists() and not path.exists():
                        excluded.append(path.stem); continue
                    with np.load(path,allow_pickle=False) as z: valid=bool(latent_weight(z['moving'].astype(bool)).any())
                    if valid:
                        eligible.append(path)
                    else:
                        path.replace(reject/path.name); excluded.append(path.stem)
                count=fit.encode(SimpleNamespace(out=cache,pairs=out,validation=split!='train',seed=0,
                                                 model=Path('/work/models/vace')),files=eligible,vae=vae)
                if count!=len(eligible): raise RuntimeError(log)
            write(marker,dict(log_id=log,split=split,planned=len(pairs),eligible=[p.stem for p in eligible],excluded=excluded))
            print('PREPARED',split,log,len(eligible),'/',len(pairs),flush=True); progressed=True
        if not pending: break
        if not progressed: time.sleep(5)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=['stage','render'])
    a=p.parse_args()
    a.raw=Path('/av2-full'); a.scratch=Path('/scratch'); a.state=a.scratch/'full'; a.fit=Path('/fit'); a.legacy=Path('/val')
    order,_=get_order(a.scratch,a.fit)
    if a.action=='stage':
        import requests
        def stage_with_retry(job):
            while True:
                try:
                    stage_log(a,job)
                    return
                except (requests.RequestException,OSError) as err:
                    print('RETRY SUPERVISION',job,repr(err),flush=True)
                    time.sleep(30)
        with ThreadPoolExecutor(5) as pool: list(pool.map(stage_with_retry,order))
    else: render(a,order)
