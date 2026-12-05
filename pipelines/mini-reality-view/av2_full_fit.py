"""Train growing, immutable snapshots, then select checkpoints and score the untouched local test cohort."""
import hashlib
import math
import os
from pathlib import Path
import subprocess
import time

from av2_full_source import read, write


repo=Path(__file__).resolve().parents[2]
pipeline=repo/'pipelines/mini-reality-view'
scratch=repo/'tmp/mini-reality-view-av2'
state=scratch/'full'
fit=repo/'outputs/open-reality-view/mini-av2-full'
wrapper=pipeline/'fit_container.sh'
seed_ck=repo/'outputs/open-reality-view/mini-av2-expanded/checkpoint-00600.pt'
names=('first','expanded','full')
env=dict(os.environ, GPU=os.environ.get('GPU','3'),AV2_FIT_OUT=str(fit),AV2_SENSOR_ROOT=str(repo/'data/av2-sensor'))


def frozen_train_order(groups):
    prev=(scratch/'scaled/train-logs.txt').read_text().splitlines()
    new=sorted(set(groups['train'])-set(prev),key=lambda k:hashlib.sha256(('av2-full-v1:'+k).encode()).digest())
    return prev,new


def link(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists(): os.link(source,target)
    elif not source.samefile(target): raise ValueError('Unexpected snapshot file: '+str(target))


def wait_snapshot(name,groups):
    base=state/'snapshots'/name
    manifest=fit/name/'dataset.json'
    if manifest.exists(): return read(manifest)
    prev,new=frozen_train_order(groups)
    markers=state/'prepared/train'
    if name=='first':
        # The 64 previous logs are already encoded. Include genuinely new logs before updating any weights.
        # Freeze the first four eligible new routes from the first 192; this decision uses no model score.
        while True:
            eligible=[m for m in markers.glob('*.json') if m.stem in new[:192] and read(m)['eligible']]
            if len(eligible)>=4: break
            time.sleep(10)
        extra=[p.stem for p in sorted(eligible,key=lambda p:(p.stat().st_mtime_ns,p.stem))[:4]]
        ids=prev+extra
        training=list((scratch/'scaled/cache/train').glob('*.pt'))
        training.extend(state/'cache/train'/(c+'.pt') for log in extra for c in read(markers/(log+'.json'))['eligible'])
    else:
        ids=prev+new[:192] if name=='expanded' else groups['train']
        while not all((markers/(log+'.json')).exists() for log in ids): time.sleep(20)
        training=[state/'cache/train'/(c+'.pt') for log in ids for c in read(markers/(log+'.json'))['eligible']]
    if name=='full':
        while not all((state/'prepared/val'/(log+'.json')).exists() for log in groups['val']): time.sleep(20)
        val=list((state/'cache/val').glob('*.pt'))
    else:
        val=list((scratch/'scaled/cache/val').glob('*.pt'))
    if not training or not val: raise ValueError('No eligible supervision')
    used=sorted({p.stem.split('_')[0] for p in training}); dev=sorted({p.stem.split('_')[0] for p in val})
    if not set(used)<=set(ids)<=set(groups['train']) or not set(dev)<=set(groups['val']): raise ValueError('Split violation')
    for split,files in [('train',training),('val',val)]:
        dst=base/split
        for p in files: link(p,dst/p.name)
        if {p.name for p in dst.glob('*.pt')}!={p.name for p in files}: raise ValueError('Snapshot contains stale data')
    info=dict(stage=name,assigned_train_routes=ids,usable_train_routes=used,validation_routes=dev,
              train_clips=len(training),validation_clips=len(val),train_clips_per_epoch=len(training))
    write(manifest,info)
    return info


def run(args,log):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as f:
        subprocess.run(['bash',str(wrapper),*map(str,args)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)


def train(name,info,initial):
    out=fit/name
    epochs=6 if name=='full' else 1
    steps=math.ceil(info['train_clips']*epochs/4)
    interval=max(1,math.ceil(steps/epochs))
    save_steps=sorted({steps,max(1,steps//2)} | ({max(1,interval//4),max(1,interval//2)} if name=='full' else set()) |
                      set(range(interval,steps,interval)))
    # Keep a recovery point early even on a power interruption.
    early=min(10,steps)
    save_steps=sorted(set(save_steps+[early]))
    plan=dict(steps=steps,epochs=epochs,init_adapter=initial,lr=2e-6,grad_accum=4,save_at=save_steps)
    write(out/'plan.json',plan)
    records=sorted(out.glob('checkpoint-*.pt'))
    target=out/f'checkpoint-{steps:05d}.pt'
    if not target.exists():
        args=['/work/av2_lora.py','train','--cache',f'/scratch/full/snapshots/{name}/train','--val-cache',
              f'/scratch/full/snapshots/{name}/val','--out',f'/fit/{name}','--init-adapter',initial,'--steps',steps,
              '--lr','2e-6','--grad-accum',4,'--warmup',min(30,steps),'--save-every',interval,'--sampling','shuffled-epochs','--save-at',*save_steps]
        if records: args.extend(['--resume',f'/fit/{name}/'+records[-1].name])
        elif (out/'metrics.jsonl').exists():
            archive=out/('interrupted-before-checkpoint-'+str(time.time_ns()))
            archive.mkdir()
            for key in ('metrics.jsonl','training-config.json'):
                if (out/key).exists(): (out/key).rename(archive/key)
        run(args,out/'train.log')
    return target,save_steps


def main():
    while not (fit/'split.json').exists(): time.sleep(5)
    groups=read(fit/'split.json')['routes']
    # The parent clone used the 64 official train routes and was selected before the new holdout was defined.
    anchor=state/'initial'/seed_ck.name
    link(seed_ck,anchor)
    if hashlib.sha256(anchor.read_bytes()).hexdigest()!='804b0683f1430e8623e8192431a296fa7c0bd8651c3319376c692e77e589a98d':
        raise ValueError('Unexpected initial step-600 adapter')
    initial='/scratch/full/initial/'+seed_ck.name
    for name in names:
        print('WAITING FOR SNAPSHOT',name,flush=True)
        data=wait_snapshot(name,groups)
        print('FIT',name,len(data['usable_train_routes']),data['train_clips'],flush=True)
        ck,steps=train(name,data,initial)
        initial=f'/fit/{name}/'+ck.name
    while not all((state/'prepared/test'/(log+'.json')).is_file() for log in groups['test']): time.sleep(20)
    run(['/work/av2_select.py','--fit','/fit/full','--pairs','/scratch/full/pairs','--cache','/scratch/full/cache',
         '--out','/fit/evaluation','--steps',*steps],fit/'evaluate.log')
    write(fit/'training-complete.json',dict(final_checkpoint=initial,selected=read(fit/'evaluation/selection.json')['selected_step'],
                                          independent_test=str(fit/'evaluation/test-summary.json')))


if __name__=='__main__':
    main()
