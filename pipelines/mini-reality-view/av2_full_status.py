"""Report measured mirror progress, usable supervision and the actual optimizer step."""
import json
from pathlib import Path

from av2_full_source import read


def report(root):
    state=root/'tmp/mini-reality-view-av2/full'
    raw=root/'data/av2-sensor'
    fit=root/'outputs/open-reality-view/mini-av2-full'
    done={p.stem:read(p) for p in (state/'raw-ready').glob('*.json')}
    n=len(done); size=sum(r['bytes'] for r in done.values()); objects=sum(r['objects'] for r in done.values())
    for route in raw.glob('*/*'):
        if not route.is_dir() or route.name in done: continue
        scratch=state.parent
        candidates=[state/'catalog'/route.parent.name/(route.name+'.json'),
                    scratch/'selection'/(route.name+'.objects.json'),
                    scratch/'scaled/selection'/(route.name+'.objects.json')]
        index=next((p for p in candidates if p.is_file()),None)
        if index is None: continue
        for key,(expected,_) in read(index).items():
            p=route/key
            try: amount=p.stat().st_size
            except FileNotFoundError: continue
            if amount==expected:
                size+=amount; objects+=1
    official=read(fit/'source-inventory.json') if (fit/'source-inventory.json').exists() else {}
    splits={}
    if (fit/'split.json').exists():
        splits={g:len(logs) for g,logs in read(fit/'split.json')['routes'].items()}
    datasets={}
    for group in ('train','val','test'):
        rows=[read(p) for p in (state/'prepared'/group).glob('*.json')]
        datasets[group]=dict(checked_routes=len(rows),eligible_routes=sum(bool(r['eligible']) for r in rows),
                             usable_clips=sum(len(r['eligible']) for r in rows))
    phases={}
    next_stage='evaluation'
    for name in ('first','expanded','full'):
        p=fit/name
        if not (p/'plan.json').exists():
            next_stage=name
            break
        lines=(p/'metrics.jsonl').read_text().splitlines() if (p/'metrics.jsonl').exists() else []
        updates=[]
        for line in lines:
            try: r=json.loads(line)
            except json.JSONDecodeError: continue
            if r['event']=='train': updates.append(r)
        d=read(p/'dataset.json')
        checkpoints=sorted(p.glob('checkpoint-*.pt'))
        phases[name]=dict(routes=len(d['usable_train_routes']),clips=d['train_clips'],planned=read(p/'plan.json')['steps'],
                          actual=updates[-1]['step'] if updates else 0,
                          latest_checkpoint=checkpoints[-1].name if checkpoints else None,
                          last_train_loss=updates[-1]['train_masked_flow_mse'] if updates else None)
        if phases[name]['actual']<phases[name]['planned']:
            next_stage=name
            break
    finished=(fit/'training-complete.json').is_file()
    return dict(dataset='Argoverse 2 Sensor',official_routes_catalogued=len(list((state/'catalog').glob('*/*.json'))),
                mirrored_bytes=size,official_bytes=official.get('bytes'),mirrored_objects=objects,
                official_objects=official.get('objects'),fully_verified_routes=n,
                download_complete=(fit/'download-complete.json').is_file(),split=splits,supervision=datasets,training=phases,
                current_or_upcoming_stage=None if finished else next_stage,final_evaluation_complete=finished)


if __name__=='__main__':
    print(json.dumps(report(Path(__file__).resolve().parents[2]),indent=2))
