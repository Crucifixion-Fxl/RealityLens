"""Render and encode incoming official AV2 train drives with persistent GPU models."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

import av2_pairs
import av2_lora
from stage_av2_train import dump_json


def reuse(source, target):
    if source.is_file() and not target.exists():
        os.link(source, target)


def prepare(log_id, scratch, scaled, sf, vae):
    log = scratch / 'train' / log_id
    pair_dir = scaled / 'pairs/train'
    cache_dir = scaled / 'cache/train'
    clips = json.loads((log / 'pairs.json').read_text())
    files = [pair_dir / f"{log_id}_{clip['target_ns'][0]}.npz" for clip in clips]
    for path in files:
        reuse(scratch / 'pairs/train' / path.name, path)
        reuse(scratch / 'cache/train' / (path.stem + '.pt'), cache_dir / (path.stem + '.pt'))
    if any(not path.is_file() for path in files):
        av2_pairs.render_log(log, pair_dir, len(clips), sf=sf)
    args = SimpleNamespace(pairs=pair_dir, out=cache_dir, seed=0, validation=False, model=Path('/work/models/vace'))
    count = av2_lora.encode(args, vae=vae, files=files)
    eligible = [path.stem for path in files if (cache_dir / (path.stem + '.pt')).is_file()]
    if count != len(eligible):
        raise RuntimeError(f'Inconsistent cache for {log_id}')
    dump_json(scaled / 'prepared' / (log_id + '.json'),
              dict(log_id=log_id, clips=[p.stem for p in files], eligible=eligible))
    print(f'PREPARED {log_id} {count}/{len(clips)} clips', flush=True)


def dataset_manifest(scaled, output):
    train = (scaled / 'train-logs.txt').read_text().splitlines()
    split = json.loads((scaled / 'eval-split.json').read_text())
    groups = {'train': train, **{name: list(ids) for name, ids in split['routes'].items()}}
    all_ids = [log for group in groups.values() for log in group]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError('The training, selection and final test drives must be disjoint')
    manifest = {}
    for name, ids in groups.items():
        pairs = {p.stem for p in (scaled / 'pairs' / name).glob('*.npz')}
        usable = {p.stem for p in (scaled / 'cache' / name).glob('*.pt')}
        if name == 'train':
            rows = [json.loads((scaled / 'prepared' / (log + '.json')).read_text()) for log in ids]
            expected = {p for row in rows for p in row['clips']}
            expected_usable = {p for row in rows for p in row['eligible']}
        else:
            expected = {f"{log}_{clip['target_ns'][0]}" for log in ids for clip in
                        json.loads((scaled / 'val' / log / 'pairs.json').read_text())}
            expected_usable = expected
        if pairs != expected or usable != expected_usable or not usable:
            raise ValueError(f'{name}: pair/cache contents do not match the selected drive manifests')
        manifest[name] = dict(source_split='train' if name == 'train' else 'val', routes=ids,
                              pairs=len(pairs), usable=len(usable), excluded=sorted(pairs - usable))
    dump_json(output, manifest)
    print({k: (len(row['routes']), row['pairs'], row['usable']) for k, row in manifest.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scratch', type=Path, default=Path('/scratch'))
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--verify', type=Path, metavar='JSON', help='Verify all splits and write the run dataset manifest')
    args = parser.parse_args()
    if args.verify:
        dataset_manifest(args.scratch / 'scaled', args.verify)
        return
    if not 0 <= args.worker < args.workers:
        parser.error('--worker must be a zero-based index below --workers')
    scaled = args.scratch / 'scaled'
    for d in ('prepared', 'cache/train', 'pairs/train'):
        (scaled/d).mkdir(parents=True, exist_ok=True)
    final = scaled/'train-logs.txt'
    planned = scaled/'train-planned.txt'
    sf = av2_pairs.frontend.load_frontend(wh=av2_pairs.SIZE)
    vae = av2_lora.codec(Path('/work/models/vace'))
    completed = set()
    while True:
        plan = final if final.exists() else planned
        logs = plan.read_text().splitlines()[args.worker::args.workers] if plan.is_file() else []
        for log in logs:
            if log in completed or not (args.scratch / 'train' / log / 'pairs.json').is_file():
                continue
            prepare(log, args.scratch, scaled, sf, vae)
            completed.add(log)
        if plan == final and completed.issuperset(logs):
            return
        time.sleep(5)


if __name__ == '__main__':
    main()
