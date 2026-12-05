"""Summarize the expanded fit and compare the prior fixed pilot under the identical final-test metric."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def sampler_scores(report, arm, expected_logs):
    """Pool squared RGB errors within each drive before giving every drive equal weight."""
    logs = {row['log_id'] for row in report['clips']}
    if logs != set(expected_logs):
        raise ValueError('Photo evaluation and final test use different drives')
    scores = {}
    for log in sorted(logs):
        regions = [row[arm]['static'] for row in report['clips'] if row['log_id'] == log]
        mse = sum(r['mse_0_255'] * r['pixels'] for r in regions) / sum(r['pixels'] for r in regions)
        scores[log] = 10 * math.log10(255**2 / mse)
    return dict(mean_route_static_psnr_db=sum(scores.values()) / len(scores),
                pooled=report['pooled'][arm], by_drive_static_psnr_db=scores)


def exposures_at(by_step, step):
    clips = [clip for update in range(1, step + 1)
             for clip in by_step[update].get('clips', [by_step[update]['clip']])]
    return dict(presentations=len(clips), unique_clips=len(set(clips)),
                unique_drives=len({name.split('_', 1)[0] for name in clips}))


def summarize(run, scratch):
    selection = read(run/'evaluation/selection.json')
    test = read(run/'evaluation/test-summary.json')
    if selection['selected_step'] != test['selected_step'] or selection['best_tuned_step'] != test['best_tuned_step']:
        raise ValueError('Test results must correspond to the fixed validation selection')
    data = read(run/'dataset.json')
    history = [json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
    by_step = {row['step']: row for row in history if row['event'] == 'train'}
    if sorted(by_step) != list(range(1, selection['final_step']+1)):
        raise ValueError('Missing optimizer steps in metrics journal')
    sampled = Counter(clip for row in by_step.values() for clip in row.get('clips', [row['clip']]))
    if len(sampled) != data['train']['usable']:
        raise ValueError('Not every eligible training clip received an update')
    config = read(run/'training-config.json')
    if sum(sampled.values()) != config['clip_presentations']:
        raise ValueError('Optimizer journal and configured number of presentations disagree')
    inventory = read(scratch/'scaled/train-inventory.json')
    if set(data['train']['routes']) != {r['log'] for r in inventory['log_inventory']}:
        raise ValueError('Source inventory and training dataset contain different drives')

    public = None
    arms = {}
    for row in test['test']:
        step=row['step']
        tag = f'step_{step}' if step else 'public'
        metrics = read(run/'evaluation/test'/f'step-{step:05d}'/'metrics.json')
        arms[tag] = dict(mean_route_static_psnr_db=row['drive_mean_static_psnr_db'],
                         pooled=row['pooled'], by_drive_static_psnr_db={log:r['static']['psnr_db']
                                                                    for log,r in metrics['by_drive'].items()})
        if not step:
            public = arms[tag]
    previous = run/'evaluation/previous-pilot-test/metrics.json'
    if previous.exists():
        old = read(previous)
        logs = {r['log_id'] for r in old['clips']}
        if logs != set(test['test_logs']) or old['checkpoint_step'] != 12:
            raise ValueError('Pilot comparison used different test logs or checkpoint')
        for region in ('static', 'static_holes'):
            base, other = public['pooled'][region], old['pooled']['base'][region]
            if base['pixels'] != other['pixels'] or abs(base['psnr_db'] - other['psnr_db']) > .02:
                raise ValueError('Pilot and expanded comparisons disagree on public base')
        arms['previous_pilot_12'] = sampler_scores(old, 'tuned', test['test_logs'])
    native = read(run/'evaluation/native-vace24-test/metrics.json')
    best = selection['best_tuned_step']
    expected_hash = next(r['checkpoint_sha256'] for r in selection['validation'] if r['step'] == best)
    if native['checkpoint_step'] != best or native['checkpoint_sha256'] != expected_hash:
        raise ValueError('Native sampler used a different checkpoint than the fixed tuned candidate')
    return dict(train=data['train'], train_cities=inventory['cities'], train_source_jpegs=inventory['jpeg_count'],
                supervised_train_drives=len(config['training_log_ids']),
                updates=len(by_step), clip_presentations=sum(sampled.values()), distinct_clips_sampled=len(sampled),
                samples_per_clip=[min(sampled.values()),max(sampled.values())],
                val=data['val'], test=data['test'], selected_step=selection['selected_step'],
                best_tuned_step=selection['best_tuned_step'], selection_rule=selection['rule'],
                training_seen_at_step={step: exposures_at(by_step, step) for step in
                                       sorted({selection['selected_step'], best, selection['final_step']})},
                validation_curve=[{'step':r['step'],'mean_route_static_psnr_db':r['drive_mean_static_psnr_db']}
                                  for r in selection['validation']], final_test=arms,
                native_vace24_final_test={arm: sampler_scores(native, arm, test['test_logs'])
                                          for arm in ('base', 'tuned')})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--scratch', type=Path, required=True)
    args = p.parse_args()
    result = summarize(args.run,args.scratch)
    tmp = args.run/'summary.partial.json'
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    tmp.replace(args.run/'summary.json')
