"""Compare episode outcomes without treating wall-clock times as model results."""
import argparse
import csv
import json
import math
from pathlib import Path

FIELDS = ('episode_return', 'episode_decisions', 'episode_ticks', 'terminated',
          'truncated', 'kills', 'health', 'success', 'end_reason')
PROTOCOL = ('checkpoint_sha256', 'condition', 'checkpoint_decisions',
            'action_selection', 'episode_seeds', 'env_config', 'shuffle_seed')


def read_run(folder):
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text())
    if manifest.get('status') != 'complete':
        raise ValueError(f'{folder}: evaluation is not complete')
    rows = {}
    with (folder / 'episodes.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            if not set(('eval_episode_seed',) + FIELDS) <= row.keys():
                raise ValueError(f'{folder}: missing required episode columns')
            seed = int(row['eval_episode_seed'])
            if seed in rows:
                raise ValueError(f'{folder}: duplicate seed {seed}')
            for field in FIELDS:
                try:
                    value = float(row[field])
                except ValueError:
                    continue
                if not math.isfinite(value):
                    raise ValueError(f'{folder}: non-finite {field}')
            rows[seed] = row
    if not rows or sorted(rows) != sorted(manifest['episode_seeds']):
        raise ValueError(f'{folder}: rows do not match manifest seeds')
    return manifest, rows


def compare(left, right):
    lm, lr = read_run(left)
    rm, rr = read_run(right)
    differences = []
    for seed in sorted(lr.keys() & rr.keys()):
        for field in FIELDS:
            a, b = lr[seed][field], rr[seed][field]
            equal = (math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-8)
                     if field == 'episode_return' else a == b)
            if not equal:
                differences.append(dict(seed=seed, field=field, left=a, right=b))
    protocol = {key: {'left': lm.get(key), 'right': rm.get(key)}
                for key in PROTOCOL if lm.get(key) != rm.get(key)}
    missing = {'left_only': sorted(lr.keys() - rr.keys()),
               'right_only': sorted(rr.keys() - lr.keys())}
    return dict(left=str(left), right=str(right),
                matching_outcomes=not differences and not any(missing.values()),
                matching_protocol=not protocol, episode_count_left=len(lr),
                episode_count_right=len(rr), missing_seeds=missing,
                protocol_differences=protocol, outcome_differences=differences,
                first_differing_episode=next((d['seed'] for d in differences), None),
                note='Episode-level comparison only; cannot locate the first divergent decision.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left')
    parser.add_argument('right')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = compare(args.left, args.right)
    text = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as handle:
            handle.write(text)
    print(text)
    return 0 if result['matching_outcomes'] and result['matching_protocol'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
