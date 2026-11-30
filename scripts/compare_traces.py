"""Report first differing decision in two trace_discrepancy output folders."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('left',type=Path); p.add_argument('right',type=Path)
    a=p.parse_args()
    lm=json.loads((a.left/'manifest.json').read_text()); rm=json.loads((a.right/'manifest.json').read_text())
    for manifest in (lm, rm):
        manifest['source_lf_sha256'] = {
            '/'.join(k.replace(chr(92), '/').split('/')): v
            for k, v in manifest.get('source_lf_sha256', {}).items()}
        # Some archived Windows keys contain doubled separators.
        manifest['source_lf_sha256'] = {
            '/'.join(part for part in k.split('/') if part): v
            for k, v in manifest['source_lf_sha256'].items()}
    for key in ('status','checkpoint_sha256','condition','episode_seeds','action_selection','env_config','source_lf_sha256'):
        if lm.get(key)!=rm.get(key):
            raise ValueError(f'Align trace protocol first: {key}')
    if lm['status']!='complete': raise ValueError('Incomplete trace')
    for seed in lm['episode_seeds']:
        left=json.loads((a.left/f'seed_{seed}_decisions.json').read_text())
        right=json.loads((a.right/f'seed_{seed}_decisions.json').read_text())
        for i,(x,y) in enumerate(zip(left,right)):
            differences={k:dict(left=x[k],right=y[k]) for k in x if x[k]!=y[k]}
            if differences:
                print(json.dumps(dict(seed=seed,decision=i,differences=differences,
                    max_probability_difference=float(np.max(np.abs(np.array(x['probabilities'])-y['probabilities'])))),indent=2))
                return 1
        if len(left)!=len(right):
            print(f'Seed {seed}: decision counts differ: {len(left)} vs {len(right)}');return 1
    print('All recorded decisions match exactly.'); return 0


if __name__=='__main__':
    raise SystemExit(main())
