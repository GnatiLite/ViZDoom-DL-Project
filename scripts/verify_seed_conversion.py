"""Diagnostic only: replay Windows actions with signed-range-clamped engine seeds.
Run from repo root after placing windows_trace_01 there. Does not change env.py.
"""
import argparse
import hashlib
import json
from pathlib import Path
from src.env import make_env
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
if args.output.exists(): raise FileExistsError(args.output)
import numpy as np
results=[]
for condition in ('single','history'):
 for s in range(1000,1004):
  records=json.loads(Path(f'windows_trace_01/{condition}/seed_{s}_decisions.json').read_text())
  rng=np.random.RandomState(s); engine_seed=int(rng.randint(0,2**32,dtype=np.uint32))
  if s==1000: engine_seed=int(rng.randint(0,2**32,dtype=np.uint32))
  forced=min(engine_seed,2147483647)
  env=make_env('configs/predict_position.json',condition='single',render_mode='rgb_array');env.reset(seed=s);g=env.unwrapped.game
  g.send_game_command(f'viz_set_seed {forced}');g.send_game_command('map map01')
  # One command-processing tick plus the configured 16 startup ticks.
  for _ in range(1 + g.get_episode_start_time()):g.make_action([0,0,0],1)
  checks=[]
  for r in records:
   raw=g.get_state().screen_buffer
   image_match=hashlib.sha256(raw.tobytes()).hexdigest()==r['raw_sha256']
   reward=0
   for _ in range(r['ticks']):reward+=g.make_action(r['buttons'],1)
   checks.append(image_match and abs(reward-r['reward'])<1e-9)
  results.append(dict(condition=condition,seed=s,generated_seed=engine_seed,emulated_windows_seed=forced,all_images_and_rewards_match=all(checks),decisions=len(checks)))
  env.close()
print(json.dumps(results,indent=2))
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open('x') as handle: json.dump(results, handle, indent=2)
