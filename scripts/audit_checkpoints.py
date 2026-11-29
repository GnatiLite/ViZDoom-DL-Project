from pathlib import Path
import argparse
import csv,json,hashlib
from collections import Counter
import numpy as np
import torch
from PIL import Image,ImageDraw
from src.checkpoints import load_checkpoint
from src.env import EnvConfig,make_env
from src.model import ActorCritic
from src.evaluate import evaluate
from src.plot_results import plot_results

def parse_args():
 parser=argparse.ArgumentParser(description="Audit intermediate/final policies on the 20 development seeds; save traces and gameplay.")
 parser.add_argument('--single-run',type=Path,required=True)
 parser.add_argument('--history-run',type=Path,required=True)
 parser.add_argument('--single-evaluation',type=Path,required=True)
 parser.add_argument('--history-evaluation',type=Path,required=True)
 parser.add_argument('--intermediate',default='checkpoint_00050176.pt')
 parser.add_argument('--output',type=Path,required=True)
 parser.add_argument('--device',default='cpu')
 return parser.parse_args()

def write_csv(path,rows):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 args=parse_args()
 torch.set_num_threads(2)
 root=args.output
 root.mkdir(parents=True,exist_ok=False)
 device=args.device
 results={}
 eval_paths=[]
 runs={'single':args.single_run,'history':args.history_run}
 evaluations={'single':args.single_evaluation,'history':args.history_evaluation}
 for condition in ('single','history'):
  for stage,filename in [('mid',args.intermediate),('final','checkpoint_final.pt')]:
   label=f'{condition}_{stage}';checkpoint=runs[condition]/filename
   if stage=='mid':
    evaluation=root/f'eval_{label}';evaluate(checkpoint,evaluation,split='dev',device=device)
   else: evaluation=evaluations[condition]
   manifest=json.loads((evaluation/'manifest.json').read_text())
   if (manifest.get('status')!='complete' or manifest.get('action_selection')!='argmax'
       or manifest.get('episode_seeds')!=list(range(1000,1020))
       or manifest.get('checkpoint_sha256')!=hashlib.sha256(checkpoint.read_bytes()).hexdigest()):
    raise ValueError(f"Evaluation must be complete argmax development data for this checkpoint: {evaluation}")
   eval_paths.append(evaluation)
   ckpt=load_checkpoint(checkpoint);model=ActorCritic(ckpt['in_channels'],ckpt['num_actions']).to(device);model.load_state_dict(ckpt['model_state']);model.eval()
   env=make_env(EnvConfig(**ckpt['env_config']),condition,render_mode='rgb_array');labels=env.unwrapped.description()['action_labels'];traces=[];episodes=[];counts=Counter();panels=[]
   expected={int(r['eval_episode_seed']):r for r in csv.DictReader((evaluation/'episodes.csv').open())}
   try:
    for seed in range(1000,1020):
     obs,_=env.reset(seed=seed);actions=[];frames=[];episode_return=0
     while True:
      with torch.inference_mode():
       dist,value=model(torch.as_tensor(obs,device=device).unsqueeze(0));probs=dist.probs[0].cpu().numpy();action=int(probs.argmax())
      if seed in (1000,1001,1003):
       im=Image.fromarray(env.unwrapped.render()).resize((640,480));draw=ImageDraw.Draw(im);draw.rectangle((0,0,640,24),fill='black');draw.text((5,5),f'{label} seed {seed} decision {len(actions)+1}: {labels[action]}',fill='white');frames.append(im)
      obs,reward,term,trunc,info=env.step(action);episode_return+=reward;actions.append(action);counts[labels[action]]+=1
      traces.append(dict(seed=seed,decision=len(actions),action=labels[action],probability=float(probs[action]),entropy=float(-(probs*np.log(probs+1e-12)).sum()),reward=reward,ticks=info['episode_ticks'],**{f'p_{l}':float(v) for l,v in zip(labels,probs)}))
      if term or trunc:break
     assert np.isclose(episode_return,float(expected[seed]['episode_return']),atol=1e-9)
     assert info['episode_ticks']==int(expected[seed]['episode_ticks'])
     episodes.append(dict(seed=seed,episode_return=episode_return,success=int(info['kills']>0),actions=' '.join(labels[a] for a in actions),episode_ticks=info['episode_ticks']))
     if frames:
      frames[0].save(root/f'{label}_seed{seed}.gif',save_all=True,append_images=frames[1:],duration=114,loop=0)
      for i in sorted(set([0,len(frames)//2,len(frames)-1])):panels.append(frames[i])
    write_csv(root/f'{label}_actions.csv',traces);write_csv(root/f'{label}_episodes.csv',episodes)
    sheet=Image.new('RGB',(640*3,480*3))
    for i,im in enumerate(panels):sheet.paste(im,((i%3)*640,(i//3)*480))
    sheet.save(root/f'{label}_contact.png')
    results[label]=dict(checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),decisions=ckpt['decisions'],evaluation=str(evaluation),summary=json.loads((evaluation/'summary.json').read_text()),action_counts=dict(counts),mean_action_probability=float(np.mean([r['probability'] for r in traces])),mean_policy_entropy=float(np.mean([r['entropy'] for r in traces])),unique_action_sequences=len(set(r['actions'] for r in episodes)),trace_matches_evaluation=True)
    print(label,json.dumps(results[label]),flush=True)
   finally:env.close()
 plot_results(eval_paths,root/'figures',training=list(runs.values()))
 (root/'audit.json').write_text(json.dumps(dict(device=device,seeds=list(range(1000,1020)),results=results),indent=2)+'\n')
 print('AUDIT_COMPLETE',root,flush=True)

if __name__=='__main__':
 main()
