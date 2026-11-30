"""Trace disputed checkpoints on development seeds 1000–1003 in order."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
import numpy as np
import torch
from src.checkpoints import load_checkpoint
from src.env import EnvConfig, make_env
from src.model import ActorCritic


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    # This diagnostic requires the restricted loader, even on older installs.
    if not hasattr(torch.serialization, 'safe_globals'):
        raise RuntimeError('Install supported PyTorch >=2.6 for restricted checkpoint loading')
    ckpt = load_checkpoint(args.checkpoint)
    device = torch.device(args.device)
    model = ActorCritic(ckpt['in_channels'], ckpt['num_actions']).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    args.output.mkdir(parents=True, exist_ok=False)
    paths = [Path('scripts/trace_discrepancy.py')] + [Path('src')/n for n in
             ('env.py', 'wrappers.py', 'model.py', 'checkpoints.py')]
    manifest = dict(status='running', command=sys.argv, checkpoint=str(args.checkpoint),
                    checkpoint_sha256=digest(args.checkpoint.read_bytes()),
                    condition=ckpt['condition'], episode_seeds=list(range(1000,1004)),
                    action_selection='argmax', device=str(device), python=sys.version,
                    platform=platform.platform(), torch_build=torch.__version__,
                    cuda_build=torch.version.cuda, env_config=ckpt['env_config'],
                    git_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                    packages={p:version(p) for p in ('torch','vizdoom','numpy','Pillow','gymnasium')},
                    source_sha256={str(p):digest(p.read_bytes()) for p in paths},
                    source_lf_sha256={str(p):digest(p.read_bytes().replace(b'\r\n',b'\n')) for p in paths})
    target=args.output/'manifest.json'
    target.write_text(json.dumps(manifest,indent=2)+'\n')
    env=None
    try:
        env=make_env(EnvConfig(**ckpt['env_config']),condition=ckpt['condition'],shuffle_seed=3000,render_mode='rgb_array')
        desc=env.unwrapped.description()
        assert env.action_space.n==ckpt['num_actions']
        saved=ckpt.get('environment')
        if saved:
            for key in ('action_labels','action_vectors'):
                if saved[key]!=desc[key]: raise ValueError(f'Checkpoint mismatch: {key}')
        manifest['environment']=desc
        manifest['scenario_sha256']={ext:digest(env.unwrapped.cfg_path.with_suffix(ext).read_bytes()) for ext in ('.cfg','.wad')}
        summaries=[]
        for seed in range(1000,1004):
            obs,_=env.reset(seed=seed)
            images=[]; inputs=[]; rows=[]; total=0.0
            while True:
                raw=env.unwrapped.render().copy()
                images.append(raw); inputs.append(obs.copy())
                with torch.inference_mode():
                    dist,value=model(torch.as_tensor(obs,dtype=torch.uint8,device=device).unsqueeze(0))
                probs=dist.probs[0].cpu().numpy()
                assert np.isfinite(probs).all()
                action=int(probs.argmax())
                next_obs,reward,terminated,truncated,info=env.step(action)
                total+=reward
                assert np.isclose(total,info['engine_total_reward'],rtol=1e-7,atol=1e-5)
                rows.append(dict(seed=seed,decision=len(rows),raw_sha256=digest(raw.tobytes()),
                    input_sha256=digest(obs.tobytes()),input_shape=list(obs.shape),
                    probabilities=probs.tolist(),value=float(value.item()),action=action,
                    action_label=desc['action_labels'][action],buttons=desc['action_vectors'][action],
                    reward=reward,total_reward=total,ticks=info['ticks'],episode_ticks=info['episode_ticks'],
                    terminated=terminated,truncated=truncated,kills=info['kills'],
                    next_observation_valid=info['final_observation_valid'],next_input_sha256=digest(next_obs.tobytes())))
                obs=next_obs
                if terminated or truncated: break
            # Arrays indexed by zero-based decision; each is the input BEFORE its action.
            np.savez_compressed(args.output/f'seed_{seed}_observations.npz',raw_rgb=np.stack(images),inputs=np.stack(inputs),final_input=obs)
            (args.output/f'seed_{seed}_decisions.json').write_text(json.dumps(rows,indent=2)+'\n')
            summaries.append(dict(seed=seed,episode_return=total,episode_decisions=len(rows),episode_ticks=info['episode_ticks'],success=int(info['kills']>0)))
        (args.output/'episodes.json').write_text(json.dumps(summaries,indent=2)+'\n')
        manifest['status']='complete'
        print(json.dumps(summaries))
    except BaseException as exc:
        manifest.update(status='failed',error=str(exc))
        raise
    finally:
        if env is not None: env.close()
        target.write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    main()
