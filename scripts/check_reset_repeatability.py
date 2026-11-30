"""Probe fresh-instance versus repeated-reset inputs using development seed 1000."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from src.env import make_env


def probe():
    results = {}
    for condition in ('single', 'history', 'repeated', 'shuffled'):
        instances = []
        for _ in range(2):
            env = make_env('configs/predict_position.json', condition=condition, shuffle_seed=3000)
            try:
                trajectories = []
                for _ in range(3):
                    obs, _ = env.reset(seed=1000)
                    assert obs.dtype == np.uint8
                    assert obs.shape == (1 if condition == 'single' else 4, 84, 84)
                    assert all(np.array_equal(obs[0], frame) for frame in obs)
                    hashes = [hashlib.sha256(obs.tobytes()).hexdigest()]
                    for action in (0, 1, 2, 0, 1, 2):
                        previous = obs.copy()
                        obs, _, terminated, truncated, _ = env.step(action)
                        assert not (terminated or truncated)
                        if condition == 'history':
                            assert np.array_equal(obs[:3], previous[1:])
                        if condition == 'repeated':
                            assert all(np.array_equal(obs[0], frame) for frame in obs)
                        hashes.append(hashlib.sha256(obs.tobytes()).hexdigest())
                    trajectories.append(hashes)
                instances.append(trajectories)
            finally:
                env.close()
        results[condition] = dict(
            shape=list(obs.shape), reset_copies_verified=True,
            fresh_instances_match=instances[0] == instances[1],
            first_vs_second_reset_match=instances[0][0] == instances[0][1],
            second_vs_third_reset_match=instances[0][1] == instances[0][2],
            observation_sha256=instances, actions=[0, 1, 2, 0, 1, 2], seed=1000)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    results = probe()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as handle:
        json.dump(results, handle, indent=2)
        handle.write('\n')
    print(json.dumps({c: {k: v for k, v in r.items() if 'match' in k}
                      for c, r in results.items()}, indent=2))


if __name__ == '__main__':
    main()
