"""Regression tests for PPO boundaries, resume provenance and log accounting."""
import csv
from dataclasses import asdict
import json

import gymnasium as gym
import numpy as np
import pytest
import torch

from src.checkpoints import load_checkpoint
from src.env import EnvConfig
from src.model import ActorCritic
from src.train import TrainConfig, _compute_gae, _ppo_update, train


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize('field,value', [
    ('ppo_epochs', 0), ('rollout_length', True), ('checkpoint_interval', 0),
    ('learning_rate', float('nan')), ('max_grad_norm', 0),
    ('entropy_coef', -1), ('normalize_advantages', 'false'),
])
def test_invalid_config(field, value):
    with pytest.raises(ValueError):
        TrainConfig(**{field: value})


def test_gae_bootstraps_real_truncation_observation_and_stops_at_reset():
    class ValueModel:
        def get_value(self, obs):
            return obs[:, 0, 0, 0].float()
    rollout = dict(rewards=np.array([1, 2, 3], np.float32),
                   values=np.array([10, 20, 30], np.float32),
                   terminated=np.array([False, False, True]),
                   truncated=np.array([True, False, False]),
                   next_obs=np.array([5, 99, 99], np.uint8).reshape(3, 1, 1, 1))
    adv, returns = _compute_gae(rollout, ValueModel(), torch.device('cpu'), 1, 1)
    np.testing.assert_allclose(adv, [-4, -15, -27])
    np.testing.assert_allclose(returns, [6, 5, 3])


def test_one_sample_update_remains_finite():
    model = ActorCritic(1, 4)
    optimizer = torch.optim.Adam(model.parameters())
    obs = np.zeros((1, 1, 84, 84), np.uint8)
    with torch.no_grad():
        dist, _ = model(torch.tensor(obs))
        logprob = dist.log_prob(torch.tensor([0])).numpy()
    rollout = dict(obs=obs, actions=np.array([0]), rewards=np.array([1.]), log_probs=logprob)
    stats = _ppo_update(rollout, np.array([1.]), np.array([1.]), model, optimizer,
                        TrainConfig(rollout_length=1, minibatch_size=1, ppo_epochs=1), torch.device('cpu'))
    assert all(np.isfinite(v) for v in stats.values())
    with pytest.raises(FloatingPointError):
        _ppo_update(rollout, np.array([1.]), np.array([np.nan]), model, optimizer,
                    TrainConfig(rollout_length=1, minibatch_size=1, ppo_epochs=1), torch.device('cpu'))


class ShortEnv:
    def __init__(self, config, condition):
        self.config = config
        self.observation_space = gym.spaces.Box(0, 255, (1 if condition == 'single' else 4, 84, 84), np.uint8)
        self.action_space = gym.spaces.Discrete(4)
        self.unwrapped = self
        self.closed = False

    def description(self):
        return {'action_vectors': [[0], [1], [2], [3]], 'action_labels': ['NOOP', 'L', 'R', 'A']}

    def reset(self, seed=None):
        self.steps = 0
        return np.zeros(self.observation_space.shape, np.uint8), {}

    def step(self, action):
        self.steps += 1
        return (np.full(self.observation_space.shape, 7, np.uint8), 1., False, self.steps == 2,
                dict(episode_return=2., episode_decisions=self.steps, episode_ticks=4*self.steps,
                     end_reason='time_limit', kills=0, health=100))

    def close(self):
        self.closed = True


@pytest.fixture
def training_run(tmp_path, monkeypatch):
    environments = []
    def factory(config, condition, shuffle_seed):
        env = ShortEnv(config, condition)
        environments.append(env)
        return env
    monkeypatch.setattr('src.train.make_env', factory)
    config_path = tmp_path / 'environment.json'
    config_path.write_text(json.dumps(asdict(EnvConfig())))
    cfg = TrainConfig(env_config=str(config_path), rollout_length=4, minibatch_size=4,
                      ppo_epochs=1, checkpoint_interval=4)
    output = tmp_path / 'run'
    train(cfg, 'single', 0, 8, output, 'training.json', 'cpu')
    return cfg, config_path, output, environments


def rows(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def test_resume_uses_snapshot_and_keeps_counts(training_run):
    cfg, config_path, output, envs = training_run
    assert [int(r['decisions']) for r in rows(output / 'training_episodes.csv')] == [2, 4, 6, 8]
    config_path.unlink()  # Portable resume must not need the old file.
    before = json.loads((output / 'manifest.json').read_text())
    train(cfg, 'history', 99, 12, output, 'unused.json', 'cpu', str(output / 'checkpoint_final.pt'))
    assert envs[-1].config == EnvConfig()
    assert all(e.closed for e in envs)
    assert [int(r['update']) for r in rows(output / 'training_updates.csv')] == [1, 2, 3]
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['decisions'] == 12 and summary['updates'] == 3
    assert summary['session_decisions'] == 4 and summary['session_updates'] == 1
    assert summary['decisions_per_second'] == pytest.approx(4 / summary['session_wall_seconds'], rel=.2)
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['previous_manifest'] == before
    checkpoint = load_checkpoint(output / 'checkpoint_final.pt')
    assert checkpoint['updates'] == 3 and checkpoint['condition'] == 'single' and checkpoint['seed'] == 0
    assert checkpoint['environment'] == envs[-1].description()
    assert type(checkpoint['num_actions']) is int
    assert torch.load(output / 'checkpoint_final.pt', weights_only=True)['decisions'] == 12


def test_old_checkpoint_rejects_log_conflicts_but_can_fork(training_run, tmp_path):
    cfg, _, output, _ = training_run
    checkpoint = output / 'checkpoint_00000004.pt'
    original = (output / 'manifest.json').read_bytes()
    with pytest.raises(ValueError, match='logs differ'):
        train(cfg, 'single', 0, 12, output, '', 'cpu', str(checkpoint))
    assert (output / 'manifest.json').read_bytes() == original
    fork = tmp_path / 'fork'
    train(cfg, 'single', 0, 8, fork, '', 'cpu', str(checkpoint))
    assert [int(r['update']) for r in rows(fork / 'training_updates.csv')] == [2]
    assert [int(r['decisions']) for r in rows(fork / 'training_episodes.csv')] == [6, 8]
    with pytest.raises(ValueError, match='must exceed'):
        train(cfg, 'single', 0, 4, output, '', 'cpu', str(checkpoint))


def test_safe_legacy_numpy_checkpoint(tmp_path):
    path = tmp_path / 'legacy.pt'
    torch.save({'num_actions': np.int64(4), 'model_state': {'weight': torch.ones(1)}}, path)
    assert load_checkpoint(path)['num_actions'] == 4


@pytest.mark.skipif(
    not hasattr(torch.serialization, "safe_globals"),
    reason="pickle-rejection requires torch>=2.4 safe_globals"
)
def test_loader_rejects_unknown_pickle_globals(tmp_path):
    import pickle
    from pathlib import PosixPath
    path = tmp_path / 'unsupported.pt'
    torch.save({'unexpected': PosixPath('unused')}, path)
    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(path)


def test_legacy_resume_infers_updates_and_preserves_elapsed_lower_bound(training_run, tmp_path):
    cfg, _, output, _ = training_run
    checkpoint = load_checkpoint(output / 'checkpoint_final.pt')
    for key in ('updates', 'elapsed_seconds', 'environment', 'schema_version'):
        checkpoint.pop(key)
    path = output / 'legacy.pt'
    torch.save(checkpoint, path)
    fork = tmp_path / 'legacy_resume'
    train(cfg, 'single', 0, 12, fork, '', 'cpu', str(path))
    result = load_checkpoint(fork / 'checkpoint_final.pt')
    assert result['updates'] == 3
    assert result['elapsed_seconds'] >= float(rows(output / 'training_episodes.csv')[-1]['elapsed_seconds'])


def test_reward_scale_affects_rollout_not_episode_return(tmp_path, monkeypatch):
    """reward_scale multiplies rollout rewards used in GAE/PPO; episode returns in
    logs remain in original environment units (env tracks them before scaling)."""
    from src.train import _collect_rollout, TrainConfig
    from src.model import ActorCritic

    environments = []
    def factory(config, condition, shuffle_seed):
        env = ShortEnv(config, condition)
        environments.append(env)
        return env
    monkeypatch.setattr('src.train.make_env', factory)

    config_path = tmp_path / 'env.json'
    config_path.write_text(json.dumps(asdict(EnvConfig())))
    cfg_path = str(config_path)

    model = ActorCritic(1, 4)
    env_scaled = ShortEnv(EnvConfig(), 'single')
    env_unscaled = ShortEnv(EnvConfig(), 'single')
    obs_s, _ = env_scaled.reset()
    obs_u, _ = env_unscaled.reset()
    device = torch.device('cpu')

    rollout_scaled, _, completed_scaled = _collect_rollout(
        env_scaled, model, obs_s, device, rollout_length=4, reward_scale=10.0)
    rollout_unscaled, _, completed_unscaled = _collect_rollout(
        env_unscaled, model, obs_u, device, rollout_length=4, reward_scale=1.0)

    env_scaled.close()
    env_unscaled.close()

    # Rollout rewards are scaled.
    np.testing.assert_allclose(
        rollout_scaled['rewards'], rollout_unscaled['rewards'] * 10.0, rtol=1e-5)
    # Episode returns in completed info keep original env units (not scaled).
    if completed_scaled and completed_unscaled:
        assert completed_scaled[0]['episode_return'] == pytest.approx(
            completed_unscaled[0]['episode_return'], rel=1e-5)


def test_reward_scale_saved_in_checkpoint(tmp_path, monkeypatch):
    """reward_scale appears in the checkpoint's train_config field."""
    def factory(config, condition, shuffle_seed):
        return ShortEnv(config, condition)
    monkeypatch.setattr('src.train.make_env', factory)

    config_path = tmp_path / 'env.json'
    config_path.write_text(json.dumps(asdict(EnvConfig())))
    cfg = TrainConfig(env_config=str(config_path), rollout_length=4, minibatch_size=4,
                      ppo_epochs=1, checkpoint_interval=4, reward_scale=0.5)
    output = tmp_path / 'run_scale'
    train(cfg, 'single', 0, 4, output, '', 'cpu')
    ckpt = load_checkpoint(output / 'checkpoint_final.pt')
    assert ckpt['train_config']['reward_scale'] == pytest.approx(0.5)


def test_reward_scale_default_is_one_and_backward_compatible(tmp_path, monkeypatch):
    """reward_scale=1.0 is the default; a checkpoint without it loads cleanly."""
    def factory(config, condition, shuffle_seed):
        return ShortEnv(config, condition)
    monkeypatch.setattr('src.train.make_env', factory)

    config_path = tmp_path / 'env.json'
    config_path.write_text(json.dumps(asdict(EnvConfig())))
    cfg = TrainConfig(env_config=str(config_path), rollout_length=4, minibatch_size=4,
                      ppo_epochs=1, checkpoint_interval=4)
    assert cfg.reward_scale == 1.0

    output = tmp_path / 'run_default'
    train(cfg, 'single', 0, 4, output, '', 'cpu')
    ckpt = load_checkpoint(output / 'checkpoint_final.pt')
    assert ckpt['train_config']['reward_scale'] == pytest.approx(1.0)

    # Simulate a legacy checkpoint without reward_scale in train_config.
    legacy_train_config = {k: v for k, v in ckpt['train_config'].items()
                           if k != 'reward_scale'}
    legacy_path = tmp_path / 'legacy_scale.pt'
    legacy_ckpt = dict(ckpt)
    legacy_ckpt['train_config'] = legacy_train_config
    torch.save(legacy_ckpt, legacy_path)

    fork = tmp_path / 'fork_legacy'
    # Should resume without error; TrainConfig uses default reward_scale=1.0.
    train(cfg, 'single', 0, 8, fork, '', 'cpu', str(legacy_path))


def test_loader_fails_closed_without_safe_globals(monkeypatch):
    monkeypatch.delattr(torch.serialization, 'safe_globals', raising=False)
    with pytest.raises(RuntimeError, match='upgrade PyTorch'):
        load_checkpoint('must_not_be_loaded.pt')
