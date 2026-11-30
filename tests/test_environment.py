import csv
import json

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from src.collect_random import collect
from src.env import DoomEnv, EnvConfig, make_env
from src.wrappers import CONDITIONS, VisualHistory


class CountingEnv(gym.Env):
    """Distinct images expose wrong order and cross-episode leaks."""
    observation_space = gym.spaces.Box(0, 255, (1, 2, 2), np.uint8)
    action_space = gym.spaces.Discrete(1)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.value = 10
        return np.full((1, 2, 2), self.value, np.uint8), {}

    def step(self, action):
        self.value += 1
        return np.full((1, 2, 2), self.value, np.uint8), 0.0, False, False, {}


@pytest.mark.parametrize("condition", CONDITIONS)
def test_history_order_content_reset_and_copy(condition):
    env = VisualHistory(CountingEnv(), condition)
    initial, _ = env.reset(seed=1)
    assert np.all(initial == 10)
    for _ in range(4):
        obs, *_ = env.step(0)
    expected = {"single": [14], "history": [11, 12, 13, 14],
                "repeated": [14] * 4}
    if condition == "shuffled":
        assert sorted(obs[:3, 0, 0]) == [11, 12, 13]
        assert obs[-1, 0, 0] == 14
    else:
        assert obs[:, 0, 0].tolist() == expected[condition]
    assert np.all(initial == 10)  # Earlier output not mutated by later steps.
    obs.fill(99)
    reset, _ = env.reset(seed=2)
    assert np.all(reset == 10)
    assert env.observation_space.contains(reset)


def test_shuffle_rng_independent_and_reproducible():
    a = VisualHistory(CountingEnv(), "shuffled", 3000)
    b = VisualHistory(CountingEnv(), "shuffled", 3000)
    a.reset(seed=7)
    b.reset(seed=7)
    orders = set()
    for _ in range(20):
        x, *_ = a.step(0)
        np.random.random(10)
        y, *_ = b.step(0)
        np.testing.assert_array_equal(x, y)
        orders.add(tuple(np.argsort(x[:3, 0, 0])))
    assert len(orders) > 1


def test_workers_do_not_share_history():
    a = VisualHistory(CountingEnv(), "history")
    b = VisualHistory(CountingEnv(), "history")
    a.reset()
    b.reset()
    for _ in range(5):
        a.step(0)
    obs, *_ = b.step(0)
    assert obs[:, 0, 0].tolist() == [10, 10, 10, 11]


@pytest.mark.integration
def test_cutoff_reward_ticks_and_final_image():
    env = make_env(EnvConfig(max_episode_ticks=9), "history")
    try:
        env.reset(seed=1000)
        total = 0.0
        for expected_ticks in (4, 4, 1):
            obs, reward, terminal, truncated, info = env.step(0)
            assert info["ticks"] == expected_ticks
            total += reward
        assert truncated and not terminal
        assert info["episode_ticks"] == 9
        assert total == info["engine_total_reward"] == -9
        assert info["final_observation_valid"]
        assert obs.shape == (4, 84, 84) and obs.std() > 0
        with pytest.raises(RuntimeError):
            env.step(0)
    finally:
        env.close()


@pytest.mark.integration
@pytest.mark.parametrize("scenario", ["basic", "predict_position", "take_cover"])
def test_gym_contract_and_seed_replay(scenario):
    env = DoomEnv(EnvConfig(scenario=scenario, max_episode_ticks=40))
    try:
        check_env(env, skip_render_check=True)
        records = []
        for _ in range(2):
            obs, _ = env.reset(seed=1003)
            record = [(obs.copy(), 0.0)]
            for action in [0, 1, 0, 2, 0]:
                obs, reward, t, u, _ = env.step(action)
                record.append((obs.copy(), reward))
                if t or u:
                    break
            records.append(record)
        assert len(records[0]) == len(records[1])
        for (a, ar), (b, br) in zip(*records):
            np.testing.assert_array_equal(a, b)
            assert ar == br
        with pytest.raises(ValueError):
            env.step(env.action_space.n)
    finally:
        env.close()


@pytest.mark.integration
def test_natural_terminal_and_partial_repeat():
    env = make_env(EnvConfig(scenario="take_cover", max_episode_ticks=2100), "single")
    try:
        env.reset(seed=1000)
        total = 0.0
        while True:
            _, reward, terminated, truncated, info = env.step(0)
            total += reward
            assert 0 < info["ticks"] <= 4
            if terminated or truncated:
                break
        assert terminated and not truncated
        assert info["health"] <= 0
        assert total == info["engine_total_reward"]
        with pytest.raises(RuntimeError):
            env.step(0)
    finally:
        env.close()


@pytest.mark.integration
def test_goal_completion_resets_engine_clock_without_negative_ticks():
    env = make_env(EnvConfig(), "history")
    try:
        env.reset(seed=1000)
        rng = np.random.default_rng(4000)
        total_ticks = 0
        total_reward = 0.0
        while True:
            _, reward, terminated, truncated, info = env.step(int(rng.integers(4)))
            total_ticks += info["ticks"]
            total_reward += reward
            assert 0 < info["ticks"] <= 4
            if terminated or truncated:
                break
        assert terminated and not truncated and info["kills"] == 1
        assert total_ticks == info["episode_ticks"]
        assert total_reward == info["engine_total_reward"]
        assert env.unwrapped.game.get_episode_time() == 0
    finally:
        env.close()


@pytest.mark.integration
def test_collector_artifacts_and_no_overwrite(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"scenario": "basic", "max_episode_ticks": 9}))
    output = tmp_path / "run"
    summary = collect(config, output, episodes=2, sample_steps=4)
    assert np.isfinite(summary["mean_return"])
    rows = list(csv.DictReader((output / "episodes.csv").open()))
    assert len(rows) == 2
    assert [r["eval_episode_seed"] for r in rows] == ["1000", "1001"]
    assert json.loads((output / "manifest.json").read_text())["status"] == "complete"
    with np.load(output / "sample_transitions.npz") as data:
        n = len(data["ticks"])
        assert data["observations"].shape == (n, 4, 84, 84)
        assert np.all((data["ticks"] > 0) & (data["ticks"] <= 4))
        assert sum(data["ticks"]) == int(rows[0]["episode_ticks"])
        assert bool(data["truncated"][-1]) or bool(data["terminated"][-1])
        assert summary["mean_return"] == pytest.approx(
            np.mean([float(r["episode_return"]) for r in rows]))
    with pytest.raises(FileExistsError):
        collect(config, output, episodes=2)


@pytest.mark.parametrize("kwargs", [{"action_repeat": 0}, {"max_episode_ticks": -1},
                                   {"scenario": "unknown"}, {"image_size": 1.5}])
def test_bad_config(kwargs):
    with pytest.raises(ValueError):
        EnvConfig(**kwargs)


@pytest.mark.integration
@pytest.mark.parametrize('condition', CONDITIONS)
def test_portable_seed_first_reset_and_reinitialization(condition):
    env = make_env(EnvConfig(scenario='predict_position'), condition)
    try:
        traces = []
        for i in range(3):
            if i == 2:
                env.close()
            obs, info = env.reset(seed=1003)
            assert 0 <= info['engine_seed'] <= 2147483647
            trace = [(obs.copy(), 0.0, info['engine_seed'])]
            for action in (0, 1, 2, 0):
                obs, reward, term, trunc, info = env.step(action)
                trace.append((obs.copy(), reward, info['engine_seed']))
            traces.append(trace)
        for trace in traces[1:]:
            for a, b in zip(traces[0], trace):
                np.testing.assert_array_equal(a[0], b[0])
                assert a[1:] == b[1:]
        seeds = [env.reset(seed=None)[1]['engine_seed'] for _ in range(5)]
        assert len(set(seeds)) == 5
        assert all(0 <= s <= 2147483647 for s in seeds)
    finally:
        env.close()
