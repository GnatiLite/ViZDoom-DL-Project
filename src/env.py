"""A visual-only Gymnasium environment with explicit actions and cutoff semantics."""
from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image
import vizdoom as vzd


BUTTONS = {
    "basic": ["MOVE_LEFT", "MOVE_RIGHT", "ATTACK"],
    "predict_position": ["TURN_LEFT", "TURN_RIGHT", "ATTACK"],
    "take_cover": ["MOVE_LEFT", "MOVE_RIGHT"],
}


@dataclass(frozen=True)
class EnvConfig:
    scenario: str = "basic"
    action_repeat: int = 4
    max_episode_ticks: int = 300
    image_size: int = 84

    def __post_init__(self):
        if self.scenario not in BUTTONS:
            raise ValueError(f"scenario must be one of {list(BUTTONS)}")
        for key in ("action_repeat", "max_episode_ticks", "image_size"):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")


def load_config(path):
    data = json.loads(Path(path).read_text())
    unknown = set(data) - {f.name for f in fields(EnvConfig)}
    if unknown:
        raise ValueError(f"Unknown environment configuration keys: {sorted(unknown)}")
    return EnvConfig(**data)


class DoomEnv(gym.Env):
    """Returns uint8 (1,H,W); no auto-reset and no privileged model inputs.

    Native timeout is disabled. The external cap counts actual post-reset tics,
    preserving a real final image for value bootstrapping on truncation.
    Natural game endings are terminal and do not require bootstrapping.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 35}

    def __init__(self, config=EnvConfig(), render_mode=None):
        if render_mode not in (None, "rgb_array"):
            raise ValueError("Supported render modes: None, rgb_array")
        self.config = config
        self.render_mode = render_mode
        self.cfg_path = Path(vzd.scenarios_path) / f"{config.scenario}.cfg"
        self.game = vzd.DoomGame()
        self.game.load_config(str(self.cfg_path))
        self.native_timeout = self.game.get_episode_timeout()
        self.game.set_episode_timeout(0)
        self.game.set_window_visible(False)
        self.game.set_mode(vzd.Mode.PLAYER)
        self.game.set_screen_format(vzd.ScreenFormat.RGB24)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
        self.game.set_render_hud(False)
        self.game.set_sound_enabled(False)
        self.button_names = BUTTONS[config.scenario]
        self.game.set_available_buttons([getattr(vzd.Button, b) for b in self.button_names])
        self.variables = [vzd.GameVariable.HEALTH, vzd.GameVariable.AMMO2,
                          vzd.GameVariable.KILLCOUNT]
        self.game.set_available_game_variables(self.variables)
        # Index 0 = no-op; subsequent indices press exactly one listed button.
        self.actions = [[0] * len(self.button_names)] + np.eye(
            len(self.button_names), dtype=int).tolist()
        self.action_space = gym.spaces.Discrete(len(self.actions))
        self.observation_space = gym.spaces.Box(
            0, 255, (1, config.image_size, config.image_size), np.uint8)
        self._initialized = False
        self._done = True
        self._rgb = None

    def _observation(self, state):
        self._rgb = np.array(state.screen_buffer, copy=True)
        image = Image.fromarray(self._rgb).convert("L").resize(
            (self.config.image_size, self.config.image_size), Image.Resampling.BILINEAR)
        self._last_observation = np.asarray(image, dtype=np.uint8)[None].copy()
        return self._last_observation.copy()

    def _info(self):
        return {
            "episode_ticks": self._ticks,
            "instance_seed": self._instance_seed,
            "engine_seed": self._engine_seed,
            "episode_decisions": self._decisions,
            "episode_return": self._return,
            "health": float(self.game.get_game_variable(vzd.GameVariable.HEALTH)),
            "kills": int(self.game.get_game_variable(vzd.GameVariable.KILLCOUNT)),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None and not 0 <= seed < 2**32:
            raise ValueError("ViZDoom seed must be in [0, 2**32)")
        # ViZDoom 1.3.2 parses its generated uint32 engine seed via signed atoi.
        # Select an instance seed whose FIRST MT19937 draw fits signed int32.
        # Gymnasium owns the episode RNG: explicit resets reproduce its stream,
        # reset(None) advances it, independently of engine initialization.
        while True:
            instance_seed = int(self.np_random.integers(0, 2**32, dtype=np.uint32))
            engine_seed = int(np.random.RandomState(instance_seed).randint(
                0, 2**32, dtype=np.uint32))
            if engine_seed <= np.iinfo(np.int32).max:
                break
        if not self._initialized:
            # A known safe bootstrap seed; bootstrap is never a policy episode.
            self.game.set_seed(1001)
            self.game.init()
            self._initialized = True
        self.game.set_seed(instance_seed)
        self.game.new_episode()
        self._instance_seed = instance_seed
        self._engine_seed = engine_seed
        self._ticks = self._decisions = 0
        self._return = 0.0
        self._done = False
        state = self.game.get_state()
        if state is None:
            raise RuntimeError("Scenario did not produce an initial observation")
        return self._observation(state), self._info()

    def step(self, action):
        if self._done:
            raise RuntimeError("Call reset() before stepping or after an episode ends")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}; expected {self.action_space}")
        repeat = min(self.config.action_repeat, self.config.max_episode_ticks - self._ticks)
        # Map completion can reset get_episode_time() to zero, so subtracting
        # counters is wrong on winning transitions. Advance one tic at a time
        # with a held action and stop immediately when the episode finishes.
        reward = 0.0
        elapsed = 0
        for _ in range(repeat):
            reward += float(self.game.make_action(self.actions[int(action)], 1))
            elapsed += 1
            if self.game.is_episode_finished():
                break
        self._ticks += elapsed
        self._decisions += 1
        self._return += reward
        terminated = bool(self.game.is_episode_finished())
        truncated = not terminated and self._ticks >= self.config.max_episode_ticks
        self._done = terminated or truncated
        state = self.game.get_state()
        # No fabricated final image is used for a time-limit bootstrap.
        if state is None and not terminated:
            raise RuntimeError("Missing nonterminal/final observation")
        obs = self._last_observation.copy() if state is None else self._observation(state)
        info = self._info()
        info.update(ticks=elapsed, final_observation_valid=state is not None,
                    end_reason="terminal" if terminated else "time_limit" if truncated else "ongoing",
                    engine_total_reward=float(self.game.get_total_reward()))
        return obs, reward, terminated, truncated, info

    def render(self):
        return None if self._rgb is None else self._rgb.copy()

    def close(self):
        self.game.close()
        self._initialized = False
        self._done = True

    def description(self):
        return {
            "config": asdict(self.config),
            "seeding_protocol": "gymnasium-pcg64-reject-mt19937-overflow-v1",
            "scenario_config": str(self.cfg_path),
            "native_timeout_replaced": self.native_timeout,
            "episode_start_time": self.game.get_episode_start_time(),
            "buttons": self.button_names,
            "action_vectors": self.actions,
            "action_labels": ["NOOP"] + self.button_names,
            "observation": "uint8 CHW, RGB24 -> Pillow L -> bilinear resize, no crop",
            "timeout_semantics": "external post-reset tick cap; native timeout disabled",
        }


def make_env(config, condition="single", shuffle_seed=3000, render_mode=None):
    from .wrappers import VisualHistory
    if isinstance(config, (str, Path)):
        config = load_config(config)
    return VisualHistory(DoomEnv(config, render_mode=render_mode), condition, shuffle_seed)
