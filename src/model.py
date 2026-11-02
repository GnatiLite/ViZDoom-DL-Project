"""CNN actor-critic for ViZDoom PPO training."""
import torch
import torch.nn as nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    """Shared CNN backbone feeding a policy head and a value head.

    in_channels : 1 for single-frame (B1); 4 for history/repeated/shuffled (M1/A1/A2).
    num_actions  : env.action_space.n.

    Architecture from plan.md §4 (verified output sizes for 84×84 input):
        Conv2d(in_channels, 32, 8×8, stride=4) → ReLU  → 32×20×20
        Conv2d(32, 64, 4×4, stride=2)          → ReLU  → 64×9×9
        Conv2d(64, 64, 3×3, stride=1)          → ReLU  → 64×7×7
        Flatten → Linear(3136, 512)            → ReLU
        policy head : Linear(512, num_actions)
        value  head : Linear(512, 1)

    Changing in_channels from 1 to 4 adds exactly 6 144 first-layer weights so
    all four-channel conditions have identical parameter counts to each other.

    forward() accepts uint8 tensors (N, C, H, W) and normalises to [0, 1]
    internally.  Callers must NOT divide by 255 before calling forward().
    """

    def __init__(self, in_channels: int, num_actions: int):
        super().__init__()
        self.in_channels = in_channels
        self.num_actions = num_actions

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3136, 512),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(512, num_actions)
        self.value_head  = nn.Linear(512, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        relu_gain = nn.init.calculate_gain("relu")
        for m in self.features.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=relu_gain)
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, obs: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        """obs: uint8 (N, C, H, W). Returns (Categorical distribution, value (N,))."""
        x = obs.float() / 255.0
        feat = self.features(x)
        return Categorical(logits=self.policy_head(feat)), self.value_head(feat).squeeze(-1)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Return value estimates (N,) without computing the action distribution."""
        x = obs.float() / 255.0
        return self.value_head(self.features(x)).squeeze(-1)
