import math
from typing import Tuple

import torch
import torch.nn as nn
from torch.distributions import Normal


def _init_mlp(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)


class SquashedGaussianActor(nn.Module):
    """Reparameterized tanh-squashed Gaussian policy (eq:reparam_pursuer - eq:evader_actor)."""

    LOG_STD_MIN = -4.0
    LOG_STD_MAX = 0.5

    def __init__(self, obs_dim: int, act_dim: int, a_max: Tuple[float, ...], hidden_dim: int = 128):
        super().__init__()
        self.register_buffer("a_max", torch.tensor(a_max, dtype=torch.float32))

        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.mu_head = nn.Linear(hidden_dim, act_dim)
        self.log_std_head = nn.Linear(hidden_dim, act_dim)

        _init_mlp(self.fc1)
        _init_mlp(self.fc2)
        _init_mlp(self.mu_head, gain=0.01)
        _init_mlp(self.log_std_head, gain=0.01)
        nn.init.constant_(self.log_std_head.bias, -0.5)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.nn.functional.silu(self.ln1(self.fc1(obs)))
        h = torch.nn.functional.silu(self.ln2(self.fc2(h)))
        mu = self.mu_head(h)
        log_std = torch.clamp(self.log_std_head(h), self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mu, log_std

    def _squashed_log_prob(
        self,
        mu: torch.Tensor,
        std: torch.Tensor,
        u: torch.Tensor,
        eff_a_max: torch.Tensor,
    ) -> torch.Tensor:
        dist = Normal(mu, std)
        log_prob_u = dist.log_prob(u).sum(dim=-1)
        tanh_u = torch.tanh(u)
        # Exact change-of-variables Jacobian (eq:squashed_logprob)
        jacobian = torch.log(eff_a_max * (1.0 - tanh_u.pow(2)) + 1e-6).sum(dim=-1)
        return log_prob_u - jacobian

    def sample(
        self,
        obs: torch.Tensor,
        scale: float = 1.0,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (action, pre_tanh_u, log_prob, entropy)."""
        mu, log_std = self.forward(obs)
        std = log_std.exp()
        eff_a_max = self.a_max * max(float(scale), 1e-4)

        if deterministic:
            u = mu
        else:
            eps = torch.randn_like(mu)
            u = mu + std * eps  # reparameterization trick

        tanh_u = torch.tanh(u)
        action = (self.a_max * float(scale)) * tanh_u
        log_prob = self._squashed_log_prob(mu, std, u, eff_a_max)
        entropy = Normal(mu, std).entropy().sum(dim=-1)
        return action, u, log_prob, entropy

    def evaluate_u(
        self,
        obs: torch.Tensor,
        u: torch.Tensor,
        scale: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate exact log_prob and entropy using stored pre-tanh u (avoids atanh NaN)."""
        mu, log_std = self.forward(obs)
        std = log_std.exp()
        eff_a_max = self.a_max * max(float(scale), 1e-4)
        log_prob = self._squashed_log_prob(mu, std, u, eff_a_max)
        entropy = Normal(mu, std).entropy().sum(dim=-1)
        return log_prob, entropy


class CentralizedCritic(nn.Module):
    """Centralized state-value critic V_psi(s_t) (eq:centralized_critics)."""

    def __init__(self, state_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.v_head = nn.Linear(hidden_dim, 1)

        _init_mlp(self.fc1)
        _init_mlp(self.fc2)
        _init_mlp(self.v_head, gain=1.0)

    def forward(self, global_state: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.silu(self.ln1(self.fc1(global_state)))
        h = torch.nn.functional.silu(self.ln2(self.fc2(h)))
        return self.v_head(h).squeeze(-1)
