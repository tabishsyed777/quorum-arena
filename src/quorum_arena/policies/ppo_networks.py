"""PyTorch IPPO and MAPPO actor-critic networks and Policy wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from quorum_arena.core.types import AgentID


class ActorCriticNet(nn.Module):
    """Lightweight MLP actor-critic supporting IPPO (local obs) and MAPPO (global critic)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        critic_dim: int | None = None,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.critic_dim = critic_dim if critic_dim is not None else obs_dim
        self.hidden_dim = hidden_dim

        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(self.critic_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward_actor(self, obs: torch.Tensor) -> Categorical:
        logits = self.actor(obs)
        return Categorical(logits=logits)

    def forward_critic(self, critic_input: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.critic(critic_input)
        return out.squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        critic_input: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.forward_actor(obs)
        if action is None:
            action = (
                torch.argmax(dist.logits, dim=-1)
                if deterministic
                else dist.sample()  # type: ignore[no-untyped-call]
            )
        log_prob: torch.Tensor = dist.log_prob(action)  # type: ignore[no-untyped-call]
        entropy: torch.Tensor = dist.entropy()  # type: ignore[no-untyped-call]
        c_in = obs if critic_input is None else critic_input
        value = self.forward_critic(c_in)
        return action, log_prob, entropy, value


class PPOPolicy:
    """Inference wrapper adapting a trained ``ActorCriticNet`` to the ``Policy`` protocol."""

    def __init__(
        self,
        net: ActorCriticNet,
        *,
        deterministic: bool = True,
        device: str | torch.device = "cpu",
        seed: int = 0,
    ) -> None:
        self.net = net.to(device)
        self.net.eval()
        self.deterministic = deterministic
        self.device = torch.device(device)
        self._seed = seed

    def reset(self, agent_id: AgentID, scenario_public: dict[str, Any]) -> None:
        return None

    @torch.no_grad()
    def act(
        self,
        observation: Any,
        action_space: gym.Space[Any],
        info: dict[str, Any],
    ) -> int:
        obs_arr = np.asarray(observation, dtype=np.float32).reshape(1, -1)
        obs_t = torch.from_numpy(obs_arr).to(self.device)
        dist = self.net.forward_actor(obs_t)
        action = (
            torch.argmax(dist.logits, dim=-1)
            if self.deterministic
            else dist.sample()  # type: ignore[no-untyped-call]
        )
        return int(action.item())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "obs_dim": self.net.obs_dim,
                "act_dim": self.net.act_dim,
                "critic_dim": self.net.critic_dim,
                "hidden_dim": self.net.hidden_dim,
                "state_dict": self.net.state_dict(),
            },
            path,
        )

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        deterministic: bool = True,
        device: str | torch.device = "cpu",
    ) -> PPOPolicy:
        ckpt = torch.load(path, map_location=device, weights_only=True)
        net = ActorCriticNet(
            obs_dim=int(ckpt["obs_dim"]),
            act_dim=int(ckpt["act_dim"]),
            critic_dim=int(ckpt["critic_dim"]),
            hidden_dim=int(ckpt.get("hidden_dim", 128)),
        )
        net.load_state_dict(ckpt["state_dict"])
        return cls(net, deterministic=deterministic, device=device)
