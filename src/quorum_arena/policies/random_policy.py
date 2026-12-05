"""Random and immediate-do-nothing (Null) baseline policies."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from quorum_arena.core.scenario import make_rng
from quorum_arena.core.types import AgentID


class NullPolicy:
    """Immediate do-nothing baseline policy (always emits action 0)."""

    def __init__(self, action: int = 0) -> None:
        self._action = action

    def reset(self, agent_id: AgentID, scenario_public: dict[str, Any]) -> None:
        return None

    def act(
        self,
        observation: Any,
        action_space: gym.Space[Any],
        info: dict[str, Any],
    ) -> int:
        return self._action


class RandomPolicy:
    """Seeded uniform random policy over Discrete or Box spaces."""

    def __init__(self, base_seed: int = 0) -> None:
        self._base_seed = base_seed
        self._rng: np.random.Generator = make_rng(base_seed, "random_policy")

    def reset(self, agent_id: AgentID, scenario_public: dict[str, Any]) -> None:
        step_seed = int(scenario_public.get("difficulty", 1)) * 1000 + int(
            scenario_public.get("num_agents", 4)
        )
        self._rng = make_rng(self._base_seed, agent_id, step_seed)

    def act(
        self,
        observation: Any,
        action_space: gym.Space[Any],
        info: dict[str, Any],
    ) -> Any:
        if isinstance(action_space, gym.spaces.Discrete):
            return int(self._rng.integers(action_space.start, action_space.start + action_space.n))
        return action_space.sample()
