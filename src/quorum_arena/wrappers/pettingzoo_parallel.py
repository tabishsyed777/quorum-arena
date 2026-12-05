"""PettingZoo ParallelEnv adapter for QuorumArena environments."""

from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from pettingzoo import ParallelEnv

from quorum_arena.core.base_env import BaseMultiAgentEnv
from quorum_arena.core.scenario import canonical_json
from quorum_arena.core.types import AgentID, canonical_agent_ids


class QuorumParallelEnv(ParallelEnv[AgentID, Any, Any]):  # type: ignore[misc]
    """PettingZoo ParallelEnv wrapper around a ``BaseMultiAgentEnv``."""

    metadata: ClassVar[dict[str, Any]] = {
        "render_modes": ["ansi"],
        "name": "quorum_parallel_v0",
    }

    def __init__(
        self,
        env: BaseMultiAgentEnv,
        *,
        default_seed: int = 0,
        default_difficulty: int = 1,
        default_num_agents: int = 4,
    ) -> None:
        super().__init__()
        self._env = env
        self._default_seed = default_seed
        self._default_difficulty = default_difficulty
        self._default_num_agents = default_num_agents
        self.possible_agents: list[AgentID] = list(canonical_agent_ids(default_num_agents))
        self.agents: list[AgentID] = []
        self.render_mode = "ansi"
        # Initialize underlying spaces on construction for PettingZoo API compatibility
        self._env.reset(
            seed=default_seed,
            difficulty=default_difficulty,
            num_agents=default_num_agents,
        )

    @property
    def unwrapped_quorum(self) -> BaseMultiAgentEnv:
        """Return the underlying BaseMultiAgentEnv instance."""
        return self._env

    def observation_space(self, agent: AgentID) -> gym.Space[Any]:
        return self._env.observation_space(agent)

    def action_space(self, agent: AgentID) -> gym.Space[Any]:
        return self._env.action_space(agent)

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[AgentID, Any], dict[AgentID, dict[str, Any]]]:
        opts = dict(options or {})
        difficulty = int(opts.pop("difficulty", self._default_difficulty))
        num_agents = int(opts.pop("num_agents", self._default_num_agents))
        effective_seed = self._default_seed if seed is None else int(seed)

        self.possible_agents = list(canonical_agent_ids(num_agents))
        obs, infos = self._env.reset(
            seed=effective_seed,
            difficulty=difficulty,
            num_agents=num_agents,
            options=opts or None,
        )
        self.agents = list(self.possible_agents)
        return obs, infos

    def step(
        self, actions: dict[AgentID, Any]
    ) -> tuple[
        dict[AgentID, Any],
        dict[AgentID, float],
        dict[AgentID, bool],
        dict[AgentID, bool],
        dict[AgentID, dict[str, Any]],
    ]:
        if not self.agents:
            return {}, {}, {}, {}, {}

        # Fill any already-terminated agent if needed so underlying engine gets full dict
        full_actions = dict(actions)
        out = self._env.step(full_actions)
        active = [
            aid
            for aid in self.agents
            if not (out.terminations.get(aid, False) or out.truncations.get(aid, False))
        ]
        self.agents = active
        return (
            out.observations,
            out.rewards,
            out.terminations,
            out.truncations,
            out.infos,
        )

    def state(self) -> np.ndarray[Any, np.dtype[np.float32]]:
        """Return flattened numeric summary of public state for centralized critics."""
        pub = self._env.get_public_state()
        step_val = float(pub.get("step", 0))
        return np.array([step_val], dtype=np.float32)

    def render(self) -> str:
        return canonical_json(self._env.get_public_state())

    def close(self) -> None:
        self._env.close()
