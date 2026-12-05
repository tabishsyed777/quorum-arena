"""PettingZoo AECEnv adapter for QuorumArena environments."""

from __future__ import annotations

from typing import Any

from pettingzoo import AECEnv
from pettingzoo.utils.conversions import parallel_to_aec

from quorum_arena.core.base_env import BaseMultiAgentEnv
from quorum_arena.core.types import AgentID
from quorum_arena.wrappers.pettingzoo_parallel import QuorumParallelEnv


def make_aec_env(
    env: BaseMultiAgentEnv,
    *,
    default_seed: int = 0,
    default_difficulty: int = 1,
    default_num_agents: int = 4,
) -> AECEnv[AgentID, Any, Any]:
    """Create a PettingZoo-compliant AECEnv wrapping a BaseMultiAgentEnv."""
    parallel_env = QuorumParallelEnv(
        env,
        default_seed=default_seed,
        default_difficulty=default_difficulty,
        default_num_agents=default_num_agents,
    )
    return parallel_to_aec(parallel_env)
