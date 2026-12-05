"""Fixed-time and do-nothing reference controllers for GridLockEnv."""

from __future__ import annotations

from quorum_arena.core.scenario import Scenario
from quorum_arena.core.types import AgentID, canonical_agent_ids
from quorum_arena.envs.gridlock.engine import TrafficEngine


def compute_raw_performance(
    total_spawned: int, total_exited: int, total_wait_ticks: int
) -> float:
    """Compute un-normalized traffic efficiency score from terminal counts."""
    if total_spawned <= 0:
        return 0.0
    throughput_rate = float(total_exited) / float(total_spawned)
    mean_delay = float(total_wait_ticks) / float(total_spawned)
    return throughput_rate - 0.02 * mean_delay


def run_fixed_time_baseline(
    scenario: Scenario, cycle_half_period: int = 4
) -> dict[str, float]:
    """Run a deterministic fixed-time signal schedule on ``scenario``."""
    engine = TrafficEngine(scenario)
    agent_ids: tuple[AgentID, ...] = canonical_agent_ids(scenario.num_agents)
    total_reward = 0.0
    for t in range(scenario.max_steps):
        phase = (t // cycle_half_period) % 2
        actions = {aid: phase for aid in agent_ids}
        _, r_team = engine.step(actions)
        total_reward += r_team

    st = engine.state
    return {
        "raw_perf": compute_raw_performance(st.total_spawned, st.total_exited, st.total_wait_ticks),
        "total_spawned": float(st.total_spawned),
        "total_exited": float(st.total_exited),
        "total_wait_ticks": float(st.total_wait_ticks),
        "total_reward": total_reward,
    }


def run_donothing_baseline(scenario: Scenario) -> dict[str, float]:
    """Run a do-nothing controller (never switches away from phase 0) on ``scenario``."""
    engine = TrafficEngine(scenario)
    agent_ids: tuple[AgentID, ...] = canonical_agent_ids(scenario.num_agents)
    total_reward = 0.0
    for _t in range(scenario.max_steps):
        actions = {aid: 0 for aid in agent_ids}
        _, r_team = engine.step(actions)
        total_reward += r_team

    st = engine.state
    return {
        "raw_perf": compute_raw_performance(st.total_spawned, st.total_exited, st.total_wait_ticks),
        "total_spawned": float(st.total_spawned),
        "total_exited": float(st.total_exited),
        "total_wait_ticks": float(st.total_wait_ticks),
        "total_reward": total_reward,
    }
