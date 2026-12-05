"""Verifiable scorer for GridLockEnv computed strictly from TrafficEngineState."""

from __future__ import annotations

from quorum_arena.core.scenario import Scenario
from quorum_arena.core.types import AgentID, ScoreBreakdown, canonical_agent_ids
from quorum_arena.envs.gridlock.baseline import (
    compute_raw_performance,
    run_donothing_baseline,
    run_fixed_time_baseline,
)
from quorum_arena.envs.gridlock.engine import TrafficEngineState


class GridLockScorer:
    """Computes GridLockEnv ScoreBreakdown strictly from internal TrafficEngineState."""

    def score(self, engine_state: TrafficEngineState, scenario: Scenario) -> ScoreBreakdown:
        agent_ids: tuple[AgentID, ...] = canonical_agent_ids(scenario.num_agents)
        fixed = engine_state.fixed_baseline_cache or run_fixed_time_baseline(scenario)
        donothing = engine_state.donothing_baseline_cache or run_donothing_baseline(scenario)

        raw_perf = compute_raw_performance(
            engine_state.total_spawned,
            engine_state.total_exited,
            engine_state.total_wait_ticks,
        )
        baseline_perf = float(fixed["raw_perf"])
        donothing_perf = float(donothing["raw_perf"])

        total_spawned = max(1, engine_state.total_spawned)
        throughput_rate = float(engine_state.total_exited) / float(total_spawned)
        mean_delay = float(engine_state.total_wait_ticks) / float(total_spawned)
        fixed_wait = max(1.0, float(fixed["total_wait_ticks"]))
        delay_reduction = (fixed_wait - float(engine_state.total_wait_ticks)) / fixed_wait

        agent_scores: dict[AgentID, float] = {
            aid: float(engine_state.discharged_per_agent[aid]) / float(total_spawned)
            for aid in agent_ids
        }

        return ScoreBreakdown(
            agent_scores=agent_scores,
            team_score=raw_perf,
            baseline_score=baseline_perf,
            improvement_over_baseline=raw_perf - baseline_perf,
            components={
                "throughput_rate": throughput_rate,
                "mean_delay": mean_delay,
                "delay_reduction_vs_fixed": delay_reduction,
                "fixed_time_score": baseline_perf,
                "donothing_score": donothing_perf,
                "improvement_over_donothing": raw_perf - donothing_perf,
                "total_spawned": float(engine_state.total_spawned),
                "total_exited": float(engine_state.total_exited),
                "total_wait_ticks": float(engine_state.total_wait_ticks),
                "spillback_events": float(engine_state.spillback_events),
            },
            state_digest=engine_state.digest(),
        )
