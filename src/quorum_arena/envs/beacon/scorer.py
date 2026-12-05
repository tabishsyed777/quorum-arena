"""Verifiable scorer for BeaconEnv computed strictly from BeaconEngineState."""

from __future__ import annotations

from quorum_arena.core.scenario import Scenario
from quorum_arena.core.types import AgentID, ScoreBreakdown, canonical_agent_ids
from quorum_arena.envs.beacon.engine import BeaconEngineState


class BeaconScorer:
    """Computes BeaconEnv score strictly from delivered targets, time, and energy state."""

    def score(self, engine_state: BeaconEngineState, scenario: Scenario) -> ScoreBreakdown:
        agent_ids: tuple[AgentID, ...] = canonical_agent_ids(scenario.num_agents)
        time_cost_rate = float(scenario.spec["time_cost_per_step"])
        energy_cost_rate = float(scenario.spec["energy_cost_per_unit"])

        time_cost = time_cost_rate * float(engine_state.step_count)
        energy_cost = energy_cost_rate * float(engine_state.total_energy_used)
        team_score = float(engine_state.delivered_value) - time_cost - energy_cost

        # Do-nothing baseline: agents STAY for max_steps -> 0 deliveries, 0 energy, full time cost
        baseline_score = -time_cost_rate * float(scenario.max_steps)

        total_beacons = max(1, len(engine_state.beacons))
        delivery_rate = float(engine_state.delivered_count) / float(total_beacons)
        agent_scores: dict[AgentID, float] = {
            aid: float(engine_state.delivered_by_agent[aid])
            - energy_cost_rate * float(int(scenario.spec["max_energy"]) - engine_state.agent_energy[aid])
            for aid in agent_ids
        }

        return ScoreBreakdown(
            agent_scores=agent_scores,
            team_score=team_score,
            baseline_score=baseline_score,
            improvement_over_baseline=team_score - baseline_score,
            components={
                "delivered_value": float(engine_state.delivered_value),
                "delivered_count": float(engine_state.delivered_count),
                "total_beacons": float(len(engine_state.beacons)),
                "delivery_rate": delivery_rate,
                "elapsed_steps": float(engine_state.step_count),
                "total_energy_used": float(engine_state.total_energy_used),
                "time_cost": time_cost,
                "energy_cost": energy_cost,
            },
            state_digest=engine_state.digest(),
        )
