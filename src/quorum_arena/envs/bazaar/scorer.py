"""Verifiable BazaarEnv scorer reading exclusively from SettlementLedger."""

from __future__ import annotations

from quorum_arena.core.scenario import Scenario
from quorum_arena.core.types import AgentID, ScoreBreakdown, canonical_agent_ids
from quorum_arena.envs.bazaar.ledger import SettlementLedger
from quorum_arena.envs.bazaar.scenario import evaluate_utility


class BazaarScorer:
    """Computes realized surplus, total welfare, and fairness strictly from SettlementLedger."""

    def score(self, engine_state: SettlementLedger, scenario: Scenario) -> ScoreBreakdown:
        agent_ids: tuple[AgentID, ...] = canonical_agent_ids(scenario.num_agents)
        marginals: dict[AgentID, list[list[int]]] = scenario.spec["marginal_values"]
        synergies = scenario.spec["synergies"]

        agent_surplus: dict[AgentID, float] = {}
        for aid in agent_ids:
            syn = tuple(synergies[aid]) if synergies[aid] is not None else None
            u_init = evaluate_utility(
                engine_state.init_inventories[aid],
                engine_state.init_cash[aid],
                marginals[aid],
                syn,
            )
            u_final = evaluate_utility(
                engine_state.inventories[aid],
                engine_state.cash[aid],
                marginals[aid],
                syn,
            )
            agent_surplus[aid] = u_final - u_init

        total_welfare = float(sum(agent_surplus.values()))

        # Jain's fairness index over positive surplus gains (or 1.0 if all zero)
        pos = [max(0.0, s) for s in agent_surplus.values()]
        sum_pos = sum(pos)
        sum_sq = sum(x * x for x in pos)
        jain_fairness = 1.0 if sum_sq <= 1e-12 else (sum_pos * sum_pos) / (len(agent_ids) * sum_sq)

        surpluses = list(agent_surplus.values())
        return ScoreBreakdown(
            agent_scores=agent_surplus,
            team_score=total_welfare,
            baseline_score=0.0,  # Do-nothing / no-trade baseline always yields 0.0 surplus
            improvement_over_baseline=total_welfare,
            components={
                "total_welfare": total_welfare,
                "jain_fairness": jain_fairness,
                "min_surplus": float(min(surpluses)),
                "max_surplus": float(max(surpluses)),
                "num_trades": float(len(engine_state.trades)),
                "trade_volume_cash": float(sum(t.price for t in engine_state.trades)),
            },
            state_digest=engine_state.digest(),
        )
