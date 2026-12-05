"""Procedural endowment and private valuation generator for BazaarEnv."""

from __future__ import annotations

from typing import Any

from quorum_arena.core.scenario import Scenario, ScenarioGenerator, make_rng
from quorum_arena.core.types import AgentID, canonical_agent_ids

NUM_GOODS = 4
GOOD_NAMES: tuple[str, ...] = ("ore", "grain", "spice", "cloth")
MAX_UNITS_TRACKED = 8
PRICE_TIERS: tuple[int, ...] = (2, 4, 6, 8, 10, 12, 14, 16)
MAX_BOOK_SLOTS = 8


def evaluate_utility(
    inventory: list[int],
    cash: int,
    marginal_values: list[list[int]],
    synergy_pair: tuple[int, int, int] | None = None,
) -> float:
    """Compute exact quasi-linear private utility U(inventory, cash)."""
    total = float(cash)
    for g in range(NUM_GOODS):
        qty = max(0, int(inventory[g]))
        m_curve = marginal_values[g]
        full = min(qty, len(m_curve))
        total += float(sum(m_curve[:full]))
        if qty > len(m_curve) and len(m_curve) > 0:
            total += float((qty - len(m_curve)) * m_curve[-1])
    if synergy_pair is not None:
        g1, g2, bonus = synergy_pair
        pairs = min(int(inventory[g1]), int(inventory[g2]))
        total += float(pairs * bonus)
    return total


class BazaarScenarioGenerator(ScenarioGenerator):
    """Generates private concave valuations, endowments, and trading horizons."""

    def generate(self, seed: int, difficulty: int, num_agents: int) -> Scenario:
        rng = make_rng(seed, "bazaar", difficulty, num_agents)
        agent_ids: tuple[AgentID, ...] = canonical_agent_ids(num_agents)

        endowments: dict[AgentID, list[int]] = {}
        initial_cash: dict[AgentID, int] = {}
        marginal_values: dict[AgentID, list[list[int]]] = {}
        synergies: dict[AgentID, list[int] | None] = {}

        for idx, aid in enumerate(agent_ids):
            # Concentrated endowments induce non-trivial gains from trade
            inv = [0] * NUM_GOODS
            favored_supply = idx % NUM_GOODS
            for g in range(NUM_GOODS):
                if g == favored_supply:
                    inv[g] = int(rng.integers(2, 4 + (difficulty >= 3)))
                else:
                    inv[g] = int(rng.integers(0, 2))
            endowments[aid] = inv
            initial_cash[aid] = int(rng.integers(36, 56))

            # Diminishing marginal valuations per unit
            m_curves: list[list[int]] = []
            # Make agent value goods they DON'T hold more highly -> natural gains from trade
            favored_demand = (idx + 1 + int(rng.integers(0, NUM_GOODS - 1))) % NUM_GOODS
            for g in range(NUM_GOODS):
                base = int(rng.integers(10, 16)) if g == favored_demand else int(rng.integers(4, 12))
                decay = 1 if difficulty <= 2 else int(rng.integers(2, 4))
                curve: list[int] = []
                cur = base
                for _u in range(MAX_UNITS_TRACKED):
                    curve.append(max(1, cur))
                    cur = max(1, cur - decay)
                m_curves.append(curve)
            marginal_values[aid] = m_curves

            # Pairwise complement synergy on difficulty >= 3
            if difficulty >= 3:
                g1 = favored_demand
                g2 = (favored_demand + 1) % NUM_GOODS
                bonus = int(rng.integers(2, 5))
                synergies[aid] = [g1, g2, bonus]
            else:
                synergies[aid] = None

        max_steps = max(16, 36 - difficulty * 3)
        spec: dict[str, Any] = {
            "num_goods": NUM_GOODS,
            "good_names": list(GOOD_NAMES),
            "price_tiers": list(PRICE_TIERS),
            "max_book_slots": MAX_BOOK_SLOTS,
            "endowments": endowments,
            "initial_cash": initial_cash,
            "marginal_values": marginal_values,
            "synergies": synergies,
        }
        return Scenario.build(
            env_name="bazaar",
            seed=seed,
            difficulty=difficulty,
            num_agents=num_agents,
            max_steps=max_steps,
            spec=spec,
        )
