"""Reference social-welfare optimum and best-response solver for small BazaarEnv instances."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from quorum_arena.core.scenario import Scenario
from quorum_arena.core.types import AgentID, canonical_agent_ids
from quorum_arena.envs.bazaar.scenario import (
    MAX_BOOK_SLOTS,
    NUM_GOODS,
    PRICE_TIERS,
    evaluate_utility,
)


@dataclass(frozen=True)
class WelfareOptimum:
    """Exact theoretical social welfare optimum for a Bazaar Scenario (linear/concave part)."""

    initial_welfare: float
    optimal_welfare: float
    max_gains_from_trade: float
    allocations: dict[AgentID, list[int]]


def solve_optimal_welfare(scenario: Scenario) -> WelfareOptimum:
    """Compute exact optimal good allocation maximizing sum of utilities via MILP.

    Uses concave piecewise-linear marginal utility variables per good (exact for
    difficulty 1-2, and upper/exact benchmark for difficulty >= 3 without synergy
    or brute-force/branching for tiny instances).
    """
    agent_ids = canonical_agent_ids(scenario.num_agents)
    marginals: dict[AgentID, list[list[int]]] = scenario.spec["marginal_values"]
    endowments: dict[AgentID, list[int]] = scenario.spec["endowments"]
    initial_cash: dict[AgentID, int] = scenario.spec["initial_cash"]
    synergies = scenario.spec["synergies"]

    init_welfare = sum(
        evaluate_utility(
            endowments[aid],
            initial_cash[aid],
            marginals[aid],
            tuple(synergies[aid]) if synergies[aid] is not None else None,
        )
        for aid in agent_ids
    )

    total_supply = [sum(int(endowments[aid][g]) for aid in agent_ids) for g in range(NUM_GOODS)]

    # For each good g independently (exact when synergies are None; upper-bound/ref otherwise)
    allocations: dict[AgentID, list[int]] = {aid: [0] * NUM_GOODS for aid in agent_ids}
    goods_utility = 0.0

    for g in range(NUM_GOODS):
        cap = total_supply[g]
        if cap == 0:
            continue
        # Binary indicator z_{i, u} in {0, 1} for agent i receiving u-th unit (u=0..cap-1)
        # Since marginals are non-increasing, maximizing sum(m_{i,u} * z_{i,u})
        # subject to sum_{i,u} z_{i,u} == cap gives the exact optimal concave allocation!
        c_coeffs: list[float] = []
        mapping: list[tuple[int, int]] = []
        for i, aid in enumerate(agent_ids):
            curve = marginals[aid][g]
            for u in range(cap):
                val = curve[u] if u < len(curve) else curve[-1]
                c_coeffs.append(-float(val))
                mapping.append((i, u))

        num_vars = len(c_coeffs)
        a_mat = np.ones((1, num_vars), dtype=np.float64)
        res = milp(
            c=np.asarray(c_coeffs, dtype=np.float64),
            integrality=np.ones(num_vars, dtype=np.int64),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(a_mat, cap, cap),
        )
        assert res.success and res.x is not None
        for var_idx, val in enumerate(res.x):
            if val > 0.5:
                i, _u = mapping[var_idx]
                allocations[agent_ids[i]][g] += 1
        goods_utility += float(-res.fun)

    opt_welfare = float(sum(initial_cash.values())) + goods_utility
    # Add synergy utility achieved under that allocation
    for aid in agent_ids:
        if synergies[aid] is not None:
            g1, g2, bonus = synergies[aid]
            opt_welfare += float(min(allocations[aid][g1], allocations[aid][g2]) * bonus)

    return WelfareOptimum(
        initial_welfare=float(init_welfare),
        optimal_welfare=float(opt_welfare),
        max_gains_from_trade=max(0.0, float(opt_welfare - init_welfare)),
        allocations=allocations,
    )


def myopic_best_response_action(
    *,
    agent_id: AgentID,
    inventory: list[int],
    cash: int,
    marginal_values: list[list[int]],
    synergy: tuple[int, int, int] | None,
    visible_orders: list[dict[str, int | str]],
    rng: np.random.Generator | None = None,
) -> int:
    """Compute a public-observation-only greedy best-response action for ``agent_id``.

    Considers only the agent's own private valuation and the public visible order book:
    1) Accept the highest immediate positive-surplus resting order if one exists.
    2) Otherwise post an informative bid or ask near marginal value to elicit trades.
    """
    base_u = evaluate_utility(inventory, cash, marginal_values, synergy)

    best_action = 0
    best_gain = 0.0

    # 1. Evaluate accepting each visible resting order
    for slot, order in enumerate(visible_orders[:MAX_BOOK_SLOTS]):
        if str(order["owner"]) == agent_id:
            continue
        good = int(order["good"])
        price = int(order["price"])
        side = str(order["side"])
        if side == "SELL" and cash >= price:
            new_inv = list(inventory)
            new_inv[good] += 1
            gain = evaluate_utility(new_inv, cash - price, marginal_values, synergy) - base_u
            if gain > best_gain + 1e-9:
                best_gain = gain
                best_action = 65 + slot
        elif side == "BUY" and inventory[good] >= 1:
            new_inv = list(inventory)
            new_inv[good] -= 1
            gain = evaluate_utility(new_inv, cash + price, marginal_values, synergy) - base_u
            if gain > best_gain + 1e-9:
                best_gain = gain
                best_action = 65 + slot

    if best_action != 0:
        return best_action

    # 2. Otherwise post a profitable sell ask or buy bid
    candidates: list[int] = []
    for g in range(NUM_GOODS):
        if inventory[g] >= 1:
            new_inv = list(inventory)
            new_inv[g] -= 1
            loss = base_u - evaluate_utility(new_inv, cash, marginal_values, synergy)
            # Ask at least loss + 1
            for t_idx, p in enumerate(PRICE_TIERS):
                if p >= loss + 1 and p <= loss + 4:
                    candidates.append(1 + g * len(PRICE_TIERS) + t_idx)
                    break

        new_inv_b = list(inventory)
        new_inv_b[g] += 1
        gain_b = evaluate_utility(new_inv_b, cash, marginal_values, synergy) - base_u
        # Bid at most gain_b - 1
        for t_idx in range(len(PRICE_TIERS) - 1, -1, -1):
            p = PRICE_TIERS[t_idx]
            if cash >= p and p <= gain_b - 1 and p >= gain_b - 4:
                candidates.append(1 + NUM_GOODS * len(PRICE_TIERS) + g * len(PRICE_TIERS) + t_idx)
                break

    if not candidates:
        return 0
    if rng is not None:
        return int(candidates[int(rng.integers(0, len(candidates)))])
    return candidates[0]
