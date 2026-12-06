# QuorumArena Independent Scorer Review Pack

## Purpose
This pack gives an **independent second model / external reviewer** everything needed to author **30 wrong-but-plausible** and **30 correct-but-different** terminal engine state outcomes per environment (`gridlock`, `bazaar`, `beacon`) without circular bias from the original test author.

## Instructions for the Independent Reviewer Model
Generate three JSON files under `audit/mutants_independent/`:
1. `audit/mutants_independent/gridlock.json`
2. `audit/mutants_independent/bazaar.json`
3. `audit/mutants_independent/beacon.json`

Each JSON file must follow this exact schema:
```json
{
  "env_name": "gridlock | bazaar | beacon",
  "wrong_but_plausible": [
    {
      "id": "w_01",
      "scenario_seed": 10,
      "difficulty": 2,
      "num_agents": 2,
      "state": { ... },
      "rationale": "Why a naive scorer might accept this despite it failing the spec"
    }
  ],
  "correct_but_different": [
    {
      "id": "c_01",
      "scenario_seed": 10,
      "difficulty": 2,
      "num_agents": 2,
      "state": { ... },
      "rationale": "Why this diverse outcome legitimately satisfies the task"
    }
  ]
}
```
Provide **30** entries in `wrong_but_plausible` and **30** entries in `correct_but_different` per environment.
Then run:
```bash
.venv/bin/python audit/load_independent_mutants.py
```
to evaluate false-accept and false-reject rates on all scorers.

## Scorer & Public State Specifications

### Core Scorer (`src/quorum_arena/core/scorer.py`)
```python
"""Scorer protocol and integrity verification utilities."""

from __future__ import annotations

import math
from typing import Any, Protocol, runtime_checkable

from quorum_arena.core.scenario import Scenario
from quorum_arena.core.types import ScoreBreakdown


@runtime_checkable
class Scorer(Protocol):
    """Protocol for verifiable scorers computed strictly from engine state."""

    def score(self, engine_state: Any, scenario: Scenario) -> ScoreBreakdown:
        """Compute authoritative ScoreBreakdown from internal engine state."""
        ...


def verify_score_breakdown(breakdown: ScoreBreakdown) -> None:
    """Validate numerical consistency and completeness of a ScoreBreakdown."""
    for name, val in [
        ("team_score", breakdown.team_score),
        ("baseline_score", breakdown.baseline_score),
        ("improvement_over_baseline", breakdown.improvement_over_baseline),
    ]:
        if not math.isfinite(val):
            raise ValueError(f"ScoreBreakdown.{name} is not finite: {val}")

    for aid, val in breakdown.agent_scores.items():
        if not math.isfinite(val):
            raise ValueError(f"ScoreBreakdown.agent_scores[{aid}] is not finite: {val}")

    for comp, val in breakdown.components.items():
        if not math.isfinite(val):
            raise ValueError(f"ScoreBreakdown.components[{comp}] is not finite: {val}")

    expected_delta = breakdown.team_score - breakdown.baseline_score
    if abs(expected_delta - breakdown.improvement_over_baseline) > 1e-7:
        raise ValueError(
            "ScoreBreakdown inconsistency: "
            f"team_score - baseline_score = {expected_delta}, "
            f"improvement_over_baseline = {breakdown.improvement_over_baseline}"
        )

    if not breakdown.state_digest:
        raise ValueError("ScoreBreakdown.state_digest must be non-empty")
```

### Core Types (`ScoreBreakdown`) (`src/quorum_arena/core/types.py`)
```python
"""Core types, exceptions, and reward/score separation utilities for QuorumArena."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

AgentID = str

MIN_AGENTS = 2
MAX_AGENTS = 16
MIN_DIFFICULTY = 1
MAX_DIFFICULTY = 5


class QuorumError(Exception):
    """Base exception for QuorumArena errors."""


class LifecycleError(QuorumError):
    """Raised when an environment is stepped out of valid lifecycle order."""


class InvalidActionError(QuorumError):
    """Raised when an agent submits a malformed or out-of-space action."""


class ScenarioError(QuorumError):
    """Raised when scenario parameters are invalid."""


class ReplayMismatchError(QuorumError):
    """Raised when deterministic replay diverges from recorded trajectory."""


def canonical_agent_ids(num_agents: int) -> tuple[AgentID, ...]:
    """Return canonical sorted agent identifiers for ``num_agents`` in [2, 16]."""
    if isinstance(num_agents, bool) or not isinstance(num_agents, int):
        raise ScenarioError(f"num_agents must be an int, got {type(num_agents).__name__}")
    if not (MIN_AGENTS <= num_agents <= MAX_AGENTS):
        raise ScenarioError(
            f"num_agents must be in [{MIN_AGENTS}, {MAX_AGENTS}], got {num_agents}"
        )
    return tuple(f"agent_{i:02d}" for i in range(num_agents))


class RewardMode(StrEnum):
    """Selects how RL training rewards are constructed from individual and team signals."""

    TEAM = "team"
    INDIVIDUAL = "individual"
    MIXED = "mixed"
    BASELINE_DELTA = "baseline_delta"


@dataclass(frozen=True)
class ScoreBreakdown:
    """Authoritative evaluation metrics derived strictly from engine state.

    Scores are never sourced from agent outputs or messages and remain independent
    of ``RewardMode`` shaping used during RL training.
    """

    agent_scores: dict[AgentID, float]
    team_score: float
    baseline_score: float
    improvement_over_baseline: float
    components: dict[str, float] = field(default_factory=dict)
    state_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize breakdown to a canonical JSON-compatible dictionary."""
        return {
            "agent_scores": {k: float(self.agent_scores[k]) for k in sorted(self.agent_scores)},
            "team_score": float(self.team_score),
            "baseline_score": float(self.baseline_score),
            "improvement_over_baseline": float(self.improvement_over_baseline),
            "components": {k: float(self.components[k]) for k in sorted(self.components)},
            "state_digest": str(self.state_digest),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScoreBreakdown:
        """Reconstruct a ScoreBreakdown from a serialized mapping."""
        return cls(
            agent_scores={str(k): float(v) for k, v in data["agent_scores"].items()},
            team_score=float(data["team_score"]),
            baseline_score=float(data["baseline_score"]),
            improvement_over_baseline=float(data["improvement_over_baseline"]),
            components={str(k): float(v) for k, v in data.get("components", {}).items()},
            state_digest=str(data.get("state_digest", "")),
        )


@dataclass(frozen=True)
class StepOutput:
    """Simultaneous multi-agent transition output with separated reward signals."""

    observations: dict[AgentID, Any]
    rewards: dict[AgentID, float]
    reward_individual: dict[AgentID, float]
    reward_team: float
    terminations: dict[AgentID, bool]
    truncations: dict[AgentID, bool]
    infos: dict[AgentID, dict[str, Any]]


def mix_rewards(
    agent_ids: tuple[AgentID, ...],
    reward_individual: Mapping[AgentID, float],
    reward_team: float,
    baseline_delta: float,
    mode: RewardMode,
    alpha: float = 0.5,
) -> dict[AgentID, float]:
    """Combine individual, team, and baseline-delta signals into RL training rewards."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    out: dict[AgentID, float] = {}
    for aid in agent_ids:
        r_ind = float(reward_individual.get(aid, 0.0))
        if mode == RewardMode.TEAM:
            out[aid] = float(reward_team)
        elif mode == RewardMode.INDIVIDUAL:
            out[aid] = r_ind
        elif mode == RewardMode.MIXED:
            out[aid] = alpha * r_ind + (1.0 - alpha) * float(reward_team)
        elif mode == RewardMode.BASELINE_DELTA:
            out[aid] = float(baseline_delta)
        else:  # pragma: no cover - defensive exhaustiveness
            raise ValueError(f"Unsupported RewardMode: {mode}")
    return out
```

### GridLockScorer (`src/quorum_arena/envs/gridlock/scorer.py`)
```python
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
```

### GridLock Engine State (`src/quorum_arena/envs/gridlock/engine.py`)
```python
"""Microscopic queue and signal-phase traffic simulator for GridLockEnv."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from quorum_arena.core.scenario import Scenario, canonical_digest
from quorum_arena.core.types import AgentID, canonical_agent_ids
from quorum_arena.envs.gridlock.scenario import DIRS


@dataclass
class TrafficEngineState:
    """Authoritative internal simulator state read by GridLockScorer."""

    queues: dict[AgentID, dict[str, int]]
    phases: dict[AgentID, int]
    phase_timers: dict[AgentID, int]
    clearance_remaining: dict[AgentID, int]
    active_incidents: dict[AgentID, bool]
    total_spawned: int
    total_exited: int
    total_wait_ticks: int
    spillback_events: int
    discharged_per_agent: dict[AgentID, int]
    step_count: int
    step_discharged: int = 0
    step_queue_sum: int = 0
    fixed_baseline_cache: dict[str, float] = field(default_factory=dict)
    donothing_baseline_cache: dict[str, float] = field(default_factory=dict)

    def digest(self) -> str:
        return canonical_digest(
            {
                "queues": self.queues,
                "phases": self.phases,
                "total_spawned": self.total_spawned,
                "total_exited": self.total_exited,
                "total_wait_ticks": self.total_wait_ticks,
                "spillback_events": self.spillback_events,
                "step_count": self.step_count,
            }
        )


class TrafficEngine:
    """Deterministic queue-based multi-intersection traffic simulator."""

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario
        self.agent_ids = canonical_agent_ids(scenario.num_agents)
        spec = scenario.spec
        self.downstream: dict[AgentID, dict[str, str | None]] = spec["downstream"]
        self.neighbors: dict[AgentID, list[AgentID]] = spec["neighbors"]
        self.link_capacity = int(spec["link_capacity"])
        self.discharge_rate = int(spec["discharge_rate"])
        self.min_green_steps = int(spec["min_green_steps"])
        self.clearance_steps = int(spec["clearance_steps"])
        self.arrivals: list[list[list[int]]] = spec["arrivals"]
        self.incidents: list[dict[str, Any]] = spec["incidents"]

        self.state = TrafficEngineState(
            queues={aid: {d: 0 for d in DIRS} for aid in self.agent_ids},
            phases={aid: 0 for aid in self.agent_ids},  # 0=NS_GREEN, 1=EW_GREEN
            phase_timers={aid: 0 for aid in self.agent_ids},
            clearance_remaining={aid: 0 for aid in self.agent_ids},
            active_incidents={aid: False for aid in self.agent_ids},
            total_spawned=0,
            total_exited=0,
            total_wait_ticks=0,
            spillback_events=0,
            discharged_per_agent={aid: 0 for aid in self.agent_ids},
            step_count=0,
        )

    def step(self, actions: dict[AgentID, int]) -> tuple[dict[AgentID, float], float]:
        """Advance traffic simulator by one discrete tick."""
        t = self.state.step_count
        if t >= self.scenario.max_steps:
            return {aid: 0.0 for aid in self.agent_ids}, 0.0

        # 1. Update active incidents for step t
        for aid in self.agent_ids:
            self.state.active_incidents[aid] = False
        inc_divisors: dict[AgentID, int] = {aid: 1 for aid in self.agent_ids}
        for inc in self.incidents:
            if int(inc["start_step"]) <= t < int(inc["end_step"]):
                aid = str(inc["agent_id"])
                self.state.active_incidents[aid] = True
                inc_divisors[aid] = max(1, int(inc["capacity_divisor"]))

        # 2. Spawn boundary arrivals into incoming queues.
        # Boundary entry approaches admit all scenario demand (never silently drop
        # vehicles from total_spawned), while internal links enforce link_capacity spillback.
        step_arr = self.arrivals[t]
        for idx, aid in enumerate(self.agent_ids):
            for d_idx, d in enumerate(DIRS):
                arr = int(step_arr[idx][d_idx])
                if arr > 0:
                    if self.state.queues[aid][d] >= self.link_capacity:
                        self.state.spillback_events += 1
                    self.state.queues[aid][d] += arr
                    self.state.total_spawned += arr

        # 3. Apply signal phase transitions with min-green and clearance constraints
        for aid in self.agent_ids:
            target_phase = int(actions[aid])
            if self.state.clearance_remaining[aid] > 0:
                self.state.clearance_remaining[aid] -= 1
            elif target_phase != self.state.phases[aid]:
                if self.state.phase_timers[aid] >= self.min_green_steps:
                    self.state.phases[aid] = target_phase
                    self.state.phase_timers[aid] = 0
                    self.state.clearance_remaining[aid] = self.clearance_steps
                else:
                    self.state.phase_timers[aid] += 1
            else:
                self.state.phase_timers[aid] += 1

        # 4. Compute discharges synchronously into downstream links or exits
        transfers: list[tuple[AgentID, str, int]] = []
        step_discharged_map: dict[AgentID, int] = {aid: 0 for aid in self.agent_ids}

        for aid in self.agent_ids:
            if self.state.clearance_remaining[aid] > 0:
                continue
            green_dirs = ("N", "S") if self.state.phases[aid] == 0 else ("E", "W")
            cap = max(1, self.discharge_rate // inc_divisors[aid])
            for d in green_dirs:
                avail = self.state.queues[aid][d]
                want = min(avail, cap)
                if want <= 0:
                    continue
                nxt = self.downstream[aid][d]
                if nxt is None:
                    self.state.queues[aid][d] -= want
                    self.state.total_exited += want
                    self.state.discharged_per_agent[aid] += want
                    step_discharged_map[aid] += want
                else:
                    # Check downstream free capacity
                    room = max(0, self.link_capacity - self.state.queues[nxt][d])
                    moved = min(want, room)
                    if moved < want:
                        self.state.spillback_events += 1
                    if moved > 0:
                        self.state.queues[aid][d] -= moved
                        transfers.append((nxt, d, moved))
                        self.state.discharged_per_agent[aid] += moved
                        step_discharged_map[aid] += moved

        for dst, d, moved in transfers:
            self.state.queues[dst][d] += moved

        # 5. Accumulate vehicle delay ticks for remaining queued vehicles
        step_queue_sum = 0
        reward_ind: dict[AgentID, float] = {}
        for aid in self.agent_ids:
            q_sum = sum(self.state.queues[aid].values())
            step_queue_sum += q_sum
            reward_ind[aid] = float(step_discharged_map[aid]) - 0.05 * float(q_sum)

        self.state.total_wait_ticks += step_queue_sum
        self.state.step_discharged = sum(step_discharged_map.values())
        self.state.step_queue_sum = step_queue_sum
        self.state.step_count += 1

        reward_team = float(self.state.step_discharged) - 0.05 * float(step_queue_sum)
        return reward_ind, reward_team
```

### BazaarScorer (`src/quorum_arena/envs/bazaar/scorer.py`)
```python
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
```

### Bazaar Ledger (`src/quorum_arena/envs/bazaar/ledger.py`)
```python
"""Deception-free atomic settlement ledger and limit order book for BazaarEnv."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from quorum_arena.core.scenario import Scenario, canonical_digest
from quorum_arena.core.types import AgentID, canonical_agent_ids
from quorum_arena.envs.bazaar.scenario import (
    MAX_BOOK_SLOTS,
    NUM_GOODS,
    PRICE_TIERS,
    evaluate_utility,
)


@dataclass(frozen=True)
class Order:
    """Single resting limit order on the engine order book."""

    order_id: int
    owner: AgentID
    side: str  # "SELL" or "BUY"
    good: int
    price: int
    step_created: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "owner": self.owner,
            "side": self.side,
            "good": self.good,
            "price": self.price,
            "step_created": self.step_created,
        }


@dataclass(frozen=True)
class SettledTrade:
    """Immutable engine-recorded trade settlement."""

    step: int
    buyer: AgentID
    seller: AgentID
    good: int
    price: int
    order_id: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "buyer": self.buyer,
            "seller": self.seller,
            "good": self.good,
            "price": self.price,
            "order_id": self.order_id,
        }


@dataclass
class SettlementLedger:
    """Authoritative ground-truth ledger tracking inventories, cash, orders, and trades.

    Agents cannot mutate this ledger directly or self-report trades; only validated
    order crossings/acceptances with verified inventory and cash settle atomically.
    """

    inventories: dict[AgentID, list[int]]
    cash: dict[AgentID, int]
    init_inventories: dict[AgentID, list[int]]
    init_cash: dict[AgentID, int]
    orders: list[Order] = field(default_factory=list)
    trades: list[SettledTrade] = field(default_factory=list)
    next_order_id: int = 1
    step_count: int = 0

    def digest(self) -> str:
        return canonical_digest(
            {
                "inventories": self.inventories,
                "cash": self.cash,
                "trades": [t.to_dict() for t in self.trades],
                "step_count": self.step_count,
            }
        )


class BazaarEngine:
    """Deterministic double-auction / bilateral-offer trading engine."""

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario
        self.agent_ids = canonical_agent_ids(scenario.num_agents)
        spec = scenario.spec
        self.marginal_values: dict[AgentID, list[list[int]]] = spec["marginal_values"]
        self.synergies: dict[AgentID, tuple[int, int, int] | None] = {
            aid: tuple(spec["synergies"][aid]) if spec["synergies"][aid] is not None else None
            for aid in self.agent_ids
        }
        init_inv = {aid: [int(x) for x in spec["endowments"][aid]] for aid in self.agent_ids}
        init_cash = {aid: int(spec["initial_cash"][aid]) for aid in self.agent_ids}
        self.ledger = SettlementLedger(
            inventories={aid: list(init_inv[aid]) for aid in self.agent_ids},
            cash={aid: init_cash[aid] for aid in self.agent_ids},
            init_inventories=init_inv,
            init_cash=init_cash,
        )

    def current_utility(self, agent_id: AgentID) -> float:
        return evaluate_utility(
            self.ledger.inventories[agent_id],
            self.ledger.cash[agent_id],
            self.marginal_values[agent_id],
            self.synergies[agent_id],
        )

    def _reserved_sell_units(self, agent_id: AgentID, good: int) -> int:
        return sum(
            1
            for o in self.ledger.orders
            if o.owner == agent_id and o.side == "SELL" and o.good == good
        )

    def _reserved_buy_cash(self, agent_id: AgentID) -> int:
        return sum(
            o.price for o in self.ledger.orders if o.owner == agent_id and o.side == "BUY"
        )

    def _available_units(self, agent_id: AgentID, good: int) -> int:
        return self.ledger.inventories[agent_id][good] - self._reserved_sell_units(agent_id, good)

    def _available_cash(self, agent_id: AgentID) -> int:
        return self.ledger.cash[agent_id] - self._reserved_buy_cash(agent_id)

    def _settle_trade(
        self,
        *,
        step: int,
        buyer: AgentID,
        seller: AgentID,
        good: int,
        price: int,
        order_id: int,
    ) -> bool:
        """Atomically execute transfer if both parties hold sufficient funds/goods."""
        if buyer == seller:
            return False
        if self.ledger.inventories[seller][good] < 1:
            return False
        if self.ledger.cash[buyer] < price:
            return False
        self.ledger.inventories[seller][good] -= 1
        self.ledger.inventories[buyer][good] += 1
        self.ledger.cash[seller] += price
        self.ledger.cash[buyer] -= price
        self.ledger.trades.append(
            SettledTrade(
                step=step,
                buyer=buyer,
                seller=seller,
                good=good,
                price=price,
                order_id=order_id,
            )
        )
        return True

    def step(
        self, actions: dict[AgentID, int], rng: np.random.Generator
    ) -> tuple[dict[AgentID, float], float]:
        """Resolve one synchronous trading round with unbiased tie-breaking."""
        step = self.ledger.step_count
        prev_u = {aid: self.current_utility(aid) for aid in self.agent_ids}

        # Deterministic random permutation of agent execution order to prevent index-0 bias
        order_indices = rng.permutation(len(self.agent_ids))
        exec_order = [self.agent_ids[int(i)] for i in order_indices]

        # Snapshot visible book slots at start of tick for ACCEPT_ORDER(slot)
        visible_snapshot = list(self.ledger.orders[:MAX_BOOK_SLOTS])

        for aid in exec_order:
            act = int(actions[aid])
            if act == 0:
                continue

            if 1 <= act <= NUM_GOODS * len(PRICE_TIERS):
                # POST_SELL(good, price_tier)
                idx = act - 1
                good = idx // len(PRICE_TIERS)
                price = PRICE_TIERS[idx % len(PRICE_TIERS)]
                self._handle_sell(aid, good, price, step)
            elif NUM_GOODS * len(PRICE_TIERS) + 1 <= act <= 2 * NUM_GOODS * len(PRICE_TIERS):
                # POST_BUY(good, price_tier)
                idx = act - (NUM_GOODS * len(PRICE_TIERS) + 1)
                good = idx // len(PRICE_TIERS)
                price = PRICE_TIERS[idx % len(PRICE_TIERS)]
                self._handle_buy(aid, good, price, step)
            elif 65 <= act < 65 + MAX_BOOK_SLOTS:
                # ACCEPT_ORDER(slot)
                slot = act - 65
                if slot < len(visible_snapshot):
                    target_order = visible_snapshot[slot]
                    if target_order in self.ledger.orders:
                        self._accept_existing_order(aid, target_order, step)
            elif act == 65 + MAX_BOOK_SLOTS:
                # CANCEL_OWN (oldest resting order by aid)
                for i, o in enumerate(self.ledger.orders):
                    if o.owner == aid:
                        self.ledger.orders.pop(i)
                        break

        self.ledger.step_count += 1
        r_ind: dict[AgentID, float] = {}
        r_team = 0.0
        for aid in self.agent_ids:
            delta = self.current_utility(aid) - prev_u[aid]
            r_ind[aid] = delta
            r_team += delta
        return r_ind, r_team

    def _handle_sell(self, seller: AgentID, good: int, ask_price: int, step: int) -> None:
        if self._available_units(seller, good) < 1:
            return
        # Check for best crossing BUY order (highest bid >= ask_price)
        matching = [
            o
            for o in self.ledger.orders
            if o.side == "BUY" and o.good == good and o.owner != seller and o.price >= ask_price
        ]
        if matching:
            matching.sort(key=lambda o: (-o.price, o.order_id))
            best_bid = matching[0]
            self.ledger.orders.remove(best_bid)
            self._settle_trade(
                step=step,
                buyer=best_bid.owner,
                seller=seller,
                good=good,
                price=best_bid.price,
                order_id=best_bid.order_id,
            )
            return

        if len(self.ledger.orders) < 64:
            self.ledger.orders.append(
                Order(
                    order_id=self.ledger.next_order_id,
                    owner=seller,
                    side="SELL",
                    good=good,
                    price=ask_price,
                    step_created=step,
                )
            )
            self.ledger.next_order_id += 1

    def _handle_buy(self, buyer: AgentID, good: int, bid_price: int, step: int) -> None:
        if self._available_cash(buyer) < bid_price:
            return
        # Check for best crossing SELL order (lowest ask <= bid_price)
        matching = [
            o
            for o in self.ledger.orders
            if o.side == "SELL" and o.good == good and o.owner != buyer and o.price <= bid_price
        ]
        if matching:
            matching.sort(key=lambda o: (o.price, o.order_id))
            best_ask = matching[0]
            self.ledger.orders.remove(best_ask)
            self._settle_trade(
                step=step,
                buyer=buyer,
                seller=best_ask.owner,
                good=good,
                price=best_ask.price,
                order_id=best_ask.order_id,
            )
            return

        if len(self.ledger.orders) < 64:
            self.ledger.orders.append(
                Order(
                    order_id=self.ledger.next_order_id,
                    owner=buyer,
                    side="BUY",
                    good=good,
                    price=bid_price,
                    step_created=step,
                )
            )
            self.ledger.next_order_id += 1

    def _accept_existing_order(self, taker: AgentID, order: Order, step: int) -> None:
        if order.owner == taker:
            return
        if order.side == "SELL":
            if self._available_cash(taker) < order.price:
                return
            self.ledger.orders.remove(order)
            self._settle_trade(
                step=step,
                buyer=taker,
                seller=order.owner,
                good=order.good,
                price=order.price,
                order_id=order.order_id,
            )
        else:
            if self._available_units(taker, order.good) < 1:
                return
            self.ledger.orders.remove(order)
            self._settle_trade(
                step=step,
                buyer=order.owner,
                seller=taker,
                good=order.good,
                price=order.price,
                order_id=order.order_id,
            )
```

### BeaconScorer (`src/quorum_arena/envs/beacon/scorer.py`)
```python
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
```

### Beacon Engine State (`src/quorum_arena/envs/beacon/engine.py`)
```python
"""Grid search, sensing, energy, and quorum-pickup engine for BeaconEnv."""

from __future__ import annotations

from dataclasses import dataclass, field

from quorum_arena.core.scenario import Scenario, canonical_digest
from quorum_arena.core.types import AgentID, canonical_agent_ids

ACTION_DELTAS: dict[int, tuple[int, int]] = {
    0: (0, 0),   # STAY
    1: (-1, 0),  # MOVE_N
    2: (1, 0),   # MOVE_S
    3: (0, 1),   # MOVE_E
    4: (0, -1),  # MOVE_W
}


@dataclass
class BeaconItem:
    """Internal state of a single beacon target."""

    beacon_id: int
    pos: tuple[int, int]
    required_agents: int
    value: float
    carrier: AgentID | None = None
    delivered: bool = False


@dataclass
class BeaconEngineState:
    """Authoritative internal engine state read by BeaconScorer."""

    agent_positions: dict[AgentID, tuple[int, int]]
    agent_energy: dict[AgentID, int]
    agent_carrying: dict[AgentID, int | None]
    beacons: list[BeaconItem]
    total_energy_used: int
    delivered_value: float
    delivered_count: int
    delivered_by_agent: dict[AgentID, float]
    step_count: int
    discovered_beacons: set[int] = field(default_factory=set)

    def digest(self) -> str:
        return canonical_digest(
            {
                "agent_positions": {k: list(v) for k, v in sorted(self.agent_positions.items())},
                "agent_energy": self.agent_energy,
                "agent_carrying": self.agent_carrying,
                "beacons": [
                    {
                        "id": b.beacon_id,
                        "pos": list(b.pos),
                        "carrier": b.carrier,
                        "delivered": b.delivered,
                    }
                    for b in self.beacons
                ],
                "total_energy_used": self.total_energy_used,
                "delivered_value": self.delivered_value,
                "step_count": self.step_count,
            }
        )


class BeaconEngine:
    """Deterministic grid exploration, quorum extraction, and delivery simulator."""

    def __init__(self, scenario: Scenario, sense_range_override: int | None = None) -> None:
        self.scenario = scenario
        self.agent_ids = canonical_agent_ids(scenario.num_agents)
        spec = scenario.spec
        self.grid_h = int(spec["grid_h"])
        self.grid_w = int(spec["grid_w"])
        self.depot: tuple[int, int] = (int(spec["depot"][0]), int(spec["depot"][1]))
        self.walls: set[tuple[int, int]] = {(int(w[0]), int(w[1])) for w in spec["walls"]}
        self.sense_range = (
            int(sense_range_override)
            if sense_range_override is not None
            else int(spec["sense_range"])
        )
        self.max_energy = int(spec["max_energy"])

        beacons = [
            BeaconItem(
                beacon_id=int(b["id"]),
                pos=(int(b["pos"][0]), int(b["pos"][1])),
                required_agents=int(b["required_agents"]),
                value=float(b["value"]),
            )
            for b in spec["beacons"]
        ]
        self.state = BeaconEngineState(
            agent_positions={
                aid: (int(spec["agent_spawns"][aid][0]), int(spec["agent_spawns"][aid][1]))
                for aid in self.agent_ids
            },
            agent_energy={aid: self.max_energy for aid in self.agent_ids},
            agent_carrying={aid: None for aid in self.agent_ids},
            beacons=beacons,
            total_energy_used=0,
            delivered_value=0.0,
            delivered_count=0,
            delivered_by_agent={aid: 0.0 for aid in self.agent_ids},
            step_count=0,
        )
        self._mark_visible_discoveries()

    def _mark_visible_discoveries(self) -> list[int]:
        newly_discovered: list[int] = []
        for b in self.state.beacons:
            if b.delivered or b.carrier is not None or b.beacon_id in self.state.discovered_beacons:
                continue
            for aid in self.agent_ids:
                ar, ac = self.state.agent_positions[aid]
                if max(abs(ar - b.pos[0]), abs(ac - b.pos[1])) <= self.sense_range:
                    self.state.discovered_beacons.add(b.beacon_id)
                    newly_discovered.append(b.beacon_id)
                    break
        return newly_discovered

    def step(self, actions: dict[AgentID, int]) -> tuple[dict[AgentID, float], float]:
        """Advance positions, energy, pickups, and deliveries by one step."""
        r_ind: dict[AgentID, float] = {aid: 0.0 for aid in self.agent_ids}
        r_team = 0.0

        # 1. Movement & energy consumption
        for aid in self.agent_ids:
            act = int(actions[aid])
            if act == 0 or self.state.agent_energy[aid] <= 0:
                continue

            self.state.agent_energy[aid] -= 1
            self.state.total_energy_used += 1
            r_ind[aid] -= 0.05
            r_team -= 0.05

            if act in ACTION_DELTAS:
                dr, dc = ACTION_DELTAS[act]
                r, c = self.state.agent_positions[aid]
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.grid_h and 0 <= nc < self.grid_w and (nr, nc) not in self.walls:
                    self.state.agent_positions[aid] = (nr, nc)
                    carried_id = self.state.agent_carrying[aid]
                    if carried_id is not None:
                        self.state.beacons[carried_id].pos = (nr, nc)

        # 2. Pickups (action == 5): light beacons require 1 agent; quorum beacons require >= req
        pickup_agents = [
            aid
            for aid in self.agent_ids
            if int(actions[aid]) == 5
            and self.state.agent_carrying[aid] is None
            and self.state.agent_energy[aid] >= 0
        ]
        for b in self.state.beacons:
            if b.delivered or b.carrier is not None:
                continue
            # Count all agents currently adjacent/co-located (dist <= 1) and attempting or supporting
            co_located = [
                aid
                for aid in self.agent_ids
                if max(
                    abs(self.state.agent_positions[aid][0] - b.pos[0]),
                    abs(self.state.agent_positions[aid][1] - b.pos[1]),
                )
                <= 1
            ]
            active_pickers = [aid for aid in pickup_agents if aid in co_located]
            if active_pickers and len(co_located) >= b.required_agents:
                carrier = active_pickers[0]
                b.carrier = carrier
                b.pos = self.state.agent_positions[carrier]
                self.state.agent_carrying[carrier] = b.beacon_id
                pickup_agents.remove(carrier)
                r_ind[carrier] += 2.0
                r_team += 2.0

        # 3. Drop-offs (action == 6) on depot cell
        for aid in self.agent_ids:
            if int(actions[aid]) == 6 and self.state.agent_carrying[aid] is not None:
                ar, ac = self.state.agent_positions[aid]
                if max(abs(ar - self.depot[0]), abs(ac - self.depot[1])) <= 1:
                    bid = self.state.agent_carrying[aid]
                    assert bid is not None
                    b = self.state.beacons[bid]
                    b.delivered = True
                    b.carrier = None
                    b.pos = self.depot
                    self.state.agent_carrying[aid] = None
                    self.state.delivered_value += b.value
                    self.state.delivered_count += 1
                    self.state.delivered_by_agent[aid] += b.value
                    r_ind[aid] += b.value
                    r_team += b.value

        # 4. Discovery reward & step time penalty
        newly = self._mark_visible_discoveries()
        if newly:
            r_team += 0.5 * float(len(newly))

        self.state.step_count += 1
        time_pen = float(self.scenario.spec["time_cost_per_step"])
        r_team -= time_pen
        for aid in self.agent_ids:
            r_ind[aid] -= time_pen / float(len(self.agent_ids))

        return r_ind, r_team

    def all_delivered(self) -> bool:
        return all(b.delivered for b in self.state.beacons)

    def all_out_of_energy(self) -> bool:
        return all(self.state.agent_energy[aid] <= 0 for aid in self.agent_ids)
```

