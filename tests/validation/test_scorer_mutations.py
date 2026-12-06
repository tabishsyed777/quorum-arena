"""Targeted tests killing logic mutants identified by mutmut on all Scorer modules."""

from __future__ import annotations

import math

import pytest

from quorum_arena.core import ScoreBreakdown, Scorer, verify_score_breakdown
from quorum_arena.envs.bazaar import (
    BazaarScenarioGenerator,
    BazaarScorer,
    SettledTrade,
    SettlementLedger,
)
from quorum_arena.envs.beacon import (
    BeaconEngineState,
    BeaconItem,
    BeaconScenarioGenerator,
    BeaconScorer,
)
from quorum_arena.envs.gridlock import GridLockScenarioGenerator, GridLockScorer
from quorum_arena.envs.gridlock.engine import TrafficEngineState


def test_core_verify_score_breakdown_kills_all_logic_mutants() -> None:
    assert isinstance(GridLockScorer(), Scorer)

    valid = ScoreBreakdown(
        agent_scores={"agent_00": 2.0, "agent_01": 1.0},
        team_score=3.0,
        baseline_score=1.0,
        improvement_over_baseline=2.0,
        components={"c": 1.0},
        state_digest="abc",
    )
    verify_score_breakdown(valid)

    # Non-finite checks for every field
    for field_name in ("team_score", "baseline_score", "improvement_over_baseline"):
        kwargs = {
            "agent_scores": {"agent_00": 1.0},
            "team_score": 1.0,
            "baseline_score": 0.0,
            "improvement_over_baseline": 1.0,
            "components": {},
            "state_digest": "abc",
        }
        kwargs[field_name] = math.nan
        with pytest.raises(ValueError):
            verify_score_breakdown(ScoreBreakdown(**kwargs))  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        verify_score_breakdown(
            ScoreBreakdown(
                agent_scores={"agent_00": math.inf},
                team_score=1.0,
                baseline_score=0.0,
                improvement_over_baseline=1.0,
                components={},
                state_digest="abc",
            )
        )
    with pytest.raises(ValueError):
        verify_score_breakdown(
            ScoreBreakdown(
                agent_scores={"agent_00": 1.0},
                team_score=1.0,
                baseline_score=0.0,
                improvement_over_baseline=1.0,
                components={"bad": math.nan},
                state_digest="abc",
            )
        )

    # Delta consistency & boundary checks (kills + vs -, > vs >=, missing digest)
    with pytest.raises(ValueError):
        verify_score_breakdown(
            ScoreBreakdown(
                agent_scores={"agent_00": 1.0},
                team_score=3.0,
                baseline_score=1.0,
                improvement_over_baseline=1.5,
                components={},
                state_digest="abc",
            )
        )
    with pytest.raises(ValueError):
        verify_score_breakdown(
            ScoreBreakdown(
                agent_scores={"agent_00": 1.0},
                team_score=3.0,
                baseline_score=1.0,
                improvement_over_baseline=-2.0,
                components={},
                state_digest="abc",
            )
        )
    # Exact boundary 1e-7 should NOT raise (> 1e-7, not >= 1e-7), while 1.5e-7 MUST raise
    verify_score_breakdown(
        ScoreBreakdown(
            agent_scores={"agent_00": 1.0},
            team_score=0.0,
            baseline_score=0.0,
            improvement_over_baseline=1e-7,
            components={},
            state_digest="abc",
        )
    )
    with pytest.raises(ValueError):
        verify_score_breakdown(
            ScoreBreakdown(
                agent_scores={"agent_00": 1.0},
                team_score=0.0,
                baseline_score=0.0,
                improvement_over_baseline=1.5e-7,
                components={},
                state_digest="abc",
            )
        )
    with pytest.raises(ValueError):
        verify_score_breakdown(
            ScoreBreakdown(
                agent_scores={"agent_00": 1.0},
                team_score=1.0,
                baseline_score=0.0,
                improvement_over_baseline=1.0,
                components={},
                state_digest="",
            )
        )


def test_gridlock_scorer_exact_components_and_edge_cases() -> None:
    gen = GridLockScenarioGenerator()
    scen = gen.generate(seed=3, difficulty=1, num_agents=2)
    scorer = GridLockScorer()

    # total_spawned == 1 kills max(1, ...) vs max(2, ...)
    state = TrafficEngineState(
        queues={"agent_00": {"N": 0, "S": 0, "E": 0, "W": 0}, "agent_01": {"N": 0, "S": 0, "E": 0, "W": 0}},
        phases={"agent_00": 0, "agent_01": 0},
        phase_timers={"agent_00": 0, "agent_01": 0},
        clearance_remaining={"agent_00": 0, "agent_01": 0},
        active_incidents={"agent_00": False, "agent_01": False},
        total_spawned=1,
        total_exited=1,
        total_wait_ticks=2,
        spillback_events=1,
        discharged_per_agent={"agent_00": 1, "agent_01": 0},
        step_count=scen.max_steps,
        fixed_baseline_cache={"raw_perf": 0.5, "total_wait_ticks": 1.0},
        donothing_baseline_cache={"raw_perf": 0.2, "total_wait_ticks": 4.0},
    )
    bd = scorer.score(state, scen)
    assert bd.agent_scores["agent_00"] == pytest.approx(1.0)
    assert bd.agent_scores["agent_01"] == pytest.approx(0.0)
    assert bd.components["throughput_rate"] == pytest.approx(1.0)
    assert bd.components["mean_delay"] == pytest.approx(2.0)
    assert bd.components["delay_reduction_vs_fixed"] == pytest.approx(-1.0)
    assert bd.components["fixed_time_score"] == pytest.approx(0.5)
    assert bd.components["donothing_score"] == pytest.approx(0.2)
    assert bd.components["improvement_over_donothing"] == pytest.approx(bd.team_score - 0.2)
    assert bd.components["spillback_events"] == pytest.approx(1.0)
    assert bd.components["total_spawned"] == pytest.approx(1.0)
    assert bd.components["total_exited"] == pytest.approx(1.0)
    assert bd.components["total_wait_ticks"] == pytest.approx(2.0)

    # Non-unit denominators kill * vs / mutants (33, 35, 41, 43)
    state_nonunit = TrafficEngineState(
        queues={"agent_00": {"N": 0, "S": 0, "E": 0, "W": 0}, "agent_01": {"N": 0, "S": 0, "E": 0, "W": 0}},
        phases={"agent_00": 0, "agent_01": 0},
        phase_timers={"agent_00": 0, "agent_01": 0},
        clearance_remaining={"agent_00": 0, "agent_01": 0},
        active_incidents={"agent_00": False, "agent_01": False},
        total_spawned=4,
        total_exited=2,
        total_wait_ticks=6,
        spillback_events=0,
        discharged_per_agent={"agent_00": 2, "agent_01": 0},
        step_count=scen.max_steps,
        fixed_baseline_cache={"raw_perf": 0.4, "total_wait_ticks": 4.0},
        donothing_baseline_cache={"raw_perf": 0.1, "total_wait_ticks": 8.0},
    )
    bd_nu = scorer.score(state_nonunit, scen)
    assert bd_nu.components["throughput_rate"] == pytest.approx(0.5)
    assert bd_nu.components["mean_delay"] == pytest.approx(1.5)
    assert bd_nu.components["delay_reduction_vs_fixed"] == pytest.approx(-0.5)
    assert bd_nu.agent_scores["agent_00"] == pytest.approx(0.5)


def test_bazaar_scorer_fairness_and_components_exact() -> None:
    gen = BazaarScenarioGenerator()
    scen = gen.generate(seed=4, difficulty=1, num_agents=2)
    scorer = BazaarScorer()
    init_inv = {aid: list(scen.spec["endowments"][aid]) for aid in ("agent_00", "agent_01")}
    init_cash = {aid: int(scen.spec["initial_cash"][aid]) for aid in ("agent_00", "agent_01")}

    # Zero trades -> jain_fairness == 1.0, trade_volume_cash == 0.0
    zero_ledger = SettlementLedger(
        inventories={k: list(v) for k, v in init_inv.items()},
        cash=dict(init_cash),
        init_inventories=init_inv,
        init_cash=init_cash,
    )
    bd0 = scorer.score(zero_ledger, scen)
    assert bd0.components["jain_fairness"] == pytest.approx(1.0)
    assert bd0.components["total_welfare"] == pytest.approx(0.0)
    assert bd0.components["min_surplus"] == pytest.approx(0.0)
    assert bd0.components["max_surplus"] == pytest.approx(0.0)
    assert bd0.baseline_score == pytest.approx(0.0)
    assert bd0.components["num_trades"] == pytest.approx(0.0)
    assert bd0.components["trade_volume_cash"] == pytest.approx(0.0)

    # Pure cash gift (+10 to agent_00, -10 to agent_01): pos = [10, 0] -> jain = 100 / (2 * 100) = 0.5
    cash_skew = dict(init_cash)
    cash_skew["agent_00"] += 10
    cash_skew["agent_01"] -= 10
    skew_ledger = SettlementLedger(
        inventories={k: list(v) for k, v in init_inv.items()},
        cash=cash_skew,
        init_inventories=init_inv,
        init_cash=init_cash,
        trades=[SettledTrade(step=1, buyer="agent_01", seller="agent_00", good=0, price=10, order_id=1)],
    )
    bd1 = scorer.score(skew_ledger, scen)
    assert bd1.components["jain_fairness"] == pytest.approx(0.5)
    assert bd1.components["min_surplus"] == pytest.approx(-10.0)
    assert bd1.components["max_surplus"] == pytest.approx(10.0)
    assert bd1.components["total_welfare"] == pytest.approx(0.0)
    assert bd1.components["trade_volume_cash"] == pytest.approx(10.0)

    # Difficulty 3 synergy bonus kills `syn = None` mutant (64)
    scen3 = gen.generate(seed=4, difficulty=3, num_agents=2)
    syn0 = scen3.spec["synergies"]["agent_00"]
    assert syn0 is not None
    g1, g2, bonus = int(syn0[0]), int(syn0[1]), int(syn0[2])
    init3 = {aid: list(scen3.spec["endowments"][aid]) for aid in ("agent_00", "agent_01")}
    cash3 = {aid: int(scen3.spec["initial_cash"][aid]) for aid in ("agent_00", "agent_01")}
    inv3_after = {aid: list(init3[aid]) for aid in init3}
    # Give agent_00 an extra pair of (g1, g2) and verify synergy delta is included
    inv3_after["agent_00"][g1] += 1
    inv3_after["agent_00"][g2] += 1
    syn_ledger = SettlementLedger(
        inventories=inv3_after,
        cash=cash3,
        init_inventories=init3,
        init_cash=cash3,
    )
    bd3 = scorer.score(syn_ledger, scen3)
    m0 = scen3.spec["marginal_values"]["agent_00"]
    expected_no_syn = float(m0[g1][init3["agent_00"][g1]] + m0[g2][init3["agent_00"][g2]])
    assert bd3.agent_scores["agent_00"] == pytest.approx(expected_no_syn + float(bonus))


def test_beacon_scorer_exact_energy_time_and_single_beacon() -> None:
    gen = BeaconScenarioGenerator()
    scen = gen.generate(seed=2, difficulty=1, num_agents=2)
    scorer = BeaconScorer()
    max_e = int(scen.spec["max_energy"])

    state = BeaconEngineState(
        agent_positions={"agent_00": (4, 4), "agent_01": (4, 4)},
        agent_energy={"agent_00": max_e - 10, "agent_01": max_e - 4},
        agent_carrying={"agent_00": None, "agent_01": None},
        beacons=[BeaconItem(beacon_id=0, pos=(4, 4), required_agents=1, value=10.0, delivered=True)],
        total_energy_used=14,
        delivered_value=10.0,
        delivered_count=1,
        delivered_by_agent={"agent_00": 10.0, "agent_01": 0.0},
        step_count=8,
    )
    bd = scorer.score(state, scen)
    expected_time = 0.25 * 8.0
    expected_energy = 0.05 * 14.0
    assert bd.team_score == pytest.approx(10.0 - expected_time - expected_energy)
    assert bd.agent_scores["agent_00"] == pytest.approx(10.0 - 0.05 * 10.0)
    assert bd.agent_scores["agent_01"] == pytest.approx(-0.05 * 4.0)
    assert bd.components["delivered_value"] == pytest.approx(10.0)
    assert bd.components["total_beacons"] == pytest.approx(1.0)
    assert bd.components["delivery_rate"] == pytest.approx(1.0)
    assert bd.components["elapsed_steps"] == pytest.approx(8.0)
    assert bd.components["time_cost"] == pytest.approx(expected_time)
    assert bd.baseline_score == pytest.approx(-0.25 * float(scen.max_steps))
    assert bd.components["total_energy_used"] == pytest.approx(14.0)
    assert bd.components["energy_cost"] == pytest.approx(expected_energy)

    # 2 beacons with 1 delivered kills / vs * mutant (107)
    state_half = BeaconEngineState(
        agent_positions={"agent_00": (4, 4), "agent_01": (4, 4)},
        agent_energy={"agent_00": max_e, "agent_01": max_e},
        agent_carrying={"agent_00": None, "agent_01": None},
        beacons=[
            BeaconItem(beacon_id=0, pos=(4, 4), required_agents=1, value=10.0, delivered=True),
            BeaconItem(beacon_id=1, pos=(2, 2), required_agents=1, value=10.0, delivered=False),
        ],
        total_energy_used=0,
        delivered_value=10.0,
        delivered_count=1,
        delivered_by_agent={"agent_00": 10.0, "agent_01": 0.0},
        step_count=4,
    )
    assert scorer.score(state_half, scen).components["delivery_rate"] == pytest.approx(0.5)
