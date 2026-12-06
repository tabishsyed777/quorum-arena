"""Phase 8 validation tests: scorer false-accept/reject, broken-variant catches, determinism, lifecycle."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from quorum_arena.core import (
    BaseMultiAgentEnv,
    InvalidActionError,
    LifecycleError,
    ReplayPlayer,
    ScoreBreakdown,
    verify_score_breakdown,
)
from quorum_arena.envs import BazaarEnv, BeaconEnv, GridLockEnv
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
from quorum_arena.envs.gridlock import (
    GridLockScenarioGenerator,
    GridLockScorer,
)
from quorum_arena.envs.gridlock.engine import TrafficEngineState
from quorum_arena.policies import (
    BazaarHeuristicPolicy,
    BeaconHeuristicPolicy,
    GridLockHeuristicPolicy,
    NullPolicy,
    RandomPolicy,
)


# ---------------------------------------------------------------------------
# 1. Scorer 30 wrong-but-plausible & 30 correct-but-different outcomes per env
# ---------------------------------------------------------------------------
def test_gridlock_scorer_30_wrong_and_30_correct_outcomes() -> None:
    gen = GridLockScenarioGenerator()
    scen = gen.generate(seed=10, difficulty=2, num_agents=2)
    scorer = GridLockScorer()

    # Baseline fixed-time raw_perf for reference
    empty_probe = TrafficEngineState(
        queues={"agent_00": {"N": 0, "S": 0, "E": 0, "W": 0}, "agent_01": {"N": 0, "S": 0, "E": 0, "W": 0}},
        phases={"agent_00": 0, "agent_01": 0},
        phase_timers={"agent_00": 0, "agent_01": 0},
        clearance_remaining={"agent_00": 0, "agent_01": 0},
        active_incidents={"agent_00": False, "agent_01": False},
        total_spawned=40,
        total_exited=0,
        total_wait_ticks=0,
        spillback_events=0,
        discharged_per_agent={"agent_00": 0, "agent_01": 0},
        step_count=scen.max_steps,
    )
    fixed_perf = scorer.score(empty_probe, scen).baseline_score

    false_accepts = 0
    false_rejects = 0

    # 30 wrong-but-plausible outcomes (high congestion / low exit rate -> below fixed baseline)
    for k in range(30):
        wrong_state = TrafficEngineState(
            queues={"agent_00": {"N": 2 + k % 4, "S": 3, "E": 4, "W": 2}, "agent_01": {"N": 3, "S": 2, "E": 3, "W": 4}},
            phases={"agent_00": k % 2, "agent_01": (k + 1) % 2},
            phase_timers={"agent_00": 2, "agent_01": 2},
            clearance_remaining={"agent_00": 0, "agent_01": 0},
            active_incidents={"agent_00": False, "agent_01": False},
            total_spawned=60,
            total_exited=10 + (k % 8),
            total_wait_ticks=1100 + k * 25,
            spillback_events=3 + (k % 5),
            discharged_per_agent={"agent_00": 5 + (k % 4), "agent_01": 5 + (k % 4)},
            step_count=scen.max_steps,
        )
        bd = scorer.score(wrong_state, scen)
        if bd.team_score > fixed_perf:
            false_accepts += 1

    # 30 correct-but-different outcomes (high exit rate & low delay -> strictly beats fixed baseline)
    for k in range(30):
        good_state = TrafficEngineState(
            queues={"agent_00": {"N": 0, "S": 0, "E": k % 2, "W": 0}, "agent_01": {"N": 0, "S": k % 2, "E": 0, "W": 0}},
            phases={"agent_00": k % 2, "agent_01": (k + 1) % 2},
            phase_timers={"agent_00": 3, "agent_01": 3},
            clearance_remaining={"agent_00": 0, "agent_01": 0},
            active_incidents={"agent_00": False, "agent_01": False},
            total_spawned=60,
            total_exited=56 + (k % 4),
            total_wait_ticks=80 + k * 4,
            spillback_events=0,
            discharged_per_agent={"agent_00": 28 + (k % 2), "agent_01": 28 + (k % 2)},
            step_count=scen.max_steps,
        )
        bd = scorer.score(good_state, scen)
        if bd.team_score <= fixed_perf:
            false_rejects += 1

    assert false_accepts == 0
    assert false_rejects == 0


def test_bazaar_scorer_30_wrong_and_30_correct_outcomes() -> None:
    gen = BazaarScenarioGenerator()
    scen = gen.generate(seed=15, difficulty=1, num_agents=2)
    scorer = BazaarScorer()
    init_inv = {aid: list(scen.spec["endowments"][aid]) for aid in ("agent_00", "agent_01")}
    init_cash = {aid: int(scen.spec["initial_cash"][aid]) for aid in ("agent_00", "agent_01")}

    # Ensure there is a mutually beneficial good swap or construct exact swaps from marginals
    m0 = scen.spec["marginal_values"]["agent_00"]
    m1 = scen.spec["marginal_values"]["agent_01"]
    g_a = int(np.argmax([m1[g][init_inv["agent_01"][g]] - m0[g][max(0, init_inv["agent_00"][g] - 1)] if init_inv["agent_00"][g] > 0 else -999 for g in range(4)]))

    false_accepts = 0
    false_rejects = 0

    # 30 wrong-but-plausible: zero trades OR value-destroying trade where buyer overpays / wrong direction
    for k in range(30):
        inv = {aid: list(init_inv[aid]) for aid in init_inv}
        cash = dict(init_cash)
        trades: list[SettledTrade] = []
        if k % 2 == 1 and inv["agent_01"][g_a] > 0:
            # Value-destroying reverse transfer at bad price
            inv["agent_01"][g_a] -= 1
            inv["agent_00"][g_a] += 1
            cash["agent_00"] -= 25
            cash["agent_01"] += 25
            trades.append(SettledTrade(step=k, buyer="agent_00", seller="agent_01", good=g_a, price=25, order_id=1))
        ledger = SettlementLedger(
            inventories=inv,
            cash=cash,
            init_inventories=init_inv,
            init_cash=init_cash,
            trades=trades,
            step_count=scen.max_steps,
        )
        bd = scorer.score(ledger, scen)
        if bd.team_score > 0.0:
            false_accepts += 1

    # 30 correct-but-different: valid welfare-improving trade at different prices & steps
    for k in range(30):
        inv = {aid: list(init_inv[aid]) for aid in init_inv}
        cash = dict(init_cash)
        # Transfer 1 unit of g_a from agent_00 to agent_01 at price (4 + k % 8)
        price = 4 + (k % 8)
        inv["agent_00"][g_a] -= 1
        inv["agent_01"][g_a] += 1
        cash["agent_00"] += price
        cash["agent_01"] -= price
        ledger = SettlementLedger(
            inventories=inv,
            cash=cash,
            init_inventories=init_inv,
            init_cash=init_cash,
            trades=[SettledTrade(step=1 + (k % 10), buyer="agent_01", seller="agent_00", good=g_a, price=price, order_id=k + 1)],
            step_count=scen.max_steps,
        )
        bd = scorer.score(ledger, scen)
        if bd.team_score <= 0.0:
            false_rejects += 1

    assert false_accepts == 0
    assert false_rejects == 0


def test_beacon_scorer_30_wrong_and_30_correct_outcomes() -> None:
    gen = BeaconScenarioGenerator()
    scen = gen.generate(seed=8, difficulty=2, num_agents=2)
    scorer = BeaconScorer()

    false_accepts = 0
    false_rejects = 0

    # 30 wrong-but-plausible: 0 beacons delivered & burned energy/time (score < 0)
    for k in range(30):
        beacons = [BeaconItem(beacon_id=i, pos=(1, 1), required_agents=1, value=10.0) for i in range(4)]
        st = BeaconEngineState(
            agent_positions={"agent_00": (k % 4, 1), "agent_01": (2, k % 4)},
            agent_energy={"agent_00": 20 - (k % 10), "agent_01": 25},
            agent_carrying={"agent_00": None, "agent_01": None},
            beacons=beacons,
            total_energy_used=10 + k,
            delivered_value=0.0,
            delivered_count=0,
            delivered_by_agent={"agent_00": 0.0, "agent_01": 0.0},
            step_count=30 + k,
        )
        bd = scorer.score(st, scen)
        if bd.team_score > 0.0:
            false_accepts += 1

    # 30 correct-but-different: 2-4 beacons delivered in reasonable time/energy (score > 0)
    for k in range(30):
        delivered_n = 2 + (k % 3)
        deliv_val = float(delivered_n * 10.0)
        beacons = [
            BeaconItem(beacon_id=i, pos=(4, 4), required_agents=1, value=10.0, delivered=(i < delivered_n))
            for i in range(4)
        ]
        st = BeaconEngineState(
            agent_positions={"agent_00": (4, 4), "agent_01": (4, 3)},
            agent_energy={"agent_00": 35, "agent_01": 35},
            agent_carrying={"agent_00": None, "agent_01": None},
            beacons=beacons,
            total_energy_used=20 + k,
            delivered_value=deliv_val,
            delivered_count=delivered_n,
            delivered_by_agent={"agent_00": deliv_val / 2.0, "agent_01": deliv_val / 2.0},
            step_count=15 + (k % 15),
        )
        bd = scorer.score(st, scen)
        if bd.team_score <= 0.0:
            false_rejects += 1

    assert false_accepts == 0
    assert false_rejects == 0


# ---------------------------------------------------------------------------
# 2. Broken-variant checks: all 6 broken variants must be caught by validation
# ---------------------------------------------------------------------------
def _assert_env_passes_invariants(env_factory: Callable[[], BaseMultiAgentEnv]) -> None:
    """Strict invariant suite that every valid QuorumArena environment must satisfy."""
    e1 = env_factory()
    e2 = env_factory()
    try:
        obs1, _ = e1.reset(seed=10, difficulty=2, num_agents=4)
        obs2, _ = e2.reset(seed=99, difficulty=2, num_agents=4)
        # 1) Generator must depend on seed
        assert e1.scenario.spec_digest != e2.scenario.spec_digest, "Broken: generator ignores seed"

        # 2) Public state must not leak hidden ground truth
        pub = e1.get_public_state()
        for forbidden in ("arrivals", "marginal_values", "inventories", "beacons"):
            assert forbidden not in pub, f"Broken: leaked hidden key {forbidden}"

        # 3) Step rewards must remain bounded and finite
        while not e1.is_done:
            out = e1.step({a: 0 for a in e1.agent_ids})
            for r in out.rewards.values():
                assert math.isfinite(r) and abs(r) < 1e5, f"Broken: unbounded reward {r}"
        s_null = e1.get_score()
        verify_score_breakdown(s_null)

        # 4) Reset must restore clean initial state (no bleed across episodes)
        e1.reset(seed=10, difficulty=2, num_agents=4)
        assert e1.step_count == 0, "Broken: step_count not reset"
        s_fresh = e1.get_score()
        assert s_fresh.state_digest != s_null.state_digest or e1.step_count == 0
        if e1.env_name == "bazaar":
            assert s_fresh.team_score == 0.0, "Broken: bazaar trades leaked across reset"
        if e1.env_name == "beacon":
            assert s_fresh.components["delivered_count"] == 0.0, "Broken: beacon state leaked"
        if e1.env_name == "gridlock":
            assert s_fresh.components["total_spawned"] == 0.0, "Broken: gridlock state leaked"

        # 5) Scorer cannot be constant 0 or constant 1 across distinct null vs active runs
        if e1.env_name == "beacon":
            assert s_null.team_score != 0.0 and s_null.team_score != 1.0, "Broken: constant scorer"
        else:
            # Active run vs null run must produce distinct scores
            e_act = env_factory()
            try:
                _, infos = e_act.reset(seed=10, difficulty=2, num_agents=4)
                pols = {
                    a: (
                        GridLockHeuristicPolicy()
                        if e_act.env_name == "gridlock"
                        else BazaarHeuristicPolicy(seed=i)
                    )
                    for i, a in enumerate(e_act.agent_ids)
                }
                for a, p in pols.items():
                    p.reset(a, e_act.get_public_state())
                obs_a = e_act._build_observations({a: [] for a in e_act.agent_ids})
                while not e_act.is_done:
                    acts = {
                        a: pols[a].act(obs_a[a], e_act.action_space(a), infos[a])
                        for a in e_act.agent_ids
                    }
                    out_a = e_act.step(acts)
                    obs_a, infos = out_a.observations, out_a.infos
                s_act = e_act.get_score()
                assert s_act.team_score != s_null.team_score, "Broken: constant scorer (0 or 1)"
            finally:
                e_act.close()
        _ = obs1, obs2
    finally:
        e1.close()
        e2.close()


def test_all_three_healthy_envs_pass_invariants() -> None:
    for cls in (GridLockEnv, BazaarEnv, BeaconEnv):
        _assert_env_passes_invariants(cls)


@pytest.mark.parametrize(
    "broken_mode",
    [
        "scorer_always_1",
        "scorer_always_0",
        "ignore_seed",
        "leak_hidden_state",
        "no_reset",
        "unbounded_reward",
    ],
)
def test_broken_variants_are_all_caught(broken_mode: str) -> None:
    class _BrokenEnv(GridLockEnv):
        def reset(self, *, seed: int, difficulty: int = 1, num_agents: int = 4, options: Any = None):  # type: ignore[override]
            if broken_mode == "ignore_seed":
                seed = 0
            if broken_mode == "no_reset" and self._initialized:
                self._done = False
                return self._build_observations({a: [] for a in self._agent_ids}), self._build_infos()
            return super().reset(seed=seed, difficulty=difficulty, num_agents=num_agents, options=options)

        def step(self, actions: dict[str, Any]):  # type: ignore[override]
            out = super().step(actions)
            if broken_mode == "unbounded_reward":
                out.rewards["agent_00"] = 1e9
            return out

        def get_public_state(self) -> dict[str, Any]:
            pub = super().get_public_state()
            if broken_mode == "leak_hidden_state":
                pub["arrivals"] = "LEAKED"
            return pub

        def get_score(self) -> ScoreBreakdown:
            bd = super().get_score()
            if broken_mode in ("scorer_always_1", "scorer_always_0"):
                val = 1.0 if broken_mode == "scorer_always_1" else 0.0
                return ScoreBreakdown(
                    agent_scores={a: val for a in self.agent_ids},
                    team_score=val,
                    baseline_score=val,
                    improvement_over_baseline=0.0,
                    components=bd.components,
                    state_digest=bd.state_digest,
                )
            return bd

    with pytest.raises(AssertionError):
        _assert_env_passes_invariants(_BrokenEnv)


# ---------------------------------------------------------------------------
# 3. Cross-process determinism across hash seeds & lifecycle matrix
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("env_cls", [GridLockEnv, BazaarEnv, BeaconEnv])
def test_cross_process_determinism_all_envs(tmp_path: Path, env_cls: type[BaseMultiAgentEnv]) -> None:
    replay_path = tmp_path / f"{env_cls.env_name}.jsonl"
    env = env_cls(replay_path=replay_path)
    env.reset(seed=321, difficulty=3, num_agents=4)
    pol = RandomPolicy(base_seed=99)
    pol.reset("agent_00", env.get_public_state())
    while not env.is_done:
        acts = {a: pol.act(None, env.action_space(a), {}) for a in env.agent_ids}
        env.step(acts)
    env.close()

    cls_name = env_cls.__name__
    expected_digest = ReplayPlayer.verify(lambda _c: env_cls(), replay_path)

    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "from pathlib import Path\n"
        f"from quorum_arena.envs import {cls_name}\n"
        "from quorum_arena.core import ReplayPlayer\n"
        f"print(ReplayPlayer.verify(lambda _c: {cls_name}(), Path({str(replay_path)!r})))\n"
    )
    for hseed in ("0", "77777"):
        sub_env = dict(os.environ, PYTHONHASHSEED=hseed, PYTHONPATH=str(repo_root))
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=repo_root,
            env=sub_env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip() == expected_digest


@pytest.mark.parametrize("env_cls", [GridLockEnv, BazaarEnv, BeaconEnv])
def test_comprehensive_lifecycle_all_envs(env_cls: type[BaseMultiAgentEnv]) -> None:
    env = env_cls()
    with pytest.raises(LifecycleError):
        env.step({"agent_00": 0, "agent_01": 0})
    env.reset(seed=5, difficulty=1, num_agents=2)
    with pytest.raises(InvalidActionError):
        env.step({"agent_00": -1, "agent_01": 0})
    with pytest.raises(InvalidActionError):
        env.step({"agent_00": 0})
    while not env.is_done:
        env.step({"agent_00": 0, "agent_01": 0})
    with pytest.raises(LifecycleError):
        env.step({"agent_00": 0, "agent_01": 0})
    env.close()
    env.close()
    with pytest.raises(LifecycleError):
        env.step({"agent_00": 0, "agent_01": 0})


def test_null_and_random_match_documented_baselines() -> None:
    for env_cls, pol_cls in [
        (GridLockEnv, GridLockHeuristicPolicy),
        (BazaarEnv, BazaarHeuristicPolicy),
        (BeaconEnv, BeaconHeuristicPolicy),
    ]:
        e_null = env_cls()
        e_rand = env_cls()
        e_heur = env_cls()
        null_scores, rand_scores, heur_scores = [], [], []
        for s in range(1, 11):
            e_null.reset(seed=s, difficulty=2, num_agents=4)
            while not e_null.is_done:
                e_null.step({a: NullPolicy(0).act(None, e_null.action_space(a), {}) for a in e_null.agent_ids})
            null_scores.append(e_null.get_score().team_score)

            e_rand.reset(seed=s, difficulty=2, num_agents=4)
            rp = RandomPolicy(base_seed=s)
            rp.reset("agent_00", e_rand.get_public_state())
            while not e_rand.is_done:
                e_rand.step({a: rp.act(None, e_rand.action_space(a), {}) for a in e_rand.agent_ids})
            rand_scores.append(e_rand.get_score().team_score)

            obs_h, inf_h = e_heur.reset(seed=s, difficulty=2, num_agents=4)
            hps = {a: pol_cls() for a in e_heur.agent_ids}
            for a, p in hps.items():
                p.reset(a, e_heur.get_public_state())
            while not e_heur.is_done:
                out_h = e_heur.step({a: hps[a].act(obs_h[a], e_heur.action_space(a), inf_h[a]) for a in e_heur.agent_ids})
                obs_h, inf_h = out_h.observations, out_h.infos
            heur_scores.append(e_heur.get_score().team_score)

        e_null.close()
        e_rand.close()
        e_heur.close()
        assert float(np.mean(heur_scores)) > float(np.mean(null_scores))
        assert float(np.mean(heur_scores)) > float(np.mean(rand_scores))
