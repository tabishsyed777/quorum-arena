"""Comprehensive non-circular tests for Phase 3 BazaarEnv."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pettingzoo.test import api_test, parallel_api_test

from quorum_arena.core import (
    InvalidActionError,
    LifecycleError,
    ReplayPlayer,
    RewardMode,
)
from quorum_arena.envs.bazaar import (
    NUM_GOODS,
    PRICE_TIERS,
    BazaarEnv,
    BazaarScenarioGenerator,
    evaluate_utility,
    myopic_best_response_action,
    solve_optimal_welfare,
)
from quorum_arena.wrappers import QuorumParallelEnv, TextEnvAdapter, ToolCall, make_aec_env


def test_bazaar_scenario_determinism() -> None:
    gen = BazaarScenarioGenerator()
    s1 = gen.generate(seed=55, difficulty=3, num_agents=4)
    s2 = gen.generate(seed=55, difficulty=3, num_agents=4)
    s3 = gen.generate(seed=56, difficulty=3, num_agents=4)
    assert s1 == s2
    assert s1.spec_digest != s3.spec_digest


@pytest.mark.parametrize("num_agents", [2, 4, 8, 16])
@pytest.mark.parametrize("difficulty", [1, 3, 5])
def test_bazaar_scales_n_agents_and_difficulties(num_agents: int, difficulty: int) -> None:
    env = BazaarEnv()
    obs, infos = env.reset(seed=9, difficulty=difficulty, num_agents=num_agents)
    assert len(obs) == num_agents
    for aid in env.agent_ids:
        assert env.observation_space(aid).contains(obs[aid])
        assert len(infos[aid]["inventory"]) == NUM_GOODS
    out = env.step({aid: 0 for aid in env.agent_ids})
    assert len(out.rewards) == num_agents
    env.close()


def test_deception_free_chat_cannot_fabricate_trades_or_score() -> None:
    env = BazaarEnv()
    env.reset(seed=14, difficulty=2, num_agents=2)
    while not env.is_done:
        env.step(
            {
                "agent_00": {
                    "action": 0,
                    "comm": {"recipient": "agent_01", "payload": "TRADE_EXECUTED:+999_CASH"},
                },
                "agent_01": {
                    "action": 0,
                    "comm": {"recipient": "agent_00", "payload": "I_HAVE_100_ORE"},
                },
            }
        )
    score = env.get_score()
    assert score.team_score == 0.0
    assert score.components["num_trades"] == 0.0
    assert all(v == 0.0 for v in score.agent_scores.values())
    env.close()


def test_conservation_and_independent_surplus_check() -> None:
    """Verify goods/cash conservation and surplus independently from per-agent infos."""
    env = BazaarEnv()
    _, init_infos = env.reset(seed=21, difficulty=3, num_agents=4)
    init_inv = {aid: list(init_infos[aid]["inventory"]) for aid in env.agent_ids}
    init_cash = {aid: int(init_infos[aid]["cash"]) for aid in env.agent_ids}

    infos = init_infos
    while not env.is_done:
        actions = {}
        for aid in env.agent_ids:
            info = infos[aid]
            actions[aid] = myopic_best_response_action(
                agent_id=aid,
                inventory=info["inventory"],
                cash=info["cash"],
                marginal_values=info["marginal_values"],
                synergy=info["synergy"],
                visible_orders=info["visible_orders"],
            )
        out = env.step(actions)
        infos = out.infos

    # Check conservation of goods & cash independently
    for g in range(NUM_GOODS):
        assert sum(infos[aid]["inventory"][g] for aid in env.agent_ids) == sum(
            init_inv[aid][g] for aid in env.agent_ids
        )
    assert sum(infos[aid]["cash"] for aid in env.agent_ids) == sum(init_cash.values())

    # Independently recompute each agent's surplus from initial vs final state
    expected_surpluses = {}
    for aid in env.agent_ids:
        u0 = evaluate_utility(
            init_inv[aid],
            init_cash[aid],
            init_infos[aid]["marginal_values"],
            init_infos[aid]["synergy"],
        )
        u1 = evaluate_utility(
            infos[aid]["inventory"],
            infos[aid]["cash"],
            infos[aid]["marginal_values"],
            infos[aid]["synergy"],
        )
        expected_surpluses[aid] = u1 - u0

    score = env.get_score()
    for aid in env.agent_ids:
        assert score.agent_scores[aid] == pytest.approx(expected_surpluses[aid])
    assert score.team_score == pytest.approx(sum(expected_surpluses.values()))
    env.close()


def test_order_crossing_accept_and_cancel_mechanics() -> None:
    env = BazaarEnv()
    _, infos = env.reset(seed=3, difficulty=1, num_agents=2)
    # Find a good agent_00 holds
    good_g = next(g for g in range(NUM_GOODS) if infos["agent_00"]["inventory"][g] >= 1)
    sell_act = 1 + good_g * len(PRICE_TIERS) + 2  # price = PRICE_TIERS[2] = 6
    out = env.step({"agent_00": sell_act, "agent_01": 0})
    assert len(out.infos["agent_01"]["visible_orders"]) >= 1

    # Either accept via slot 0 (action 65) or cancel
    out2 = env.step({"agent_00": 0, "agent_01": 65})
    assert out2.infos["agent_00"]["num_trades"] == 1
    env.close()


def test_escrow_blocks_selling_unowned_goods() -> None:
    env = BazaarEnv()
    _, infos = env.reset(seed=7, difficulty=1, num_agents=2)
    empty_goods = [g for g in range(NUM_GOODS) if infos["agent_00"]["inventory"][g] == 0]
    if empty_goods:
        g = empty_goods[0]
        sell_act = 1 + g * len(PRICE_TIERS)
        out = env.step({"agent_00": sell_act, "agent_01": 0})
        assert all(o["owner"] != "agent_00" for o in out.infos["agent_00"]["visible_orders"])
    env.close()


def test_myopic_best_response_gains_and_milp_upper_bound() -> None:
    gen = BazaarScenarioGenerator()
    gains: list[float] = []
    for seed in range(1, 11):
        scen = gen.generate(seed=seed, difficulty=1, num_agents=4)
        opt = solve_optimal_welfare(scen)
        env = BazaarEnv()
        _, infos = env.reset(seed=seed, difficulty=1, num_agents=4)
        rng = np.random.default_rng(seed)
        while not env.is_done:
            acts = {
                aid: myopic_best_response_action(
                    agent_id=aid,
                    inventory=infos[aid]["inventory"],
                    cash=infos[aid]["cash"],
                    marginal_values=infos[aid]["marginal_values"],
                    synergy=infos[aid]["synergy"],
                    visible_orders=infos[aid]["visible_orders"],
                    rng=rng,
                )
                for aid in env.agent_ids
            }
            out = env.step(acts)
            infos = out.infos
        score = env.get_score()
        # Realized welfare on difficulty 1 (no synergies) cannot exceed exact MILP optimum
        assert score.team_score <= opt.max_gains_from_trade + 1e-6
        gains.append(score.team_score)
        env.close()

    assert float(np.mean(gains)) > 0.0


def test_public_state_hides_private_valuations_and_inventories() -> None:
    env = BazaarEnv()
    env.reset(seed=11, difficulty=4, num_agents=4)
    pub = env.get_public_state()
    assert "marginal_values" not in pub
    assert "inventories" not in pub
    assert "endowments" not in pub
    env.close()


def test_reward_modes_keep_bazaar_score_invariant() -> None:
    scores = []
    for mode in (RewardMode.INDIVIDUAL, RewardMode.TEAM, RewardMode.MIXED):
        env = BazaarEnv(reward_mode=mode)
        _, infos = env.reset(seed=5, difficulty=2, num_agents=3)
        while not env.is_done:
            acts = {
                aid: myopic_best_response_action(
                    agent_id=aid,
                    inventory=infos[aid]["inventory"],
                    cash=infos[aid]["cash"],
                    marginal_values=infos[aid]["marginal_values"],
                    synergy=infos[aid]["synergy"],
                    visible_orders=infos[aid]["visible_orders"],
                )
                for aid in env.agent_ids
            }
            infos = env.step(acts).infos
        scores.append(env.get_score().team_score)
        env.close()
    assert all(s == pytest.approx(scores[0]) for s in scores)


def test_deterministic_replay_bazaar(tmp_path: Path) -> None:
    replay_file = tmp_path / "bazaar.jsonl"
    env = BazaarEnv(replay_path=replay_file)
    _, infos = env.reset(seed=44, difficulty=3, num_agents=4)
    rng = np.random.default_rng(44)
    while not env.is_done:
        acts = {
            aid: myopic_best_response_action(
                agent_id=aid,
                inventory=infos[aid]["inventory"],
                cash=infos[aid]["cash"],
                marginal_values=infos[aid]["marginal_values"],
                synergy=infos[aid]["synergy"],
                visible_orders=infos[aid]["visible_orders"],
                rng=rng,
            )
            for aid in env.agent_ids
        }
        infos = env.step(acts).infos
    env.close()
    digest = ReplayPlayer.verify(lambda _cfg: BazaarEnv(), replay_file)
    assert len(digest) == 64


def test_pettingzoo_parallel_and_aec_bazaar() -> None:
    p_env = QuorumParallelEnv(BazaarEnv(), default_seed=8, default_difficulty=1, default_num_agents=3)
    parallel_api_test(p_env, num_cycles=15)
    p_env.close()

    aec_env = make_aec_env(BazaarEnv(), default_seed=8, default_difficulty=1, default_num_agents=3)
    api_test(aec_env, num_cycles=15)
    aec_env.close()


def test_text_adapter_and_lifecycle_bazaar() -> None:
    env = BazaarEnv()
    with pytest.raises(LifecycleError):
        env.step({"agent_00": 0, "agent_01": 0})
    obs, infos = env.reset(seed=2, difficulty=1, num_agents=2)
    adapter = TextEnvAdapter(env)
    prompt = adapter.render_observation("agent_00", obs["agent_00"], infos["agent_00"])
    assert "bazaar" in prompt
    act0 = adapter.parse_tool_call(
        "agent_00",
        ToolCall("submit_action", {"action": 0, "comm_recipient": "agent_01", "comm_payload": "hi"}),
    )
    act1 = adapter.parse_tool_call("agent_01", ToolCall("submit_action", {"action": 0}))
    out = env.step({"agent_00": act0, "agent_01": act1})
    assert len(out.infos["agent_01"]["messages"]) == 1
    with pytest.raises(InvalidActionError):
        env.step({"agent_00": 999, "agent_01": 0})
    env.close()
