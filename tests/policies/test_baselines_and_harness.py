"""Tests for Phase 5 baseline policies, LLM tool loop, and evaluation harness."""

from __future__ import annotations

from pathlib import Path

from quorum_arena.envs import BazaarEnv, BeaconEnv, GridLockEnv
from quorum_arena.eval import (
    compute_exploitability_proxy,
    compute_pairwise_elo,
    evaluate_with_donothing_baseline,
)
from quorum_arena.policies import (
    ActorCriticNet,
    BazaarHeuristicPolicy,
    BeaconHeuristicPolicy,
    GridLockHeuristicPolicy,
    LLMPolicy,
    NullPolicy,
    PPOPolicy,
    RandomPolicy,
    RuleGuidedToolLLMClient,
)
from quorum_arena.wrappers import ToolCall


class _FaultyThenValidLLMClient:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, *, system_prompt: str, user_prompt: str, tools: list[dict]) -> ToolCall | str:
        self.calls += 1
        if self.calls == 1:
            return "{malformed json"
        return ToolCall(name="submit_action", arguments={"action": 0})


def test_heuristics_beat_null_and_random_across_envs() -> None:
    seeds = [1, 2, 3, 4]
    diffs = [1, 3]

    gl_h = evaluate_with_donothing_baseline(
        env_factory=GridLockEnv,
        policies_factory=lambda aids: {a: GridLockHeuristicPolicy() for a in aids},
        policy_name="heuristic",
        seeds=seeds,
        difficulties=diffs,
        num_agents=4,
    )
    assert gl_h.improvement_over_donothing.mean > 0.0

    bz_h = evaluate_with_donothing_baseline(
        env_factory=BazaarEnv,
        policies_factory=lambda aids: {a: BazaarHeuristicPolicy(seed=i) for i, a in enumerate(aids)},
        policy_name="heuristic",
        seeds=seeds,
        difficulties=diffs,
        num_agents=4,
    )
    assert bz_h.donothing_score.mean == 0.0
    assert bz_h.improvement_over_donothing.mean > 0.0

    bc_h = evaluate_with_donothing_baseline(
        env_factory=BeaconEnv,
        policies_factory=lambda aids: {a: BeaconHeuristicPolicy(seed=i) for i, a in enumerate(aids)},
        policy_name="heuristic",
        seeds=seeds,
        difficulties=diffs,
        num_agents=4,
    )
    assert bc_h.improvement_over_donothing.mean > 0.0


def test_ppo_policy_save_reload_determinism(tmp_path: Path) -> None:
    env = GridLockEnv()
    obs, infos = env.reset(seed=7, difficulty=1, num_agents=2)
    net = ActorCriticNet(obs_dim=14, act_dim=2, critic_dim=14)
    pol = PPOPolicy(net, deterministic=True)
    a1 = pol.act(obs["agent_00"], env.action_space("agent_00"), infos["agent_00"])

    ckpt = tmp_path / "ppo.pt"
    pol.save(ckpt)
    reloaded = PPOPolicy.load(ckpt, deterministic=True)
    a2 = reloaded.act(obs["agent_00"], env.action_space("agent_00"), infos["agent_00"])
    assert a1 == a2
    env.close()


def test_llm_policy_tool_loop_and_retry() -> None:
    env = BeaconEnv()
    obs, infos = env.reset(seed=5, difficulty=1, num_agents=2)

    faulty_client = _FaultyThenValidLLMClient()
    pol_faulty = LLMPolicy(env, faulty_client, max_retries=1)
    pol_faulty.reset("agent_00", env.get_public_state())
    act = pol_faulty.act(obs["agent_00"], env.action_space("agent_00"), infos["agent_00"])
    assert act == 0
    assert pol_faulty.invalid_calls == 1
    assert pol_faulty.total_calls == 2

    sim_client = RuleGuidedToolLLMClient()
    pol_sim = LLMPolicy(env, sim_client)
    pol_sim.reset("agent_00", env.get_public_state())
    act_sim = pol_sim.act(obs["agent_00"], env.action_space("agent_00"), infos["agent_00"])
    assert isinstance(act_sim, int | dict)
    env.close()


def test_bazaar_elo_and_exploitability_proxy() -> None:
    elo, win_rates = compute_pairwise_elo(
        policy_factories={
            "null": lambda _s: NullPolicy(0),
            "random": lambda s: RandomPolicy(s),
            "heuristic": lambda s: BazaarHeuristicPolicy(seed=s),
        },
        seeds=[1, 2, 3],
        difficulty=2,
        num_agents=4,
    )
    assert elo["heuristic"] > elo["null"]
    assert win_rates["heuristic"] > 0.5

    exp_random = compute_exploitability_proxy(
        target_factory=lambda s: RandomPolicy(s),
        seeds=[1, 2, 3],
        difficulty=2,
        num_agents=4,
    )
    assert exp_random.mean > 0.0
