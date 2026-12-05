"""Population-based self-play trainer for competitive/mixed-motive BazaarEnv."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from quorum_arena.core.evaluator import Evaluator
from quorum_arena.core.types import AgentID, RewardMode
from quorum_arena.envs.bazaar import BazaarEnv
from quorum_arena.policies.ppo_networks import ActorCriticNet, PPOPolicy
from quorum_arena.training.checkpoint import (
    MetricLogger,
    load_checkpoint,
    save_checkpoint,
    select_device,
)
from quorum_arena.training.ppo_trainer import TrainResult, curriculum_difficulty


@dataclass
class SelfPlayConfig:
    """Hyperparameters for BazaarEnv population-based self-play."""

    num_agents: int = 4
    population_size: int = 3
    seed: int = 0
    total_generations: int = 18
    episodes_per_gen: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 5e-4
    ent_coef: float = 0.03
    vf_coef: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 64
    hidden_dim: int = 128
    curriculum: bool = True
    fixed_difficulty: int = 3
    device: str = "auto"
    use_wandb: bool = False


def train_bazaar_selfplay(
    cfg: SelfPlayConfig,
    *,
    out_dir: Path,
    eval_seeds: Sequence[int] = (500, 501, 502, 503, 504),
    eval_difficulties: Sequence[int] = (1, 2, 3, 4, 5),
) -> TrainResult:
    """Train a population of PPO traders via self-play + snapshot opponent pool."""
    out_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(cfg.device)
    torch.manual_seed(cfg.seed)
    np_rng = np.random.default_rng(cfg.seed)

    probe = BazaarEnv(reward_mode=RewardMode.INDIVIDUAL)
    obs0, _ = probe.reset(seed=cfg.seed, difficulty=1, num_agents=cfg.num_agents)
    obs_dim = int(np.asarray(obs0["agent_00"]).size)
    act_dim = int(probe.action_space("agent_00").n)  # type: ignore[attr-defined]
    probe.close()

    population: list[ActorCriticNet] = [
        ActorCriticNet(obs_dim=obs_dim, act_dim=act_dim, critic_dim=obs_dim, hidden_dim=cfg.hidden_dim).to(device)
        for _ in range(cfg.population_size)
    ]
    optimizers = [torch.optim.Adam(n.parameters(), lr=cfg.lr, eps=1e-5) for n in population]
    # Historical opponent pool stores frozen state_dict snapshots
    snapshot_pool: list[dict[str, torch.Tensor]] = [
        {k: v.clone() for k, v in population[0].state_dict().items()}
    ]

    before_ckpt = save_checkpoint(
        population[0],
        out_dir / f"bazaar_selfplay_seed{cfg.seed}_before.pt",
        metadata={"stage": "before", **asdict(cfg)},
    )
    evaluator = Evaluator()
    before_pol, _ = load_checkpoint(before_ckpt, deterministic=True, device=device)
    before_rep = evaluator.evaluate(
        env_factory=lambda _rp: BazaarEnv(reward_mode=RewardMode.INDIVIDUAL),
        policies_factory=lambda aids: {a: before_pol for a in aids},
        seeds=eval_seeds,
        difficulties=eval_difficulties,
        num_agents=cfg.num_agents,
    )

    logger = MetricLogger(
        out_dir / f"bazaar_selfplay_seed{cfg.seed}_curve.jsonl",
        run_name=f"bazaar_selfplay_s{cfg.seed}",
        config=asdict(cfg),
        use_wandb=cfg.use_wandb,
    )
    history: list[dict[str, float]] = []
    pop_fitness: list[float] = [0.0 for _ in range(cfg.population_size)]

    try:
        for gen in range(cfg.total_generations):
            diff = curriculum_difficulty(
                gen, cfg.total_generations, enabled=cfg.curriculum, fixed=cfg.fixed_difficulty
            )
            gen_scores: list[float] = []

            for p_idx, net in enumerate(population):
                all_obs: list[np.ndarray[Any, np.dtype[np.float32]]] = []
                all_acts: list[int] = []
                all_logp: list[float] = []
                all_adv: list[float] = []
                all_ret: list[float] = []
                learner_surplus: list[float] = []

                # Build frozen opponent network from population or history
                opp_net = ActorCriticNet(
                    obs_dim=obs_dim, act_dim=act_dim, critic_dim=obs_dim, hidden_dim=cfg.hidden_dim
                ).to(device)
                opp_state = snapshot_pool[int(np_rng.integers(0, len(snapshot_pool)))]
                opp_net.load_state_dict(opp_state)
                opp_net.eval()
                net.eval()

                for ep_i in range(cfg.episodes_per_gen):
                    ep_seed = cfg.seed * 10000 + gen * 100 + p_idx * 10 + ep_i
                    env = BazaarEnv(reward_mode=RewardMode.INDIVIDUAL)
                    try:
                        obs, _ = env.reset(
                            seed=ep_seed, difficulty=diff, num_agents=cfg.num_agents
                        )
                        aids = env.agent_ids
                        learner_aid: AgentID = aids[ep_i % len(aids)]
                        opp_pol = PPOPolicy(opp_net, deterministic=False, device=device)

                        t_obs: list[np.ndarray[Any, np.dtype[np.float32]]] = []
                        t_acts: list[int] = []
                        t_logp: list[float] = []
                        t_vals: list[float] = []
                        t_rews: list[float] = []
                        t_dones: list[bool] = []

                        while not env.is_done:
                            obs_t = torch.from_numpy(
                                np.asarray(obs[learner_aid], dtype=np.float32).reshape(1, -1)
                            ).to(device)
                            with torch.no_grad():
                                act_t, logp_t, _, val_t = net.get_action_and_value(obs_t)

                            actions: dict[AgentID, int] = {}
                            for aid in aids:
                                if aid == learner_aid:
                                    actions[aid] = int(act_t.item())
                                else:
                                    actions[aid] = opp_pol.act(
                                        obs[aid], env.action_space(aid), {}
                                    )
                            out = env.step(actions)
                            t_obs.append(np.asarray(obs[learner_aid], dtype=np.float32))
                            t_acts.append(int(act_t.item()))
                            t_logp.append(float(logp_t.item()))
                            t_vals.append(float(val_t.item()))
                            t_rews.append(float(out.rewards[learner_aid]))
                            t_dones.append(
                                bool(out.terminations[learner_aid] or out.truncations[learner_aid])
                            )
                            obs = out.observations

                        sc = env.get_score()
                        gen_scores.append(sc.team_score)
                        learner_surplus.append(sc.agent_scores[learner_aid])

                        # GAE for learner seat
                        t_len = len(t_rews)
                        adv = np.zeros(t_len, dtype=np.float32)
                        gae = 0.0
                        next_v = 0.0
                        for t in reversed(range(t_len)):
                            mask = 0.0 if t_dones[t] else 1.0
                            delta = t_rews[t] + cfg.gamma * next_v * mask - t_vals[t]
                            gae = delta + cfg.gamma * cfg.gae_lambda * mask * gae
                            adv[t] = gae
                            next_v = t_vals[t]
                        ret = adv + np.asarray(t_vals, dtype=np.float32)
                        all_obs.extend(t_obs)
                        all_acts.extend(t_acts)
                        all_logp.extend(t_logp)
                        all_adv.extend(adv.tolist())
                        all_ret.extend(ret.tolist())
                    finally:
                        env.close()

                pop_fitness[p_idx] = float(np.mean(learner_surplus))

                # Update learner network
                net.train()
                b_obs = torch.from_numpy(np.stack(all_obs, axis=0)).to(device)
                b_acts = torch.tensor(all_acts, dtype=torch.long, device=device)
                b_old_logp = torch.tensor(all_logp, dtype=torch.float32, device=device)
                b_adv = torch.tensor(all_adv, dtype=torch.float32, device=device)
                b_ret = torch.tensor(all_ret, dtype=torch.float32, device=device)
                if len(b_adv) > 1:
                    b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

                n_samples = len(b_obs)
                mb = min(cfg.minibatch_size, n_samples)
                for _epoch in range(cfg.ppo_epochs):
                    perm = np_rng.permutation(n_samples)
                    for start in range(0, n_samples, mb):
                        sl = torch.from_numpy(perm[start : start + mb]).to(device)
                        _, new_logp, entropy, new_val = net.get_action_and_value(
                            b_obs[sl], action=b_acts[sl]
                        )
                        ratio = torch.exp(new_logp - b_old_logp[sl])
                        adv_s = b_adv[sl]
                        loss = (
                            torch.max(
                                -adv_s * ratio,
                                -adv_s * torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps),
                            ).mean()
                            + cfg.vf_coef * 0.5 * ((new_val - b_ret[sl]) ** 2).mean()
                            - cfg.ent_coef * entropy.mean()
                        )
                        optimizers[p_idx].zero_grad()
                        loss.backward()  # type: ignore[no-untyped-call]
                        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                        optimizers[p_idx].step()

            # Population selection: copy best member weights into snapshot pool & mutate weakest
            best_idx = int(np.argmax(pop_fitness))
            snapshot_pool.append(
                {k: v.clone() for k, v in population[best_idx].state_dict().items()}
            )
            if len(snapshot_pool) > 8:
                snapshot_pool.pop(0)

            rec = {
                "difficulty": float(diff),
                "train_welfare": float(np.mean(gen_scores)),
                "best_pop_surplus": float(pop_fitness[best_idx]),
            }
            history.append({"generation": float(gen), **rec})
            logger.log(gen, rec)
    finally:
        logger.close()

    best_idx = int(np.argmax(pop_fitness))
    after_ckpt = save_checkpoint(
        population[best_idx],
        out_dir / f"bazaar_selfplay_seed{cfg.seed}_after.pt",
        metadata={"stage": "after", "best_pop_idx": best_idx, **asdict(cfg)},
    )
    after_pol, _ = load_checkpoint(after_ckpt, deterministic=True, device=device)
    after_rep = evaluator.evaluate(
        env_factory=lambda _rp: BazaarEnv(reward_mode=RewardMode.INDIVIDUAL),
        policies_factory=lambda aids: {a: after_pol for a in aids},
        seeds=eval_seeds,
        difficulties=eval_difficulties,
        num_agents=cfg.num_agents,
    )

    return TrainResult(
        env_name="bazaar",
        algo="selfplay_pbt",
        seed=cfg.seed,
        before_score_mean=before_rep.team_score.mean,
        before_score_ci95=(before_rep.team_score.ci95_low, before_rep.team_score.ci95_high),
        after_score_mean=after_rep.team_score.mean,
        after_score_ci95=(after_rep.team_score.ci95_low, after_rep.team_score.ci95_high),
        delta_after_minus_before=after_rep.team_score.mean - before_rep.team_score.mean,
        before_ckpt=str(before_ckpt),
        after_ckpt=str(after_ckpt),
        history=history,
    )
