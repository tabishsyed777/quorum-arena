"""Parameter-shared MAPPO / IPPO trainer with difficulty curriculum."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from quorum_arena.core.base_env import BaseMultiAgentEnv
from quorum_arena.core.evaluator import Evaluator
from quorum_arena.core.types import AgentID, RewardMode
from quorum_arena.policies.ppo_networks import ActorCriticNet, PPOPolicy
from quorum_arena.training.checkpoint import (
    MetricLogger,
    load_checkpoint,
    save_checkpoint,
    select_device,
)


@dataclass
class PPOTrainConfig:
    """Hyperparameters for MAPPO / IPPO training."""

    env_name: str
    algo: str = "mappo"  # "mappo" or "ippo"
    num_agents: int = 4
    reward_mode: RewardMode = RewardMode.TEAM
    reward_alpha: float = 0.5
    seed: int = 0
    total_updates: int = 24
    episodes_per_update: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 5e-4
    ent_coef: float = 0.02
    vf_coef: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 64
    hidden_dim: int = 128
    curriculum: bool = True
    fixed_difficulty: int = 3
    device: str = "auto"
    use_wandb: bool = False


@dataclass
class TrainResult:
    """Summary including before/after evaluation of reloaded checkpoints."""

    env_name: str
    algo: str
    seed: int
    before_score_mean: float
    before_score_ci95: tuple[float, float]
    after_score_mean: float
    after_score_ci95: tuple[float, float]
    delta_after_minus_before: float
    before_ckpt: str
    after_ckpt: str
    history: list[dict[str, float]]


def _build_critic_input(
    obs_dict: dict[AgentID, np.ndarray[Any, np.dtype[np.float32]]],
    agent_ids: tuple[AgentID, ...],
    algo: str,
) -> dict[AgentID, np.ndarray[Any, np.dtype[np.float32]]]:
    if algo == "ippo":
        return {aid: obs_dict[aid] for aid in agent_ids}
    # MAPPO centralized critic receives [local_obs, mean_all_obs] (parameter-shared across N)
    stacked = np.stack([obs_dict[aid] for aid in agent_ids], axis=0)
    mean_obs = np.mean(stacked, axis=0)
    return {
        aid: np.concatenate([obs_dict[aid], mean_obs], axis=0).astype(np.float32)
        for aid in agent_ids
    }


def curriculum_difficulty(update_idx: int, total_updates: int, *, enabled: bool, fixed: int) -> int:
    """Linearly ramp difficulty from 1 to 5 across training updates when enabled."""
    if not enabled:
        return fixed
    frac = float(update_idx) / float(max(1, total_updates - 1))
    return min(5, max(1, 1 + int(frac * 4.999)))


def _eval_reloaded_checkpoint(
    ckpt_path: Path,
    env_factory: Callable[[], BaseMultiAgentEnv],
    eval_seeds: Sequence[int],
    eval_difficulties: Sequence[int],
    num_agents: int,
    device: torch.device,
) -> tuple[float, tuple[float, float]]:
    reloaded, _ = load_checkpoint(ckpt_path, deterministic=True, device=device)
    evaluator = Evaluator()
    report = evaluator.evaluate(
        env_factory=lambda _rp: env_factory(),
        policies_factory=lambda aids: {aid: reloaded for aid in aids},
        seeds=eval_seeds,
        difficulties=eval_difficulties,
        num_agents=num_agents,
    )
    return report.team_score.mean, (report.team_score.ci95_low, report.team_score.ci95_high)


def train_mappo(
    env_factory: Callable[[], BaseMultiAgentEnv],
    cfg: PPOTrainConfig,
    *,
    out_dir: Path,
    eval_seeds: Sequence[int] = (500, 501, 502, 503, 504),
    eval_difficulties: Sequence[int] = (1, 2, 3, 4, 5),
) -> TrainResult:
    """Train parameter-shared MAPPO or IPPO and evaluate reloaded before/after checkpoints."""
    out_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(cfg.device)
    torch.manual_seed(cfg.seed)
    np_rng = np.random.default_rng(cfg.seed)

    probe_env = env_factory()
    obs0, _ = probe_env.reset(seed=cfg.seed, difficulty=1, num_agents=cfg.num_agents)
    sample_aid = probe_env.agent_ids[0]
    obs_dim = int(np.asarray(obs0[sample_aid]).size)
    act_space = probe_env.action_space(sample_aid)
    act_dim = int(act_space.n)  # type: ignore[attr-defined]
    critic_dim = obs_dim if cfg.algo == "ippo" else obs_dim * 2
    probe_env.close()

    net = ActorCriticNet(
        obs_dim=obs_dim,
        act_dim=act_dim,
        critic_dim=critic_dim,
        hidden_dim=cfg.hidden_dim,
    ).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)

    # Save & evaluate BEFORE checkpoint on held-out seeds
    before_ckpt = save_checkpoint(
        net,
        out_dir / f"{cfg.env_name}_{cfg.algo}_seed{cfg.seed}_before.pt",
        metadata={"stage": "before", **asdict(cfg)},
    )
    before_mean, before_ci = _eval_reloaded_checkpoint(
        before_ckpt, env_factory, eval_seeds, eval_difficulties, cfg.num_agents, device
    )

    logger = MetricLogger(
        out_dir / f"{cfg.env_name}_{cfg.algo}_seed{cfg.seed}_curve.jsonl",
        run_name=f"{cfg.env_name}_{cfg.algo}_s{cfg.seed}",
        config=asdict(cfg),
        use_wandb=cfg.use_wandb,
    )
    history: list[dict[str, float]] = []

    try:
        for upd in range(cfg.total_updates):
            diff = curriculum_difficulty(
                upd, cfg.total_updates, enabled=cfg.curriculum, fixed=cfg.fixed_difficulty
            )

            all_obs: list[np.ndarray[Any, np.dtype[np.float32]]] = []
            all_crit: list[np.ndarray[Any, np.dtype[np.float32]]] = []
            all_acts: list[int] = []
            all_logp: list[float] = []
            all_adv: list[float] = []
            all_ret: list[float] = []
            ep_scores: list[float] = []
            ep_rewards: list[float] = []

            net.eval()
            for ep_i in range(cfg.episodes_per_update):
                ep_seed = cfg.seed * 10000 + upd * 100 + ep_i
                env = env_factory()
                try:
                    obs, _ = env.reset(seed=ep_seed, difficulty=diff, num_agents=cfg.num_agents)
                    aids = env.agent_ids
                    traj_obs: dict[AgentID, list[np.ndarray[Any, np.dtype[np.float32]]]] = {
                        a: [] for a in aids
                    }
                    traj_crit: dict[AgentID, list[np.ndarray[Any, np.dtype[np.float32]]]] = {
                        a: [] for a in aids
                    }
                    traj_acts: dict[AgentID, list[int]] = {a: [] for a in aids}
                    traj_logp: dict[AgentID, list[float]] = {a: [] for a in aids}
                    traj_vals: dict[AgentID, list[float]] = {a: [] for a in aids}
                    traj_rews: dict[AgentID, list[float]] = {a: [] for a in aids}
                    traj_dones: dict[AgentID, list[bool]] = {a: [] for a in aids}

                    total_r = 0.0
                    while not env.is_done:
                        crit_dict = _build_critic_input(obs, aids, cfg.algo)
                        obs_batch = torch.from_numpy(
                            np.stack([obs[a] for a in aids], axis=0)
                        ).to(device)
                        crit_batch = torch.from_numpy(
                            np.stack([crit_dict[a] for a in aids], axis=0)
                        ).to(device)

                        with torch.no_grad():
                            act_t, logp_t, _, val_t = net.get_action_and_value(
                                obs_batch, critic_input=crit_batch, deterministic=False
                            )

                        acts_cpu = act_t.cpu().numpy()
                        logp_cpu = logp_t.cpu().numpy()
                        vals_cpu = val_t.cpu().numpy()

                        env_actions = {a: int(acts_cpu[idx]) for idx, a in enumerate(aids)}
                        out = env.step(env_actions)

                        for idx, a in enumerate(aids):
                            traj_obs[a].append(np.asarray(obs[a], dtype=np.float32))
                            traj_crit[a].append(crit_dict[a])
                            traj_acts[a].append(int(acts_cpu[idx]))
                            traj_logp[a].append(float(logp_cpu[idx]))
                            traj_vals[a].append(float(vals_cpu[idx]))
                            traj_rews[a].append(float(out.rewards[a]))
                            done_a = bool(out.terminations[a] or out.truncations[a])
                            traj_dones[a].append(done_a)
                        total_r += float(np.mean(list(out.rewards.values())))
                        obs = out.observations

                    ep_scores.append(env.get_score().team_score)
                    ep_rewards.append(total_r)

                    # Compute GAE per agent
                    for a in aids:
                        rews = traj_rews[a]
                        vals = traj_vals[a]
                        dones = traj_dones[a]
                        t_len = len(rews)
                        adv = np.zeros(t_len, dtype=np.float32)
                        gae = 0.0
                        next_val = 0.0
                        for t in reversed(range(t_len)):
                            mask = 0.0 if dones[t] else 1.0
                            delta = rews[t] + cfg.gamma * next_val * mask - vals[t]
                            gae = delta + cfg.gamma * cfg.gae_lambda * mask * gae
                            adv[t] = gae
                            next_val = vals[t]
                        ret = adv + np.asarray(vals, dtype=np.float32)
                        all_obs.extend(traj_obs[a])
                        all_crit.extend(traj_crit[a])
                        all_acts.extend(traj_acts[a])
                        all_logp.extend(traj_logp[a])
                        all_adv.extend(adv.tolist())
                        all_ret.extend(ret.tolist())
                finally:
                    env.close()

            # PPO Update
            net.train()
            b_obs = torch.from_numpy(np.stack(all_obs, axis=0)).to(device)
            b_crit = torch.from_numpy(np.stack(all_crit, axis=0)).to(device)
            b_acts = torch.tensor(all_acts, dtype=torch.long, device=device)
            b_old_logp = torch.tensor(all_logp, dtype=torch.float32, device=device)
            b_adv = torch.tensor(all_adv, dtype=torch.float32, device=device)
            b_ret = torch.tensor(all_ret, dtype=torch.float32, device=device)
            if len(b_adv) > 1:
                b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            n_samples = len(b_obs)
            mb = min(cfg.minibatch_size, n_samples)
            last_loss = 0.0
            for _epoch in range(cfg.ppo_epochs):
                perm = np_rng.permutation(n_samples)
                for start in range(0, n_samples, mb):
                    idx_slice = torch.from_numpy(perm[start : start + mb]).to(device)
                    _, new_logp, entropy, new_val = net.get_action_and_value(
                        b_obs[idx_slice],
                        critic_input=b_crit[idx_slice],
                        action=b_acts[idx_slice],
                    )
                    ratio = torch.exp(new_logp - b_old_logp[idx_slice])
                    adv_s = b_adv[idx_slice]
                    pg1 = -adv_s * ratio
                    pg2 = -adv_s * torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                    pg_loss = torch.max(pg1, pg2).mean()
                    v_loss = 0.5 * ((new_val - b_ret[idx_slice]) ** 2).mean()
                    ent_loss = entropy.mean()
                    loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent_loss

                    optimizer.zero_grad()
                    loss.backward()  # type: ignore[no-untyped-call]
                    nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    optimizer.step()
                    last_loss = float(loss.item())

            rec = {
                "difficulty": float(diff),
                "train_score": float(np.mean(ep_scores)),
                "train_reward": float(np.mean(ep_rewards)),
                "loss": last_loss,
            }
            history.append({"update": float(upd), **rec})
            logger.log(upd, rec)
    finally:
        logger.close()

    # Save & evaluate RELOADED AFTER checkpoint on identical held-out seeds
    after_ckpt = save_checkpoint(
        net,
        out_dir / f"{cfg.env_name}_{cfg.algo}_seed{cfg.seed}_after.pt",
        metadata={"stage": "after", **asdict(cfg)},
    )
    after_mean, after_ci = _eval_reloaded_checkpoint(
        after_ckpt, env_factory, eval_seeds, eval_difficulties, cfg.num_agents, device
    )
    _ = PPOPolicy  # referenced cleanly
    return TrainResult(
        env_name=cfg.env_name,
        algo=cfg.algo,
        seed=cfg.seed,
        before_score_mean=before_mean,
        before_score_ci95=before_ci,
        after_score_mean=after_mean,
        after_score_ci95=after_ci,
        delta_after_minus_before=after_mean - before_mean,
        before_ckpt=str(before_ckpt),
        after_ckpt=str(after_ckpt),
        history=history,
    )
