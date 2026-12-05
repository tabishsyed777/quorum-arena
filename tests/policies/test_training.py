"""Tests for Phase 6 MAPPO/IPPO, curriculum, self-play, and checkpoint reload evaluation."""

from __future__ import annotations

from pathlib import Path

from quorum_arena.envs import BeaconEnv, GridLockEnv
from quorum_arena.training import (
    PPOTrainConfig,
    SelfPlayConfig,
    curriculum_difficulty,
    load_checkpoint,
    train_bazaar_selfplay,
    train_mappo,
)


def test_curriculum_schedule_ramps_1_to_5() -> None:
    diffs = [curriculum_difficulty(u, 10, enabled=True, fixed=3) for u in range(10)]
    assert diffs[0] == 1
    assert diffs[-1] == 5
    assert diffs == sorted(diffs)
    assert [curriculum_difficulty(u, 10, enabled=False, fixed=3) for u in range(10)] == [3] * 10


def test_mappo_and_ippo_checkpoint_before_after_eval(tmp_path: Path) -> None:
    cfg = PPOTrainConfig(
        env_name="gridlock",
        algo="mappo",
        num_agents=2,
        seed=0,
        total_updates=3,
        episodes_per_update=2,
        hidden_dim=32,
        curriculum=True,
    )
    res = train_mappo(
        GridLockEnv,
        cfg,
        out_dir=tmp_path / "mappo",
        eval_seeds=(1, 2),
        eval_difficulties=(1, 2),
    )
    assert Path(res.before_ckpt).exists()
    assert Path(res.after_ckpt).exists()
    assert len(res.history) == 3

    reloaded, meta = load_checkpoint(Path(res.after_ckpt))
    assert meta["stage"] == "after"
    assert reloaded.net.critic_dim == 28  # 2 * 14 for MAPPO

    # Also test IPPO mode on BeaconEnv
    cfg_ippo = PPOTrainConfig(
        env_name="beacon",
        algo="ippo",
        num_agents=2,
        seed=1,
        total_updates=2,
        episodes_per_update=2,
        hidden_dim=32,
        curriculum=False,
        fixed_difficulty=1,
    )
    res_ippo = train_mappo(
        BeaconEnv,
        cfg_ippo,
        out_dir=tmp_path / "ippo",
        eval_seeds=(1,),
        eval_difficulties=(1,),
    )
    reloaded_ippo, _ = load_checkpoint(Path(res_ippo.after_ckpt))
    assert reloaded_ippo.net.critic_dim == 111  # local obs dim for IPPO


def test_bazaar_population_selfplay_produces_checkpoints(tmp_path: Path) -> None:
    cfg = SelfPlayConfig(
        num_agents=2,
        population_size=2,
        seed=0,
        total_generations=2,
        episodes_per_gen=2,
        hidden_dim=32,
    )
    res = train_bazaar_selfplay(
        cfg,
        out_dir=tmp_path / "sp",
        eval_seeds=(1, 2),
        eval_difficulties=(1,),
    )
    assert Path(res.before_ckpt).exists()
    assert Path(res.after_ckpt).exists()
    assert len(res.history) == 2
