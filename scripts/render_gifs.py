#!/usr/bin/env python3
"""Render animated GIF demos for GridLockEnv, BazaarEnv, and BeaconEnv from real rollouts."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from quorum_arena.envs import BazaarEnv, BeaconEnv, GridLockEnv
from quorum_arena.envs.bazaar.scenario import GOOD_NAMES
from quorum_arena.policies import (
    BazaarHeuristicPolicy,
    BeaconHeuristicPolicy,
    GridLockHeuristicPolicy,
)


def render_gridlock_gif(out_path: Path) -> None:
    env = GridLockEnv()
    obs, infos = env.reset(seed=7, difficulty=3, num_agents=9)
    pols = {a: GridLockHeuristicPolicy() for a in env.agent_ids}
    for a, p in pols.items():
        p.reset(a, env.get_public_state())

    frames: list[Image.Image] = []
    w, h = 480, 480

    for _step in range(30):
        img = Image.new("RGB", (w, h), (22, 26, 34))
        draw = ImageDraw.Draw(img)
        assert env._engine is not None
        st = env._engine.state
        coords = env.scenario.spec["coords"]

        for aid in env.agent_ids:
            r, c = coords[aid]
            cx, cy = 90 + c * 150, 95 + r * 140
            # Roads
            draw.rectangle([cx - 55, cy - 14, cx + 55, cy + 14], fill=(55, 62, 74))
            draw.rectangle([cx - 14, cy - 55, cx + 14, cy + 55], fill=(55, 62, 74))

            # Signal circle
            if st.clearance_remaining[aid] > 0:
                sig_col = (245, 196, 48)
            elif st.phases[aid] == 0:
                sig_col = (72, 210, 120)
            else:
                sig_col = (88, 166, 255)
            draw.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], fill=sig_col, outline=(230, 235, 240))
            if st.active_incidents[aid]:
                draw.rectangle([cx - 16, cy - 16, cx + 16, cy + 16], outline=(240, 72, 72), width=2)

            # Queue bars (N, S, E, W)
            qs = st.queues[aid]
            draw.rectangle([cx - 6, cy - 18 - min(34, qs["N"] * 4), cx + 6, cy - 18], fill=(255, 130, 92))
            draw.rectangle([cx - 6, cy + 18, cx + 6, cy + 18 + min(34, qs["S"] * 4)], fill=(255, 130, 92))
            draw.rectangle([cx + 18, cy - 6, cx + 18 + min(34, qs["E"] * 4), cy + 6], fill=(255, 190, 92))
            draw.rectangle([cx - 18 - min(34, qs["W"] * 4), cy - 6, cx - 18, cy + 6], fill=(255, 190, 92))

        draw.text(
            (14, 12),
            f"GridLockEnv (N=9, diff=3) | step={env.step_count} | exited={st.total_exited}/{st.total_spawned}",
            fill=(235, 240, 245),
        )
        draw.text(
            (14, h - 24),
            "Green: NS | Blue: EW | Yellow: Clearance | Red box: Incident",
            fill=(165, 175, 190),
        )
        frames.append(img)
        if env.is_done:
            break
        acts = {a: pols[a].act(obs[a], env.action_space(a), infos[a]) for a in env.agent_ids}
        out = env.step(acts)
        obs, infos = out.observations, out.infos

    env.close()
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=180, loop=0)


def render_bazaar_gif(out_path: Path) -> None:
    env = BazaarEnv()
    obs, infos = env.reset(seed=11, difficulty=3, num_agents=4)
    pols = {a: BazaarHeuristicPolicy(seed=i) for i, a in enumerate(env.agent_ids)}
    for a, p in pols.items():
        p.reset(a, env.get_public_state())

    frames: list[Image.Image] = []
    w, h = 520, 360
    colors = [(92, 174, 255), (110, 224, 145), (255, 196, 86), (225, 125, 240)]

    while not env.is_done:
        img = Image.new("RGB", (w, h), (20, 24, 30))
        draw = ImageDraw.Draw(img)
        assert env._engine is not None
        ledger = env._engine.ledger
        sc = env.get_score()

        draw.text(
            (14, 12),
            f"BazaarEnv (N=4, diff=3) | step={env.step_count} | trades={len(ledger.trades)} | welfare={sc.team_score:+.1f}",
            fill=(240, 244, 248),
        )
        for idx, aid in enumerate(env.agent_ids):
            y = 52 + idx * 72
            surplus = sc.agent_scores[aid]
            draw.text(
                (16, y),
                f"{aid} | cash={ledger.cash[aid]:2d} | surplus={surplus:+5.1f}",
                fill=(220, 226, 235),
            )
            inv = ledger.inventories[aid]
            for g in range(4):
                x0 = 16 + g * 120
                bar_w = min(90, inv[g] * 18)
                draw.rectangle([x0, y + 22, x0 + 92, y + 40], outline=(65, 72, 85))
                if bar_w > 0:
                    draw.rectangle([x0 + 1, y + 23, x0 + bar_w, y + 39], fill=colors[g])
                draw.text((x0 + 4, y + 44), f"{GOOD_NAMES[g]}:{inv[g]}", fill=(175, 185, 200))

        frames.append(img)
        acts = {a: pols[a].act(obs[a], env.action_space(a), infos[a]) for a in env.agent_ids}
        out = env.step(acts)
        obs, infos = out.observations, out.infos

    env.close()
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=220, loop=0)


def render_beacon_gif(out_path: Path) -> None:
    env = BeaconEnv()
    obs, infos = env.reset(seed=6, difficulty=3, num_agents=4)
    pols = {a: BeaconHeuristicPolicy(seed=i, use_comm=True) for i, a in enumerate(env.agent_ids)}
    for a, p in pols.items():
        p.reset(a, env.get_public_state())

    frames: list[Image.Image] = []
    w, h = 440, 460
    agent_cols = [(90, 175, 255), (255, 130, 110), (190, 135, 255), (90, 225, 205)]

    for _step in range(45):
        img = Image.new("RGB", (w, h), (18, 22, 28))
        draw = ImageDraw.Draw(img)
        assert env._engine is not None
        st = env._engine.state
        gh, gw = env._engine.grid_h, env._engine.grid_w
        cell = 360 // max(gh, gw)
        ox, oy = 40, 48

        for r in range(gh):
            for c in range(gw):
                x0, y0 = ox + c * cell, oy + r * cell
                col = (52, 58, 68) if (r, c) in env._engine.walls else (30, 36, 44)
                if (r, c) == env._engine.depot:
                    col = (44, 115, 76)
                draw.rectangle([x0, y0, x0 + cell - 2, y0 + cell - 2], fill=col)

        for b in st.beacons:
            if b.delivered:
                continue
            br, bc = b.pos
            bx, by = ox + bc * cell + cell // 2, oy + br * cell + cell // 2
            b_col = (255, 195, 55) if b.required_agents >= 2 else (245, 235, 110)
            draw.polygon([(bx, by - 7), (bx + 7, by), (bx, by + 7), (bx - 7, by)], fill=b_col)

        for idx, aid in enumerate(env.agent_ids):
            ar, ac = st.agent_positions[aid]
            ax, ay = ox + ac * cell + cell // 2, oy + ar * cell + cell // 2
            draw.ellipse([ax - 8, ay - 8, ax + 8, ay + 8], fill=agent_cols[idx % 4], outline=(245, 245, 245))

        sc = env.get_score()
        draw.text(
            (14, 14),
            f"BeaconEnv (N=4, diff=3) | step={env.step_count} | deliv={st.delivered_count}/{len(st.beacons)} | score={sc.team_score:+.1f}",
            fill=(235, 240, 245),
        )
        draw.text(
            (14, h - 24),
            "Green: Depot | Gold Diamond: Quorum Beacon | Circles: Agents",
            fill=(165, 175, 190),
        )
        frames.append(img)
        if env.is_done:
            break
        acts = {a: pols[a].act(obs[a], env.action_space(a), infos[a]) for a in env.agent_ids}
        out = env.step(acts)
        obs, infos = out.observations, out.infos

    env.close()
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=160, loop=0)


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    assets = repo / "docs" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    render_gridlock_gif(assets / "gridlock_demo.gif")
    render_bazaar_gif(assets / "bazaar_demo.gif")
    render_beacon_gif(assets / "beacon_demo.gif")
    print(f"Rendered GIF demos in {assets}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
