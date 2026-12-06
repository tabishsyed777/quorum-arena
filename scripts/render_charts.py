#!/usr/bin/env python3
"""Render publication-quality PNG charts strictly from saved audit/ JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

BG = (13, 17, 23)
PANEL_BG = (22, 27, 34)
BORDER = (48, 54, 61)
TEXT = (230, 237, 243)
MUTED = (139, 148, 158)
GRID = (38, 44, 54)

BLUE = (88, 166, 255)
GREEN = (63, 185, 80)
ORANGE = (210, 153, 34)
RED = (248, 81, 73)
PURPLE = (188, 140, 255)
CYAN = (57, 197, 207)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _draw_panel_box(draw: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int, title: str) -> None:
    draw.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=PANEL_BG, outline=BORDER, width=2)
    draw.text((x0 + 20, y0 + 14), title, fill=TEXT, font=_font(24))


def render_oracle_vs_baselines(qa: Path, out_path: Path) -> None:
    data = _load(qa / "oracle_500x5_full.json")
    w, h = 2200, 1080
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)

    draw.text(
        (50, 28),
        "QuorumArena: 500 Seeds x 5 Difficulties Benchmark (2,500 Episodes per Policy/Env)",
        fill=TEXT,
        font=_font(34),
    )
    draw.text(
        (50, 74),
        "Source: audit/qa/oracle_500x5_full.json | Error bars: 95% Student-t CI | All oracles use public observations only",
        fill=MUTED,
        font=_font(20),
    )

    envs = [("gridlock", "GridLockEnv (Traffic)"), ("bazaar", "BazaarEnv (Negotiation)"), ("beacon", "BeaconEnv (Search)")]
    panel_w = 680
    gap = 35
    for idx, (ekey, etitle) in enumerate(envs):
        px0 = 50 + idx * (panel_w + gap)
        py0, py1 = 120, 610
        px1 = px0 + panel_w
        _draw_panel_box(draw, px0, py0, px1, py1, etitle)

        ed = data[ekey]
        items = [
            ("Do-Nothing", ed["null"]["score_mean"], ed["null"]["score_ci95"], RED),
            ("Random", ed["random"]["score_mean"], ed["random"]["score_ci95"], ORANGE),
            ("Oracle (Public)", ed["oracle"]["score_mean"], ed["oracle"]["score_ci95"], GREEN),
        ]
        vals = [it[1] for it in items] + [c for it in items for c in it[2]]
        ymin = min(0.0, min(vals) * 1.15)
        ymax = max(0.05, max(vals) * 1.2)
        if ymax - ymin < 1e-6:
            ymax = ymin + 1.0

        cx0, cy0, cx1, cy1 = px0 + 80, py0 + 75, px1 - 30, py1 - 80

        def map_y(v: float, lo: float = ymin, hi: float = ymax, top: int = cy0, bot: int = cy1) -> int:
            return int(bot - (v - lo) / (hi - lo) * (bot - top))

        # Gridlines
        for t in range(5):
            gv = ymin + (ymax - ymin) * t / 4.0
            gy = map_y(gv)
            draw.line([(cx0, gy), (cx1, gy)], fill=GRID, width=1)
            draw.text((px0 + 14, gy - 10), f"{gv:.2f}" if abs(ymax) < 2 else f"{gv:.1f}", fill=MUTED, font=_font(16))

        y_zero = map_y(0.0)
        draw.line([(cx0, y_zero), (cx1, y_zero)], fill=BORDER, width=2)

        bar_w = 110
        step_x = (cx1 - cx0) // 3
        for b_i, (label, val, ci, col) in enumerate(items):
            bx = cx0 + b_i * step_x + (step_x - bar_w) // 2
            yv = map_y(val)
            top_y, bot_y = min(yv, y_zero), max(yv, y_zero)
            if bot_y == top_y:
                bot_y = top_y + 3
            draw.rectangle([bx, top_y, bx + bar_w, bot_y], fill=col)

            # 95% CI whisker
            y_lo = map_y(ci[0])
            y_hi = map_y(ci[1])
            mid_x = bx + bar_w // 2
            draw.line([(mid_x, y_lo), (mid_x, y_hi)], fill=TEXT, width=3)
            draw.line([(mid_x - 10, y_lo), (mid_x + 10, y_lo)], fill=TEXT, width=3)
            draw.line([(mid_x - 10, y_hi), (mid_x + 10, y_hi)], fill=TEXT, width=3)

            draw.text((bx + 6, cy1 + 14), label, fill=TEXT, font=_font(18))
            v_str = f"{val:+.3f}" if abs(val) < 2 else f"{val:+.1f}"
            draw.text((bx + 12, min(top_y, y_hi) - 28), v_str, fill=TEXT, font=_font(18))

        # Bottom panel: Oracle Pass Rate (Wilson 95% CI) by Difficulty 1..5
        dy0, dy1 = 640, 1030
        _draw_panel_box(draw, px0, dy0, px1, dy1, f"{ekey.title()}: Oracle Success Rate by Difficulty (1-5)")
        gx0, gy0, gx1, gy1 = px0 + 75, dy0 + 70, px1 - 30, dy1 - 65
        for pct in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = int(gy1 - pct * (gy1 - gy0))
            draw.line([(gx0, yy), (gx1, yy)], fill=GRID, width=1)
            draw.text((px0 + 18, yy - 10), f"{int(pct*100)}%", fill=MUTED, font=_font(16))

        pts = []
        for d_idx in range(1, 6):
            dd = ed["oracle"]["by_difficulty"][str(d_idx)]
            pr = dd["pass_rate"]
            wci = dd["wilson_ci95"]
            px = int(gx0 + (d_idx - 1) * (gx1 - gx0) / 4.0)
            py = int(gy1 - pr * (gy1 - gy0))
            pts.append((px, py, pr, wci, d_idx))
        for k in range(len(pts) - 1):
            draw.line([(pts[k][0], pts[k][1]), (pts[k + 1][0], pts[k + 1][1])], fill=BLUE, width=4)
        for px, py, pr, wci, d_idx in pts:
            ylo = int(gy1 - wci[0] * (gy1 - gy0))
            yhi = int(gy1 - wci[1] * (gy1 - gy0))
            draw.line([(px, ylo), (px, yhi)], fill=TEXT, width=2)
            draw.ellipse([px - 7, py - 7, px + 7, py + 7], fill=CYAN, outline=TEXT, width=2)
            draw.text((px - 18, py - 28), f"{pr*100:.0f}%", fill=TEXT, font=_font(16))
            draw.text((px - 14, gy1 + 14), f"D{d_idx}", fill=MUTED, font=_font(18))

    out = img.resize((1100, 540), Image.Resampling.LANCZOS)
    out.save(out_path)


def render_training_and_ablations(repo: Path, out_path: Path) -> None:
    abl = _load(repo / "audit" / "phase_7" / "ablations_results.json")
    p6 = _load(repo / "audit" / "phase_6" / "training_results.json")

    w, h = 2200, 960
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)
    draw.text(
        (50, 28),
        "Training Before/After Evaluation & Phase 7 Paired Ablations (3+ Seeds)",
        fill=TEXT,
        font=_font(34),
    )
    draw.text(
        (50, 74),
        "Sources: audit/phase_6/training_results.json & audit/phase_7/ablations_results.json",
        fill=MUTED,
        font=_font(20),
    )

    # Panel 1: Phase 6 Reloaded Before vs After Checkpoint Scores
    _draw_panel_box(draw, 50, 120, 730, 900, "Reloaded Checkpoint Eval (Held-Out Seeds)")
    p6_items = [
        ("GridLock\nMAPPO", p6["gridlock_mappo"]["before_score_mean"], p6["gridlock_mappo"]["after_score_mean"]),
        ("Beacon\nMAPPO", p6["beacon_mappo"]["before_score_mean"], p6["beacon_mappo"]["after_score_mean"]),
        ("Bazaar\nSelf-Play", p6["bazaar_selfplay"]["before_score_mean"], p6["bazaar_selfplay"]["after_score_mean"]),
    ]
    # Normalize visually per row (horizontal paired bars!)
    for idx, (lbl, bef, aft) in enumerate(p6_items):
        ry = 220 + idx * 210
        draw.text((75, ry), lbl.replace("\n", " "), fill=TEXT, font=_font(22))
        delta = aft - bef
        dcol = GREEN if delta > 0 else RED
        draw.text((75, ry + 32), f"Before: {bef:+.3f}  |  After: {aft:+.3f}  |  Delta: {delta:+.3f}", fill=dcol, font=_font(19))
        # Relative visual bars scaled by max(|bef|, |aft|, 1)
        scale = max(abs(bef), abs(aft), 0.5)
        bx0 = 440
        max_bar = 240
        draw.line([(bx0, ry + 75), (bx0, ry + 150)], fill=BORDER, width=2)
        for sub_i, (val, col, tag) in enumerate([(bef, MUTED, "Before"), (aft, dcol, "After")]):
            by = ry + 80 + sub_i * 36
            bw = int(val / scale * max_bar)
            x_a, x_b = min(bx0, bx0 + bw), max(bx0, bx0 + bw)
            if x_a == x_b:
                x_b = x_a + 3
            draw.rectangle([x_a, by, x_b, by + 24], fill=col)
            draw.text((75, by + 2), tag, fill=MUTED, font=_font(17))

    # Panel 2: Phase 7 Learning Curves (Curriculum vs Fixed Diff 3 on GridLock MAPPO)
    _draw_panel_box(draw, 765, 120, 1465, 900, "GridLock MAPPO Curriculum vs Fixed Diff-3")
    curr_curves = abl["c_curriculum"]["curriculum_learning_curves"]
    fixed_curves = abl["c_curriculum"]["fixed_learning_curves"]
    gx0, gy0, gx1, gy1 = 850, 210, 1425, 760

    def _mean_curve(curves: list[list[dict[str, float]]]) -> list[float]:
        n_u = len(curves[0])
        return [sum(c[u]["train_score"] for c in curves) / len(curves) for u in range(n_u)]

    mc_curr = _mean_curve(curr_curves)
    mc_fix = _mean_curve(fixed_curves)
    ymin, ymax = -0.1, 0.85
    for t in range(5):
        v = ymin + (ymax - ymin) * t / 4.0
        yy = int(gy1 - (v - ymin) / (ymax - ymin) * (gy1 - gy0))
        draw.line([(gx0, yy), (gx1, yy)], fill=GRID, width=1)
        draw.text((780, yy - 10), f"{v:.2f}", fill=MUTED, font=_font(16))

    for curve, col, name, ly in [(mc_curr, BLUE, "Curriculum (D1 -> D5)", 805), (mc_fix, ORANGE, "Fixed Difficulty 3", 840)]:
        pts = []
        for u, val in enumerate(curve):
            px = int(gx0 + u * (gx1 - gx0) / max(1, len(curve) - 1))
            py = int(gy1 - (val - ymin) / (ymax - ymin) * (gy1 - gy0))
            pts.append((px, py))
        for k in range(len(pts) - 1):
            draw.line([pts[k], pts[k + 1]], fill=col, width=4)
        for px, py in pts:
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col)
        draw.rectangle([850, ly, 880, ly + 18], fill=col)
        draw.text((895, ly - 3), name, fill=TEXT, font=_font(20))

    draw.text((850, 770), "Updates (0..11) — Curriculum mean eval: "
              f"{abl['c_curriculum']['comparison']['mean_a']:.3f} vs Fixed: {abl['c_curriculum']['comparison']['mean_b']:.3f}",
              fill=MUTED, font=_font(17))

    # Panel 3: Beacon Comm On/Off & Observation Range (R=1,2,3)
    _draw_panel_box(draw, 1500, 120, 2150, 900, "BeaconEnv: Comm & Sensing Range Ablations")
    ab_items = [
        ("Comm OFF", abl["a_communication"]["mean_b"], RED),
        ("Comm ON", abl["a_communication"]["mean_a"], GREEN),
        ("Range R=1", sum(abl["e_observation_range"]["scores_by_range"]["1"]) / 3.0, ORANGE),
        ("Range R=2", sum(abl["e_observation_range"]["scores_by_range"]["2"]) / 3.0, BLUE),
        ("Range R=3", sum(abl["e_observation_range"]["scores_by_range"]["3"]) / 3.0, PURPLE),
    ]
    ax0, ay0, ax1, ay1 = 1580, 220, 2110, 790
    ymax_b = 45.0
    for t in range(5):
        v = ymax_b * t / 4.0
        yy = int(ay1 - v / ymax_b * (ay1 - ay0))
        draw.line([(ax0, yy), (ax1, yy)], fill=GRID, width=1)
        draw.text((1520, yy - 10), f"{v:.0f}", fill=MUTED, font=_font(16))

    bw = 74
    step_x = (ax1 - ax0) // len(ab_items)
    for i, (lbl, val, col) in enumerate(ab_items):
        bx = ax0 + i * step_x + (step_x - bw) // 2
        by = int(ay1 - max(0.0, val) / ymax_b * (ay1 - ay0))
        draw.rectangle([bx, by, bx + bw, ay1], fill=col)
        draw.text((bx + 6, by - 26), f"{val:.1f}", fill=TEXT, font=_font(18))
        draw.text((bx - 4, ay1 + 14), lbl, fill=TEXT, font=_font(16))

    out = img.resize((1100, 480), Image.Resampling.LANCZOS)
    out.save(out_path)


def render_llm_comparison(repo: Path, out_path: Path) -> None:
    llm_real = _load(repo / "audit" / "qa" / "llm_real_results.json")
    p5 = _load(repo / "audit" / "phase_5" / "eval_results.json")
    row_map = {(r["env_name"], r["policy_name"]): r for r in p5["benchmark_rows"]}

    w, h = 2100, 760
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)
    draw.text(
        (50, 28),
        "Real Local LLM (Ollama qwen2.5:3b, temp=0.0) vs Offline [STUB] vs Public-Obs Heuristic",
        fill=TEXT,
        font=_font(32),
    )
    draw.text(
        (50, 72),
        "Sources: audit/qa/llm_real_results.json & audit/phase_5/eval_results.json | Stub never labeled as real LLM",
        fill=MUTED,
        font=_font(20),
    )

    envs = [("gridlock", "GridLockEnv"), ("bazaar", "BazaarEnv"), ("beacon", "BeaconEnv")]
    pw = 640
    for idx, (ekey, etitle) in enumerate(envs):
        px0 = 50 + idx * (pw + 40)
        py0, py1 = 120, 710
        px1 = px0 + pw
        _draw_panel_box(draw, px0, py0, px1, py1, etitle)

        stub_r = row_map[(ekey, "llm_tool_loop_sim")]["score"]
        heur_r = row_map[(ekey, "heuristic_public")]["score"]
        real_r = llm_real["envs"][ekey]

        bars = [
            ("qwen2.5:3b\n(REAL)", real_r["score_mean"], real_r["score_ci95"], CYAN),
            ("ToolLoop\n[STUB]", stub_r["mean"], [stub_r["ci95_low"], stub_r["ci95_high"]], ORANGE),
            ("Heuristic\n(Public)", heur_r["mean"], [heur_r["ci95_low"], heur_r["ci95_high"]], GREEN),
        ]
        vals = [b[1] for b in bars] + [c for b in bars for c in b[2]]
        ymin = min(0.0, min(vals) * 1.15)
        ymax = max(0.2, max(vals) * 1.2)
        cx0, cy0, cx1, cy1 = px0 + 85, py0 + 75, px1 - 30, py1 - 95

        def map_y(v: float, lo: float = ymin, hi: float = ymax, top: int = cy0, bot: int = cy1) -> int:
            return int(bot - (v - lo) / (hi - lo) * (bot - top))

        for t in range(5):
            gv = ymin + (ymax - ymin) * t / 4.0
            gy = map_y(gv)
            draw.line([(cx0, gy), (cx1, gy)], fill=GRID, width=1)
            draw.text((px0 + 14, gy - 10), f"{gv:.2f}" if abs(ymax) < 2 else f"{gv:.1f}", fill=MUTED, font=_font(16))

        y0 = map_y(0.0)
        draw.line([(cx0, y0), (cx1, y0)], fill=BORDER, width=2)

        bw = 105
        sx = (cx1 - cx0) // 3
        for bi, (lbl, val, ci, col) in enumerate(bars):
            bx = cx0 + bi * sx + (sx - bw) // 2
            yv = map_y(val)
            top_y, bot_y = min(yv, y0), max(yv, y0)
            if bot_y == top_y:
                bot_y = top_y + 3
            draw.rectangle([bx, top_y, bx + bw, bot_y], fill=col)
            ylo, yhi = map_y(ci[0]), map_y(ci[1])
            mx = bx + bw // 2
            draw.line([(mx, ylo), (mx, yhi)], fill=TEXT, width=3)
            vstr = f"{val:+.3f}" if abs(val) < 2 else f"{val:+.1f}"
            draw.text((bx + 10, min(top_y, yhi) - 28), vstr, fill=TEXT, font=_font(18))
            for li, part in enumerate(lbl.split("\n")):
                draw.text((bx + 6, cy1 + 12 + li * 22), part, fill=TEXT, font=_font(17))

    out = img.resize((1050, 380), Image.Resampling.LANCZOS)
    out.save(out_path)


def render_verification_summary(qa: Path, out_path: Path) -> None:
    cov = _load(qa / "coverage_by_component.json")
    mut = _load(qa / "mutmut_full.json")
    sb = mut["survivor_breakdown"]

    w, h = 1800, 680
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)
    draw.text(
        (50, 26),
        "Verification Audit: Component Coverage & Scorer Mutation Testing (mutmut)",
        fill=TEXT,
        font=_font(30),
    )

    # Left: Coverage
    _draw_panel_box(draw, 50, 95, 920, 630, "Line Coverage by Component Group")
    groups = [("scorer", GREEN), ("env_core", BLUE), ("generator", CYAN), ("comm", PURPLE)]
    for i, (gname, col) in enumerate(groups):
        c = cov[gname]
        pct = c["coverage_pct"]
        ry = 185 + i * 105
        draw.text((80, ry), f"{gname} ({c['covered_lines']}/{c['total_lines']} lines)", fill=TEXT, font=_font(22))
        draw.rectangle([80, ry + 36, 820, ry + 72], fill=GRID, outline=BORDER)
        fw = int(740 * pct / 100.0)
        draw.rectangle([80, ry + 36, 80 + fw, ry + 72], fill=col)
        draw.text((835, ry + 40), f"{pct:.1f}%", fill=TEXT, font=_font(20))

    # Right: Mutation Breakdown
    _draw_panel_box(draw, 960, 95, 1750, 630, f"Scorer Mutants (Total: {mut['total_mutants']}, 0 Logic Survivors)")
    mut_items = [
        ("Killed by Tests", mut["killed"], GREEN),
        ("Cosmetic Survivors", sb["cosmetic"], ORANGE),
        ("Equivalent Survivors", sb["equivalent"], BLUE),
        ("Logic Survivors", sb["logic"], RED),
    ]
    for i, (lbl, cnt, col) in enumerate(mut_items):
        ry = 185 + i * 105
        draw.text((990, ry), f"{lbl}: {cnt} / {mut['total_mutants']}", fill=TEXT, font=_font(22))
        draw.rectangle([990, ry + 36, 1690, ry + 72], fill=GRID, outline=BORDER)
        fw = max(4 if cnt > 0 else 0, int(700 * cnt / mut["total_mutants"]))
        if fw > 0:
            draw.rectangle([990, ry + 36, 990 + fw, ry + 72], fill=col)

    out = img.resize((900, 340), Image.Resampling.LANCZOS)
    out.save(out_path)


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    qa = repo / "audit" / "qa"
    assets = repo / "docs" / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    render_oracle_vs_baselines(qa, assets / "oracle_vs_baselines_500x5.png")
    render_training_and_ablations(repo, assets / "training_and_ablations.png")
    render_llm_comparison(repo, assets / "llm_real_vs_stub.png")
    render_verification_summary(qa, assets / "verification_summary.png")
    print(f"Rendered 4 PNG charts in {assets}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
