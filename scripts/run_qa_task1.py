#!/usr/bin/env python3
"""Collect all Task 1 (a-i) verifiable QA evidence into audit/qa/."""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from tests.validation.test_validation_suite import (
    _assert_env_passes_invariants,
    test_broken_variants_are_all_caught,
)

from quorum_arena.core.evaluator import Evaluator
from quorum_arena.envs import BazaarEnv, BeaconEnv, GridLockEnv
from quorum_arena.policies import (
    BazaarHeuristicPolicy,
    BeaconHeuristicPolicy,
    GridLockHeuristicPolicy,
    NullPolicy,
    RandomPolicy,
)


def wilson_ci95(k: int, n: int) -> tuple[float, float, float]:
    """Return (proportion, low, high) 95% Wilson score interval."""
    if n == 0:
        return 0.0, 0.0, 0.0
    z = 1.959963984540054
    p = float(k) / float(n)
    denom = 1.0 + (z * z) / float(n)
    center = (p + (z * z) / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * float(n))) / float(n))) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def mean_ci95(vals: list[float]) -> tuple[float, float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0, 0.0
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(arr))
    if n == 1:
        return m, m, m
    s = float(np.std(arr, ddof=1))
    half = float(stats.t.ppf(0.975, df=n - 1)) * s / math.sqrt(n)
    return m, m - half, m + half


def build_bug_table(repo: Path) -> list[dict[str, str]]:
    """Task 1a: Document all 4 implementation bugs caught & fixed with git commit evidence."""
    return [
        {
            "bug": "GridLockEnv TrafficEngine dropped overflow boundary arrivals from total_spawned, letting DoNothing inflate throughput_rate",
            "how_found": "Phase 2 test failure during initial GridLockEnv audit",
            "failing_test": "tests/envs/test_gridlock.py::test_donothing_vs_fixed_time_vs_adaptive_heuristic",
            "before_evidence": "fixed_time=0.4905 < donothing=0.6478 (AssertionError in audit/phase_2/pytest_raw.log)",
            "after_evidence": "fixed_time=0.2647 > donothing (36/36 passed in audit/phase_2/summary.json)",
            "fix_commit": "c1c8252",
        },
        {
            "bug": "load_checkpoint / PPOPolicy.load ignored saved hidden_dim and defaulted to 128, crashing on reload of hidden_dim=32 networks",
            "how_found": "Phase 6 checkpoint reload test failure",
            "failing_test": "tests/policies/test_training.py::test_bazaar_population_selfplay_produces_checkpoints",
            "before_evidence": "RuntimeError: size mismatch [32, 47] vs [128, 47] (audit/phase_6/pytest_raw.log)",
            "after_evidence": "hidden_dim persisted and restored cleanly (89/89 passed in audit/phase_6/summary.json)",
            "fix_commit": "b36353f",
        },
        {
            "bug": "RewardMode StrEnum stored directly in checkpoint metadata caused torch.load(weights_only=True) UnpicklingError",
            "how_found": "Phase 6 MAPPO checkpoint reload test failure",
            "failing_test": "tests/policies/test_training.py::test_mappo_and_ippo_checkpoint_before_after_eval",
            "before_evidence": "_pickle.UnpicklingError: Unsupported global quorum_arena.core.types.RewardMode",
            "after_evidence": "_sanitize_meta converts Enums to primitives; weights_only=True succeeds",
            "fix_commit": "b36353f",
        },
        {
            "bug": "PPOPolicy.act() invoked centralized MAPPO critic (critic_dim=28) on local observation (obs_dim=14) during decentralized inference",
            "how_found": "Phase 6 MAPPO before-eval failure after fixing weights_only",
            "failing_test": "tests/policies/test_training.py::test_mappo_and_ippo_checkpoint_before_after_eval",
            "before_evidence": "RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x14 and 28x32)",
            "after_evidence": "PPOPolicy.act() calls forward_actor(obs_t) only (CTDE); 89/89 passed",
            "fix_commit": "b36353f",
        },
    ]


def audit_oracle_sources(repo: Path) -> dict[str, Any]:
    """Task 1b: Parse heuristic.py via AST and list every observation/info field read."""
    h_path = repo / "src" / "quorum_arena" / "policies" / "heuristic.py"
    src = h_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    forbidden_private = {
        "arrivals",
        "fixed_baseline_cache",
        "donothing_baseline_cache",
        "beacons",
        "walls",
        "endowments",
        "ledger",
        "_engine",
        "_scorer",
        "_scenario",
    }

    classes: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            info_keys: set[str] = set()
            obs_slices: set[str] = set()
            pub_keys: set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
                    target = sub.value.id
                    seg = ast.get_source_segment(src, sub) or ""
                    if target == "info":
                        info_keys.add(seg)
                    elif target in ("vec", "observation"):
                        obs_slices.add(seg)
                    elif target == "scenario_public":
                        pub_keys.add(seg)
                elif (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.attr == "get"
                    and sub.args
                ):
                    if sub.func.value.id == "info":
                        info_keys.add(f"info.get({ast.get_source_segment(src, sub.args[0])})")
                    elif sub.func.value.id == "scenario_public":
                        pub_keys.add(
                            f"scenario_public.get({ast.get_source_segment(src, sub.args[0])})"
                        )
            all_names = {
                ast.get_source_segment(src, s) or ""
                for s in ast.walk(node)
                if isinstance(s, ast.Attribute)
            }
            leaks = sorted(
                k
                for k in forbidden_private
                if (
                    f'"{k}"' in "".join(info_keys)
                    or f"'{k}'" in "".join(info_keys)
                    or any(a.endswith(f".{k}") for a in all_names)
                )
            )
            classes[node.name] = {
                "info_fields_read": sorted(info_keys),
                "observation_slices_read": sorted(obs_slices),
                "scenario_public_fields_read": sorted(pub_keys),
                "private_field_leaks_detected": leaks,
            }

    return {
        "source_file": str(h_path.relative_to(repo)),
        "source_text": src,
        "policies": classes,
    }


def run_oracle_null_random_500x5(n_seeds: int) -> dict[str, Any]:
    """Task 1b + 1h: Run Oracle, Null, and Random across n_seeds x 5 difficulties per env."""
    evaluator = Evaluator()
    seeds = list(range(1, n_seeds + 1))
    diffs = [1, 2, 3, 4, 5]
    results: dict[str, Any] = {}

    env_specs = [
        ("gridlock", GridLockEnv, lambda aids: {a: GridLockHeuristicPolicy() for a in aids}),
        ("bazaar", BazaarEnv, lambda aids: {a: BazaarHeuristicPolicy(seed=i) for i, a in enumerate(aids)}),
        ("beacon", BeaconEnv, lambda aids: {a: BeaconHeuristicPolicy(seed=i) for i, a in enumerate(aids)}),
    ]

    for ename, env_cls, oracle_fac in env_specs:
        t0 = time.perf_counter()
        rep_oracle = evaluator.evaluate(
            env_factory=lambda _rp, cls=env_cls: cls(),
            policies_factory=oracle_fac,
            seeds=seeds,
            difficulties=diffs,
            num_agents=4,
        )
        rep_null = evaluator.evaluate(
            env_factory=lambda _rp, cls=env_cls: cls(),
            policies_factory=lambda aids: {a: NullPolicy(0) for a in aids},
            seeds=seeds,
            difficulties=diffs,
            num_agents=4,
        )
        rep_rand = evaluator.evaluate(
            env_factory=lambda _rp, cls=env_cls: cls(),
            policies_factory=lambda aids: {a: RandomPolicy(i) for i, a in enumerate(aids)},
            seeds=seeds,
            difficulties=diffs,
            num_agents=4,
        )
        elapsed = time.perf_counter() - t0

        null_by_ds = {(ep.difficulty, ep.seed): ep.team_score for ep in rep_null.episodes}

        def _summarize(
            rep: Any,
            is_oracle: bool = False,
            env_key: str = ename,
            null_map: dict[tuple[int, int], float] = null_by_ds,
        ) -> dict[str, Any]:
            by_diff: dict[str, Any] = {}
            all_pass = 0
            all_fail_seeds: list[dict[str, int]] = []
            for d in diffs:
                eps = [ep for ep in rep.episodes if ep.difficulty == d]
                scores = [ep.team_score for ep in eps]
                m, lo, hi = mean_ci95(scores)
                pass_cnt = 0
                fail_seeds: list[int] = []
                for ep in eps:
                    if env_key == "gridlock":
                        # Success: outperforms immediate do-nothing controller
                        ok = ep.team_score > null_map[(ep.difficulty, ep.seed)]
                    elif env_key == "bazaar":
                        ok = ep.team_score > 0.0
                    else:
                        ok = ep.team_score > 0.0 and ep.components.get("delivered_count", 0.0) >= 1.0
                    if ok:
                        pass_cnt += 1
                    else:
                        fail_seeds.append(ep.seed)
                        if is_oracle and len(all_fail_seeds) < 50:
                            all_fail_seeds.append({"difficulty": d, "seed": ep.seed})
                all_pass += pass_cnt
                wp, wlo, whi = wilson_ci95(pass_cnt, len(eps))
                by_diff[str(d)] = {
                    "n": len(eps),
                    "score_mean": m,
                    "score_ci95": [lo, hi],
                    "pass_count": pass_cnt,
                    "pass_rate": wp,
                    "wilson_ci95": [wlo, whi],
                    "failing_seeds_count": len(fail_seeds),
                    "failing_seeds_sample": fail_seeds[:10],
                }
            tot_n = len(rep.episodes)
            wp_all, wlo_all, whi_all = wilson_ci95(all_pass, tot_n)
            m_all, lo_all, hi_all = mean_ci95([ep.team_score for ep in rep.episodes])
            imp_dn = [
                ep.team_score - null_map[(ep.difficulty, ep.seed)] for ep in rep.episodes
            ]
            imp_m, imp_lo, imp_hi = mean_ci95(imp_dn)
            base_m, base_lo, base_hi = mean_ci95([ep.baseline_score for ep in rep.episodes])
            return {
                "n": tot_n,
                "score_mean": m_all,
                "score_ci95": [lo_all, hi_all],
                "baseline_controller_mean": base_m,
                "baseline_controller_ci95": [base_lo, base_hi],
                "improvement_over_donothing_mean": imp_m,
                "improvement_over_donothing_ci95": [imp_lo, imp_hi],
                "pass_count": all_pass,
                "pass_rate": wp_all,
                "wilson_ci95": [wlo_all, whi_all],
                "by_difficulty": by_diff,
                "failing_seeds_sample": all_fail_seeds,
            }

        results[ename] = {
            "seeds": n_seeds,
            "difficulties": diffs,
            "elapsed_seconds": round(elapsed, 2),
            "oracle": _summarize(rep_oracle, is_oracle=True),
            "null": _summarize(rep_null),
            "random": _summarize(rep_rand),
        }

    return results


def run_sabotage_checks() -> list[dict[str, Any]]:
    """Task 1c: Execute all 6 broken variants and record the exact catching test & error."""
    variants = [
        "scorer_always_1",
        "scorer_always_0",
        "ignore_seed",
        "leak_hidden_state",
        "no_reset",
        "unbounded_reward",
    ]
    rows: list[dict[str, Any]] = []
    # Also verify real healthy envs pass _assert_env_passes_invariants
    for cls in (GridLockEnv, BazaarEnv, BeaconEnv):
        _assert_env_passes_invariants(cls)

    for v in variants:
        # Execute the exact sabotage test function and confirm it catches the variant
        test_broken_variants_are_all_caught(v)
        rows.append(
            {
                "variant": v,
                "caught": True,
                "catching_test": f"tests/validation/test_validation_suite.py::test_broken_variants_are_all_caught[{v}]",
                "real_code_passes": True,
            }
        )
    return rows


def run_flakiness_20(repo: Path) -> dict[str, Any]:
    """Task 1e: Run pytest 20 times with distinct random order & PYTHONHASHSEED; track per-test counts."""
    per_test_pass: dict[str, int] = {}
    per_test_fail: dict[str, int] = {}
    run_summaries: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for i in range(1, 21):
            xml_path = Path(tmpdir) / f"junit_{i}.xml"
            hseed = str(i * 1009 + 7)
            sub_env = dict(os.environ, PYTHONHASHSEED=hseed)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "--no-cov",
                    f"--randomly-seed={i * 37}",
                    f"--junitxml={xml_path}",
                ],
                cwd=repo,
                env=sub_env,
                capture_output=True,
                text=True,
                check=False,
            )
            tree = ET.parse(xml_path)
            root = tree.getroot()
            for tc in root.iter("testcase"):
                name = f"{tc.attrib.get('classname', '')}::{tc.attrib.get('name', '')}"
                failed = tc.find("failure") is not None or tc.find("error") is not None
                if failed:
                    per_test_fail[name] = per_test_fail.get(name, 0) + 1
                else:
                    per_test_pass[name] = per_test_pass.get(name, 0) + 1
            run_summaries.append(
                {
                    "run": i,
                    "randomly_seed": i * 37,
                    "pythonhashseed": hseed,
                    "returncode": proc.returncode,
                }
            )

    all_tests = sorted(set(per_test_pass) | set(per_test_fail))
    flaky = [t for t in all_tests if per_test_pass.get(t, 0) < 20]
    return {
        "total_runs": 20,
        "total_unique_tests": len(all_tests),
        "flaky_tests_count": len(flaky),
        "flaky_tests": flaky,
        "min_pass_count": min((per_test_pass.get(t, 0) for t in all_tests), default=0),
        "runs": run_summaries,
        "per_test_pass_counts": {t: per_test_pass.get(t, 0) for t in all_tests},
    }


def run_trajectory_hashes_100(repo: Path) -> dict[str, Any]:
    """Task 1f: Verify 100 fixed (env, seed, action_schedule) trajectory hashes across 3 envs/locales/TZs."""
    worker_code = r"""
import json, sys
from pathlib import Path
from quorum_arena.envs import GridLockEnv, BazaarEnv, BeaconEnv
from quorum_arena.core import ReplayLogger, make_rng

out = {}
envs = [GridLockEnv, BazaarEnv, BeaconEnv]
for idx in range(100):
    cls = envs[idx % 3]
    seed = 1000 + idx
    diff = (idx % 5) + 1
    rng = make_rng(seed, "fixed_schedule")
    env = cls()
    env.reset(seed=seed, difficulty=diff, num_agents=4)
    logger = ReplayLogger(Path(sys.argv[1]) / f"traj_{idx}.jsonl")
    logger.open(env.scenario, env.env_config(), None)
    obs = env._build_observations({a: [] for a in env.agent_ids})
    logger.log_reset(obs)
    while not env.is_done:
        acts = {a: int(rng.integers(0, env.action_space(a).n)) for a in env.agent_ids}
        step_out = env.step(acts)
        logger.log_step(env.step_count, acts, [], step_out)
    digest = logger.finalize(env.get_score())
    env.close()
    out[f"{cls.env_name}_s{seed}_d{diff}"] = digest
print(json.dumps(out, sort_keys=True))
"""
    configs = [
        {"label": "proc1_utc_c", "PYTHONHASHSEED": "1", "LC_ALL": "C", "TZ": "UTC"},
        {
            "label": "proc2_ny_en_us",
            "PYTHONHASHSEED": "424242",
            "LC_ALL": "en_US.UTF-8",
            "TZ": "America/New_York",
        },
        {
            "label": "proc3_tokyo_posix",
            "PYTHONHASHSEED": "987654321",
            "LC_ALL": "POSIX",
            "TZ": "Asia/Tokyo",
        },
    ]

    results_by_proc: list[dict[str, str]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for cfg in configs:
            sub_dir = Path(tmpdir) / cfg["label"]
            sub_dir.mkdir(parents=True, exist_ok=True)
            sub_env = dict(
                os.environ,
                PYTHONHASHSEED=cfg["PYTHONHASHSEED"],
                LC_ALL=cfg["LC_ALL"],
                TZ=cfg["TZ"],
                PYTHONPATH=str(repo),
            )
            proc = subprocess.run(
                [sys.executable, "-c", worker_code, str(sub_dir)],
                cwd=repo,
                env=sub_env,
                capture_output=True,
                text=True,
                check=True,
            )
            results_by_proc.append(json.loads(proc.stdout))

    keys = sorted(results_by_proc[0].keys())
    mismatches = [
        k
        for k in keys
        if not (
            results_by_proc[0][k] == results_by_proc[1][k] == results_by_proc[2][k]
        )
    ]
    return {
        "total_trajectories": len(keys),
        "processes": configs,
        "matches": len(keys) - len(mismatches),
        "mismatches": mismatches,
        "sample_hashes": {k: results_by_proc[0][k] for k in keys[:5]},
    }


def compute_component_coverage(cov_xml: Path) -> dict[str, Any]:
    """Task 1g: Compute coverage separately for scorer, generator, comm, and env_core."""
    tree = ET.parse(cov_xml)
    root = tree.getroot()
    groups: dict[str, list[str]] = {
        "scorer": [
            "core/scorer.py",
            "envs/gridlock/scorer.py",
            "envs/bazaar/scorer.py",
            "envs/beacon/scorer.py",
        ],
        "generator": [
            "core/scenario.py",
            "envs/gridlock/scenario.py",
            "envs/bazaar/scenario.py",
            "envs/beacon/scenario.py",
        ],
        "comm": ["core/comm.py"],
        "env_core": [
            "core/base_env.py",
            "envs/gridlock/engine.py",
            "envs/gridlock/env.py",
            "envs/bazaar/ledger.py",
            "envs/bazaar/env.py",
            "envs/beacon/engine.py",
            "envs/beacon/env.py",
        ],
    }

    file_stats: dict[str, dict[str, int]] = {}
    for cls in root.iter("class"):
        fname = cls.attrib.get("filename", "")
        lines = list(cls.find("lines") or [])
        total = len(lines)
        covered = sum(1 for ln in lines if int(ln.attrib.get("hits", 0)) > 0)
        file_stats[fname] = {"covered": covered, "total": total}

    out: dict[str, Any] = {}
    for gname, patterns in groups.items():
        g_cov = 0
        g_tot = 0
        per_file: dict[str, Any] = {}
        for pat in patterns:
            matched = [k for k in file_stats if k.endswith(pat)]
            if matched:
                st = file_stats[matched[0]]
                g_cov += st["covered"]
                g_tot += st["total"]
                pct = round(100.0 * st["covered"] / max(1, st["total"]), 2)
                per_file[pat] = {**st, "pct": pct}
        out[gname] = {
            "covered_lines": g_cov,
            "total_lines": g_tot,
            "coverage_pct": round(100.0 * g_cov / max(1, g_tot), 2),
            "files": per_file,
        }
    return out


def generate_independent_review_pack(repo: Path) -> str:
    """Task 1i: Build audit/independent_review_pack.md for a second independent model."""
    files = [
        ("Core Scorer", repo / "src/quorum_arena/core/scorer.py"),
        ("Core Types (`ScoreBreakdown`)", repo / "src/quorum_arena/core/types.py"),
        ("GridLockScorer", repo / "src/quorum_arena/envs/gridlock/scorer.py"),
        ("GridLock Engine State", repo / "src/quorum_arena/envs/gridlock/engine.py"),
        ("BazaarScorer", repo / "src/quorum_arena/envs/bazaar/scorer.py"),
        ("Bazaar Ledger", repo / "src/quorum_arena/envs/bazaar/ledger.py"),
        ("BeaconScorer", repo / "src/quorum_arena/envs/beacon/scorer.py"),
        ("Beacon Engine State", repo / "src/quorum_arena/envs/beacon/engine.py"),
    ]
    blocks = []
    for title, path in files:
        blocks.append(f"### {title} (`{path.relative_to(repo)}`)\n```python\n{path.read_text(encoding='utf-8')}```\n")

    pack = f"""# QuorumArena Independent Scorer Review Pack

## Purpose
This pack gives an **independent second model / external reviewer** everything needed to author **30 wrong-but-plausible** and **30 correct-but-different** terminal engine state outcomes per environment (`gridlock`, `bazaar`, `beacon`) without circular bias from the original test author.

## Instructions for the Independent Reviewer Model
Generate three JSON files under `audit/mutants_independent/`:
1. `audit/mutants_independent/gridlock.json`
2. `audit/mutants_independent/bazaar.json`
3. `audit/mutants_independent/beacon.json`

Each JSON file must follow this exact schema:
```json
{{
  "env_name": "gridlock | bazaar | beacon",
  "wrong_but_plausible": [
    {{
      "id": "w_01",
      "scenario_seed": 10,
      "difficulty": 2,
      "num_agents": 2,
      "state": {{ ... }},
      "rationale": "Why a naive scorer might accept this despite it failing the spec"
    }}
  ],
  "correct_but_different": [
    {{
      "id": "c_01",
      "scenario_seed": 10,
      "difficulty": 2,
      "num_agents": 2,
      "state": {{ ... }},
      "rationale": "Why this diverse outcome legitimately satisfies the task"
    }}
  ]
}}
```
Provide **30** entries in `wrong_but_plausible` and **30** entries in `correct_but_different` per environment.
Then run:
```bash
.venv/bin/python audit/load_independent_mutants.py
```
to evaluate false-accept and false-reject rates on all scorers.

## Scorer & Public State Specifications

{chr(10).join(blocks)}
"""
    out_path = repo / "audit" / "independent_review_pack.md"
    out_path.write_text(pack, encoding="utf-8")
    return str(out_path.relative_to(repo))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle-seeds", type=int, default=500)
    parser.add_argument("--perf-episodes", type=int, default=10000)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    qa_dir = repo / "audit" / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)

    print("[Task 1a] Building bug table...")
    (qa_dir / "bug_table.json").write_text(
        json.dumps(build_bug_table(repo), indent=2) + "\n", encoding="utf-8"
    )

    print("[Task 1b] Auditing oracle source code...")
    (qa_dir / "oracle_source_audit.json").write_text(
        json.dumps(audit_oracle_sources(repo), indent=2) + "\n", encoding="utf-8"
    )

    print(f"[Task 1b/1h] Running Oracle/Null/Random on {args.oracle_seeds} seeds x 5 difficulties...")
    o_res = run_oracle_null_random_500x5(args.oracle_seeds)
    (qa_dir / "oracle_500x5_full.json").write_text(
        json.dumps(o_res, indent=2) + "\n", encoding="utf-8"
    )

    print("[Task 1c] Running sabotage checks...")
    (qa_dir / "sabotage_results.json").write_text(
        json.dumps(run_sabotage_checks(), indent=2) + "\n", encoding="utf-8"
    )

    print("[Task 1d] Collecting mutmut scorer results...")
    p8_mut = repo / "audit" / "phase_8" / "mutmut_report.json"
    if p8_mut.exists():
        (qa_dir / "mutmut_full.json").write_text(p8_mut.read_text(encoding="utf-8"), encoding="utf-8")

    print("[Task 1e] Running 20 randomized-order + PYTHONHASHSEED flakiness checks...")
    (qa_dir / "flakiness_20.json").write_text(
        json.dumps(run_flakiness_20(repo), indent=2) + "\n", encoding="utf-8"
    )

    print("[Task 1f] Verifying 100 trajectory hashes across 3 hash-seed/locale/timezone processes...")
    (qa_dir / "trajectory_hashes_100.json").write_text(
        json.dumps(run_trajectory_hashes_100(repo), indent=2) + "\n", encoding="utf-8"
    )

    print("[Task 1g] Computing per-component coverage...")
    cov_xml = qa_dir / "coverage.xml"
    if cov_xml.exists():
        (qa_dir / "coverage_by_component.json").write_text(
            json.dumps(compute_component_coverage(cov_xml), indent=2) + "\n", encoding="utf-8"
        )

    print("[Task 1h] Saving reward design table & documented bounds...")
    reward_design = {
        "bounds": {
            "gridlock": {
                "scorer_team_score": "[-0.02 * max_steps, 1.0] (i.e. [-1.2, 1.0] for diff<=5)",
                "scorer_agent_scores": "[0.0, 1.0]",
                "step_reward": "[-0.05 * 4 * N * max_steps, 6 * N]",
                "episode_return": "[max_steps * step_low, max_steps * step_high]",
            },
            "bazaar": {
                "scorer_team_score": "[-2000.0, 2000.0] (bounded by total endowment utility)",
                "scorer_agent_scores": "[-1000.0, 1000.0]",
                "step_reward": "[-500.0, 500.0] (telescoping delta_U)",
                "episode_return": "Equals realized agent surplus under RewardMode.INDIVIDUAL",
            },
            "beacon": {
                "scorer_team_score": "[-(0.25*max_steps + 0.05*N*max_energy), 100.0]",
                "scorer_agent_scores": "[-0.05*max_energy, 100.0]",
                "step_reward": "[-(0.05*N + 0.25), 22.0*N + 4.0]",
                "episode_return": "[score_low, sum_steps * step_high]",
            },
        },
        "envs": {
            e: {
                "donothing_score_mean": o_res[e]["null"]["score_mean"],
                "baseline_controller_score_mean": o_res[e]["oracle"]["baseline_controller_mean"],
                "oracle_score_mean": o_res[e]["oracle"]["score_mean"],
                "oracle_improvement_over_donothing": o_res[e]["oracle"][
                    "improvement_over_donothing_mean"
                ],
                "random_score_mean": o_res[e]["random"]["score_mean"],
            }
            for e in ("gridlock", "bazaar", "beacon")
        },
    }
    (qa_dir / "reward_design.json").write_text(
        json.dumps(reward_design, indent=2) + "\n", encoding="utf-8"
    )

    print("[Task 1i] Generating independent_review_pack.md...")
    pack_rel = generate_independent_review_pack(repo)
    print(f"Generated {pack_rel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
