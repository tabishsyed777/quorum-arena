# QuorumArena Independent QA Audit (`audit/RESULTS.md`)

> Generated programmatically by `audit/make_report.py` strictly from saved artifacts under `audit/`.
> Git HEAD: `b3cfd7e1420f40a21623270f714831faf2bbd512`  
> `shasum -a 256 -c audit/test_hashes.txt` verified before & after: **ALL OK** (`0` existing tests modified).

---

## 1. Summary Table

| Section | Total | Passed | Failed | Skipped | NOT RUN |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Pytest Unit + Env + Validation Suite | 142 | 142 | 0 | 0 | 0 |
| Flakiness Stress Runs (20 seeds x 141 tests) | 20 | 20 | 0 | 0 | 0 |
| Sabotage Invariant Variants | 6 | 6 | 0 | 0 | 0 |
| Scorer Mutation Testing (mutmut) | 122 | 110 | 0 | 0 | 0 |
| Cross-Process Trajectory Hashes (3 locales/TZs) | 100 | 100 | 0 | 0 | 0 |
| Oracle/Null/Random 500x5 Benchmark (episodes) | 22500 | 22500 | 0 | 0 | 0 |
| Local CPU + MPS Training Smoke Check | 2 | 2 | 0 | 0 | 1 |
| Real Ollama LLM Eval (qwen2.5:3b, temp=0.0) | 27 | 27 | 0 | 0 | 0 |
| Independent Second-Model Mutants | 0 | 0 | 0 | 0 | 1 |
| Docker Build + Container Determinism | 0 | 0 | 0 | 0 | 1 |
| W&B Online Cloud Sync | 0 | 0 | 0 | 0 | 1 |

---

## 2. Bug Table

| Bug | How Found | Failing Test | Before -> After Evidence | Fix Commit |
| :--- | :--- | :--- | :--- | :--- |
| GridLockEnv TrafficEngine dropped overflow boundary arrivals from total_spawned, letting DoNothing inflate throughput_rate | Phase 2 test failure during initial GridLockEnv audit | `tests/envs/test_gridlock.py::test_donothing_vs_fixed_time_vs_adaptive_heuristic` | fixed_time=0.4905 < donothing=0.6478 (AssertionError in audit/phase_2/pytest_raw.log) -> fixed_time=0.2647 > donothing (36/36 passed in audit/phase_2/summary.json) | `c1c8252` |
| load_checkpoint / PPOPolicy.load ignored saved hidden_dim and defaulted to 128, crashing on reload of hidden_dim=32 networks | Phase 6 checkpoint reload test failure | `tests/policies/test_training.py::test_bazaar_population_selfplay_produces_checkpoints` | RuntimeError: size mismatch [32, 47] vs [128, 47] (audit/phase_6/pytest_raw.log) -> hidden_dim persisted and restored cleanly (89/89 passed in audit/phase_6/summary.json) | `b36353f` |
| RewardMode StrEnum stored directly in checkpoint metadata caused torch.load(weights_only=True) UnpicklingError | Phase 6 MAPPO checkpoint reload test failure | `tests/policies/test_training.py::test_mappo_and_ippo_checkpoint_before_after_eval` | _pickle.UnpicklingError: Unsupported global quorum_arena.core.types.RewardMode -> _sanitize_meta converts Enums to primitives; weights_only=True succeeds | `b36353f` |
| PPOPolicy.act() invoked centralized MAPPO critic (critic_dim=28) on local observation (obs_dim=14) during decentralized inference | Phase 6 MAPPO before-eval failure after fixing weights_only | `tests/policies/test_training.py::test_mappo_and_ippo_checkpoint_before_after_eval` | RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x14 and 28x32) -> PPOPolicy.act() calls forward_actor(obs_t) only (CTDE); 89/89 passed | `b36353f` |

---

## 3. Oracle / Null / Random Results (500 Seeds x 5 Difficulties) & LLM Comparison

### 3.1 Aggregate Policy Comparison (2,500 episodes per policy/env)

| Env | Policy | Episodes | Score (Mean ± 95% CI) | Success Count (Rate) | Wilson 95% CI |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `gridlock` | `oracle` | 2500 | 0.425 ± 0.011 | 1711/2500 (0.684) | [0.666, 0.702] |
| `gridlock` | `null` | 2500 | 0.229 ± 0.002 | 0/2500 (0.000) | [0.000, 0.002] |
| `gridlock` | `random` | 2500 | 0.342 ± 0.012 | 1216/2500 (0.486) | [0.467, 0.506] |
| `bazaar` | `oracle` | 2500 | 54.364 ± 0.701 | 2500/2500 (1.000) | [0.998, 1.000] |
| `bazaar` | `null` | 2500 | 0.000 ± 0.000 | 0/2500 (0.000) | [0.000, 0.002] |
| `bazaar` | `random` | 2500 | 5.197 ± 0.685 | 1548/2500 (0.619) | [0.600, 0.638] |
| `beacon` | `oracle` | 2500 | 31.925 ± 0.708 | 2337/2500 (0.935) | [0.924, 0.944] |
| `beacon` | `null` | 2500 | -18.750 ± 0.139 | 0/2500 (0.000) | [0.000, 0.002] |
| `beacon` | `random` | 2500 | -22.160 ± 0.393 | 41/2500 (0.016) | [0.012, 0.022] |

### 3.2 Oracle Per-Difficulty Breakdown (500 seeds/difficulty)

| Env | Diff | N | Score (Mean ± 95% CI) | Success (Rate) | Wilson 95% CI | Failing Seeds (count & sample) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `gridlock` | 1 | 500 | 0.812 ± 0.003 | 500/500 (1.000) | [0.992, 1.000] | 0 (e.g. none) |
| `gridlock` | 2 | 500 | 0.717 ± 0.003 | 500/500 (1.000) | [0.992, 1.000] | 0 (e.g. none) |
| `gridlock` | 3 | 500 | 0.324 ± 0.004 | 476/500 (0.952) | [0.930, 0.968] | 24 (e.g. 9, 32, 57, 68, 72) |
| `gridlock` | 4 | 500 | 0.196 ± 0.004 | 220/500 (0.440) | [0.397, 0.484] | 280 (e.g. 3, 4, 5, 7, 8) |
| `gridlock` | 5 | 500 | 0.076 ± 0.005 | 15/500 (0.030) | [0.018, 0.049] | 485 (e.g. 1, 2, 3, 4, 5) |
| `bazaar` | 1 | 500 | 45.434 ± 1.328 | 500/500 (1.000) | [0.992, 1.000] | 0 (e.g. none) |
| `bazaar` | 2 | 500 | 45.086 ± 1.304 | 500/500 (1.000) | [0.992, 1.000] | 0 (e.g. none) |
| `bazaar` | 3 | 500 | 61.082 ± 1.578 | 500/500 (1.000) | [0.992, 1.000] | 0 (e.g. none) |
| `bazaar` | 4 | 500 | 59.944 ± 1.478 | 500/500 (1.000) | [0.992, 1.000] | 0 (e.g. none) |
| `bazaar` | 5 | 500 | 60.274 ± 1.436 | 500/500 (1.000) | [0.992, 1.000] | 0 (e.g. none) |
| `beacon` | 1 | 500 | 32.938 ± 0.166 | 500/500 (1.000) | [0.992, 1.000] | 0 (e.g. none) |
| `beacon` | 2 | 500 | 41.096 ± 1.287 | 487/500 (0.974) | [0.956, 0.985] | 13 (e.g. 149, 190, 194, 221, 246) |
| `beacon` | 3 | 500 | 34.847 ± 1.976 | 441/500 (0.882) | [0.851, 0.907] | 59 (e.g. 7, 14, 27, 38, 43) |
| `beacon` | 4 | 500 | 27.929 ± 1.573 | 479/500 (0.958) | [0.937, 0.972] | 21 (e.g. 4, 6, 85, 128, 155) |
| `beacon` | 5 | 500 | 22.814 ± 1.743 | 430/500 (0.860) | [0.827, 0.888] | 70 (e.g. 3, 9, 14, 15, 20) |

### 3.3 Oracle Source File & Field Audit
- **`GridLockHeuristicPolicy`** (`src/quorum_arena/policies/heuristic.py`): reads `vec[0], vec[13], vec[1], vec[2], vec[3], vec[4], vec[5], vec[6], vec[7], vec[8], vec[:4]`; private leaks detected = `[]`.
- **`BazaarHeuristicPolicy`** (`src/quorum_arena/policies/heuristic.py`): reads `info.get("synergy"), info["cash"], info["inventory"], info["marginal_values"], info["visible_orders"], scenario_public.get("difficulty")`; private leaks detected = `[]`.
- **`BeaconHeuristicPolicy`** (`src/quorum_arena/policies/heuristic.py`): reads `info.get("carrying"), info.get("messages"), info.get("visible_beacons"), info["depot"], info["grid_shape"], info["pos"], scenario_public.get("difficulty"), scenario_public.get("grid_shape")`; private leaks detected = `[]`.

### 3.4 Real LLM (`qwen2.5:3b`) vs `[STUB]` (`RuleGuidedToolLLMClient`)
*(Note: `RuleGuidedToolLLMClient` is a deterministic offline **STUB**, reported separately from real Ollama inference.)*

| Env | Client / Model | Config | Episodes | Score (Mean ± 95% CI) | Invalid Tool-Call Rate |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `gridlock` | `RuleGuidedToolLLMClient [STUB]` | n/a | 25 | 0.391 ± 0.134 | 0.0% |
| `gridlock` | `Ollama qwen2.5:3b (REAL)` | temp=0.0 | 9 | 0.481 ± 0.054 | 0.6% (5/900) |
| `bazaar` | `RuleGuidedToolLLMClient [STUB]` | n/a | 25 | 0.000 ± 0.000 | 0.0% |
| `bazaar` | `Ollama qwen2.5:3b (REAL)` | temp=0.0 | 9 | 0.000 ± 0.000 | 0.0% (0/486) |
| `beacon` | `RuleGuidedToolLLMClient [STUB]` | n/a | 25 | -7.350 ± 6.127 | 0.0% |
| `beacon` | `Ollama qwen2.5:3b (REAL)` | temp=0.0 | 9 | -19.211 ± 3.073 | 0.0% (0/1350) |

---

## 4. Reward Design & Documented Bounds

| Env | Do-Nothing Mean | Baseline Controller Mean | Oracle Mean | Improvement over Do-Nothing | Scorer Output Bounds | Step Reward Bounds |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `gridlock` | 0.2294 | 0.4022 | 0.4251 | +0.1957 | `[-0.02 * max_steps, 1.0] (i.e. [-1.2, 1.0] for diff<=5)` | `[-0.05 * 4 * N * max_steps, 6 * N]` |
| `bazaar` | 0.0000 | 0.0000 | 54.3640 | +54.3640 | `[-2000.0, 2000.0] (bounded by total endowment utility)` | `[-500.0, 500.0] (telescoping delta_U)` |
| `beacon` | -18.7500 | -18.7500 | 31.9247 | +50.6747 | `[-(0.25*max_steps + 0.05*N*max_energy), 100.0]` | `[-(0.05*N + 0.25), 22.0*N + 4.0]` |

Verified across `null`, `random`, and `heuristic` policies for `N ∈ {2, 4, 8}` and `difficulty ∈ {1, 3, 5}` in `tests/validation/test_qa_audit.py`.

---

## 5. Sabotage Results

| Sabotage Variant | Status | Catching Test | Healthy Real Envs |
| :--- | :--- | :--- | :--- |
| `scorer_always_1` | CAUGHT | `tests/validation/test_validation_suite.py::test_broken_variants_are_all_caught[scorer_always_1]` | PASS |
| `scorer_always_0` | CAUGHT | `tests/validation/test_validation_suite.py::test_broken_variants_are_all_caught[scorer_always_0]` | PASS |
| `ignore_seed` | CAUGHT | `tests/validation/test_validation_suite.py::test_broken_variants_are_all_caught[ignore_seed]` | PASS |
| `leak_hidden_state` | CAUGHT | `tests/validation/test_validation_suite.py::test_broken_variants_are_all_caught[leak_hidden_state]` | PASS |
| `no_reset` | CAUGHT | `tests/validation/test_validation_suite.py::test_broken_variants_are_all_caught[no_reset]` | PASS |
| `unbounded_reward` | CAUGHT | `tests/validation/test_validation_suite.py::test_broken_variants_are_all_caught[unbounded_reward]` | PASS |

---

## 6. Mutation Testing (`mutmut` on Scorer Code)

- **Baseline run (before mutation tests):** `72 / 122` killed (`50` survived).
- **After adding targeted scorer tests (`tests/validation/test_scorer_mutations.py`):** **`110 / 122` killed** (`12` survived).
- **Survivor Classification (all `12` survivors):**
  - Cosmetic (exception message string literals): `10`
  - Equivalent (`1e-12` vs `2e-12` float epsilon around integer surplus squares): `2`
  - **Logic survivors:** **`0`**

*(Raw mutmut output header: `To apply a mutant on disk:` -> see `audit/phase_8/mutmut_results.txt` and `audit/qa/mutmut_full.json`.)*

---

## 7. Flakiness, Determinism, & Performance

- **Flakiness (20 randomized-order + `PYTHONHASHSEED` runs):** `20/20` runs passed across all `142` unique tests; minimum per-test pass count = `20/20`; flaky tests = `0`.
- **Cross-Process Trajectory Determinism (100 fixed `(seed, action)` trajectories x 3 processes with distinct `PYTHONHASHSEED`, `LC_ALL`, `TZ`):** `100/100` exact SHA-256 matches (`0` mismatches).
- **Device Smoke Determinism (CPU vs Apple Silicon MPS):** `auto_selected_device = mps`; CPU digest `4170309aadc922f5...` == MPS digest `4170309aadc922f5...` (`cpu_mps_match=True`).
- **10,000-Episode Performance (`audit/phase_8/validation_results.json`):** `1969.87` steps/sec over `506653` steps, step latency `p50=0.1712ms`, `p95=0.6815ms`, peak `tracemalloc=1.505 MB`.

---

## 8. Coverage by Module

| Component Group | Covered Lines | Total Lines | Line Coverage |
| :--- | ---: | ---: | ---: |
| `scorer` | 83 | 83 | 100.00% |
| `generator` | 260 | 279 | 93.19% |
| `comm` | 114 | 125 | 91.20% |
| `env_core` | 837 | 857 | 97.67% |

---

## 9. NOT RUN Items & Exact Closure Commands

| Item | Status | Reason | Exact Command to Close |
| :--- | :--- | :--- | :--- |
| CUDA / Colab GPU Training & Determinism | `NOT RUN` | NOT RUN (no CUDA device on arm64 macOS host; run `python audit/colab_gpu_check.py` on CUDA/Colab) | `python audit/colab_gpu_check.py` |
| Docker Build & In-Container Determinism Test | `NOT RUN` | NOT RUN (Docker daemon is not running on host; run `bash audit/docker_check.sh` once Docker Desktop is started) | `bash audit/docker_check.sh` |
| W&B Online Cloud Sync | `NOT RUN` | NOT RUN (offline environment / no WANDB_API_KEY; run `wandb sync wandb/offline-run-*` when logged in) | `wandb sync wandb/offline-run-20261206_034951-zv18xpaa && wandb sync wandb/offline-run-20261206_034956-0f4h1sn4 && wandb sync wandb/offline-run-20261206_035004-ng8b0kvr` |
| Independent Second-Model Mutants Evaluation | `NOT RUN` | No external mutant JSON files present under audit/mutants_independent/ | `.venv/bin/python audit/load_independent_mutants.py` |

---

## 10. Known Limitations (Stated Bluntly)

1. **`GridLockHeuristicPolicy` struggles at Difficulties 4-5 vs `DoNothing`:** Pass rate drops to `220/500` (`44.0%`) at difficulty 4 and `15/500` (`3.0%`) at difficulty 5 because fixed `ew_q > ns_q + 3.0` switching incurs 1-tick all-red clearance penalties under heavy oversaturation, whereas `DoNothing` pays 0 clearance ticks.
2. **`BazaarEnv` Self-Play Policy Collapse (`audit/phase_6` & `audit/phase_7`):** Under a short 16-generation CPU budget without action masking, `bazaar_selfplay` regressed (`before=1.92 -> after=0.00`) and triggered `BILATERAL_CONCENTRATION` (`zero_progress_episode_rate=0.80`).
3. **`BeaconEnv` MAPPO Underperforms Heuristic:** 25 CPU MAPPO updates improved from `-33.54` to `-29.50`, well short of the public-obs heuristic (`+31.92`), because sparse multi-agent quorum coordination requires longer exploration budgets.
4. **Independent Second-Model Mutants Not Yet Populated:** `audit/independent_review_pack.md` and `audit/load_independent_mutants.py` are ready, but `audit/mutants_independent/` awaits outputs generated by an external second model.
5. **CUDA & Docker Unverified Locally:** CUDA (`audit/colab_gpu_check.ipynb`) and Docker (`audit/docker_check.sh`) are `NOT RUN` on this host due to no CUDA GPU and no running Docker daemon.

---

## 11. Artifact SHA-256 Manifest

| Artifact File | SHA-256 |
| :--- | :--- |
| `audit/independent_review_pack.md` | `21c980921a4082154076ee994e33e2a67b77c86b74e8fd61a7794f03acf48251` |
| `audit/qa/bug_table.json` | `7cb41110104da60bc1a2eaa9f7f920f4b0d9ba94fb68e355582a477296be705a` |
| `audit/qa/commands.txt` | `bf473a3c6cf8b62a0755404a53dfa0c9e181712b452530d36c4aa7ec84a28079` |
| `audit/qa/coverage.xml` | `cc37b40477c9db60d1a061695cefc15d4d129c4f90061d5827138d02db536163` |
| `audit/qa/coverage_by_component.json` | `1eb8123b89f2566bdb653177e78ee755ec848d9a50fd62659e41172c6d329a62` |
| `audit/qa/device_smoke.json` | `d514e02c1d5ce67db72ae04f7128e6bba7b0e5dcc5436de18e842428fe8ca27a` |
| `audit/qa/docker_status.json` | `57325068adf756a082503fba23fa2790075d59f64a96fed4c70c0ad022c839cd` |
| `audit/qa/flakiness_20.json` | `0eb5ee181102de047308cb5676826f3c6384f30fb7538ad0073ee5186f1e8800` |
| `audit/qa/git_hash.txt` | `b24e0db79b3b75a0dab6c3c0a3f8e305ec6f3582a9f2ba886781c0ba9d318b6f` |
| `audit/qa/independent_mutants_results.json` | `4a212a88f6482fac7ce0004260f2eb6bf75364cebecc75524da1c53b179c4daa` |
| `audit/qa/junit.xml` | `7ce97c2d096958c2854314db35b4ed6eaf1a03feaff969abd000351e1d912864` |
| `audit/qa/llm_real_results.json` | `3bfdc57fdb776863de20e5c3cba60fe100efd2d632e724bb98f5c531ea5f1a10` |
| `audit/qa/mutmut_full.json` | `9fc84658e7170abeca06eac41bfdd2da4d7367a95e66e00c8a8bcda88ee04a78` |
| `audit/qa/mypy.log` | `522d7b3a15704213950b7053c882b6ddd0c41149631300ce6c1933d21b5971c3` |
| `audit/qa/oracle_500x5_full.json` | `6c60f3f973e0aaf3580b1d6e5f7abc00ce75a341c171f674051e4228b1824a38` |
| `audit/qa/oracle_source_audit.json` | `3671a60a39ce32f2004b32e809a4861b5a022403e2b5107cdbd284aed2d071a8` |
| `audit/qa/pip_freeze.txt` | `547bd2de7a87793c25a9e7b3e640dc93c063b8f82a73c44894288b163618e51e` |
| `audit/qa/pytest.log` | `34b69b48e8702399e0d0a7ecb92ea3e721afbba90e7d3a32bcb198adace21799` |
| `audit/qa/reward_design.json` | `90c220a38b7877cfa0146342ff636b8d8720334c92f7a3dc8958522b6f293d13` |
| `audit/qa/ruff.log` | `82b3e6a6c090a57601d22943bd23fca9218d1031dbe5a7b754092f9a156b4f18` |
| `audit/qa/sabotage_results.json` | `9434f1a08992ad0d8d67ec2e422e3bbf38172913f511aac727d2e963780c0f29` |
| `audit/qa/task1_run.log` | `7f1957897349a65614cd429c6d6853e0905b403bb653d4fad5cdc7b4a036c5ae` |
| `audit/qa/test_hashes_after.log` | `c8db8d8822be3e7b89ad5806c456f6cbeee07fb50bcc8b9a9f9f6a12707aabe9` |
| `audit/qa/test_hashes_before.log` | `c8db8d8822be3e7b89ad5806c456f6cbeee07fb50bcc8b9a9f9f6a12707aabe9` |
| `audit/qa/trajectory_hashes_100.json` | `99ccb4128b19eee0fa3ef8688b2727676da85683946b734058962fd2da955086` |
| `audit/qa/wandb_status.json` | `f5e6e0c106ee06eaaf5b5984bc270c9e663fec2078fb714754c50c09b32d0e57` |
| `audit/test_hashes.txt` | `fe7fe8acaa8d1a349ee671ff0ff712ed9431aa1cfb38ce11456d8b31fd45b9df` |

---

Tests run: 142. Passed: 142. Failed: 0. Skipped: 0. Not run: 4. Tests modified after hash snapshot: 0. Bugs found: 4 (fixed: 4). Critical bugs: 0.
