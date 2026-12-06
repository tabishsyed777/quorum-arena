# QuorumArena: Verifiable Multi-Agent Reinforcement Learning Environments for Classical RL and LLM Agents

*Technical Report — All empirical values programmatically compiled from `audit/` artifacts (commit `702e59e8`).*

## Abstract

**QuorumArena** is an open-source benchmark suite of multi-agent reinforcement learning (MARL) environments spanning cooperative traffic control (`GridLockEnv`), competitive/mixed-motive negotiation (`BazaarEnv`), and partially observable cooperative search and extraction (`BeaconEnv`). Every environment enforces engine-authoritative verifiable scoring (`Scorer`), separates RL optimization rewards (`reward_individual`, `reward_team`) from benchmark ground truth (`ScoreBreakdown`), supports `N ∈ [2, 16]` agents with bandwidth-limited communication (`CommChannel`), and exposes dual PettingZoo (`ParallelEnv` / `AECEnv`) and LLM tool-calling (`TextEnvAdapter`) interfaces on the identical transition engine.

---

## 1. Motivation & Design Principles

Multi-agent benchmarks frequently suffer from three methodological pitfalls: (i) coupling shaped training rewards with evaluation metrics, (ii) allowing LLM or policy outputs to self-report or leak ground truth, and (iii) inconsistent interfaces between classical RL and LLM agents. QuorumArena resolves these by:

1. **Verifiable Engine-Only Scoring:** `Scorer.score(engine_state, scenario)` computes `ScoreBreakdown` strictly from authoritative internal state (traffic exit queues, atomic trade settlement ledger, delivered beacon registry). Agent messages on `CommChannel` cannot mutate state or scores.
2. **Reward vs. Score Separation:** `RewardMode` (`TEAM`, `INDIVIDUAL`, `MIXED`, `BASELINE_DELTA`) controls only the RL training reward scalar emitted per step, leaving `ScoreBreakdown` invariant for fair ablations.
3. **Cross-Process Bitwise Determinism:** Isolated `PCG64` RNG streams (`make_rng`) and canonical JSON SHA-256 trajectory digests (`ReplayLogger` / `ReplayPlayer`) yield identical hashes across fresh subprocesses and `PYTHONHASHSEED` values.

---

## 2. Environment Designs

- **`GridLockEnv` (Cooperative Traffic Control):** `N ∈ [2, 16]` signalized intersections on a procedural directed grid with difficulty-scaled demand surges, internal link spillback, and timed capacity incidents. Observations are strictly local queues, immediate downstream occupancy, phase timers, and neighbor-only `CommChannel` messages. Performance is anchored against deterministic `FixedTimeController` and `DoNothingController` baselines.
- **`BazaarEnv` (Competitive & Mixed-Motive Negotiation):** `N ∈ [2, 16]` traders exchange `K = 4` discrete goods with private concave diminishing valuations (plus difficulty ≥ 3 complement synergies) via a synchronous double-auction order book and optional cheap-talk chat. `SettlementLedger` enforces atomic escrow; `solver.py` provides an exact `scipy.optimize.milp` social-welfare reference optimum and a myopic best-response oracle.
- **`BeaconEnv` (Cooperative Search & Quorum Delivery):** `N ∈ [2, 16]` agents explore connected 2D obstacle grids with ego-centric sensing range `R`, energy/time costs, heavy quorum beacons requiring `>= 2` co-located agents, and an explicit `CommConfig.enabled` ablation switch.

---

## 3. Baseline Evaluation Results (`audit/phase_5/eval_results.json`)

Evaluated across `10` seeds x `5` difficulties (`50` episodes per policy/env; `25` episodes for `llm_tool_loop_sim`), reporting immediate do-nothing (`NullPolicy`) score and improvement over it separately:

| Environment | Policy | Episodes | Score (Mean ± 95% CI) | Do-Nothing Score | Δ over Do-Nothing (95% CI) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `gridlock` | `null_donothing` | 50 | 0.230 ± 0.015 | 0.230 | 0.000 ± 0.000 |
| `gridlock` | `random` | 50 | 0.321 ± 0.081 | 0.230 | 0.092 ± 0.071 |
| `gridlock` | `heuristic_public` | 50 | 0.420 ± 0.083 | 0.230 | 0.190 ± 0.073 |
| `gridlock` | `llm_tool_loop_sim` | 25 | 0.391 ± 0.134 | 0.238 | 0.153 ± 0.120 |
| `bazaar` | `null_donothing` | 50 | 0.000 ± 0.000 | 0.000 | 0.000 ± 0.000 |
| `bazaar` | `random` | 50 | 6.520 ± 5.426 | 0.000 | 6.520 ± 5.426 |
| `bazaar` | `heuristic_public` | 50 | 54.280 ± 5.793 | 0.000 | 54.280 ± 5.793 |
| `bazaar` | `llm_tool_loop_sim` | 25 | 0.000 ± 0.000 | 0.000 | 0.000 ± 0.000 |
| `beacon` | `null_donothing` | 50 | -18.750 ± 1.015 | -18.750 | 0.000 ± 0.000 |
| `beacon` | `random` | 50 | -20.360 ± 2.388 | -18.750 | -1.610 ± 2.470 |
| `beacon` | `heuristic_public` | 50 | 33.110 ± 4.750 | -18.750 | 51.860 ± 4.631 |
| `beacon` | `llm_tool_loop_sim` | 25 | -7.350 ± 6.127 | -18.750 | 11.400 ± 5.313 |

**BazaarEnv Competitive Metrics (difficulty 2, N=4):**
- Pairwise Elo ratings: `heuristic = 1191.0`, `random = 940.6`, `null = 868.4`
- Win rates: `heuristic = 1.000`, `random = 0.325`, `null = 0.175`
- Exploitability proxy (best-responder surplus gap): against `RandomPolicy` = `36.467 ± 21.517`; against `BazaarHeuristicPolicy` = `-3.467 ± 6.240`.

---

## 4. Training & Reloaded Checkpoint Evaluation (`audit/phase_6/training_results.json`)

Every training run saved both its step-0 (`before`) and post-training (`after`) checkpoints to disk, **reloaded them cleanly**, and evaluated both on identical held-out seeds (`500..504` x difficulties `1..5`, `25` episodes each):

| Environment | Algorithm | Before Reload (95% CI) | After Reload (95% CI) | Δ (After - Before) |
| :--- | :--- | ---: | ---: | ---: |
| `gridlock` | `mappo` | 0.217 ± 0.146 | 0.338 ± 0.136 | +0.1209 |
| `beacon` | `mappo` | -33.538 ± 2.588 | -29.504 ± 4.441 | +4.0340 |
| `bazaar` | `selfplay_pbt` | 1.920 ± 1.616 | 0.000 ± 0.000 | -1.9200 |

**Honest Training Findings:**
- `GridLockEnv` MAPPO improved strongly (`+0.1209`), learning queue-responsive phase switching.
- `BeaconEnv` MAPPO improved (`+4.0340`) by reducing unnecessary movement energy waste, though 25 CPU updates are insufficient to solve long-horizon multi-agent search & quorum coordination from sparse rewards (trailing the heuristic `+31.92`).
- `BazaarEnv` population self-play (`bazaar_selfplay`) **regressed (`-1.9200`)** under greedy deterministic evaluation because an un-shaped RL policy in a 74-action combinatorial market collapsed toward risk-averse `PASS` / narrow bilateral actions (see Exploit Audit below).

---

## 5. Ablations & Exploit Audit (`audit/phase_7/`)

### 5.1 Paired Multi-Seed Ablations (3 seeds per configuration)

| Ablation | Variant A | Variant B | Mean A | Mean B | Paired Δ (A - B) [95% CI] | p-value |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| (a) Communication | `comm_on` | `comm_off` | 34.542 | 31.316 | +3.227 [-7.554, 14.007] | 0.3267 |
| (b) Reward Mode (`GridLock`) | `team_reward` | `individual_reward` | 0.304 | 0.342 | -0.038 [-0.268, 0.192] | 0.5503 |
| (c) Difficulty Schedule | `curriculum_1_to_5` | `fixed_diff_3` | 0.304 | 0.189 | +0.115 [-0.295, 0.525] | 0.3516 |
| (e) Sensing Range (`Beacon`) | `sense_range_2` | `sense_range_1` | 34.992 | 25.237 | +9.756 [0.775, 18.736] | 0.0429 |

### 5.2 Agent Count Scaling (Ablation d, 3 seed blocks x difficulties 2 & 4)

| Agents `N` | `GridLockEnv` Score | `BazaarEnv` Welfare | `BeaconEnv` Score |
| ---: | ---: | ---: | ---: |
| 2 | 0.576 | 11.56 | 26.38 |
| 4 | 0.446 | 47.39 | 34.73 |
| 8 | 0.323 | 109.89 | 25.36 |
| 16 | 0.179 | 217.50 | 9.54 |

*Observation range (e) across all 3 tested radii on `BeaconEnv`:* `R=1` mean = `25.24`, `R=2` mean = `34.99`, `R=3` mean = `33.75`.

### 5.3 Trained-Policy Exploit & Pathology Audit (`audit/phase_7/exploit_audit.json`)

| Checkpoint | Env | Entropy (bits) | Dom. Action Frac | No-Op Frac | Osc. Loop Rate | Zero-Progress Rate | Bilateral Conc. | Flags |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `gridlock_mappo_after` | `gridlock` | 0.996 | 0.535 | 0.465 | 0.000 | 0.00 | 0.00 | `NONE` |
| `beacon_mappo_after` | `beacon` | 1.550 | 0.663 | 0.005 | 0.300 | 0.20 | 0.00 | `NONE` |
| `bazaar_selfplay_after` | `bazaar` | 0.692 | 0.870 | 0.000 | 0.000 | 0.80 | 1.00 | `BILATERAL_CONCENTRATION` |

**Analysis:** `bazaar_selfplay_after` triggered `BILATERAL_CONCENTRATION` (`1.00`, `zero_progress_episode_rate = 0.80`): under short-budget PPO self-play without action-masking or imitation warm-start, the policy converged on repeating a single order slot/type, yielding trades in only 20% of episodes and concentrated bilateral pairings when trades did cross.

---

## 6. Validation, Mutation Testing, & Performance (`audit/phase_8/`)

### 6.1 Large-Scale Oracle Verification (500 seeds x 5 difficulties = 2,500 episodes/env)

| Environment | Episodes | Public-Obs Oracle (95% CI) | Δ vs Env Baseline | Null (100x5) | Random (100x5) | Wall Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gridlock` | 2500 | 0.425 ± 0.011 | +0.023 | 0.229 | 0.344 | 13.74s |
| `bazaar` | 2500 | 54.364 ± 0.701 | +54.364 | 0.000 | 4.692 | 10.23s |
| `beacon` | 2500 | 31.925 ± 0.708 | +50.675 | -18.750 | -22.660 | 15.25s |

### 6.2 Scorer Mutation Testing (`mutmut`) & Invariants
- **Test suite:** `113/113` passed, `ruff` exit `0`, `mypy --strict` exit `0`, line coverage `94.06%`, `tests/` SHA-256 modifications = `0`.
- **Randomized test order:** `20/20` runs passed (`--randomly-seed=1..20`), 0 flaky tests.
- **Scorer false-accept / false-reject:** `0/30` false accepts and `0/30` false rejects on every environment.
- **Broken-variant detection:** All 6 broken variants (`scorer_always_1`, `scorer_always_0`, `ignore_seed`, `leak_hidden_state`, `no_reset`, `unbounded_reward`) caught.
- **Mutation testing (`mutmut` on all 4 scorer modules):** `110/122` killed; `12` survivors classified as `10` cosmetic (error strings), `2` equivalent (`1e-12` epsilon around integer sums), and **`0` logic survivors**.
- **10,000-Episode Performance Benchmark:** `506653` steps in `257.201s` (`1969.87` steps/sec, `38.88` eps/sec; step latency `p50=0.1712ms`, `p95=0.6815ms`, `p99=1.3829ms`; peak `tracemalloc` = `1.505 MB`).
- **Backend Determinism:** CPU cross-process (`PYTHONHASHSEED` `0`, `1`, `424242`, `77777`) PASSED; **GPU CUDA backend: `NOT RUN (no NVIDIA CUDA device on arm64 macOS host)`**.

---

## 7. Limitations & Future Work

1. **Short Local PPO Budgets & Bazaar Exploration:** On 6-core CPU budgets (25 MAPPO updates / 16 self-play generations), `BeaconEnv` MAPPO and `BazaarEnv` self-play underperform domain heuristics. Action masking over invalid bids/asks in `BazaarEnv` and longer GPU runs (24GB GPU / Colab configs provided) are natural next steps.
2. **Live External LLM API Benchmark:** `OpenAICompatibleLLMClient` is implemented and tested at the tool-loop boundary, while live remote API evaluation is marked **NOT RUN** (no external API credentials configured in offline sandbox); offline runs used `RuleGuidedToolLLMClient`.
3. **CUDA Backend Verification:** CUDA execution path is implemented via `select_device("auto")` but **NOT RUN** on the arm64 macOS development host.
