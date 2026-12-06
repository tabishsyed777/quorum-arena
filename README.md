# QuorumArena

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![PettingZoo](https://img.shields.io/badge/PettingZoo-Parallel%20%26%20AEC-brightgreen.svg)](https://pettingzoo.farama.org/)
[![Tests](https://img.shields.io/badge/tests-142%2F142%20passing-brightgreen.svg)](audit/RESULTS.md)
[![Scorer Coverage](https://img.shields.io/badge/scorer%20coverage-100%25-brightgreen.svg)](audit/RESULTS.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**QuorumArena** is an open-source suite of deterministic, verifiable multi-agent reinforcement learning (MARL) environments spanning **cooperative** (`GridLockEnv`, `BeaconEnv`) and **competitive / mixed-motive** (`BazaarEnv`) domains, built so classical RL policies (PettingZoo + PyTorch IPPO/MAPPO/self-play) and LLM tool-calling agents (Ollama / OpenAI-compatible APIs) run on the exact same transition engine.

---

## Live Environment Rollout Demos

| `GridLockEnv` (Cooperative Traffic) | `BazaarEnv` (Mixed-Motive Trading) | `BeaconEnv` (Quorum Search) |
| :---: | :---: | :---: |
| ![GridLock Demo](docs/assets/gridlock_demo.gif) | ![Bazaar Demo](docs/assets/bazaar_demo.gif) | ![Beacon Demo](docs/assets/beacon_demo.gif) |

---

## Why QuorumArena?

1. **Verifiable Engine-Only Scoring:** All benchmark scores are computed exclusively by a `Scorer` reading private internal engine state (`TrafficEngineState`, `SettlementLedger`, `BeaconEngineState`). Agent outputs and `CommChannel` messages can never fabricate trades, alter scores, or leak ground truth.
2. **Strict Reward vs. Score Separation:** `RewardMode` (`TEAM`, `INDIVIDUAL`, `MIXED`, `BASELINE_DELTA`) controls only the step-level RL optimization signal, leaving `ScoreBreakdown` invariant across reward-shaping ablations.
3. **Cross-Process Bitwise Determinism:** Isolated `PCG64` RNG streams (`make_rng`) and canonical JSON SHA-256 trajectory digests (`ReplayLogger` / `ReplayPlayer`) reproduce identically across fresh processes, `PYTHONHASHSEED`, locales, and timezones (`100/100` verified).
4. **Unified Classical RL + LLM Interface:** Every environment scales across `N in [2, 16]` agents and difficulties `1-5`, exposing PettingZoo `ParallelEnv` & `AECEnv` wrappers alongside `TextEnvAdapter` for JSON/tool-calling LLMs.

---

## Architecture

```mermaid
flowchart LR
    Agent["Classical RL (PPO) / LLM (Tool Loop)"] -->|"Actions + Optional Comm"| Adapter["QuorumParallelEnv / QuorumAECEnv / TextEnvAdapter"]
    Adapter --> Engine["BaseMultiAgentEnv (PCG64 RNG + Lifecycle Guards)"]
    Engine -->|"Bandwidth & Topology Limits"| Comm["CommChannel (enabled switch, noise, latency)"]
    Engine -->|"Step Rewards (RewardMode)"| Adapter
    Engine -->|"Authoritative State Only"| Scorer["Scorer -> ScoreBreakdown"]
    Engine -->|"Canonical JSONL"| Replay["ReplayLogger / ReplayPlayer (SHA-256)"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [reports/REPORT.md](reports/REPORT.md), and the full QA audit in [audit/RESULTS.md](audit/RESULTS.md).

---

## Environments

| Environment | Type | Agents (`N`) | Partial Observability | Communication | Authoritative Scorer |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`GridLockEnv`** | Cooperative Traffic Control | `2-16` | Local queues, immediate downstream occupancy, phase timer | Neighbor-only graph topology | Throughput rate - `0.02 * mean_delay`, anchored vs `FixedTimeController` & `DoNothing` |
| **`BazaarEnv`** | Competitive / Mixed-Motive Negotiation | `2-16` | Private concave valuations, public order book (`8` slots) | All-to-all cheap talk chat | Realized surplus from atomic `SettlementLedger`, total welfare, Jain fairness |
| **`BeaconEnv`** | Cooperative Search & Quorum Delivery | `2-16` | Ego-centric `5x5` crop masked by sensing range `R` | Configurable `enabled` ablation switch & spatial range | Delivered target value - time cost - energy cost |

---

## 30-Second Quickstart

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev,logging]"
.venv/bin/python -m pytest -q
```

### 1. Classical RL (PettingZoo Parallel / AEC)
```python
from quorum_arena.envs import GridLockEnv
from quorum_arena.wrappers import QuorumParallelEnv

pz_env = QuorumParallelEnv(GridLockEnv(), default_seed=42, default_difficulty=3, default_num_agents=4)
obs, infos = pz_env.reset(seed=42)
while pz_env.agents:
    actions = {a: pz_env.action_space(a).sample() for a in pz_env.agents}
    obs, rewards, terms, truncs, infos = pz_env.step(actions)
print(pz_env.unwrapped_quorum.get_score())
```

### 2. Real LLM Tool-Calling Agents (Local Ollama or OpenAI-Compatible Endpoint)
```python
from quorum_arena.envs import BeaconEnv
from quorum_arena.policies import LLMPolicy, OpenAICompatibleLLMClient

env = BeaconEnv()
obs, infos = env.reset(seed=1, difficulty=1, num_agents=2)
client = OpenAICompatibleLLMClient(
    model="qwen2.5:3b",
    base_url="http://localhost:11434/v1/chat/completions",
    temperature=0.0,
    json_mode=True,
)
policies = {a: LLMPolicy(env, client, compact=True) for a in env.agent_ids}
for a, p in policies.items():
    p.reset(a, env.get_public_state())
while not env.is_done:
    out = env.step({a: policies[a].act(obs[a], env.action_space(a), infos[a]) for a in env.agent_ids})
    obs, infos = out.observations, out.infos
print(env.get_score())
```

### 3. Training, Evaluation, & Full Audit Pipeline
```bash
.venv/bin/python scripts/run_eval.py                 # Phase 5 baseline & Elo evaluation
WANDB_MODE=offline .venv/bin/python scripts/run_train.py  # MAPPO + Bazaar self-play + curriculum
.venv/bin/python scripts/run_ablations.py            # Paired ablations (a-e) + exploit audit
PKG=quorumarena N=500 EPISODES=10000 bash audit/quality.sh  # Full QA verification suite
```

---

## Audit-Verified Benchmark Results

### 500 Seeds x 5 Difficulties (2,500 Episodes per Policy/Env)

![500x5 Oracle vs Baselines](docs/assets/oracle_vs_baselines_500x5.png)

| Environment | Public-Obs Oracle Mean [95% CI] | Oracle Success Rate | Do-Nothing Mean | Random Mean | Oracle Delta vs Do-Nothing |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `gridlock` | 0.425 [0.414, 0.437] | 1711/2500 (68.4%) | 0.229 | 0.342 | +0.196 |
| `bazaar` | 54.364 [53.663, 55.065] | 2500/2500 (100.0%) | 0.000 | 5.197 | +54.364 |
| `beacon` | 31.925 [31.217, 32.632] | 2337/2500 (93.5%) | -18.750 | -22.160 | +50.675 |

### Training (Reloaded Checkpoints) & Paired Ablations

![Training and Ablations](docs/assets/training_and_ablations.png)

| Environment | Algorithm | Before Reload (95% CI) | After Reload (95% CI) | Delta (After - Before) |
| :--- | :--- | ---: | ---: | ---: |
| `gridlock` | `mappo` | 0.217 ± 0.146 | 0.338 ± 0.136 | +0.1209 |
| `beacon` | `mappo` | -33.538 ± 2.588 | -29.504 ± 4.441 | +4.0340 |
| `bazaar` | `selfplay_pbt` | 1.920 ± 1.616 | 0.000 ± 0.000 | -1.9200 |

*Honest findings:* `GridLockEnv` MAPPO improved (`+0.1209`) and `BeaconEnv` MAPPO improved (`+4.0340`), while short-budget `BazaarEnv` self-play regressed (`-1.9200`) due to collapsing to `PASS` / concentrated bilateral trades (`audit/phase_7/exploit_audit.json`).

### Real Local LLM (`qwen2.5:3b`, temp=0.0) vs Offline `[STUB]`

![Real LLM vs Stub](docs/assets/llm_real_vs_stub.png)

| Environment | Real `Ollama qwen2.5:3b` (9 eps, 95% CI) | Invalid Call Rate | `RuleGuidedToolLLMClient [STUB]` (25 eps) |
| :--- | ---: | ---: | ---: |
| `gridlock` | +0.481 [+0.427, +0.535] | 5/900 (0.6%) | +0.391 |
| `bazaar` | +0.000 [+0.000, +0.000] | 0/486 (0.0%) | +0.000 |
| `beacon` | -19.211 [-22.284, -16.138] | 0/1350 (0.0%) | -7.350 |

### Verification, Coverage, & Scorer Mutation Testing

![Verification Summary](docs/assets/verification_summary.png)

- **Test Suite:** `142/142` passing (`20/20` randomized-order + `PYTHONHASHSEED` runs with `0` flaky tests)
- **Component Coverage:** `scorer` `100.00%`, `env_core` `97.67%`, `generator` `93.19%`, `comm` `91.20%`
- **Mutation Testing (`mutmut`):** `110/122` scorer mutants killed (`10` cosmetic, `2` equivalent, **`0` logic survivors**)
- **Throughput (10,000 episodes):** `1969.87` steps/sec (`p50=0.1712ms`, `p95=0.6815ms`, peak `tracemalloc=1.505 MB`)
- **Items Marked `NOT RUN` on Host:** CUDA Colab check (`audit/colab_gpu_check.py`), Docker check (`audit/docker_check.sh` — daemon unavailable), W&B cloud sync (`wandb sync wandb/offline-run-*`), and independent second-model mutants (`audit/load_independent_mutants.py`).

---

## Repository Layout

```text
quorum-arena/
├── src/quorum_arena/
│   ├── core/        # BaseMultiAgentEnv, Scenario, CommChannel, Scorer, ReplayLogger, Evaluator
│   ├── wrappers/    # QuorumParallelEnv, make_aec_env, TextEnvAdapter
│   ├── envs/        # gridlock/, bazaar/, beacon/
│   ├── policies/    # NullPolicy, RandomPolicy, HeuristicPolicies, PPONetworks, LLMPolicy
│   ├── training/    # MAPPO/IPPO trainer, Bazaar population self-play, checkpointing
│   └── eval/        # CI/Elo/exploitability metrics, paired ablations, exploit auditor
├── configs/         # YAML environment, training, and evaluation configs
├── scripts/         # Eval, training, ablations, validation, GIF & chart renderers
├── tests/           # Unit, env (15+ each), policy/training, and validation/mutation tests
├── audit/           # Quality runner, Colab GPU check, Docker check, RESULTS.md, raw QA logs
└── reports/         # Programmatically generated arXiv-style REPORT.md
```

## License

MIT — see [LICENSE](LICENSE).
