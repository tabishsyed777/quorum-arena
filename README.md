# QuorumArena

**Verifiable multi-agent RL environments (cooperative, competitive, and mixed-motive) built for both classical RL (PettingZoo + PyTorch MAPPO) and LLM tool-calling agents.**

Every score comes exclusively from the engine's authoritative state (`Scorer`), separated cleanly from training rewards (`RewardMode`), with cross-process deterministic replay (`SHA-256`) and full `N ∈ [2, 16]` scaling.

---

## Demos

| `GridLockEnv` (Cooperative Traffic) | `BazaarEnv` (Mixed-Motive Trading) | `BeaconEnv` (Quorum Search) |
| :---: | :---: | :---: |
| ![GridLock Demo](docs/assets/gridlock_demo.gif) | ![Bazaar Demo](docs/assets/bazaar_demo.gif) | ![Beacon Demo](docs/assets/beacon_demo.gif) |

---

## 30-Second Quickstart

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev,logging]"
.venv/bin/python -m pytest -q
```

### Classical RL (PettingZoo Parallel / AEC)
```python
from quorum_arena.envs import GridLockEnv
from quorum_arena.wrappers import QuorumParallelEnv

pz_env = QuorumParallelEnv(GridLockEnv(), default_seed=42, default_difficulty=3, default_num_agents=4)
obs, infos = pz_env.reset(seed=42)
while pz_env.agents:
    actions = {a: pz_env.action_space(a).sample() for a in pz_env.agents}
    obs, rewards, terms, truncs, infos = pz_env.step(actions)
score = pz_env.unwrapped_quorum.get_score()
```

### LLM Agent Tool-Call Loop
```python
from quorum_arena.envs import BeaconEnv
from quorum_arena.policies import LLMPolicy, RuleGuidedToolLLMClient

env = BeaconEnv()
obs, infos = env.reset(seed=7, difficulty=2, num_agents=4)
client = RuleGuidedToolLLMClient()  # or OpenAICompatibleLLMClient(model="gpt-4o-mini")
policies = {a: LLMPolicy(env, client) for a in env.agent_ids}
for a, p in policies.items():
    p.reset(a, env.get_public_state())
while not env.is_done:
    out = env.step({a: policies[a].act(obs[a], env.action_space(a), infos[a]) for a in env.agent_ids})
    obs, infos = out.observations, out.infos
print(env.get_score())
```

---

## Architecture

```text
BaseMultiAgentEnv (PCG64 RNG + Lifecycle Guards + RewardMode Mixer)
   ├── CommChannel (enabled switch, topology, bandwidth/byte cap, noise)
   ├── Scorer (reads private EngineState ONLY -> verifiable ScoreBreakdown)
   ├── ReplayLogger / ReplayPlayer (canonical JSONL + SHA-256 verification)
   └── Wrappers: QuorumParallelEnv | QuorumAECEnv | TextEnvAdapter (LLM tools)
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [reports/REPORT.md](reports/REPORT.md) for full details.

---

## Benchmark Results (Audit-Verified from `audit/`)

### 500 Seeds x 5 Difficulties (2,500 episodes/env)

| Environment | Public-Obs Oracle (95% CI) | Δ vs Env Baseline | Do-Nothing (100x5) | Random (100x5) |
| :--- | ---: | ---: | ---: | ---: |
| `gridlock` | 0.425 ± 0.011 | +0.023 | 0.229 | 0.344 |
| `bazaar` | 54.364 ± 0.701 | +54.364 | 0.000 | 4.692 |
| `beacon` | 31.925 ± 0.708 | +50.675 | -18.750 | -22.660 |

### Verification & Performance Summary
- **Tests:** `113/113` passing (`94.06%` line coverage), `20/20` randomized-order runs passing
- **Mutation Testing (`mutmut`):** `110/122` killed, `0` logic survivors (`10` cosmetic, `2` equivalent)
- **Throughput (10,000 episodes):** `1969.87` steps/sec (`p50=0.1712ms`, peak traced memory `1.505 MB`)

## License

MIT — see [LICENSE](LICENSE).
