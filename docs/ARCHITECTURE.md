# QuorumArena — System Architecture (Phase 0)

> **Status:** Phase 0 Architecture Specification (no implementation code).  
> **Target Runtime:** Python 3.11, PettingZoo (`ParallelEnv` & `AECEnv`), PyTorch, Gymnasium spaces, LLM message/tool loop.

---

## 1. Design Philosophy & Core Invariants

**QuorumArena** is a benchmark suite of verifiable multi-agent reinforcement learning (MARL) environments spanning **cooperative** (`GridLockEnv`, `BeaconEnv`) and **competitive / mixed-motive** (`BazaarEnv`) settings, designed so both classical RL policies (IPPO, MAPPO, self-play) and LLM agents (tool calls + structured text) operate on the exact same underlying transition engine.

### Core Architectural Invariants
1. **Engine-Authoritative Verifiable Scoring:** All scores are computed exclusively by a `Scorer` reading the game engine's private/internal state (e.g., settled trade ledger, vehicle exit queue, delivered target registry). Agent outputs, chat messages, or self-reported claims never influence `Score`.
2. **Strict Separation of `reward_individual`, `reward_team`, and `score`:**
   - **`reward_individual`** ($r_i^{\text{ind}}$): Agent-local shaping or personal payoff signal.
   - **`reward_team`** ($r^{\text{team}}$): Collective system objective signal shared across all agents.
   - **`rewards[agent_id]`** (RL emission): Configurable convex/structured combination selected by `RewardMode` (`TEAM`, `INDIVIDUAL`, `MIXED(alpha)`, `BASELINE_DELTA`), used solely for policy optimization.
   - **`Score`** (`ScoreBreakdown`): Un-shaped, non-hackable, episode-level (or step-auditable) evaluation ground truth emitted by `Scorer.score(state)`. Keeping rewards separate from score enables reward-shaping ablations (Phase 7b) without corrupting benchmark evaluation, and prevents Goodhart's law / reward-hacking conflation.
3. **Cross-Process Bitwise Determinism:** Every environment uses an isolated `np.random.Generator(PCG64(seed))` and deterministic sub-streams via `SeedSequence`. Iteration over agents/entities always uses canonical sorted IDs (`agent_00`..`agent_15`). Trajectory hashing uses canonical JSON (`sort_keys=True`, fixed integer/float formatting) so `SHA-256` digests match across fresh processes, `PYTHONHASHSEED` values, and CPU/GPU backends.
4. **Uniform `N ∈ [2, 16]` Scaling & Partial Observability:** All environments parameterize `num_agents` in `[2, 16]`, restrict each agent's observation to local state + received messages, and expose an explicit `CommChannel` with configurable bandwidth, topology, noise, and an `enabled` ablation switch.
5. **Dual Classical RL + LLM Interface:** Core environments implement a unified synchronous engine (`BaseMultiAgentEnv`), wrapped without logic duplication into:
   - PettingZoo `ParallelEnv` (simultaneous stepping)
   - PettingZoo `AECEnv` (deterministic sequential turn stepping)
   - `TextEnvAdapter` (natural-language/JSON observation renderer + strict schema tool parser for LLM agents)

---

## 2. Repository Folder Tree

```text
quorum-arena/
├── pyproject.toml                  # Python 3.11, ruff, mypy, pytest, hypothesis, deps
├── Dockerfile                      # Reproducible CPU/GPU container image
├── LICENSE                         # Apache-2.0 / MIT
├── CONTRIBUTING.md                 # Contribution, determinism & test audit standards
├── README.md                       # Pitch, quickstart, architecture, results, GIFs
├── .github/
│   └── workflows/
│       └── ci.yml                  # Python 3.11 lint, mypy, unit + validation suites
├── configs/
│   ├── envs/
│   │   ├── gridlock.yaml           # GridLockEnv default & difficulty presets
│   │   ├── bazaar.yaml             # BazaarEnv default & difficulty presets
│   │   └── beacon.yaml             # BeaconEnv default & difficulty presets
│   ├── train/
│   │   ├── mappo_gridlock.yaml     # Parameter-shared MAPPO + curriculum
│   │   ├── mappo_beacon.yaml       # Parameter-shared MAPPO + curriculum
│   │   └── selfplay_bazaar.yaml    # Population-based self-play config
│   └── eval/
│       └── benchmark.yaml          # Standard N-seed x 5-difficulty evaluation suite
├── docs/
│   └── ARCHITECTURE.md             # Phase 0 specification (this document)
├── src/
│   └── quorum_arena/
│       ├── __init__.py
│       ├── core/
│       │   ├── __init__.py
│       │   ├── types.py            # AgentID, StepOutput, RewardMode, ScoreBreakdown
│       │   ├── scenario.py         # Scenario, ScenarioGenerator, SeedStream
│       │   ├── comm.py             # CommChannel, CommConfig, Message, Topology
│       │   ├── scorer.py           # Scorer protocol & verification utilities
│       │   ├── replay.py           # ReplayLogger, ReplayPlayer, canonical SHA-256 hash
│       │   ├── base_env.py         # BaseMultiAgentEnv abstract engine
│       │   └── evaluator.py        # Evaluator, Policy protocol, CI/Elo/exploitability
│       ├── wrappers/
│       │   ├── __init__.py
│       │   ├── pettingzoo_parallel.py  # PettingZoo ParallelEnv adapter
│       │   ├── pettingzoo_aec.py       # PettingZoo AECEnv adapter
│       │   └── text_interface.py       # LLM observation/tool-call adapter
│       ├── envs/
│       │   ├── __init__.py
│       │   ├── gridlock/
│       │   │   ├── __init__.py
│       │   │   ├── scenario.py     # Grid topology, demand trace, incident generator
│       │   │   ├── engine.py       # Microscopic/mesoscopic queue & phase simulator
│       │   │   ├── scorer.py       # Throughput & fixed-time-normalized delay scorer
│       │   │   ├── baseline.py     # FixedTimeController & DoNothingController
│       │   │   └── env.py          # GridLockEnv(BaseMultiAgentEnv)
│       │   ├── bazaar/
│       │   │   ├── __init__.py
│       │   │   ├── scenario.py     # Endowments & private valuation curve generator
│       │   │   ├── ledger.py       # Atomic escrow, order book & settlement ledger
│       │   │   ├── scorer.py       # Realized surplus, welfare & fairness scorer
│       │   │   ├── solver.py       # Reference equilibrium / best-response solver
│       │   │   └── env.py          # BazaarEnv(BaseMultiAgentEnv)
│       │   └── beacon/
│       │       ├── __init__.py
│       │       ├── scenario.py     # Procedural obstacle map, beacons, depots generator
│       │       ├── engine.py       # Grid movement, FOV sensing, energy & quorum pickup
│       │       ├── scorer.py       # Delivery value minus time & energy scorer
│       │       └── env.py          # BeaconEnv(BaseMultiAgentEnv)
│       ├── policies/
│       │   ├── __init__.py
│       │   ├── base.py             # Policy interface + stateless/stateful helpers
│       │   ├── random_policy.py    # Seeded uniform random & null/do-nothing policies
│       │   ├── heuristic.py        # Public-observation heuristic/oracle baselines
│       │   ├── ppo_networks.py     # Actor-critic MLPs/GRUs (IPPO & MAPPO)
│       │   └── llm_policy.py       # Tool-calling LLM agent loop + schema validator
│       ├── training/
│       │   ├── __init__.py
│       │   ├── ppo_trainer.py      # IPPO / MAPPO with parameter sharing & curriculum
│       │   ├── selfplay.py         # Population-based self-play & Elo matchmaking
│       │   └── checkpoint.py       # Deterministic checkpoint save/reload & W&B logger
│       └── eval/
│           ├── __init__.py
│           ├── metrics.py          # Bootstrap CIs, Elo, exploitability proxy, baselines
│           ├── ablations.py        # Paired multi-seed ablation runner
│           └── audit_exploits.py   # Degenerate/collusion/stalling/farming detectors
├── scripts/
│   ├── run_eval.py                 # Run benchmark evaluation & emit raw artifacts
│   ├── run_train.py                # Entry point for MAPPO / self-play training
│   ├── run_ablations.py            # Phase 7 ablation matrix runner
│   ├── run_validation.py           # Phase 8 validation & broken-variant suite
│   ├── generate_audit_report.py    # Deterministic script computing metrics from audit/
│   └── render_gifs.py              # Trajectory replay to GIF visualizer
├── tests/
│   ├── unit/                       # Core, CommChannel, Replay, Scorer, Lifecycle tests
│   ├── envs/                       # GridLockEnv, BazaarEnv, BeaconEnv tests (15+ each)
│   ├── policies/                   # Baselines, IPPO/MAPPO, LLM loop tests
│   └── validation/                 # Oracle, null, 30+30 scorer, broken-variant, perf
├── audit/                          # Generated verification artifacts (logs, XML, hashes)
│   └── phase_N/
└── reports/                        # Generated markdown/LaTeX arXiv-style report
```

---

## 3. Text Class Diagram

```text
+-----------------------------------------------------------------------------+
|                                CORE LAYER                                   |
+-----------------------------------------------------------------------------+
|                                                                             |
|  +-----------------------+          +------------------------------------+  |
|  | Scenario              |          | ScenarioGenerator (ABC)            |  |
|  |-----------------------|          |------------------------------------|  |
|  | + seed: int           |<---------+ + generate(seed, difficulty,       |  |
|  | + difficulty: int(1-5)|  creates |     num_agents) -> Scenario        |  |
|  | + num_agents: int     |          | + config_hash() -> str             |  |
|  | + params: Mapping     |          +------------------------------------+  |
|  +-----------+-----------+                                                  |
|              |                                                              |
|              v  parameterizes                                               |
|  +-----------------------------------------------------------------------+  |
|  | BaseMultiAgentEnv (ABC)                                               |  |
|  |-----------------------------------------------------------------------|  |
|  | # _rng: np.random.Generator (PCG64)                                   |  |
|  | # _scenario: Scenario                                                 |  |
|  | # _comm: CommChannel                                                  |  |
|  | # _scorer: Scorer                                                     |  |
|  | # _replay: ReplayLogger | None                                        |  |
|  | # _reward_mode: RewardMode                                            |  |
|  |-----------------------------------------------------------------------|  |
|  | + reset(seed, difficulty, num_agents) -> (obs, info)                  |  |
|  | + step(actions: dict[AgentID, Any]) -> StepOutput                     |  |
|  | + close() -> None                                                     |  |
|  | + get_score() -> ScoreBreakdown         [delegates to Scorer(state)]  |  |
|  | + get_public_state() -> dict            [no hidden ground truth leak] |  |
|  | + action_space(agent_id) -> Space                                     |  |
|  | + observation_space(agent_id) -> Space                                |  |
|  | # _apply_actions(actions) -> StateDelta                               |  |
|  | # _compute_rewards() -> tuple[dict[AgentID,float], float]             |  |
|  | # _build_observations() -> dict[AgentID, Any]                         |  |
|  +---+--------------------+---------------------+------------------------+  |
|      |                    |                     |                           |
|      | composes           | composes            | composes                  |
|      v                    v                     v                           |
|  +---------------+   +----------------+   +------------------------------+  |
|  | CommChannel   |   | Scorer         |   | ReplayLogger / ReplayPlayer  |  |
|  |---------------|   | (Protocol)     |   |------------------------------|  |
|  | + enabled     |   |----------------|   | + log_header(scenario, cfg)  |  |
|  | + max_msgs    |   | + score(state) |   | + log_step(t, acts, out)     |  |
|  | + max_bytes   |   |   -> ScoreBrkd |   | + finalize(score) -> sha256  |  |
|  | + noise_prob  |   | + verify_ledger|   | + replay(env, path) -> bool  |  |
|  | + topology    |   +----------------+   +------------------------------+  |
|  | + send(...)   |                                                          |
|  | + deliver(..) |                                                          |
|  +---------------+                                                          |
+-----------------------------------------------------------------------------+
       ^                                   ^
       | wraps                             | wraps
       |                                   |
+------+--------------------+    +---------+----------------------------------+
| ADAPTER / INTERFACE LAYER |    | CONCRETE ENVIRONMENTS                      |
+---------------------------+    +--------------------------------------------+
| - QuorumParallelEnv       |    | 1. GridLockEnv                             |
|   (PettingZoo Parallel)   |    |    - GridLockScenarioGenerator             |
| - QuorumAECEnv            |    |    - TrafficEngine (queues, phases, spills)|
|   (PettingZoo AEC)        |    |    - FixedTimeController (baseline)        |
| - TextEnvAdapter          |    |    - GridLockScorer                        |
|   (LLM prompt + tool-call |    |                                            |
|    schema & validator)    |    | 2. BazaarEnv                               |
+---------------------------+    |    - BazaarScenarioGenerator               |
                                 |    - SettlementLedger (atomic escrow)      |
                                 |    - BazaarScorer (surplus, welfare, Gini) |
                                 |    - EquilibriumSolver (small-instance ref)|
                                 |                                            |
                                 | 3. BeaconEnv                               |
                                 |    - BeaconScenarioGenerator               |
                                 |    - BeaconEngine (FOV, energy, delivery)  |
                                 |    - BeaconScorer                          |
                                 +--------------------------------------------+

+-----------------------------------------------------------------------------+
|                           EVALUATION & TRAINING                             |
+-----------------------------------------------------------------------------+
|  Policy (Protocol) <--- RandomPolicy / NullPolicy / HeuristicPolicy         |
|                     <--- PPOPolicy (IPPO / MAPPO PyTorch)                   |
|                     <--- LLMPolicy (via TextEnvAdapter tool loop)           |
|                                                                             |
|  Evaluator.evaluate(env_factory, policies, seeds, difficulties)             |
|     -> EvalReport (scores, baseline_deltas, 95% CIs, Elo, exploitability)   |
+-----------------------------------------------------------------------------+
```

---

## 4. Key Interfaces (Specification Only)

> Note: These signatures define the Phase 1–5 contracts; no Python files are implemented in Phase 0.

### 4.1 Core Types & Reward/Score Separation (`core/types.py`)

```python
AgentID = str  # Canonical sorted IDs: "agent_00", ..., "agent_15"

class RewardMode(str, Enum):
    TEAM = "team"                      # r = r_team
    INDIVIDUAL = "individual"          # r = r_ind
    MIXED = "mixed"                    # r = alpha * r_ind + (1 - alpha) * r_team
    BASELINE_DELTA = "baseline_delta"  # r = team gain over fixed/null baseline

@dataclass(frozen=True)
class ScoreBreakdown:
    """Authoritative evaluation metrics derived strictly from engine state."""
    agent_scores: dict[AgentID, float]  # Realized per-agent score (0-sum or cooperative)
    team_score: float                   # Aggregate primary benchmark score
    baseline_score: float               # Do-nothing / fixed-time baseline score on same seed
    improvement_over_baseline: float    # team_score - baseline_score
    components: dict[str, float]        # Domain-specific verifiable terms (welfare, fairness, etc.)
    state_digest: str                   # SHA-256 of canonical terminal engine state

@dataclass(frozen=True)
class StepOutput:
    observations: dict[AgentID, Any]
    rewards: dict[AgentID, float]                 # RL training reward per RewardMode
    reward_individual: dict[AgentID, float]       # Raw individual signal (logged separately)
    reward_team: float                            # Raw team signal (logged separately)
    terminations: dict[AgentID, bool]
    truncations: dict[AgentID, bool]
    infos: dict[AgentID, dict[str, Any]]
```

### 4.2 Scenario & Seed Utilities (`core/scenario.py`)

```python
@dataclass(frozen=True)
class Scenario:
    env_name: str
    seed: int
    difficulty: int          # Strictly validated in {1, 2, 3, 4, 5}
    num_agents: int          # Strictly validated in [2, 16]
    max_steps: int
    spec: Mapping[str, Any]  # Immutable procedural scenario parameters
    spec_digest: str         # SHA-256 of canonical JSON(spec)

class ScenarioGenerator(ABC):
    @abstractmethod
    def generate(self, seed: int, difficulty: int, num_agents: int) -> Scenario:
        """Deterministically produce a valid Scenario from (seed, difficulty, num_agents)."""
```

### 4.3 Communication Channel (`core/comm.py`)

```python
class CommTopology(str, Enum):
    ALL_TO_ALL = "all"
    NEIGHBORS = "neighbors"      # Graph adjacency (e.g., GridLock intersections)
    SPATIAL_RANGE = "range"      # Euclidean/Manhattan radius (e.g., BeaconEnv)

@dataclass(frozen=True)
class CommConfig:
    enabled: bool = True         # Explicit ablation switch (Phase 4 & 7a)
    max_messages_per_step: int = 1
    max_bytes_per_message: int = 128
    topology: CommTopology = CommTopology.ALL_TO_ALL
    comm_range: float | None = None
    noise_prob: float = 0.0      # Probability of message drop or payload corruption
    latency_steps: int = 1       # >= 1 ensures causal synchronous delivery

@dataclass(frozen=True)
class Message:
    sender: AgentID
    recipient: AgentID | Literal["broadcast"]
    step_sent: int
    payload: bytes | str
    corrupted: bool = False

class CommChannel:
    def reset(self, rng: np.random.Generator, topology_fn: Callable[[AgentID, AgentID], bool]) -> None: ...
    def submit(self, sender: AgentID, recipient: AgentID | Literal["broadcast"], payload: bytes | str, step: int) -> bool:
        """Enforce enabled flag, per-step rate limit, and byte cap. Returns accepted bool."""
    def deliver(self, step: int) -> dict[AgentID, list[Message]]:
        """Deliver queued messages deterministically in sorted sender order, applying noise_prob."""
```

### 4.4 Scorer Protocol (`core/scorer.py`)

```python
class Scorer(Protocol):
    """Computes verifiable scores strictly from authoritative engine state."""
    def score(self, engine_state: Any, scenario: Scenario) -> ScoreBreakdown: ...
```

### 4.5 Replay Logger & Verifier (`core/replay.py`)

```python
class ReplayLogger:
    def open(self, path: Path, scenario: Scenario, env_config: dict[str, Any]) -> None: ...
    def log_reset(self, observations: dict[AgentID, Any]) -> None: ...
    def log_step(self, step: int, actions: dict[AgentID, Any], comm_out: list[Message], output: StepOutput) -> None: ...
    def finalize(self, score: ScoreBreakdown) -> str:
        """Flush JSONL, close file, and return SHA-256 digest of the canonical trajectory."""

class ReplayPlayer:
    @staticmethod
    def verify(env_factory: Callable[[], BaseMultiAgentEnv], replay_path: Path) -> bool:
        """Re-execute logged actions from logged (seed, difficulty, num_agents) and verify identical digests."""
```

### 4.6 Base Environment & Lifecycle (`core/base_env.py`)

Lifecycle guarantees enforced in `BaseMultiAgentEnv` (verified in Phase 8):
- Calling `step()` before `reset()` raises `LifecycleError`.
- Calling `step()` after all agents are terminated or truncated raises `LifecycleError`.
- Malformed actions (wrong type, out-of-bounds, unknown agent ID) raise `InvalidActionError` (or trigger configurable strict-rejection vs penalty fallback in LLM mode, explicitly flagged in `info`).
- Calling `close()` repeatedly is idempotent.
- Parallel environment instances share zero mutable global state.

```python
class BaseMultiAgentEnv(ABC):
    def reset(
        self,
        *,
        seed: int,
        difficulty: int = 1,
        num_agents: int = 4,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[AgentID, Any], dict[AgentID, dict[str, Any]]]: ...

    def step(self, actions: dict[AgentID, Any]) -> StepOutput: ...
    def close(self) -> None: ...
    def get_score(self) -> ScoreBreakdown: ...
    def get_public_state(self) -> dict[str, Any]: ...
```

### 4.7 PettingZoo & LLM Wrappers (`wrappers/`)

- `QuorumParallelEnv(pettingzoo.ParallelEnv)`: Exposes `possible_agents`, `agents`, `observation_space`, `action_space`, `reset(seed, options)`, `step(actions)`, `state()` (for centralized MAPPO critic during training only).
- `QuorumAECEnv(pettingzoo.AECEnv)`: Deterministic round-robin turn execution (`agent_selection`, `observe(agent)`, `step(action)`, `last()`), wrapping either simultaneous micro-round buffering (`GridLockEnv`, `BeaconEnv`) or immediate sequential micro-turns (`BazaarEnv` order book).
- `TextEnvAdapter`: Converts `obs[agent]` + valid action schema + recent `CommChannel` messages into structured text/JSON prompts and OpenAI/Anthropic-compatible tool definitions (`submit_action`, `send_message`), validating LLM tool arguments against the engine's action space before forwarding to `BaseMultiAgentEnv.step()`.

### 4.8 Evaluator (`core/evaluator.py`)

```python
class Policy(Protocol):
    def reset(self, agent_id: AgentID, scenario_public: dict[str, Any]) -> None: ...
    def act(self, observation: Any, action_space: Any, info: dict[str, Any]) -> Any: ...

class Evaluator:
    def evaluate(
        self,
        env_factory: Callable[[], BaseMultiAgentEnv],
        policies: dict[AgentID, Policy],
        seeds: Sequence[int],
        difficulties: Sequence[int],
        num_agents: int,
        replay_dir: Path | None = None,
    ) -> EvaluationReport:
        """Runs episodes, evaluates fixed/null baselines on identical seeds, computes bootstrap CIs,
        win rates / Elo (for BazaarEnv), and optional best-response exploitability proxy."""
```

---

## 5. Environment Specifications

### 5.1 `GridLockEnv` — Cooperative Traffic Control

- **Topology & Agents:** `N ∈ [2, 16]` signalized intersections arranged on a procedural directed road graph (e.g., `r × c` grid or arterial corridor with `r * c >= N`, pruned deterministically to `N` controlled intersections plus boundary entry/exit sinks). Each agent `agent_i` controls one intersection.
- **Difficulty Scaling (1–5):**
  - Difficulty 1: Small regular grid, uniform steady arrival rates, zero incidents.
  - Difficulty 2–3: Asymmetric directional demand waves (rush-hour surges), turning proportions, higher saturation.
  - Difficulty 4–5: Spillback propagation (finite link capacities blocking upstream discharges), timed lane/link incidents reducing capacity by 50–100%.
- **Action Space:** Discrete signal phase selection (e.g., `0: NS_GREEN`, `1: EW_GREEN`, `2: ALL_RED_CLEARANCE` or phase hold/switch) + optional bounded `CommChannel` message to adjacent intersections. Engine enforces mandatory minimum green / yellow clearance ticks so agents cannot exploit instant zero-cost flickering.
- **Observation (Partial Observability):** Local incoming queue lengths per approach, outgoing link occupancy (spillback risk), current phase & time-in-phase, local incident flags, and `CommChannel` messages received from graph neighbors only. Global network state is hidden from observations.
- **Baselines (Explicitly Tracked):**
  - `DoNothingController`: Never switches from initial phase (measures raw deadlock failure).
  - `FixedTimeController`: Deterministic fixed-cycle phase schedule (e.g., equal green split proportional to nominal capacity) run on the exact same scenario demand trace.
- **Rewards vs. Score:**
  - `reward_individual[i]`: Local vehicles discharged at intersection `i` minus local queue growth penalty.
  - `reward_team`: Network-wide throughput delta minus network delay delta, normalized against `FixedTimeController` on the same step window.
  - `Score` (`GridLockScorer`): Computed strictly from the simulator's terminal vehicle ledger:
    - `throughput_ratio = vehicles_exited / total_vehicles_spawned`
    - `mean_delay_reduction = (baseline_total_delay - agent_total_delay) / max(1, baseline_total_delay)`
    - `team_score = 0.5 * throughput_gain + 0.5 * mean_delay_reduction` (explicitly anchored so `0.0` equals the `FixedTimeController` baseline, and `DoNothingController` score is reported separately).

### 5.2 `BazaarEnv` — Competitive & Mixed-Motive Negotiation

- **Setting & Agents:** `N ∈ [2, 16]` traders operating over `K` discrete commodity types (e.g., `K ∈ [3, 6]`) plus currency (`cash`).
- **Procedural Private State:** From `(seed, difficulty, num_agents)`, `BazaarScenarioGenerator` generates initial endowments `inv_0[i]` and private concave valuation curves `V_i(inv)` (diminishing marginal utility per unit of each good, ensuring non-trivial gains from trade).
  - Difficulty 1–2: Small `K`, additive/linear valuations, symmetric endowment dispersion.
  - Difficulty 3–5: Substitutes/complements interaction terms, skewed endowments, tighter round horizon, asymmetric market power.
- **Action Space & Chat:** Structured market action (`POST_OFFER(give, ask)`, `ACCEPT_OFFER(offer_id)`, `CANCEL_OFFER(offer_id)`, `PASS`) plus optional `CommChannel` chat payload (cheap talk—agents may bluff or negotiate verbally, which LLM agents utilize naturally and RL agents can encode via discrete tokens).
- **Deception-Free Ground Truth (`SettlementLedger`):**
  - Every `POST_OFFER` locks/validates seller capacity against the engine's private ledger.
  - Every `ACCEPT_OFFER` executes an atomic transfer ONLY if both counterparties possess sufficient goods/cash in `SettlementLedger` at resolution time (with deterministic per-tick shuffled tie-breaking seeded by `(seed, step)` to eliminate first-index bias).
  - Agents can NEVER forge balances, self-report trades, or inspect other agents' private `V_i`.
- **Rewards vs. Score:**
  - `reward_individual[i]`: Realized utility change $\Delta U_i$ from trades settled at step $t$.
  - `reward_team`: Total social welfare gain $\sum_j \Delta U_j$ across all agents (enabling cooperative vs competitive reward ablations).
  - `Score` (`BazaarScorer`): Computed exclusively from `SettlementLedger` at episode end:
    - `agent_scores[i]` = realized surplus $U_i(\text{final}) - U_i(\text{initial})$
    - `team_score` = normalized total welfare gain $\sum_i \text{surplus}_i / \max(\epsilon, W^* - W_0)$ (where $W^*$ is the theoretical social-welfare optimum when computable, or total realized surplus)
    - `fairness` = Jain's fairness index over positive surplus gains + min-max ratio.
- **Reference Equilibrium / Best-Response Solver (`bazaar/solver.py`):** Exact integer/LP social-welfare optimizer (and best-response search over discrete offers for small instances `N <= 4, K <= 3`) to compute theoretical maximum gains from trade and exploitability proxy.

### 5.3 `BeaconEnv` — Cooperative Search & Delivery under Partial Observability

- **Map & Agents:** Procedural `H × W` 2D grid (`H, W` scaled by `num_agents` and `difficulty`, with guaranteed connectivity via BFS validation) containing obstacles, `N ∈ [2, 16]` mobile agents, `M` hidden targets/beacons, and `D` drop-off depots.
- **Difficulty Scaling (1–5):**
  - Difficulty 1–2: Open/sparse obstacles, single-agent light beacons, generous sensing radius `R` and battery budget.
  - Difficulty 3–5: Dense maze-like walls, smaller sensing radius `R`, tight energy budgets, and **heavy/quorum beacons** requiring `q >= 2` agents co-located to lift/extract (forcing communication & coordination).
- **Action Space:** `{MOVE_N, MOVE_S, MOVE_E, MOVE_W, STAY, PICK_UP, DROP_OFF, PING_SCAN}` + optional `CommChannel` message (with `CommConfig.enabled` ablation switch).
- **Observation (Partial Observability):** Ego-centric `(2R+1) × (2R+1)` local grid crop (walls, agents, depots, visible beacons), own carried item/battery/position, and incoming `CommChannel` messages from agents within `comm_range` (or all agents if `ALL_TO_ALL`).
- **Rewards vs. Score:**
  - `reward_individual[i]`: Small energy/step penalty + local discovery/delivery credit.
  - `reward_team`: Global target delivery bonus minus total team energy/step cost.
  - `Score` (`BeaconScorer`): Computed strictly from engine state:
    $$\text{Score} = \sum_{b \in \text{delivered}} V_b - c_{\text{time}} \cdot T_{\text{elapsed}} - c_{\text{energy}} \cdot E_{\text{total}}$$
    plus explicit sub-metrics (`delivery_rate`, `energy_efficiency`, `comm_bytes_sent`).

---

## 6. Design Choice Summary: Team Reward vs. Individual Reward vs. Score

| Quantity | Computed By | When Used | Can Agent Manipulate via Output? | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **`reward_individual`** | Env step function | Training (IPPO / mixed) | No (derived from engine delta) | Solves local credit assignment; induces competitive behavior in `BazaarEnv` |
| **`reward_team`** | Env step function | Training (MAPPO / coop) | No (derived from engine delta) | Aligns agents with collective welfare; prevents selfish hoarding |
| **`rewards[agent]`** | `RewardMode` mixer | Passed to RL learner | No | Ablation knob (`TEAM` vs `INDIVIDUAL` vs `MIXED`) |
| **`ScoreBreakdown`** | `Scorer(engine_state)` | Evaluation, Replay, Leaderboard | **Strictly No** | Ground-truth verifiable benchmark metric anchored to baselines |

By decoupling the training reward signal (`rewards[agent]`) from the evaluation ground truth (`ScoreBreakdown`), QuorumArena guarantees that changing reward shaping or running Phase 7b (`team` vs `individual` reward ablations) never shifts the yardstick used to judge agent performance.
