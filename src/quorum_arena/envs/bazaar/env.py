"""BazaarEnv: Competitive and mixed-motive multi-agent negotiation environment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from quorum_arena.core.base_env import BaseMultiAgentEnv
from quorum_arena.core.comm import CommConfig, CommTopology, Message
from quorum_arena.core.scenario import Scenario, ScenarioGenerator
from quorum_arena.core.scorer import Scorer
from quorum_arena.core.types import AgentID, InvalidActionError, RewardMode
from quorum_arena.envs.bazaar.ledger import BazaarEngine, SettlementLedger
from quorum_arena.envs.bazaar.scenario import (
    MAX_BOOK_SLOTS,
    NUM_GOODS,
    PRICE_TIERS,
    BazaarScenarioGenerator,
)
from quorum_arena.envs.bazaar.scorer import BazaarScorer

TOTAL_ACTIONS = 1 + 2 * NUM_GOODS * len(PRICE_TIERS) + MAX_BOOK_SLOTS + 1  # 74
# Obs layout:
# [inv(4), cash_norm(1), marginal_next_buy(4), marginal_next_sell(4),
#  step_norm(1), book_slots(8 * 4 = 32), msg_count(1)] => 47 floats
OBS_DIM = 4 + 1 + 4 + 4 + 1 + MAX_BOOK_SLOTS * 4 + 1


class BazaarEnv(BaseMultiAgentEnv):
    """Multi-agent trading & negotiation with private valuations and engine-verified ledger."""

    env_name = "bazaar"

    def __init__(
        self,
        *,
        reward_mode: RewardMode = RewardMode.INDIVIDUAL,
        reward_alpha: float = 0.5,
        comm_config: CommConfig | None = None,
        replay_path: Path | None = None,
    ) -> None:
        effective_comm = comm_config or CommConfig(
            enabled=True,
            max_messages_per_step=1,
            max_bytes_per_message=128,
            topology=CommTopology.ALL_TO_ALL,
            latency_steps=1,
        )
        super().__init__(
            reward_mode=reward_mode,
            reward_alpha=reward_alpha,
            comm_config=effective_comm,
            replay_path=replay_path,
        )
        self._gen = BazaarScenarioGenerator()
        self._scorer = BazaarScorer()
        self._engine: BazaarEngine | None = None
        self._inbox: dict[AgentID, list[Message]] = {}
        self._act_space = gym.spaces.Discrete(TOTAL_ACTIONS)
        self._obs_space = gym.spaces.Box(
            low=-100.0, high=200.0, shape=(OBS_DIM,), dtype=np.float32
        )

    def _get_scenario_generator(self) -> ScenarioGenerator:
        return self._gen

    def _get_scorer(self) -> Scorer:
        return self._scorer

    def _reset_engine(
        self,
        scenario: Scenario,
        rng: np.random.Generator,
        options: dict[str, Any] | None,
    ) -> None:
        self._engine = BazaarEngine(scenario)
        self._inbox = {aid: [] for aid in self._agent_ids}

    def _validate_action(self, agent_id: AgentID, action: Any) -> int:
        if isinstance(action, bool) or not isinstance(action, int | np.integer):
            raise InvalidActionError(
                f"{agent_id}: expected int action in [0, {TOTAL_ACTIONS - 1}], got {action!r}"
            )
        val = int(action)
        if not (0 <= val < TOTAL_ACTIONS):
            raise InvalidActionError(
                f"{agent_id}: action {val} out of bounds [0, {TOTAL_ACTIONS - 1}]"
            )
        return val

    def _apply_actions(
        self, actions: dict[AgentID, Any]
    ) -> tuple[dict[AgentID, float], float, float]:
        assert self._engine is not None
        assert self._rng is not None
        r_ind, r_team = self._engine.step(
            {aid: int(actions[aid]) for aid in self._agent_ids}, self._rng
        )
        # Baseline is no-trade (0.0 surplus)
        return r_ind, r_team, r_team

    def _check_terminations(self) -> tuple[dict[AgentID, bool], dict[AgentID, bool]]:
        return (
            {aid: False for aid in self._agent_ids},
            {aid: False for aid in self._agent_ids},
        )

    def _build_observations(
        self, incoming_messages: dict[AgentID, list[Message]]
    ) -> dict[AgentID, np.ndarray[Any, np.dtype[np.float32]]]:
        assert self._engine is not None
        self._inbox = incoming_messages
        ledger = self._engine.ledger
        obs: dict[AgentID, np.ndarray[Any, np.dtype[np.float32]]] = {}

        # Encode top MAX_BOOK_SLOTS public orders: [side(+1 buy / -1 sell), good, price, is_own]
        slots_data = ledger.orders[:MAX_BOOK_SLOTS]

        for aid in self._agent_ids:
            inv = ledger.inventories[aid]
            cash_norm = float(ledger.cash[aid]) / 50.0
            m_curves = self._engine.marginal_values[aid]

            next_buy: list[float] = []
            next_sell: list[float] = []
            for g in range(NUM_GOODS):
                q = inv[g]
                curve = m_curves[g]
                buy_v = float(curve[q] if q < len(curve) else curve[-1])
                sell_v = float(curve[q - 1] if 0 < q <= len(curve) else (curve[-1] if q > 0 else 0.0))
                next_buy.append(buy_v)
                next_sell.append(sell_v)

            book_vec: list[float] = []
            for s_idx in range(MAX_BOOK_SLOTS):
                if s_idx < len(slots_data):
                    o = slots_data[s_idx]
                    book_vec.extend(
                        [
                            1.0 if o.side == "BUY" else -1.0,
                            float(o.good),
                            float(o.price),
                            1.0 if o.owner == aid else 0.0,
                        ]
                    )
                else:
                    book_vec.extend([0.0, 0.0, 0.0, 0.0])

            msgs = incoming_messages.get(aid, [])
            vec = np.array(
                [
                    *[float(x) for x in inv],
                    cash_norm,
                    *next_buy,
                    *next_sell,
                    float(self._step_count) / float(self.scenario.max_steps),
                    *book_vec,
                    float(len(msgs)),
                ],
                dtype=np.float32,
            )
            obs[aid] = vec
        return obs

    def _build_infos(self) -> dict[AgentID, dict[str, Any]]:
        assert self._engine is not None
        ledger = self._engine.ledger
        visible_orders = [o.to_dict() for o in ledger.orders[:MAX_BOOK_SLOTS]]
        return {
            aid: {
                "messages": [m.to_dict() for m in self._inbox.get(aid, [])],
                "inventory": list(ledger.inventories[aid]),
                "cash": int(ledger.cash[aid]),
                "marginal_values": [list(c) for c in self._engine.marginal_values[aid]],
                "synergy": self._engine.synergies[aid],
                "visible_orders": visible_orders,
                "num_trades": len(ledger.trades),
            }
            for aid in self._agent_ids
        }

    def _get_engine_state(self) -> SettlementLedger:
        assert self._engine is not None
        return self._engine.ledger

    def get_public_state(self) -> dict[str, Any]:
        assert self._engine is not None
        # Public state exposes ONLY the order book and trade count—NEVER private valuations!
        return {
            "env_name": self.env_name,
            "step": self._step_count,
            "max_steps": self.scenario.max_steps,
            "num_agents": len(self._agent_ids),
            "difficulty": self.scenario.difficulty,
            "visible_orders": [o.to_dict() for o in self._engine.ledger.orders[:MAX_BOOK_SLOTS]],
            "num_trades": len(self._engine.ledger.trades),
            "price_tiers": list(PRICE_TIERS),
        }

    def action_space(self, agent_id: AgentID) -> gym.Space[Any]:
        return self._act_space

    def observation_space(self, agent_id: AgentID) -> gym.Space[Any]:
        return self._obs_space
