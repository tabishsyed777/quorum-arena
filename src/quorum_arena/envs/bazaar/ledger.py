"""Deception-free atomic settlement ledger and limit order book for BazaarEnv."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from quorum_arena.core.scenario import Scenario, canonical_digest
from quorum_arena.core.types import AgentID, canonical_agent_ids
from quorum_arena.envs.bazaar.scenario import (
    MAX_BOOK_SLOTS,
    NUM_GOODS,
    PRICE_TIERS,
    evaluate_utility,
)


@dataclass(frozen=True)
class Order:
    """Single resting limit order on the engine order book."""

    order_id: int
    owner: AgentID
    side: str  # "SELL" or "BUY"
    good: int
    price: int
    step_created: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "owner": self.owner,
            "side": self.side,
            "good": self.good,
            "price": self.price,
            "step_created": self.step_created,
        }


@dataclass(frozen=True)
class SettledTrade:
    """Immutable engine-recorded trade settlement."""

    step: int
    buyer: AgentID
    seller: AgentID
    good: int
    price: int
    order_id: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "buyer": self.buyer,
            "seller": self.seller,
            "good": self.good,
            "price": self.price,
            "order_id": self.order_id,
        }


@dataclass
class SettlementLedger:
    """Authoritative ground-truth ledger tracking inventories, cash, orders, and trades.

    Agents cannot mutate this ledger directly or self-report trades; only validated
    order crossings/acceptances with verified inventory and cash settle atomically.
    """

    inventories: dict[AgentID, list[int]]
    cash: dict[AgentID, int]
    init_inventories: dict[AgentID, list[int]]
    init_cash: dict[AgentID, int]
    orders: list[Order] = field(default_factory=list)
    trades: list[SettledTrade] = field(default_factory=list)
    next_order_id: int = 1
    step_count: int = 0

    def digest(self) -> str:
        return canonical_digest(
            {
                "inventories": self.inventories,
                "cash": self.cash,
                "trades": [t.to_dict() for t in self.trades],
                "step_count": self.step_count,
            }
        )


class BazaarEngine:
    """Deterministic double-auction / bilateral-offer trading engine."""

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario
        self.agent_ids = canonical_agent_ids(scenario.num_agents)
        spec = scenario.spec
        self.marginal_values: dict[AgentID, list[list[int]]] = spec["marginal_values"]
        self.synergies: dict[AgentID, tuple[int, int, int] | None] = {
            aid: tuple(spec["synergies"][aid]) if spec["synergies"][aid] is not None else None
            for aid in self.agent_ids
        }
        init_inv = {aid: [int(x) for x in spec["endowments"][aid]] for aid in self.agent_ids}
        init_cash = {aid: int(spec["initial_cash"][aid]) for aid in self.agent_ids}
        self.ledger = SettlementLedger(
            inventories={aid: list(init_inv[aid]) for aid in self.agent_ids},
            cash={aid: init_cash[aid] for aid in self.agent_ids},
            init_inventories=init_inv,
            init_cash=init_cash,
        )

    def current_utility(self, agent_id: AgentID) -> float:
        return evaluate_utility(
            self.ledger.inventories[agent_id],
            self.ledger.cash[agent_id],
            self.marginal_values[agent_id],
            self.synergies[agent_id],
        )

    def _reserved_sell_units(self, agent_id: AgentID, good: int) -> int:
        return sum(
            1
            for o in self.ledger.orders
            if o.owner == agent_id and o.side == "SELL" and o.good == good
        )

    def _reserved_buy_cash(self, agent_id: AgentID) -> int:
        return sum(
            o.price for o in self.ledger.orders if o.owner == agent_id and o.side == "BUY"
        )

    def _available_units(self, agent_id: AgentID, good: int) -> int:
        return self.ledger.inventories[agent_id][good] - self._reserved_sell_units(agent_id, good)

    def _available_cash(self, agent_id: AgentID) -> int:
        return self.ledger.cash[agent_id] - self._reserved_buy_cash(agent_id)

    def _settle_trade(
        self,
        *,
        step: int,
        buyer: AgentID,
        seller: AgentID,
        good: int,
        price: int,
        order_id: int,
    ) -> bool:
        """Atomically execute transfer if both parties hold sufficient funds/goods."""
        if buyer == seller:
            return False
        if self.ledger.inventories[seller][good] < 1:
            return False
        if self.ledger.cash[buyer] < price:
            return False
        self.ledger.inventories[seller][good] -= 1
        self.ledger.inventories[buyer][good] += 1
        self.ledger.cash[seller] += price
        self.ledger.cash[buyer] -= price
        self.ledger.trades.append(
            SettledTrade(
                step=step,
                buyer=buyer,
                seller=seller,
                good=good,
                price=price,
                order_id=order_id,
            )
        )
        return True

    def step(
        self, actions: dict[AgentID, int], rng: np.random.Generator
    ) -> tuple[dict[AgentID, float], float]:
        """Resolve one synchronous trading round with unbiased tie-breaking."""
        step = self.ledger.step_count
        prev_u = {aid: self.current_utility(aid) for aid in self.agent_ids}

        # Deterministic random permutation of agent execution order to prevent index-0 bias
        order_indices = rng.permutation(len(self.agent_ids))
        exec_order = [self.agent_ids[int(i)] for i in order_indices]

        # Snapshot visible book slots at start of tick for ACCEPT_ORDER(slot)
        visible_snapshot = list(self.ledger.orders[:MAX_BOOK_SLOTS])

        for aid in exec_order:
            act = int(actions[aid])
            if act == 0:
                continue

            if 1 <= act <= NUM_GOODS * len(PRICE_TIERS):
                # POST_SELL(good, price_tier)
                idx = act - 1
                good = idx // len(PRICE_TIERS)
                price = PRICE_TIERS[idx % len(PRICE_TIERS)]
                self._handle_sell(aid, good, price, step)
            elif NUM_GOODS * len(PRICE_TIERS) + 1 <= act <= 2 * NUM_GOODS * len(PRICE_TIERS):
                # POST_BUY(good, price_tier)
                idx = act - (NUM_GOODS * len(PRICE_TIERS) + 1)
                good = idx // len(PRICE_TIERS)
                price = PRICE_TIERS[idx % len(PRICE_TIERS)]
                self._handle_buy(aid, good, price, step)
            elif 65 <= act < 65 + MAX_BOOK_SLOTS:
                # ACCEPT_ORDER(slot)
                slot = act - 65
                if slot < len(visible_snapshot):
                    target_order = visible_snapshot[slot]
                    if target_order in self.ledger.orders:
                        self._accept_existing_order(aid, target_order, step)
            elif act == 65 + MAX_BOOK_SLOTS:
                # CANCEL_OWN (oldest resting order by aid)
                for i, o in enumerate(self.ledger.orders):
                    if o.owner == aid:
                        self.ledger.orders.pop(i)
                        break

        self.ledger.step_count += 1
        r_ind: dict[AgentID, float] = {}
        r_team = 0.0
        for aid in self.agent_ids:
            delta = self.current_utility(aid) - prev_u[aid]
            r_ind[aid] = delta
            r_team += delta
        return r_ind, r_team

    def _handle_sell(self, seller: AgentID, good: int, ask_price: int, step: int) -> None:
        if self._available_units(seller, good) < 1:
            return
        # Check for best crossing BUY order (highest bid >= ask_price)
        matching = [
            o
            for o in self.ledger.orders
            if o.side == "BUY" and o.good == good and o.owner != seller and o.price >= ask_price
        ]
        if matching:
            matching.sort(key=lambda o: (-o.price, o.order_id))
            best_bid = matching[0]
            self.ledger.orders.remove(best_bid)
            self._settle_trade(
                step=step,
                buyer=best_bid.owner,
                seller=seller,
                good=good,
                price=best_bid.price,
                order_id=best_bid.order_id,
            )
            return

        if len(self.ledger.orders) < 64:
            self.ledger.orders.append(
                Order(
                    order_id=self.ledger.next_order_id,
                    owner=seller,
                    side="SELL",
                    good=good,
                    price=ask_price,
                    step_created=step,
                )
            )
            self.ledger.next_order_id += 1

    def _handle_buy(self, buyer: AgentID, good: int, bid_price: int, step: int) -> None:
        if self._available_cash(buyer) < bid_price:
            return
        # Check for best crossing SELL order (lowest ask <= bid_price)
        matching = [
            o
            for o in self.ledger.orders
            if o.side == "SELL" and o.good == good and o.owner != buyer and o.price <= bid_price
        ]
        if matching:
            matching.sort(key=lambda o: (o.price, o.order_id))
            best_ask = matching[0]
            self.ledger.orders.remove(best_ask)
            self._settle_trade(
                step=step,
                buyer=buyer,
                seller=best_ask.owner,
                good=good,
                price=best_ask.price,
                order_id=best_ask.order_id,
            )
            return

        if len(self.ledger.orders) < 64:
            self.ledger.orders.append(
                Order(
                    order_id=self.ledger.next_order_id,
                    owner=buyer,
                    side="BUY",
                    good=good,
                    price=bid_price,
                    step_created=step,
                )
            )
            self.ledger.next_order_id += 1

    def _accept_existing_order(self, taker: AgentID, order: Order, step: int) -> None:
        if order.owner == taker:
            return
        if order.side == "SELL":
            if self._available_cash(taker) < order.price:
                return
            self.ledger.orders.remove(order)
            self._settle_trade(
                step=step,
                buyer=taker,
                seller=order.owner,
                good=order.good,
                price=order.price,
                order_id=order.order_id,
            )
        else:
            if self._available_units(taker, order.good) < 1:
                return
            self.ledger.orders.remove(order)
            self._settle_trade(
                step=step,
                buyer=order.owner,
                seller=taker,
                good=order.good,
                price=order.price,
                order_id=order.order_id,
            )
