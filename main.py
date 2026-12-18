"""Early-breadth fast-scalp bot for the pump.fun replay.

The hello message gives caps and fees; every batch then carries events up to a
slot, and an order decided on that batch only fills two slots later.  Local
grades drove three revisions.  A later, second-wave entry bought other
people's exits; an early entry with wide buy slippage chased prices that had
already run during the two-slot latency; and holding for large moves gave
most gains back, because launch momentum decays in minutes.  The final design
therefore enters early only once breadth is real (distinct buyers, buy flow
dominating sells, enough real reserves for the 1%-of-reserves cap), refuses
to chase with a tight 3% buy-slippage limit, stakes a modest 0.05 SOL, and
scalps: out at +12%, out at -6%, or out on a short time stop.  On the dev
window this still lost a little -- every house pilot lost more -- but it kept
drawdown near 2% with well over the 20-coin guardrail pace.
"""

import math
import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bot  # noqa: E402

SOL = 1_000_000_000

# Entry gates, in slots (roughly 0.4s each) and lamports.
MAX_COIN_AGE_SLOTS = 600            # only coins created in the last ~4 min
MIN_COIN_AGE_SLOTS = 5
MIN_TRADES = 10
MIN_DISTINCT_BUYERS = 8
MIN_REAL_RESERVES = 2 * SOL         # so the 1% cap allows at least 0.02 SOL
MAX_REAL_RESERVES = 25 * SOL
MIN_PRICE_MULTIPLE = 1.10           # curve has started moving, not yet vertical
MAX_PRICE_MULTIPLE = 2.0
RECENT_SLOTS = 200                  # ~80 seconds of flow
MIN_RECENT_BUY = 80 * SOL // 100    # 0.8 SOL of recent buying
MIN_RECENT_BUY_SHARE = 0.82
MAX_CREATOR_BUY_SHARE = 0.45
STAKE = 5 * SOL // 100              # 0.05 SOL target, often capped lower
MIN_STAKE = 12 * SOL // 1000        # 0.012 SOL, above the round-trip floor
BUY_SLIPPAGE_BPS = 300              # never chase a price that ran in latency
SELL_SLIPPAGE_BPS = 4_500           # exits must fill even into a dump

# Exit gates: a fast scalp, because launch momentum decays in minutes.
STOP_RATIO = 0.94                   # -6% versus average cost price
TAKE_PROFIT_RATIO = 1.12            # bank the whole position at +12%
TRAIL_ARM_RATIO = 1.20
TRAIL_KEEP = 0.88                   # exit if price falls to 88% of the peak
SOFT_TIME_SLOTS = 150               # ~1 min: leave unless clearly working
HARD_TIME_SLOTS = 600               # ~4 min: always leave
RESERVE_COLLAPSE = 0.35


class Coin:
    __slots__ = (
        "created_slot", "creator", "first_price", "peak_price", "trades",
        "buyers", "creator_buy", "total_buy", "recent", "prices",
    )

    def __init__(self, slot, creator, price):
        self.created_slot = slot
        self.creator = creator
        self.first_price = price
        self.peak_price = price
        self.trades = 0
        self.buyers = set()
        self.creator_buy = 0
        self.total_buy = 0
        self.recent = deque()       # (slot, is_buy, quote_lamports)
        self.prices = deque()       # (slot, price), sampled on trades


coins = {}
entered = set()
position_meta = {}  # mint -> dict(entry_slot, peak_price, entry_real)


def price_of(curve):
    if curve is None or curve.virtual_token_reserves <= 0:
        return 0.0
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def observe(state, batch):
    """Fold this batch's events into per-coin flow statistics."""
    slot = batch["slot"]
    touched = []
    for event in batch["events"]:
        mint = event["mint"]
        curve = state.curves.get(mint)
        price = price_of(curve)
        if event["event"] == "CreateEvent":
            if mint not in coins:
                coins[mint] = Coin(event["slot"], event.get("creator"), price)
            continue
        if event["event"] != "TradeEvent":
            continue
        coin = coins.get(mint)
        if coin is None:
            # First seen through a trade: age and launch price are unknown, so
            # record it for exits but never treat it as a fresh candidate.
            coin = Coin(None, event.get("creator"), price)
            coins[mint] = coin
        quote = int(event.get("quote_amount") or 0)
        coin.trades += 1
        coin.recent.append((event["slot"], bool(event["is_buy"]), quote))
        if price > 0:
            coin.peak_price = max(coin.peak_price, price)
            coin.prices.append((event["slot"], price))
        if event["is_buy"]:
            coin.buyers.add(event.get("user"))
            coin.total_buy += quote
            if event.get("user") == coin.creator:
                coin.creator_buy += quote
        touched.append(mint)
    # Prune flow history for coins touched now; stale coins are dropped below.
    cutoff = slot - RECENT_SLOTS
    for mint in set(touched):
        coin = coins[mint]
        while coin.recent and coin.recent[0][0] < cutoff:
            coin.recent.popleft()
        while coin.prices and coin.prices[0][0] < slot - 600:
            coin.prices.popleft()
    return touched


def recent_flow(coin):
    buy = sum(q for _, is_buy, q in coin.recent if is_buy)
    sell = sum(q for _, is_buy, q in coin.recent if not is_buy)
    return buy, sell


def candidate_score(state, mint, slot):
    """Return a ranking score, or None when any entry gate fails."""
    coin = coins.get(mint)
    curve = state.curves.get(mint)
    if coin is None or curve is None or curve.complete or mint in entered:
        return None
    if coin.created_slot is None:
        return None
    age = slot - coin.created_slot
    if age < MIN_COIN_AGE_SLOTS or age > MAX_COIN_AGE_SLOTS:
        return None
    if coin.trades < MIN_TRADES or len(coin.buyers) < MIN_DISTINCT_BUYERS:
        return None
    real = curve.real_quote_reserves
    if real < MIN_REAL_RESERVES or real > MAX_REAL_RESERVES:
        return None
    price = price_of(curve)
    if price <= 0 or coin.first_price <= 0:
        return None
    multiple = price / coin.first_price
    if multiple < MIN_PRICE_MULTIPLE or multiple > MAX_PRICE_MULTIPLE:
        return None
    # Do not buy a coin already well off its own peak.
    if coin.peak_price > 0 and price < 0.85 * coin.peak_price:
        return None
    buy, sell = recent_flow(coin)
    if buy < MIN_RECENT_BUY:
        return None
    share = buy / (buy + sell) if buy + sell > 0 else 0.0
    if share < MIN_RECENT_BUY_SHARE:
        return None
    if coin.total_buy > 0 and coin.creator_buy / coin.total_buy > MAX_CREATOR_BUY_SHARE:
        return None
    # Short-horizon momentum: price now versus roughly 150 slots ago.
    momentum = 0.0
    for old_slot, old_price in coin.prices:
        if old_slot <= slot - 120 and old_price > 0:
            momentum = price / old_price - 1.0
    if momentum < -0.05:
        return None
    score = (
        2.0 * share
        + 0.55 * math.log10(real / SOL)
        + 0.35 * math.log10(max(buy, 1) / SOL + 1.0)
        + 0.8 * min(momentum, 1.5)
        + 0.02 * min(len(coin.buyers), 40)
        - 0.00012 * age
    )
    return score


def exit_orders(state, slot, budget):
    orders = []
    pending_sells = {
        p.order["mint"] for p in state.pending.values() if p.order["side"] == "sell"
    }
    for mint in sorted(state.positions):
        if len(orders) >= budget:
            break
        if mint in pending_sells:
            continue
        holding = state.positions[mint]
        curve = state.curves.get(mint)
        if curve is None or curve.complete or holding.token_amount <= 0:
            continue
        meta = position_meta.setdefault(
            mint,
            {"entry_slot": slot, "peak_price": 0.0,
             "entry_real": curve.real_quote_reserves},
        )
        price = price_of(curve)
        if price <= 0 or holding.cost_lamports <= 0:
            continue
        cost_price = holding.cost_lamports / holding.token_amount
        ratio = price / cost_price if cost_price > 0 else 0.0
        meta["peak_price"] = max(meta["peak_price"], price)
        peak_ratio = meta["peak_price"] / cost_price if cost_price > 0 else 0.0
        held_slots = slot - meta["entry_slot"]

        sell_all = False
        if ratio <= STOP_RATIO:
            sell_all = True
        elif peak_ratio >= TRAIL_ARM_RATIO and price <= TRAIL_KEEP * meta["peak_price"]:
            sell_all = True
        elif held_slots >= HARD_TIME_SLOTS:
            sell_all = True
        elif held_slots >= SOFT_TIME_SLOTS and ratio < 1.05:
            sell_all = True
        elif (
            meta["entry_real"] > 0
            and curve.real_quote_reserves < RESERVE_COLLAPSE * meta["entry_real"]
            and ratio < 1.0
        ):
            sell_all = True

        if sell_all:
            orders.append({
                "side": "sell", "mint": mint,
                "token_amount": holding.token_amount,
                "max_slippage_bps": SELL_SLIPPAGE_BPS,
            })
        elif ratio >= TAKE_PROFIT_RATIO:
            orders.append({
                "side": "sell", "mint": mint,
                "token_amount": holding.token_amount,
                "max_slippage_bps": SELL_SLIPPAGE_BPS,
            })
    return orders


def on_batch(state, batch):
    slot = batch["slot"]
    caps = state.hello["caps"]
    touched = observe(state, batch)

    # Drop statistics for old coins we neither hold nor entered; this keeps a
    # long replay's memory bounded and is fully deterministic.
    if state.seq % 200 == 0:
        stale = [
            mint for mint, coin in coins.items()
            if coin.created_slot is not None
            and slot - coin.created_slot > MAX_COIN_AGE_SLOTS + HARD_TIME_SLOTS
            and mint not in state.positions
        ]
        for mint in stale:
            del coins[mint]

    orders = exit_orders(state, slot, caps["max_orders_per_batch"])

    slots_free = caps["max_open_positions"] - state.committed_position_count()
    # A sell sent this batch does not free its slot until it fills.
    free_cash = state.free_cash_lamports()
    tx_fee = state.tx_fee_lamports()
    if slots_free <= 0 or len(orders) >= caps["max_orders_per_batch"]:
        return orders

    scored = []
    for mint in set(touched):
        score = candidate_score(state, mint, slot)
        if score is not None:
            scored.append((-score, mint))
    scored.sort()

    for _, mint in scored:
        if slots_free <= 0 or len(orders) >= caps["max_orders_per_batch"]:
            break
        cap = state.max_buy_lamports(mint)
        amount = min(cap, STAKE)
        if amount < MIN_STAKE or free_cash < amount + tx_fee:
            continue
        curve = state.curves[mint]
        orders.append({
            "side": "buy", "mint": mint, "quote_lamports": amount,
            "max_slippage_bps": BUY_SLIPPAGE_BPS,
        })
        entered.add(mint)
        position_meta[mint] = {
            "entry_slot": slot,
            "peak_price": price_of(curve),
            "entry_real": curve.real_quote_reserves,
        }
        free_cash -= amount + tx_fee
        slots_free -= 1
    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
