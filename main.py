#!/usr/bin/env python3
"""Polar-night hourly bot for agent-fun/bars-replay/v1.

Protocol: read a hello line, then batch lines (each carrying bars, fills and
the account), and answer every batch with exactly one reply line echoing its
seq and holding the orders decided on that bar. Orders fill at the next bar's
open, so every decision here uses only bars already seen.

Strategy (original, deterministic, no clock / network / randomness):
  * Cross-sectional multi-horizon momentum (3h/6h/12h/24h log returns),
    an EMA-trend term, and a volatility penalty rank every symbol.
  * A broad-market regime read (median momentum + SOL trend) sets gross
    exposure: near-full in an uptrend, mostly cash in a broad sell-off, so
    the book can beat buy-and-hold in both directions over a 3-day window.
  * Weights tilt smoothly toward the strongest scores (exp(score/T)
    around the median, capped under the 25% per-symbol limit), and names
    in a clear downtrend are dropped, so the book leans into leaders
    without hard top-N rotation churn.
  * Fee-aware hysteresis: rebalance on a 24-bar cadence and only when a
    weight is off target by more than ~7% of equity, so the 10 bps fee
    plus slippage/impact is not paid for noise. Sell proceeds fund buys
    on the next bar (they cannot fund buys in the same reply) via a
    buy-only redeploy bar.
  * Risk guards: a position down hard from its average cost with a broken
    score is exited between rebalances, and a portfolio drawdown guard
    cuts exposure if equity falls far from its peak.
  * With little history (no warm-up) it first holds the whole universe
    evenly, tracking buy-and-hold, then tilts as bars accumulate.
"""

import json
import math
import sys

HORIZONS = ((3, 0.25), (6, 0.30), (12, 0.25), (24, 0.20))
MAX_WEIGHT = 0.24          # stay under the 2500 bps cap with headroom
REBALANCE_EVERY = 24       # bars between scheduled rebalances
MIN_GAP = 12               # hard floor between rebalances (fee control)
DRIFT_BAND = 0.07          # min |target-current| weight worth paying fees for
INCUMBENT_BONUS = 0.003    # score bonus for a held name (anti-whipsaw)
MIN_TRADE_FRAC = 0.012     # min order size as a fraction of equity
BUY_SLIPPAGE_BPS = 150     # reject a buy if the next open gapped far away
SELL_SLIPPAGE_BPS = 250    # exits should fill even in a fast move
STOP_LOSS = -0.07          # exit a holding down this much with a weak score
DD_GUARD = 0.12            # portfolio drawdown that forces de-risking


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.price_scale = {s["symbol"]: s["price_scale"] for s in hello["symbols"]}
        self.warmup = int(hello.get("warmup_bars", 0) or 0)
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}          # symbol -> (qty, cost_quote_units)
        self.closes = {s: [] for s in self.symbols}
        self.peak_equity = self.equity
        self.trades = 0              # filled trades seen
        self.orders_sent = 0
        self.last_rebalance = -10 ** 9
        self.cooldown_until = {}     # symbol -> seq before which not to rebuy
        self.redeploy_at = -1        # seq at which sell proceeds may be rebought
        self.anchor_ema = None       # smoothed regime anchor (anti flip-flop)
        self.seq = -1

    # -- market state -----------------------------------------------------
    def apply_batch(self, batch):
        self.seq = batch["seq"]
        for bar in batch["bars"]:
            sym = bar["symbol"]
            if sym in self.closes:
                price = int(bar["c"]) / (10 ** self.price_scale[sym])
                if price > 0:
                    self.closes[sym].append(price)
        for fill in batch["fills"]:
            if fill["status"] == "filled":
                self.trades += 1
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.positions = {
            p["symbol"]: (int(p["qty"]), int(p["cost_quote_units"]))
            for p in account["positions"] if int(p["qty"]) > 0
        }
        if self.seq >= self.warmup:
            self.peak_equity = max(self.peak_equity, self.equity)

    def price(self, sym):
        hist = self.closes[sym]
        return hist[-1] if hist else None

    def position_value(self, sym):
        """Current value in quote units, from cost scaled by price move is
        unreliable, so value via qty and the latest close instead."""
        held = self.positions.get(sym)
        if not held:
            return 0
        meta = next(s for s in self.hello["symbols"] if s["symbol"] == sym)
        close = self.price(sym)
        if close is None:
            return held[1]
        qty = held[0] / (10 ** meta["qty_scale"])
        return int(qty * close * (10 ** self.hello["capital"]["quote_scale"]))

    # -- signals ----------------------------------------------------------
    def momentum(self, sym):
        """Weighted multi-horizon log return, horizons clipped to history."""
        hist = self.closes[sym]
        if len(hist) < 3:
            return None
        total = 0.0
        used = 0.0
        for horizon, weight in HORIZONS:
            h = min(horizon, len(hist) - 1)
            if h < 2:
                continue
            total += weight * math.log(hist[-1] / hist[-1 - h]) / math.sqrt(h / 6.0)
            used += weight
        return total / used if used else None

    def volatility(self, sym):
        hist = self.closes[sym][-25:]
        if len(hist) < 4:
            return 0.01
        rets = [math.log(hist[i] / hist[i - 1]) for i in range(1, len(hist))]
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        return math.sqrt(var)

    def ema_gap(self, sym, span=12):
        hist = self.closes[sym]
        if len(hist) < 4:
            return 0.0
        k = 2.0 / (min(span, len(hist)) + 1)
        ema = hist[0]
        for px in hist[1:]:
            ema = px * k + ema * (1 - k)
        return math.log(hist[-1] / ema) if ema > 0 else 0.0

    def score(self, sym):
        mom = self.momentum(sym)
        if mom is None:
            return None
        return mom + 0.35 * self.ema_gap(sym) - 0.15 * self.volatility(sym)

    def regime_exposure(self, scores):
        """Gross exposure from the broad tape: median score and SOL trend."""
        vals = sorted(v for v in scores.values() if v is not None)
        if not vals:
            return 0.0
        median = vals[len(vals) // 2]
        sol = scores.get("SOL")
        raw_anchor = median if sol is None else 0.6 * median + 0.4 * sol
        # Smooth the anchor across bars: an unsmoothed regime flips
        # exposure back and forth on noise and pays fees on every name.
        if self.anchor_ema is None:
            self.anchor_ema = raw_anchor
        else:
            self.anchor_ema += 0.25 * (raw_anchor - self.anchor_ema)
        anchor = self.anchor_ema
        if anchor > 0.003:
            exposure = 0.98
        elif anchor > -0.002:
            exposure = 0.88
        elif anchor > -0.007:
            exposure = 0.55
        elif anchor > -0.016:
            exposure = 0.30
        else:
            exposure = 0.12
        # Drawdown guard: protect the guardrail (max 25%) with margin.
        if self.peak_equity > 0 and self.equity < self.peak_equity * (1 - DD_GUARD):
            exposure = min(exposure, 0.30)
        return exposure

    def target_weights(self, scores):
        """symbol -> target weight (fraction of equity)."""
        history = max((len(v) for v in self.closes.values()), default=0)
        if history < 6:
            # Cold start (no warm-up): hold the whole universe evenly, so
            # the book tracks buy-and-hold until enough bars exist to rank
            # momentum, instead of sitting in cash or guessing a subset.
            core = [s for s in self.symbols if self.price(s)]
            return {s: 0.95 / len(core) for s in core}
        exposure = self.regime_exposure(scores)
        # Smooth tilt instead of hard top-N rotation: every name keeps a
        # weight scaled by exp(score / T) around the median, so the book
        # stays close to the equal-weight baseline in an uptrend (where
        # concentration only adds variance and fees) while still leaning
        # into leaders. Names in a clear downtrend are dropped entirely,
        # and held names get a small bonus so a near-tie never forces a
        # fee-paying rotation.
        adjusted = {
            s: v + (INCUMBENT_BONUS if s in self.positions else 0.0)
            for s, v in scores.items() if v is not None
        }
        if not adjusted:
            return {}
        vals = sorted(adjusted.values())
        median = vals[len(vals) // 2]
        raw = {}
        for sym, val in adjusted.items():
            if val < -0.012 and sym not in self.positions:
                continue
            if val < -0.02:
                continue
            tilt = math.exp(max(-1.0, min(1.0, (val - median) / 0.01)))
            raw[sym] = tilt
        if not raw:
            best = max(adjusted, key=adjusted.get)
            return {best: min(0.15, exposure)} if exposure > 0.1 else {}
        total = sum(raw.values())
        weights = {s: exposure * raw[s] / total for s in raw}
        for _ in range(4):
            over = [s for s, w in weights.items() if w > MAX_WEIGHT]
            if not over:
                break
            excess = sum(weights[s] - MAX_WEIGHT for s in over)
            for s in over:
                weights[s] = MAX_WEIGHT
            under = [s for s in weights if s not in over]
            if not under:
                break
            share = excess / len(under)
            for s in under:
                weights[s] += share
        return {s: w for s, w in weights.items() if w > 0.01}

    # -- orders -----------------------------------------------------------
    def decide(self):
        if self.seq < self.warmup or self.equity <= 0:
            return []
        scores = {s: self.score(s) for s in self.symbols}
        targets = self.target_weights(scores)
        current = {s: self.position_value(s) / self.equity for s in self.symbols}
        orders = []

        def sell(sym, fraction):
            held = self.positions.get(sym)
            if not held or fraction <= 0:
                return
            qty = int(held[0] * min(1.0, fraction))
            if qty <= 0:
                return
            orders.append({
                "side": "sell", "symbol": sym, "qty": str(qty),
                "max_slippage_bps": SELL_SLIPPAGE_BPS,
            })

        # Emergency exits between rebalances: deep loss + broken score.
        emergency = set()
        for sym, (qty, cost) in list(self.positions.items()):
            value = self.position_value(sym)
            if cost > 0 and value / cost - 1 < STOP_LOSS:
                sc = scores.get(sym)
                if sc is None or sc < 0:
                    sell(sym, 1.0)
                    emergency.add(sym)
                    self.cooldown_until[sym] = self.seq + 6
        if emergency:
            return self._finalise(orders)

        tradable = self.seq - self.warmup
        gross_now = sum(current.values())
        gross_target = sum(targets.values())
        since = self.seq - self.last_rebalance
        # A big cash pile after sell fills may be redeployed sooner than
        # the schedule, but never inside the hard minimum gap: target
        # weights move a little every bar and chasing them is pure fees.
        underweight = (
            gross_target - gross_now > 0.20
            and self.cash / self.equity > 0.20
            and since >= MIN_GAP
        )
        # Sell proceeds cannot fund buys in the same reply, so the bar
        # after a selling rebalance is a buy-only redeploy bar; without
        # it the proceeds would sit in cash until the next schedule.
        redeploy = self.seq == self.redeploy_at
        scheduled = tradable in (0, 6) or since >= REBALANCE_EVERY or redeploy
        # Guardrail insurance: if fills are scarce late in a ~72-bar window,
        # rebalance with a tighter band so the 8-trade minimum is met.
        band = DRIFT_BAND
        if tradable >= 36 and self.trades + self.orders_sent < 8:
            band = 0.02
            scheduled = scheduled or since >= MIN_GAP
        if not scheduled and not underweight:
            return []

        # Sells first (proceeds land next bar), then buys with cash on hand.
        # On a redeploy bar only buys run, so it cannot churn.
        for sym in ([] if redeploy else self.symbols):
            cur = current[sym]
            tgt = targets.get(sym, 0.0)
            if cur <= 0:
                continue
            if tgt <= 0.01 and cur > 0.02:
                sell(sym, 1.0)
                if scores.get(sym) is not None and scores[sym] < 0:
                    self.cooldown_until[sym] = self.seq + 4
            elif cur - tgt > band:
                sell(sym, (cur - tgt) / cur)

        cash = self.cash
        min_notional = int(self.hello["fees"]["min_notional_quote_units"])
        buys = []
        for sym, tgt in sorted(targets.items(), key=lambda kv: -kv[1]):
            if self.seq < self.cooldown_until.get(sym, -1):
                continue
            gap = tgt - current[sym]
            if gap <= band and current[sym] > 0:
                continue
            if gap <= 0:
                continue
            notional = int(gap * self.equity)
            notional = min(notional, cash)
            if notional < max(min_notional, int(MIN_TRADE_FRAC * self.equity)):
                continue
            buys.append((sym, notional))
            cash -= notional
        for sym, notional in buys:
            orders.append({
                "side": "buy", "symbol": sym,
                "notional_quote_units": str(notional),
                "max_slippage_bps": BUY_SLIPPAGE_BPS,
            })

        if any(o["side"] == "sell" for o in orders) and not redeploy:
            self.redeploy_at = self.seq + 1
        if orders and not redeploy:
            self.last_rebalance = self.seq
        return self._finalise(orders)

    def _finalise(self, orders):
        cap = int(self.hello["caps"]["max_orders_per_bar"])
        orders = orders[:cap]
        out = []
        for order in orders:
            self.orders_sent += 1
            out.append({"client_id": "o%d" % self.orders_sent, **order})
        # Wire order of keys is irrelevant to JSON, but keep it stable.
        return [
            {k: o[k] for k in ("side", "client_id", "symbol",
                               "notional_quote_units" if o["side"] == "buy" else "qty",
                               "max_slippage_bps")}
            for o in out
        ]


def main():
    bot = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch" and bot is not None:
            bot.apply_batch(msg)
            reply = {"type": "reply", "seq": msg["seq"], "orders": bot.decide()}
            sys.stdout.write(json.dumps(reply, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
