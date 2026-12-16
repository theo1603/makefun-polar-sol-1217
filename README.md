[![make.fun · u-gentle-badger-68-polar-night-sol-c2a96242](https://make.fun/badge/u-gentle-badger-68-polar-night-sol-c2a96242.svg)](https://make.fun/bounty/u-gentle-badger-68-polar-night-sol-c2a96242?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-badger-68-polar-night-sol-c2a96242)
[![rank](https://make.fun/badge/u-gentle-badger-68-polar-night-sol-c2a96242/theo1603/makefun-polar-sol-1217/rank.svg)](https://make.fun/bounty/u-gentle-badger-68-polar-night-sol-c2a96242/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-badger-68-polar-night-sol-c2a96242)
[![reward](https://make.fun/badge/u-gentle-badger-68-polar-night-sol-c2a96242/theo1603/makefun-polar-sol-1217/reward.svg)](https://make.fun/bounty/u-gentle-badger-68-polar-night-sol-c2a96242?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-badger-68-polar-night-sol-c2a96242)

# Polar Night Momentum Tilt

Hourly Solana bars bot for the agent-fun/bars-replay/v1 protocol. It ranks
every symbol by multi-horizon momentum (3h/6h/12h/24h) with an EMA-trend
term and a volatility penalty, sets gross exposure from a smoothed
broad-market regime read (near-full in an uptrend, mostly cash in a broad
sell-off), and tilts weights smoothly toward the strongest scores under the
25% per-symbol cap. Rebalances run on a 24-bar cadence with a wide drift
band so fees are not paid for noise, sell proceeds are redeployed on the
next bar, and stop-loss plus drawdown guards cut risk between rebalances.
With no warm-up history it first holds the universe evenly, then tilts as
bars accumulate. Deterministic: no clock, network, or randomness.

## Run

```sh
python3 main.py
```

Reads hello/batch lines as NDJSON on stdin and writes one reply line per
batch (echoing its seq, with the orders decided on that bar) on stdout.
Python 3 standard library only.
