# Methodology (paper alignment)

Matches the project write-up *Оценка риска ликвидности портфеля ценных бумаг*.

## Data

- Binance **BTCUSDT** L2 snapshots (Kaggle `fast42/btcusdt-l2-order-book-binance-128-188`)
- Long format: `timestamp, price, quantity, side, level`
- Signed flow proxy: \(\Delta V^{bid}_{topk} - \Delta V^{ask}_{topk}\) (no aggTrades)

## Metrics

| Metric | Formula |
|--------|---------|
| Spread | \(a - b\) |
| Relative spread | \((a-b)/m\) |
| Imbalance | \((V^{bid}-V^{ask})/(V^{bid}+V^{ask})\) |
| Realized vol | rolling std of mid returns |

## Experiments

1. **H1** — rolling corr(spread, vol), lagged `future_vol ~ spread + log(depth) + imbalance`
2. **H2** — Kyle: \(r_t = \alpha + \lambda q_t + \varepsilon_t\); λ by normal vs stressed spread regime
3. **H3** — liquidate **10 BTC** over 20 slices: Immediate, TWAP, VWAP, Almgren–Chriss (`gamma=0.1`, `impact_lambda=2e-4` in `config.yaml`)
4. **VaR** — historical return VaR + L2 liquidation buffer (optional)

## Reported findings (sparse sample)

- H1: limited power; depth coefficient most informative
- H2: |λ| higher in stress subsample
- H3: TWAP / Almgren–Chriss ≪ Immediate in execution cost
