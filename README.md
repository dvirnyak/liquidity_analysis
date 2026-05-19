# Portfolio Liquidity Risk (L2 Order Book)

Empirical study of **limit order book (LOB) liquidity** and **portfolio liquidation risk** on Binance **BTCUSDT** L2 data ([Kaggle `fast42/btcusdt-l2-order-book-binance-128-188`](https://www.kaggle.com/datasets/fast42/btcusdt-l2-order-book-binance-128-188)).

**Hypotheses**

| ID | Statement |
|----|-----------|
| **H1** | Liquidity deterioration precedes higher volatility |
| **H2** | Price impact (Kyle λ) rises in stressed liquidity regimes |
| **H3** | Scheduled execution (TWAP / VWAP / Almgren–Chriss) reduces liquidation cost vs immediate sale |

**Methods:** spread, depth, imbalance, realized vol · Kyle regression · simplified Almgren–Chriss · classical & liquidity-adjusted VaR.

**Data note:** ~600 irregular L2 snapshots per week in this export — suitable for a reproducible pipeline and qualitative conclusions; dense 1 Hz LOB is recommended for stronger inference on H1.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .

# Place Kaggle zip as archive.zip (or extract CSVs under data/raw/kaggle_l2/)
python -m liquidity_risk prepare
python -m liquidity_risk run
```

Outputs: `outputs/tables/`, `outputs/figures/`, `outputs/figures/presentation/` (H1–H3 slides).

```bash
python -m liquidity_risk figures   # presentation plots only
python -m liquidity_risk run --no-var
```

Config: `config.yaml` (position size, L2 levels, Almgren `gamma`, impact λ).

## Layout

```
src/liquidity_risk/   library (data, features, experiments, risk, plotting)
notebooks/            optional walkthrough
config.yaml
docs/METHODOLOGY.md   alignment with paper
```
# liquidity_analysis
