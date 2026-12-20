# Sovereign Yield Curve (Nelson–Siegel–Svensson), Bond KRDs & Bank ALM Lab

**Live Interactive Workbench:** [https://atacankck.github.io/sovereign-yield-curve-alm/](https://atacankck.github.io/sovereign-yield-curve-alm/)

An institutional fixed-income, sovereign rates, and banking Asset–Liability Management (ALM) quantitative workbench powered directly by live official **U.S. Department of the Treasury** daily par yield curves (`1,742` trading days, 2020–2026) and **European Central Bank (ECB)** Euro-Area AAA zero-coupon sovereign curves (`1,781` trading days, 2020–2026).

## Live Sovereign Market Snapshot (December 2026)

| Sovereign Curve | 2Y | 10Y | 30Y | 2s10s Slope | Nelson–Siegel RMSE | Svensson RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **U.S. Treasury (`2026-12-18`)** | `4.81%` | `4.98%` | `5.37%` | `+17.0 bps` | `10.71 bps` | **`2.49 bps`** |
| **Euro-Area AAA / ECB (`2026-12-17`)** | `2.97%` | `3.21%` | `3.60%` | `+24.4 bps` | `5.19 bps` | **`1.89 bps`** |
| **Transatlantic 10Y Spread (US − Euro)** | — | **`+176.6 bps`** | — | — | — | — |

## Key Quantitative Insights Demonstrated

1. **Parametric Yield Curve & Forward Extraction (`engine/yield_curve.py`):** Fits both **Nelson–Siegel (1987)** and **Svensson (1994)** models via variable projection (closed-form OLS on $\beta_0, \beta_1, \beta_2, \beta_3$ nested inside nonlinear decay optimization for $\tau_1, \tau_2$), reducing RMSE from `10.71 → 2.49 bps` (US) and `5.19 → 1.89 bps` (Euro AAA) while extracting smooth instantaneous forward curves $f(\tau)$ and zero-coupon discount factors $P(\tau)$.
2. **Bond Analytics, Convexity Asymmetry & Key-Rate Durations (`engine/bond_analytics.py`):**
   - For the `$10M` par U.S. Treasury portfolio (`2Y–30Y`, MV `$9,580,472`, Modified Duration `7.147`, DV01 `$6,847 / bp`), partition-of-unity localized tent-bump **Key-Rate Durations** (`1Y, 2Y, 5Y, 10Y, 20Y, 30Y`) sum cleanly to effective continuous duration (`7.291`).
   - A `Parallel +100 bps` shock loses **`−$656,639`** (`−6.85%`), while `Parallel −100 bps` gains **`+$745,653`** (`+7.78%`)—isolating **`+$44,326` of positive convexity gain** on each side.
   - A `Belly Twist (+60 bps 5–10Y)` registers `$0` parallel duration impact yet causes a **`−$42,951`** exact loss, proving why institutional rates desks hedge along Key-Rate Duration buckets.
3. **Bank ALM Duration-Gap & Immunization (`engine/alm.py`):** Models an SVB-style regional bank (`$100M` assets, `9%` equity, `D_A = 5.8y`, `D_L = 1.2y`, leverage-adjusted `D_gap = 4.71y`). A `+200 bps` rate shock wipes out **`−94.7%` of bank equity**, whereas solving the exact duration-immunization target (`D_A* = 1.092y`, `92.2%` 6M T-Bills + `7.8%` 10Y Notes) eliminates duration gap and turns the same shock into a **`+5.0%` positive convexity cushion**.

## Quick Start

```bash
pip install -r requirements.txt
python scripts/fetch_and_run.py
pytest -v
python -m http.server 8000 --directory docs
```

## Author

**İsmail Atacan Küçük** — B.S. Economics, Bilkent University (Incoming Exchange Student, University of Mannheim).
Licensed under the [MIT License](LICENSE).
