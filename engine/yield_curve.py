"""Nelson-Siegel (1987) and Nelson-Siegel-Svensson (1994) parametric sovereign yield curve engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import minimize


def _ns_loadings(tau: np.ndarray, lam: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return slope factor L1(tau; lam) and curvature factor L2(tau; lam)."""
    x = np.maximum(np.asarray(tau, dtype=float), 1e-8) / max(lam, 1e-6)
    e = np.exp(-x)
    l1 = (1.0 - e) / x
    l2 = l1 - e
    return l1, l2


@dataclass(frozen=True)
class SvenssonFit:
    model: str  # "Nelson-Siegel" or "Svensson"
    beta0: float  # Long-run level (%)
    beta1: float  # Short-end slope (%)
    beta2: float  # Medium-term curvature (%)
    beta3: float  # Second curvature hump (%) (0.0 for Nelson-Siegel)
    tau1: float   # Decay parameter 1 (years)
    tau2: float   # Decay parameter 2 (years)
    rmse_bps: float
    max_abs_err_bps: float

    def spot_yield(self, tau: np.ndarray | float) -> np.ndarray:
        """Continuously compounded zero/par yield (%) at maturity tau (years)."""
        t = np.asarray(tau, dtype=float)
        l1, l2 = _ns_loadings(t, self.tau1)
        y = self.beta0 + self.beta1 * l1 + self.beta2 * l2
        if self.model == "Svensson" and abs(self.beta3) > 1e-12:
            _, l3 = _ns_loadings(t, self.tau2)
            y = y + self.beta3 * l3
        return y

    def forward_rate(self, tau: np.ndarray | float) -> np.ndarray:
        """Exact instantaneous forward rate f(tau) = d/dtau [tau * y(tau)] (%)."""
        t = np.maximum(np.asarray(tau, dtype=float), 1e-8)
        x1 = t / self.tau1
        e1 = np.exp(-x1)
        f = self.beta0 + self.beta1 * e1 + self.beta2 * x1 * e1
        if self.model == "Svensson" and abs(self.beta3) > 1e-12:
            x2 = t / self.tau2
            e2 = np.exp(-x2)
            f = f + self.beta3 * x2 * e2
        return f

    def discount_factor(self, tau: np.ndarray | float) -> np.ndarray:
        """Zero-coupon discount factor P(tau) = exp(-y(tau)/100 * tau)."""
        t = np.asarray(tau, dtype=float)
        y_dec = self.spot_yield(t) / 100.0
        return np.exp(-y_dec * t)

    def to_dict(self) -> Dict[str, float | str]:
        return {
            "model": self.model,
            "beta0": round(self.beta0, 4),
            "beta1": round(self.beta1, 4),
            "beta2": round(self.beta2, 4),
            "beta3": round(self.beta3, 4),
            "tau1": round(self.tau1, 4),
            "tau2": round(self.tau2, 4),
            "short_rate_limit_pct": round(self.beta0 + self.beta1, 3),
            "long_rate_limit_pct": round(self.beta0, 3),
            "rmse_bps": round(self.rmse_bps, 2),
            "max_abs_err_bps": round(self.max_abs_err_bps, 2),
        }


def fit_nelson_siegel(maturities: np.ndarray, yields_pct: np.ndarray) -> SvenssonFit:
    """Fit Nelson-Siegel (1987) via variable projection (exact linear OLS for betas given tau1)."""
    t = np.asarray(maturities, dtype=float)
    y = np.asarray(yields_pct, dtype=float)

    def solve_betas(tau1: float) -> Tuple[np.ndarray, float]:
        l1, l2 = _ns_loadings(t, tau1)
        X = np.column_stack([np.ones_like(t), l1, l2])
        betas, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ betas
        return betas, float(np.mean(resid**2))

    # Coarse grid search + local refinement avoids local minima
    grid = np.geomspace(0.25, 8.0, 60)
    best_tau1 = min(grid, key=lambda lam: solve_betas(float(lam))[1])
    res = minimize(lambda z: solve_betas(float(z[0]))[1], [best_tau1], bounds=[(0.15, 12.0)], method="L-BFGS-B")
    tau1 = float(res.x[0])
    betas, mse = solve_betas(tau1)
    fit = SvenssonFit(
        model="Nelson-Siegel",
        beta0=float(betas[0]),
        beta1=float(betas[1]),
        beta2=float(betas[2]),
        beta3=0.0,
        tau1=tau1,
        tau2=1.0,
        rmse_bps=float(np.sqrt(mse) * 100.0),
        max_abs_err_bps=float(np.max(np.abs(y - (betas[0] + betas[1] * _ns_loadings(t, tau1)[0] + betas[2] * _ns_loadings(t, tau1)[1]))) * 100.0),
    )
    return fit


def fit_svensson(maturities: np.ndarray, yields_pct: np.ndarray) -> SvenssonFit:
    """Fit Nelson-Siegel-Svensson (1994) via variable projection (exact OLS betas given tau1, tau2)."""
    t = np.asarray(maturities, dtype=float)
    y = np.asarray(yields_pct, dtype=float)

    def solve_betas(tau1: float, tau2: float) -> Tuple[np.ndarray, float]:
        if abs(tau1 - tau2) < 0.15:
            return np.zeros(4), 1e9
        l1, l2 = _ns_loadings(t, tau1)
        _, l3 = _ns_loadings(t, tau2)
        X = np.column_stack([np.ones_like(t), l1, l2, l3])
        # Tiny ridge prevents collinearity blowup on betas
        XtX = X.T @ X + 1e-7 * np.eye(4)
        betas = np.linalg.solve(XtX, X.T @ y)
        resid = y - X @ betas
        return betas, float(np.mean(resid**2))

    # 2D coarse grid search for (tau1, tau2) with tau1 < tau2
    t1_grid = [0.4, 0.8, 1.3, 2.0, 3.0]
    t2_grid = [2.5, 4.5, 7.0, 10.0, 14.0]
    best_pair = (1.3, 6.0)
    best_mse = 1e9
    for a in t1_grid:
        for b in t2_grid:
            if b - a < 0.5:
                continue
            _, mse = solve_betas(a, b)
            if mse < best_mse:
                best_mse = mse
                best_pair = (a, b)

    res = minimize(
        lambda z: solve_betas(float(z[0]), float(z[1]))[1],
        list(best_pair),
        bounds=[(0.2, 6.0), (1.2, 20.0)],
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-10, "maxiter": 600},
    )
    tau1 = float(np.clip(res.x[0], 0.2, 6.0))
    tau2 = float(np.clip(res.x[1], max(tau1 + 0.25, 1.2), 20.0))
    betas, mse = solve_betas(tau1, tau2)
    l1, l2 = _ns_loadings(t, tau1)
    _, l3 = _ns_loadings(t, tau2)
    fitted = betas[0] + betas[1] * l1 + betas[2] * l2 + betas[3] * l3
    return SvenssonFit(
        model="Svensson",
        beta0=float(betas[0]),
        beta1=float(betas[1]),
        beta2=float(betas[2]),
        beta3=float(betas[3]),
        tau1=tau1,
        tau2=tau2,
        rmse_bps=float(np.sqrt(np.mean((y - fitted) ** 2)) * 100.0),
        max_abs_err_bps=float(np.max(np.abs(y - fitted)) * 100.0),
    )
