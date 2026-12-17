"""Historical covariance, tail measures and dependence diagnostics."""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import LedoitWolf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch


def covariance(returns: pd.DataFrame, annual: int, shrinkage: bool = True) -> pd.DataFrame:
    """Estimate and annualize covariance on a complete common sample."""
    data = returns.to_numpy()
    if len(returns) <= returns.shape[1] or not np.isfinite(data).all():
        raise ValueError("Invalid common return sample for covariance")
    matrix = LedoitWolf().fit(data).covariance_ if shrinkage else np.cov(data, rowvar=False)
    if np.linalg.eigvalsh(matrix).min() < -1e-12:
        raise ValueError("Covariance must be positive semidefinite")
    return pd.DataFrame(matrix * annual, index=returns.columns, columns=returns.columns)


def drawdown(returns: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Compute peak-to-trough paths with initial wealth fixed at one."""
    wealth = (1 + returns).cumprod()
    return wealth / wealth.cummax().clip(lower=1) - 1


def tail(returns: pd.Series | np.ndarray) -> tuple[float, float]:
    """Report 95% historical VaR and expected shortfall as positive loss magnitudes."""
    lower = np.quantile(returns, .05)
    return -float(lower), -float(np.mean(returns[returns <= lower]))


def risk_metrics(returns: pd.DataFrame, annual: int) -> pd.DataFrame:
    """Summarize realized historical risk. Tail metrics use the native sampling period."""
    rows = []
    for asset, x in returns.items():
        var, es = tail(x)
        jb = stats.jarque_bera(x).pvalue
        ljung = acorr_ljungbox(x, lags=[10], return_df=True)["lb_pvalue"].iloc[0]
        arch = het_arch(x, nlags=10)[1]
        rows.append((asset, (1 + x).prod()**(annual / len(x)) - 1,
                     x.std() * np.sqrt(annual), np.sqrt(x.clip(upper=0).pow(2).mean() * annual),
                     drawdown(x).min(), var, es, x.skew(), x.kurt(), jb,
                     x.autocorr(), ljung, arch))
    return pd.DataFrame(rows, columns=[
        "asset", "historical_cagr", "volatility", "downside_volatility", "max_drawdown",
        "var95_period_loss", "es95_period_loss", "skewness", "excess_kurtosis",
        "jarque_bera_p", "lag1_autocorrelation", "ljung_box10_p", "arch10_p",
    ]).set_index("asset")


def risk_contribution(weights: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Euler decomposition of portfolio volatility in percentage-point units."""
    variance = weights @ sigma @ weights
    if variance <= 0:
        raise ValueError("Positive portfolio variance required")
    return weights * (sigma @ weights) / np.sqrt(variance)
