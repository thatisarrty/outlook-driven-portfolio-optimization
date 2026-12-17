"""Portfolio accounting and pre-2026 fixed-weight and walk-forward studies."""

import numpy as np
import pandas as pd

from .optimization import Mandate, solve
from .risk_model import covariance, drawdown


def implement(returns: pd.DataFrame, targets: pd.DataFrame, bps: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trade at the previous close, then apply today's returns to drifted weights."""
    assets = list(returns.columns)
    if not returns.index.is_monotonic_increasing or returns.index.has_duplicates or returns.empty:
        raise ValueError("Implementation requires nonempty, ordered, unique dates")
    if (returns <= -1).any().any() or not np.isfinite(returns).all().all():
        raise ValueError("Invalid asset returns")
    pending = {day: w.to_numpy() for day, w in targets[assets].iterrows()}
    if returns.index[0] not in pending or not set(pending).issubset(returns.index):
        raise ValueError("Targets must begin on the first return date and match trading dates")
    current, wealth = pending[returns.index[0]], 1.0
    records, contributions = [], []
    for day, asset_returns in zip(returns.index, returns.to_numpy()):
        turnover = 0.0
        if day in pending:
            target = pending[day]
            turnover = np.abs(current - target).sum() / 2
            current = target
        cost = turnover * bps / 10000
        contributions.append(np.r_[wealth * (1 - cost) * current * asset_returns, -wealth * cost])
        gross = current @ (1 + asset_returns)
        net = (1 - cost) * gross
        records.append((net - 1, wealth * net, turnover, wealth * cost))
        wealth *= net
        current = current * (1 + asset_returns) / gross
    path = pd.DataFrame(records, columns=["return", "wealth", "turnover", "cost"], index=returns.index)
    attribution = pd.DataFrame(contributions, columns=[*assets, "transaction_cost"], index=returns.index)
    return path, attribution


def schedule(index: pd.DatetimeIndex, weights: pd.Series, frequency: str) -> pd.DataFrame:
    """Create known-in-advance target dates for fixed-weight implementations."""
    if frequency == "week":
        dates = index
    elif frequency == "month_end":
        dates = index[~index.to_period("M").duplicated()]
    elif frequency == "buy_and_hold":
        dates = index[:1]
    else:
        raise ValueError(frequency)
    return pd.DataFrame(np.tile(weights.to_numpy(), (len(dates), 1)), index=dates, columns=weights.index)


def metrics(path: pd.DataFrame, rf: float, annual: int, benchmark: pd.Series | None = None) -> dict:
    """Report observed return and sample-frequency risk, with geometric annualization."""
    returns = path["return"]
    excess = returns - ((1 + rf)**(1 / annual) - 1)
    vol = returns.std() * np.sqrt(annual)
    downside = np.sqrt(np.mean(np.minimum(excess, 0)**2) * annual)
    cagr = np.expm1(np.log1p(returns).sum() * annual / len(returns))
    dd = drawdown(returns).min()
    quantile = returns.quantile(.05)
    result = {
        "cumulative_return": path.wealth.iloc[-1] - 1, "annualized_return": cagr,
        "volatility": vol, "sharpe": excess.mean() * annual / vol if vol > 0 else np.nan,
        "sortino": excess.mean() * annual / downside if downside > 0 else np.nan,
        "max_drawdown": dd, "calmar": cagr / -dd if dd < 0 else np.nan,
        "period_var95": -quantile, "period_es95": -returns[returns <= quantile].mean(),
        "turnover": path.turnover.sum(), "cost_per_initial_eur": path.cost.sum(),
    }
    if benchmark is not None:
        active = returns - benchmark
        tracking_error = active.std() * np.sqrt(annual)
        result.update(
            excess_return=path.wealth.iloc[-1] - (1 + benchmark).prod(), tracking_error=tracking_error,
            information_ratio=active.mean() * annual / tracking_error if tracking_error > 1e-12 else np.nan,
        )
    return result


def walk_forward_targets(weekly: pd.DataFrame, mandate: Mandate, lookback: int, cash: pd.Series):
    """Calculate monthly targets using trailing observations ending before the first holding week."""
    sample = weekly.iloc[lookback:]
    dates = sample.index[~sample.index.to_period("M").duplicated()]
    weights = {"Reference": [], "Rolling minimum variance": [], "Historical mean-variance": []}
    timing = []
    for date in dates:
        history = weekly.loc[weekly.index < date].tail(lookback)
        end = history.index[-1]
        observed_cash = cash.loc[:end]
        rf = float(observed_cash.iloc[-1]) if len(observed_cash) else 0.0
        mu = history.mean().to_numpy() * 52
        sigma = covariance(history, 52).to_numpy()
        weights["Reference"].append(mandate.reference)
        weights["Rolling minimum variance"].append(solve(mu, sigma, mandate, objective="variance"))
        weights["Historical mean-variance"].append(solve(
            mu, sigma, mandate, objective="robust", uncertainty=np.zeros(len(mu)),
            risk_aversion=8, uncertainty_aversion=0,
        ))
        timing.append((date, history.index[0], end, rf))
    return (
        {name: pd.DataFrame(values, index=dates, columns=weekly.columns) for name, values in weights.items()},
        pd.DataFrame(timing, columns=["holding_start", "estimation_start", "estimation_end", "cash_at_estimation"]),
    )


def historical(weekly: pd.DataFrame, weights: pd.DataFrame, mandate: Mandate,
               settings: dict, cash: pd.Series, output):
    """Run the historical replay and a distinct generic real-time allocation experiment."""
    if weekly.index.max() > pd.Timestamp(settings["cutoff"]):
        raise ValueError("Post-cutoff historical sample")
    directory = output / "tables"
    fixed = {}
    for name in ["Reference", "Preliminary", "Final"]:
        targets = schedule(weekly.index, weights.loc[name], "week")
        fixed[name], _ = implement(weekly, targets, 0)
    paths = pd.DataFrame({name: path.wealth for name, path in fixed.items()})
    returns = pd.DataFrame({name: path["return"] for name, path in fixed.items()})
    fixed_stats = pd.DataFrame({name: metrics(path, 0, 52) for name, path in fixed.items()}).T
    paths.to_csv(directory / "historical_wealth.csv")
    drawdown(returns).to_csv(directory / "historical_drawdowns.csv")
    fixed_stats.to_csv(directory / "historical_metrics.csv")
    rolling_returns = (1 + returns).rolling(52).apply(np.prod, raw=True) - 1
    rolling = pd.concat({"trailing_return": rolling_returns, "volatility": returns.rolling(52).std() * np.sqrt(52)}, axis=1)
    rolling.to_csv(directory / "historical_rolling_metrics.csv")
    equities = weekly.iloc[:, :3].mean(axis=1)
    bonds = weekly.iloc[:, 3:7].mean(axis=1)
    pd.DataFrame({"equity_bond": equities.rolling(52).corr(bonds),
                  "equity_gold": equities.rolling(52).corr(weekly.gold),
                  "bond_gold": bonds.rolling(52).corr(weekly.gold)}).to_csv(directory / "historical_rolling_correlations.csv")

    periods = {"COVID shock": ("2020-02-19", "2020-03-23"),
               "2022 inflation shock": ("2022-01-03", "2022-10-14"),
               "2018 Q4 selloff": ("2018-10-01", "2018-12-24")}
    stress = []
    for name, (start, end) in periods.items():
        for portfolio, ret in returns.loc[start:end].items():
            stress.append((name, portfolio, len(ret), (1 + ret).prod() - 1, drawdown(ret).min(),
                           equities.loc[start:end].corr(bonds.loc[start:end])))
    pd.DataFrame(stress, columns=["window", "portfolio", "weeks", "return", "max_drawdown",
                                  "equity_bond_corr_weekly"]).to_csv(directory / "historical_stress.csv", index=False)
    targets, timing = walk_forward_targets(weekly, mandate, settings["lookback_weeks"], cash)
    timing.to_csv(directory / "walk_forward_timing.csv", index=False)
    pd.concat(targets, names=["strategy", "holding_start"]).to_csv(directory / "walk_forward_weights.csv")
    results, wealth = [], {}
    sample = weekly.loc[timing.holding_start.iloc[0]:]
    for bps in settings["cost_sensitivity_bps"]:
        for name, allocation in targets.items():
            path, _ = implement(sample, allocation, bps)
            results.append({"strategy": name, "cost_bps": bps, **metrics(path, 0, 52)})
            if bps == settings["transaction_cost_bps"]:
                wealth[name] = path.wealth
    pd.DataFrame(results).to_csv(directory / "walk_forward_metrics.csv", index=False)
    pd.DataFrame(wealth).to_csv(directory / "walk_forward_wealth.csv")
