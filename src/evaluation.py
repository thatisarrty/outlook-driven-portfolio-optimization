"""Evaluate only frozen 2025 decisions against a distinct 2026 market dataset."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .backtesting import implement, metrics, schedule
from .data_loader import load_window
from .freeze import read_frozen
from .preprocessing import eur_levels
from .risk_model import drawdown
from .run_paths import run_data


def holdout_returns(market, artifact, through):
    """Require a common pre-period anchor and reject out-of-window observations."""
    cutoff = pd.Timestamp(artifact["cutoff"])
    end = pd.Timestamp(through)
    for observations in market.values():
        if observations.index.max() > end:
            raise ValueError("Unexpected observations beyond the holdout end date")
    levels = eur_levels(market, artifact["universe"], artifact["series"])
    common = pd.concat(levels, axis=1, join="inner").sort_index()
    anchor = common.loc[:cutoff].tail(1)
    live = common.loc[common.index > cutoff]
    if anchor.empty or live.empty or (cutoff - anchor.index[-1]).days > 3:
        raise ValueError("A common year-end anchor and subsequent observations are required")
    return pd.concat([anchor, live]).pct_change(fill_method=None).iloc[1:], anchor.index[-1]


def evaluate(output, through: str | None = None, download: bool = True):
    """Load frozen weights, price their realizations and write evaluation-only artifacts."""
    directory = output / "tables"
    document = read_frozen(directory / "frozen_portfolio.json")
    portfolio = document["portfolio"]
    now = datetime.now(ZoneInfo("Europe/Zagreb")).date() - timedelta(days=1)
    through = through or min(now.isoformat(), portfolio["forecast_end"])
    through = pd.Timestamp(through).date().isoformat()
    if not portfolio["cutoff"] < through <= min(now.isoformat(), portfolio["forecast_end"]):
        raise ValueError("Holdout end must be a completed local calendar day in 2026")
    market = load_holdout(output, portfolio, through, download)
    returns, anchor = holdout_returns(market, portfolio, through)
    weights = pd.DataFrame.from_dict(portfolio["weights"], orient="index")[portfolio["assets"]]
    records, wealth, losses, attributions = [], {}, {}, []
    conventions = portfolio["rebalancing"]
    for frequency in [conventions["primary"], conventions["secondary"]]:
        paths = {}
        for name, w in weights.iterrows():
            targets = schedule(returns.index, w, frequency)
            path, linked = implement(returns, targets, conventions["cost_bps"])
            paths[name] = path
            if abs(linked.sum().sum() - (path.wealth.iloc[-1] - 1)) > 1e-9:
                raise ValueError("2026 contributions do not reconcile with portfolio return")
            for asset, change in linked.sum().items():
                attributions.append((frequency, name, asset, change))
        for name, path in paths.items():
            records.append({"implementation": frequency, "portfolio": name,
                            **metrics(path, portfolio["risk_free"], 252, paths["Reference"]["return"])})
        if frequency == conventions["primary"]:
            wealth = pd.DataFrame({key: value.wealth for key, value in paths.items()})
            losses = pd.DataFrame({key: drawdown(value["return"]) for key, value in paths.items()})

    first, last = returns.index[0], returns.index[-1]
    expected = pd.Series(portfolio["expected_returns"], name="full_year_forecast")
    realized = (1 + returns).prod().sub(1).rename("realized")
    fraction = min(1, (last - anchor).days / (pd.Timestamp(portfolio["forecast_end"]) - anchor).days)
    forecast = pd.concat([expected, realized], axis=1)
    forecast["elapsed_horizon_proxy"] = (1 + forecast.full_year_forecast)**fraction - 1
    forecast["error_vs_annual"] = forecast.realized - forecast.full_year_forecast
    forecast["error_vs_elapsed_proxy"] = forecast.realized - forecast.elapsed_horizon_proxy
    forecast["absolute_error_vs_annual"] = forecast.error_vs_annual.abs()
    forecast["absolute_error_vs_elapsed_proxy"] = forecast.error_vs_elapsed_proxy.abs()
    forecast["expected_rank"] = forecast.full_year_forecast.rank(ascending=False)
    forecast["realized_rank"] = forecast.realized.rank(ascending=False)
    forecast["direction_correct"] = np.sign(forecast.realized) == np.sign(forecast.full_year_forecast)
    forecast["native_quote_return"] = pd.Series({
        asset: market[portfolio["universe"][asset]["series"]].asof(last)
        / market[portfolio["universe"][asset]["series"]].asof(anchor) - 1
        for asset in portfolio["assets"]
    })
    forecast["quote_currency_translation"] = forecast.realized - forecast.native_quote_return
    ranks_expected, ranks_actual = forecast.expected_rank.to_numpy(), forecast.realized_rank.to_numpy()
    i, j = np.triu_indices(len(forecast), 1)
    pairs = np.sign(ranks_expected[i] - ranks_expected[j]) == np.sign(ranks_actual[i] - ranks_actual[j])
    summary = pd.DataFrame([{
        "anchor": anchor.date(), "first_return": first.date(), "last_observation": last.date(),
        "requested_through": through, "trading_observations": len(returns), "horizon_fraction": fraction,
        "label": "2026 YTD" if last < pd.Timestamp(portfolio["forecast_end"]) else "2026 full year",
        "mae_vs_annual": forecast.error_vs_annual.abs().mean(),
        "rmse_vs_annual": np.sqrt(forecast.error_vs_annual.pow(2).mean()),
        "mae_vs_elapsed_proxy": forecast.error_vs_elapsed_proxy.abs().mean(),
        "rmse_vs_elapsed_proxy": np.sqrt(forecast.error_vs_elapsed_proxy.pow(2).mean()),
        "pearson": expected.corr(realized), "spearman": expected.corr(realized, method="spearman"),
        "correct_directions": int(forecast.direction_correct.sum()), "correct_rank_pairs": int(pairs.sum()),
        "rank_pairs": len(pairs), "assets": len(forecast), "freeze_sha256": document["sha256"],
        "usd_change_in_eur": market["eurusd"].asof(anchor) / market["eurusd"].asof(last) - 1,
    }])
    for filename, frame in {
        "evaluation_2026_metrics": pd.DataFrame(records).set_index(["implementation", "portfolio"]),
        "evaluation_2026_wealth": wealth, "evaluation_2026_drawdowns": losses,
        "evaluation_2026_contributions": pd.DataFrame(
            attributions, columns=["implementation", "portfolio", "asset", "contribution"]
        ).set_index(["implementation", "portfolio", "asset"]),
        "evaluation_2026_forecasts": forecast,
    }.items():
        frame.to_csv(directory / f"{filename}.csv")
    summary.to_csv(directory / "evaluation_2026_summary.csv", index=False)
    return summary.iloc[0]


def load_holdout(output, portfolio, through, download):
    """Read or download holdout prices using the selected run's isolated cache."""
    data = run_data(output)
    market, _ = load_window(portfolio["series"], "2025-12-22", through, data / "raw" / "holdout_2026",
                            data / "metadata" / "holdout_2026.csv", download)
    return market
