"""Reconcile the published results against cached prices, formulas and constraints."""

import logging

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import rankdata

from .evaluation import load_holdout
from .freeze import read_frozen
from .preprocessing import eur_levels
from .research_stages import frozen_context
from .simulation import simulate


def account(returns, targets, bps):
    """Reprice portfolios with monetary holdings as an independent accounting check."""
    assets = list(returns.columns)
    target = targets.loc[:, assets]
    dates = set(target.index)
    holdings = target.iloc[0].to_numpy().copy()
    initial = holdings.sum()
    attribution = np.zeros(len(assets) + 1)
    records = []
    for day, changes in returns.iterrows():
        opening = holdings.sum()
        turnover = cost = 0.0
        if day in dates:
            desired = opening * target.loc[day].to_numpy()
            turnover = abs(desired - holdings).sum() / (2 * opening)
            cost = opening * turnover * bps / 10000
            holdings = desired * (opening - cost) / opening
        gains = holdings * changes.to_numpy()
        attribution += np.r_[gains, -cost] / initial
        holdings += gains
        records.append((holdings.sum() / opening - 1, holdings.sum() / initial, turnover, cost / initial))
    return pd.DataFrame(records, index=returns.index, columns=["return", "wealth", "turnover", "cost"]), attribution


def check_metrics(path, observed, annualization, cash, reference=None):
    """Independently verify risk, cost and tracking definitions."""
    r = path["return"].to_numpy()
    excess = r - np.expm1(np.log1p(cash) / annualization)
    dd = path.wealth / path.wealth.cummax().clip(lower=1) - 1
    cagr = np.exp(np.log1p(r).mean() * annualization) - 1
    vol = r.std(ddof=1) * np.sqrt(annualization)
    q = np.percentile(r, 5)
    prices = {
        "cumulative_return": path.wealth.iloc[-1] - 1, "annualized_return": cagr,
        "volatility": vol, "sharpe": excess.mean() * annualization / vol,
        "sortino": excess.mean() * annualization / np.sqrt(np.mean(np.minimum(excess, 0)**2) * annualization),
        "max_drawdown": dd.min(), "calmar": cagr / abs(dd.min()),
        "period_var95": -q, "period_es95": -r[r <= q].mean(),
        "turnover": path.turnover.sum(), "cost_per_initial_eur": path.cost.sum(),
    }
    if reference is not None:
        relative = r - reference["return"].to_numpy()
        tracking = relative.std(ddof=1) * np.sqrt(annualization)
        prices.update(excess_return=path.wealth.iloc[-1] - reference.wealth.iloc[-1],
                      tracking_error=tracking,
                      information_ratio=relative.mean() * annualization / tracking if tracking > 1e-12 else np.nan)
    np.testing.assert_allclose(observed[list(prices)].astype(float), list(prices.values()), atol=1e-10, rtol=0)


def audit(output):
    """Recompute and cross-check results across all four stages, without refreshing data."""
    directory = output / "tables"
    portfolios = output / "portfolios"
    document = read_frozen(directory / "frozen_portfolio.json")
    p, _, _, model, expected, historical_returns, _ = frozen_context(output)
    assets = p["assets"]
    weekly = historical_returns["weekly"]
    weights = pd.DataFrame.from_dict(p["weights"], orient="index")[assets]
    mu, sigma, uncertainty = expected["median"].to_numpy(), pd.DataFrame(p["covariance"]).loc[assets, assets].to_numpy(), expected.uncertainty.to_numpy()
    checks = []

    def passed(section, detail):
        checks.append((section, detail))
        logging.info("PASS %s · %s", section, detail)

    def csv(name, index=0, dates=False):
        return pd.read_csv(directory / f"{name}.csv", index_col=index, parse_dates=dates)

    sources = csv("source_return_bridges")
    recalc = sources.local_return.copy()
    usd = sources.terminal_eurusd.notna()
    recalc.loc[usd] = (1 + recalc.loc[usd]) * model["fx0"] / sources.loc[usd, "terminal_eurusd"] - 1
    np.testing.assert_allclose(recalc, sources.eur_return, atol=1e-10, rtol=0)
    direct = recalc.groupby(level=0).median().reindex(assets)
    np.testing.assert_allclose(mu, direct, atol=1e-10, rtol=0)
    np.testing.assert_allclose(csv("expected_returns").loc[assets, "median"], mu, atol=1e-10, rtol=0)
    np.testing.assert_allclose(uncertainty, np.maximum(
        recalc.groupby(level=0).std().reindex(assets).fillna(0),
        [model["uncertainty_floor"][asset] for asset in assets],
    ), atol=1e-10, rtol=0)
    sample = np.cov(weekly.to_numpy().T, ddof=1) * 52
    np.testing.assert_allclose(csv("sample_covariance").loc[assets, assets], sample, atol=1e-10, rtol=0)
    np.testing.assert_allclose(csv("shrinkage_covariance").loc[assets, assets], sigma, atol=1e-10, rtol=0)
    np.testing.assert_allclose(csv("historical_correlations").loc[assets, assets], np.corrcoef(weekly.to_numpy().T), atol=1e-10, rtol=0)
    assert np.linalg.eigvalsh(sigma).min() > 0
    passed("Return and risk inputs", f"{len(sources)} EUR return bridges, eight median forecasts and covariance reconciliation")

    comparison = pd.read_csv(portfolios / "portfolio_comparison.csv", index_col=0)
    frozen_weights = pd.read_csv(portfolios / "portfolio_weights.csv", index_col=0).loc[weights.index, assets]
    np.testing.assert_allclose(frozen_weights, weights, atol=1e-10, rtol=0)
    w = weights.to_numpy()
    vol = np.sqrt(np.einsum("ni,ij,nj->n", w, sigma, w))
    np.testing.assert_allclose(comparison.loc[weights.index, "expected_return"], w @ mu, atol=1e-10, rtol=0)
    np.testing.assert_allclose(comparison.loc[weights.index, "volatility"], vol, atol=1e-10, rtol=0)
    np.testing.assert_allclose(comparison.loc[weights.index, "sharpe"], (w @ mu - p["risk_free"]) / vol, atol=1e-9, rtol=0)
    position = weights.loc["Final"].to_numpy()
    contributions = pd.read_csv(portfolios / "final_contributions.csv", index_col=0).loc[assets]
    np.testing.assert_allclose(contributions.return_contribution, position * mu, atol=1e-10, rtol=0)
    np.testing.assert_allclose(contributions.volatility_contribution,
                               position * (sigma @ position) / vol[weights.index.get_loc("Final")], atol=1e-10, rtol=0)
    compliance = pd.read_csv(portfolios / "all_compliance.csv", index_col=[0, 1])
    assert len(compliance) == len(weights) * (1 + len(assets) + len(p["constraints"]["groups"]))
    assert compliance.compliant.all()
    frontier = pd.read_csv(portfolios / "efficient_frontier.csv")
    group = p["constraints"]["groups"]
    g = np.array([[asset in rule["assets"] for asset in assets] for rule in group.values()], dtype=float)
    bounds = [p["constraints"]["assets"][asset] for asset in assets]
    lower, upper = np.array([rule["limits"] for rule in group.values()]).T
    for allocation in np.r_[frontier[assets].to_numpy(), position[None, :]]:
        # A first-order certificate for convex variance minimization at this return.
        gradient = 2 * sigma @ allocation
        feasible = linprog(gradient, A_ub=np.vstack([g, -g, -mu]),
                           b_ub=np.r_[upper, -lower, -allocation @ mu],
                           A_eq=np.ones((1, len(assets))), b_eq=[1], bounds=bounds)
        assert feasible.success
        assert gradient @ allocation - feasible.fun < 2e-7
    passed("Construction", f"{len(compliance)} allocation checks, Euler contributions and {len(frontier)+1} independent frontier certificates")

    scenario_dir = output / "scenarios"
    asset_scenarios = pd.read_csv(scenario_dir / "scenario_asset_returns.csv", index_col=0)[assets]
    published = pd.read_csv(scenario_dir / "scenario_returns.csv", index_col=0).loc[asset_scenarios.index, weights.index]
    np.testing.assert_allclose(published, asset_scenarios @ weights.T, atol=1e-10, rtol=0)
    probs = pd.read_csv(scenario_dir / "kkr_equity_probabilities.csv")
    np.testing.assert_allclose(probs.probability.sum(), 1)
    passed("Scenarios", f"{asset_scenarios.shape[0]} shocks applied to {len(weights)} portfolios")

    fixed_stats, fixed_wealth = csv("historical_metrics"), csv("historical_wealth", dates=True)
    for name in fixed_stats.index:
        targets = pd.DataFrame(np.tile(weights.loc[name].to_numpy(), (len(weekly), 1)), index=weekly.index, columns=assets)
        path, _ = account(weekly, targets, 0)
        np.testing.assert_allclose(fixed_wealth[name], path.wealth, atol=1e-10, rtol=0)
        check_metrics(path, fixed_stats.loc[name], 52, 0)
    schedule = csv("walk_forward_weights", [0, 1], [1])
    timing = csv("walk_forward_timing", None, ["holding_start", "estimation_start", "estimation_end"])
    assert (timing.estimation_end < timing.holding_start).all()
    stats = csv("walk_forward_metrics", [0, 1])
    for name, cost in stats.index:
        target = schedule.loc[name]
        assert target.index.equals(pd.DatetimeIndex(timing.holding_start))
        path, _ = account(weekly.loc[target.index[0]:], target, cost)
        check_metrics(path, stats.loc[(name, cost)], 52, 0)
    passed("Pre-2026 history", f"Three fixed allocations, {len(timing)} walk-forward decision dates and {len(stats)} strategy-cost combinations")

    simulation, _, _, _ = simulate(weekly, mu, sigma, uncertainty, weights, p["settings"])
    published_sim = csv("simulation_metrics", None)
    pd.testing.assert_frame_equal(simulation, published_sim, check_exact=False, atol=1e-10, rtol=0)
    for suffix in ("95", "99"):
        assert (simulation["es_" + suffix] >= simulation["var_" + suffix]).all()
    gaussian = simulation.set_index(["model", "portfolio"]).loc["Gaussian"]
    weekly_drift = np.expm1(np.log1p(mu) / 52)
    analytic_mean = np.expm1(52 * np.log1p(weights.loc[gaussian.index] @ weekly_drift))
    np.testing.assert_allclose(gaussian.mean_return, analytic_mean, atol=.004, rtol=0)
    perturbed = csv("forecast_perturbations", [0, 1])
    np.testing.assert_allclose(perturbed.xs("75/25 rule", level=1).one_way_change,
                               .75 * perturbed.xs("Robust", level=1).one_way_change, atol=1e-10, rtol=0)
    passed("Simulations and sensitivities", f"Recreated {len(simulation)} summaries at {p['settings']['paths']:,} paths per model and checked the Gaussian analytical mean")

    meta = csv("evaluation_2026_summary", None).iloc[0]
    assert meta.freeze_sha256 == document["sha256"]
    market = load_holdout(output, p, meta.requested_through, False)
    levels = pd.concat(eur_levels(market, p["universe"], p["series"]), axis=1, join="inner").loc[meta.anchor:meta.last_observation, assets]
    actual_returns = levels.pct_change(fill_method=None).iloc[1:]
    assert meta.trading_observations == len(actual_returns) and actual_returns.index.min() > pd.Timestamp(p["cutoff"])
    actual = csv("evaluation_2026_metrics", [0, 1])
    linked = csv("evaluation_2026_contributions", [0, 1, 2]).sort_index()
    for method in actual.index.get_level_values(0).unique():
        paths = {}
        dates = actual_returns.index
        trade_dates = dates[~dates.to_period("M").duplicated()] if method == "month_end" else dates[:1]
        for name, allocation in weights.iterrows():
            targets = pd.DataFrame(np.tile(allocation.to_numpy(), (len(trade_dates), 1)), index=trade_dates, columns=assets)
            paths[name], share = account(actual_returns, targets, p["rebalancing"]["cost_bps"])
            np.testing.assert_allclose(linked.loc[(method, name)].contribution.reindex([*assets, "transaction_cost"]),
                                       share, atol=1e-10, rtol=0)
        for name, path in paths.items():
            check_metrics(path, actual.loc[(method, name)], 252, p["risk_free"], paths["Reference"])
    realized = (levels.iloc[-1] / levels.iloc[0] - 1).to_numpy()
    forecast = csv("evaluation_2026_forecasts").loc[assets]
    np.testing.assert_allclose(realized, forecast.realized, atol=1e-10, rtol=0)
    np.testing.assert_allclose(mu, forecast.full_year_forecast, atol=1e-10, rtol=0)
    error = realized - (np.power(1 + mu, meta.horizon_fraction) - 1)
    np.testing.assert_allclose(forecast.error_vs_elapsed_proxy, error, atol=1e-10, rtol=0)
    np.testing.assert_allclose([meta.mae_vs_elapsed_proxy, meta.rmse_vs_elapsed_proxy, meta.pearson, meta.spearman],
                               [abs(error).mean(), np.sqrt((error**2).mean()), np.corrcoef(mu, realized)[0, 1],
                                np.corrcoef(rankdata(mu), rankdata(realized))[0, 1]], atol=1e-10, rtol=0)
    assert meta.correct_directions == (np.sign(realized) == np.sign(mu)).sum()
    passed("2026 evaluation", f"{len(actual)} portfolio replays, linked contributions and eight provisional forecast errors")

    pd.DataFrame(checks, columns=["section", "checks_passed"]).to_csv(directory / "calculation_audit.csv", index=False)
