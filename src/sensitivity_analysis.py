"""Compare portfolio forecasts with historical risk and scenario losses."""

import numpy as np
import pandas as pd

from .expected_returns import equity_return, expected_returns
from .optimization import best_efficient, efficient_points, solve
from .preprocessing import eur_return
from .risk_model import covariance, drawdown, tail


def compare(weights: pd.DataFrame, mu: np.ndarray, sigma: np.ndarray, weekly: pd.DataFrame,
            rf: float, scenario: pd.DataFrame) -> pd.DataFrame:
    """Combine forward metrics with historical weekly tails and deterministic scenarios."""
    rows = []
    for name, row in weights.iterrows():
        w = row.to_numpy()
        forecast, vol = w @ mu, np.sqrt(w @ sigma @ w)
        replay = weekly @ w
        var, es = tail(replay)
        rows.append((name, forecast, vol, (forecast - rf) / vol,
                     np.sqrt(replay.clip(upper=0).pow(2).mean() * 52), var, es,
                     drawdown(replay).min(), scenario[name].min(), scenario[name].idxmin(),
                     (row - weights.loc["Reference"]).abs().sum() / 2,
                     np.max(np.abs(w * (sigma @ w) / vol**2))))
    return pd.DataFrame(rows, columns=[
        "portfolio", "expected_return", "volatility", "sharpe", "downside_volatility",
        "weekly_var95_loss", "weekly_es95_loss", "historical_max_drawdown",
        "worst_scenario_return", "worst_scenario", "one_way_active_weight", "largest_risk_share",
    ]).set_index("portfolio")


def robustness(weekly, returns, hedged, alternate, forecasts, expected, model, mandate, settings):
    """Vary ex-ante return and risk inputs and compare robustness of allocation rules."""
    assets = mandate.assets
    mu, u = expected["median"].to_numpy(), expected["uncertainty"].to_numpy()
    sigma = covariance(weekly, 52).to_numpy()
    quick = {**settings, "frontier_points": 13}

    def select(m, s, uncertainty, parameters, refine=False):
        point, grid = efficient_points(m, s, uncertainty, mandate, parameters)
        return best_efficient(point, grid, m, s, uncertainty, parameters, refine=refine)

    baseline = select(mu, sigma, u, quick)
    cases = [("Baseline grid", mu, sigma, u, quick),
             ("Mean forecast", expected["mean"].to_numpy(), sigma, u, quick),
             ("Sample covariance", mu, covariance(weekly, 52, False).to_numpy(), u, quick)]
    for years in (3, 5, 8):
        recent = weekly.loc[weekly.index > weekly.index.max() - pd.DateOffset(years=years)]
        cases.append((f"{years}-year weekly", mu, covariance(recent, 52).to_numpy(), u, quick))
    for frequency, annual in [("daily", 252), ("monthly", 12)]:
        cases.append((frequency, mu, covariance(returns[frequency], annual).to_numpy(), u, quick))
    cases.append(("USD hedge overlay", expected.hedged_return.to_numpy(), covariance(hedged, 52).to_numpy(), u, quick))
    if alternate is not None:
        cases.append(("Alternative proxy covariance", mu, covariance(alternate, 52).to_numpy(), u, quick))
    market_vol = np.sqrt(np.diag(sigma))
    cases.append(("Higher common-factor correlation", mu, .75 * sigma + .25 * np.outer(market_vol, market_vol), u, quick))
    for risk in (2, 4, 8):
        for uncertainty in (0, 1, 2):
            cases.append((f"Risk {risk}, uncertainty {uncertainty}", mu, sigma, u,
                          {**quick, "risk_aversion": risk, "uncertainty_aversion": uncertainty}))
    ix = assets.index("emea_equity")
    baseline_pe, baseline_eps = model["emea_pe"], model["emea_growth"]
    terminal_fx = model["fx0"] * (1 + equity_return(baseline_eps, baseline_pe, baseline_pe,
                                                    model["emea_dividend"])) / (1 + mu[ix])
    emea = []
    for label, eps, pe, dividend, fx in [
        ("Baseline", baseline_eps, baseline_pe, model["emea_dividend"], terminal_fx),
        ("EMEA earnings 7%", .07, baseline_pe, model["emea_dividend"], terminal_fx),
        ("EMEA exit P/E 10.4x", baseline_eps, 10.4, model["emea_dividend"], terminal_fx),
        ("EMEA dividend minus 1 pp", baseline_eps, baseline_pe, model["emea_dividend"] - .01, terminal_fx),
        ("EMEA EUR rises 5% vs USD", baseline_eps, baseline_pe, model["emea_dividend"], terminal_fx * 1.05),
        ("EMEA combined downside", .07, 10.4, model["emea_dividend"] - .01, terminal_fx * 1.05),
    ]:
        changed = mu.copy()
        changed[ix] = eur_return(equity_return(eps, baseline_pe, pe, dividend), model["fx0"], fx)
        emea.append((label, eps, pe, dividend, fx, changed[ix]))
        if label != "Baseline":
            cases.append((label, changed, sigma, u, quick))
    for multiplier in (.8, 1.2):
        trial = {**model, "duration": {name: multiplier * value for name, value in model["duration"].items()}}
        changed = expected_returns(forecasts, trial, assets)[0]["median"].to_numpy()
        cases.append((f"Duration {multiplier:.0%}", changed, sigma, u, quick))
    for shock in (-.0025, .005):
        changed = mu.copy()
        for asset, duration in model["spread_duration"].items():
            changed[assets.index(asset)] -= duration * shock
        cases.append((f"IG terminal spread {shock*10000:+.0f} bp", changed, sigma, u, quick))
    rows = []
    for label, m, s, uncertainty, parameters in cases:
        weight = select(m, s, uncertainty, parameters, refine=True)
        rows.append({"test": label, "one_way_change": np.abs(weight - baseline).sum() / 2,
                     "expected_return": weight @ m, "volatility": np.sqrt(weight @ s @ weight),
                     **dict(zip(assets, weight))})

    rng = np.random.default_rng(settings["seed"] + 1)
    t = settings["reference_blend"]

    def alternatives(m):
        robust = solve(m, sigma, mandate, objective="robust", uncertainty=u,
                       risk_aversion=settings["risk_aversion"], uncertainty_aversion=settings["uncertainty_aversion"])
        return {
            "Robust": robust, "75/25 rule": (1 - t) * robust + t * mandate.reference,
            "Classical utility": solve(m, sigma, mandate, objective="robust", uncertainty=u,
                                       risk_aversion=settings["risk_aversion"], uncertainty_aversion=0),
            "Efficient robust rule": select(m, sigma, u, quick),
        }

    original = alternatives(mu)
    stability = []
    for draw in range(settings["forecast_perturbations"]):
        outcomes = alternatives(mu + rng.normal(size=len(mu)) * u)
        for name, w in outcomes.items():
            stability.append({"draw": draw, "rule": name, "one_way_change": np.abs(w-original[name]).sum() / 2,
                              **dict(zip(assets, w))})
    return (pd.DataFrame(rows), pd.DataFrame(stability),
            pd.DataFrame(emea, columns=["case", "eps_growth", "exit_pe", "dividend", "terminal_eurusd", "expected_eur_return"]))
