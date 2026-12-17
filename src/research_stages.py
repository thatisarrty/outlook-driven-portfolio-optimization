"""Reproduce the historical and simulation studies from the pre-2026 freeze."""

import pandas as pd

from .backtesting import historical
from .data_loader import config, load_market
from .expected_returns import expected_returns, inputs
from .freeze import input_hashes, read_frozen
from .optimization import Mandate
from .outlook_extraction import load_outlooks
from .preprocessing import preprocess
from .run_paths import run_data
from .sensitivity_analysis import robustness
from .simulation import simulate


def frozen_context(output):
    """Rebuild historical returns only after validating frozen source fingerprints."""
    portfolio = read_frozen(output / "tables" / "frozen_portfolio.json")["portfolio"]
    if input_hashes() != portfolio["research_config_hashes"]:
        raise ValueError("Current construction settings differ from the frozen settings")
    settings = portfolio["settings"]
    frozen_series = set(portfolio["historical_series_hashes"])
    market, audit = load_market(settings, data_dir=run_data(output), frozen_series=frozen_series)
    if audit.loc[audit.sha256.notna()].set_index("series").sha256.to_dict() != portfolio["historical_series_hashes"]:
        raise ValueError("Current history differs from the frozen history")
    forecast = load_outlooks(portfolio["cutoff"])[1]
    model = inputs(market, portfolio["cutoff"])[0]
    expected, _ = expected_returns(forecast, model, portfolio["assets"])
    returns, hedged, _ = preprocess(market, portfolio["universe"], portfolio["cutoff"], model["hedge_multiplier"])
    return portfolio, market, forecast, model, expected, returns, hedged


def run_research(output, stage: str):
    """Write all requested pre-cutoff diagnostics without opening holdout data."""
    portfolio, market, forecast, model, expected, returns, hedged = frozen_context(output)
    settings, assets = portfolio["settings"], portfolio["assets"]
    table_dir = output / "tables"
    weights = pd.DataFrame.from_dict(portfolio["weights"], orient="index")[assets]
    mandate = Mandate.from_config(portfolio["constraints"])
    weekly = returns["weekly"]
    if stage == "backtest":
        cash = market.get("eu1", pd.Series(dtype=float)) / 100
        historical(weekly, weights, mandate, settings, cash, output)
        return
    if stage != "simulate":
        raise ValueError(stage)

    sigma = pd.DataFrame(portfolio["covariance"]).loc[assets, assets].to_numpy()
    simulation, distributions, fan, bootstrap = simulate(
        weekly, expected["median"].to_numpy(), sigma, expected.uncertainty.to_numpy(), weights, settings,
    )
    alternate = None
    if {"sp500", "gold_future"}.issubset(market):
        alt_universe = {**portfolio["universe"],
                        "us_equity": {"series": "sp500"}, "gold": {"series": "gold_future"}}
        alt, _, _ = preprocess(market, alt_universe, portfolio["cutoff"], model["hedge_multiplier"], config("data_sources"))
        alternate = alt["weekly"]
    stresses, perturbations, emea = robustness(
        weekly, returns, hedged["weekly"], alternate, forecast, expected, model, mandate, settings,
    )
    for filename, frame in {
        "simulation_metrics": simulation, "simulation_quantiles": distributions,
        "simulation_wealth_fan": fan, "simulation_bootstrap_recentering": bootstrap.rename_axis("portfolio").reset_index(),
        "robustness_cases": stresses, "forecast_perturbations": perturbations, "emea_return_sensitivity": emea,
    }.items():
        frame.to_csv(table_dir / f"{filename}.csv", index=False)
