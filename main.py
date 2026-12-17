"""Construct and evaluate the independent 2026 EUR portfolio study."""

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.data_loader import ROOT, config, load_market
from src.expected_returns import expected_returns, inputs
from src.freeze import freeze_portfolio, input_hashes, read_frozen
from src.optimization import Mandate, contributions, optimize, robust_score, verify_efficiency
from src.outlook_extraction import institutional_consensus, load_outlooks
from src.preprocessing import preprocess
from src.risk_model import covariance, risk_metrics
from src.run_paths import run_data, run_output
from src.scenario_analysis import scenarios
from src.sensitivity_analysis import compare
from src.visualization import construction_figures


def build(download: bool = False, *, output: Path = ROOT / "output") -> None:
    """Run the ex-ante workflow and publish the frozen allocation and diagnostics."""
    settings = config("settings")
    cutoff = settings["cutoff"]
    universe = config("asset_universe")
    labels = {asset: values["label"] for asset, values in universe.items()}
    mandate = Mandate.from_config(config("constraints"))
    _, forecast, _, scenario_forecast = load_outlooks(cutoff)
    data_dir = run_data(output)
    freeze_path = output / "tables" / "frozen_portfolio.json"
    frozen_series = None
    if freeze_path.exists():
        frozen_series = set(read_frozen(freeze_path)["portfolio"]["historical_series_hashes"])
    market, market_audit = load_market(settings, download, data_dir=data_dir, frozen_series=frozen_series)
    model, input_audit = inputs(market, cutoff)
    expected, details = expected_returns(forecast, model, mandate.assets)
    returns, hedged, price_audit = preprocess(market, universe, cutoff, model["hedge_multiplier"])
    weekly = returns["weekly"]
    mu, uncertainty = expected["median"].to_numpy(), expected.uncertainty.to_numpy()
    sigma = covariance(weekly, 52)
    risk = risk_metrics(weekly, 52)
    preliminary = pd.read_csv(ROOT / "research" / "preliminary_portfolio.csv").loc[0, mandate.assets].to_numpy(dtype=float)
    weights, frontier = optimize(mu, sigma.to_numpy(), uncertainty, model["rf"], mandate, settings, preliminary)
    efficiency = verify_efficiency(weights.loc["Final"].to_numpy(), mu, sigma.to_numpy(), mandate)
    specs = config("data_sources")
    evaluated = {asset["series"] for asset in universe.values()} | {"eurusd"}
    artifact = {
        "version": 1, "cutoff": cutoff, "forecast_end": settings["forecast_end"],
        "history_end": weekly.index.max().date().isoformat(), "base_currency": "EUR",
        "assets": mandate.assets, "weights": weights.T.to_dict(),
        "expected_returns": expected["median"].to_dict(), "covariance": sigma.to_dict(),
        "uncertainty": expected.uncertainty.to_dict(), "risk_free": float(model["rf"]),
        "settings": settings, "constraints": config("constraints"), "universe": universe,
        "series": {key: specs[key] for key in sorted(evaluated)},
        "historical_series_hashes": market_audit.loc[market_audit.sha256.notna()].set_index("series").sha256.to_dict(),
        "research_config_hashes": input_hashes(), "efficiency": efficiency,
        "model": "Maximum robust mean-variance utility along the constrained classical upper frontier",
        "rebalancing": {"primary": "month_end", "secondary": "buy_and_hold",
                        "cost_bps": settings["transaction_cost_bps"], "initial_trade_charged": False},
    }
    checksum = freeze_portfolio(freeze_path, artifact)
    logging.info("Frozen ex-ante artifact %s", checksum)
    scenario_asset, scenario_port, scenario_audit, kkr = scenarios(
        expected, scenario_forecast, config("scenarios"), model, weights,
    )
    comparison = compare(weights, mu, sigma.to_numpy(), weekly, model["rf"], scenario_port)
    comparison["robust_score"] = [robust_score(w, mu, sigma.to_numpy(), uncertainty, settings)
                                  for w in weights.to_numpy()]
    final = contributions(weights.loc["Final"], mu, sigma.to_numpy(), mandate, risk.volatility)
    universe_audit = pd.DataFrame.from_dict(universe, orient="index").rename_axis("asset").reset_index()
    universe_audit = universe_audit.merge(market_audit[["series", "ticker", "provider", "currency", "field",
                                                       "first_date", "last_date", "observations"]], on="series")
    consensus = institutional_consensus(forecast)
    checks = mandate.checks(weights.loc["Final"].to_numpy())
    data = {
        "expected": expected, "weights": weights, "frontier": frontier,
        "contributions": final, "comparison": comparison, "scenario_asset": scenario_asset,
        "scenario_port": scenario_port, "weekly": weekly,
    }

    artifacts = {
        "tables/expected_returns.csv": expected,
        "tables/source_return_bridges.csv": details.set_index("asset"),
        "tables/risk_metrics.csv": risk,
        "tables/institutional_consensus.csv": consensus.set_index("variable"),
        "tables/model_inputs.csv": input_audit.set_index("input"),
        "tables/benchmark_mapping.csv": universe_audit.set_index("asset"),
        "tables/shrinkage_covariance.csv": sigma,
        "tables/sample_covariance.csv": covariance(weekly, 52, False),
        "tables/historical_correlations.csv": weekly.corr(),
        "portfolios/portfolio_weights.csv": weights.rename_axis("portfolio"),
        "portfolios/portfolio_comparison.csv": comparison,
        "portfolios/final_compliance.csv": checks,
        "portfolios/all_compliance.csv": pd.concat(
            {name: mandate.checks(w.to_numpy()) for name, w in weights.iterrows()},
            names=["portfolio", "allocation"]),
        "portfolios/final_contributions.csv": final,
        "portfolios/efficient_frontier.csv": frontier.set_index("expected_return"),
        "scenarios/scenario_returns.csv": scenario_port.rename_axis("scenario"),
        "scenarios/scenario_asset_returns.csv": scenario_asset.rename_axis("scenario"),
        "scenarios/scenario_assumptions.csv": scenario_audit.set_index("scenario"),
        "scenarios/kkr_equity_probabilities.csv": kkr.set_index("scenario"),
    }
    for location, frame in artifacts.items():
        path = output / location
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, float_format="%.10g")

    processed = data_dir / "processed"
    processed.mkdir(exist_ok=True)
    for frequency, frame in returns.items():
        frame.to_csv(processed / f"eur_{frequency}_returns.csv")
        hedged[frequency].to_csv(processed / f"usd_overlay_{frequency}_returns.csv")
    price_audit.to_csv(data_dir / "metadata" / "return_quality.csv", index=False)

    construction_figures(output, labels, data)
    logging.info("Final allocation\n%s", weights.loc["Final"].to_string(float_format=lambda value: f"{value:.2%}"))
    logging.info("Final comparison\n%s", comparison.loc["Final"].to_string())


def main() -> None:
    """Run with cached prices unless the user enables downloads."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="construct",
                        choices=["construct", "backtest", "simulate", "evaluate-2026", "audit", "report", "all"])
    parser.add_argument("--run", metavar="NAME", help="Isolate a fresh data vintage under runs/NAME")
    parser.add_argument("--download", action="store_true", help="Fetch missing pre-2026 historical inputs")
    parser.add_argument("--offline", action="store_true", help="Require a cached holdout response")
    parser.add_argument("--through", help="Last requested holdout date (YYYY-MM-DD)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    try:
        output = run_output(args.run)
    except ValueError as error:
        parser.error(str(error))
    if args.stage in {"construct", "all"}:
        build(args.download, output=output)
    if args.stage in {"backtest", "simulate", "all"}:
        from src.research_stages import run_research

        for stage in ("backtest", "simulate") if args.stage == "all" else (args.stage,):
            run_research(output, stage)
    if args.stage in {"evaluate-2026", "all"}:
        from src.evaluation import evaluate

        result = evaluate(output, args.through, not args.offline)
        logging.info("2026 evaluation through %s (%s observations)", result.last_observation, result.trading_observations)
    if args.stage in {"audit", "all"}:
        from src.calculation_audit import audit

        audit(output)
    if args.stage in {"report", "all"}:
        from src.publication import publish

        publish(ROOT, output=output)


if __name__ == "__main__":
    main()
