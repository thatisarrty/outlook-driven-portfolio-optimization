"""Institutionally motivated stress scenarios with explicit research overlays."""

import numpy as np
import pandas as pd


def scenario_portfolio(asset_returns: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    """Aggregate one-period scenario returns without dependence on column order."""
    if set(asset_returns.columns) != set(weights.columns):
        raise ValueError("Scenario and portfolio asset sets differ")
    return asset_returns @ weights.T


def scenarios(expected: pd.DataFrame, forecast: pd.DataFrame, specifications: dict,
              model: dict, weights: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reprice baseline assets for each modeled change in earnings, yields, spreads and FX."""
    assets = list(expected.index)
    included = forecast.loc[forecast.eligible]
    usd = ["us_equity", "emea_equity", "us_sovereign", "us_corporate", "gold"]
    local = expected.local_return
    factor = (1 + expected["median"]) / (1 + local)
    dividend = np.array([model[k] for k in ("us_dividend", "europe_dividend", "emea_dividend")])
    rows, audit = {}, []

    def target(institution: str, instrument: str, scenario: str) -> float:
        row = included.loc[(included.id == institution) & (included.instrument == instrument)
                           & (included.scenario == scenario)].iloc[0]
        return row.value if pd.notna(row.value) else (row.low + row.high) / 2

    for name, spec in specifications.items():
        repriced = local.copy()
        eps = np.asarray(spec.get("equity_eps", [0, 0, 0]))
        pe = np.asarray(spec.get("equity_pe", [0, 0, 0]))
        repriced.iloc[:3] = (1 + local.iloc[:3] - dividend) * (1 + eps) * (1 + pe) - 1 + dividend
        if "sp500_scenario" in spec:
            p = target("KKR", "S&P 500", spec["sp500_scenario"])
            repriced["us_equity"] = p / model["sp500"] - 1 + model["us_dividend"]
        us_move, eu_move = spec.get("treasury_change", 0), spec.get("bund_change", 0)
        if "treasury_scenario" in spec:
            us_move = target("ING", "UST 10Y", spec["treasury_scenario"]) / 100 - model["us_rate_terminal"]
        if "bund_scenario" in spec:
            eu_move = target("ING", "Bund 10Y", spec["bund_scenario"]) / 100 - model["eu_rate_terminal"]
        spreads = spec.get("credit_change", [0, 0])
        for asset, change, spread_change, spread_duration, base_change in [
            ("us_sovereign", us_move, 0, 0, model["us_rate_terminal"] - model["treasury_10y"]),
            ("us_corporate", us_move, spreads[0], model["spread_duration"]["us_corporate"],
             model["us_rate_terminal"] - model["treasury_10y"]),
            ("emu_sovereign", eu_move, spec.get("sovereign_spread_change", 0), model["duration"]["emu_sovereign"],
             model["eu_rate_terminal"] - model["bund_10y"]),
            ("emu_corporate", eu_move, spreads[1], model["spread_duration"]["emu_corporate"],
             model["eu_rate_terminal"] - model["bund_10y"]),
        ]:
            repriced[asset] += (-model["duration"][asset] * change - spread_duration * spread_change
                                 + .5 * model["convexity"][asset] * (change**2 + 2 * base_change * change))
        repriced["gold"] = (1 + local["gold"]) * (1 + spec.get("gold_change", 0)) - 1
        gross = (1 + repriced) * factor
        gross.loc[usd] *= 1 + spec.get("usd_change", 0)
        rows[name] = gross - 1
        audit.append({
            "scenario": name, **spec, "resolved_treasury_change": us_move, "resolved_bund_change": eu_move,
            "probability_scope": "No joint macro probability assigned",
        })
    asset_returns = pd.DataFrame.from_dict(rows, orient="index")[assets]
    portfolio = scenario_portfolio(asset_returns, weights)
    kkr = included.loc[included.id.eq("KKR") & included.instrument.eq("S&P 500"),
                       ["scenario", "value", "probability", "source_location"]].copy()
    if not np.isclose(kkr.probability.sum(), 1):
        raise ValueError("KKR equity scenario probabilities must sum to 100%")
    kkr["s_and_p_price_return_usd"] = kkr.value / model["sp500"] - 1
    kkr["probability_weighted_price_return_usd"] = kkr.probability * kkr.s_and_p_price_return_usd
    return asset_returns, portfolio, pd.DataFrame(audit), kkr
