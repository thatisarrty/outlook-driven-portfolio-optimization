"""Translate report forecasts into comparable twelve-month arithmetic returns."""

import numpy as np
import pandas as pd

from .data_loader import config
from .preprocessing import eur_return


def equity_return(growth: float, start_pe: float, end_pe: float, dividend: float) -> float:
    """Apply earnings growth and re-rating multiplicatively, then add cash income."""
    return (1 + growth) * end_pe / start_pe - 1 + dividend


def bond_return(carry: float, rate_change: float, duration: float, convexity: float = 0,
                spread_change: float = 0, spread_duration: float = 0, loss: float = 0) -> float:
    """First-order rate and spread sensitivity with rate-only convexity correction."""
    return (carry - duration * rate_change + .5 * convexity * rate_change**2
            - spread_duration * spread_change - loss)


def inputs(market: dict[str, pd.Series], cutoff: str) -> tuple[dict, pd.DataFrame]:
    """Load dated observations and explicit assumptions, with instrument-specific fallbacks."""
    model = config("model_inputs")
    assumptions = model["assumptions"].copy()
    observed = {}
    rows = []
    for key, (value, date, detail, source) in model["observations"].items():
        if pd.Timestamp(date) > pd.Timestamp(cutoff) or model["cutoff"] != cutoff:
            raise ValueError(f"Refresh dated model inputs for {cutoff}: {key}")
        observed[key] = value
        rows.append((key, value, date, source, detail))
    for key, series, factor in [
        ("sp500", "sp500", 1),
        ("stoxx50", "stoxx50", 1), ("rf", "eu1", .01),
        ("us_ig_yield", "us_ig_yield", .01), ("bund_10y", "bund", .01),
    ]:
        if series in market:
            values = market[series]
            if values.index[-1] > pd.Timestamp(cutoff):
                raise ValueError(f"Future dated {series}")
            observed[key] = values.iloc[-1] * factor
            rows.append((key, observed[key], values.index[-1].date(), series, "Cached source terminal observation"))
    if "rf" not in observed:
        observed["rf"] = assumptions["rf_fallback"]
        rows.append(("rf", observed["rf"], "2025-12-18", "CreditAgricole.pdf#page=42", "€STR snapshot fallback"))
    observed.update(assumptions)
    return observed, pd.DataFrame(rows, columns=["input", "value", "observation_date", "source", "detail"])


def expected_returns(forecasts: pd.DataFrame, model: dict, assets: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Produce transparent source-level return bridges and robust return inputs."""
    eligible = forecasts.loc[forecasts.eligible]
    year_end = eligible.loc[eligible.horizon.eq("2026 YE")]

    def select(variable: str, instrument: str) -> pd.DataFrame:
        return year_end.loc[year_end.variable.eq(variable) & year_end.instrument.eq(instrument)].set_index("id")

    fx = select("fx", "EUR/USD").point
    fx_consensus = float(fx.median())
    model["fx_forecast"] = fx_consensus
    model["hedge_multiplier"] = (1 + model["rf"]) / (1 + model["treasury_1y"])
    usd_assets = {"us_equity", "us_sovereign", "us_corporate", "gold", "emea_equity"}
    rows = []

    def add(asset: str, institution: str, result: float, evidence: str,
            method: str, fx_group: str | None = None) -> None:
        in_usd = asset in usd_assets
        fx_source = fx_group or institution
        terminal_fx = fx.get(fx_source, fx_consensus) if in_usd else np.nan
        currency_source = fx_source if in_usd and fx_source in fx.index else "eligible EUR/USD median" if in_usd else "EUR"
        r_eur = eur_return(result, model["fx0"], terminal_fx) if in_usd else result
        hedged = (1 + result) * model["hedge_multiplier"] - 1 if in_usd else result
        rows.append((asset, institution, method, result, r_eur, hedged,
                     terminal_fx, currency_source, evidence))

    for institution, row in select("equity_target", "S&P 500").iterrows():
        add("us_equity", institution, row.point / model["sp500"] - 1 + model["us_dividend"],
            row.source_location, "S&P 500 target over common cutoff close plus assumed cash dividend")

    for institution, row in select("equity_target", "STOXX Europe 600").iterrows():
        if "stoxx600" not in model:
            raise ValueError("Broad Europe price target requires the matching STOXX Europe 600 close")
        add("europe_equity", institution, row.point / model["stoxx600"] - 1 + model["europe_dividend"],
            row.source_location, "Broad Europe index target plus assumed dividend")
    row = select("equity_target", "EURO STOXX 50").loc["UBS"]
    add("europe_equity", "UBS", row.point / model["stoxx50"] - 1 + model["europe_dividend"],
        row.source_location, "Eurozone large-cap proxy for Europe; UK and Switzerland omitted")

    for asset, region, dividend in [
        ("europe_equity", "Europe", "europe_dividend"),
        ("emea_equity", "Emerging EMEA", "emea_dividend"),
    ]:
        eps = eligible.loc[eligible.id.eq("DBS") & eligible.variable.eq("eps_growth") & eligible.region.eq(region)].iloc[0]
        pe = eligible.loc[eligible.id.eq("DBS") & eligible.variable.eq("forward_pe") & eligible.region.eq(region)].point.item()
        terminal = model["emea_exit_pe"][1] if asset == "emea_equity" else pe
        add(asset, "DBS", equity_return(eps.point / 100, pe, terminal, model[dividend]),
            eps.source_location, "Regional EPS and model exit P/E; DBS regional basket mapped to the portfolio sleeve")
        if asset == "emea_equity":
            model["emea_pe"], model["emea_growth"] = pe, eps.point / 100

    for institution, row in select("gold_target", "Gold spot").iterrows():
        add("gold", institution, row.point / model["gold_spot"] - 1, row.source_location,
            "USD gold target versus observable cutoff LBMA AM fixing")

    usd_rates = select("sovereign_yield", "UST 10Y")
    eur_rates = select("sovereign_yield", "Bund 10Y")
    duration, spread, convexity = model["duration"], model["spread_duration"], model["convexity"]
    model["us_rate_terminal"] = usd_rates.point.median() / 100
    model["eu_rate_terminal"] = eur_rates.point.median() / 100

    for asset, rates, start_key, carry in [
        ("us_sovereign", usd_rates, "treasury_10y", (model["treasury_7y"] + model["treasury_10y"]) / 2),
        ("emu_sovereign", eur_rates, "bund_10y", model["bund_10y"] + model["emu_sovereign_spread_carry"]),
        ("us_corporate", usd_rates, "treasury_10y", model["us_ig_yield"]),
        ("emu_corporate", eur_rates, "bund_10y", model["eur_ig_yield"]),
    ]:
        is_credit = asset in spread
        start_spread = model.get("us_ig_spread") if asset == "us_corporate" else model["eur_ig_start_spread"]
        credit_forecasts = select("credit_spread", "USD IG" if asset == "us_corporate" else "EUR IG")
        for institution, row in rates.iterrows():
            spread_change = model["emu_spread_change_absent"] if asset == "emu_sovereign" else 0
            spread_duration = duration[asset] if asset == "emu_sovereign" else 0
            evidence = row.source_location
            if is_credit:
                # The single spread forecast is evaluated on its own rate path. Others use
                # a flat spread and are labeled as conditional rate scenarios.
                spread_duration = spread[asset]
                if institution in credit_forecasts.index:
                    spread_row = credit_forecasts.loc[institution]
                    spread_change = spread_row.point / 10000 - start_spread
                    evidence += "; " + spread_row.source_location + " credit spread"
            if asset == "emu_sovereign" and institution == "CreditAgricole":
                sovereign = year_end.loc[(year_end.id == institution) & (year_end.variable == "sovereign_spread")]
                spread_change = sum(
                    model["emu_sovereign_spread_weights"][s.region] * (s.point - s.start) / 10000
                    for s in sovereign.itertuples()
                ) + model["emu_other_spread_change"]
                evidence += "; country spreads p. 42"
            shock = row.point / 100 - model[start_key]
            method = ("rate + spread duration, convexity, carry and assumed loss" if is_credit
                      else "10-year rate factor, duration, convexity and carry")
            if is_credit and institution not in credit_forecasts.index:
                method += "; flat spread assumption"
            result = bond_return(carry, shock, duration[asset], convexity[asset],
                                 spread_change, spread_duration, model["credit_loss"] if is_credit else 0)
            add(asset, institution, result, evidence, method)

    details = pd.DataFrame(rows, columns=[
        "asset", "institution_id", "return_model", "local_return", "eur_return", "hedged_return",
        "terminal_eurusd", "fx_source", "evidence",
    ])
    if details.duplicated(["asset", "institution_id"]).any():
        raise ValueError("Duplicate institution in an asset return bridge")
    summary = details.groupby("asset").eur_return.agg(
        median="median", mean="mean", disagreement="std", institutional_inputs="size",
        conservative=lambda x: x.quantile(.25), optimistic=lambda x: x.quantile(.75),
    ).reindex(assets)
    if summary["median"].isna().any():
        raise ValueError("No eligible expected-return bridge for at least one asset")
    summary["local_return"] = details.groupby("asset").local_return.median()
    summary["hedged_return"] = details.groupby("asset").hedged_return.median()
    floor = pd.Series(model["range_floor"])
    summary["conservative"] = np.minimum(summary.conservative, summary["median"] - floor)
    summary["optimistic"] = np.maximum(summary.optimistic, summary["median"] + floor)
    for field, terminal in zip(["conservative", "optimistic"], model["emea_exit_pe"][::2]):
        trial = equity_return(model["emea_growth"], model["emea_pe"], terminal, model["emea_dividend"])
        summary.loc["emea_equity", field] = eur_return(trial, model["fx0"], fx["DBS"])
    summary["uncertainty"] = np.maximum(summary.disagreement.fillna(0), pd.Series(model["uncertainty_floor"]))
    summary["credit_spread_forecasts"] = [1 if asset in spread else np.nan for asset in assets]
    summary.index.name = "asset"
    return summary, details
