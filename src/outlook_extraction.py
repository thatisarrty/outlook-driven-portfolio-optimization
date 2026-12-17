"""Validate the hand-verified, page-level research ledger and aggregate like forecasts."""

import pandas as pd

from .data_loader import ROOT


def load_outlooks(cutoff: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Keep excluded material in the audit ledger and mark usable rows explicitly."""
    root = ROOT / "research"
    register = pd.read_csv(root / "source_register.csv")
    if register.id.duplicated().any():
        raise ValueError("Duplicate institutional source")
    latest = pd.to_datetime(register.publication_date, format="mixed")
    monthly = register.publication_date.str.len().eq(7)
    latest.loc[monthly] = latest.loc[monthly] + pd.offsets.MonthEnd(0)
    if (register.eligible & latest.gt(pd.Timestamp(cutoff))).any():
        raise ValueError("An eligible outlook was published after the cutoff")

    def read(name: str) -> pd.DataFrame:
        rows = pd.read_csv(root / f"{name}.psv", sep="|").merge(
            register, on="id", how="left", validate="many_to_one",
        )
        if not rows.page.between(1, rows.pdf_pages).all():
            raise ValueError(f"Unknown reference or invalid PDF page in {name}")
        rows["source_location"] = rows["id"] + ".pdf, PDF p. " + rows.page.astype(str)
        return rows

    forecasts = read("forecasts")
    forecasts["point"] = forecasts.value.fillna((forecasts.low + forecasts.high) / 2)
    if not forecasts.point.notna().all():
        raise ValueError("Numerical records require a point forecast or complete range")
    if forecasts.duplicated(["id", "variable", "region", "instrument", "horizon"]).any():
        raise ValueError("An institution appears more than once for the same forecast")
    views = read("views")
    if not views.conviction.isin([-2, -1, 0, 1, 2]).all():
        raise ValueError("Invalid qualitative conviction")
    return register, forecasts, views, read("scenario_forecasts")


def institutional_consensus(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Pool within a single definition, horizon, unit and quote currency."""
    usable = forecasts.loc[forecasts.eligible & forecasts.horizon.str.startswith("2026")]
    keys = ["variable", "region", "instrument", "horizon", "unit", "currency"]
    return usable.groupby(keys, dropna=False).point.agg(
        institutions="size", mean="mean", median="median", minimum="min", maximum="max",
        std="std", iqr=lambda x: x.quantile(.75) - x.quantile(.25),
        mad=lambda x: x.sub(x.median()).abs().median(),
    ).reset_index()
