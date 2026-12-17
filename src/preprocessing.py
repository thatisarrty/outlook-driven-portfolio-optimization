"""Transform and align dated prices in EUR and calculate hedge sensitivities."""

import numpy as np
import pandas as pd

from .data_loader import config


ANNUAL = {"daily": 252, "weekly": 52, "monthly": 12}


def eur_return(local_return, eurusd_start, eurusd_end):
    """Convert USD arithmetic returns when FX is quoted USD per EUR."""
    return (1 + local_return) * eurusd_start / eurusd_end - 1


def eur_levels(market: dict, universe: dict, specs: dict) -> dict:
    """Translate quoted USD prices into EUR using only available as-of FX."""
    fx = market["eurusd"]
    values = {}
    for asset, spec in universe.items():
        name = spec["series"]
        prices = market[name]
        if spec.get("inception") and prices.index[0] < pd.Timestamp(spec["inception"]):
            raise ValueError(f"Observed prices before inception: {name}")
        native_usd = specs[name]["currency"] == "USD"
        if native_usd:
            daily_fx = fx.reindex(prices.index, method="ffill", tolerance=pd.Timedelta(days=3))
            values[asset] = (prices / daily_fx).dropna()
        else:
            values[asset] = prices
    return values


def preprocess(market: dict, universe: dict, cutoff: str, hedge_multiplier: float,
               specs: dict | None = None) -> tuple[dict, dict, pd.DataFrame]:
    """Use period endpoints and validate the construction data cutoff."""
    if any(series.index.max() > pd.Timestamp(cutoff) for series in market.values()):
        raise ValueError("Post-cutoff market prices supplied to construction")
    values = eur_levels(market, universe, specs or config("data_sources"))
    comparison, audit = {}, []
    for asset, spec in universe.items():
        name, prices = spec["series"], market[spec["series"]]
        comparison[asset] = market["emea_usd"] if asset == "emea_equity" else prices
        local = values[asset].pct_change(fill_method=None)
        audit.append((asset, name, len(prices), len(values[asset]), int(local.abs().gt(.15).sum()),
                      prices.index[0].date(), prices.index[-1].date()))

    def returns(levels: dict, freq: str) -> pd.DataFrame:
        if freq == "daily":
            frame = pd.concat(levels, axis=1, join="inner").sort_index()
        else:
            period = "W-FRI" if freq == "weekly" else "M"
            frame = pd.concat({key: x.groupby(x.index.to_period(period)).last()
                               for key, x in levels.items()}, axis=1)
            frame = frame.reindex(pd.period_range(frame.index.min(), frame.index.max(), freq=period))
            date = frame.index.to_timestamp(how="end").normalize()
            frame.index = date.where(date <= pd.Timestamp(cutoff), pd.Timestamp(cutoff))
        result = frame.pct_change(fill_method=None).dropna()
        if result.empty or not np.isfinite(result).all().all() or result.index.max() > pd.Timestamp(cutoff):
            raise ValueError(f"Insufficient or invalid {freq} returns")
        return result

    unhedged, hedged = {}, {}
    for freq, annual in ANNUAL.items():
        unhedged[freq] = returns(values, freq)
        alternative = returns(comparison, freq)
        # IEUR has mixed underlying currency exposure. A USD share-class overlay
        # would alter that exposure, so keep its ordinary EUR return.
        hedged[freq] = unhedged[freq].copy()
        for asset in ("us_equity", "us_sovereign", "us_corporate", "gold", "emea_equity"):
            hedged[freq][asset] = (1 + alternative[asset]) * hedge_multiplier**(1 / annual) - 1
        hedged[freq] = hedged[freq].dropna()
    return unhedged, hedged, pd.DataFrame(audit, columns=[
        "asset", "series", "observations", "eur_observations", "daily_moves_over_15pct", "first_date", "last_date",
    ])
