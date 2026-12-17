import numpy as np
import pandas as pd
import pytest

from src.data_loader import config, validate_series
from src.expected_returns import bond_return, equity_return
from src.optimization import Mandate, optimize
from src.outlook_extraction import load_outlooks
from src.preprocessing import eur_return
from src.risk_model import covariance, risk_contribution
from src.scenario_analysis import scenario_portfolio


def test_fx_conversion():
    assert eur_return(.10, 1.20, 1.10) == pytest.approx(.20)
    assert eur_return(.10, 1.20, 1.32) == pytest.approx(0.0)


def test_expected_returns():
    assert equity_return(.20, 10, 9, .03) == pytest.approx(.11)
    assert bond_return(.04, .01, 5, 20, .002, 4, .001) == pytest.approx(-.018)


def test_market_cutoff_and_outlook_availability(tmp_path, monkeypatch):
    series = pd.Series([100., 110.], index=pd.to_datetime(["2025-12-31", "2026-01-02"]))
    with pytest.raises(ValueError, match="cutoff"):
        validate_series(series, "2025-12-31", True)
    register, forecast, _, _ = load_outlooks("2025-12-31")
    assert len(register) == register.eligible.sum() == 13
    assert forecast.eligible.all()
    from src import outlook_extraction

    research = tmp_path / "research"
    research.mkdir()
    register.loc[0, "publication_date"] = "2026-01-02"
    register.to_csv(research / "source_register.csv", index=False)
    monkeypatch.setattr(outlook_extraction, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="published after"):
        load_outlooks("2025-12-31")


def test_risk_contributions_and_optimization():
    mandate = Mandate.from_config(config("constraints"))
    rng = np.random.default_rng(42)
    returns = pd.DataFrame(rng.normal(0, .02, (120, 8)), columns=mandate.assets)
    matrix = covariance(returns, 52)
    assert np.linalg.eigvalsh(matrix).min() >= 0
    mu = np.linspace(.035, .12, 8)
    settings = {**config("settings"), "frontier_points": 12}
    weights, frontier = optimize(mu, matrix.to_numpy(), np.full(8, .04), .02, mandate, settings)
    for row in weights.itertuples(index=False, name=None):
        mandate.validate(np.array(row))
    for row in frontier[mandate.assets].to_numpy():
        mandate.validate(row)
    assert np.all(np.diff(frontier.expected_return) >= -1e-8)
    w = weights.loc["Final"].to_numpy()
    assert risk_contribution(w, matrix.to_numpy()).sum() == pytest.approx(np.sqrt(w @ matrix @ w))


def test_every_allocation_bound():
    mandate = Mandate.from_config(config("constraints"))
    w = mandate.reference
    for i, (low, high) in enumerate(zip(mandate.lower, mandate.upper)):
        for bound, delta in [(low, -.001), (high, .001)]:
            trial = w.copy()
            trial[i] = bound + delta
            assert not mandate.checks(trial).loc[mandate.assets[i], "compliant"]
    for i, name in enumerate(mandate.group_names):
        for value in [mandate.group_lower[i] - .001, mandate.group_upper[i] + .001]:
            trial = w.copy()
            mask = mandate.groups[i].astype(bool)
            trial[mask] *= value / trial[mask].sum()
            trial[~mask] *= (1 - value) / trial[~mask].sum()
            assert not mandate.checks(trial).loc[name, "compliant"]


def test_scenario_aligns_asset_names():
    asset_returns = pd.DataFrame({"first": [.20], "second": [-.10]}, index=["stress"])
    weights = pd.DataFrame({"second": [.75], "first": [.25]}, index=["portfolio"])
    assert scenario_portfolio(asset_returns, weights).loc["stress", "portfolio"] == pytest.approx(-.025)
