import json

import numpy as np
import pandas as pd
import pytest

from src.backtesting import implement, schedule, walk_forward_targets
from src.data_loader import ROOT, config
from src.evaluation import evaluate, holdout_returns
from src.freeze import read_frozen
from src.optimization import Mandate, verify_efficiency
from src.preprocessing import eur_levels, preprocess
from src.simulation import PORTFOLIOS, simulate


def test_native_eur_index_and_usd_quote_are_translated_once():
    dates = pd.to_datetime(["2025-12-31", "2026-01-02"])
    market = {
        "eurusd": pd.Series([1.2, 1.32], index=dates),
        "eu_index": pd.Series([100., 110.], index=dates),
        "us_index": pd.Series([120., 132.], index=dates),
    }
    universe = {"native": {"series": "eu_index"}, "converted": {"series": "us_index"}}
    specs = {"eu_index": {"currency": "EUR"}, "us_index": {"currency": "USD"}}
    levels = eur_levels(market, universe, specs)
    assert levels["native"].iloc[-1] == 110
    assert levels["converted"].iloc[-1] == pytest.approx(100)
    with pytest.raises(ValueError, match="Post-cutoff"):
        preprocess(market, universe, "2025-12-31", 1, specs)
    returns, anchor = holdout_returns(market, {"universe": universe, "series": specs, "cutoff": "2025-12-31"},
                                     "2026-01-02")
    assert anchor == dates[0] and len(returns) == 1
    assert returns.native.iloc[0] == pytest.approx(.10)
    with pytest.raises(ValueError, match="end date"):
        holdout_returns(market, {"universe": universe, "series": specs, "cutoff": "2025-12-31"}, "2026-01-01")


def test_frozen_certificate_and_tamper_detection(tmp_path):
    source = ROOT / "output" / "tables" / "frozen_portfolio.json"
    frozen = read_frozen(source)
    artifact = frozen["portfolio"]
    mu = pd.Series(artifact["expected_returns"]).reindex(artifact["assets"]).to_numpy()
    sigma = pd.DataFrame(artifact["covariance"]).loc[artifact["assets"], artifact["assets"]].to_numpy()
    mandate = Mandate.from_config(artifact["constraints"])
    weights = pd.Series(artifact["weights"]["Final"]).reindex(artifact["assets"]).to_numpy()
    assert np.linalg.eigvalsh(sigma).min() > 0
    for allocation in artifact["weights"].values():
        mandate.validate(pd.Series(allocation).reindex(artifact["assets"]).to_numpy())
    assert abs(verify_efficiency(weights, mu, sigma, mandate)["equal_return_variance_gap"]) < 2e-8
    target = tmp_path / "tables" / source.name
    target.parent.mkdir()
    frozen["portfolio"]["weights"]["Final"]["us_equity"] += .001
    target.write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match="checksum"):
        evaluate(tmp_path, "2026-01-02", download=False)
    assert list(target.parent.iterdir()) == [target]


def test_trading_drift_cost_and_loss_reconcile():
    index = pd.to_datetime(["2026-01-30", "2026-02-02", "2026-02-03"])
    returns = pd.DataFrame({"first": [.20, .06, -.06], "second": [0., -.08, .08]}, index=index)
    weights = pd.Series({"first": .5, "second": .5})
    for method in ["buy_and_hold", "month_end"]:
        path, contributions = implement(returns, schedule(index, weights, method), 10)
        assert contributions.sum().sum() == pytest.approx(path.wealth.iloc[-1] - 1)
        assert path.turnover.sum() == pytest.approx(0 if method == "buy_and_hold" else .04545454545)
    assert path.cost.iloc[0] == 0


def test_walk_forward_never_uses_holding_week_returns():
    mandate = Mandate.from_config(config("constraints"))
    rng = np.random.default_rng(42)
    index = pd.date_range("2020-01-03", periods=58, freq="W-FRI")
    weekly = pd.DataFrame(rng.normal(0, .02, (58, 8)), index=index, columns=mandate.assets)
    cash = pd.Series(.01, index=index)
    weights, timing = walk_forward_targets(weekly, mandate, 30, cash)
    assert (timing.estimation_end < timing.holding_start).all()
    first = timing.holding_start.iloc[0]
    later = weekly.copy()
    later.loc[first:] = .9
    truncated = later.loc[:first]
    alternatives, _ = walk_forward_targets(truncated, mandate, 30, cash)
    for name in weights:
        np.testing.assert_array_equal(weights[name].loc[first], alternatives[name].loc[first])


def test_simulation_seed_reproduces_terminal_and_path_statistics():
    rng = np.random.default_rng(21)
    weekly = pd.DataFrame(rng.normal(.001, .02, (80, 8)))
    sigma = weekly.cov().to_numpy() * 52
    w = pd.DataFrame(np.full((len(PORTFOLIOS), 8), 1 / 8), index=PORTFOLIOS)
    settings = {**config("settings"), "paths": 100}
    args = (weekly, np.full(8, .06), sigma, np.full(8, .04), w, settings)
    result = simulate(*args)
    for first, second in zip(result, simulate(*args)):
        pd.testing.assert_frame_equal(first, second)
    assert result[0].paths.eq(100).all()
    assert result[0].drawdown_p05.le(0).all()
