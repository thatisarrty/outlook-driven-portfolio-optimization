from io import BytesIO
import sys

import pandas as pd
import pytest

import main
from src import calculation_audit, data_loader, evaluation, publication, research_stages, run_paths


def test_full_named_run_routes_every_stage_away_from_published_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(run_paths, "ROOT", tmp_path)
    monkeypatch.setattr(main, "ROOT", tmp_path)
    published = tmp_path / "output" / "tables" / "frozen_portfolio.json"
    published.parent.mkdir(parents=True)
    published.write_bytes(b"published snapshot")
    output = tmp_path / "runs" / "new-vintage" / "output"
    calls = []

    def build(download, *, output):
        calls.append(("construct", output, download))

    def evaluate(output, through, download):
        calls.append(("evaluate", output, through, download))
        return pd.Series({"last_observation": through, "trading_observations": 1})

    monkeypatch.setattr(main, "build", build)
    monkeypatch.setattr(research_stages, "run_research", lambda output, stage: calls.append((stage, output)))
    monkeypatch.setattr(evaluation, "evaluate", evaluate)
    monkeypatch.setattr(calculation_audit, "audit", lambda output: calls.append(("audit", output)))
    monkeypatch.setattr(publication, "publish", lambda root, *, output: calls.append(("report", output)))
    monkeypatch.setattr(sys, "argv", ["main.py", "--run", "new-vintage", "--stage", "all",
                                     "--download", "--through", "2026-12-16"])
    main.main()

    assert calls == [("construct", output, True), ("backtest", output), ("simulate", output),
                     ("evaluate", output, "2026-12-16", True), ("audit", output), ("report", output)]
    assert published.read_bytes() == b"published snapshot"
    with pytest.raises(ValueError, match="Run names"):
        run_paths.run_output("../output")


def test_vintage_uses_separate_pre_cutoff_and_holdout_caches(tmp_path, monkeypatch):
    output = tmp_path / "runs" / "fresh" / "output"
    data = run_paths.run_data(output)
    calls = []

    def capture(specs, start, end, raw, register, download):
        calls.append((set(specs), start, end, raw, register, download))
        return {}, pd.DataFrame()

    monkeypatch.setattr(data_loader, "load_window", capture)
    monkeypatch.setattr(evaluation, "load_window", capture)
    specs = {"required": {"required": True}, "old_optional": {"required": False},
             "new_optional": {"required": False}}
    monkeypatch.setattr(data_loader, "config", lambda name: specs)
    settings = {"history_start": "2015-01-01", "cutoff": "2025-12-31"}
    data_loader.load_market(settings, True, data_dir=data, frozen_series={"required", "old_optional"})
    evaluation.load_holdout(output, {"series": {"required": specs["required"]}}, "2026-12-16", True)

    assert calls == [
        ({"required", "old_optional"}, "2015-01-01", "2025-12-31", data / "raw",
         data / "metadata" / "market_data_register.csv", True),
        ({"required"}, "2025-12-22", "2026-12-16", data / "raw" / "holdout_2026",
         data / "metadata" / "holdout_2026.csv", True),
    ]


def test_required_provider_series_retries_transient_failure(tmp_path, monkeypatch):
    endpoint = "https://example.test/series"
    monkeypatch.setattr(data_loader, "series_urls", lambda *_: [endpoint])
    monkeypatch.setattr(data_loader, "parse_response", lambda *_: pd.Series(
        [100.0], index=pd.to_datetime(["2025-12-31"]),
    ))
    timeouts = []

    def request(url, timeout):
        timeouts.append(timeout)
        if len(timeouts) == 1:
            raise TimeoutError("temporary timeout")
        return BytesIO(b"validated response")

    monkeypatch.setattr(data_loader, "urlopen", request)
    prices, _ = data_loader.load_window(
        {"series": {"provider": "yahoo", "required": True, "field": "adjusted"}},
        "2015-01-01", "2025-12-31", tmp_path / "raw", tmp_path / "register.csv", True,
    )
    assert timeouts == [16, 30]
    assert prices["series"].iloc[-1] == 100
