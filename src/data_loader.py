"""Fetch dated market observations and maintain an auditable local cache."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "Mozilla/5.0"


def config(name: str) -> dict:
    """Read one versioned YAML configuration."""
    return yaml.safe_load((ROOT / "config" / f"{name}.yaml").read_text(encoding="utf-8"))


def series_urls(spec: dict, start: str, end: str) -> list[str]:
    """Generate inclusive dates for data providers with different end-date conventions."""
    ticker = spec["ticker"]
    if spec["provider"] == "yahoo":
        start_time = int(pd.Timestamp(start, tz="UTC").timestamp())
        end_time = int((pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1, seconds=-1)).timestamp())
        args = urlencode(dict(period1=start_time, period2=end_time, interval="1d", events="div,splits"))
        return [
            f"https://query{host}.finance.yahoo.com/v8/finance/chart/{quote(ticker, safe='')}?{args}"
            for host in (2, 1)
        ]
    if spec["provider"] == "msci":
        args = urlencode(dict(
            currency_symbol=spec["currency"], index_variant=spec["field"],
            start_date=start.replace("-", ""), end_date=end.replace("-", ""),
            data_frequency="DAILY", index_codes=ticker,
        ))
        return [f"https://app2.msci.com/products/service/index/indexmaster/getLevelDataForGraph?{args}"]
    if spec["provider"] == "fred":
        args = urlencode(dict(id=ticker, cosd=start, coed=end))
        return [
            f"https://fred.stlouisfed.org/graph/fredgraph.csv?{args}",
            f"https://fred.stlouisfed.org/graph/fredgraph.csv?{urlencode(dict(cosd=max(start, end[:4]+'-01-01'), coed=end, id=ticker))}",
        ]
    dataset, key = ticker.split(".", 1)
    args = urlencode(dict(startPeriod=start, endPeriod=end, format="csvdata"))
    recent = urlencode(dict(startPeriod=max(start, end[:4]+"-01-01"), endPeriod=end, format="csvdata"))
    return [f"https://data-api.ecb.europa.eu/service/data/{dataset}/{key}?{query}" for query in (args, recent)]


def parse_response(payload: bytes, spec: dict) -> pd.Series:
    """Parse a provider response using only observations and stable series metadata."""
    provider = spec["provider"]
    if provider == "yahoo":
        result = json.loads(payload)["chart"]["result"][0]
        meta = result["meta"]
        if meta["currency"] != spec["currency"] or meta["symbol"] != spec["ticker"]:
            raise ValueError(f"Unexpected Yahoo symbol or currency for {spec['ticker']}")
        dates = pd.to_datetime(result["timestamp"], unit="s", utc=True)
        dates = dates.tz_convert(meta["exchangeTimezoneName"]).tz_localize(None).normalize()
        indicators = result["indicators"]
        if spec["field"] == "adjusted":
            values = indicators["adjclose"][0]["adjclose"]
        else:
            values = indicators["quote"][0]["close"]
    elif provider == "msci":
        result = json.loads(payload)
        expected = (spec["ticker"], spec["field"], spec["currency"])
        actual = (result["msci_index_code"], result["index_variant_type"], result["ISO_currency_symbol"])
        if actual != expected:
            raise ValueError(f"Unexpected MSCI metadata {actual}")
        frame = pd.DataFrame(result["indexes"]["INDEX_LEVELS"])
        dates = pd.to_datetime(frame["calc_date"].astype(str), format="%Y%m%d")
        values = frame["level_eod"]
    else:
        frame = pd.read_csv(BytesIO(payload))
        if provider == "fred":
            dates = pd.to_datetime(frame["observation_date"])
            values = frame[spec["ticker"]]
        else:
            dates = pd.to_datetime(frame["TIME_PERIOD"])
            values = frame["OBS_VALUE"]
    return pd.Series(pd.to_numeric(values, errors="coerce").to_numpy()
                     if isinstance(values, pd.Series) else pd.to_numeric(values, errors="coerce"),
                     index=pd.DatetimeIndex(dates, name="date"), dtype=float)


def validate_series(series: pd.Series, end: str, positive: bool) -> pd.Series:
    """Fail on future dates, duplicates, invalid values and empty responses."""
    if series.index.has_duplicates or series.index.isna().any():
        raise ValueError("Invalid or duplicate market dates")
    if (series.index > pd.Timestamp(end)).any():
        raise ValueError("Market observations extend past the point-in-time cutoff")
    clean = series.dropna().sort_index()
    if clean.empty or not clean.abs().lt(float("inf")).all() or (positive and clean.le(0).any()):
        raise ValueError("Empty or invalid market observations")
    return clean


def write_atomic(path: Path, payload: bytes) -> None:
    """Publish a cache file only once the write completes."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(payload)
        temporary = Path(handle.name)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_market(settings: dict, download: bool = False, *, data_dir: Path | None = None,
                frozen_series: set[str] | None = None) -> tuple[dict[str, pd.Series], pd.DataFrame]:
    """Load verified market series. A missing required series stops the run."""
    start, end = settings["history_start"], settings["cutoff"]
    if data_dir is None:
        data_dir = ROOT / "data"
    specs = config("data_sources")
    if frozen_series is not None:
        specs = {key: specs[key] for key in specs if key in frozen_series or specs[key]["required"]}
    return load_window(specs, start, end, data_dir / "raw",
                       data_dir / "metadata" / "market_data_register.csv", download)


def load_window(specs: dict, start: str, end: str, raw: Path, register: Path,
                download: bool) -> tuple[dict[str, pd.Series], pd.DataFrame]:
    """Fetch a requested date window into its own cache and metadata register."""
    raw.mkdir(parents=True, exist_ok=True)

    def load_one(item: tuple[str, dict]) -> tuple[str, pd.Series | None, dict]:
        name, spec = item
        path = raw / f"{name}_{start}_{end}.{'json' if spec['provider'] in ('yahoo', 'msci') else 'csv'}"
        origin = path.with_suffix(path.suffix + ".url")
        urls = series_urls(spec, start, end)
        candidates = [None] if path.exists() else urls if download else []
        errors = []
        retries = set()
        for url in candidates:
            try:
                if url is None:
                    payload = path.read_bytes()
                    source = origin.read_text(encoding="utf-8") if origin.exists() else urls[0]
                else:
                    request = Request(url, headers={"User-Agent": USER_AGENT})
                    with urlopen(request, timeout=30 if url in retries else 16) as response:
                        payload = response.read()
                    source = url
                initial = parse_response(payload, spec)
                clean = validate_series(initial, end, spec["field"] != "percent").loc[start:end]
                if clean.empty:
                    raise ValueError("No observations inside configured window")
                if url is not None:
                    write_atomic(path, payload)
                    write_atomic(origin, url.encode())
                return name, clean.rename(name), {
                    "series": name, **spec, "source": source, "file": path.name,
                    "first_date": clean.index[0].date(), "last_date": clean.index[-1].date(),
                    "observations": len(clean), "missing_provider_values": int(initial.isna().sum()),
                    "sha256": sha256(payload).hexdigest(),
                }
            except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                errors.append(f"{type(error).__name__}: {error}")
                transient = (error.code == 429 or error.code >= 500) if isinstance(error, HTTPError) else (
                    isinstance(error, (TimeoutError, ConnectionError, URLError))
                )
                if spec["required"] and url is not None and transient and url not in retries:
                    retries.add(url)
                    candidates.append(url)
        return name, None, {"series": name, **spec, "source": urls[0],
                            "error": " | ".join(errors) or "No cached response"}

    with ThreadPoolExecutor(max_workers=8 if download else 1) as pool:
        results = list(pool.map(load_one, specs.items()))
    audit = pd.DataFrame([row for _, _, row in results])
    register.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(register, index=False)
    market = {}
    missing = []
    for name, series, row in results:
        if series is not None:
            market[name] = series
        elif row["required"]:
            missing.append(f"{name} ({row['error']})")
        else:
            logging.info("Optional series unavailable: %s (%s)", name, row["error"])
    if missing:
        raise RuntimeError("Missing essential dated market data. " + "; ".join(missing))
    return market, audit
