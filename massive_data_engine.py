"""Fetch, warehouse, and analyse Bitcoin vs US dollar strength."""
from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
MASSIVE_BASE = "https://api.massive.com"
TRADING_DAYS = 252
LOOKBACK_YEARS = 2

BTC_TICKER = "X:BTCUSD"
DOLLAR_TICKER = "UUP"
DOLLAR_LABEL = "UUP (US Dollar Index ETF)"

BTC_DAILY_PATH = DATA_DIR / "btc_daily.csv"
DOLLAR_DAILY_PATH = DATA_DIR / "uup_daily.csv"
PANEL_PATH = DATA_DIR / "btc_uup_panel.csv"
METADATA_PATH = DATA_DIR / "warehouse_metadata.json"

AssetKind = Literal["crypto", "stocks"]


def _api_key() -> str:
    key = os.environ.get("MASSIVE_API_KEY") or os.environ.get("POLYGON_API_KEY", "")
    if not key:
        raise ValueError(
            "Set MASSIVE_API_KEY (or POLYGON_API_KEY) to download data. "
            "Readers of the deployed app use bundled files in data/ only."
        )
    return key


def _date_window(years: int = LOOKBACK_YEARS) -> tuple[str, str]:
    end = date.today()
    start = end - timedelta(days=int(365.25 * years))
    return start.isoformat(), end.isoformat()


def fetch_daily_aggs(
    ticker: str,
    *,
    years: int = LOOKBACK_YEARS,
    api_key: str | None = None,
    _allow_btc_alt: bool = True,
) -> pd.DataFrame:
    """Daily OHLCV bars from Massive v2 aggregates endpoint."""
    import requests

    key = api_key or _api_key()
    start, end = _date_window(years)
    url = f"{MASSIVE_BASE}/v2/aggs/ticker/{ticker}/range/1/day/{start}/{end}"
    params = {"apiKey": key, "adjusted": "true", "sort": "asc", "limit": 50000}
    resp = requests.get(url, params=params, timeout=60)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("status") not in {"OK", "DELAYED"}:
        raise RuntimeError(f"Massive API error for {ticker}: {payload.get('error', payload)}")
    rows = payload.get("results") or []
    if not rows and ticker == "X:BTCUSD" and _allow_btc_alt:
        return fetch_daily_aggs(
            "X:BTC-USD",
            years=years,
            api_key=key,
            _allow_btc_alt=False,
        )
    if not rows:
        raise RuntimeError(f"No data returned for {ticker} ({start} → {end}).")
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["t"], unit="ms", utc=True).dt.tz_convert(None).dt.normalize()
    out = df.rename(
        columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
    )[["date", "open", "high", "low", "close", "volume"]]
    return out.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def build_analysis_panel(btc: pd.DataFrame, dollar: pd.DataFrame) -> pd.DataFrame:
    """Merge BTC and dollar-proxy closes and add derived analytics columns."""
    panel = btc[["date", "close"]].rename(columns={"close": "btc"})
    panel = panel.merge(
        dollar[["date", "close"]].rename(columns={"close": "dollar"}),
        on="date",
        how="inner",
    )
    panel["log_btc"] = np.log(panel["btc"])
    panel["log_dollar"] = np.log(panel["dollar"])
    panel["btc_return"] = panel["btc"].pct_change()
    panel["dollar_return"] = panel["dollar"].pct_change()
    panel["btc_vol_ann"] = (
        panel["btc_return"].rolling(21).std() * np.sqrt(TRADING_DAYS) * 100
    )
    panel["dollar_vol_ann"] = (
        panel["dollar_return"].rolling(21).std() * np.sqrt(TRADING_DAYS) * 100
    )
    return panel.dropna(subset=["btc", "dollar"]).reset_index(drop=True)


def download_and_warehouse(
    *,
    years: int = LOOKBACK_YEARS,
    api_key: str | None = None,
) -> dict[str, object]:
    """Pull from Massive once and write CSV warehouse files under data/."""
    key = api_key or _api_key()
    start, end = _date_window(years)
    btc = fetch_daily_aggs(BTC_TICKER, years=years, api_key=key)
    dollar = fetch_daily_aggs(DOLLAR_TICKER, years=years, api_key=key)
    panel = build_analysis_panel(btc, dollar)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    btc.to_csv(BTC_DAILY_PATH, index=False)
    dollar.to_csv(DOLLAR_DAILY_PATH, index=False)
    panel.to_csv(PANEL_PATH, index=False)

    meta = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Massive.com",
        "lookback_years": years,
        "window_start": start,
        "window_end": end,
        "btc_ticker": BTC_TICKER,
        "dollar_ticker": DOLLAR_TICKER,
        "dollar_label": DOLLAR_LABEL,
        "btc_rows": len(btc),
        "dollar_rows": len(dollar),
        "panel_rows": len(panel),
        "panel_start": panel["date"].iloc[0].strftime("%Y-%m-%d"),
        "panel_end": panel["date"].iloc[-1].strftime("%Y-%m-%d"),
    }
    METADATA_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_warehouse_metadata() -> dict[str, object]:
    if not METADATA_PATH.exists():
        return {}
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def load_warehouse_panel() -> pd.DataFrame:
    """Load merged analysis panel from bundled warehouse (no API calls)."""
    if not PANEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing warehouse file: {PANEL_PATH}. "
            "Run: python download_data.py"
        )
    panel = pd.read_csv(PANEL_PATH, parse_dates=["date"])
    panel = panel.sort_values("date").reset_index(drop=True)
    # Recompute returns if loading an older warehouse without clean columns.
    if "btc_return" not in panel.columns or panel["btc_return"].isna().any():
        panel["log_btc"] = np.log(panel["btc"])
        panel["log_dollar"] = np.log(panel["dollar"])
        panel["btc_return"] = panel["btc"].pct_change()
        panel["dollar_return"] = panel["dollar"].pct_change()
        panel["btc_vol_ann"] = (
            panel["btc_return"].rolling(21).std() * np.sqrt(TRADING_DAYS) * 100
        )
        panel["dollar_vol_ann"] = (
            panel["dollar_return"].rolling(21).std() * np.sqrt(TRADING_DAYS) * 100
        )
    return panel.dropna(subset=["btc", "dollar"]).reset_index(drop=True)


def _ols(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 10:
        return {"intercept": 0.0, "beta": 0.0, "r2": 0.0}
    if float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return {"intercept": float(np.mean(y)), "beta": 0.0, "r2": 0.0}
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"intercept": float(intercept), "beta": float(slope), "r2": float(r2)}


def log_level_regression(panel: pd.DataFrame) -> dict[str, float]:
    """OLS: log(BTC) ~ log(dollar proxy)."""
    return _ols(panel["log_dollar"].values, panel["log_btc"].values)


def _sig_stars(p: float) -> str:
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def log_regression_significance(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """OLS inference for log(BTC) ~ log(dollar): coefficients, SEs, t-stats, p-values."""
    from math import erf, sqrt

    def _t_pvalue_two_sided(t_stat: float, df: int) -> float:
        # Normal approximation — accurate for df >= 30 (here n ≈ 500).
        z = abs(t_stat)
        phi = 0.5 * (1.0 + erf(z / sqrt(2.0)))
        return float(max(0.0, min(1.0, 2.0 * (1.0 - phi))))

    x = panel["log_dollar"].to_numpy(dtype=float)
    y = panel["log_btc"].to_numpy(dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = len(x)
    if n < 10 or float(np.std(x)) == 0.0:
        return pd.DataFrame(), {}

    x_mean = float(x.mean())
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    resid = y - y_hat
    k = 1
    df = n - k - 1
    sse = float(np.sum(resid**2))
    s2 = sse / df
    sxx = float(np.sum((x - x_mean) ** 2))
    se_beta = float(np.sqrt(s2 / sxx))
    se_intercept = float(np.sqrt(s2 * (1.0 / n + x_mean**2 / sxx)))

    t_beta = slope / se_beta if se_beta > 0 else 0.0
    t_intercept = intercept / se_intercept if se_intercept > 0 else 0.0
    p_beta = _t_pvalue_two_sided(t_beta, df)
    p_intercept = _t_pvalue_two_sided(t_intercept, df)

    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - sse / ss_tot if ss_tot > 0 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / df
    ms_reg = (ss_tot - sse) / k
    ms_err = sse / df
    f_stat = float(ms_reg / ms_err) if ms_err > 0 else 0.0
    f_p = _t_pvalue_two_sided(np.sqrt(f_stat), df)  # F(1, df) with one regressor

    coef = pd.DataFrame(
        [
            {
                "Term": "Intercept (α)",
                "Estimate": float(intercept),
                "Std err": se_intercept,
                "t-stat": float(t_intercept),
                "p-value": p_intercept,
                "Sig.": _sig_stars(p_intercept),
            },
            {
                "Term": f"log({DOLLAR_TICKER}) (β)",
                "Estimate": float(slope),
                "Std err": se_beta,
                "t-stat": float(t_beta),
                "p-value": p_beta,
                "Sig.": _sig_stars(p_beta),
            },
        ]
    )
    summary = {
        "n": float(n),
        "r2": float(r2),
        "adj_r2": float(adj_r2),
        "f_stat": f_stat,
        "f_pvalue": f_p,
        "df": float(df),
    }
    return coef, summary


def rolling_correlation(panel: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    out = panel[["date"]].copy()
    out["rolling_corr"] = (
        panel["dollar_return"].rolling(window).corr(panel["btc_return"])
    )
    return out.dropna()


def rolling_beta(panel: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    """Rolling OLS beta: BTC return ~ dollar return."""
    betas: list[float] = []
    dates: list[pd.Timestamp] = []
    rets_b = panel["btc_return"].values
    rets_d = panel["dollar_return"].values
    dts = panel["date"].values
    for i in range(window, len(panel)):
        y = rets_b[i - window : i]
        x = rets_d[i - window : i]
        if np.any(np.isnan(x)) or np.any(np.isnan(y)):
            continue
        reg = _ols(x, y)
        betas.append(reg["beta"])
        dates.append(dts[i])
    return pd.DataFrame({"date": dates, "rolling_beta": betas})


def lead_lag_correlations(
    panel: pd.DataFrame,
    max_lag: int = 10,
) -> pd.DataFrame:
    clean = panel.dropna(subset=["btc_return", "dollar_return"])
    rows: list[dict[str, float | int]] = []
    for lag in range(-max_lag, max_lag + 1):
        if lag == 0:
            a = clean["dollar_return"]
            b = clean["btc_return"]
        elif lag > 0:
            a = clean["dollar_return"]
            b = clean["btc_return"].shift(-lag)
        else:
            a = clean["dollar_return"].shift(lag)
            b = clean["btc_return"]
        rows.append({"lag_days": lag, "correlation": float(a.corr(b))})
    return pd.DataFrame(rows)


def dollar_regime_study(panel: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Average BTC return when dollar proxy rose vs fell over prior N days."""
    tmp = panel.copy()
    tmp["dollar_nd"] = tmp["dollar"].pct_change(window)
    tmp["regime"] = np.where(tmp["dollar_nd"] > 0, "Dollar up (5d)", "Dollar down (5d)")
    rows = []
    for regime, grp in tmp.dropna(subset=["regime", "btc_return"]).groupby("regime"):
        rows.append(
            {
                "Regime": regime,
                "Days": len(grp),
                "Avg BTC daily return (%)": 100.0 * grp["btc_return"].mean(),
                "BTC vol ann. (%)": float(
                    grp["btc_return"].std() * np.sqrt(TRADING_DAYS) * 100
                ),
            }
        )
    return pd.DataFrame(rows)


def summary_metrics(panel: pd.DataFrame) -> dict[str, float | str]:
    reg = log_level_regression(panel)
    clean = panel.dropna(subset=["btc_return", "dollar_return"])
    corr_level = float(panel["dollar"].corr(panel["btc"]))
    corr_ret = float(clean["dollar_return"].corr(clean["btc_return"]))
    beta_ret = _ols(clean["dollar_return"].values, clean["btc_return"].values)
    return {
        "start_date": panel["date"].iloc[0].date().isoformat(),
        "end_date": panel["date"].iloc[-1].date().isoformat(),
        "n_days": len(panel),
        "btc_start": float(panel["btc"].iloc[0]),
        "btc_end": float(panel["btc"].iloc[-1]),
        "btc_change_pct": 100.0 * (panel["btc"].iloc[-1] / panel["btc"].iloc[0] - 1),
        "dollar_start": float(panel["dollar"].iloc[0]),
        "dollar_end": float(panel["dollar"].iloc[-1]),
        "dollar_change_pct": 100.0 * (panel["dollar"].iloc[-1] / panel["dollar"].iloc[0] - 1),
        "corr_level": corr_level,
        "corr_return": corr_ret,
        "beta_return": beta_ret["beta"],
        "beta_r2": beta_ret["r2"],
        "log_reg_beta": reg["beta"],
        "log_reg_r2": reg["r2"],
        "btc_vol_ann": float(clean["btc_return"].std() * np.sqrt(TRADING_DAYS) * 100),
        "dollar_vol_ann": float(clean["dollar_return"].std() * np.sqrt(TRADING_DAYS) * 100),
    }


def fitted_btc_from_dollar(panel: pd.DataFrame, reg: dict[str, float]) -> pd.Series:
    return np.exp(reg["intercept"] + reg["beta"] * panel["log_dollar"])


def study_verdict(metrics: dict[str, float | str]) -> tuple[str, str]:
    corr = float(metrics["corr_return"])
    beta = float(metrics["beta_return"])
    if corr < -0.15 and beta < 0:
        title = "Inverse link — stronger dollar, weaker Bitcoin (on average)"
        body = (
            f"Daily returns correlate at **{corr:.2f}** with beta **{beta:.2f}**: "
            "when the dollar proxy rises, BTC tends to fall — consistent with "
            "Bitcoin as a dollar-liquidity / risk asset narrative."
        )
    elif corr > 0.15 and beta > 0:
        title = "Positive co-movement — dollar and BTC rise together in this window"
        body = (
            f"Return correlation is **{corr:.2f}** (beta **{beta:.2f}**). "
            "Both may be responding to common macro drivers (liquidity, risk appetite) "
            "rather than a simple inverse dollar hedge."
        )
    else:
        title = "Weak linear link — dollar proxy alone is a noisy BTC signal"
        body = (
            f"Return correlation **{corr:.2f}**, beta **{beta:.2f}**. "
            "BTC has idiosyncratic drivers (halving cycle, regulation, flows) "
            "that dominate short-run co-movement with the dollar index proxy."
        )
    return title, body
