"""External indicator collection.

Live connectors (used when AA_DATA_MODE=live):
  * USD/KGS  - National Bank of the Kyrgyz Republic daily XML
               (https://www.nbkr.kg/XML/daily.xml, <Currency ISOCode="USD"><Value>)
  * Weather  - Open-Meteo forecast API (free, no key) for the Jeruy area in
               Talas Region: daily temperature and precipitation incl. past days
  * Gold     - only if GOLD_API_URL is configured (a JSON endpoint returning
               {"price": <USD/oz>}); no free keyless source was verified.
Electricity tariffs, diesel prices, river flow and road access have no
verified machine-readable public source: they come from the demonstration
dataset (labelled DEMO) until an official feed or manual upload is provided.

Live values are appended to the history with data_status="live"; the history
itself stays DEMO unless real historical data is loaded.
Never fabricates a value: a failed connector leaves the indicator on its last
stored observation, which the scoring marks as historical once it is stale.
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from datetime import date

import pandas as pd

import config

JERUY_LAT, JERUY_LON = 42.52, 72.24  # approximate site area, Talas Region


def load_demo_indicators(path=None) -> pd.DataFrame:
    df = pd.read_csv(path or config.SAMPLE_INDICATORS)
    df["data_status"] = "demo"
    return df


def fetch_nbkr_usd(timeout: int = 10) -> list[dict]:
    import requests

    resp = requests.get("https://www.nbkr.kg/XML/daily.xml", timeout=timeout)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    rate_date = root.attrib.get("Date")
    for cur in root.iter("Currency"):
        if cur.attrib.get("ISOCode") == "USD":
            value = float(cur.findtext("Value").replace(",", "."))
            nominal = float((cur.findtext("Nominal") or "1").replace(",", "."))
            d = pd.to_datetime(rate_date, dayfirst=True).date() if rate_date else date.today()
            return [{"indicator_id": "usd_kgs", "obs_date": d.isoformat(), "value": value / nominal,
                     "unit": "KGS per USD", "source": "NBKR daily XML", "data_status": "live"}]
    raise ValueError("USD not found in NBKR XML")


def fetch_open_meteo(timeout: int = 10) -> list[dict]:
    import requests

    params = {"latitude": JERUY_LAT, "longitude": JERUY_LON, "timezone": "Asia/Bishkek", "past_days": 7,
              "forecast_days": 1, "daily": "temperature_2m_mean,precipitation_sum"}
    resp = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=timeout)
    resp.raise_for_status()
    daily = resp.json()["daily"]
    rows, precip = [], []
    for d, t, p in zip(daily["time"], daily["temperature_2m_mean"], daily["precipitation_sum"]):
        precip.append(p or 0.0)
        if t is not None:
            rows.append({"indicator_id": "temperature", "obs_date": d, "value": float(t), "unit": "°C",
                         "source": "Open-Meteo", "data_status": "live"})
    if len(precip) >= 7:
        rows.append({"indicator_id": "precipitation", "obs_date": daily["time"][-1],
                     "value": float(sum(precip[-7:])), "unit": "mm", "source": "Open-Meteo",
                     "data_status": "live"})
    return rows


def fetch_gold(timeout: int = 10) -> list[dict]:
    import requests

    url = os.getenv("GOLD_API_URL", "")
    if not url:
        raise RuntimeError("GOLD_API_URL not configured")
    headers = {"Authorization": f"Bearer {os.getenv('GOLD_API_KEY')}"} if os.getenv("GOLD_API_KEY") else {}
    resp = requests.get(url, timeout=timeout, headers=headers)
    resp.raise_for_status()
    return [{"indicator_id": "gold_price", "obs_date": date.today().isoformat(),
             "value": float(resp.json()["price"]), "unit": "USD/oz", "source": url, "data_status": "live"}]


LIVE_CONNECTORS = {"USD/KGS (NBKR)": fetch_nbkr_usd, "Weather (Open-Meteo)": fetch_open_meteo,
                   "Gold price (configured API)": fetch_gold}


def collect_indicators(mode: str | None = None) -> tuple[pd.DataFrame, list[dict]]:
    mode = (mode or config.DATA_MODE).lower()
    hist = load_demo_indicators()
    report = [{"source": "Demonstration indicator history", "status": "demo", "items": len(hist)}]
    if mode != "live":
        return hist, report
    live_rows = []
    for name, fn in LIVE_CONNECTORS.items():
        try:
            rows = fn()
            live_rows.extend(rows)
            report.append({"source": name, "status": "ok", "items": len(rows)})
        except Exception as exc:
            report.append({"source": name, "status": "unavailable", "items": 0, "error": str(exc)[:200]})
    if live_rows:
        live = pd.DataFrame(live_rows)
        key = ["indicator_id", "obs_date"]
        hist = pd.concat([hist[~hist.set_index(key).index.isin(live.set_index(key).index)], live],
                         ignore_index=True)
    return hist, report


# ------------------------------------------------------------------ 7-day forecast
def load_demo_forecast(path=None) -> pd.DataFrame:
    return pd.read_csv(path or config.SAMPLE_FORECAST)


def fetch_forecast(timeout: int = 10) -> pd.DataFrame:
    """Прогноз Open-Meteo на 7 дней у Джеруя (температура, осадки, снег, ветер)."""
    import requests

    lat, lon = config.JERUY_COORDS
    params = {"latitude": lat, "longitude": lon, "timezone": "Asia/Bishkek", "forecast_days": 8,
              "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,snowfall_sum,wind_speed_10m_max",
              "wind_speed_unit": "ms"}
    resp = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=timeout)
    resp.raise_for_status()
    d = resp.json()["daily"]
    df = pd.DataFrame({"forecast_date": d["time"], "t_max": d["temperature_2m_max"], "t_min": d["temperature_2m_min"],
                       "precip_mm": d["precipitation_sum"], "snow_cm": d["snowfall_sum"],
                       "wind_ms": d["wind_speed_10m_max"]})
    df["source"], df["data_status"] = "Open-Meteo", "live"
    return df.iloc[1:8] if len(df) > 7 else df


def collect_forecast(mode: str | None = None) -> tuple[pd.DataFrame, dict]:
    mode = (mode or config.DATA_MODE).lower()
    if mode == "live":
        try:
            return fetch_forecast(), {"source": "Прогноз погоды (Open-Meteo)", "status": "ok", "items": 7}
        except Exception as exc:
            demo = load_demo_forecast()
            return demo, {"source": "Прогноз погоды (Open-Meteo)", "status": "fallback", "items": len(demo),
                          "error": str(exc)[:200]}
    demo = load_demo_forecast()
    return demo, {"source": "Демо-прогноз погоды", "status": "demo", "items": len(demo)}
