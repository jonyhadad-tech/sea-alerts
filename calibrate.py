"""Learn per-model wind bias from IMS live stations (Envista API).

For each calibration point we find the nearest active IMS station with a wind-speed
sensor, pull the last N days of observations, pull what each model forecast for the
same hours (Open-Meteo historical-forecast API), and fit obs ≈ a·forecast + b per model.
Models that err less get more weight. Result: calibration.json, read by sea_alerts.py.
"""
from __future__ import annotations

import json
import math
import statistics
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

IMS = "https://api.ims.gov.il/v1/envista"
HIST = "https://historical-forecast-api.open-meteo.com/v1/forecast"
MS_TO_KN = 1.943844
IST = timezone(timedelta(hours=2))
LOCAL = ZoneInfo("Asia/Jerusalem")


def _json(url: str, headers: dict | None = None) -> dict | list:
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=45) as r:
        return json.load(r)


def _km(lat1, lon1, lat2, lon2) -> float:
    dy = (lat2 - lat1) * 111.0
    dx = (lon2 - lon1) * 111.0 * math.cos(math.radians(lat1))
    return math.hypot(dx, dy)


def nearest_wind_station(stations: list, lat: float, lon: float, max_km: float):
    best = None
    for s in stations:
        if not s.get("active", True):
            continue
        loc = s.get("location") or {}
        if loc.get("latitude") is None:
            continue
        ws = next((m for m in s.get("monitors", []) if m.get("name") == "WS" and m.get("active", True)), None)
        if not ws:
            continue
        d = _km(lat, lon, loc["latitude"], loc["longitude"])
        if d <= max_km and (best is None or d < best[3]):
            best = (s["stationId"], ws["channelId"], s.get("name", "?"), d)
    return best


def observations(token: str, sid: int, ch: int, start: datetime, end: datetime) -> dict[str, float]:
    """Hourly mean wind (kn) keyed 'YYYY-MM-DDTHH' (local time, as IMS returns it)."""
    q = urllib.parse.urlencode({"from": f"{start:%Y/%m/%d}", "to": f"{end:%Y/%m/%d}"})
    data = _json(f"{IMS}/stations/{sid}/data/{ch}?{q}", {"Authorization": f"ApiToken {token}"})
    buckets: dict[str, list] = {}
    for rec in data.get("data", []) if isinstance(data, dict) else []:
        # IMS stamps are always Israel *standard* time (UTC+2); convert to local clock time (DST-aware)
        t = datetime.fromisoformat(rec["datetime"])
        t = (t if t.tzinfo else t.replace(tzinfo=IST)).astimezone(LOCAL)
        for c in rec.get("channels", []):
            if c.get("valid", True) and c.get("value") is not None:
                buckets.setdefault(f"{t:%Y-%m-%dT%H}", []).append(c["value"] * MS_TO_KN)
    return {k: statistics.fmean(v) for k, v in buckets.items()}


def model_forecasts(lat, lon, models, start, end, tz) -> dict[str, dict[str, float]]:
    q = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon, "hourly": "wind_speed_10m", "wind_speed_unit": "kn",
        "timezone": tz, "start_date": f"{start:%Y-%m-%d}", "end_date": f"{end:%Y-%m-%d}",
        "models": ",".join(models),
    })
    h = _json(f"{HIST}?{q}")["hourly"]
    out = {}
    for m in models:
        series = h.get(f"wind_speed_10m_{m}") or (h.get("wind_speed_10m") if len(models) == 1 else None)
        if series:
            out[m] = {t[:13]: v for t, v in zip(h["time"], series) if v is not None}
    return out


METHOD = "windy-bias-v3"
KITE_KN = 17
WINDY_KN = 10


def fit(pairs: list[tuple[float, float]], min_n: int = 30):
    """Per-model offset learned on windy hours only: obs ≈ forecast + b.

    Calm hours dominate any month and pulled earlier fits toward shrinking strong winds,
    which hid every 17+ kn hour. We only alert on wind, so the correction is learned where
    it matters (forecast or observation ≥ 10 kn), as a robust median offset with no scaling.
    """
    windy = [(x, y) for x, y in pairs if max(x, y) >= WINDY_KN]
    if len(windy) < min_n:
        return None
    b = statistics.median(y - x for x, y in windy)
    fixed = [(x + b, y) for x, y in windy]
    kite = [f >= KITE_KN for f, y in fixed if y >= KITE_KN]
    alarms = [y >= KITE_KN - 2 for f, y in fixed if f >= KITE_KN]
    return {"a": 1.0, "b": round(b, 2),
            "mae_raw": round(statistics.fmean(abs(y - x) for x, y in windy), 2),
            "mae": round(statistics.fmean(abs(y - f) for f, y in fixed), 2),
            "mae_windy": round(statistics.fmean(abs(y - f) for f, y in fixed), 2),
            "kite_hits": f"{sum(kite)}/{len(kite)}", "kite_alarms_ok": f"{sum(alarms)}/{len(alarms)}",
            "n": len(windy)}


def calibrate(cfg: dict, token: str, out_path: Path, today: datetime | None = None) -> dict:
    c = cfg["calibration"]
    today = today or datetime.now()
    end = today - timedelta(days=1)
    start = end - timedelta(days=c.get("days", 30))
    models = cfg["models"]["wind"]
    stations = _json(f"{IMS}/stations", {"Authorization": f"ApiToken {token}"})
    pairs: dict[str, list] = {m: [] for m in models}
    used = []
    for p in c["points"]:
        st = nearest_wind_station(stations, p["lat"], p["lon"], c.get("max_station_km", 15))
        if not st:
            continue
        sid, ch, name, dist = st
        obs = observations(token, sid, ch, start, end)
        fc = model_forecasts(p["lat"], p["lon"], models, start, end, cfg["timezone"])
        used.append({"point": p["name"], "station": name, "id": sid, "km": round(dist, 1), "hours": len(obs)})
        h0, h1 = c.get("hours", [7, 17])
        for m, series in fc.items():
            for k, f in series.items():
                if k in obs and h0 <= int(k[11:13]) <= h1:
                    pairs[m].append((f, obs[k]))
    result = {m: r for m in models if (r := fit(pairs[m]))}
    if result:  # weight ~ 1/MAE², normalised to mean 1
        inv = {m: 1 / max(r["mae_windy"], 0.5) ** 2 for m, r in result.items()}
        mean = statistics.fmean(inv.values())
        for m in result:
            result[m]["w"] = round(inv[m] / mean, 2)
    calib = {"method": METHOD, "updated": today.isoformat(timespec="minutes"), "period": [f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}"],
             "stations": used, "models": result}
    out_path.write_text(json.dumps(calib, ensure_ascii=False, indent=1))
    return calib


def summary(calib: dict) -> str:
    lines = [f"📊 דוח דיוק (מול תחנות IMS, {calib['period'][0]} עד {calib['period'][1]})"]
    for m, r in sorted(calib["models"].items(), key=lambda kv: kv[1]["mae_windy"]):
        lines.append(f"{m}: טעות בימי רוח {r['mae_windy']:.1f} קשר · זיהה שעות 17+: {r['kite_hits']}"
                     f" · התראות נכונות: {r['kite_alarms_ok']} · משקל {r['w']}")
    lines.append("תחנות: " + ", ".join(f"{s['station']} ({s['km']} ק\"מ)" for s in calib["stations"]))
    return "\n".join(lines)
