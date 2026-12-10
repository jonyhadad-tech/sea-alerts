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
import time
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


def _json(url: str, headers: dict | None = None, tries: int = 3) -> dict | list:
    req = urllib.request.Request(url, headers=headers or {})
    for attempt in range(tries):   # IMS times out now and then
        try:
            with urllib.request.urlopen(req, timeout=45) as r:
                return json.load(r)
        except (OSError, ValueError):
            if attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))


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
        mons = {m.get("name"): m for m in s.get("monitors", []) if m.get("active", True)}
        ws = mons.get("WS")
        if not ws:
            continue
        d = _km(lat, lon, loc["latitude"], loc["longitude"])
        if d <= max_km and (best is None or d < best[3]):
            gust = mons.get("WSmax")
            best = (s["stationId"], ws["channelId"], s.get("name", "?"), d, gust["channelId"] if gust else None)
    return best


def observations(token: str, sid: int, ch: int, start: datetime, end: datetime, agg=statistics.fmean) -> dict[str, float]:
    """Hourly wind (kn) keyed 'YYYY-MM-DDTHH' (local time): mean by default, `agg=max` for gusts."""
    # IMS "to" is exclusive: ask one day more, then drop anything after `end`
    q = urllib.parse.urlencode({"from": f"{start:%Y/%m/%d}", "to": f"{end + timedelta(days=1):%Y/%m/%d}"})
    data = _json(f"{IMS}/stations/{sid}/data/{ch}?{q}", {"Authorization": f"ApiToken {token}"})
    last = f"{end:%Y-%m-%d}"
    buckets: dict[str, list] = {}
    for rec in data.get("data", []) if isinstance(data, dict) else []:
        # IMS stamps are always Israel *standard* time (UTC+2); convert to local clock time (DST-aware)
        t = datetime.fromisoformat(rec["datetime"])
        t = (t if t.tzinfo else t.replace(tzinfo=IST)).astimezone(LOCAL)
        for c in rec.get("channels", []):
            if c.get("valid", True) and c.get("value") is not None:
                if f"{t:%Y-%m-%d}" <= last:
                    buckets.setdefault(f"{t:%Y-%m-%dT%H}", []).append(c["value"] * MS_TO_KN)
    return {k: agg(v) for k, v in buckets.items()}


def model_forecasts(lat, lon, models, start, end, tz, var: str = "wind_speed_10m") -> dict[str, dict[str, float]]:
    q = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon, "hourly": var, "wind_speed_unit": "kn",
        "timezone": tz, "start_date": f"{start:%Y-%m-%d}", "end_date": f"{end:%Y-%m-%d}",
        "models": ",".join(models),
    })
    h = _json(f"{HIST}?{q}")["hourly"]
    out = {}
    for m in models:
        series = h.get(f"{var}_{m}") or (h.get(var) if len(models) == 1 else None)
        if series:
            out[m] = {t[:13]: v for t, v in zip(h["time"], series) if v is not None}
    return out


METHOD = "windy-bias-v10"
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
    rows: list[tuple[float, dict]] = []      # (observed, {model: forecast}) per station-hour
    gust_rows: list[tuple[float, float, float]] = []   # (obs mean, obs max gust, predicted gust factor)
    per_point: dict[str, tuple] = {}
    bt_fc: dict[str, dict] = {}     # point -> model -> hour -> forecast (backtest)
    bt_obs: dict[str, dict] = {}    # point -> hour -> observed (backtest)
    used = []
    for p in c["points"]:
        st = nearest_wind_station(stations, p["lat"], p["lon"], c.get("max_station_km", 15))
        if not st:
            try:  # no station here: keep its forecast for the backtest only
                bt_fc[p["name"]] = model_forecasts(p["lat"], p["lon"], models, start, end, cfg["timezone"])
            except Exception as e:  # noqa: BLE001
                print(f"[backtest forecast skipped] {p['name']}: {e}")
            continue
        sid, ch, name, dist, gch = st
        obs = observations(token, sid, ch, start, end)
        fc = model_forecasts(p["lat"], p["lon"], models, start, end, cfg["timezone"])
        bt_fc[p["name"]], bt_obs[p["name"]] = fc, obs
        used.append({"point": p["name"], "station": name, "id": sid, "ch": ch, "km": round(dist, 1), "hours": len(obs)})
        h0, h1 = c.get("hours", [7, 17])
        if gch is not None:
            try:  # gusts are an extra; never lose the wind calibration over them
                gobs = observations(token, sid, gch, start, end, agg=max)
                gfc = model_forecasts(p["lat"], p["lon"], models, start, end, cfg["timezone"], "wind_gusts_10m")
                rfc = model_forecasts(p["lat"], p["lon"], models, start, end, cfg["timezone"], "precipitation")
                pred = {}   # per hour: the forecast features a gusty-day rule may use
                for k in obs:
                    ratio = gust_factor({m: fc[m].get(k) for m in fc}, {m: gfc[m].get(k) for m in gfc})
                    rain = [rfc[m][k] for m in rfc if rfc[m].get(k) is not None]
                    if ratio is not None or rain:
                        pred[k] = {"ratio": ratio, "rain": statistics.median(rain) if rain else None}
                per_point[p["name"]] = (obs, gobs, pred)
                gust_rows += [(obs[k], gobs[k], pred[k]) for k in obs
                              if k in gobs and k in pred and h0 <= int(k[11:13]) <= h1]
            except Exception as e:  # noqa: BLE001
                print(f"[gust calibration skipped] {name}: {e}")
        for m, series in fc.items():
            for k, f in series.items():
                if k in obs and h0 <= int(k[11:13]) <= h1:
                    pairs[m].append((f, obs[k]))
        for k, o in obs.items():
            if h0 <= int(k[11:13]) <= h1:
                per = {m: fc[m][k] for m in fc if k in fc[m]}
                if per:
                    rows.append((o, per))
    result = {m: r for m in models if (r := fit(pairs[m]))}
    if result:  # weight ~ 1/MAE², normalised to mean 1
        inv = {m: 1 / max(r["mae_windy"], 0.5) ** 2 for m, r in result.items()}
        mean = statistics.fmean(inv.values())
        for m in result:
            result[m]["w"] = round(inv[m] / mean, 2)
    calib = {"method": METHOD, "updated": today.isoformat(timespec="minutes"), "period": [f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}"],
             "stations": used, "models": result,
             "kite_boost": kite_boost(rows, result, c.get("kite_recall", 0.8)),
             "gust": gust_calib(gust_rows, c.get("gusty_factor", 1.4)),
             "sessions": session_check(per_point, start, end)}
    try:
        h0, h1 = c.get("hours", [7, 17])
        cons = {}
        for name, fc in bt_fc.items():
            hours = {k for m in fc for k in fc[m]}
            cons[name] = {}
            for k in hours:
                vals = [(max(0.0, result[m]["a"] * fc[m][k] + result[m]["b"]), result[m].get("w", 1.0))
                        for m in fc if m in result and fc[m].get(k) is not None]
                if vals:
                    cons[name][k] = _wmedian(vals)
        calib["backtest"] = backtest_grid(cons, bt_obs, h0, h1 - 1)
    except Exception as e:  # noqa: BLE001
        print(f"[backtest skipped] {e}")
    out_path.write_text(json.dumps(calib, ensure_ascii=False, indent=1))
    return calib


def _wmedian(pairs):
    pairs = sorted(pairs)
    total, acc = sum(w for _, w in pairs), 0.0
    for v, w in pairs:
        acc += w
        if acc >= total / 2:
            return v
    return pairs[-1][0]


def kite_boost(rows, models: dict, target: float, level: float = KITE_KN, max_boost: float = 6.0) -> dict:
    """Extra knots on the corrected consensus, tuned against what the stations measured.

    Models smooth out strong wind, so even bias-corrected they miss many windy hours.
    Too small a boost misses kite days, too big floods every day with alerts. We pick the
    boost with the best F2 score (recall counts twice as much as precision: a missed day
    hurts more than a wasted look), and re-learn it every day as data accumulates.
    `target` is kept for config compatibility as a minimum recall preference on ties.
    """
    cons = []
    for o, per in rows:
        vals = [(f + models[m]["b"], models[m].get("w", 1.0)) for m, f in per.items() if m in models]
        if vals:
            cons.append((_wmedian(vals), o))
    windy = [(c, o) for c, o in cons if o >= level]
    if len(windy) < 10:
        return {"kn": 0.0, "note": "not enough windy hours yet", "n_windy": len(windy)}

    def stats(b):
        hits = sum(c + b >= level for c, _ in windy)
        alarms = [o for c, o in cons if c + b >= level]
        good = sum(o >= level - 2 for o in alarms)
        rec = hits / len(windy)
        prec = good / len(alarms) if alarms else 1.0
        f2 = 5 * prec * rec / (4 * prec + rec) if prec + rec else 0.0
        return f2, rec, prec, hits, good, len(alarms)

    best = max((stats(b10 / 10) + (b10 / 10,) for b10 in range(0, int(max_boost * 10) + 1, 5)),
               key=lambda r: (round(r[0], 3), r[1] >= target, -r[6]))
    f2, rec, prec, hits, good, n_alarms, boost = best
    return {"kn": boost, "recall": f"{hits}/{len(windy)}", "precision": f"{good}/{n_alarms}",
            "f2": round(f2, 2), "n_windy": len(windy)}


def gust_factor(wind: dict, gust: dict, min_kn: float = 5.0) -> float | None:
    """Median over models of forecast gust / forecast mean wind (raw model values)."""
    f = [gust[m] / w for m, w in wind.items() if w and w >= min_kn and gust.get(m)]
    return statistics.median(f) if f else None


GUST_LEVEL = 15   # judge gustiness only on kiteable hours
MIN_GUSTY = 15    # below this many gusty/steady hours, keep config's default threshold


GUST_RULES = {   # forecast feature -> thresholds to try; an hour is flagged when feature >= threshold
    "ratio": [t / 100 for t in range(120, 201, 5)],   # models' gust / mean wind
    "rain": [0.1, 0.2, 0.3, 0.5, 1.0, 2.0],            # showers: post-frontal, convective, gusty
}
MIN_LIFT = 1.3   # a rule must flag gusty hours this much more often than chance, or no tag at all


def gust_calib(rows, gusty_factor: float) -> dict:
    """Learn which forecast signal, if any, predicts a really gusty day at the beach.

    A gusty hour = the station's max gust is at least `gusty_factor` × its mean wind (7/12/2026,
    "enough wind for a 9 but very gusty, holes and sudden strong gusts", measured 1.44).
    We try each rule in GUST_RULES on the windy hours, score it with F0.5 (precision counts double:
    a tag that shows up on every windy day tells nothing), and keep the best one only if its
    precision beats the base rate by MIN_LIFT. Re-learned every day as data accumulates.
    """
    windy = [(o, g, p) for o, g, p in rows if o >= GUST_LEVEL]
    gusty = [g / o >= gusty_factor for o, g, p in windy]
    base = {"gusty_factor": gusty_factor, "n_windy": len(windy), "n_gusty": sum(gusty),
            "base_rate": round(sum(gusty) / len(windy), 2) if windy else None}
    if sum(gusty) < MIN_GUSTY or len(windy) - sum(gusty) < MIN_GUSTY:
        return {"rule": None, **base, "note": "not enough windy hours yet"}
    rate = sum(gusty) / len(windy)
    best = None
    for name, ts in GUST_RULES.items():
        for t in ts:
            flag = [(p.get(name) or 0) >= t for o, g, p in windy]
            n_tag = sum(flag)
            if n_tag < 5:
                continue
            good = sum(f and y for f, y in zip(flag, gusty))
            prec, rec = good / n_tag, good / sum(gusty)
            f05 = 1.25 * prec * rec / (0.25 * prec + rec) if good else 0.0
            if best is None or f05 > best[0]:
                best = (f05, name, t, good, n_tag, prec)
    if not best or best[5] < rate * MIN_LIFT:
        return {"rule": None, **base, "note": "no forecast signal beats chance yet",
                "best_tried": best and {"rule": best[1], "threshold": best[2], "precision": f"{best[3]}/{best[4]}"}}
    f05, name, t, good, n_tag, prec = best
    return {"rule": name, "threshold": t, **base, "recall": f"{good}/{sum(gusty)}",
            "precision": f"{good}/{n_tag}", "lift": round(prec / rate, 2), "f05": round(f05, 2)}


def session_check(per_point: dict, start: datetime, end: datetime) -> list[dict]:
    """What the station measured during each kite session the user logged in sessions.yaml."""
    path = Path(__file__).parent / "sessions.yaml"
    if not path.exists():
        return []
    import yaml
    out = []
    for s in yaml.safe_load(path.read_text(encoding="utf-8")) or []:
        day = str(s["date"])
        if not (f"{start:%Y-%m-%d}" <= day <= f"{end:%Y-%m-%d}") or s.get("point") not in per_point:
            continue
        obs, gobs, pred = per_point[s["point"]]
        h0, h1 = int(s["from"][:2]), int(s["to"][:2]) - (s["to"][3:] == "00")
        keys = [f"{day}T{h:02d}" for h in range(h0, h1 + 1)]
        m = [obs[k] for k in keys if k in obs]
        g = [gobs[k] for k in keys if k in gobs]
        p = [pred[k]["ratio"] for k in keys if pred.get(k, {}).get("ratio") is not None]
        r = [pred[k]["rain"] for k in keys if pred.get(k, {}).get("rain") is not None]
        if m:
            out.append({"date": day, "point": s["point"], "mean_kn": round(statistics.fmean(m), 1),
                        "max_gust_kn": round(max(g), 1) if g else None,
                        "factor": round(statistics.fmean(gg / mm for gg, mm in zip(g, m)), 2) if g else None,
                        "pred_ratio": round(statistics.fmean(p), 2) if p else None,
                        "pred_rain_mm": round(statistics.fmean(r), 2) if r else None,
                        "feel": s.get("feel", "")})
    return out


def summary(calib: dict) -> str:
    lines = [f"📊 דוח דיוק (מול תחנות IMS, {calib['period'][0]} עד {calib['period'][1]})"]
    for m, r in sorted(calib["models"].items(), key=lambda kv: kv[1]["mae_windy"]):
        lines.append(f"{m}: טעות בימי רוח {r['mae_windy']:.1f} קשר · זיהה שעות 17+: {r['kite_hits']}"
                     f" · התראות נכונות: {r['kite_alarms_ok']} · משקל {r['w']}")
    kb = calib.get("kite_boost", {})
    if kb.get("recall"):
        lines.append(f"🪁 תוספת קייט: +{kb['kn']} קשר · תופס {kb['recall']} שעות 17+ · "
                     f"התראות שהתממשו (15+): {kb['precision']}")
    g = calib.get("gust", {})
    if g.get("rule"):
        lines.append(f"💨 גסטי: {g['rule']} ≥ {g['threshold']} · תופס {g['recall']} שעות גסטיות · "
                     f"מתוך התיוגים נכונים {g['precision']} (פי {g['lift']} מניחוש)")
    lines.append("תחנות: " + ", ".join(f"{s['station']} ({s['km']} ק\"מ)" for s in calib["stations"]))
    return "\n".join(lines)


def latest_reading(token: str, sid: int, ch: int, now: datetime) -> float | None:
    """Mean wind (kn) of the last 30 minutes at a station, or None."""
    q = urllib.parse.urlencode({"from": f"{now:%Y/%m/%d}", "to": f"{now:%Y/%m/%d}"})
    data = _json(f"{IMS}/stations/{sid}/data/{ch}?{q}", {"Authorization": f"ApiToken {token}"})
    vals = []
    for rec in (data.get("data", []) if isinstance(data, dict) else [])[-3:]:
        for c in rec.get("channels", []):
            if c.get("valid", True) and c.get("value") is not None:
                vals.append(c["value"] * MS_TO_KN)
    return statistics.fmean(vals) if vals else None


# ---------- backtest: current kite logic vs proposed (10/12/2026 false alarm) ----------

def _runs(hours: list[str], ok) -> int:
    """Longest run of consecutive hours where ok(hour) holds."""
    best = cur = 0
    prev = None
    for k in hours:
        h = int(k[11:13])
        if not ok(k):
            cur = 0
        else:
            cur = cur + 1 if prev == h - 1 else 1
        prev = h
        best = max(best, cur)
    return best


def _tune_boost(pairs, level: float = KITE_KN, max_boost: float = 6.0) -> float:
    """Same F2 rule as kite_boost, on (forecast, observed) pairs."""
    windy = [(c, o) for c, o in pairs if o >= level]
    if len(windy) < 10:
        return 0.0

    def f2(b):
        rec = sum(c + b >= level for c, _ in windy) / len(windy)
        al = [o for c, o in pairs if c + b >= level]
        prec = sum(o >= level - 2 for o in al) / len(al) if al else 1.0
        return 5 * prec * rec / (4 * prec + rec) if prec + rec else 0.0
    return max((b10 / 10 for b10 in range(0, int(max_boost * 10) + 1, 5)), key=lambda b: (round(f2(b), 3), -b))


def backtest(cons: dict[str, dict[str, float]], obs: dict[str, dict[str, float]], boost: float,
             h0: int, h1: int, min_hours: int = 2, floor: float = 15, good: float = KITE_KN) -> dict:
    """Day-level replay of the kite decision, the way the user sees it.

    cons[point][hour] = corrected consensus (no boost); obs[point][hour] = station mean (kn),
    only for points with a station. Truth for a day = the best station: 'kite day' if 17+ held
    `min_hours` in a row, 'kiteable' if 15+ did. Each scheme gives a day ✅ (17+ for min_hours),
    🤏 (alert floor only) or nothing.
    """
    st_pts = [p for p in cons if p in obs]
    days = sorted({k[:10] for p in st_pts for k in obs[p]})
    hrs = lambda d: [f"{d}T{h:02d}" for h in range(h0, h1 + 1)]

    def omax(k):
        v = [obs[p][k] for p in st_pts if k in obs[p]]
        return max(v) if v else None

    # proposed boost: tuned on the decision actually made = max over station points vs max station
    pairs = []
    for d in days:
        for k in hrs(d):
            o = omax(k)
            f = [cons[p][k] for p in st_pts if k in cons[p]]
            if o is not None and f:
                pairs.append((max(f), o))
    b_new = _tune_boost(pairs)

    def pmax(k, pts, b):
        v = [cons[p][k] + b for p in pts if k in cons[p]]
        return max(v) if v else -1

    schemes = {
        "current": lambda k: (pmax(k, list(cons), boost), pmax(k, list(cons), boost)),
        # proposed: stations-only points can make ✅; points without a station can only add 🤏
        "stations_only": lambda k: (pmax(k, st_pts, b_new), pmax(k, st_pts, b_new)),
        "proposed": lambda k: (pmax(k, st_pts, b_new), max(pmax(k, st_pts, b_new), pmax(k, [p for p in cons if p not in obs], b_new))),
    }
    out = {"boost_current": boost, "boost_proposed": b_new, "days": 0, "kite_days": 0, "kiteable_days": 0}
    res = {n: {"good": 0, "border": 0, "kite_caught": 0, "kite_caught_good": 0, "kite_missed": [],
               "false_good": [], "false_border": []} for n in schemes}
    for d in days:
        ks = [k for k in hrs(d) if omax(k) is not None]
        if len(ks) < 6:
            continue
        out["days"] += 1
        kite = _runs(ks, lambda k: omax(k) >= good) >= min_hours
        kiteable = _runs(ks, lambda k: omax(k) >= floor) >= min_hours
        out["kite_days"] += kite
        out["kiteable_days"] += kiteable
        for n, f in schemes.items():
            r = res[n]
            is_good = _runs(hrs(d), lambda k: f(k)[0] >= good) >= min_hours
            is_alert = is_good or _runs(hrs(d), lambda k: f(k)[1] >= floor) >= min_hours
            r["good"] += is_good
            r["border"] += is_alert and not is_good
            if kite:
                r["kite_caught"] += is_alert
                r["kite_caught_good"] += is_good
                if not is_alert:
                    r["kite_missed"].append(d)
            if is_good and not kiteable:
                r["false_good"].append(d)
            if is_alert and not is_good and not kiteable:
                r["false_border"].append(d)
    out["schemes"] = res
    return out


def backtest_grid(cons, obs, h0: int, h1: int) -> dict:
    """Day-level search: which boost / alert floor / min hours catches every real kite day
    with the fewest false alert days. False = the stations never held 15+ for 2h that day."""
    st_pts = [p for p in cons if p in obs]
    days = sorted({k[:10] for p in st_pts for k in obs[p]})
    hrs = lambda d: [f"{d}T{h:02d}" for h in range(h0, h1 + 1)]

    def omax(k):
        v = [obs[p][k] for p in st_pts if k in obs[p]]
        return max(v) if v else None

    truth, pred = {}, {}
    for d in days:
        ks = [k for k in hrs(d) if omax(k) is not None]
        if len(ks) < 6:
            continue
        truth[d] = (_runs(ks, lambda k: omax(k) >= KITE_KN) >= 2, _runs(ks, lambda k: omax(k) >= 15) >= 2)
        pred[d] = {pts: [max([cons[p][k] for p in pl if k in cons[p]] or [-99]) for k in hrs(d)]
                   for pts, pl in (("all", list(cons)), ("stations", st_pts))}
    combos = []
    for pts in ("all", "stations"):
        for b10 in range(0, 65, 5):
            b = b10 / 10
            for floor in (15, 16, 17):
                for mh in (2, 3):
                    kc = kb = n = fa = 0
                    for d, (kite, kable) in truth.items():
                        best = cur = 0
                        for x in pred[d][pts]:
                            cur = cur + 1 if x + b >= floor else 0
                            best = max(best, cur)
                        alert = best >= mh
                        n += alert
                        kc += alert and kite
                        kb += alert and kable
                        fa += alert and not kable
                    combos.append({"pts": pts, "boost": b, "floor": floor, "min_h": mh, "kite": kc,
                                   "kiteable": kb, "alerts": n, "false": fa})
    nk = sum(t[0] for t in truth.values())
    full = sorted((c for c in combos if c["kite"] == nk), key=lambda c: (c["false"], -c["kiteable"]))
    near = sorted((c for c in combos if c["kite"] == nk - 1), key=lambda c: (c["false"], -c["kiteable"]))
    return {"days": len(truth), "kite_days": nk, "kiteable_days": sum(t[1] for t in truth.values()),
            "kite_dates": [d for d, t in truth.items() if t[0]],
            "kiteable_dates": [d for d, t in truth.items() if t[1] and not t[0]],
            "catch_all": full[:8], "miss_one": near[:4],
            "now": [c for c in combos if c["pts"] == "all" and c["boost"] == 4.0 and c["floor"] == 15 and c["min_h"] == 2]}
