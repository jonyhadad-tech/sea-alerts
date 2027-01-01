"""Sea forecast alerts: multi-model consensus -> activity windows -> phone push + .ics."""
from __future__ import annotations

import json
import math
import os
import statistics
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

ROOT = Path(__file__).parent
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
MARINE_URL = "https://marine-api.open-meteo.com/v1/marine"
THUNDER_CODES = {95, 96, 99}


# ---------- fetching ----------

def _get(url: str, params: dict, tries: int = 4) -> dict:
    """GET JSON with retries: free APIs time out now and then."""
    full = url + "?" + urllib.parse.urlencode(params)
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(full, timeout=60) as r:
                return json.load(r)
        except (OSError, ValueError) as e:  # URLError, timeouts, bad JSON
            if attempt == tries - 1:
                raise
            print(f"[retry {attempt + 1}] {e}")
            time.sleep(10 * (attempt + 1))


def fetch(spot: dict, cfg: dict) -> tuple[dict, dict]:
    common = {"timezone": cfg["timezone"], "past_days": 2, "forecast_days": cfg["horizon_days"] + 1}
    weather = _get(WEATHER_URL, {
        **common, "latitude": spot["lat"], "longitude": spot["lon"],
        "hourly": "wind_speed_10m,wind_gusts_10m,wind_direction_10m,precipitation,weather_code",
        "daily": "sunrise,sunset", "wind_speed_unit": "kn",
        "models": ",".join(cfg["models"]["wind"]),
    })
    marine = _get(MARINE_URL, {
        **common, "latitude": spot["marine_lat"], "longitude": spot["marine_lon"],
        "hourly": "wave_height,swell_wave_height,swell_wave_period",
        "models": ",".join(cfg["models"]["waves"]),
    })
    return weather, marine


# ---------- parsing & consensus ----------

def per_model(block: dict, var: str, models: list[str]) -> dict[str, list]:
    """Return {model: series}; handles both suffixed (multi-model) and plain keys."""
    out = {m: block[f"{var}_{m}"] for m in models if f"{var}_{m}" in block}
    if not out and var in block:
        out = {"single": block[var]}
    return out


def median(values) -> float | None:
    v = [x for x in values if x is not None]
    return statistics.median(v) if v else None


QUANTILE = 0.5
KITE_BOOST = 0.0
GUST_RULE: tuple | None = None   # (feature, threshold) learned vs stations for the "💨 גסטי" tag; None = no tag
CALIB_INFO: dict = {}
CALIB: dict[str, dict] = {}   # model -> {"a", "b", "w"} learned from live stations


def correct(model: str, v: float | None) -> float | None:
    c = CALIB.get(model)
    return v if v is None or not c else max(0.0, c["a"] * v + c["b"])


def weight(model: str) -> float:
    return CALIB.get(model, {}).get("w", 1.0)


def consensus(values) -> float | None:
    """Weighted quantile across models. `values` is {model: v} or a plain list (equal weights)."""
    items = values.items() if isinstance(values, dict) else ((None, v) for v in values)
    pairs = sorted((v, weight(m) if m else 1.0) for m, v in items if v is not None)
    if not pairs:
        return None
    total, acc = sum(w for _, w in pairs), 0.0
    for v, w in pairs:
        acc += w
        if acc >= QUANTILE * total - 1e-9:
            return v
    return pairs[-1][0]


def circular_mean(degs) -> float | None:
    v = [math.radians(d) for d in degs if d is not None]
    if not v:
        return None
    s, c = sum(map(math.sin, v)), sum(map(math.cos, v))
    return math.degrees(math.atan2(s, c)) % 360


def daylight_table(daily: dict) -> dict[str, tuple[datetime, datetime]]:
    rise_key = next(k for k in daily if k.startswith("sunrise"))
    set_key = next(k for k in daily if k.startswith("sunset"))
    return {
        t: (datetime.fromisoformat(r), datetime.fromisoformat(s))
        for t, r, s in zip(daily["time"], daily[rise_key], daily[set_key])
        if r and s
    }


@dataclass
class Hour:
    t: datetime
    wind: dict[str, float | None]          # per model
    gust: float | None
    direction: float | None
    rain: float | None
    thunder_models: int
    wave: float | None
    swell: float | None
    swell_period: float | None
    gust_factor: float | None = None        # models' gust / mean wind (raw), for the gusty tag
    wind_med: float | None = field(init=False)
    point: str = ""

    def __post_init__(self):
        self.wind_med = consensus(self.wind)


def build_hours(weather: dict, marine: dict, cfg: dict) -> list[Hour]:
    wm, sm = cfg["models"]["wind"], cfg["models"]["waves"]
    wh, mh = weather["hourly"], marine["hourly"]
    wind = per_model(wh, "wind_speed_10m", wm)
    gust = per_model(wh, "wind_gusts_10m", wm)
    wdir = per_model(wh, "wind_direction_10m", wm)
    rain = per_model(wh, "precipitation", wm)
    code = per_model(wh, "weather_code", wm)
    wave = per_model(mh, "wave_height", sm)
    swell = per_model(mh, "swell_wave_height", sm)
    period = per_model(mh, "swell_wave_period", sm)
    marine_idx = {t: i for i, t in enumerate(mh["time"])}

    def col(series: dict, i):
        return [s[i] for s in series.values()]

    hours = []
    for i, ts in enumerate(wh["time"]):
        j = marine_idx.get(ts)
        mcol = (lambda s: col(s, j)) if j is not None else (lambda s: [])
        hours.append(Hour(
            t=datetime.fromisoformat(ts),
            wind={m: correct(m, s[i]) for m, s in wind.items()},
            gust=consensus({m: correct(m, s[i]) for m, s in gust.items()}),
            direction=circular_mean(col(wdir, i)),
            rain=median(col(rain, i)),
            thunder_models=sum(1 for c in col(code, i) if c in THUNDER_CODES),
            wave=median(mcol(wave)),
            swell=median(mcol(swell)),
            swell_period=median(mcol(period)),
            gust_factor=gust_ratio({m: s[i] for m, s in wind.items()}, {m: s[i] for m, s in gust.items()}),
        ))
    return hours


def gust_ratio(wind: dict, gust: dict, min_kn: float = 5.0) -> float | None:
    """Median over models of gust / mean wind. Same definition as calibrate.gust_factor."""
    f = [gust[m] / w for m, w in wind.items() if w and w >= min_kn and gust.get(m)]
    return statistics.median(f) if f else None


# ---------- classification ----------

def is_offshore(direction: float | None, shore_facing: float) -> bool:
    """Wind blowing FROM land toward sea: from the direction opposite the shore, ±60°."""
    if direction is None:
        return False
    land_side = (shore_facing + 180) % 360
    diff = abs((direction - land_side + 180) % 360 - 180)
    return diff <= 60


def in_hours(t: datetime, rule, sun: dict) -> bool:
    day = sun.get(t.date().isoformat())
    if not day:
        return False
    rise, sset = day
    if rule == "daylight":
        return rise <= t < sset
    return rise - timedelta(hours=rule["before_sunrise_h"]) <= t <= sset + timedelta(hours=rule["after_sunset_h"])


def wind_ok(v: float | None, a: dict) -> bool:
    if v is None:
        return False
    if a.get("wind_min_kn") is not None and v < a["wind_min_kn"]:
        return False
    if a.get("wind_max_kn") is not None and v > a["wind_max_kn"]:
        return False
    return True


def visibility_ok(hours: list[Hour], idx: int, vis: dict) -> bool:
    prev = hours[max(0, idx - vis["prev_hours"]):idx]
    waves = [h.wave for h in prev if h.wave is not None]
    rain = sum(h.rain or 0 for h in prev)
    return (not waves or max(waves) <= vis["prev_wave_max_m"]) and rain <= vis["prev_rain_total_mm"]


def score_hour(hours, idx, a, spot, cfg) -> float | None:
    """Return agreement share (0-1) if the hour qualifies, else None."""
    h = hours[idx]
    if a.get("block_thunder") and h.thunder_models >= 2:
        return None
    if h.rain is not None and h.rain > a["max_rain_mm_h"]:
        return None
    offshore = is_offshore(h.direction, spot["shore_facing_deg"])
    if a.get("forbid_offshore") and offshore:
        return None
    if a.get("require_offshore") and not offshore:
        return None
    if "wave_max_m" in a and (h.wave is None or h.wave > a["wave_max_m"]):
        return None
    if "visibility" in a and not visibility_ok(hours, idx, a["visibility"]):
        return None
    boost = a.get("boost", 0.0)
    if h.wind_med is None or not wind_ok(h.wind_med + boost, a):
        return None
    votes = [(wind_ok(v + boost, a), weight(m)) for m, v in h.wind.items() if v is not None]
    total = sum(w for _, w in votes)
    share = sum(w for ok, w in votes if ok) / total if total else 0
    if h.thunder_models == 1:          # one model sees a storm -> lower confidence
        share = min(share, cfg["confidence"]["good"] - 0.01)
    return share if share >= cfg["confidence"]["maybe"] else None


@dataclass
class Window:
    activity: str
    label: str
    start: datetime
    end: datetime
    hours: list[Hour]
    confidence: float
    spot: str = ""
    extreme_kn: float | None = None
    offshore: bool = False
    early: bool = False
    good_kn: float | None = None    # below this (but above the alert floor) the day is "borderline"
    boost: float = 0.0              # learned kite correction (kn) added to the consensus
    gusty: bool = False             # models expect a gusty, uneven day (threshold learned vs stations)

    def winds(self) -> list[float]:
        return [h.wind_med + self.boost for h in self.hours if h.wind_med is not None]

    @property
    def borderline(self) -> bool:
        winds = self.winds()
        return bool(self.good_kn and winds and statistics.median(winds) < self.good_kn)

    def tag(self) -> str:
        if self.borderline:
            return "🤏 גבולי"
        return "✅" if self.status == "good" else "🤔 אולי"

    @property
    def status(self) -> str:
        return "good" if self.confidence >= CONF_GOOD else "maybe"

    @property
    def key(self) -> str:
        return f"{self.activity}:{self.spot}:{self.start:%Y%m%dT%H}"

    def summary(self) -> str:
        winds = self.winds()
        waves = [h.wave for h in self.hours if h.wave is not None]
        parts = [f"{rng(winds, 0)} קשר"]
        if waves:
            parts.append(f"גל {rng(waves, 1)} מ'")
        conf = "גבולי" if self.borderline else ("ביטחון גבוה" if self.status == "good" else "אולי")
        flags = ""
        if self.extreme_kn and max(winds) >= self.extreme_kn:
            flags += " · ⚠️ קיצוני"
        if self.gusty:
            flags += " · 💨 גסטי"
        if self.offshore:
            flags += " · offshore"
        if self.early:
            flags += " · מוקדם"
        return f"{self.label} · {self.spot} · {' · '.join(parts)} · {conf}{flags}"


CONF_GOOD = 0.7


def rng(vals, digits) -> str:
    lo, hi = round(min(vals), digits), round(max(vals), digits)
    return f"{lo:.{digits}f}" if lo == hi else f"{lo:.{digits}f}–{hi:.{digits}f}"


def gust_feature(h: Hour, name: str) -> float | None:
    return {"ratio": h.gust_factor, "rain": h.rain}.get(name)


def is_gusty(hs: list[Hour], a: dict) -> bool:
    """Tag when at least a third of the window's hours meet the learned hourly rule."""
    if not (a.get("gust_tag") and GUST_RULE):
        return False
    name, t = GUST_RULE
    return sum((gust_feature(h, name) or 0) >= t for h in hs) * 3 >= len(hs)


def find_windows(hours, act_id, a, spot, cfg, sun, now) -> list[Window]:
    horizon = now + timedelta(days=cfg["horizon_days"])
    windows, run = [], []

    def core(seg):
        """If the run holds a proper (good_kn+) stretch long enough, keep just that best part."""
        g = a.get("good_kn")
        if not g:
            return seg
        best, cur = [], []
        for item in seg:
            cur = cur + [item] if (hours[item[0]].wind_med or 0) + a.get("boost", 0.0) >= g else []
            if len(cur) > len(best):
                best = cur
        return best if len(best) >= a["min_hours"] else seg

    def close():
        if len(run) >= a["min_hours"]:
            seg = core(list(run))
            hs = [hours[i] for i, _ in seg]
            windows.append(Window(act_id, a["label"], hs[0].t, hs[-1].t + timedelta(hours=1), hs,
                                  sum(sc for _, sc in seg) / len(seg), spot["name"], a.get("extreme_kn"),
                                  ("forbid_offshore" in a or "require_offshore" in a) and any(is_offshore(h.direction, spot["shore_facing_deg"]) for h in hs),
                                  hs[0].t > now + timedelta(days=cfg.get("confident_days", cfg["horizon_days"])),
                                  a.get("good_kn"), a.get("boost", 0.0), is_gusty(hs, a)))
        run.clear()

    for i, h in enumerate(hours):
        ok = now <= h.t + timedelta(hours=1) and h.t <= horizon and in_hours(h.t, a["hours"], sun)
        s = score_hour(hours, i, a, spot, cfg) if ok else None
        if s is None:
            close()
        else:
            run.append((i, s))
    close()
    return windows


# ---------- outputs ----------

def dir_name(d: float | None) -> str:
    if d is None:
        return "?"
    names = ["צ", "צ\"מז", "מז", "ד\"מז", "ד", "ד\"מע", "מע", "צ\"מע"]
    return names[int((d + 22.5) % 360 // 45)]


def details(w: Window) -> str:
    lines = []
    for h in w.hours:
        wave = f" · גל {h.wave:.1f}" if h.wave is not None else ""
        gust = f" (משבים {h.gust:.0f})" if h.gust is not None else ""
        where = f" · {h.point}" if h.point else ""
        lines.append(f"{h.t:%H:%M} {h.wind_med + w.boost:.0f}{gust} קשר {dir_name(h.direction)}{wave}{where}")
    return "\n".join(lines)


def write_ics(windows: list[Window], path: Path):
    def esc(s):
        return s.replace("\\", "\\\\").replace(",", "\\,").replace(";", "\\;").replace("\n", "\\n")

    stamp = datetime.now(ZoneInfo('UTC')).strftime("%Y%m%dT%H%M%SZ")
    out = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//sea-alerts//HE", "X-WR-CALNAME:תחזיות ים",
           "X-WR-TIMEZONE:Asia/Jerusalem", "REFRESH-INTERVAL;VALUE=DURATION:PT1H"]
    for w in windows:
        out += ["BEGIN:VEVENT", f"UID:{w.key}@sea-alerts", f"DTSTAMP:{stamp}",
                f"DTSTART;TZID=Asia/Jerusalem:{w.start:%Y%m%dT%H%M%S}",
                f"DTEND;TZID=Asia/Jerusalem:{w.end:%Y%m%dT%H%M%S}",
                f"SUMMARY:{esc(w.summary())}", f"LOCATION:{esc(w.spot)}",
                f"DESCRIPTION:{esc(details(w))}", "END:VEVENT"]
    out.append("END:VCALENDAR")
    path.write_text("\r\n".join(out) + "\r\n", encoding="utf-8")


DAY_SHORT = ["ב'", "ג'", "ד'", "ה'", "ו'", "ש'", "א'"]   # Monday first, as datetime.weekday()


def digest_line(w: Window, is_new: bool) -> str:
    """One compact line per day: best window, ranges only."""
    winds = w.winds()
    waves = [h.wave for h in w.hours if h.wave is not None]
    dirs = [h.direction for h in w.hours if h.direction is not None]
    parts = [f"{DAY_SHORT[w.start.weekday()]} {w.start:%d/%m}", f"{w.start:%H:%M}–{w.end:%H:%M}",
             f"{rng(winds, 0)} קשר {dir_name(circular_mean(dirs))}"]
    if waves:
        parts.append(f"גל {rng(waves, 1)} מ'")
    if w.activity == "kite" and len(SPOT_NAMES) > 1:
        parts.append(w.spot)
    tags = [w.tag()]
    if w.extreme_kn and max(winds) >= w.extreme_kn:
        tags.append("⚠️ קיצוני")
    if w.gusty:
        tags.append("💨 גסטי")
    if w.offshore:
        tags.append("offshore")
    if w.early:
        tags.append("מוקדם")
    return f"{'🆕 ' if is_new else '• '}{' · '.join(parts)} · {' '.join(tags)}"


def best_per_day(windows: list[Window]) -> list[Window]:
    """Keep one window per activity per day: confident first, then longest."""
    best: dict[tuple, Window] = {}
    for w in windows:
        k = (w.activity, w.start.date())
        rank = (not w.borderline, w.status == "good", len(w.hours), w.confidence)
        cur = best.get(k)
        if cur is None or rank > (not cur.borderline, cur.status == "good", len(cur.hours), cur.confidence):
            best[k] = w
    return sorted(best.values(), key=lambda w: w.start)


def digest(windows: list[Window], state: dict, activities: dict, now: datetime, morning: bool) -> str | None:
    """Grouped by sport, one line per day, next 7 days.

    Sent every morning in full; during the day only when a day was added, upgraded or dropped.
    """
    days = best_per_day(windows)
    current = {f"{w.activity}:{w.start:%Y-%m-%d}": w.tag() for w in days}
    prev = state.get("days", {})
    new = {k for k, tg in current.items() if prev.get(k) != tg}
    gone = [k for k, tg in prev.items() if k not in current and k.split(":")[1] >= f"{now:%Y-%m-%d}"]
    state["days"] = current
    if not morning and not new and not gone:
        return None
    head = f"☀️ תחזית 7 ימים · {DAY_SHORT[now.weekday()]} {now:%d/%m}" if morning else "🔔 עדכון תחזית"
    blocks = [head]
    for act_id, a in activities.items():
        mine = [w for w in days if w.activity == act_id]
        mark = (lambda w: not morning and f"{w.activity}:{w.start:%Y-%m-%d}" in new)
        lines = [digest_line(w, mark(w)) for w in mine] or ["אין ימים מתאימים ב-7 הימים הקרובים"]
        blocks.append(a["label"] + "\n" + "\n".join(lines))
    for k in gone:
        act, d = k.split(":")
        dt = datetime.fromisoformat(d)
        blocks.append(f"❌ ירד מהתחזית: {activities[act]['label']} {DAY_SHORT[dt.weekday()]} {dt:%d/%m}")
    return "\n\n".join(blocks)


def notify(text: str):
    """Push to phone via ntfy.sh (free, no account). Topic is kept in the NTFY_TOPIC secret."""
    topic = os.environ.get("NTFY_TOPIC")
    if not topic:
        print("[notify disabled]\n" + text + "\n")
        return
    req = urllib.request.Request(f"https://ntfy.sh/{topic}", data=text.encode("utf-8"),
                                 headers={"Tags": "ocean"}, method="POST")
    urllib.request.urlopen(req, timeout=30)


# ---------- main ----------

def load_calibration(cfg: dict, out_dir: Path, now: datetime):
    """Refresh calibration once a day when an IMS token exists; never break the forecast run."""
    global CALIB, QUANTILE
    path = out_dir / "calibration.json"
    token = os.environ.get("IMS_TOKEN")
    calib = json.loads(path.read_text()) if path.exists() else None
    stale = (not calib or calib.get("method") != "windy-bias-v11"
             or datetime.fromisoformat(calib["updated"]) < now - timedelta(hours=20))
    if token and "calibration" in cfg and stale:
        try:
            import calibrate
            first_time = calib is None
            calib = calibrate.calibrate(cfg, token, path, today=now)
            print(calibrate.summary(calib))
            if calib["models"] and cfg.get("notifications", {}).get("accuracy_report", True) and (
                    first_time or now.weekday() == 6):  # first result, then Sundays
                notify(calibrate.summary(calib))
        except Exception as e:  # noqa: BLE001
            print(f"[calibration skipped] {e}")
    global KITE_BOOST, CALIB_INFO, GUST_RULE
    CALIB_INFO = calib or {}
    g = CALIB_INFO.get("gust", {})
    GUST_RULE = (g["rule"], g["threshold"]) if g.get("rule") else None
    CALIB = CALIB_INFO.get("models", {})
    KITE_BOOST = float(CALIB_INFO.get("kite_boost", {}).get("kn", 0.0))
    QUANTILE = cfg.get("calibrated_quantile", 0.5) if CALIB else cfg.get("consensus_quantile", 0.5)


def spot_hours(spot: dict, cfg: dict, fetcher) -> tuple[list[Hour], dict]:
    """For multi-point spots, keep the windiest point each hour (any good spot = a wind day)."""
    points = spot.get("points") or [spot]
    best, sun = None, None
    for p in points:
        try:
            weather, marine = fetcher({**spot, **p}, cfg)
        except Exception as e:  # noqa: BLE001  one bad point must not kill the run
            if len(points) == 1:
                raise
            print(f"[point skipped] {p.get('name')}: {e}")
            continue
        hours = build_hours(weather, marine, cfg)
        sun = sun or daylight_table(weather["daily"])
        for h in hours:
            h.point = p.get("name", "") if "points" in spot else ""
        if best is None:
            best = hours
        else:
            best = [b if (b.wind_med or -1) >= (h.wind_med or -1) else h for b, h in zip(best, hours)]
    return best, sun


def wind_holds(hours: list[Hour], now: datetime, sun: dict, need_h: float, travel_h: float,
               boost: float, measured: float) -> datetime | None:
    """Until when the forecast keeps today's wind going (None if not long enough to be worth the trip).

    The forecast runs low on windy days, so we judge the *trend*, not the level: wind "holds" while the
    boosted forecast stays within 3 kn of what it shows for now (or above 15 kn). The session needs
    travel_h to get there plus need_h on the water, all before sunset.
    """
    rise, sset = sun.get(now.date().isoformat(), (None, None))
    if not sset:
        return None
    upcoming = [h for h in hours if h.wind_med is not None and now - timedelta(hours=1) < h.t < sset]
    if not upcoming:
        return None
    base = upcoming[0].wind_med + boost
    end = None
    for h in upcoming:
        v = h.wind_med + boost
        if v >= min(15.0, base - 3) or v >= 15:
            end = h.t + timedelta(hours=1)
        else:
            break
    end = min(end, sset) if end else None
    if end and end - (now + timedelta(hours=travel_h)) >= timedelta(hours=need_h):
        return end
    return None


def track_live_health(state: dict, ok: bool, limit: int):
    """One push when every station reading has failed `limit` checks in a row (about a day); silent otherwise."""
    if ok:
        state.pop("live_fails", None)
        return
    state["live_fails"] = state.get("live_fails", 0) + 1
    print(f"::warning::no station reading, {state['live_fails']} checks in a row")
    if state["live_fails"] == limit:
        notify("⚠️ תקלה במערכת: אין מדידות רוח מהתחנות כבר כיממה, ולכן \"🔴 רוח עכשיו\" לא עובד. התחזית ממשיכה כרגיל.")


def live_check(windows: list[Window], state: dict, now: datetime, sun: dict | None,
               hours: list[Hour] | None = None, live_cfg: dict | None = None) -> str | None:
    """Alert once per day when a station measures kite wind now AND it should last long enough to go."""
    live_cfg = live_cfg or {}
    token = os.environ.get("IMS_TOKEN")
    stations = CALIB_INFO.get("stations", [])
    if not token or not stations or not sun or not in_hours(now, "daylight", sun):
        return None
    if state.get("live", "").startswith(f"{now:%Y-%m-%d}"):
        return None
    import calibrate
    best, read_ok = None, False
    for st in stations:
        if "ch" not in st:
            continue
        try:
            v = calibrate.latest_reading(token, st["id"], st["ch"], now)
        except Exception as e:  # noqa: BLE001
            print(f"[live skipped] {st['station']}: {e}")
            continue
        print(f"[live] {st['station']}: {'no recent data' if v is None else f'{v:.1f} kn'}")
        read_ok = read_ok or v is not None
        if v is not None and (best is None or v > best[0]):
            best = (v, st["station"])
    track_live_health(state, read_ok, live_cfg.get("fail_alert_after", 4))
    if not best or best[0] < live_cfg.get("min_kn", 15):
        return None
    until = wind_holds(hours or [], now, sun, live_cfg.get("session_hours", 2),
                       live_cfg.get("travel_hours", 0.5), KITE_BOOST, best[0])
    if not until:
        print(f"[live] {best[0]:.0f} kn now, but not expected to last a session")
        return None
    state["live"] = f"{now:%Y-%m-%d}"
    return f"🔴 רוח עכשיו: {best[0]:.0f} קשר ({best[1]})\nצפוי להחזיק עד בערך {until:%H:%M}, יש זמן להגיע ולגלוש"


SPOT_NAMES: list[str] = []
LAST_SUN: dict = {}
KITE_HOURS: list = []


def run(cfg: dict, fetcher=fetch, now: datetime | None = None, out_dir: Path = ROOT) -> list[Window]:
    global CONF_GOOD, SPOT_NAMES
    SPOT_NAMES = [sp["name"] for sp in cfg["spots"].values() if "kite" in sp.get("activities", [])]
    CONF_GOOD = cfg["confidence"]["good"]
    now = now or datetime.now(ZoneInfo(cfg["timezone"])).replace(tzinfo=None)
    load_calibration(cfg, out_dir, now)
    state_path = out_dir / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if "days" not in state and "morning" not in state:   # older flat format
        state = {}
    all_windows = []
    for spot_id, spot in cfg["spots"].items():
        hours, sun = spot_hours(spot, cfg, fetcher)
        LAST_SUN.update(sun)
        if "kite" in spot.get("activities", []) and "points" in spot:
            KITE_HOURS[:] = hours
        for act_id, a in cfg["activities"].items():
            if "activities" in spot and act_id not in spot["activities"]:
                continue
            a = {**a, **spot.get("overrides", {}).get(act_id, {})}
            if act_id == "kite":
                a["boost"] = KITE_BOOST
            all_windows += find_windows(hours, act_id, a, spot, cfg, sun, now)
    write_ics(all_windows, out_dir / "calendar.ics")
    n = cfg.get("notifications", {})
    every = n.get("digest_every_days", 1)
    last = state.get("morning")
    due = not last or (now.date() - datetime.fromisoformat(last).date()).days >= every
    morning = now.hour >= cfg.get("morning_hour", 6) and due
    if morning:
        state["morning"] = f"{now:%Y-%m-%d}"
    msg = digest(all_windows, state, cfg["activities"], now, morning)
    if msg and (morning or n.get("intraday_updates", True)):
        notify(msg)
    if n.get("live_alerts", True):
        live = live_check(all_windows, state, now, LAST_SUN, KITE_HOURS, n.get("live", {}))
        if live:
            notify(live)
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=1))
    return all_windows


if __name__ == "__main__":
    run(yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")))
