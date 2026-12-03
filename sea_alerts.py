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
        ))
    return hours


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
    if not wind_ok(h.wind_med, a):
        return None
    votes = [(wind_ok(v, a), weight(m)) for m, v in h.wind.items() if v is not None]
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

    @property
    def borderline(self) -> bool:
        winds = [h.wind_med for h in self.hours if h.wind_med is not None]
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
        winds = [h.wind_med for h in self.hours if h.wind_med is not None]
        waves = [h.wave for h in self.hours if h.wave is not None]
        parts = [f"{rng(winds, 0)} קשר"]
        if waves:
            parts.append(f"גל {rng(waves, 1)} מ'")
        conf = "גבולי" if self.borderline else ("ביטחון גבוה" if self.status == "good" else "אולי")
        flags = ""
        if self.extreme_kn and max(winds) >= self.extreme_kn:
            flags += " · ⚠️ קיצוני"
        if self.offshore:
            flags += " · offshore"
        if self.early:
            flags += " · מוקדם"
        return f"{self.label} · {self.spot} · {' · '.join(parts)} · {conf}{flags}"


CONF_GOOD = 0.7


def rng(vals, digits) -> str:
    lo, hi = round(min(vals), digits), round(max(vals), digits)
    return f"{lo:.{digits}f}" if lo == hi else f"{lo:.{digits}f}–{hi:.{digits}f}"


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
            cur = cur + [item] if (hours[item[0]].wind_med or 0) >= g else []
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
                                  a.get("good_kn")))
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
        lines.append(f"{h.t:%H:%M} {h.wind_med:.0f}{gust} קשר {dir_name(h.direction)}{wave}{where}")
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
    winds = [h.wind_med for h in w.hours if h.wind_med is not None]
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
    stale = (not calib or calib.get("method") != "windy-bias-v3"
             or datetime.fromisoformat(calib["updated"]) < now - timedelta(hours=20))
    if token and "calibration" in cfg and stale:
        try:
            import calibrate
            first_time = calib is None
            calib = calibrate.calibrate(cfg, token, path, today=now)
            print(calibrate.summary(calib))
            if calib["models"] and (first_time or now.weekday() == 6):  # first result, then Sundays
                notify(calibrate.summary(calib))
        except Exception as e:  # noqa: BLE001
            print(f"[calibration skipped] {e}")
    CALIB = (calib or {}).get("models", {})
    QUANTILE = cfg.get("calibrated_quantile", 0.5) if CALIB else cfg.get("consensus_quantile", 0.5)


def spot_hours(spot: dict, cfg: dict, fetcher) -> tuple[list[Hour], dict]:
    """For multi-point spots, keep the windiest point each hour (any good spot = a wind day)."""
    points = spot.get("points") or [spot]
    best, sun = None, None
    for p in points:
        weather, marine = fetcher({**spot, **p}, cfg)
        hours = build_hours(weather, marine, cfg)
        sun = sun or daylight_table(weather["daily"])
        for h in hours:
            h.point = p.get("name", "") if "points" in spot else ""
        if best is None:
            best = hours
        else:
            best = [b if (b.wind_med or -1) >= (h.wind_med or -1) else h for b, h in zip(best, hours)]
    return best, sun


SPOT_NAMES: list[str] = []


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
        for act_id, a in cfg["activities"].items():
            if "activities" in spot and act_id not in spot["activities"]:
                continue
            a = {**a, **spot.get("overrides", {}).get(act_id, {})}
            all_windows += find_windows(hours, act_id, a, spot, cfg, sun, now)
    write_ics(all_windows, out_dir / "calendar.ics")
    morning_hour = cfg.get("morning_hour", 6)
    morning = now.hour >= morning_hour and state.get("morning") != f"{now:%Y-%m-%d}"
    if morning:
        state["morning"] = f"{now:%Y-%m-%d}"
    msg = digest(all_windows, state, cfg["activities"], now, morning)
    if msg:
        notify(msg)
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=1))
    return all_windows


if __name__ == "__main__":
    run(yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")))
