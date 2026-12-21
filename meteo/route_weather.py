"""Weather reading along a GPS track.

For each point sampled along the route, fetch the hourly weather from Open-Meteo and
interpolate it at the time the traveller is there:
- trip in the next 15 days or the last ~2 months -> forecast API (best models for the
  area, e.g. Météo-France AROME/ARPEGE over France);
- older trip -> ERA5 reanalysis archive (what the weather actually was).
If the forecast API returns empty values for the trip's hours, the archive is used instead when it covers them.

The wind is projected on the direction of travel to get head/tail/cross wind.

Forecasts also bring, when they exist for the trip:
- air quality and pollen (Open-Meteo Air Quality API, CAMS Europe), about 4 days ahead;
- rain in 15-minute steps for a trip that starts within the next 2 hours (Open-Meteo `minutely_15`: Météo-France
  AROME and DWD ICON-D2 over France, interpolated from hourly values elsewhere).
The hourly values fetched cover the trip and the next day: the same forecast can be read again at the times of another
plan (another departure, a wind-aware pace) without calling the API again (`reread`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .download import make_session
from .fmt import num, pct, percent, signed
from .gps import Track, sample_points, segment_km
from .i18n import month_name, weekday_name, words
from .i18n import t as tr

FORECAST_API = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_API = "https://archive-api.open-meteo.com/v1/archive"
AIR_API = "https://air-quality-api.open-meteo.com/v1/air-quality"
AIR_HOURLY = ["european_aqi", "pm2_5", "pm10", "ozone", "nitrogen_dioxide"]
POLLEN = {"alder_pollen": "Alder", "birch_pollen": "Birch", "grass_pollen": "Grass", "mugwort_pollen": "Mugwort",
          "olive_pollen": "Olive", "ragweed_pollen": "Ragweed"}   # grains/m³
AIR_FORECAST_DAYS = 4        # CAMS Europe forecasts about 4 days ahead: beyond, nothing is shown rather than a guess
AIR_POINTS = 12              # air quality varies slowly along a route: read at a dozen points, interpolated between
MINUTELY_LEAD_H = 2          # a trip starting within this many hours gets rain in 15-minute steps
MINUTELY_STEPS = 48          # 12 hours of 15-minute values
SWEEP_EXTRA_DAYS = 2         # forecast hours fetched beyond the trip: the departure sweep reads the next day too
# The forecast API accepts dates up to 92 days back, but only returns values for about the last 65 days
# (nulls before): stay well inside, and fall back to the archive if values are missing anyway.
FORECAST_PAST_DAYS = 60
FORECAST_FUTURE_DAYS = 15    # and forecasts 16 days ahead (today included)
ARCHIVE_DELAY_DAYS = 6       # ERA5 is published with a ~5-day delay
HOURLY = ["temperature_2m", "apparent_temperature", "precipitation", "precipitation_probability",
          "weather_code", "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m", "cloud_cover",
          # for the danger and comfort scores (route_scores.py); the archive has no probability, visibility or UV
          "is_day", "dew_point_2m", "snowfall", "visibility", "uv_index"]
RAIN_THRESHOLD = 0.2         # mm/h: below this, the hour counts as dry
LIGHT_PROB = 40              # %: from this probability, a route without a rainy hour is not called dry
ICE_RAIN_MM = 0.1            # mm/h of rain or drizzle at 1 °C or below: risk of ice (also used by route_scores)
MAX_GAP_S = 3 * 3600         # interpolate across at most 3 hours without a value
CORE = ["temperature_2m", "precipitation", "wind_speed_10m", "weather_code"]   # needed for every reading

# WMO weather codes -> (English name, icon); the name shown comes from the catalogs: condition(code)
WEATHER_CODES = {
    0: ("Clear sky", "☀️"), 1: ("Mainly clear", "🌤️"), 2: ("Partly cloudy", "⛅"), 3: ("Overcast", "☁️"),
    45: ("Fog", "🌫️"), 48: ("Freezing fog", "🌫️"),
    51: ("Light drizzle", "🌦️"), 53: ("Drizzle", "🌦️"), 55: ("Heavy drizzle", "🌧️"),
    56: ("Freezing drizzle", "🌧️"), 57: ("Heavy freezing drizzle", "🌧️"),
    61: ("Light rain", "🌦️"), 63: ("Rain", "🌧️"), 65: ("Heavy rain", "🌧️"),
    66: ("Freezing rain", "🌧️"), 67: ("Heavy freezing rain", "🌧️"),
    71: ("Light snow", "🌨️"), 73: ("Snow", "❄️"), 75: ("Heavy snow", "❄️"), 77: ("Snow grains", "🌨️"),
    80: ("Light showers", "🌦️"), 81: ("Showers", "🌧️"), 82: ("Violent showers", "⛈️"),
    85: ("Snow showers", "🌨️"), 86: ("Heavy snow showers", "❄️"),
    95: ("Thunderstorm", "⛈️"), 96: ("Thunderstorm with hail", "⛈️"), 99: ("Severe thunderstorm with hail", "⛈️"),
}
COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]   # the catalogs have them in each language


@dataclass
class RouteReading:
    track: Track
    points: pd.DataFrame            # one row per sampled point, weather at passage time
    source: str                     # "forecast" or "archive"
    timezone: str
    insights: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    # What was fetched, to read the same forecast at other times (reread)
    samples: pd.DataFrame | None = None
    hourly: list[pd.DataFrame] = field(default_factory=list)
    elevations: list = field(default_factory=list)
    minutely: list[pd.DataFrame] | None = None
    air: tuple[list[pd.DataFrame], np.ndarray] | None = None   # frames at some of the samples, and their rows


# --- Source selection -----------------------------------------------------------------
def choose_source(start: date, end: date, today: date | None = None) -> str:
    today = today or date.today()
    if start >= today - timedelta(days=FORECAST_PAST_DAYS) and end <= today + timedelta(days=FORECAST_FUTURE_DAYS):
        return "forecast"
    if end <= today - timedelta(days=ARCHIVE_DELAY_DAYS):
        return "archive"
    if end > today + timedelta(days=FORECAST_FUTURE_DAYS):
        raise ValueError(tr("rw.err_forecast_range", days=FORECAST_FUTURE_DAYS + 1))
    raise ValueError(tr("rw.err_straddle"))


def api_weight(n_points: int, n_days: int) -> float:
    """Open-Meteo counts (variables / 10) x (days / 14) calls per location."""
    return n_points * max(len(HOURLY) / 10, 1) * max(n_days / 14, 1)


# --- Fetching ----------------------------------------------------------------------------
def get_locations(session, api: str, params: dict) -> list[dict]:
    """One Open-Meteo request; the list of locations it answers (one per coordinate)."""
    try:
        resp = session.get(api, params=params, timeout=60)
    except OSError as exc:   # requests' errors (connection, timeout, retries exhausted) are OSErrors
        raise RuntimeError(tr("rw.err_down")) from exc
    if resp.status_code != 200:
        try:
            reason = resp.json().get("reason", resp.text[:200])
        except ValueError:
            reason = resp.text[:200]
        raise RuntimeError(tr("rw.err_api", status=resp.status_code, reason=reason))
    payload = resp.json()
    return payload if isinstance(payload, list) else [payload]


def _coords(chunk: pd.DataFrame) -> dict:
    return {"latitude": ",".join(f"{v:.5f}" for v in chunk["lat"]),
            "longitude": ",".join(f"{v:.5f}" for v in chunk["lon"])}


def _frame(block: dict, columns) -> pd.DataFrame:
    df = pd.DataFrame({k: block.get(k) for k in columns if k in block})
    df.insert(0, "time", pd.to_datetime(block["time"], unit="s", utc=True))
    return df


def fetch_hourly(points: pd.DataFrame, start: date, end: date, source: str, session=None,
                 batch: int = 50) -> tuple[list[pd.DataFrame], list[float], str]:
    """Hourly weather for each point. Returns (one DataFrame per point, model elevations, timezone)."""
    session = session or make_session()
    api = FORECAST_API if source == "forecast" else ARCHIVE_API
    frames, elevations, tz = [], [], "UTC"
    for i in range(0, len(points), batch):
        params = {**_coords(points.iloc[i:i + batch]), "hourly": ",".join(HOURLY),
                  "start_date": start.isoformat(), "end_date": end.isoformat(),
                  "timezone": "auto", "timeformat": "unixtime", "wind_speed_unit": "kmh"}
        for loc in get_locations(session, api, params):
            frames.append(_frame(loc["hourly"], HOURLY))
            elevations.append(loc.get("elevation"))
            tz = loc.get("timezone", tz)
    return frames, elevations, tz


def subset(n: int, at_most: int) -> np.ndarray:
    """Rows of `at_most` points spread along n (start and end included)."""
    return np.unique(np.linspace(0, n - 1, min(n, at_most)).round().astype(int))


def fetch_air(points: pd.DataFrame, start: date, end: date, session=None) -> tuple[list[pd.DataFrame], np.ndarray]:
    """Hourly air quality and pollen at a dozen of the points. Returns (frames, rows of the points)."""
    session = session or make_session()
    idx = subset(len(points), AIR_POINTS)
    params = {**_coords(points.iloc[idx]), "hourly": ",".join(AIR_HOURLY + list(POLLEN)),
              "start_date": start.isoformat(), "end_date": end.isoformat(), "timezone": "auto",
              "timeformat": "unixtime"}
    return [_frame(loc["hourly"], AIR_HOURLY + list(POLLEN)) for loc in get_locations(session, AIR_API, params)], idx


def fetch_minutely(points: pd.DataFrame, session=None, batch: int = 50) -> list[pd.DataFrame]:
    """Rain in 15-minute steps (mm per 15 minutes) for the next 12 hours at each point."""
    session = session or make_session()
    frames = []
    for i in range(0, len(points), batch):
        params = {**_coords(points.iloc[i:i + batch]), "minutely_15": "precipitation",
                  "forecast_minutely_15": MINUTELY_STEPS, "timezone": "auto", "timeformat": "unixtime"}
        frames += [_frame(loc["minutely_15"], ["precipitation"]) for loc in get_locations(session, FORECAST_API, params)]
    return frames


# --- Interpolation at passage time ---------------------------------------------------------
def epoch_seconds(times) -> np.ndarray:
    """Seconds since 1970 whatever the datetime resolution (pandas 3 may store s, ms, us or ns)."""
    t = pd.to_datetime(pd.Series(times), utc=True)
    return ((t - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)).to_numpy(dtype=float)


def interp_valid(tx: float, x: np.ndarray, y: np.ndarray, max_gap: float = MAX_GAP_S) -> float:
    """Linear interpolation at `tx` between the valid (non-NaN) hours around it.

    NaN when the valid hours around `tx` are more than `max_gap` seconds apart, or when `tx` is more than an hour
    outside them: near the forecast horizon, a variable stops before the others (e.g. the rain probability), and
    repeating its last value would show a forecast that does not exist."""
    ok = ~np.isnan(y)
    x, y = x[ok], y[ok]
    if not len(x):
        return np.nan
    i = int(np.searchsorted(x, tx))
    if i < len(x) and x[i] == tx:
        return float(y[i])
    if i == 0 or i == len(x):   # before the first or after the last valid hour
        j = 0 if i == 0 else len(x) - 1
        return float(y[j]) if abs(x[j] - tx) <= 3600 else np.nan
    if x[i] - x[i - 1] > max_gap:
        return np.nan
    return float(np.interp(tx, x[i - 1:i + 1], y[i - 1:i + 1]))


def interpolate_at(hourly: pd.DataFrame, t: pd.Timestamp) -> dict:
    """Weather at an exact time from hourly values (linear in time, wind as a vector)."""
    x = epoch_seconds(hourly["time"])
    tx = float(epoch_seconds([t])[0])

    def values(col: str) -> np.ndarray:
        return pd.to_numeric(hourly[col], errors="coerce").to_numpy(dtype=float)

    out = {}
    for col in ("temperature_2m", "apparent_temperature", "precipitation", "precipitation_probability",
                "wind_speed_10m", "wind_gusts_10m", "cloud_cover", "is_day", "dew_point_2m", "snowfall",
                "visibility", "uv_index"):
        out[col] = interp_valid(tx, x, values(col)) if col in hourly else np.nan
    if "wind_direction_10m" in hourly and "wind_speed_10m" in hourly:
        ws, wd = values("wind_speed_10m"), np.radians(values("wind_direction_10m"))
        u, v = interp_valid(tx, x, ws * np.sin(wd)), interp_valid(tx, x, ws * np.cos(wd))
        out["wind_direction_10m"] = float((np.degrees(np.arctan2(u, v)) + 360) % 360) if pd.notna(u + v) else np.nan
    out["weather_code"] = None
    if "weather_code" in hourly:
        codes = values("weather_code")
        ok = np.flatnonzero(~np.isnan(codes))
        if len(ok):
            nearest = ok[np.argmin(np.abs(x[ok] - tx))]
            if abs(x[nearest] - tx) <= 3600:
                out["weather_code"] = int(codes[nearest])
    return out


def missing_hours(samples: pd.DataFrame, hourly: list[pd.DataFrame]) -> int:
    """Number of points whose passage time is not framed by complete hourly values (the API returned nulls)."""
    missing = 0
    for h, t in zip(hourly, samples["time"], strict=True):
        dt = np.abs(epoch_seconds(h["time"]) - float(epoch_seconds([t])[0]))
        near = h.loc[dt <= 3600, [c for c in CORE if c in h]]
        if near.empty or len(near.columns) < len(CORE) or near.isna().any().any():
            missing += 1
    return missing


def wind_components(speed, wind_from_deg, bearing_deg):
    """Headwind (> 0) / tailwind (< 0) and crosswind, for a traveller heading `bearing_deg`."""
    angle = np.radians(np.asarray(wind_from_deg) - np.asarray(bearing_deg))
    return np.asarray(speed) * np.cos(angle), np.abs(np.asarray(speed) * np.sin(angle))


def compass(deg: float) -> str:
    """Where the wind comes from: N, NE… (N, NE, E, SE, S, SO, O, NO in French)."""
    return words("rw.compass")[int(((deg % 360) + 22.5) // 45) % 8]


WIND_ARROWS = "↑↗→↘↓↙←↖"   # the way the wind blows, clockwise from north


def wind_arrow(wind_from_deg: float) -> str:
    """Arrow glyph pointing the way the wind blows (opposite of where it comes from), or "" without a direction."""
    if pd.isna(wind_from_deg):
        return ""
    return WIND_ARROWS[int(((wind_from_deg + 180) % 360 + 22.5) // 45) % 8]


def arrow_rows(n: int, count: int = 12) -> list[int]:
    """Row numbers of about `count` evenly spread points out of `n`, always keeping the two ends."""
    if n <= count:
        return list(range(n))
    return sorted({round(i * (n - 1) / (count - 1)) for i in range(count)})


def nearest_row(dist_km, km: float) -> int:
    """Row number of the point whose distance from the start is closest to `km` (the first one on a tie)."""
    d = np.abs(np.asarray(dist_km, dtype=float) - km)
    return int(np.nanargmin(d))


def condition(code) -> str:
    """Name of a WMO weather code in the current language."""
    if code is None or pd.isna(code) or int(code) not in WEATHER_CODES:
        return tr("rw.wmo_unknown")
    return tr(f"rw.wmo_{int(code)}")


def localize(df: pd.DataFrame) -> pd.DataFrame:
    """The words of a reading (weather, wind direction) in the current language: a reading kept in the cache may
    have been made in the other one."""
    return df.assign(condition=[condition(c) for c in df["weather_code"]],
                     wind_from=[compass(d) if pd.notna(d) else "" for d in df["wind_direction_10m"]])


def build_reading_table(samples: pd.DataFrame, hourly: list[pd.DataFrame], elevations: list) -> pd.DataFrame:
    rows = [interpolate_at(h, t) for h, t in zip(hourly, samples["time"], strict=True)]
    df = pd.concat([samples.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    df["model_ele"] = elevations
    df["ele_profile"] = df["ele"].where(df["ele"].notna(), df["model_ele"])
    df["headwind"], df["crosswind"] = wind_components(df["wind_speed_10m"], df["wind_direction_10m"], df["bearing"])
    df["condition"] = [condition(c) for c in df["weather_code"]]
    df["icon"] = [WEATHER_CODES.get(c, ("Unknown", "❔"))[1] if c is not None else "❔" for c in df["weather_code"]]
    df["wind_from"] = [compass(d) if pd.notna(d) else "" for d in df["wind_direction_10m"]]
    # Time spent around each point (half of each neighbouring leg), to turn mm/h into mm encountered
    t = epoch_seconds(df["time"]) / 3600
    edges = np.concatenate([[t[0]], (t[:-1] + t[1:]) / 2, [t[-1]]])
    df["hours_here"] = np.diff(edges)
    return df


def add_minutely(df: pd.DataFrame, minutely: list[pd.DataFrame] | None) -> pd.DataFrame:
    """Rain from the 15-minute values where they frame the passage time (mm per 15 minutes -> mm/h)."""
    df["precip_15min"] = False
    if not minutely:
        return df
    for i, (frame, t) in enumerate(zip(minutely, df["time"], strict=True)):
        x = epoch_seconds(frame["time"])
        v = interp_valid(float(epoch_seconds([t])[0]), x, pd.to_numeric(frame["precipitation"], errors="coerce")
                         .to_numpy(dtype=float), max_gap=1800)
        if pd.notna(v):
            df.loc[i, "precipitation"] = 4 * v
            df.loc[i, "precip_15min"] = True
    return df


def add_air(df: pd.DataFrame, air: tuple[list[pd.DataFrame], np.ndarray] | None) -> pd.DataFrame:
    """Air quality and pollen at passage time: read at some points, interpolated along the route between them."""
    columns = AIR_HOURLY + list(POLLEN)
    if not air:
        for c in columns:
            df[c] = np.nan
        return df
    frames, idx = air
    dist = df["dist_km"].to_numpy(dtype=float)
    for c in columns:
        vals = []
        for frame, i in zip(frames, idx, strict=True):
            t = float(epoch_seconds([df["time"].iloc[i]])[0])
            y = pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=float) if c in frame else np.array([np.nan])
            vals.append(interp_valid(t, epoch_seconds(frame["time"]), y) if c in frame else np.nan)
        vals = np.array(vals, dtype=float)
        ok = ~np.isnan(vals)
        df[c] = np.interp(dist, dist[idx][ok], vals[ok]) if ok.sum() >= 2 else (
            np.full(len(df), vals[ok][0]) if ok.sum() == 1 else np.nan)
    return df


def assemble(samples: pd.DataFrame, hourly: list[pd.DataFrame], elevations: list,
             minutely: list[pd.DataFrame] | None = None, air=None) -> pd.DataFrame:
    """The reading table: hourly weather at passage time, then the 15-minute rain and the air quality if fetched."""
    return add_air(add_minutely(build_reading_table(samples, hourly, elevations), minutely), air)


# --- Summary and insights ------------------------------------------------------------------
def clock_format(local: pd.Series) -> str:
    """strftime format for the times of a trip: the day on multi-day trips, the zone when the clocks change
    during the trip (otherwise 02:30 CEST would be followed by 02:00 CET)."""
    fmt = "%a %H:%M" if local.dt.date.nunique() > 1 else "%H:%M"
    return fmt + " %Z" if len({t.utcoffset() for t in local}) > 1 else fmt


def clock_text(ts, fmt: str) -> str:
    """A time written with a clock_format: the day of the week in the current language (lun. 14:30)."""
    ts = pd.Timestamp(ts)
    fmt = fmt.replace("%a", weekday_name(ts, short=True)).replace("%b", month_name(ts.month, short=True))
    return ts.strftime(fmt.replace("%d", str(ts.day)))


def whole(x) -> str:
    """A whole number for display, without the "-0" that rounding -0.4 gives."""
    return f"{int(round(float(x)))}"


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Index ranges [start, end] of consecutive True values."""
    runs, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if not m and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def summarize(df: pd.DataFrame, tz: str) -> tuple[dict, list[str]]:
    local = df["time"].dt.tz_convert(tz)
    clock = clock_format(local)
    rain = df["precipitation"].fillna(0)
    rainy = (rain >= RAIN_THRESHOLD).to_numpy()
    seg_km = segment_km(df["dist_km"])
    total_km = float(df["dist_km"].iloc[-1]) or 1.0
    head = df["headwind"].to_numpy()
    stats = {
        "temp_min": float(df["temperature_2m"].min()), "temp_max": float(df["temperature_2m"].max()),
        "feels_min": float(df["apparent_temperature"].min()),
        "rain_mm": float((rain * df["hours_here"]).sum()),
        "rain_share": float(seg_km[rainy].sum() / total_km),
        "max_rain_prob": float(df["precipitation_probability"].max()) if df["precipitation_probability"].notna().any() else None,
        "gust_max": float(df["wind_gusts_10m"].max()),
        "headwind_share": float(seg_km[head > 5].sum() / total_km),
        "tailwind_share": float(seg_km[head < -5].sum() / total_km),
        "mean_headwind": float(np.average(head, weights=seg_km)) if seg_km.sum() else 0.0,
    }

    insights = []
    runs = _runs(rainy)
    if not runs:
        # "Dry" only when both the amount and the probability are low: a drizzle or a few flakes under the threshold
        # with a 90% probability is not dry (#78)
        prob = stats["max_rain_prob"]
        if rain.max() >= 0.05 or (prob is not None and prob >= LIGHT_PROB):
            mm = num(RAIN_THRESHOLD, 1)
            insights.append(tr("rw.light_prob", mm=mm, prob=percent(prob)) if prob is not None
                            else tr("rw.light", mm=mm))
        else:
            insights.append(tr("rw.dry_prob", prob=percent(prob)) if prob is not None else tr("rw.dry"))
    else:
        for a, b in runs[:3]:
            km_a, km_b = df["dist_km"].iloc[a], df["dist_km"].iloc[b]
            span = tr("rw.span_one", km=num(km_a, 0)) if a == b else tr("rw.span", a=num(km_a, 0), b=num(km_b, 0))
            insights.append(tr("rw.rain", span=span, time=clock_text(local.iloc[a], clock),
                              mm=num(rain.iloc[a:b + 1].max(), 1)))
        amount = (tr("rw.amount_trace", trace=num(0.1, 1)) if stats["rain_mm"] < 0.1
                  else tr("rw.amount", mm=num(stats["rain_mm"], 1)))
        insights.append(tr("rw.total", amount=amount, share=pct(stats["rain_share"])))

    i_min = int(df["temperature_2m"].idxmin())
    t_line = tr("rw.temp", low=whole(stats["temp_min"]), high=whole(stats["temp_max"]))
    if stats["temp_max"] - stats["temp_min"] >= 3:
        ele = df["ele_profile"].iloc[i_min]
        km = num(df["dist_km"].iloc[i_min], 0)
        t_line += tr("rw.coldest_ele", km=km, ele=num(ele, 0)) if pd.notna(ele) else tr("rw.coldest", km=km)
    else:
        t_line += "."
    if stats["feels_min"] < stats["temp_min"] - 2:
        t_line += tr("rw.feels", value=whole(stats["feels_min"]))
    insights.append(t_line)

    if stats["headwind_share"] >= 0.25 or stats["tailwind_share"] >= 0.25:
        parts = []
        if stats["headwind_share"] >= 0.1:
            parts.append(tr("rw.wind_head", share=pct(stats["headwind_share"])))
        if stats["tailwind_share"] >= 0.1:
            parts.append(tr("rw.wind_tail", share=pct(stats["tailwind_share"])))
        insights.append(tr("rw.wind", parts=", ".join(parts), mean=signed(stats["mean_headwind"], 0)))
    else:
        insights.append(tr("rw.calm"))
    if stats["gust_max"] >= 50:
        i_g = int(df["wind_gusts_10m"].idxmax())
        insights.append(tr("rw.gusts", kmh=num(stats["gust_max"], 0), km=num(df["dist_km"].iloc[i_g], 0)))
    codes = set(df["weather_code"].dropna().astype(int))
    if codes & {95, 96, 99}:
        insights.append(tr("rw.storm"))
    if codes & {56, 57, 66, 67, 71, 73, 75, 77, 85, 86} or ((df["temperature_2m"] <= 1) & (rain >= ICE_RAIN_MM)).any():
        insights.append(tr("rw.snow_ice"))
    return stats, insights


def track_timezone(lat: float, lon: float, session=None) -> str | None:
    """IANA time zone at a point (Open-Meteo resolves it from the coordinates), or None if it cannot be had."""
    session = session or make_session()
    try:
        resp = session.get(FORECAST_API, timeout=15, params={
            "latitude": f"{lat:.3f}", "longitude": f"{lon:.3f}", "timezone": "auto", "daily": "sunrise",
            "forecast_days": 1})
        return resp.json().get("timezone") if resp.status_code == 200 else None
    except (OSError, ValueError):
        return None


# --- Entry point ----------------------------------------------------------------------------------
def read_route(track: Track, max_points: int = 40, session=None, today: date | None = None,
               now: pd.Timestamp | None = None) -> RouteReading:
    """Weather reading along a track whose points all have a time (real or estimated).

    `now` (default: the current time, unless `today` is given) decides whether the trip starts soon enough for rain
    in 15-minute steps."""
    if not track.has_time:
        raise ValueError(tr("rw.err_no_times"))
    if now is None and today is None:
        now = pd.Timestamp.now(tz="UTC")
    samples = sample_points(track, max_points=max_points)
    start, end = samples["time"].min().date(), samples["time"].max().date()
    # one day of margin on each side for time zones and interpolation at day boundaries
    today = today or date.today()
    source = choose_source(start, end, today)
    q_start, q_end = start - timedelta(days=1), end + timedelta(days=1)
    if source == "forecast":
        f_start = max(q_start, today - timedelta(days=FORECAST_PAST_DAYS))
        f_end = min(end + timedelta(days=SWEEP_EXTRA_DAYS), today + timedelta(days=FORECAST_FUTURE_DAYS))
        hourly, elevations, tz = fetch_hourly(samples, f_start, f_end, source, session=session)
        if missing_hours(samples, hourly) and end <= today - timedelta(days=ARCHIVE_DELAY_DAYS):
            source = "archive"   # the forecast API has no values for these days, the archive does
    if source == "archive":
        hourly, elevations, tz = fetch_hourly(samples, q_start, q_end, source, session=session)
    if missing_hours(samples, hourly):
        raise ValueError(tr("rw.err_no_data", days=FORECAST_FUTURE_DAYS + 1))
    minutely = air = None
    if source == "forecast":
        first = pd.Timestamp(samples["time"].min())
        if now is not None and now - pd.Timedelta(minutes=30) <= first <= now + pd.Timedelta(hours=MINUTELY_LEAD_H):
            try:
                minutely = fetch_minutely(samples, session=session)
            except (RuntimeError, KeyError, ValueError):
                minutely = None   # the hourly rain is used
        if end <= today + timedelta(days=AIR_FORECAST_DAYS) and end >= today:
            try:
                air = fetch_air(samples, max(start, today), min(end + timedelta(days=SWEEP_EXTRA_DAYS),
                                                                 today + timedelta(days=AIR_FORECAST_DAYS)), session)
            except (RuntimeError, KeyError, ValueError):
                air = None        # no air quality line rather than no reading
    df = assemble(samples, hourly, elevations, minutely, air)
    stats, insights = summarize(df, tz)
    return RouteReading(track=track, points=df, source=source, timezone=tz, insights=insights, stats=stats,
                        samples=samples, hourly=hourly, elevations=elevations, minutely=minutely, air=air)


def reread(reading: RouteReading, track: Track) -> RouteReading | None:
    """The same forecast read at the times of another plan of the same track (another departure, another pace),
    with no new request. None when the hours fetched do not cover the new times."""
    if reading.samples is None or not track.has_time:
        return None
    samples = reading.samples.copy()
    times = pd.to_datetime(track.points["time"], utc=True).to_numpy()
    samples["time"] = pd.to_datetime(times[samples["track_idx"].to_numpy()], utc=True)
    if missing_hours(samples, reading.hourly):
        return None
    df = assemble(samples, reading.hourly, reading.elevations, reading.minutely, reading.air)
    stats, insights = summarize(df, reading.timezone)
    return RouteReading(track=track, points=df, source=reading.source, timezone=reading.timezone, insights=insights,
                        stats=stats, samples=samples, hourly=reading.hourly, elevations=reading.elevations,
                        minutely=reading.minutely, air=reading.air)


def nearby_station_obs(con, points: pd.DataFrame, tz: str, radius_km: float = 5.0) -> pd.DataFrame:
    """Daily observations of the Météo-France stations close to the route, on the day of passage.

    `con` is a connection to the project's DuckDB warehouse (only the downloaded départements are covered).
    """
    p = points[["dist_km", "lat", "lon", "time"]].copy()
    p["day"] = p["time"].dt.tz_convert(tz).dt.date
    con.register("route_points", p[["dist_km", "lat", "lon", "day"]])
    try:
        return con.sql(f"""
            WITH near AS (
                SELECT s.station_id, s.station_name, s.altitude,
                       arg_min(p.dist_km, haversine_km(p.lat, p.lon, s.lat, s.lon)) AS route_km,
                       arg_min(p.day, haversine_km(p.lat, p.lon, s.lat, s.lon))     AS day,
                       min(haversine_km(p.lat, p.lon, s.lat, s.lon))                AS distance_km
                FROM dim_station s, route_points p
                WHERE haversine_km(p.lat, p.lon, s.lat, s.lon) <= {radius_km}
                GROUP BY ALL
            )
            SELECT n.route_km, n.station_name, n.altitude, round(n.distance_km, 1) AS distance_km,
                   n.day, o.tn, o.tx, o.rr, o.fxi
            FROM near n
            JOIN obs_daily o ON o.station_id = n.station_id AND o.date = n.day
            WHERE o.tn IS NOT NULL OR o.tx IS NOT NULL OR o.rr IS NOT NULL
            ORDER BY n.route_km
        """).df()
    finally:
        con.unregister("route_points")
