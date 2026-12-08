from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_WEATHER_JSON = (
    Path(__file__).resolve().parents[1] / "data/cleaned/c200_weather_hourly.json"
)


def _derive_uv_label(shortwave_wm2: float) -> str:
    if shortwave_wm2 >= 500:
        return "中等偏强"
    if shortwave_wm2 >= 250:
        return "中等"
    if shortwave_wm2 >= 80:
        return "较弱"
    return "低"


def _parse_hour_minute(
    target_time: str | int | None, fallback_now: datetime | None
) -> tuple[int, int]:
    fallback = (fallback_now.hour, fallback_now.minute) if fallback_now else (14, 0)
    if target_time is None:
        return fallback
    if isinstance(target_time, int) and not isinstance(target_time, bool):
        return (target_time, 0) if 0 <= target_time <= 23 else fallback
    if not isinstance(target_time, str):
        return fallback

    text = target_time.strip()
    if not text:
        return fallback
    if "T" in text or " " in text:
        try:
            dt = datetime.fromisoformat(text.replace(" ", "T"))
            return dt.hour, dt.minute
        except ValueError:
            pass
    m = re.search(r"(?<!\d)(\d{1,2})\s*[:：]\s*(\d{1,2})?(?!\d)", text)
    if m:
        h = int(m.group(1))
        minute = int(m.group(2)) if m.group(2) is not None else 0
        if 0 <= h <= 23 and 0 <= minute <= 59:
            return h, minute
        return fallback
    if re.fullmatch(r"\d{1,2}", text):
        h = int(text)
        if 0 <= h <= 23:
            return h, 0
    return fallback


def _normalize_orientation(raw: str | None) -> str:
    cleaned = (raw or "东").strip()
    for token in ("朝", "向", "窗", "侧"):
        cleaned = cleaned.replace(token, "")
    return cleaned or "东"


class WeatherSunlightCache:
    """In-memory replay cache backed by real 2026-10-29 SJTU Minhang hourly weather.

    Loads `data/cleaned/c200_weather_hourly.json` (Open-Meteo ERA5 historical archive)
    at startup so the user chat critical path never performs synchronous external HTTP
    calls, while exposing real hourly temperature, humidity, cloud cover, solar
    radiation, and precipitation for data-driven glare/sunlight inference.
    """

    def __init__(self, data_path: Path | None = None) -> None:
        path = data_path or DEFAULT_WEATHER_JSON
        self._data_path = path
        self._hourly_by_hour: dict[int, dict[str, Any]] = {}
        self._date = "2026-10-29"
        self._location = "上海交通大学闵行校区（主馆）"
        self._source = "Open-Meteo Historical Archive (ERA5 Reanalysis)"
        self._sunrise = "2026-10-29T06:07"
        self._sunset = "2026-10-29T17:08"

        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            self._date = str(payload.get("date", self._date))
            self._location = str(payload.get("location", self._location))
            self._source = str(payload.get("source", self._source))
            self._sunrise = str(payload.get("sunrise", self._sunrise))
            self._sunset = str(payload.get("sunset", self._sunset))
            for rec in payload.get("hourly", ()):
                self._hourly_by_hour[int(rec["hour"])] = dict(rec)

        if not self._hourly_by_hour:
            raise FileNotFoundError(f"Hourly weather dataset not found or empty: {path}")

        sr_dt = datetime.fromisoformat(self._sunrise)
        ss_dt = datetime.fromisoformat(self._sunset)
        self._sunrise_min = sr_dt.hour * 60 + sr_dt.minute
        self._sunset_min = ss_dt.hour * 60 + ss_dt.minute
        self._sunrise_hhmm = sr_dt.strftime("%H:%M")
        self._sunset_hhmm = ss_dt.strftime("%H:%M")

    @property
    def hourly_records(self) -> list[dict[str, Any]]:
        return [dict(self._hourly_by_hour[h]) for h in sorted(self._hourly_by_hour)]

    def query(
        self,
        building: str = "主馆",
        window_orientation: str = "东",
        target_time: str | int | None = None,
        fallback_now: datetime | None = None,
    ) -> dict[str, Any]:
        hour, minute = _parse_hour_minute(target_time, fallback_now)
        total_min = hour * 60 + minute
        rec = self._hourly_by_hour.get(hour) or self._hourly_by_hour[min(self._hourly_by_hour)]

        condition = str(rec["condition"])
        temp = float(rec["temperature_c"])
        humidity = int(rec["relative_humidity_pct"])
        cloud = int(rec["cloud_cover_pct"])
        shortwave = float(rec["shortwave_radiation_wm2"])
        direct_rad = float(rec["direct_radiation_wm2"])
        diffuse_rad = float(rec["diffuse_radiation_wm2"])
        precip = float(rec["precipitation_mm"])
        wind_kmh = float(rec["wind_speed_kmh"])
        uv_index = _derive_uv_label(shortwave)

        rain_suffix = (
            f"室外有{condition}（{precip:.1f}mm/h），离馆建议备伞。"
            if precip > 0
            else ""
        )

        orient = _normalize_orientation(window_orientation)
        before_sunrise = total_min < self._sunrise_min
        after_sunset = total_min >= self._sunset_min
        is_night = before_sunrise or after_sunset
        night_label = "日出前" if before_sunrise else "日落后"
        night_ref = f"日出 {self._sunrise_hhmm}" if before_sunrise else f"日落 {self._sunset_hhmm}"

        if orient == "东":
            if is_night:
                has_west_sun = False
                has_direct_glare = False
                glare_risk = f"无（{night_label}室内照明）"
                sunlight_note = (
                    f"当前为{night_label}时段（{night_ref}，室外 {condition} {temp:.1f}℃），"
                    f"已切换馆内均匀照明，无日照眩光。{rain_suffix}"
                )
            elif hour < 12:
                has_west_sun = False
                if direct_rad >= 180.0:
                    has_direct_glare = True
                    glare_risk = "中等（上午东向直射）"
                    sunlight_note = (
                        f"当前 {condition}（{temp:.1f}℃，直射辐射 {direct_rad:.0f}W/m²、云量 {cloud}%），"
                        f"东侧贴窗位（奇数号）有晨光直射；怕刺眼建议选近窗偶数位或非靠窗长桌。{rain_suffix}"
                    )
                else:
                    has_direct_glare = False
                    glare_risk = "低（晨间柔光）"
                    sunlight_note = (
                        f"当前 {condition}（{temp:.1f}℃，云量 {cloud}%、直射辐射 {direct_rad:.0f}W/m²），"
                        f"东向晨光柔和不刺眼，靠窗位采光舒适。{rain_suffix}"
                    )
            else:
                has_west_sun = False
                has_direct_glare = False
                if cloud >= 80 and direct_rad < 80.0:
                    glare_risk = "无（阴天漫射光·无西晒）"
                    sunlight_note = (
                        f"C200 东区朝东，当前 {condition}（{temp:.1f}℃，云量 {cloud}%），"
                        f"自然漫射光柔和且完全无西晒，靠窗单人卡座舒适度高。{rain_suffix}"
                    )
                else:
                    glare_risk = "无（无西晒）"
                    sunlight_note = (
                        f"C200 东区朝东，当前 {condition}（{temp:.1f}℃，云量 {cloud}%），"
                        f"下午自然采光充足且完全无西晒，靠窗单人卡座舒适度极高。{rain_suffix}"
                    )
        elif orient == "西":
            if 13 <= hour and not after_sunset:
                if direct_rad >= 150.0:
                    has_west_sun = True
                    has_direct_glare = True
                    glare_risk = "高（下午西晒直射）"
                    sunlight_note = (
                        f"西向窗下午直射辐射达 {direct_rad:.0f}W/m²（{condition} {temp:.1f}℃），"
                        f"存在明显西晒眩光。{rain_suffix}"
                    )
                else:
                    has_west_sun = False
                    has_direct_glare = False
                    glare_risk = "低（云层遮蔽·西晒弱）"
                    sunlight_note = (
                        f"当前 {condition}（{temp:.1f}℃，云量 {cloud}%、直射辐射 {direct_rad:.0f}W/m²），"
                        f"西晒影响较弱。{rain_suffix}"
                    )
            else:
                has_west_sun = False
                has_direct_glare = False
                glare_risk = f"无（{night_label}室内照明）" if is_night else "低"
                sunlight_note = f"当前时段无西晒（{condition}，{temp:.1f}℃）。{rain_suffix}"
        else:
            has_west_sun = False
            has_direct_glare = False
            glare_risk = f"无（{night_label}室内照明）" if is_night else "低"
            sunlight_note = (
                f"{orient}向采光平稳（{condition}，{temp:.1f}℃，云量 {cloud}%），无明显直射眩光。{rain_suffix}"
            )

        return {
            "date": self._date,
            "time": rec["time"],
            "location": self._location,
            "building": building,
            "window_orientation": orient,
            "target_hour": hour,
            "condition": condition,
            "weather_code": int(rec["weather_code"]),
            "temperature_c": temp,
            "relative_humidity_pct": humidity,
            "cloud_cover_pct": cloud,
            "shortwave_radiation_wm2": shortwave,
            "direct_radiation_wm2": direct_rad,
            "diffuse_radiation_wm2": diffuse_rad,
            "precipitation_mm": precip,
            "wind_speed_kmh": wind_kmh,
            "uv_index": uv_index,
            "sunrise": self._sunrise,
            "sunset": self._sunset,
            "cache_ttl_min": 15,
            "source": self._source,
            "has_west_sun": has_west_sun,
            "has_direct_glare": has_direct_glare,
            "glare_risk": glare_risk,
            "sunlight_note": sunlight_note.strip(),
        }
