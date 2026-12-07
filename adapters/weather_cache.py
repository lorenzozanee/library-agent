from __future__ import annotations

from datetime import datetime
from typing import Any


class WeatherSunlightCache:
    """Simulated 15-minute Redis cache for campus weather & window sunlight orientation.

    Never performs synchronous external HTTP calls on the user chat critical path.
    """

    def __init__(self) -> None:
        self._cached_weather = {
            "date": "2026-10-29",
            "condition": "晴朗少云",
            "temperature_c": 21,
            "uv_index": "中等",
            "cache_ttl_min": 15,
            "source": "campus_weather_redis_cache",
        }

    def query(
        self,
        building: str = "主馆",
        window_orientation: str = "东",
        target_time: str | None = None,
        fallback_now: datetime | None = None,
    ) -> dict[str, Any]:
        hour = 14
        if target_time:
            try:
                if "T" in target_time:
                    hour = datetime.fromisoformat(target_time).hour
                elif ":" in target_time:
                    hour = int(target_time.split(":")[0])
                else:
                    hour = int(target_time)
            except ValueError:
                hour = fallback_now.hour if fallback_now else 14
        elif fallback_now:
            hour = fallback_now.hour

        orient = (window_orientation or "东").strip()
        if orient == "东":
            if 8 <= hour < 11:
                glare_risk = "中等（上午东向直射）"
                sunlight_note = "08:00-11:00 东侧靠窗贴窗位（奇数号）有柔和晨光直射；如怕刺眼建议选近窗偶数位或非靠窗长桌。"
                has_west_sun = False
                has_direct_glare = True
            elif 11 <= hour < 17:
                glare_risk = "无（无西晒）"
                sunlight_note = "C200 东区朝东，下午自然采光充足且完全无西晒，靠窗单人卡座舒适度极高。"
                has_west_sun = False
                has_direct_glare = False
            else:
                glare_risk = "无（夜间室内照明）"
                sunlight_note = "傍晚及夜间已切换馆内均匀照明，无日照眩光影响。"
                has_west_sun = False
                has_direct_glare = False
        elif orient == "西":
            has_west_sun = 13 <= hour < 17
            has_direct_glare = has_west_sun
            glare_risk = "高（下午西晒）" if has_west_sun else "低"
            sunlight_note = "西向窗下午易受西晒影响。" if has_west_sun else "当前时段无西晒。"
        else:
            has_west_sun = False
            has_direct_glare = False
            glare_risk = "低"
            sunlight_note = f"{orient}向采光平稳，无明显直射眩光。"

        return {
            **self._cached_weather,
            "building": building,
            "window_orientation": orient,
            "target_hour": hour,
            "has_west_sun": has_west_sun,
            "has_direct_glare": has_direct_glare,
            "glare_risk": glare_risk,
            "sunlight_note": sunlight_note,
        }
