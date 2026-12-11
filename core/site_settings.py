from __future__ import annotations

import json
import math
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SITE_SETTINGS_SCHEMA: tuple[dict[str, Any], ...] = (
    {
        "key": "show_gt_comparison",
        "type": "bool",
        "group": "vision_eval",
        "group_label": "平面图与视觉评测辅助",
        "label": "座位真值（GT）对错圆点与悬停真实态",
        "description": "在 108 座实时态势平面图每个监控座位右下角显示模型识别与 ground_truth 对比圆点（绿=正确，红=错误），并在悬停提示的「视觉」与「异常」之间展示「真实」状态。",
        "default": True,
    },
    {
        "key": "show_model_bench_strip",
        "type": "bool",
        "group": "vision_eval",
        "group_label": "平面图与视觉评测辅助",
        "label": "模型离线真值评测对比条",
        "description": "在实景感知画面下方展示各档位视觉模型的真值评测准确率与耗时对比条，适合技术答辩；正式运维展示时可关闭以保持画面简洁。",
        "default": True,
    },
    {
        "key": "show_image_source_switch",
        "type": "bool",
        "group": "vision_eval",
        "group_label": "平面图与视觉评测辅助",
        "label": "画面版本切换开关（原始去水印 / AI 修复版）",
        "description": "控制实景感知面板右上角是否展示图像源切换按钮；关闭后将锁定当前画面源，避免演示过程中误触切换。",
        "default": True,
    },
    {
        "key": "camera_zoom_min",
        "type": "number",
        "group": "camera_zoom",
        "group_label": "实景画面自适应放大",
        "label": "近端最小放大倍数下限（前排近景座，如 024）",
        "description": "控制自适应放大算法对前排近景座位及画面底部的最小放大倍数；默认 3.0×，可调范围 1.5× ~ 6.0×，且不能大于远端上限。",
        "default": 3.0,
        "min": 1.5,
        "max": 6.0,
        "step": 0.1,
        "unit": "×",
    },
    {
        "key": "camera_zoom_max",
        "type": "number",
        "group": "camera_zoom",
        "group_label": "实景画面自适应放大",
        "label": "远端最大放大倍数上限（后排远景座，如 025 / 032）",
        "description": "控制自适应放大算法对后排远景座位及画面顶部的最大放大倍数；默认 8.0×，可调范围 3.0× ~ 12.0×，且不能小于近端下限。",
        "default": 8.0,
        "min": 3.0,
        "max": 12.0,
        "step": 0.1,
        "unit": "×",
    },
    {
        "key": "show_threshold_controls",
        "type": "bool",
        "group": "workbench",
        "group_label": "馆员工作台与演示控制",
        "label": "馆员端自定义预警阈值面板",
        "description": "控制馆员工作台工单列表上方是否展示「预警阈值 · 自定义」调整面板；关闭后可防止演示现场随意修改全局阈值触发重算。",
        "default": True,
    },
    {
        "key": "show_timeline_highlights",
        "type": "bool",
        "group": "workbench",
        "group_label": "馆员工作台与演示控制",
        "label": "顶部高光场景快捷跳转条",
        "description": "控制顶栏时间轴右侧是否显示清晨开馆、午间暂离、下午高峰、晚间满座等高光剧本快捷节点。",
        "default": True,
    },
    {
        "key": "show_locate_seat_btn",
        "type": "bool",
        "group": "workbench",
        "group_label": "馆员工作台与演示控制",
        "label": "工单卡片「定位座位」快捷按钮",
        "description": "控制馆员工单卡片操作栏是否展示「定位座位」按钮（一键滚动至实时态势平面图高亮定位并同步自适应放大实景画面 ROI）。",
        "default": True,
    },
    {
        "key": "show_real_env_assumption",
        "type": "bool",
        "group": "reader_demo",
        "group_label": "读者端演示入口",
        "label": "读者找座面板「真实环境假设」演示按钮",
        "description": "控制读者找座面板标题栏是否展示「真实环境假设」按钮；点击后在按钮旁弹出悬浮小窗播放一期真实环境找座流程演示视频（播完停留可重播，点击视频外区域关闭）。",
        "default": True,
    },
    {
        "key": "show_feedback_entry",
        "type": "bool",
        "group": "portal_entry",
        "group_label": "全站入口与自进化通道",
        "label": "全站顶部「提建议 / 报 Bug」反馈入口",
        "description": "控制全站顶栏（/staff 与 /reader）是否展示公开自进化反馈入口按钮；正式评审封闭演示期间可临时隐藏。",
        "default": True,
    },
    {
        "key": "show_our_portal_entry",
        "type": "bool",
        "group": "portal_entry",
        "group_label": "全站入口与自进化通道",
        "label": "馆员端底栏「内部自进化工作台 (/our)」入口",
        "description": "控制馆员工作台底栏及反馈弹窗内是否显示 /our 跳转链接（关闭后仅隐藏入口链接，仍可直接通过 URL 访问）。",
        "default": True,
    },
    {
        "key": "show_evolution_reports_entry",
        "type": "bool",
        "group": "portal_entry",
        "group_label": "全站入口与自进化通道",
        "label": "自进化工作台「自进化报告 (/evolution)」入口与单条报告直达",
        "description": "控制自进化工作台 (/our) 顶栏「自进化报告 (/evolution)」入口按钮，以及每条已结案记录上的「查看自进化报告」直达按钮显示（关闭后仅隐藏入口按钮，仍可直接通过 URL 访问 /evolution）。",
        "default": True,
    },
)

SITE_SETTINGS_META: dict[str, dict[str, Any]] = {
    item["key"]: item for item in SITE_SETTINGS_SCHEMA
}
SITE_SETTINGS_DEFAULTS: dict[str, bool | float] = {
    item["key"]: (
        float(item["default"]) if item.get("type") == "number" else bool(item["default"])
    )
    for item in SITE_SETTINGS_SCHEMA
}
VALID_SITE_SETTING_KEYS: frozenset[str] = frozenset(SITE_SETTINGS_DEFAULTS.keys())


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _validate_setting_value(key: str, val: Any) -> bool | float:
    meta = SITE_SETTINGS_META[key]
    kind = meta.get("type", "bool")
    if kind == "bool":
        if not isinstance(val, bool):
            raise ValueError(f"配置项 {key} 必须为布尔值")
        return val
    if kind == "number":
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"配置项 {key} 必须为数值")
        try:
            num = float(val)
        except OverflowError as exc:
            raise ValueError(f"配置项 {key} 必须为有效数值") from exc
        if not math.isfinite(num):
            raise ValueError(f"配置项 {key} 必须为有效数值")
        num = round(num, 1)
        lo = float(meta["min"])
        hi = float(meta["max"])
        if num < lo or num > hi:
            raise ValueError(f"配置项 {key} 超出允许范围 [{lo}, {hi}]")
        return num
    raise ValueError(f"配置项 {key} 类型不受支持")


def _validate_cross_field_invariants(values: dict[str, bool | float]) -> None:
    z_min = float(values["camera_zoom_min"])
    z_max = float(values["camera_zoom_max"])
    if z_min > z_max:
        raise ValueError("近端最小放大倍数下限不能大于远端最大放大倍数上限")


class SiteSettingsStore:
    """Thread-safe, atomically persisted global site configuration store.

    Stored under data/evolution/site_settings.json so it survives deployments
    and restarts while remaining ignored by git.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.RLock()
        self._values: dict[str, bool | float] = dict(SITE_SETTINGS_DEFAULTS)
        self._version: int = 1
        self._updated_at: str | None = None
        self._load_locked()

    def _load_locked(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(raw, dict):
            return
        stored_vals = raw.get("settings")
        if isinstance(stored_vals, dict):
            candidate = dict(self._values)
            for key in VALID_SITE_SETTING_KEYS:
                if key in stored_vals:
                    try:
                        candidate[key] = _validate_setting_value(key, stored_vals[key])
                    except ValueError:
                        continue
            try:
                _validate_cross_field_invariants(candidate)
            except ValueError:
                candidate["camera_zoom_min"] = SITE_SETTINGS_DEFAULTS["camera_zoom_min"]
                candidate["camera_zoom_max"] = SITE_SETTINGS_DEFAULTS["camera_zoom_max"]
            self._values = candidate
        raw_ver = raw.get("version")
        if isinstance(raw_ver, int) and raw_ver >= 1:
            self._version = raw_ver
        raw_ts = raw.get("updated_at")
        if isinstance(raw_ts, str) and raw_ts.strip():
            self._updated_at = raw_ts.strip()

    def _save_locked(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self._version,
            "updated_at": self._updated_at,
            "settings": dict(self._values),
        }
        tmp_path = self._path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, self._path)

    def get_public_values(self) -> dict[str, bool | float]:
        with self._lock:
            return dict(self._values)

    def get_public_payload(self) -> dict[str, Any]:
        with self._lock:
            return {
                "settings": dict(self._values),
                "version": self._version,
                "updated_at": self._updated_at,
            }

    def get_version(self) -> int:
        with self._lock:
            return self._version

    def get_admin_payload(self) -> dict[str, Any]:
        with self._lock:
            items = [
                {
                    **item,
                    "value": self._values[item["key"]],
                }
                for item in SITE_SETTINGS_SCHEMA
            ]
            return {
                "settings": dict(self._values),
                "defaults": dict(SITE_SETTINGS_DEFAULTS),
                "items": items,
                "version": self._version,
                "updated_at": self._updated_at,
            }

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(patch, dict) or not patch:
            raise ValueError("settings 更新内容不能为空")
        unknown = [k for k in patch.keys() if k not in VALID_SITE_SETTING_KEYS]
        if unknown:
            raise ValueError(f"包含未知配置项: {', '.join(sorted(map(str, unknown)))}")
        validated: dict[str, bool | float] = {}
        for k, v in patch.items():
            validated[k] = _validate_setting_value(k, v)

        with self._lock:
            candidate = dict(self._values)
            candidate.update(validated)
            _validate_cross_field_invariants(candidate)
            changed = any(self._values[k] != v for k, v in validated.items())
            if changed:
                self._values = candidate
                self._version += 1
                self._updated_at = _utc_now_iso()
                self._save_locked()
            return self.get_admin_payload()

    def reset_defaults(self) -> dict[str, Any]:
        with self._lock:
            changed = any(self._values[k] != v for k, v in SITE_SETTINGS_DEFAULTS.items())
            if changed or not self._path.exists():
                self._values = dict(SITE_SETTINGS_DEFAULTS)
                self._version += 1
                self._updated_at = _utc_now_iso()
                self._save_locked()
            return self.get_admin_payload()
