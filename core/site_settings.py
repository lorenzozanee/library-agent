from __future__ import annotations

import json
import math
import os
import threading
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VISION_MODEL_OPTIONS: tuple[dict[str, Any], ...] = (
    {"value": "yolo11n", "short_label": "n", "label": "模型 N", "is_ft": False},
    {"value": "yolo11s", "short_label": "s", "label": "模型 S", "is_ft": False},
    {"value": "yolo11m", "short_label": "m", "label": "模型 M", "is_ft": False},
    {"value": "yolo11l", "short_label": "l", "label": "模型 L", "is_ft": False},
    {"value": "yolo11x", "short_label": "x", "label": "模型 X", "is_ft": False},
    {"value": "yolo11s_ft", "short_label": "sft", "label": "模型 SFT", "is_ft": True},
    {"value": "yolo11x_ft", "short_label": "xft", "label": "模型 XFT", "is_ft": True},
)
ALL_VISION_MODEL_VALUES: tuple[str, ...] = tuple(opt["value"] for opt in VISION_MODEL_OPTIONS)
PREFERRED_VISION_MODEL_ORDER: tuple[str, ...] = (
    "yolo11x_ft",
    "yolo11x",
    "yolo11s_ft",
    "yolo11s",
    "yolo11l",
    "yolo11m",
    "yolo11n",
)

SettingValue = bool | float | str | list[str]

TOUR_MODE_OPTIONS: tuple[dict[str, Any], ...] = (
    {
        "value": "easy",
        "short_label": "Easy Mode",
        "label": "轻松引导模式（随时可跳过或点下一步）",
    },
    {
        "value": "complex",
        "short_label": "Complex Mode",
        "label": "完整实操模式（禁中途跳过，全功能体验后解锁下一步）",
    },
)
ALL_TOUR_MODE_VALUES: tuple[str, ...] = tuple(opt["value"] for opt in TOUR_MODE_OPTIONS)

TOUR_STEP_OPTIONS: tuple[dict[str, Any], ...] = (
    {"value": "welcome", "short_label": "欢迎", "label": "欢迎总览与全站导览"},
    {"value": "model-switch", "short_label": "档位", "label": "视觉档位切换"},
    {"value": "timeline", "short_label": "回放", "label": "全天因果时间轴与高光剧本"},
    {"value": "camera", "short_label": "实景", "label": "实景画面自适应放大与叠加层"},
    {"value": "floorplan", "short_label": "平面图", "label": "108 座态势平面图与单座轨迹"},
    {"value": "tickets", "short_label": "工单", "label": "馆员预警核验与可撤回终审"},
    {"value": "ops-qa", "short_label": "运维", "label": "馆员智能运维问答"},
    {"value": "our-workbench", "short_label": "/our", "label": "内部自进化工作台 (/our) 入口"},
    {"value": "reader-chat", "short_label": "找座", "label": "读者智能找座 / 选座图 / 报修"},
    {"value": "inbox", "short_label": "提醒", "label": "信息中心单向温和提醒"},
    {"value": "utilities", "short_label": "主题", "label": "日夜间模式与自进化反馈入口"},
)
ALL_TOUR_STEP_VALUES: tuple[str, ...] = tuple(opt["value"] for opt in TOUR_STEP_OPTIONS)

SITE_SETTINGS_SCHEMA: tuple[dict[str, Any], ...] = (
    {
        "key": "visible_vision_models",
        "type": "multi_select",
        "group": "vision_models",
        "group_label": "视觉模型档位展示",
        "label": "网页端展示的视觉模型档位（7 选多）",
        "description": "自由勾选在顶栏模型切换器与离线真值评测对比条中展示的视觉模型档位（至少保留 1 个）；未勾选的模型将在前端隐藏，若当前正在查看被隐藏的模型将自动切换至已勾选的首选模型。",
        "options": [dict(opt) for opt in VISION_MODEL_OPTIONS],
        "min_selected": 1,
        "default": list(ALL_VISION_MODEL_VALUES),
    },
    {
        "key": "tour_mode",
        "type": "single_select",
        "group": "onboarding_tour",
        "group_label": "新手引导教程",
        "label": "新手引导严格等级（Easy Mode / Complex Mode）",
        "description": "控制首次访问高亮实操引导的严格程度：Easy Mode 为原版轻松模式，每步均展示下一步且可随时跳过或点圆点跳步；Complex Mode 为完整实操模式，仅第 1 步允许跳过，后续每步隐藏下一步直至完整体验本步全部核心功能（含模型/时间切片四维 KPI 变化观察、播放全天 ≥20 帧、放大 3 处实景、点开 2 个座位、调阈值观变化、等待智能体回复、跨页体验 /our 与划底阅读专题及任意自进化报告、读者全功能与真实提交反馈），中途关闭网页再回来自动续接进度。",
        "options": [dict(opt) for opt in TOUR_MODE_OPTIONS],
        "default": "complex",
    },
    {
        "key": "visible_tour_steps",
        "type": "multi_select",
        "group": "onboarding_tour",
        "group_label": "新手引导教程",
        "label": "新手引导中包含的步骤（11 选多）",
        "description": "自由勾选首次访问高亮实操引导要包含的步骤（至少保留 1 个）；未勾选的步骤会在引导中自动跳过，步骤序号与进度圆点按实际展示步骤重新编号。适合在封闭评审或演示中隐藏内部工作台等特定模块。",
        "options": [dict(opt) for opt in TOUR_STEP_OPTIONS],
        "min_selected": 1,
        "default": list(ALL_TOUR_STEP_VALUES),
    },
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
    {
        "key": "show_presentation_timer_recorder",
        "type": "bool",
        "group": "presentation_rehearsal",
        "group_label": "答辩演示与录屏排练 (/presentation)",
        "label": "答辩页右上角计时器与录制总开关",
        "description": "总开关：控制 /presentation 右上角排练计时器及右下角翻页箭头左侧开关是否显示（单次最长 10 分钟自动终止）。关闭后界面完全隐藏且绝不触发任何浏览器录屏/权限/HTTP 提示弹窗，服务端同步禁止新建录制会话。",
        "default": True,
    },
    {
        "key": "enable_presentation_screen_recording",
        "type": "bool",
        "group": "presentation_rehearsal",
        "group_label": "答辩演示与录屏排练 (/presentation)",
        "label": "同步开启设备屏幕录制",
        "description": "开启后，在 /presentation 点击计时开关将同步采集设备屏幕画面并归档至 /record；若屏幕、声音与摄像头录制均关闭，点击开关仅运行纯计时器，不弹出任何浏览器权限或提示窗。",
        "default": True,
    },
    {
        "key": "enable_presentation_audio_recording",
        "type": "bool",
        "group": "presentation_rehearsal",
        "group_label": "答辩演示与录屏排练 (/presentation)",
        "label": "同步开启设备声音录制（麦克风 / 系统音）",
        "description": "开启后，在 /presentation 录制排练时同步录制麦克风语音（及共享标签页/系统音频）；关闭后不再请求麦克风权限。",
        "default": True,
    },
    {
        "key": "enable_presentation_camera_recording",
        "type": "bool",
        "group": "presentation_rehearsal",
        "group_label": "答辩演示与录屏排练 (/presentation)",
        "label": "同步开启摄像头双视角录制",
        "description": "开启后，在 /presentation 启动录制将同步采集本机摄像头画面；与屏幕录制同开时独立保存双路视频，在 /record 回放支持画中画 / 分屏及一键自由切换主视角（类似交大在线课堂双流播放器）。",
        "default": True,
    },
)

def _clone_setting_value(val: SettingValue) -> SettingValue:
    return list(val) if isinstance(val, list) else val


def _clone_settings_dict(values: dict[str, SettingValue]) -> dict[str, SettingValue]:
    return {k: _clone_setting_value(v) for k, v in values.items()}


SITE_SETTINGS_META: dict[str, dict[str, Any]] = {
    item["key"]: item for item in SITE_SETTINGS_SCHEMA
}
SITE_SETTINGS_DEFAULTS: dict[str, SettingValue] = {
    item["key"]: (
        float(item["default"])
        if item.get("type") == "number"
        else list(item["default"])
        if item.get("type") == "multi_select"
        else str(item["default"])
        if item.get("type") == "single_select"
        else bool(item["default"])
    )
    for item in SITE_SETTINGS_SCHEMA
}
VALID_SITE_SETTING_KEYS: frozenset[str] = frozenset(SITE_SETTINGS_DEFAULTS.keys())


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _validate_setting_value(key: str, val: Any) -> SettingValue:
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
    if kind == "single_select":
        if not isinstance(val, str):
            raise ValueError(f"配置项 {key} 必须为字符串选项")
        allowed_set = {str(opt["value"]) for opt in meta.get("options", ())}
        if val not in allowed_set:
            raise ValueError(f"配置项 {key} 包含不支持的选项: {val!r}")
        return val
    if kind == "multi_select":
        if not isinstance(val, list):
            raise ValueError(f"配置项 {key} 必须为字符串数组")
        allowed_order = [str(opt["value"]) for opt in meta.get("options", ())]
        allowed_set = set(allowed_order)
        seen: set[str] = set()
        for item in val:
            if not isinstance(item, str) or item not in allowed_set:
                raise ValueError(f"配置项 {key} 包含不支持的选项: {item!r}")
            seen.add(item)
        ordered = [v for v in allowed_order if v in seen]
        min_sel = int(meta.get("min_selected", 1))
        if len(ordered) < min_sel:
            raise ValueError(f"配置项 {key} 至少保留 {min_sel} 个选项")
        return ordered
    raise ValueError(f"配置项 {key} 类型不受支持")


def _validate_cross_field_invariants(values: dict[str, SettingValue]) -> None:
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
        self._values: dict[str, SettingValue] = _clone_settings_dict(SITE_SETTINGS_DEFAULTS)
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
            candidate = _clone_settings_dict(self._values)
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
            "settings": _clone_settings_dict(self._values),
        }
        tmp_path = self._path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, self._path)

    def get_public_values(self) -> dict[str, SettingValue]:
        with self._lock:
            return _clone_settings_dict(self._values)

    def get_public_payload(self) -> dict[str, Any]:
        with self._lock:
            return {
                "settings": _clone_settings_dict(self._values),
                "version": self._version,
                "updated_at": self._updated_at,
            }

    def get_version(self) -> int:
        with self._lock:
            return self._version

    def resolve_visible_models(self, available_models: Sequence[str]) -> list[str]:
        """Return the ordered intersection of available_models and visible_vision_models.

        Falls back to all available_models if the intersection is empty so the UI
        never renders an empty switcher.
        """
        avail = list(available_models)
        if not avail:
            return []
        with self._lock:
            raw_visible = self._values.get("visible_vision_models")
            visible_set = set(raw_visible) if isinstance(raw_visible, list) else set(ALL_VISION_MODEL_VALUES)
        filtered = [m for m in avail if m in visible_set]
        return filtered if filtered else avail

    def pick_preferred_visible_model(
        self,
        available_models: Sequence[str],
        preferred_order: Sequence[str] = PREFERRED_VISION_MODEL_ORDER,
    ) -> str | None:
        visible = self.resolve_visible_models(available_models)
        if not visible:
            return None
        visible_set = set(visible)
        for m in preferred_order:
            if m in visible_set:
                return m
        return visible[0]

    def get_admin_payload(self) -> dict[str, Any]:
        with self._lock:
            items = [
                {
                    **item,
                    "value": _clone_setting_value(self._values[item["key"]]),
                }
                for item in SITE_SETTINGS_SCHEMA
            ]
            return {
                "settings": _clone_settings_dict(self._values),
                "defaults": _clone_settings_dict(SITE_SETTINGS_DEFAULTS),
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
        validated: dict[str, SettingValue] = {}
        for k, v in patch.items():
            validated[k] = _validate_setting_value(k, v)

        with self._lock:
            candidate = _clone_settings_dict(self._values)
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
                self._values = _clone_settings_dict(SITE_SETTINGS_DEFAULTS)
                self._version += 1
                self._updated_at = _utc_now_iso()
                self._save_locked()
            return self.get_admin_payload()
