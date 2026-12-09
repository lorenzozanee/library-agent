from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class QueryAvailableSeatsInput(BaseModel):
    start_time: Optional[str] = Field(
        default=None,
        description="期望开始时间，格式 HH:MM（如 '14:00'）；留空表示从当前回放时刻开始。",
    )
    end_time: Optional[str] = Field(
        default=None,
        description="期望结束时间，格式 HH:MM（如 '17:00'）；可与 duration_hours 二选一。",
    )
    duration_hours: Optional[float] = Field(
        default=2.0,
        ge=0.5,
        le=14.0,
        description="期望连续自习时长（小时），默认 2.0。",
    )
    desk_type: Optional[Literal["单人高隔板卡座", "六人双面长桌"]] = Field(
        default=None,
        description="桌型硬过滤：'单人高隔板卡座'（更安静私密、靠东窗）或 '六人双面长桌'。",
    )
    is_window: Optional[bool] = Field(
        default=None,
        description="是否要求靠窗（C200东区靠窗位均为东向单人卡座）。",
    )
    window_proximity: Optional[Literal["贴窗位", "近窗位"]] = Field(
        default=None,
        description="细粒度靠窗要求：'贴窗位'（奇数号紧贴东窗）或 '近窗位'（偶数号靠窗且临过道）。",
    )
    avoid_pillar: Optional[bool] = Field(
        default=None,
        description="是否避开紧邻结构立柱的座位（true 表示排除靠柱位）。",
    )
    is_aisle: Optional[bool] = Field(
        default=None,
        description="是否偏好靠主过道便于进出。",
    )
    has_power: Optional[bool] = Field(
        default=None,
        description="是否要求有电源插座（true 表示仅筛带插座座位；C200东区仅右侧单人高隔板卡座 LC2-E-001~024 配备插座，左侧六人双面长桌 LC2-E-025~108 无插座）。",
    )
    quiet_preference: Optional[bool] = Field(
        default=None,
        description="是否优先安静/私密（true 时对单人高隔板卡座及周边空闲位加权）。",
    )
    avoid_direct_sun: Optional[bool] = Field(
        default=None,
        description="是否避开直射阳光（如上午东晒贴窗位）。",
    )
    limit: int = Field(default=3, ge=1, le=5, description="返回推荐座位数，默认 Top-3，最多 Top-5。")


class GetSeatDetailInput(BaseModel):
    seat_id: str = Field(..., description="座位编号，如 'LC2-E-097'。")
    window_min: int = Field(default=120, ge=10, le=900, description="历史轨迹回溯分钟数，默认 120。")


class GetWeatherSunlightInput(BaseModel):
    building: str = Field(default="主馆", description="馆区名称，默认主馆。")
    window_orientation: str = Field(default="东", description="窗户朝向，C200东区为'东'。")
    target_time: Optional[str] = Field(
        default=None,
        description="目标时间（HH:MM），留空使用当前回放时刻。",
    )


class SendReaderReminderInput(BaseModel):
    episode_id: str = Field(..., description="异常实例 ID（用于严格单次幂等去重）。")
    reservation_token: str = Field(..., description="脱敏预约单标识。")
    seat_id: str = Field(..., description="座位编号。")
    template_type: Literal["LONG_LEAVE", "EMPTY_SEAT", "FORGOTTEN_ITEMS"] = Field(
        ..., description="提醒模板类型。"
    )
    message: str = Field(..., description="温和、礼貌的单向只读提醒正文。")


class CreateOrUpdateVerifyTicketInput(BaseModel):
    episode_id: str = Field(..., description="异常实例 ID。")
    seat_id: str = Field(..., description="座位编号。")
    anomaly_code: int = Field(..., ge=1, le=5, description="异常码 1~5。")
    summary: str = Field(..., description="供馆员审阅的结构化简要说明。")
    evidence_ref: Optional[str] = Field(default=None, description="单座局部裁剪原图路径。")


class QueryZoneAnalyticsInput(BaseModel):
    building: str = Field(default="主馆", description="馆区名称。")
    floor: str = Field(default="二楼", description="楼层名称。")
    metric: Literal["overview", "occupancy", "anomalies", "pending_tickets", "hotspots"] = Field(
        default="overview",
        description="统计维度：overview(综合) / occupancy(系统预约率) / anomalies(异常分布) / pending_tickets(待核验工单队列) / hotspots(高频占座热点)。",
    )


class SubmitStudentAnomalyReportInput(BaseModel):
    seat_id: Optional[str] = Field(
        default=None,
        max_length=32,
        description="涉及的座位编号（如 'LC2-E-019' 或 '019'）；若为区域级环境/秩序问题可留空。",
    )
    issue_description: str = Field(
        ...,
        min_length=2,
        max_length=400,
        description="学生反馈的具体异常现象，如插座损坏、台灯闪烁、桌椅松动、空调过冷、喧哗占座等。",
    )
    suggested_category: Optional[
        Literal["FACILITY_FAULT", "ENVIRONMENT_ISSUE", "ORDER_DISTURBANCE", "OTHER_VALID"]
    ] = Field(
        default=None,
        description="初步异常分类：FACILITY_FAULT(设施报修) / ENVIRONMENT_ISSUE(环境异常) / ORDER_DISTURBANCE(现场秩序) / OTHER_VALID(其他合理异常)。",
    )
