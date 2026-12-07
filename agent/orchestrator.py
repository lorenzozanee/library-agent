from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Generator

from dotenv import load_dotenv
from openai import OpenAI

from tools.registry import AgentRole, ToolRegistry

READER_SYSTEM_PROMPT = """你是上海交通大学主馆 C200 东区（E区）自习座位智能找座助手。
工作准则：
1. 只能基于工具返回的实时数据推荐座位，绝不编造不存在的座位号或空闲时段。
2. 收到读者的找座需求后，优先调用 `query_available_seats`（涉及采光/西晒/靠窗时同时调用 `get_weather_sunlight`）。
3. 如果第一次查询 `total_matched == 0`，请主动放宽 1 个低优先级软条件（例如取消贴窗/避柱/桌型限制，或缩短连坐时长）再调用一次 `query_available_seats` 给出折中方案，并在回复中明确说明放宽了什么条件；若仍无空座，结合 `upcoming_soon` 推荐即将释放的座位。
4. 推荐默认给出 Top-3 座位，简洁列出编号、可用时段与核心推荐理由；明确提示本系统为只读智能推荐，请前往交我办完成预约（一期不代预约）。
5. 语气亲切、简洁、结论前置。"""

LIBRARIAN_SYSTEM_PROMPT = """你是上海交通大学主馆 C200 东区（E区）图书馆管理员智能运维助手。
工作准则：
1. 只能基于工具返回的实时统计、轨迹与工单数据回答，绝不编造数字或座位状态。
2. 查询区域态势、上座率或待核验队列时调用 `query_zone_analytics`；追问单个座位原因时调用 `get_seat_detail_and_history`。
3. 严守人工终审边界（Human-in-the-Loop）：你只负责汇总客观证据与建议，不替馆员做扣分或强行释座决定。
4. 输出精炼、条理清晰、数据前置。"""


class SeatAgentOrchestrator:
    """Thin OpenAI-SDK orchestrator (~180 lines) strictly decoupled from core/ and tools/.

    Replacing this module with LangGraph / PydanticAI / MCP requires zero changes
    to `core/`, `adapters/`, `tools/`, or `web/`.
    """

    def __init__(self, registry: ToolRegistry, repo_root: Path | None = None) -> None:
        if repo_root is not None:
            load_dotenv(repo_root / ".env", override=False)
        else:
            load_dotenv(override=False)

        self._registry = registry
        self._base_url = os.environ.get("LLM_BASE_URL", "https://models.sjtu.edu.cn/api/v1")
        self._api_key = os.environ.get("LLM_API_KEY", "")
        self._model = os.environ.get("LLM_MODEL", "deepseek-chat")
        self._client = (
            OpenAI(base_url=self._base_url, api_key=self._api_key, timeout=25.0)
            if self._api_key
            else None
        )

    def _system_prompt(self, role: AgentRole, current_time_iso: str) -> str:
        base = READER_SYSTEM_PROMPT if role == "reader" else LIBRARIAN_SYSTEM_PROMPT
        return f"{base}\n\n当前系统因果回放时刻：{current_time_iso}（主馆二楼 C200-东区，108座）。"

    def _summarize_tool_result(self, name: str, result: dict[str, Any]) -> str:
        if name == "query_available_seats":
            n = result.get("total_matched", 0)
            win = result.get("requested_window", [])
            win_s = f"{win[0]}~{win[1]}" if len(win) == 2 else ""
            return f"在时段 {win_s} 筛选出 {n} 个匹配座位（返回 Top-{len(result.get('recommendations', []))}）"
        if name == "get_weather_sunlight":
            return f"{result.get('condition', '')} · 眩光评估：{result.get('glare_risk', '')}"
        if name == "query_zone_analytics":
            s = result.get("summary", {})
            rate = round(s.get("occupancy_rate", 0) * 100, 1)
            return f"当前上座率 {rate}%，待核验工单 {result.get('pending_verify_count', s.get('pending_verify_tickets', 0))} 条"
        if name == "get_seat_detail_and_history":
            st = result.get("realtime_state", {})
            return f"{result.get('seat_id')} 当前预约态 {st.get('booking_status')} / 视觉态 {st.get('vision_state')}"
        return "工具执行完成"

    def _deterministic_fallback(
        self, role: AgentRole, user_message: str
    ) -> Generator[dict[str, Any], None, None]:
        """Graceful fallback if campus LLM endpoint is unavailable or times out."""
        if role == "reader":
            args: dict[str, Any] = {"limit": 3}
            if "隔板" in user_message or "单人" in user_message or "安静" in user_message or "静音" in user_message:
                args["desk_type"] = "单人高隔板卡座"
                args["quiet_preference"] = True
            if "窗" in user_message:
                args["is_window"] = True
            if "柱" in user_message:
                args["avoid_pillar"] = True
            if "晒" in user_message:
                args["avoid_direct_sun"] = True

            yield {"type": "tool_call", "data": {"step": 1, "name": "query_available_seats", "arguments": args}}
            res = self._registry.execute("reader", "query_available_seats", args)
            yield {
                "type": "tool_result",
                "data": {
                    "step": 1,
                    "name": "query_available_seats",
                    "summary": self._summarize_tool_result("query_available_seats", res),
                    "total_matched": res.get("total_matched", 0),
                },
            }
            if res.get("total_matched", 0) == 0:
                relaxed = {"limit": 3, "quiet_preference": True}
                yield {"type": "fallback", "data": {"reason": "无完全匹配座位，自动放宽硬约束条件二次检索"}}
                yield {"type": "tool_call", "data": {"step": 2, "name": "query_available_seats", "arguments": relaxed}}
                res = self._registry.execute("reader", "query_available_seats", relaxed)
                yield {
                    "type": "tool_result",
                    "data": {
                        "step": 2,
                        "name": "query_available_seats",
                        "summary": self._summarize_tool_result("query_available_seats", res),
                        "total_matched": res.get("total_matched", 0),
                    },
                }

            recs = res.get("recommendations", [])
            if recs:
                yield {"type": "cards", "data": {"seats": recs}}
                lines = ["为您找到以下推荐座位（降级直查模式，请前往交我办完成预约）："]
                for idx, r in enumerate(recs, 1):
                    lines.append(
                        f"{idx}. **{r['seat_id']}**（{r['desk_type']}，可用 {r['available_window']}）— {' · '.join(r['tags'])}"
                    )
                text = "\n".join(lines)
            else:
                text = "当前时段 C200 东区暂未找到空闲座位，建议稍后查看即将释放的座位。"
            yield {"type": "delta", "data": {"text": text}}
        else:
            metric = "pending_tickets" if "工单" in user_message or "核验" in user_message else "overview"
            yield {"type": "tool_call", "data": {"step": 1, "name": "query_zone_analytics", "arguments": {"metric": metric}}}
            res = self._registry.execute("librarian", "query_zone_analytics", {"metric": metric})
            yield {
                "type": "tool_result",
                "data": {
                    "step": 1,
                    "name": "query_zone_analytics",
                    "summary": self._summarize_tool_result("query_zone_analytics", res),
                },
            }
            s = res["summary"]
            text = (
                f"当前 C200 东区实时上座率 **{s['occupancy_rate']*100:.1f}%**"
                f"（在座 {s['booking_counts']['CHECKED_IN']} / 暂离 {s['booking_counts']['TEMP_LEAVE']} / 空闲 {s['booking_counts']['FREE']}），"
                f"待人工核验工单 **{s['pending_verify_tickets']}** 条，宽限观察中 {s['in_grace_tickets']} 条。"
            )
            yield {"type": "delta", "data": {"text": text}}

    def stream_chat(
        self,
        *,
        role: AgentRole,
        user_message: str,
        current_time_iso: str,
        history: list[dict[str, str]] | None = None,
        max_steps: int = 3,
    ) -> Generator[dict[str, Any], None, None]:
        t0 = time.perf_counter()
        yield {
            "type": "intent",
            "data": {
                "role": role,
                "allowed_tools": self._registry.allowed_tools(role),
                "as_of": current_time_iso,
                "model": self._model,
            },
        }

        if self._client is None:
            yield from self._deterministic_fallback(role, user_message)
            yield {
                "type": "done",
                "data": {"elapsed_ms": round((time.perf_counter() - t0) * 1000), "used_fallback": True},
            }
            return

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt(role, current_time_iso)}
        ]
        if history:
            for h in history[-6:]:
                if h.get("role") in ("user", "assistant") and h.get("content"):
                    messages.append({"role": h["role"], "content": h["content"]})
        messages.append({"role": "user", "content": user_message})

        tool_schemas = self._registry.get_openai_tool_schemas(role)
        latest_cards: list[dict[str, Any]] = []
        step_idx = 0

        try:
            for round_idx in range(max_steps):
                resp = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    tools=tool_schemas,
                    tool_choice="auto",
                    temperature=0.2,
                )
                choice_msg = resp.choices[0].message
                tool_calls = choice_msg.tool_calls or []

                if not tool_calls:
                    if latest_cards:
                        yield {"type": "cards", "data": {"seats": latest_cards}}
                    final_text = (choice_msg.content or "").strip()
                    if final_text:
                        # Stream smoothly in readable chunks for responsive UI feel
                        chunk_size = 24
                        for i in range(0, len(final_text), chunk_size):
                            yield {"type": "delta", "data": {"text": final_text[i : i + chunk_size]}}
                    yield {
                        "type": "done",
                        "data": {
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000),
                            "model": self._model,
                            "used_fallback": False,
                        },
                    }
                    return

                # Append assistant tool_calls turn
                messages.append(
                    {
                        "role": "assistant",
                        "content": choice_msg.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments or "{}",
                                },
                            }
                            for tc in tool_calls
                        ],
                    }
                )

                for tc in tool_calls:
                    step_idx += 1
                    tname = tc.function.name
                    try:
                        targs = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        targs = {}

                    yield {
                        "type": "tool_call",
                        "data": {"step": step_idx, "name": tname, "arguments": targs},
                    }
                    try:
                        result = self._registry.execute(role, tname, targs)
                    except Exception as exc:
                        result = {"error": str(exc)}

                    if tname == "query_available_seats":
                        recs = result.get("recommendations", [])
                        if recs:
                            latest_cards = recs
                        elif round_idx == 0:
                            yield {
                                "type": "fallback",
                                "data": {"reason": "首次条件筛选无完全匹配座位，智能体正在自动放宽软条件二次规划"},
                            }

                    yield {
                        "type": "tool_result",
                        "data": {
                            "step": step_idx,
                            "name": tname,
                            "summary": self._summarize_tool_result(tname, result),
                            "total_matched": result.get("total_matched"),
                        },
                    }
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )

            # Final synthesis turn after reaching max tool rounds
            stream = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=0.2,
                stream=True,
            )
            if latest_cards:
                yield {"type": "cards", "data": {"seats": latest_cards}}
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    yield {"type": "delta", "data": {"text": delta}}
            yield {
                "type": "done",
                "data": {
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000),
                    "model": self._model,
                    "used_fallback": False,
                },
            }
        except Exception as exc:
            yield {"type": "fallback", "data": {"reason": f"校内模型接口波动（{type(exc).__name__}），已自动切换确定性兜底引擎"}}
            yield from self._deterministic_fallback(role, user_message)
            yield {
                "type": "done",
                "data": {
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000),
                    "model": self._model,
                    "used_fallback": True,
                },
            }
