# 图书馆自习座位智能感知与协同调度智能体

> 🏆 第一届上海交通大学交我创智能体大赛二等奖作品 · ZAGENT 团队
> 全馆通用框架 + 可插拔场景 Adapter，当前演示场景落地于图书馆主馆 C200 东区（E 区，108 座（C200 东区实景数据回放）。

一套面向图书馆自习场景的「视觉感知 + 规则状态机 + 大模型协同 + 人在回路终审」系统：自动识别占座/久离异常，向读者发送温和提醒，向馆员推送带证据裁剪图的核验工单，并为读者提供结合采光、天气与排期的找座推荐。

## 在线体验（GitHub Pages 静态回放版）

- 馆员工作台：<https://lorenzozanee.github.io/library-agent/staff>
- 读者找座：<https://lorenzozanee.github.io/library-agent/reader>

静态版在浏览器本地回放实景快照并模拟审单、阈值切换与问答，完整后端与 LLM 对话请本地启动；演示视频跳转至本仓库 `web/media/` 观看。

## 核心特性

- **确定性状态判定，LLM 只做表达与规划**：视觉防抖、5 类异常判定、交集时长计算、幂等防重全部下沉至 `core/` 与 `tools/`，不交给大模型自由裁决。
- **人在回路（Human-in-the-Loop）**：绝不自动扣分、绝不无人强制释座。馆员对工单拥有「确认处置 / 忽略 / 误报驳回」终审权，且三类决定均支持撤回与复核恢复。
- **误报致歉闭环**：同一异常实例（`episode_id`）幂等去重至多提醒 1 次；若已发提醒后被馆员判定为误报驳回，系统自动补发一条温和致歉通知。
- **角色工具白名单物理隔离**：读者端、馆员端、异常协同系统分别只能调用各自白名单内的工具；异常事件采用确定性 DAG 协同流而非自由 ReAct。
- **双通道自进化闭环**：馆员误报驳回与全局「提建议 / 报 Bug」统一持久化，配套内部工作台 `/our`、离线 HTML 证据报告与部署前 `PENDING` 硬门禁检查。
- **默认纵深安全**：严格 CSP（禁止内联脚本）、写请求同源校验、分级限流、图片魔数验真、提示词注入快筛、防爆破与口令 HMAC 会话隔离。

## 界面预览

| 馆员工作台（PC） | 读者找座（移动端） |
| :---: | :---: |
| ![馆员工作台](web/presentation/assets/live_staff_desktop.jpg) | ![读者找座](web/presentation/assets/live_reader_mobile.jpg) |

## 系统架构

严格遵守四层解耦，业务逻辑对 Agent 框架零耦合（可平滑迁移至 LangGraph / PydanticAI / MCP）：

```text
├── core/        # 视觉防抖、5 类异常状态机、回放引擎、四表模型、自进化报告（0% 依赖 LLM）
├── adapters/    # 外部依赖抽象与实现（预约/闸机回放 Adapter、气象定时缓存）
├── tools/       # 纯 Python 工具 + Pydantic 入参出参模型 + 角色白名单与幂等频控
├── agent/       # 唯一依赖 openai SDK 的编排外壳（OpenAI-compatible，支持流式 SSE）
├── api/         # FastAPI REST 与统一 SSE 流式接口、安全中间件
├── web/         # 原生 HTML/CSS/JS 响应式前端（PC 大屏 + 移动端）
├── tests/       # unittest / pytest 自动化测试
├── deploy/      # Nginx / Fail2ban / SSH 安全基线模板
└── scripts/     # 带自进化 PENDING 与脏工作区门禁的部署脚本 deploy.py
```

### 核心状态契约

- `vision_state`：`0` 空座 / `1` 有人 / `2` 仅物品 / `-1` 不确定（`UNCERTAIN`）
- `booking_status`：`FREE` / `RESERVED_UNCHECKED` / `CHECKED_IN` / `TEMP_LEAVE`
- `anomaly_code`：
  - `0`：正常
  - `1`：无预约占座（含新约霸座冲突）
  - `2`：物品占座
  - `3`：签到后空座
  - `4`：签到后留物久离
  - `5`：离开未签暂离与遗留物

### 角色工具白名单

| 角色 | 可用工具 |
| --- | --- |
| 读者端 `reader` | `query_available_seats`、`get_weather_sunlight`、`submit_student_anomaly_report` |
| 馆员端 `librarian` | `query_available_seats`、`get_seat_detail_and_history`、`get_weather_sunlight`、`query_zone_analytics` |
| 异常协同流 `system` | 在只读工具之上挂载 `send_reader_reminder`、`create_or_update_verify_ticket` |

对话接口统一推送 `intent` / `tool_call` / `tool_result` / `fallback` / `answer` / `cards` 等 SSE 事件，前端可实时展示智能体规划与工具调用轨迹，且不暴露底层模型名。

## 快速开始

### 1. 环境准备

要求 Python 3.11+（开发环境为 3.13）。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

在 `.env` 中按需填写（所有凭据仅走环境变量，仓库不硬编码任何密钥）：

- `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`：任意 OpenAI-compatible 服务。未配置 `LLM_API_KEY` 时，状态回放、工单终审与界面浏览仍可用，仅 LLM 对话接口不可用。
- `EVOLUTION_INTERNAL_TOKEN` / `EVOLUTION_OWNER_TOKEN`：自进化内部通道提交口令与 `/our` 写操作口令，建议用 `python3 -c "import secrets; print(secrets.token_urlsafe(24))"` 生成。未配置时 `/our` 保持只读、写接口安全关闭（HTTP 503）。

### 2. 准备回放数据（重要）

包含真实预约日志与监控画面的 `data/` 目录因读者隐私**不随仓库公开**。C200 实景回放启动时需要本地存在 `data/cleaned/`（含 `c200_reservations.json`、`c200_seat_profiles.json`、`c200_roi_config.json`、`c200_vision_*.json` 等）。

- 已有授权数据：将清洗后的数据放入 `data/cleaned/`，原始画面放入对应 `data/pic_clean*` 目录。
- 使用自有预约数据：可参考 `adapters/c200_replay/clean_excel.py`、`preprocess_frames.py` 与 `run_yolo_baseline.py` 生成清洗预约表、帧清单与视觉预测 JSON。
- 仅需核心状态机与工具单测时，无需 `data/` 即可运行纯内存测试（部分回放集成测试会自动跳过或因缺少本地数据无法运行）。

### 3. 启动服务

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

访问 `http://127.0.0.1:8000`（默认跳转 `/staff`）。

## 页面路由

| 路由 | 说明 |
| --- | --- |
| `/staff` | 馆员全景监控、工单证据核验与终审工作台 |
| `/reader` | 读者智能找座、选座平面图与「信息中心」提醒 |
| `/our` | 内部自进化工作台（免口令只读浏览，写操作需独立操作口令） |
| `/evolution` | 自进化离线报告索引 |
| `/setting` | 全局展示与引导开关设置 |
| `/presentation` | 决赛答辩演示页（含 `/record` 录屏回放库） |

## 测试

```bash
# 全量测试（排除依赖有效在线 LLM Key 的冒烟用例）
.venv/bin/python -m pytest -q -k 'not live_sjtu'
```

## 部署与安全

- 生产部署统一走 `.venv/bin/python scripts/deploy.py`：内置服务器 `PENDING` 自进化记录阻断、未提交改动检查、健康检查与安全基线校验，不要绕过脚本裸跑 `rsync`。
- 新增接口与页面默认受安全响应头、同源写保护、限流和 CSP `script-src 'self'` 约束；HTML 页面不得内联 `<script>`，由 `tests/test_security.py` 强制校验。

## License

代码仅用于赛事交流与学习研究；实景监控帧与预约数据受隐私与授权限制，不在开源范围内。
