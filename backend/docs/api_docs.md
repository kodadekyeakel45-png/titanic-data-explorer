# 泰坦尼克号数据探索助手 - API 接口文档

**Base URL:** `http://localhost:8000`

---

## 1. 基础接口

### GET `/`
根路径，返回服务基本信息。

**响应示例：**
```json
{
  "service": "泰坦尼克号数据探索助手",
  "version": "1.0.0",
  "status": "running"
}
```

---

### GET `/api/health`
健康检查接口。

**响应：**
```json
{ "status": "healthy" }
```

---

## 2. 主要查询接口

### POST `/api/v1/query`
处理用户自然语言查询（HTTP 同步接口）。

**请求体（`UserQuery`）：**

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `session_id` | string | 否 | 会话ID，不传时自动创建 |
| `query` | string | 是 | 用户自然语言查询 |
| `history` | array | 否 | 历史对话（`[{"role": "user/assistant", "content": "..."}]`） |

**请求示例：**
```json
{
  "query": "分析一下各舱等级的生存率",
  "history": []
}
```

**响应（`AgentResponse`）：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `session_id` | string | 会话ID |
| `text_response` | string | LLM 生成的自然语言回复 |
| `artifacts` | array | 制品列表（图表/表格/指标） |
| `status` | string | `"success"` 或 `"error"` |

**制品结构：**
```json
{
  "type": "image",          // "image" | "table" | "metrics"
  "data": "base64...",      // base64 PNG 图片 或 表格数据
  "metadata": { "chart_type": "bar", ... }
}
```

**响应示例：**
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "text_response": "按舱等级分析生存率：1等舱生存率最高，约62.96%；2等舱约47.28%；3等舱最低，约24.24%。",
  "artifacts": [
    {
      "type": "image",
      "data": "iVBORw0KGgoAAAANSUhEUgAA...",
      "metadata": { "feature": "Pclass", "chart_type": "survival_analysis" }
    }
  ],
  "status": "success"
}
```

---

## 3. WebSocket 接口

### WS `/api/v1/ws`
支持流式响应的 WebSocket 接口，适合实时交互场景。

**连接建立后，服务端首先发送 session 消息：**
```json
{ "type": "session", "session_id": "550e8400-..." }
```

**客户端发送消息格式：**
```json
{
  "session_id": "550e8400-...",
  "query": "画出年龄分布直方图",
  "history": []
}
```

**服务端消息类型：**

| `type` | 说明 | 数据格式 |
|--------|------|---------|
| `session` | 会话创建 | `{ "session_id": "..." }` |
| `status` | 处理中 | `{ "status": "processing" }` |
| `result` | 最终结果 | `{ "data": { ...AgentResponse } }` |
| `artifact` | 制品（图表等） | `{ "data": { "type": "image", ... } }` |
| `error` | 错误 | `{ "error": "错误信息" }` |

---

## 4. 数据管理接口

### GET `/api/v1/session/{session_id}/dataframes`
列出会话中已加载的所有 DataFrame。

**路径参数：**
- `session_id`：会话 ID

**响应示例：**
```json
{
  "session_id": "550e8400-...",
  "dataframes": [
    {
      "df_id": "a1b2c3d4e5f6",
      "name": "titanic",
      "shape": [891, 12],
      "columns": ["PassengerId", "Survived", "Pclass", ...],
      "saved_at": "2026-03-20T23:46:00"
    }
  ]
}
```

---

### GET `/api/v1/session/{session_id}/dataframe/{df_id}/preview`
预览指定 DataFrame 的内容。

**路径参数：**
- `session_id`：会话 ID
- `df_id`：DataFrame ID

**查询参数：**
- `rows`（int，默认 `10`）：返回的预览行数

**响应示例：**
```json
{
  "df_id": "a1b2c3d4e5f6",
  "shape": [891, 12],
  "columns": ["PassengerId", "Survived", "Pclass", "Name", "Sex", "Age", ...],
  "preview": [
    { "PassengerId": 1, "Survived": 0, "Pclass": 3, "Sex": "male", "Age": 22.0, ... }
  ]
}
```

---

## 5. A2A 协议接口（Agent 间通信）

> 以下接口用于分布式部署时 Agent 间的 HTTP 通信，通常无需前端直接调用。

### POST `/a2a/message`
发送 A2A 消息给指定 Agent。

**请求体（`A2AMessage`）：**

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `task_id` | string | 否 | 任务ID（自动生成） |
| `from_agent` | string | 是 | 发送方名称 |
| `to_agent` | string | 是 | 接收方名称（`stats_agent` / `viz_agent` / `model_agent` / `data_agent`） |
| `intent` | string | 是 | 任务意图 |
| `payload` | object | 否 | 任务参数 |
| `session_context` | object | 否 | 会话上下文（需包含 `session_id`） |
| `callback_url` | string | 否 | 结果回调地址 |

**请求示例（调用 stats_agent 做统计）：**
```json
{
  "from_agent": "orchestrator",
  "to_agent": "stats_agent",
  "intent": "summary",
  "payload": { "columns": ["Age", "Fare"] },
  "session_context": { "session_id": "550e8400-...", "loaded_df_id": "a1b2c3d4e5f6" }
}
```

**响应（`A2AResult`）：**
```json
{
  "task_id": "task-uuid",
  "from_agent": "stats_agent",
  "status": "success",
  "result": {
    "stats_data": { "Age": { "mean": 29.7, "std": 14.5, ... } },
    "insight": "Age的平均值为29.70；Age的范围是0.42到80.00。"
  }
}
```

---

### POST `/a2a/result/{task_id}`
接收 Agent 处理完成的异步回调。

**路径参数：**
- `task_id`：任务 ID

**请求体（`A2AResult`）：** 同上方 A2AResult 结构。

**响应：**
```json
{ "status": "ok" }
```

---

## 6. 意图与 Agent 映射参考

| 用户自然语言示例 | 识别意图 | 路由 Agent |
|-----------------|---------|-----------|
| "统计各列的基本信息" | `summary` | stats_agent |
| "计算相关性矩阵" | `correlation` | stats_agent |
| "按性别分组统计" | `group_stats` | stats_agent |
| "画年龄分布直方图" | `plot` | viz_agent |
| "相关性热力图" | `plot` | viz_agent |
| "各舱等级生存率对比图" | `plot_survival` | viz_agent |
| "训练随机森林模型" | `train` | model_agent |
| "预测这个乘客能否生还" | `predict` | model_agent |
| "对比几个模型的效果" | `compare` | model_agent |
| "过滤出年龄大于30的男性" | `filter` | data_agent |
| "查看数据集前10行" | `preview` | data_agent |
| "给出数据清洗建议" | `clean` | data_agent |

---

## 7. 错误处理

所有接口统一错误格式：

```json
{
  "detail": "错误描述信息"
}
```

HTTP 状态码：

| 状态码 | 说明 |
|--------|------|
| 200 | 成功 |
| 404 | 资源不存在（如 DataFrame 未找到） |
| 422 | 请求参数验证失败 |
| 500 | 服务内部错误 |

---

## 8. 快速启动

```bash
# 安装依赖
pip install -r requirements.txt

# 配置环境变量（必须设置 API Key）
set DASHSCOPE_API_KEY=your_api_key_here

# 启动服务
cd c:\python\titanic\backend
python -m uvicorn app.main:app --reload --port 8000
```

服务启动后访问：
- **API 文档（Swagger）：** http://localhost:8000/docs
- **API 文档（ReDoc）：** http://localhost:8000/redoc
- **健康检查：** http://localhost:8000/api/health
