# 泰坦尼克号数据探索助手 - 后端业务架构说明

## 1. 系统概述

本系统是一个基于 **FastAPI + Multi-Agent + MCP** 架构的数据分析助手后端，支持通过自然语言对泰坦尼克号数据集进行统计分析、可视化、机器学习建模与预测。

---

## 2. 整体架构图

```
┌─────────────────────────────────────────────────────┐
│                     客户端 (Frontend)                 │
│           HTTP REST  /  WebSocket                    │
└──────────────────┬──────────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────────┐
│                  FastAPI 应用层 (main.py)              │
│  POST /api/v1/query  |  WS /api/v1/ws  |  A2A routes │
└──────────────────┬──────────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────────┐
│           Orchestrator Agent  (主控Agent)             │
│    ① 接收查询  ② 意图分类 (LLM)  ③ 分发任务            │
│    ④ 整合结果  ⑤ 生成自然语言回复 (LLM)                │
└──┬──────────┬──────────┬──────────┬─────────────────┘
   │          │          │          │
   ▼          ▼          ▼          ▼
┌─────┐  ┌─────────┐ ┌───────┐ ┌────────┐
│Data │  │  Stats  │ │  Viz  │ │ Model  │
│Agent│  │  Agent  │ │ Agent │ │ Agent  │
└──┬──┘  └────┬────┘ └───┬───┘ └───┬────┘
   │          │          │         │
   ▼          ▼          ▼         ▼
┌─────────────────────────────────────────────────────┐
│                    MCP Server 层                      │
│   PandasMCP        VizMCP          SklearnMCP        │
│  (数据操作)       (图表渲染)       (ML建模)            │
└──────────────────────┬──────────────────────────────┘
                       │
         ┌─────────────┴──────────────┐
         ▼                            ▼
  ┌─────────────┐            ┌───────────────┐
  │Session Mgr  │            │   数据存储      │
  │(Redis/内存)  │            │ titanic.csv   │
  └─────────────┘            └───────────────┘
```

---

## 3. 核心模块说明

### 3.1 API层 (`app/main.py`)

FastAPI 应用入口，提供以下接口：
- **HTTP REST**：同步查询接口 `POST /api/v1/query`
- **WebSocket**：流式响应接口 `WS /api/v1/ws`
- **A2A 路由**：Agent 间通信的 HTTP 接口（分布式部署时使用）
- **数据管理**：DataFrame 预览和列表接口

**生命周期管理：**  
应用启动时（`lifespan`）自动完成 Redis 初始化、Agent 注册、默认数据集加载。

---

### 3.2 Orchestrator Agent (`agents/orchestrator_agent.py`)

**职责：** 系统的"大脑"，协调所有子 Agent 的工作。

处理流程：
1. 调用 LLM（通义千问）对用户输入进行**意图分类**
2. 根据意图将任务通过 A2A 协议**分发**给对应的子 Agent
3. 收集子 Agent 返回结果，调用 LLM **生成**自然语言最终回复
4. 从结果中**提取制品**（图表、表格、指标）返回给客户端

**支持的意图类型：**

| 意图 | 目标 Agent | 描述 |
|------|-----------|------|
| `summary` / `statistics` | stats_agent | 统计分析 |
| `plot` / `visualization` | viz_agent | 图表生成 |
| `train` / `training` | model_agent | 模型训练 |
| `predict` | model_agent | 生存率预测 |
| `query` / `filter` | data_agent | 数据查询过滤 |
| `complex` | 多个 Agent | 复合任务 |

---

### 3.3 子 Agent 层 (`agents/`)

#### DataAgent (`data_agent.py`)
专注于数据的读取与查询，支持：
- `load`：从 CSV 加载数据
- `filter`：按自然语言条件过滤（自动转 pandas query）
- `query`：结构化查询
- `sort`：数据排序
- `preview`：数据预览
- `info`：列详情（类型、缺失值等）
- `clean`：数据质量报告与清洗建议

#### StatsAgent (`stats_agent.py`)
统计分析 Agent，支持：
- 基础统计描述、分布统计（`describe_dataframe`）
- 相关性矩阵分析
- 按分类变量分组聚合统计
- 自动生成数据洞察文本

#### VizAgent (`viz_agent.py`)
图表生成 Agent，支持：
- **直方图** (`histogram`)：连续变量分布
- **热力图** (`heatmap`)：特征相关性矩阵
- **柱状图** (`bar`)：分类变量对比
- **箱线图** (`boxplot`)：分布与异常值
- **散点图** (`scatter`)：两变量关系（含趋势线）
- **饼图** (`pie`)：占比分析
- **生存分析图** (`survival`)：特征对生存率的影响
- 智能图表类型推荐（关键词匹配）

#### ModelAgent (`model_agent.py`)
机器学习 Agent，支持：
- 训练（随机森林/逻辑回归/SVM/决策树 + 交叉验证）
- 单样本预测（含生还概率）
- 模型评估（混淆矩阵、分类报告）
- 特征重要性分析
- 多模型横向对比

---

### 3.4 MCP Server 层 (`mcp_servers/`)

MCP (Model Context Protocol) 是工具封装层，底层能力提供者。

| Server | 文件 | 提供的工具 |
|--------|------|-----------|
| PandasMCPServer | `pandas_mcp.py` | `load_csv`, `describe_dataframe`, `filter_rows`, `group_stats`, `correlation_matrix`, `missing_values`, `get_dtypes` |
| VisualizationMCPServer | `visualization_mcp.py` | `plot_histogram`, `plot_heatmap`, `plot_bar`, `plot_boxplot`, `plot_scatter`, `plot_pie`, `plot_survival_by_feature` |
| SklearnMCPServer | `sklearn_mcp.py` | `train_model`, `predict`, `evaluate_model`, `feature_importance`, `compare_models` |

所有图表工具返回 **Base64 编码的 PNG 图片**，直接嵌入 API 响应，无需文件系统落地。

---

### 3.5 A2A 通信协议 (`core/a2a_protocol.py`)

**Agent-to-Agent** 协议负责 Agent 间的消息路由。

- **本地模式**（默认）：已注册的 Agent 直接函数调用，零网络开销
- **远程模式**：未注册的 Agent 通过 HTTP 调用（分布式部署）
- 支持消息的**有序分发**和**异步回调**机制

消息结构（`A2AMessage`）：

| 字段 | 说明 |
|------|------|
| `task_id` | 唯一任务标识（UUID） |
| `from_agent` | 发送方 Agent 名称 |
| `to_agent` | 接收方 Agent 名称 |
| `intent` | 意图（如 "summary", "plot"） |
| `payload` | 任务参数（含用户查询） |
| `session_context` | 会话上下文（session_id, loaded_df_id） |

---

### 3.6 会话管理 (`core/session_manager.py`)

双模式存储：**Redis**（生产）/ **内存字典**（开发）。

**存储结构：**

| Key 格式 | 存储内容 | TTL |
|----------|---------|-----|
| `session:{session_id}` | 会话元数据、df列表、模型列表 | 24h |
| `df:{session_id}:{df_id}` | pickle 序列化的 DataFrame | 24h |
| `model:{session_id}:{model_id}` | pickle 序列化的 sklearn 模型 | 24h |

**`df_id`** 由 `MD5(session_id + name + timestamp)[:12]` 生成，是 12 位短 hash。  
`load_dataframe_by_id(df_id)` 通过模式匹配（`df:*:{df_id}`）自动定位完整 key。

---

## 4. 数据流示例

### 场景：用户请求"显示年龄分布直方图"

```
用户 ──→ POST /api/v1/query
        {"query": "显示年龄分布直方图"}
          ↓
OrchestratorAgent._classify_intent()
  LLM 返回: {"primary_intent": "plot", "target_agents": ["viz_agent"],
              "extracted_params": {"chart_type": "histogram", "column": "Age"}}
          ↓
OrchestratorAgent._dispatch_task()
  构建 A2AMessage(to_agent="viz_agent", intent="plot", ...)
          ↓
A2AProtocol.send_async_message() → 直接调用 VizAgent.process_message()
          ↓
VizAgent._handle_visualization()
  → viz_mcp_server.plot_histogram(df_id=..., column="Age")
          ↓
VisualizationMCPServer.plot_histogram()
  加载 DataFrame → 绘制 matplotlib 图 → 返回 base64 PNG
          ↓
OrchestratorAgent._generate_response() → LLM 生成文字解读
          ↓
返回 {"text_response": "...", "artifacts": [{"type": "image", "data": "base64..."}]}
```

---

## 5. 技术栈

| 层次 | 技术 |
|------|------|
| Web 框架 | FastAPI 0.x + uvicorn |
| LLM 客户端 | LangChain + 通义千问 (DashScope) |
| 数据处理 | pandas, numpy |
| 可视化 | matplotlib, seaborn |
| 机器学习 | scikit-learn, joblib |
| 会话存储 | Redis (redis-py async) / 内存 |
| 配置管理 | pydantic-settings + .env |
| 日志 | Python logging + RotatingFileHandler |

---

## 6. 配置项说明

主要环境变量（见 `.env`）：

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `DASHSCOPE_API_KEY` | — | 阿里云通义千问 API Key（必填） |
| `LLM_MODEL` | `qwen-plus` | LLM 模型名称 |
| `REDIS_HOST` | `localhost` | Redis 主机 |
| `REDIS_PORT` | `6379` | Redis 端口 |
| `REDIS_PASSWORD` | — | Redis 密码（可选） |
| `LOG_LEVEL` | `INFO` | 日志级别 |
| `DATAFRAME_STORAGE_PATH` | `./data/dataframes` | （备用文件存储路径） |

> **提示：** Redis 不可用时，系统自动降级为内存存储，适合本地开发。
