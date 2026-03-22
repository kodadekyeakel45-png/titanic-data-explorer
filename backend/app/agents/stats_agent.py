"""
统计分析 Agent

负责数据统计摘要、分组分析、相关性计算等操作。
通过 A2A 协议接收 Orchestrator 分发的任务，调用
:class:`~app.mcp_servers.pandas_mcp.PandasMCPServer` 执行计算，
最终返回带文本洞察的结构化统计结果。

支持的意图（intent）：
    - ``summary`` / ``statistics``: 基础统计描述
    - ``correlation``:             特征相关性矩阵
    - ``group_stats``:             分组聚合统计
    - 其他:                        完整统计（基础 + 缺失值 + 数据类型）
"""
import pandas as pd
from typing import Dict, Optional

from app.agents.base_agent import BaseAgent
from app.core.a2a_protocol import A2AMessage, A2AResult
from app.mcp_servers.pandas_mcp import pandas_mcp_server
from app.utils.logger import get_logger
from app.models.schemas import StatSummary  # noqa: F401 — 外部引用

logger = get_logger(__name__)


class StatsAgent(BaseAgent):
    """
    统计分析 Agent。

    功能：
    1. 基础描述性统计（均值、标准差、最大/最小值等）
    2. 缺失值分析
    3. 数据类型检测
    4. 特征相关性矩阵
    5. 分组聚合统计
    """

    AGENT_NAME = "stats_agent"

    async def process_message(self, message: A2AMessage) -> A2AResult:
        """
        处理 A2A 消息，根据 ``intent`` 路由到对应的统计方法。

        Args:
            message: 来自 Orchestrator 的 A2A 消息，
                     须包含 ``session_context.session_id``。

        Returns:
            包含统计数据和文本洞察的 :class:`~app.models.schemas.A2AResult`。
        """
        logger.info(f"[{self.AGENT_NAME}] Processing task: {message.task_id}")

        try:
            session_id = message.session_context.get("session_id")
            if not session_id:
                raise ValueError("Missing session_id in session_context")

            # 使用基类方法解析 df_id（含三级 fallback 逻辑）
            df_id = await self._resolve_df_id(
                session_id,
                context_df_id=message.session_context.get("loaded_df_id"),
            )

            intent = message.intent
            payload = message.payload

            # 根据意图路由到对应处理方法
            if intent in ("summary", "statistics"):
                result = await self._get_summary(session_id, df_id, payload)
            elif intent == "correlation":
                result = await self._get_correlation(session_id, df_id, payload)
            elif intent == "group_stats":
                result = await self._group_stats(session_id, df_id, payload)
            else:
                # 默认执行完整统计（基础 + 缺失值 + 数据类型）
                result = await self._get_full_stats(session_id, df_id)

            return A2AResult(
                task_id=message.task_id,
                from_agent=self.AGENT_NAME,
                status="success",
                result=result,
            )

        except Exception as e:
            return self._error_result(message.task_id, e)

    # ─────────────────────── 统计摘要 ──────────────────────── #

    async def _get_summary(self, session_id: str, df_id: str, params: Dict) -> Dict:
        """
        获取数据统计摘要。

        Args:
            session_id: 会话 ID（当前未使用，保留用于未来扩展）。
            df_id:      DataFrame ID。
            params:     可选参数：
                        - ``columns`` (list): 指定统计列。
                        - ``stats_type`` (str): "basic"（默认）或 "full"。
                        - ``group_by`` (str): 分组列名。

        Returns:
            dict，包含 ``stats_data``、``insight`` 和 ``metadata``。
        """
        columns = params.get("columns")
        stats_type = params.get("stats_type", "basic")
        group_by = params.get("group_by")

        result = await pandas_mcp_server.execute_tool(
            "describe_dataframe",
            {"df_id": df_id, "columns": columns, "stats_type": stats_type, "group_by": group_by},
        )

        # 生成自然语言洞察
        if stats_type == "basic":
            insight = self._generate_basic_insight(result)
        elif stats_type == "full":
            insight = self._generate_full_insight(result)
        else:
            insight = "统计完成。"

        return {
            "stats_data": result,
            "insight": insight,
            "metadata": {
                "columns":   columns,
                "group_by":  group_by,
                "timestamp": pd.Timestamp.now().isoformat(),
            },
        }

    # ─────────────────────── 相关性矩阵 ─────────────────────── #

    async def _get_correlation(self, session_id: str, df_id: str, params: Dict) -> Dict:
        """
        计算特征相关性矩阵，并找出强相关特征对（|r| > 0.5）。

        Args:
            session_id: 会话 ID。
            df_id:      DataFrame ID。
            params:     可选参数 ``columns`` (list) 指定参与计算的列。

        Returns:
            dict，包含 ``correlation_matrix``、``strong_correlations`` 和 ``insight``。
        """
        columns = params.get("columns")

        result = await pandas_mcp_server.execute_tool(
            "correlation_matrix", {"df_id": df_id, "columns": columns}
        )

        # 筛选强相关特征对
        strong_correlations = []
        if result:
            for col1, corrs in result.items():
                for col2, value in corrs.items():
                    if col1 != col2 and abs(value) > 0.5:
                        strong_correlations.append(
                            {"feature1": col1, "feature2": col2, "correlation": value}
                        )

        insight = (
            f"发现 {len(strong_correlations)} 对强相关特征（|r| > 0.5）。"
            if strong_correlations
            else "未发现明显强相关特征（|r| > 0.5 的特征对）。"
        )

        return {
            "correlation_matrix": result,
            "strong_correlations": strong_correlations,
            "insight": insight,
        }

    # ─────────────────────── 分组统计 ──────────────────────── #

    async def _group_stats(self, session_id: str, df_id: str, params: Dict) -> Dict:
        """
        按指定列分组并执行聚合统计。

        Args:
            session_id: 会话 ID。
            df_id:      DataFrame ID。
            params:     须包含 ``group_by`` (str)；
                        ``agg_funcs`` (list) 默认为 ["mean", "count"]。

        Returns:
            dict，包含 ``group_stats``、``insight`` 和 ``group_by``。
        """
        group_by = params.get("group_by")
        agg_funcs = params.get("agg_funcs", ["mean", "count"])

        result = await pandas_mcp_server.execute_tool(
            "group_stats", {"df_id": df_id, "group_by": group_by, "agg_funcs": agg_funcs}
        )

        # 对 Survived 分组时额外输出生存率洞察
        if group_by == "Survived":
            survival_rate = result.get("Survived", {}).get("mean", 0)
            insight = f"总体生存率: {survival_rate:.2%}"
        else:
            insight = f"按 {group_by} 分组统计完成。"

        return {"group_stats": result, "insight": insight, "group_by": group_by}

    # ─────────────────────── 完整统计 ──────────────────────── #

    async def _get_full_stats(self, session_id: str, df_id: str) -> Dict:
        """
        执行完整统计分析：基础描述 + 缺失值分析 + 数据类型。

        Args:
            session_id: 会话 ID（保留参数）。
            df_id:      DataFrame ID。

        Returns:
            dict，包含 ``basic_stats``、``missing_values``、``data_types`` 和 ``insight``。
        """
        basic_stats = await pandas_mcp_server.execute_tool(
            "describe_dataframe", {"df_id": df_id, "stats_type": "full"}
        )
        missing = await pandas_mcp_server.execute_tool("missing_values", {"df_id": df_id})
        dtypes = await pandas_mcp_server.execute_tool("get_dtypes", {"df_id": df_id})

        return {
            "basic_stats":    basic_stats,
            "missing_values": missing,
            "data_types":     dtypes,
            "insight":        self._generate_comprehensive_insight(basic_stats, missing),
        }

    # ──────────────────── 文本洞察生成 ─────────────────────── #

    def _generate_basic_insight(self, stats: Dict) -> str:
        """根据基础统计字典生成简短洞察（最多展示 3 个字段的均值/范围）。"""
        insights = []
        for col, stat in stats.items():
            if "mean" in stat:
                insights.append(f"{col} 均值为 {stat['mean']:.2f}")
            if "min" in stat and "max" in stat:
                insights.append(f"{col} 范围 [{stat['min']:.2f}, {stat['max']:.2f}]")
        return "；".join(insights[:3]) + "。" if insights else "统计完成。"

    def _generate_full_insight(self, stats: Dict) -> str:
        """根据完整统计字典生成摘要。"""
        return f"共分析了 {len(stats)} 个字段的完整统计信息。"

    def _generate_comprehensive_insight(self, stats: Dict, missing: Dict) -> str:
        """
        融合基础统计与缺失值分析生成综合洞察。

        Args:
            stats:   基础统计字典（字段名 → 统计值）。
            missing: 缺失值分析结果（由 pandas_mcp.missing_values 返回）。
        """
        missing_count = missing.get("total_missing", 0) if isinstance(missing, dict) else 0
        insight = f"数据集共 {len(stats)} 个字段，总缺失值 {missing_count} 个。"

        # 如果存在 Survived 列，附加生存率信息
        if "Survived" in stats:
            survival_rate = stats["Survived"].get("mean", 0)
            insight += f" 整体生存率: {survival_rate:.2%}。"

        return insight


# 单例实例，由 main.py 注册到 A2A 协议
stats_agent = StatsAgent()