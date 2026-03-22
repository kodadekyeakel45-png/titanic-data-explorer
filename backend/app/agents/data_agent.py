"""
数据管理 Agent

负责数据加载、预览、过滤、排序、信息查询和清洗建议等操作。
通过 A2A 协议接收 Orchestrator 分发的任务，
直接对 DataFrame 执行操作或调用
:class:`~app.mcp_servers.pandas_mcp.PandasMCPServer`。

支持的意图（intent）：
    - ``load`` / ``加载``:   加载 CSV 文件到会话
    - ``filter`` / ``过滤``: 按条件过滤行（支持自然语言转 pandas query）
    - ``query`` / ``查询``:  结构化查询与预览
    - ``sort`` / ``排序``:   按列排序
    - ``preview`` / ``预览``: 数据预览（前 N 行）
    - ``info`` / ``信息``:   列级详细信息（类型、缺失值、统计等）
    - ``clean`` / ``清洗``:  数据质量评估与清洗建议
    - 其他:                  默认执行数据预览
"""
import re
import pandas as pd
import numpy as np
from typing import Dict, List, Optional

from app.agents.base_agent import BaseAgent
from app.core.a2a_protocol import A2AMessage, A2AResult
from app.core.session_manager import session_manager
from app.mcp_servers.pandas_mcp import pandas_mcp_server
from app.utils.logger import get_logger

logger = get_logger(__name__)


class DataAgent(BaseAgent):
    """
    数据管理 Agent。

    功能：
    1. 数据加载（CSV）与预览
    2. 自然语言条件过滤
    3. 结构化查询（指定列、条件、分页）
    4. 数据排序
    5. 数据质量检查与清洗建议
    """

    AGENT_NAME = "data_agent"

    # 默认数据集文件名（用于 load 意图未指定路径时）
    DEFAULT_DATASET = "./data/titanic_cleaned.csv"

    async def process_message(self, message: A2AMessage) -> A2AResult:
        """
        处理 A2A 消息，根据 ``intent`` 路由到对应的数据操作方法。

        Args:
            message: 来自 Orchestrator 的 A2A 消息。

        Returns:
            包含数据操作结果的 :class:`~app.models.schemas.A2AResult`。
        """
        logger.info(f"[{self.AGENT_NAME}] Processing task: {message.task_id}")

        try:
            session_id = message.session_context.get("session_id")
            if not session_id:
                raise ValueError("Missing session_id in session_context")

            intent = message.intent
            payload = message.payload

            # load 意图不需要预先 resolve df_id，由 _load_data 内部处理
            if intent in ("load", "加载"):
                result = await self._load_data(session_id, payload)
            else:
                # 其他意图需要先确保有可用的 df_id
                df_id = await self._resolve_df_id(
                    session_id,
                    context_df_id=message.session_context.get("loaded_df_id"),
                )
                if intent in ("filter", "过滤"):
                    result = await self._filter_data(session_id, df_id, payload)
                elif intent in ("query", "查询"):
                    result = await self._query_data(session_id, df_id, payload)
                elif intent in ("sort", "排序"):
                    result = await self._sort_data(session_id, df_id, payload)
                elif intent in ("preview", "预览"):
                    result = await self._preview_data(df_id, payload)
                elif intent in ("info", "信息"):
                    result = await self._get_data_info(df_id)
                elif intent in ("clean", "清洗"):
                    result = await self._get_cleaning_suggestions(df_id)
                else:
                    result = await self._preview_data(df_id, payload)

            return A2AResult(
                task_id=message.task_id,
                from_agent=self.AGENT_NAME,
                status="success",
                result=result,
            )

        except Exception as e:
            return self._error_result(message.task_id, e)

    # ───────────────── 数据加载 ──────────────────────────────── #

    async def _load_data(self, session_id: str, params: Dict) -> Dict:
        """
        加载 CSV 文件到当前会话。

        若未指定 ``path``，则使用默认数据集路径。
        加载成功后自动将 df_id 绑定到会话。

        Args:
            session_id: 会话 ID。
            params:     可选 ``path`` (str) 指定文件路径。

        Returns:
            dict，包含 df_id、shape、columns、preview 及 overview 摘要文本。
        """
        path = params.get("path", self.DEFAULT_DATASET)
        result = await pandas_mcp_server.execute_tool(
            "load_csv", {"path": path, "session_id": session_id}
        )

        df_id = result["df_id"]
        await session_manager.set_current_df(session_id, df_id)
        result["overview"] = self._generate_data_overview(result)
        return result

    # ───────────────── 数据过滤 ──────────────────────────────── #

    async def _filter_data(self, session_id: str, df_id: str, params: Dict) -> Dict:
        """
        按条件过滤行。

        自然语言条件通过 :meth:`_nl_to_query_condition` 转换为 pandas query 字符串。

        Args:
            session_id: 会话 ID。
            df_id:      DataFrame ID。
            params:     须包含 ``condition`` (str) 过滤条件（支持自然语言）。

        Returns:
            dict，包含过滤后 df_id、形状信息、预览数据及文本解读。
        """
        condition = params.get("condition", "")
        query_condition = self._nl_to_query_condition(condition)

        result = await pandas_mcp_server.execute_tool(
            "filter_rows", {"df_id": df_id, "condition": query_condition}
        )
        result["interpretation"] = (
            f"过滤条件：{condition}，筛选出 {result['filtered_count']} 条记录，"
            f"占总数据的 {result['filtered_count'] / result['original_shape'][0]:.2%}。"
        )
        return result

    # ───────────────── 结构化查询 ─────────────────────────────── #

    async def _query_data(self, session_id: str, df_id: str, params: Dict) -> Dict:
        """
        执行结构化查询：指定列 + 条件过滤 + 数量限制。

        Args:
            session_id: 会话 ID（保留参数）。
            df_id:      DataFrame ID。
            params:     可含 ``columns`` (list)、``conditions`` (dict)、
                        ``limit`` (int, 默认 10)。

        Returns:
            dict，包含匹配总数、预览数据和列名列表。
        """
        columns: List[str] = params.get("columns", [])
        conditions: Dict = params.get("conditions", {})
        limit: int = params.get("limit", 10)

        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")

        result_df = df[columns].copy() if columns else df.copy()

        # 应用过滤条件（精确匹配数值，模糊匹配字符串）
        for col, value in conditions.items():
            if col not in result_df.columns:
                continue
            if isinstance(value, (int, float)):
                result_df = result_df[result_df[col] == value]
            elif isinstance(value, str):
                result_df = result_df[
                    result_df[col].astype(str).str.contains(value, case=False, na=False)
                ]

        return {
            "query_type":    params.get("query_type", "simple"),
            "conditions":    conditions,
            "total_matches": len(result_df),
            "preview":       result_df.head(limit).to_dict(orient="records"),
            "columns":       result_df.columns.tolist() if len(result_df) > 0 else [],
        }

    # ───────────────── 数据排序 ──────────────────────────────── #

    async def _sort_data(self, session_id: str, df_id: str, params: Dict) -> Dict:
        """
        按指定列对 DataFrame 排序，并将结果保存为新 DataFrame。

        Args:
            session_id: 会话 ID。
            df_id:      DataFrame ID。
            params:     ``by`` (str|list) 排序列，``ascending`` (bool) 排序方向。

        Returns:
            dict，包含新 df_id、排序字段、预览数据及总行数。
        """
        by = params.get("by", [])
        ascending: bool = params.get("ascending", True)

        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")

        # 若未指定排序列，默认使用第一列
        if not by:
            by = df.columns[0]

        sorted_df = df.sort_values(by=by, ascending=ascending)
        new_df_id = await session_manager.save_dataframe(
            session_id, sorted_df, f"sorted_by_{by}"
        )

        return {
            "df_id":      new_df_id,
            "sorted_by":  by,
            "ascending":  ascending,
            "preview":    sorted_df.head(10).to_dict(orient="records"),
            "total_rows": len(sorted_df),
        }

    # ───────────────── 数据预览 ──────────────────────────────── #

    async def _preview_data(self, df_id: str, params: Dict) -> Dict:
        """
        预览 DataFrame 前 N 行，同时返回基本信息。

        Args:
            df_id:  DataFrame ID。
            params: 可选 ``rows`` (int, 默认 10) 指定预览行数。

        Returns:
            dict，包含 df_id、shape、columns、dtypes、preview 和 missing_values。
        """
        rows: int = params.get("rows", 10)
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")

        return {
            "df_id":         df_id,
            "shape":         list(df.shape),
            "columns":       df.columns.tolist(),
            "dtypes":        {col: str(dtype) for col, dtype in df.dtypes.items()},
            "preview":       df.head(rows).to_dict(orient="records"),
            "missing_values": df.isnull().sum().to_dict(),
            "memory_usage":  int(df.memory_usage(deep=True).sum()),
        }

    # ───────────────── 列级信息 ───────────────────────────────── #

    async def _get_data_info(self, df_id: str) -> Dict:
        """
        获取各列的详细信息：类型、非空数、缺失率、数值列的统计、分类列的频数。

        Args:
            df_id: DataFrame ID。

        Returns:
            dict，包含 df_id、总行/列数、内存占用和 columns 列表。
        """
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")

        info: Dict = {
            "df_id":         df_id,
            "total_rows":    len(df),
            "total_columns": len(df.columns),
            "memory_usage":  f"{df.memory_usage(deep=True).sum() / 1024:.2f} KB",
            "columns":       [],
        }

        for col in df.columns:
            col_info: Dict = {
                "name":            col,
                "type":            str(df[col].dtype),
                "non_null":        int(df[col].count()),
                "null_count":      int(df[col].isnull().sum()),
                "null_percentage": round(df[col].isnull().sum() / len(df) * 100, 2),
            }

            if pd.api.types.is_numeric_dtype(df[col]):
                # 数值列：附加统计量（安全处理 NaN）
                col_info.update({
                    "min":  float(df[col].min()) if not pd.isna(df[col].min()) else None,
                    "max":  float(df[col].max()) if not pd.isna(df[col].max()) else None,
                    "mean": float(df[col].mean()) if not pd.isna(df[col].mean()) else None,
                    "std":  float(df[col].std()) if not pd.isna(df[col].std()) else None,
                })
            elif pd.api.types.is_object_dtype(df[col]):
                # 分类列：附加唯一值数量与高频值
                col_info["unique_values"] = int(df[col].nunique())
                col_info["top_values"] = {
                    str(k): int(v)
                    for k, v in df[col].value_counts().head(3).items()
                }

            info["columns"].append(col_info)

        return info

    # ───────────────── 数据清洗建议 ──────────────────────────── #

    async def _get_cleaning_suggestions(self, df_id: str) -> Dict:
        """
        扫描 DataFrame，输出缺失值、异常值和类型编码建议，并给出数据质量分数。

        异常值判定使用 IQR 方法（仅对异常率 > 1% 的列报告）。

        Args:
            df_id: DataFrame ID。

        Returns:
            dict，包含 ``total_suggestions``、``suggestions`` 列表
            和 ``data_quality_score`` (0-100)。
        """
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")

        suggestions: List[Dict] = []

        # ① 缺失值检查
        for col in df.columns[df.isnull().any()]:
            cnt = int(df[col].isnull().sum())
            pct = cnt / len(df) * 100
            if pct > 0:
                suggestions.append({
                    "type":       "missing_values",
                    "column":     col,
                    "count":      cnt,
                    "percentage": round(pct, 2),
                    "suggestion": f"列 '{col}' 有 {cnt} 个缺失值（{pct:.1f}%），建议填充或删除。",
                })

        # ② 异常值检查（IQR 方法，仅对数值列）
        for col in df.select_dtypes(include=[np.number]).columns:
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            outliers = df[(df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)][col]
            if len(outliers) > 0:
                pct = len(outliers) / len(df) * 100
                if pct > 1:  # 仅报告异常率超过 1% 的列
                    suggestions.append({
                        "type":       "outliers",
                        "column":     col,
                        "count":      int(len(outliers)),
                        "percentage": round(pct, 2),
                        "suggestion": (
                            f"列 '{col}' 有 {len(outliers)} 个异常值（{pct:.1f}%），"
                            "建议检查或处理。"
                        ),
                    })

        # ③ 编码建议（分类列）
        for col in df.select_dtypes(include=["object"]).columns:
            unique = df[col].nunique()
            if unique == 2:
                suggestions.append({
                    "type":       "binary",
                    "column":     col,
                    "suggestion": f"列 '{col}' 是二分类变量，可直接用于模型训练。",
                })
            elif 2 < unique < 10:
                suggestions.append({
                    "type":          "categorical",
                    "column":        col,
                    "unique_values": int(unique),
                    "suggestion":    (
                        f"列 '{col}' 是分类变量（{unique} 个类别），"
                        "建议进行独热编码（One-Hot Encoding）。"
                    ),
                })

        return {
            "total_suggestions":  len(suggestions),
            "suggestions":        suggestions,
            "data_quality_score": self._calculate_data_quality_score(df, suggestions),
        }

    # ───────────────── 辅助方法 ──────────────────────────────── #

    def _calculate_data_quality_score(self, df: pd.DataFrame, suggestions: List[Dict]) -> float:
        """
        基于缺失值和异常值惩罚计算数据质量分数（0-100）。

        计算规则：
        - 基础分 100；
        - 缺失值扣分上限 30（按各列缺失率累计）；
        - 异常值扣分上限 20（按各列异常率累计）；
        - 完整性补偿最多 +10。

        Args:
            df:          待评估的 DataFrame。
            suggestions: 由 :meth:`_get_cleaning_suggestions` 生成的建议列表。

        Returns:
            四舍五入到一位小数的质量分数，范围 [0, 100]。
        """
        base = 100.0
        missing_penalty = sum(
            s.get("percentage", 0) for s in suggestions if s["type"] == "missing_values"
        )
        outlier_penalty = sum(
            s.get("percentage", 0) for s in suggestions if s["type"] == "outliers"
        )
        completeness = 1 - df.isnull().sum().sum() / df.size
        score = base - min(missing_penalty, 30) - min(outlier_penalty, 20) + completeness * 10
        return max(0.0, min(100.0, round(score, 1)))

    def _nl_to_query_condition(self, nl_condition: str) -> str:
        """
        将常见自然语言过滤条件转换为 pandas ``DataFrame.query()`` 字符串。

        支持中文口语化表达，如「男性」、「年龄大于30」、「头等舱」等。
        未能匹配任何规则时原样返回，由 pandas query 自行解析。

        Args:
            nl_condition: 自然语言过滤条件字符串。

        Returns:
            转换后的 pandas query 条件字符串。
        """
        replacements = {
            r"年龄大于\s*(\d+)": r"Age > \1",
            r"年龄小于\s*(\d+)": r"Age < \1",
            r"票价高于\s*(\d+)": r"Fare > \1",
            r"票价低于\s*(\d+)": r"Fare < \1",
            r"大于\s*(\d+)":     r"> \1",
            r"小于\s*(\d+)":     r"< \1",
            r"男性":             'Sex == "male"',
            r"女性":             'Sex == "female"',
            r"生还":             "Survived == 1",
            r"未生还":           "Survived == 0",
            r"头等舱":           "Pclass == 1",
            r"二等舱":           "Pclass == 2",
            r"三等舱":           "Pclass == 3",
            r"和":              " and ",
            r"或":              " or ",
        }
        condition = nl_condition
        for pattern, replacement in replacements.items():
            condition = re.sub(pattern, replacement, condition, flags=re.IGNORECASE)
        return condition

    def _generate_data_overview(self, load_result: Dict) -> str:
        """
        基于加载结果生成简短的数据集概览文本。

        Args:
            load_result: :meth:`_load_data` 的返回值。

        Returns:
            一段描述数据集规模和重要列的中文字符串。
        """
        shape = load_result.get("shape", [0, 0])
        columns = load_result.get("columns", [])
        overview = f"数据集包含 {shape[0]} 行、{shape[1]} 列。"
        if "Survived" in columns:
            overview += " 目标变量为 Survived（生存情况）。"
        if "Age" in columns:
            overview += " 包含乘客年龄信息。"
        if "Fare" in columns:
            overview += " 包含票价信息。"
        return overview


# 单例实例，由 main.py 注册到 A2A 协议
data_agent = DataAgent()