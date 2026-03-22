"""
可视化 Agent

负责根据用户意图选择图表类型、调用
:class:`~app.mcp_servers.visualization_mcp.VisualizationMCPServer`
计算结构化图表数据，并附加文本洞察后返回给 Orchestrator。

**架构说明**：本 Agent 不生成任何图片，仅返回 JSON 格式的图表数据
（``chart_data``、``corr_data`` 等），由前端 Recharts 负责渲染。

支持的意图（intent）：
    - ``plot`` / ``visualization``: 通用可视化（按参数路由到具体图表）
    - ``plot_survival``:            生存率分析图
    - ``plot_correlation``:         相关性热力图
    - ``plot_distribution``:        单列分布图
    - 其他:                         智能关键词匹配后路由
"""
import pandas as pd
from typing import Dict, Any, Optional, List

from app.agents.base_agent import BaseAgent
from app.core.a2a_protocol import A2AMessage, A2AResult
from app.core.session_manager import session_manager
from app.mcp_servers.visualization_mcp import viz_mcp_server
from app.utils.logger import get_logger

logger = get_logger(__name__)


class VizAgent(BaseAgent):
    """
    可视化 Agent。

    功能：
    1. 根据用户意图（或关键词）选择合适的图表类型
    2. 调用 :class:`~app.mcp_servers.visualization_mcp.VisualizationMCPServer` 计算数据
    3. 附加文本洞察与统计摘要
    4. 对相关性热力图额外输出带 ``artifacts`` 列表的结果
    """

    AGENT_NAME = "viz_agent"

    # 支持的图表类型及说明（供前端展示或日志参考）
    SUPPORTED_CHARTS: Dict[str, str] = {
        "histogram":       "直方图 - 数值列分布",
        "heatmap":         "热力图 - 特征相关性矩阵",
        "bar":             "柱状图 - 类别计数/均值对比",
        "boxplot":         "箱线图 - 分组分布与四分位数",
        "survival":        "生存率分析图 - 各特征对生存率的影响",
        "scatter":         "散点图 - 双数值变量关系",
        "pie":             "饼图 - 类别占比",
    }

    # 用户查询关键词 → 图表类型的映射（智能路由时使用）
    _KEYWORD_CHART_MAP: Dict[str, str] = {
        "分布": "histogram", "直方图": "histogram",
        "相关性": "heatmap", "热力图": "heatmap",
        "对比": "bar", "比较": "bar", "柱状": "bar",
        "箱线": "boxplot", "异常值": "boxplot",
        "散点": "scatter", "关系": "scatter",
        "饼图": "pie", "占比": "pie",
        "生存": "survival", "存活": "survival",
    }

    def _safe_str(self, val: Any) -> Optional[str]:
        """
        安全地将可能是列表的参数值转为字符串。

        LLM 偶尔会将本应是字符串的参数输出为单元素列表，
        此方法统一处理此类边界情况。

        Args:
            val: 任意值，可能是 str、list 或 None。

        Returns:
            字符串，若输入为 None 则返回 None。
        """
        if isinstance(val, list):
            return str(val[0]) if val else None
        return str(val) if val is not None else None

    async def process_message(self, message: A2AMessage) -> A2AResult:
        """
        处理 A2A 消息，根据 ``intent`` 路由到对应的可视化方法。

        Args:
            message: 来自 Orchestrator 的 A2A 消息。

        Returns:
            包含图表数据（和可选 artifacts）的 :class:`~app.models.schemas.A2AResult`。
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

            # 意图路由
            if intent in ("plot", "visualization"):
                result = await self._handle_visualization(session_id, df_id, payload)
            elif intent == "plot_survival":
                result = await self._plot_survival_analysis(session_id, df_id, payload)
            elif intent == "plot_correlation":
                result = await self._plot_correlation(session_id, df_id, payload)
            elif intent == "plot_distribution":
                result = await self._plot_distribution(session_id, df_id, payload)
            else:
                # 未知意图：通过关键词智能匹配图表类型
                result = await self._smart_visualization(session_id, df_id, payload)

            return A2AResult(
                task_id=message.task_id,
                from_agent=self.AGENT_NAME,
                status="success",
                result=result,
            )

        except Exception as e:
            return self._error_result(message.task_id, e)

    # ─────────────────── 通用可视化路由 ─────────────────────── #

    async def _handle_visualization(self, session_id: str, df_id: str, params: Dict) -> Dict:
        """
        通用可视化入口：根据 ``chart_type`` 参数路由到具体图表方法。

        若 ``chart_type`` 为 "auto"，则调用 :meth:`_suggest_chart_type` 智能推断。
        LLM 有时将列名放在 ``columns`` 或 ``features`` 数组中，会自动兼容。

        Args:
            session_id: 会话 ID（保留参数）。
            df_id:      DataFrame ID。
            params:     Orchestrator 解析出的图表参数，可含
                        ``chart_type``、``column``、``x``、``y``、``hue`` 等。

        Returns:
            图表数据字典，附加 ``interpretation`` 字段。
        """
        chart_type = self._safe_str(params.get("chart_type", "auto"))
        column = self._safe_str(params.get("column"))
        x = self._safe_str(params.get("x") or params.get("x_axis") or params.get("group_by") or params.get("x_column"))
        y = self._safe_str(params.get("y") or params.get("y_axis") or params.get("aggregate_column") or params.get("y_column") or params.get("metric"))
        hue = self._safe_str(params.get("hue") or params.get("grouped_by"))
        title = self._safe_str(params.get("title"))

        # 兼容 LLM 将列名放在 columns/features 数组的情况
        fallback_cols: List[str] = params.get("columns") or params.get("features") or []
        if not x and not column and fallback_cols:
            x = fallback_cols[0]
            if len(fallback_cols) > 1 and not y:
                y = fallback_cols[1]
                
        # 确保 x_axis 有值
        actual_x = x or column
        if chart_type in ("bar", "boxplot", "scatter", "histogram", "pie") and not actual_x and not params.get("columns"):
             if chart_type == "auto":
                 pass
             else:
                 # 若仍然无法推断X轴，则抛出含义清晰的异常，避免pandas底层报错
                 raise ValueError("Missing required parameter for plotting: 'x' or 'column' or 'group_by' must be provided.")

        # 图表类型为 auto 时智能推断
        if chart_type == "auto":
            chart_type = await self._suggest_chart_type(df_id, column, x, y)

        query = params.get("query", "")
        # 防御性纠偏：如果大模型把“各舱生存率”强行解析成柱状图并把X轴定为 Survived
        # 此时强制将其纠偏为 survival 生存分析算法，并找到正确的分组列 x 
        if query and ("生存" in query or "存活" in query or "survival" in query.lower()):
            if "率" in query or "占比" in query or "比" in query or chart_type in ("bar", "auto"):
                if actual_x == "Survived" or not actual_x or actual_x == column:
                    chart_type = "survival"
                    if "舱" in query or "单" in query or "等" in query or "pclass" in query.lower():
                        actual_x = "Pclass"
                    elif "性别" in query or "男女" in query or "sex" in query.lower():
                        actual_x = "Sex"
                    elif "登船" in query or "港" in query or "embarked" in query.lower():
                        actual_x = "Embarked"
                    else:
                        actual_x = "Pclass"

        # LLM 输出的图表类型别名归一化（不同模型表述方式不同）
        _ALIAS_MAP = {
            "correlation_heatmap": "heatmap",
            "heatmap_correlation": "heatmap",
            "correlation":         "heatmap",
            "distribution":        "histogram",
            "hist":                "histogram",
            "scatter_plot":        "scatter",
            "bar_chart":           "bar",
            "barchart":            "bar",
            "pie_chart":           "pie",
            "box":                 "boxplot",
            "box_plot":            "boxplot",
        }
        chart_type = _ALIAS_MAP.get(chart_type, chart_type)

        # 路由到对应的 MCP 工具
        if chart_type in ("survival", "survival_analysis"):
            return await self._plot_survival_analysis(session_id, df_id, {"feature": actual_x})
            
        if chart_type == "histogram":
            result = await viz_mcp_server.execute_tool("plot_histogram", {
                "df_id": df_id, "column": actual_x,
                "bins": params.get("bins", 30), "hue": hue, "title": title,
            })
        elif chart_type == "heatmap":
            return await self._plot_correlation(session_id, df_id, {
                "columns": params.get("columns"), "title": title
            })
        elif chart_type == "bar":
            result = await viz_mcp_server.execute_tool("plot_bar", {
                "df_id": df_id, "x": actual_x,
                "y": y, "grouped_by": hue, "title": title,
            })
        elif chart_type == "boxplot":
            result = await viz_mcp_server.execute_tool("plot_boxplot", {
                "df_id": df_id, "x": x, "y": y, "title": title,
            })
        elif chart_type == "scatter":
            # 散点图需要 x 和 y 两个数值列，若缺少则智能补全或降级
            scatter_x = x or column
            scatter_y = y
            if scatter_x and not scatter_y:
                # 只有一列，尝试自动补全第二列
                df_tmp = await session_manager.load_dataframe_by_id(df_id)
                if df_tmp is not None:
                    numeric_cols = df_tmp.select_dtypes(include=["number"]).columns.tolist()
                    # 常见的有分析价值的配对列
                    preferred = ["Fare", "Age", "SibSp", "Parch", "Pclass"]
                    candidates = [c for c in preferred if c in numeric_cols and c != scatter_x]
                    if not candidates:
                        candidates = [c for c in numeric_cols if c != scatter_x]
                    if candidates:
                        scatter_y = candidates[0]
                    else:
                        # 只有一个数值列，降级为直方图
                        result = await viz_mcp_server.execute_tool("plot_histogram", {
                            "df_id": df_id, "column": scatter_x,
                            "bins": params.get("bins", 30), "hue": hue, "title": title,
                        })
                        result["interpretation"] = await self._interpret_chart(result, params)
                        return result
                if not hue and df_tmp is not None and "Survived" in df_tmp.columns:
                    hue = "Survived"
            result = await viz_mcp_server.execute_tool("plot_scatter", {
                "df_id": df_id, "x": scatter_x, "y": scatter_y, "hue": hue, "title": title,
            })
        elif chart_type == "pie":
            result = await viz_mcp_server.execute_tool("plot_pie", {
                "df_id": df_id, "column": column or x, "title": title,
            })
        else:
            raise ValueError(f"Unsupported chart type: {chart_type}")

        result["interpretation"] = await self._interpret_chart(result, params)
        return result

    # ──────────────────── 生存率分析 ─────────────────────────── #

    async def _plot_survival_analysis(self, session_id: str, df_id: str, params: Dict) -> Dict:
        """
        生成按指定特征分组的生存率分析图数据，并附加统计摘要洞察。

        Args:
            session_id: 会话 ID。
            df_id:      DataFrame ID。
            params:     可选 ``feature`` (str) 指定分组特征，默认为 "Pclass"。

        Returns:
            图表数据字典，含 ``survival_rates``（各组生存率）和 ``insight``（最高生存组描述）。
        """
        feature = self._safe_str(params.get("feature")) or "Pclass"

        result = await viz_mcp_server.execute_tool("plot_survival_by_feature", {
            "df_id": df_id,
            "feature": feature,
            "title": params.get("title", f"{feature} 对生存率的影响"),
        })

        # 附加各组生存率统计与洞察
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is not None and "Survived" in df.columns:
            survival_rates = df.groupby(feature)["Survived"].mean().to_dict()
            result["survival_rates"] = {str(k): float(v) for k, v in survival_rates.items()}

            if survival_rates:
                best_group = max(survival_rates, key=survival_rates.get)
                result["insight"] = (
                    f"{feature} 为 {best_group} 的乘客生存率最高，"
                    f"达到 {survival_rates[best_group]:.2%}。"
                )

        return result

    # ──────────────────── 相关性热力图 ─────────────────────────── #

    async def _plot_correlation(self, session_id: str, df_id: str, params: Dict) -> Dict:
        """
        计算特征相关性矩阵数据，找出强相关对，并将结果包装为前端 artifact。

        Args:
            session_id: 会话 ID。
            df_id:      DataFrame ID。
            params:     可选 ``columns`` (list) 指定参与计算的列。

        Returns:
            图表数据字典，含 ``strong_correlations``、``insight``
            和 ``artifacts`` 列表（type=heatmap_data）。
        """
        columns = params.get("columns")

        result = await viz_mcp_server.execute_tool("plot_heatmap", {
            "df_id": df_id,
            "columns": columns,
            "title": params.get("title", "特征相关性热力图"),
        })

        # 在 Python 侧计算强相关对并生成洞察
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is not None:
            df_subset = (
                df[columns].select_dtypes(include=["number"])
                if columns
                else df.select_dtypes(include=["number"])
            )
            corr_matrix = df_subset.corr()

            strong_corrs = []
            cols = corr_matrix.columns.tolist()
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    val = corr_matrix.iloc[i, j]
                    if abs(val) > 0.5:
                        strong_corrs.append({
                            "feature1":    cols[i],
                            "feature2":    cols[j],
                            "correlation": round(float(val), 3),
                            "strength":    "强正相关" if val > 0 else "强负相关",
                        })

            result["strong_correlations"] = strong_corrs
            if strong_corrs:
                top = strong_corrs[0]
                result["insight"] = (
                    f"最强相关: {top['feature1']} 与 {top['feature2']}，"
                    f"{top['strength']}（r={top['correlation']}）。"
                )

        # 将 corr_data 包装为前端可识别的 artifact（heatmap_data 类型）
        # 注意：orchestrator._extract_artifacts 会直接读取此 artifacts 列表
        if result.get("corr_data"):
            result["artifacts"] = [{
                "type": "heatmap_data",
                "data": result["corr_data"],
                "metadata": {
                    "chart_type": "heatmap",
                    "title": result["corr_data"].get("title", "特征相关性热力图"),
                },
            }]

        return result

    # ──────────────────── 单列分布图 ──────────────────────────── #

    async def _plot_distribution(self, session_id: str, df_id: str, params: Dict) -> Dict:
        """
        绘制单列分布图：数值列用直方图，分类列用柱状图。

        Args:
            session_id: 会话 ID。
            df_id:      DataFrame ID。
            params:     须包含 ``column`` (str)；
                        数值列可选 ``bins`` (int) 和 ``hue`` (str)。

        Returns:
            图表数据字典，数值列附加 ``statistics``，分类列附加 ``value_counts``。

        Raises:
            ValueError: 若 ``column`` 未指定或列名不存在。
        """
        column = self._safe_str(params.get("column"))
        if not column:
            raise ValueError("Parameter 'column' is required for distribution plot.")

        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")
        if column not in df.columns:
            raise ValueError(
                f"Column '{column}' not found. "
                f"Available columns: {df.columns.tolist()}"
            )

        if pd.api.types.is_numeric_dtype(df[column]):
            # 数值列 → 直方图，附加基础统计信息
            result = await viz_mcp_server.execute_tool("plot_histogram", {
                "df_id":  df_id,
                "column": column,
                "bins":   params.get("bins", 30),
                "hue":    params.get("hue"),
                "title":  params.get("title", f"{column} 分布"),
            })
            result["statistics"] = {
                "mean":    float(df[column].mean()),
                "median":  float(df[column].median()),
                "std":     float(df[column].std()),
                "min":     float(df[column].min()),
                "max":     float(df[column].max()),
                "missing": int(df[column].isnull().sum()),
            }
        else:
            # 分类列 → 柱状图，附加频数统计
            result = await viz_mcp_server.execute_tool("plot_bar", {
                "df_id": df_id,
                "x":     column,
                "title": params.get("title", f"{column} 分布"),
            })
            result["value_counts"] = {
                str(k): int(v) for k, v in df[column].value_counts().items()
            }

        return result

    # ──────────────────── 智能图表推断 ─────────────────────────── #

    async def _smart_visualization(self, session_id: str, df_id: str, params: Dict) -> Dict:
        """
        根据查询关键词智能选择图表类型并路由到对应方法。

        扫描 ``params["query"]`` 中的预定义关键词列表，命中第一个匹配项
        即确定图表类型；未命中时默认使用柱状图。
        同时从查询中提取 DataFrame 列名作为图表参数。

        Args:
            session_id: 会话 ID。
            df_id:      DataFrame ID。
            params:     须包含 ``query`` (str)。

        Returns:
            智能路由后的图表数据字典。
        """
        query = params.get("query", "")
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")

        # 关键词匹配选择图表类型
        chart_type = "bar"  # 默认
        for keyword, ct in self._KEYWORD_CHART_MAP.items():
            if keyword in query:
                chart_type = ct
                break

        # 从查询中提取 DataFrame 中存在的列名
        mentioned = [col for col in df.columns if col.lower() in query.lower()]

        # 根据图表类型路由
        if chart_type == "survival":
            feature = mentioned[0] if mentioned else "Pclass"
            return await self._plot_survival_analysis(session_id, df_id, {"feature": feature})

        if chart_type == "heatmap":
            return await self._plot_correlation(
                session_id, df_id, {"columns": mentioned or None}
            )

        if chart_type == "histogram":
            col = mentioned[0] if mentioned else "Age"
            return await self._plot_distribution(session_id, df_id, {"column": col})

        if chart_type == "boxplot":
            x = mentioned[0] if len(mentioned) > 0 else "Pclass"
            y = mentioned[1] if len(mentioned) > 1 else "Age"
            return await self._handle_visualization(
                session_id, df_id, {"chart_type": "boxplot", "x": x, "y": y}
            )

        if chart_type == "scatter":
            x = mentioned[0] if len(mentioned) > 0 else "Age"
            y = mentioned[1] if len(mentioned) > 1 else "Fare"
            hue = "Survived" if "Survived" in df.columns else None
            return await self._handle_visualization(
                session_id, df_id, {"chart_type": "scatter", "x": x, "y": y, "hue": hue}
            )

        # 默认：柱状图
        x = mentioned[0] if mentioned else "Pclass"
        return await self._handle_visualization(
            session_id, df_id, {"chart_type": "bar", "x": x, "y": params.get("y")}
        )

    # ──────────────────── 辅助方法 ─────────────────────────────── #

    async def _suggest_chart_type(
        self,
        df_id: str,
        column: Optional[str] = None,
        x: Optional[str] = None,
        y: Optional[str] = None,
    ) -> str:
        """
        根据列类型推断最合适的图表类型。

        推断规则：
        - 同时有 x 和 y：两个数值列 → scatter，否则 → bar
        - 只有 column：数值列 → histogram，分类列 → pie
        - 无列信息：→ heatmap（相关性矩阵）

        Args:
            df_id:  DataFrame ID。
            column: 单列参数。
            x:      X 轴列名。
            y:      Y 轴列名。

        Returns:
            推断出的图表类型字符串。
        """
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            return "bar"

        if x and y and x in df.columns and y in df.columns:
            if pd.api.types.is_numeric_dtype(df[x]) and pd.api.types.is_numeric_dtype(df[y]):
                return "scatter"
            return "bar"

        if column and column in df.columns:
            return "histogram" if pd.api.types.is_numeric_dtype(df[column]) else "pie"

        return "heatmap"

    async def _interpret_chart(self, chart_result: Dict, params: Dict) -> str:
        """
        根据图表类型生成通用文本解读。

        Args:
            chart_result: MCP Server 返回的图表数据字典（含 ``chart_type``）。
            params:       原始请求参数（用于扩展特定解读，当前未使用）。

        Returns:
            图表解读字符串；若结果已含 ``insight`` 字段则将其追加到通用解读后。
        """
        chart_type = chart_result.get("chart_type", "unknown")
        base_interpretations = {
            "histogram":        "直方图展示了数据的分布情况，可观察集中趋势和离散程度。",
            "heatmap":          "热力图展示了特征间的 Pearson 相关系数，颜色越深相关性越强。",
            "bar":              "柱状图展示了不同类别的对比，可直观看出各组差异。",
            "boxplot":          "箱线图展示了各组的中位数、四分位数及潜在异常值。",
            "survival_analysis": "生存率分析图展示了不同特征对生存率的影响，有助于找出关键因素。",
            "scatter":          "散点图展示了两个数值变量的关系，可判断是否存在线性相关。",
            "pie":              "饼图展示了各类别的占比，直观反映构成比例。",
        }
        base = base_interpretations.get(chart_type, "图表已生成。")
        if "insight" in chart_result:
            return f"{base} {chart_result['insight']}"
        return base


# 单例实例，由 main.py 注册到 A2A 协议
viz_agent = VizAgent()