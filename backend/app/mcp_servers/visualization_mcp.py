"""
可视化 MCP Server - 图表数据计算工具集

本模块负责从 DataFrame 中计算各类图表所需的结构化数据，
并将其以 JSON 可序列化的格式返回，由前端（Recharts）负责渲染。

支持的图表类型：
    - histogram      直方图（数值列分布）
    - heatmap        热力图（特征相关性矩阵）
    - bar            柱状图（计数或均值对比）
    - boxplot        箱线图（分组分布 & 四分位数）
    - survival       生存率分析柱状图
    - scatter        散点图（双数值变量关系）
    - pie            饼图（类别占比）

返回格式约定（所有工具均遵循）：
    {
        "chart_type": str,           # 图表类型标识
        "chart_data": list[dict],    # 前端 Recharts data 数组（heatmap 除外）
        "metadata": dict             # 图表元信息（标题、轴标签等）
    }
    热力图额外返回 "corr_data"：
    {
        "corr_data": {
            "columns": list[str],
            "matrix":  list[list[float]],
            "title":   str
        }
    }
"""
import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any

from app.core.session_manager import session_manager
from app.utils.logger import get_logger

logger = get_logger(__name__)


class VisualizationMCPServer:
    """
    可视化 MCP Server。

    所有方法均为异步，接收 ``df_id`` 从会话中加载 DataFrame，
    计算图表数据后返回结构化字典，不生成任何图片文件。
    由 :class:`~app.agents.viz_agent.VizAgent` 统一调用。
    """

    def __init__(self):
        # 注册工具名称到方法的映射，方便 execute_tool 统一分发
        self.tools: Dict[str, Any] = {
            "plot_histogram":          self.plot_histogram,
            "plot_heatmap":            self.plot_heatmap,
            "plot_bar":                self.plot_bar,
            "plot_boxplot":            self.plot_boxplot,
            "plot_survival_by_feature": self.plot_survival_by_feature,
            "plot_scatter":            self.plot_scatter,
            "plot_pie":                self.plot_pie,
        }

    async def execute_tool(self, tool_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        统一工具入口，根据 ``tool_name`` 分发到对应的计算方法。

        Args:
            tool_name: 工具名称，须在 ``self.tools`` 中注册。
            params:    透传到具体工具的关键字参数字典。

        Returns:
            包含 ``chart_type``、``chart_data``（或 ``corr_data``）
            和 ``metadata`` 的结果字典。

        Raises:
            ValueError: 若 ``tool_name`` 未注册。
        """
        if tool_name not in self.tools:
            raise ValueError(f"Unknown visualization tool: {tool_name}")

        logger.info(f"Executing visualization tool: {tool_name}")
        return await self.tools[tool_name](**params)

    # ─────────────────────────────── 直方图 ────────────────────────────── #

    async def plot_histogram(
        self,
        df_id: str,
        column: str,
        bins: int = 30,
        hue: Optional[str] = None,
        title: Optional[str] = None,
    ) -> Dict:
        """
        计算指定数值列的直方图频数数据。

        支持按 ``hue`` 列分组，此时每个区间会包含各组的频数字段。

        Args:
            df_id:  DataFrame ID（由 session_manager 管理）。
            column: 用于绘制直方图的数值列名。
            bins:   分箱数量，默认 30。
            hue:    可选的分组列名（分类列）。
            title:  图表标题，默认为 ``{column}分布直方图``。

        Returns:
            dict，包含：
            - ``chart_data``: list[dict]，每项形如
              ``{"name": "20-30", "count": 45}``（无分组）或
              ``{"name": "20-30", "0": 10, "1": 35}``（按生存分组）；
            - ``chart_type``: "histogram"；
            - ``metadata``: 包含 column、bins、hue、title。
        """
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")
        if column not in df.columns:
            raise ValueError(f"Column not found: {column}")

        all_data = df[column].dropna()
        if len(all_data) == 0:
            return {
                "chart_data": [],
                "chart_type": "histogram",
                "metadata": {"error": "No valid data in column", "column": column},
            }

        counts, edges = np.histogram(all_data, bins=bins)

        # 整数列（如 Age、PClass）以整数格式显示区间端点
        is_integer_col = (
            column.lower() in {"age", "sibsp", "parch", "pclass"}
            or pd.api.types.is_integer_dtype(df[column])
        )

        def _fmt(val: float) -> str:
            return str(int(round(val))) if is_integer_col else f"{val:.1f}"

        chart_data: List[Dict] = []

        if hue and hue in df.columns:
            # 分组直方图：每个区间包含各分组的独立频数
            hue_values = df[hue].dropna().unique()
            for i in range(len(counts)):
                item: Dict[str, Any] = {"name": f"{_fmt(edges[i])}-{_fmt(edges[i+1])}"}
                for hv in hue_values:
                    item[str(hv)] = 0
                chart_data.append(item)
            for hv in hue_values:
                subset = df[df[hue] == hv][column].dropna()
                sub_counts, _ = np.histogram(subset, bins=edges)
                for i, cnt in enumerate(sub_counts):
                    chart_data[i][str(hv)] = int(cnt)
        else:
            # 普通直方图
            chart_data = [
                {"name": f"{_fmt(edges[i])}-{_fmt(edges[i+1])}", "count": int(counts[i])}
                for i in range(len(counts))
            ]

        return {
            "chart_data": chart_data,
            "chart_type": "histogram",
            "metadata": {
                "column": column,
                "bins": bins,
                "hue": hue,
                "title": title or f"{column}分布直方图",
            },
        }

    # ─────────────────────────────── 热力图 ────────────────────────────── #

    async def plot_heatmap(
        self,
        df_id: str,
        columns: Optional[List[str]] = None,
        title: Optional[str] = None,
    ) -> Dict:
        """
        计算数值列之间的 Pearson 相关系数矩阵。

        Args:
            df_id:   DataFrame ID。
            columns: 可选，指定参与计算的列名列表；默认取所有数值列。
            title:   图表标题，默认为「特征相关性热力图」。

        Returns:
            dict，包含：
            - ``corr_data``: dict，结构为
              ``{"columns": [...], "matrix": [[...], ...], "title": str}``，
              供前端渲染热力网格；
            - ``chart_type``: "heatmap"；
            - ``metadata``: 包含 columns、title。
        """
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")

        # 过滤出数值列
        if columns:
            df_subset = df[columns].select_dtypes(include=[np.number])
        else:
            df_subset = df.select_dtypes(include=[np.number])

        corr_matrix = df_subset.corr()
        col_names = corr_matrix.columns.tolist()

        # 构造结构化相关矩阵数据，矩阵值保留 2 位小数
        corr_data = {
            "columns": col_names,
            "matrix": [
                [round(float(corr_matrix.iloc[i, j]), 2) for j in range(len(col_names))]
                for i in range(len(col_names))
            ],
            "title": title or "特征相关性热力图",
        }

        return {
            "chart_type": "heatmap",
            "corr_data": corr_data,
            "metadata": {
                "columns": col_names,
                "title": title or "特征相关性热力图",
            },
        }

    # ─────────────────────────────── 柱状图 ────────────────────────────── #

    async def plot_bar(
        self,
        df_id: str,
        x: str,
        y: Optional[str] = None,
        grouped_by: Optional[str] = None,
        title: Optional[str] = None,
    ) -> Dict:
        """
        计算柱状图数据。

        - 若 ``y`` 为 None：计算 ``x`` 各类别的频数。
        - 若 ``y`` 不为 None：计算 ``x`` 各类别的 ``y`` 均值。
        - 若同时指定 ``grouped_by``：在 ``x`` 分组基础上再按 ``grouped_by`` 细分。

        Args:
            df_id:      DataFrame ID。
            x:          X 轴（分类列）。
            y:          Y 轴（数值列），为 None 时绘制计数图。
            grouped_by: 二级分组列（可选）。
            title:      图表标题。

        Returns:
            dict，包含：
            - ``chart_data``: list[dict]，每项含 ``name`` 字段及对应数值字段；
            - ``chart_type``: "bar"；
            - ``metadata``: 包含 x_axis、y_axis、grouped_by、title。
        """
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")

        chart_data: List[Dict] = []

        if y is None:
            # —— 计数模式 ——
            if grouped_by:
                # 双维度交叉计数（unstacked）
                data = df.groupby([x, grouped_by]).size().unstack(fill_value=0)
                for idx, row in data.iterrows():
                    item: Dict[str, Any] = {"name": str(idx)}
                    for col in data.columns:
                        item[str(col)] = int(row[col])
                    chart_data.append(item)
            else:
                counts = df[x].value_counts().sort_index()
                chart_data = [{"name": str(k), "value": int(v)} for k, v in counts.items()]
        else:
            # —— 均值模式 ——
            if grouped_by:
                data = df.groupby([x, grouped_by])[y].mean().unstack()
                data = data.round(4)
                for idx, row in data.iterrows():
                    item = {"name": str(idx)}
                    for col in data.columns:
                        item[str(col)] = float(row[col]) if not pd.isna(row[col]) else 0
                    chart_data.append(item)
            else:
                means = df.groupby(x)[y].mean().sort_index().round(4)
                chart_data = [
                    {"name": str(k), "value": float(v) if not pd.isna(v) else 0}
                    for k, v in means.items()
                ]

        return {
            "chart_data": chart_data,
            "chart_type": "bar",
            "metadata": {
                "x_axis": x,
                "y_axis": y or "Count",
                "grouped_by": grouped_by,
                "title": title or f"{x}分布柱状图",
            },
        }

    # ─────────────────────────────── 箱线图 ────────────────────────────── #

    async def plot_boxplot(
        self,
        df_id: str,
        x: str,
        y: str,
        title: Optional[str] = None,
    ) -> Dict:
        """
        计算箱线图的分位数统计数据。

        按 ``x`` 分组，计算 ``y`` 的 min / Q1 / median / Q3 / max，
        返回的数据结构与 Recharts ComposedChart 兼容。

        Args:
            df_id:  DataFrame ID。
            x:      分组列（分类列）。
            y:      数值列。
            title:  图表标题。

        Returns:
            dict，包含：
            - ``chart_data``: list[dict]，每项含
              ``{name, min, q1, median, q3, max, outliers}``；
            - ``chart_type``: "boxplot"；
            - ``metadata``: 包含 x、y、title。
        """
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")

        chart_data: List[Dict] = []
        plot_df = df[[x, y]].dropna()

        for name, group in plot_df.groupby(x)[y]:
            if len(group) == 0:
                continue
            chart_data.append({
                "name":    str(name),
                "min":     float(group.min()),
                "q1":      float(group.quantile(0.25)),
                "median":  float(group.median()),
                "q3":      float(group.quantile(0.75)),
                "max":     float(group.max()),
                # 简化处理：暂不计算离群点，前端可按需展示
                "outliers": [],
            })

        return {
            "chart_data": chart_data,
            "chart_type": "boxplot",
            "metadata": {
                "x":     x,
                "y":     y,
                "title": title or f"{y}按{x}分组箱线图",
            },
        }

    # ──────────────────────────── 生存率分析 ─────────────────────────── #

    async def plot_survival_by_feature(
        self,
        df_id: str,
        feature: str,
        title: Optional[str] = None,
    ) -> Dict:
        """
        计算按指定特征分组的生存率及样本数量。

        要求 DataFrame 中存在 ``Survived`` 列（0/1 编码）。

        Args:
            df_id:   DataFrame ID。
            feature: 用于分组的特征列名。
            title:   图表标题。

        Returns:
            dict，包含：
            - ``chart_data``: list[dict]，每项含
              ``{name, survival_rate, count}``；
            - ``chart_type``: "survival_analysis"；
            - ``metadata``: 包含 feature、title。
        """
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")
        if "Survived" not in df.columns:
            raise ValueError("Survived column not found in DataFrame")

        survival_rate = df.groupby(feature)["Survived"].mean()
        counts = df[feature].value_counts()

        chart_data = [
            {
                "name":          str(name),
                "survival_rate": round(float(survival_rate[name]), 4),
                "count":         int(counts[name]),
            }
            for name in survival_rate.index
        ]

        return {
            "chart_data": chart_data,
            "chart_type": "survival_analysis",
            "metadata": {
                "feature": feature,
                "title":   title or f"{feature}生存分析",
            },
        }

    # ─────────────────────────────── 散点图 ────────────────────────────── #

    async def plot_scatter(
        self,
        df_id: str,
        x: str,
        y: str,
        hue: Optional[str] = None,
        title: Optional[str] = None,
    ) -> Dict:
        """
        提取散点图所需的坐标点数据。

        数据量超过 1000 时随机采样，避免前端渲染压力过大。

        Args:
            df_id: DataFrame ID。
            x:     X 轴数值列。
            y:     Y 轴数值列。
            hue:   颜色分组列（可选）。
            title: 图表标题。

        Returns:
            dict，包含：
            - ``chart_data``: list[dict]，每项含
              ``{x_val, y_val}``（无分组）或额外 ``hue`` 字段；
            - ``chart_type``: "scatter"；
            - ``metadata``: 包含 x、y、hue、title。
        """
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")
        if not x or not y:
            raise ValueError(
                f"Scatter plot requires both 'x' and 'y' columns, got x={x!r}, y={y!r}"
            )
        if x not in df.columns:
            raise ValueError(f"Column '{x}' not found in DataFrame")
        if y not in df.columns:
            raise ValueError(f"Column '{y}' not found in DataFrame")

        use_cols = [x, y]
        if hue and hue in df.columns:
            use_cols.append(hue)

        plot_df = df[use_cols].dropna()

        # 超出阈值时随机采样，提升前端渲染性能
        MAX_POINTS = 1000
        if len(plot_df) > MAX_POINTS:
            plot_df = plot_df.sample(MAX_POINTS, random_state=42)

        chart_data: List[Dict] = []
        for _, row in plot_df.iterrows():
            item: Dict[str, Any] = {x: float(row[x]), y: float(row[y])}
            if hue:
                item["hue"] = str(row[hue])
            chart_data.append(item)

        return {
            "chart_data": chart_data,
            "chart_type": "scatter",
            "metadata": {
                "x":     x,
                "y":     y,
                "hue":   hue,
                "title": title or f"{x} vs {y} 散点图",
            },
        }

    # ─────────────────────────────── 饼图 ──────────────────────────────── #

    async def plot_pie(
        self,
        df_id: str,
        column: str,
        title: Optional[str] = None,
    ) -> Dict:
        """
        计算指定分类列的频数，用于饼图渲染。

        Args:
            df_id:  DataFrame ID。
            column: 分类列名。
            title:  图表标题。

        Returns:
            dict，包含：
            - ``chart_data``: list[dict]，每项含 ``{name, value}``；
            - ``chart_type``: "pie"；
            - ``metadata``: 包含 column、title。
        """
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")

        counts = df[column].value_counts()
        chart_data = [{"name": str(k), "value": int(v)} for k, v in counts.items()]

        return {
            "chart_data": chart_data,
            "chart_type": "pie",
            "metadata": {
                "column": column,
                "title":  title or f"{column}分布饼图",
            },
        }


# 单例实例，由各 Agent 直接导入使用
viz_mcp_server = VisualizationMCPServer()