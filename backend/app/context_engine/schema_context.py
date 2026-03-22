"""
Schema Context - 数据集元信息上下文模块
Pipeline Step ②: 为意图识别和回复生成提供 Schema 感知

核心职责:
- 加载当前会话的 DataFrame 元信息 (列名、类型、统计摘要、示例值)
- 缓存计算结果，避免重复IO
- 将 Schema 格式化为紧凑的 Markdown 表格，适合注入 prompt
"""
import pandas as pd
from typing import Dict, List, Optional, Any

from app.core.session_manager import session_manager
from app.utils.logger import get_logger

logger = get_logger(__name__)


class SchemaContext:
    """
    数据集 Schema 上下文提供者

    缓存策略: 以 (session_id, df_id) 为 key, 同一个 DataFrame 只计算一次
    """

    def __init__(self):
        # 缓存: {(session_id, df_id): schema_dict}
        self._cache: Dict[str, Dict] = {}

    async def get_schema_summary(self, session_id: str) -> Dict:
        """
        获取当前会话数据集的结构化 Schema 摘要

        Args:
            session_id: 会话 ID

        Returns:
            Schema 字典，包含 columns, shape, target_column 等
        """
        df_id = await session_manager.get_current_df(session_id)
        if not df_id:
            # 从默认 session 获取
            df_id = await session_manager.get_current_df("system_default")
        if not df_id:
            return self._empty_schema()

        cache_key = f"{session_id}:{df_id}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            return self._empty_schema()

        schema = self._build_schema(df, df_id)
        self._cache[cache_key] = schema
        logger.debug(f"[SchemaContext] 构建 schema for df_id={df_id}, {len(schema['columns'])} 列")
        return schema

    def format_for_prompt(self, schema: Dict) -> str:
        """
        将 Schema 格式化为适合注入 LLM Prompt 的 Markdown 表格

        Args:
            schema: get_schema_summary 返回的字典

        Returns:
            Markdown 格式的 schema 描述
        """
        if not schema.get("columns"):
            return "（当前无已加载的数据集）"

        lines = [
            f"**数据集**: {schema.get('rows', '?')} 行 × {schema.get('col_count', '?')} 列",
            "",
            "| 列名 | 类型 | 示例值 | 缺失率 | 备注 |",
            "|------|------|--------|--------|------|",
        ]

        for col in schema["columns"]:
            name = col["name"]
            dtype = col["type"]
            sample = col.get("sample_values", "—")
            missing = col.get("missing_rate", "0%")
            note = col.get("note", "")
            lines.append(f"| {name} | {dtype} | {sample} | {missing} | {note} |")

        # 目标列
        if schema.get("target_column"):
            lines.append(f"\n**目标变量**: `{schema['target_column']}`")

        return "\n".join(lines)

    def invalidate(self, session_id: str):
        """清除指定会话的缓存"""
        keys_to_remove = [k for k in self._cache if k.startswith(f"{session_id}:")]
        for k in keys_to_remove:
            del self._cache[k]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_schema(self, df: pd.DataFrame, df_id: str) -> Dict:
        """从 DataFrame 构建 Schema 摘要"""
        columns = []

        for col in df.columns:
            col_info = {
                "name": col,
                "type": self._simplify_dtype(df[col].dtype),
                "sample_values": self._get_sample_values(df[col]),
                "missing_rate": f"{df[col].isnull().mean() * 100:.1f}%",
                "note": self._generate_column_note(df[col], col),
            }
            columns.append(col_info)

        # 猜测目标列
        target = None
        if "Survived" in df.columns:
            target = "Survived"
        elif "target" in df.columns:
            target = "target"

        return {
            "df_id": df_id,
            "rows": len(df),
            "col_count": len(df.columns),
            "columns": columns,
            "target_column": target,
            "column_names": df.columns.tolist(),
            "numeric_columns": df.select_dtypes(include=["number"]).columns.tolist(),
            "categorical_columns": df.select_dtypes(include=["object", "category"]).columns.tolist(),
        }

    @staticmethod
    def _simplify_dtype(dtype) -> str:
        """简化 dtype 显示"""
        dtype_str = str(dtype)
        if "int" in dtype_str:
            return "整数"
        if "float" in dtype_str:
            return "浮点数"
        if "object" in dtype_str:
            return "文本"
        if "bool" in dtype_str:
            return "布尔"
        if "datetime" in dtype_str:
            return "日期"
        if "category" in dtype_str:
            return "分类"
        return dtype_str

    @staticmethod
    def _get_sample_values(series: pd.Series) -> str:
        """获取列的示例值（紧凑表示）"""
        non_null = series.dropna()
        if len(non_null) == 0:
            return "（全空）"

        if pd.api.types.is_numeric_dtype(series):
            return f"{non_null.min():.2f} ~ {non_null.max():.2f}"
        else:
            unique = non_null.unique()[:5]
            return ", ".join(str(v) for v in unique)

    @staticmethod
    def _generate_column_note(series: pd.Series, col_name: str) -> str:
        """生成列的简短备注"""
        notes = []

        if pd.api.types.is_numeric_dtype(series):
            nunique = series.nunique()
            if nunique <= 5:
                notes.append(f"离散({nunique}类)")
            else:
                notes.append("连续")
        else:
            nunique = series.nunique()
            notes.append(f"{nunique} 个唯一值")

        # 特殊列标注
        special_cols = {
            "Survived": "🎯 目标变量",
            "PassengerId": "ID列",
            "Name": "姓名",
            "Ticket": "票号",
        }
        if col_name in special_cols:
            notes.insert(0, special_cols[col_name])

        return "; ".join(notes)

    @staticmethod
    def _empty_schema() -> Dict:
        """返回空 Schema"""
        return {
            "df_id": None,
            "rows": 0,
            "col_count": 0,
            "columns": [],
            "target_column": None,
            "column_names": [],
            "numeric_columns": [],
            "categorical_columns": [],
        }
