"""
Pandas MCP Server - 数据操作工具集
提供DataFrame的基本操作功能
"""
import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any

from app.core.session_manager import session_manager
from app.utils.logger import get_logger

logger = get_logger(__name__)


class PandasMCPServer:
    """
    Pandas MCP Server
    
    提供数据操作工具:
    - load_csv: 加载CSV文件
    - describe_dataframe: 数据统计描述
    - filter_rows: 数据过滤
    - group_stats: 分组统计
    - correlation_matrix: 相关性矩阵
    - missing_values: 缺失值分析
    - get_dtypes: 数据类型
    """
    
    def __init__(self):
        self.tools = {
            "load_csv": self.load_csv,
            "describe_dataframe": self.describe_dataframe,
            "filter_rows": self.filter_rows,
            "group_stats": self.group_stats,
            "correlation_matrix": self.correlation_matrix,
            "missing_values": self.missing_values,
            "get_dtypes": self.get_dtypes
        }
    
    async def execute_tool(self, tool_name: str, params: Dict[str, Any]) -> Any:
        """
        执行工具
        
        Args:
            tool_name: 工具名称
            params: 参数
            
        Returns:
            执行结果
        """
        if tool_name not in self.tools:
            raise ValueError(f"Unknown tool: {tool_name}")
        
        logger.info(f"Executing Pandas tool: {tool_name}")
        return await self.tools[tool_name](**params)
    
    async def load_csv(self, path: str, session_id: str) -> Dict[str, Any]:
        """
        加载CSV文件
        
        Args:
            path: 文件路径
            session_id: 会话ID
            
        Returns:
            DataFrame信息
        """
        try:
            df = pd.read_csv(path)
            
            # 数据清洗
            # 将Age列的空值填充为均值
            if 'Age' in df.columns:
                df['Age'] = df['Age'].fillna(df['Age'].mean())
            
            # 将Embarked列的空值填充为众数
            if 'Embarked' in df.columns:
                df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
            
            # 保存到会话
            df_id = await session_manager.save_dataframe(session_id, df, "titanic")
            
            return {
                "df_id": df_id,
                "shape": list(df.shape),
                "columns": df.columns.tolist(),
                "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
                "preview": df.head(5).to_dict(orient="records"),
                "message": f"成功加载数据，共{df.shape[0]}行，{df.shape[1]}列"
            }
            
        except Exception as e:
            logger.error(f"Load CSV failed: {str(e)}")
            raise
    
    async def describe_dataframe(self, df_id: str, columns: Optional[List[str]] = None, 
                                 stats_type: str = "basic", group_by: Optional[str] = None) -> Dict:
        """
        数据统计描述
        
        Args:
            df_id: DataFrame ID
            columns: 指定列
            stats_type: 统计类型 (basic, full, distribution)
            group_by: 分组列
            
        Returns:
            统计结果
        """
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")
        
        if columns:
            df_subset = df[columns]
        else:
            df_subset = df.select_dtypes(include=[np.number])  # 只选数值列
        
        if group_by:
            if isinstance(group_by, list):
                # 提取列表中第一个在 DataFrame 中的列
                valid_groups = [g for g in group_by if isinstance(g, str) and g in df.columns]
                group_by = valid_groups[0] if valid_groups else None
            elif not isinstance(group_by, str) or group_by not in df.columns:
                group_by = None
                
        if group_by:
            result = {}
            for name, group in df.groupby(group_by):
                # 修复: 在循环内正确定义 group_subset
                if columns:
                    group_subset = group[columns].select_dtypes(include=[np.number])
                else:
                    group_subset = group.select_dtypes(include=[np.number])
                
                if stats_type == "basic":
                    result[str(name)] = group_subset.describe().to_dict()
                else:
                    result[str(name)] = {
                        "stats": group_subset.describe().to_dict(),
                        "size": len(group)
                    }
        else:
            if stats_type == "basic":
                result = df_subset.describe().to_dict()
            elif stats_type == "full":
                result = {
                    "describe": df_subset.describe().to_dict(),
                    "skew": df_subset.skew().to_dict(),
                    "kurtosis": df_subset.kurtosis().to_dict()
                }
            else:  # distribution
                result = {}
                for col in df_subset.columns:
                    result[col] = {
                        "histogram": np.histogram(df_subset[col].dropna(), bins=10)[0].tolist(),
                        "q1": df_subset[col].quantile(0.25),
                        "median": df_subset[col].median(),
                        "q3": df_subset[col].quantile(0.75)
                    }
        
        return result
    
    async def filter_rows(self, df_id: str, condition: str) -> Dict:
        """
        数据过滤
        
        Args:
            df_id: DataFrame ID
            condition: 过滤条件 (例如 "Age > 30 and Sex == 'male'")
            
        Returns:
            过滤后的DataFrame信息
        """
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")
        
        try:
            filtered_df = df.query(condition)
            
            # 保存过滤后的DataFrame
            new_df_id = await session_manager.save_dataframe(
                session_manager._extract_session_from_df_id(df_id),
                filtered_df,
                f"filtered_{condition[:20]}"
            )
            
            return {
                "df_id": new_df_id,
                "original_shape": list(df.shape),
                "filtered_shape": list(filtered_df.shape),
                "filtered_count": len(filtered_df),
                "preview": filtered_df.head(10).to_dict(orient="records"),
                "condition": condition
            }
            
        except Exception as e:
            logger.error(f"Filter failed: {str(e)}")
            raise
    
    async def group_stats(self, df_id: str, group_by: str, agg_funcs: List[str]) -> Dict:
        """
        分组统计
        
        Args:
            df_id: DataFrame ID
            group_by: 分组列
            agg_funcs: 聚合函数列表
            
        Returns:
            分组统计结果
        """
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")
        
        if not group_by:
            raise ValueError("Group by column is required")
            
        if isinstance(group_by, list):
            valid_groups = [g for g in group_by if isinstance(g, str) and g in df.columns]
            if not valid_groups:
                raise ValueError(f"None of the columns {group_by} found in DataFrame")
            # 简化为只取第一个分组进行统计（目前不支持多级分组字典结构返回给前端）
            group_by = valid_groups[0]
            
        if not isinstance(group_by, str) or group_by not in df.columns:
            raise ValueError(f"Group by column not found or invalid: {group_by}")
        
        # 选择数值列
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        agg_dict = {}
        for col in numeric_cols:
            agg_dict[col] = agg_funcs
        
        result = df.groupby(group_by).agg(agg_dict).round(3)
        
        # 计算生存率（如果Survived在数据中）
        survival_rate_dict = None
        if "Survived" in numeric_cols:
            survival_rate = df.groupby(group_by)["Survived"].mean().round(3)
            survival_rate_dict = survival_rate.to_dict()
            
        return {
            "group_stats": result.to_dict(),
            "group_by": group_by,
            "groups": [str(g) for g in df[group_by].unique().tolist()],
            "survival_rate": survival_rate_dict
        }
    
    async def correlation_matrix(self, df_id: str, columns: Optional[List[str]] = None) -> Dict:
        """
        计算相关性矩阵
        
        Args:
            df_id: DataFrame ID
            columns: 指定列
            
        Returns:
            相关性矩阵
        """
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")
        
        if columns:
            df_subset = df[columns].select_dtypes(include=[np.number])
        else:
            df_subset = df.select_dtypes(include=[np.number])
        
        corr_matrix = df_subset.corr().round(3)
        
        return corr_matrix.to_dict()
    
    async def missing_values(self, df_id: str) -> Dict:
        """
        缺失值分析
        
        Args:
            df_id: DataFrame ID
            
        Returns:
            缺失值统计
        """
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")
        
        missing = df.isnull().sum()
        missing_pct = (missing / len(df) * 100).round(2)
        
        return {
            "missing_count": {k: int(v) for k, v in missing.items()},
            "missing_percentage": {k: float(v) for k, v in missing_pct.items()},
            "total_missing": int(missing.sum()),
            "total_cells": int(df.size),
            "missing_rate": float(round(missing.sum() / df.size * 100, 2))
        }
    
    async def get_dtypes(self, df_id: str) -> Dict:
        """
        获取数据类型
        
        Args:
            df_id: DataFrame ID
            
        Returns:
            数据类型信息
        """
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")
        
        return {
            col: str(dtype) for col, dtype in df.dtypes.items()
        }


# 单例模式
pandas_mcp_server = PandasMCPServer()