"""
Agent 基类模块

定义 ``BaseAgent`` 抽象基类，封装所有子 Agent 共用的公共逻辑：

1. **DataFrame 解析**（:meth:`_resolve_df_id`）：
   按优先级解析当前会话的 DataFrame ID：
   session_context 传入 → session_manager 查找 → fallback 加载默认数据集。

2. **A2AResult 错误包装**（:meth:`_error_result`）：
   统一构造失败的 A2AResult，减少各子类中的模板式 try/except。

子类须覆盖以下类属性：
    AGENT_NAME (str): Agent 的唯一标识，用于日志和 A2AResult.from_agent 字段。
"""
import os
from abc import ABC
from typing import Optional

from app.core.session_manager import session_manager
from app.models.schemas import A2AResult
from app.utils.logger import get_logger

logger = get_logger(__name__)

# 默认数据集相对路径（位于 backend/data/ 目录）
_DEFAULT_CSV_FILENAME = "titanic_cleaned.csv"


class BaseAgent(ABC):
    """
    Agent 抽象基类。

    提供所有子 Agent 共用的 ``_resolve_df_id`` 工具方法，
    避免在每个 ``process_message`` 中重复编写 fallback 加载逻辑。

    Attributes:
        AGENT_NAME (str): 子类须覆盖，用于日志标识和 A2AResult.from_agent；
                          例如 "stats_agent"。
    """

    AGENT_NAME: str = "base_agent"

    async def _resolve_df_id(
        self,
        session_id: str,
        context_df_id: Optional[str] = None,
    ) -> str:
        """
        解析当前会话所关联的 DataFrame ID。

        解析顺序（优先级由高到低）：
        1. ``context_df_id``：Orchestrator 通过 A2A ``session_context`` 传入的 df_id。
        2. ``session_manager.get_current_df``：会话中已绑定的 df_id。
        3. Fallback：从磁盘加载默认 ``titanic_cleaned.csv`` 并绑定到会话。

        Args:
            session_id:    当前会话 ID，用于查询和绑定 DataFrame。
            context_df_id: A2A 消息 ``session_context["loaded_df_id"]`` 中传入的值，
                           可为 None（未传入时触发后续查找）。

        Returns:
            有效的 DataFrame ID 字符串。

        Raises:
            FileNotFoundError: 若 fallback 数据集文件不存在。
            RuntimeError:      若 fallback 加载失败。
        """
        # ① 直接使用 Orchestrator 传入的 df_id
        if context_df_id:
            return context_df_id

        # ② 查询会话已绑定的 df_id
        df_id = await session_manager.get_current_df(session_id)
        if df_id:
            return df_id

        # ③ Fallback：加载默认数据集
        logger.warning(
            f"[{self.AGENT_NAME}] No DataFrame found for session '{session_id}', "
            "loading default dataset."
        )
        data_path = os.path.join(
            # __file__ 指向 base_agent.py，上两级为 backend/ 根目录
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "data",
            _DEFAULT_CSV_FILENAME,
        )
        if not os.path.exists(data_path):
            raise FileNotFoundError(
                f"Default dataset not found at: {data_path}. "
                "Please ensure 'titanic_cleaned.csv' exists in the data/ directory."
            )

        # 延迟导入，避免循环依赖
        from app.mcp_servers.pandas_mcp import pandas_mcp_server  # noqa: PLC0415

        load_result = await pandas_mcp_server.load_csv(path=data_path, session_id=session_id)
        df_id = load_result["df_id"]
        await session_manager.set_current_df(session_id, df_id)
        logger.info(f"[{self.AGENT_NAME}] Default dataset loaded, df_id={df_id}")
        return df_id

    def _error_result(self, task_id: str, error: Exception) -> A2AResult:
        """
        构造标准化的错误 A2AResult，统一日志记录。

        Args:
            task_id: A2A 任务 ID。
            error:   捕获到的异常。

        Returns:
            status 为 "error" 的 :class:`~app.models.schemas.A2AResult`。
        """
        logger.error(f"[{self.AGENT_NAME}] Task {task_id} failed: {error}", exc_info=True)
        return A2AResult(
            task_id=task_id,
            from_agent=self.AGENT_NAME,
            status="error",
            error_message=str(error),
        )
