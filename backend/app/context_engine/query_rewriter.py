"""
Query Rewriter - 查询改写模块
Pipeline Step ①: 在意图识别前对用户原始输入做改写
- 指代消解 ("它的中位数" → "票价的中位数")
- 省略补全 ("那票价呢" → "显示票价分布直方图")
- 上下文依赖修复
"""
import re
from typing import List, Dict, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

# 常见代词/指代表达（用于快速判断是否需要改写）
_COREFERENCE_PATTERNS = re.compile(
    r"(它|这个|那个|上面的|刚才的|前面的|同样的|一样的|其|该|此)",
    re.IGNORECASE,
)

# 省略表达（用户跳过主语/宾语）
_ELLIPSIS_PATTERNS = re.compile(
    r"^(那|那么|换成|改成|再来一个|还有|以及|也|呢)",
    re.IGNORECASE,
)


class QueryRewriter:
    """
    查询改写器

    使用 LLM 将多轮对话中含有指代、省略的用户输入
    改写为自包含（standalone）的完整查询。
    """

    SYSTEM_PROMPT = """你是一个查询改写助手。你的任务是将用户的当前输入改写为一个**自包含的完整查询**。

改写规则：
1. 如果用户输入已经是完整的、不依赖上下文的查询，直接原样返回。
2. 如果用户使用了代词（它、这个、那个）或省略了主语/宾语，根据对话历史补全。
3. 保持用户的原始意图不变，只补全缺失的信息。
4. 输出仅包含改写后的查询文本，不要添加任何解释。

当前数据集的列信息：
{schema_summary}"""

    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.LLM_MODEL,
            api_key=settings.DEEPSEEK_API_KEY,
            base_url=settings.LLM_BASE_URL,
            temperature=0,
            max_tokens=150,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def rewrite(
        self,
        raw_query: str,
        history: List[Dict],
        schema_info: Optional[Dict] = None,
    ) -> str:
        """
        对用户原始查询做改写。

        Args:
            raw_query: 用户原始输入
            history: 对话历史 [{"role": ..., "content": ...}]
            schema_info: 数据集 schema 信息

        Returns:
            改写后的查询（如果不需要改写则原样返回）
        """
        if not getattr(settings, "ENABLE_QUERY_REWRITE", True):
            return raw_query

        if not self._needs_rewrite(raw_query, history):
            logger.debug(f"[QueryRewrite] 无需改写: {raw_query}")
            return raw_query

        try:
            rewritten = await self._llm_rewrite(raw_query, history, schema_info)
            logger.info(f"[QueryRewrite] '{raw_query}' → '{rewritten}'")
            return rewritten
        except Exception as e:
            logger.warning(f"[QueryRewrite] 改写失败，回退原始查询: {e}")
            return raw_query

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _needs_rewrite(self, query: str, history: List[Dict]) -> bool:
        """快速判断是否需要改写（避免不必要的 LLM 调用）"""
        # 没有历史记录 → 不可能有指代或省略
        if not history:
            return False

        # 查询足够长且无代词 → 大概率自包含
        if len(query) > 20 and not _COREFERENCE_PATTERNS.search(query):
            return False

        # 含有代词 → 需要改写
        if _COREFERENCE_PATTERNS.search(query):
            return True

        # 以省略表达开头 → 需要改写
        if _ELLIPSIS_PATTERNS.search(query):
            return True

        # 短查询（<= 6 字）且有历史 → 很可能是省略
        if len(query.strip()) <= 6:
            return True

        return False

    async def _llm_rewrite(
        self,
        query: str,
        history: List[Dict],
        schema_info: Optional[Dict],
    ) -> str:
        """调用 LLM 执行改写"""
        # 只取最近 3 轮历史，控制 token
        recent_history = history[-6:] if history else []

        # 构造 schema 摘要
        schema_summary = self._format_schema(schema_info) if schema_info else "（无 schema 信息）"

        system_msg = self.SYSTEM_PROMPT.format(schema_summary=schema_summary)

        # 拼接消息
        messages = [SystemMessage(content=system_msg)]

        for turn in recent_history:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=f"用户: {content}"))
            else:
                messages.append(HumanMessage(content=f"助手: {content}"))

        messages.append(HumanMessage(
            content=f"请将以下用户输入改写为自包含的完整查询：\n\n用户输入: {query}\n\n改写后的查询:"
        ))

        result = await self.llm.ainvoke(messages)
        rewritten = result.content.strip().strip('"').strip("'")

        # 安全兜底：如果 LLM 返回空或过长，回退
        if not rewritten or len(rewritten) > len(query) * 5:
            return query

        return rewritten

    @staticmethod
    def _format_schema(schema_info: Dict) -> str:
        """将 schema 信息格式化为紧凑文本"""
        columns = schema_info.get("columns", [])
        if not columns:
            return "（无列信息）"

        lines = []
        for col in columns:
            name = col.get("name", "")
            dtype = col.get("type", "")
            sample = col.get("sample_values", "")
            lines.append(f"- {name} ({dtype}): {sample}")

        return "\n".join(lines[:15])  # 最多 15 列
