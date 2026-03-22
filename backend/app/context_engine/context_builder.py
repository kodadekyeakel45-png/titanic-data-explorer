"""
Context Builder - 上下文压缩与结构化拼接模块
Pipeline Steps ④⑤⑥⑦: Top-K 检索、Re-ranking、上下文压缩、结构化拼接

核心职责:
- 对话历史压缩（近 3 轮保持原文，更早的做摘要）
- 基于关键词相似度对历史重排序（Re-ranking）
- Token 预算管理
- 将 schema / 知识 / 历史 / 任务拼接为结构化 prompt
"""
import re
from typing import List, Dict, Optional

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from app.utils.logger import get_logger

logger = get_logger(__name__)


class ContextBuilder:
    """
    上下文构建器

    管理 LLM prompt 的上下文组装：schema 信息、知识片段、对话历史、当前任务
    """

    # Token 预算（近似按字符数控制，1 中文字 ≈ 1.5 token）
    MAX_HISTORY_CHARS = 3000      # 对话历史
    MAX_KNOWLEDGE_CHARS = 800     # 知识片段
    MAX_SCHEMA_CHARS = 600        # Schema 信息
    RECENT_TURNS_KEEP = 6         # 保留最近 N 条消息（3 轮对话）

    # ------------------------------------------------------------------
    # 意图识别上下文
    # ------------------------------------------------------------------

    def build_intent_context(
        self,
        system_prompt: str,
        query: str,
        query_template: str,
        history: Optional[List[Dict]] = None,
        schema_text: Optional[str] = None,
        knowledge_snippets: Optional[List[str]] = None,
    ) -> List:
        """
        为意图识别构建结构化上下文

        Args:
            system_prompt: 意图分类系统指令
            query: 用户查询（已改写）
            query_template: 意图分类的用户消息模板
            history: 对话历史
            schema_text: 格式化后的 schema 文本
            knowledge_snippets: 知识片段列表

        Returns:
            LangChain Message 列表
        """
        # 组装增强版 system prompt
        enhanced_system = self._assemble_system_prompt(
            base_prompt=system_prompt,
            schema_text=schema_text,
            knowledge_snippets=knowledge_snippets,
            section_label="意图分类",
        )

        messages = [SystemMessage(content=enhanced_system)]

        # 注入压缩后的历史
        compressed = self._compress_and_rerank(history, query)
        for turn in compressed:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            else:
                messages.append(AIMessage(content=content))

        # 当前查询
        messages.append(HumanMessage(content=query_template.format(query=query)))

        logger.debug(
            f"[ContextBuilder] intent context: "
            f"{len(messages)} messages, "
            f"{len(compressed)} history turns"
        )
        return messages

    # ------------------------------------------------------------------
    # 回复生成上下文
    # ------------------------------------------------------------------

    def build_response_context(
        self,
        system_prompt: str,
        query: str,
        agent_results_text: str,
        response_template: str,
        history: Optional[List[Dict]] = None,
        schema_text: Optional[str] = None,
        knowledge_snippets: Optional[List[str]] = None,
    ) -> List:
        """
        为回复生成构建结构化上下文

        Args:
            system_prompt: 回复生成系统指令
            query: 用户查询
            agent_results_text: JSON 序列化的 Agent 结果
            response_template: 回复模板
            history: 对话历史
            schema_text: 格式化后的 schema 文本
            knowledge_snippets: 知识片段列表

        Returns:
            LangChain Message 列表
        """
        enhanced_system = self._assemble_system_prompt(
            base_prompt=system_prompt,
            schema_text=schema_text,
            knowledge_snippets=knowledge_snippets,
            section_label="回复生成",
        )

        messages = [SystemMessage(content=enhanced_system)]

        # 注入压缩后的历史
        compressed = self._compress_and_rerank(history, query)
        for turn in compressed:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            else:
                messages.append(AIMessage(content=content))

        # 当前轮: 用户查询 + Agent 结果
        user_content = response_template.format(
            query=query, agent_results=agent_results_text
        )
        messages.append(HumanMessage(content=user_content))

        logger.debug(
            f"[ContextBuilder] response context: "
            f"{len(messages)} messages"
        )
        return messages

    # ------------------------------------------------------------------
    # 历史压缩与重排序
    # ------------------------------------------------------------------

    def _compress_and_rerank(
        self,
        history: Optional[List[Dict]],
        query: str,
    ) -> List[Dict]:
        """
        对话历史压缩 + 重排序

        策略:
        1. 如果历史 <= RECENT_TURNS_KEEP, 全部保留
        2. 否则: 保留最近 RECENT_TURNS_KEEP 条原文，
           更早的历史合并为摘要
        3. 基于关键词相似度对非最近的历史做 rerank
        """
        if not history:
            return []

        # 限制历史长度（先粗裁剪）
        max_raw = 20
        history = history[-max_raw:]

        if len(history) <= self.RECENT_TURNS_KEEP:
            return history

        # 分割: 旧历史 + 近期历史
        recent = history[-self.RECENT_TURNS_KEEP:]
        older = history[:-self.RECENT_TURNS_KEEP]

        # 对旧历史做摘要压缩
        summary = self._summarize_turns(older)

        # 对旧历史中提取相关轮次（rerank）
        relevant_old = self._rerank_by_keywords(older, query, top_k=2)

        # 组装: [摘要] + [相关旧轮次] + [近期原文]
        result = []
        if summary:
            result.append({
                "role": "assistant",
                "content": f"[历史摘要] {summary}",
            })
        result.extend(relevant_old)
        result.extend(recent)

        # 控制总字符数
        result = self._truncate_by_chars(result, self.MAX_HISTORY_CHARS)

        return result

    def _summarize_turns(self, turns: List[Dict]) -> str:
        """
        将多轮对话压缩为一句摘要（纯规则，不调用 LLM）

        提取每轮用户消息的关键词，拼接为摘要
        """
        user_topics = []
        for turn in turns:
            if turn.get("role") == "user":
                content = turn.get("content", "")
                # 提取关键动作词
                topics = self._extract_topics(content)
                if topics:
                    user_topics.append(topics)

        if not user_topics:
            return ""

        return "earlier_topics: " + "、".join(user_topics[-5:])

    def _rerank_by_keywords(
        self,
        turns: List[Dict],
        query: str,
        top_k: int = 2,
    ) -> List[Dict]:
        """基于关键词重叠度对历史消息重排序"""
        query_keywords = set(self._tokenize(query))
        if not query_keywords:
            return []

        scored = []
        for turn in turns:
            content = turn.get("content", "")
            turn_keywords = set(self._tokenize(content))
            overlap = len(query_keywords & turn_keywords)
            if overlap > 0:
                scored.append((overlap, turn))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [turn for _, turn in scored[:top_k]]

    # ------------------------------------------------------------------
    # 结构化拼接
    # ------------------------------------------------------------------

    def _assemble_system_prompt(
        self,
        base_prompt: str,
        schema_text: Optional[str] = None,
        knowledge_snippets: Optional[List[str]] = None,
        section_label: str = "",
    ) -> str:
        """
        将各区段拼接为结构化 System Prompt

        格式:
        {base_prompt}

        ## 数据集信息
        {schema_text}

        ## 参考知识
        {knowledge}
        """
        sections = [base_prompt]

        if schema_text:
            truncated_schema = schema_text[: self.MAX_SCHEMA_CHARS]
            sections.append(f"\n## 数据集信息\n{truncated_schema}")

        if knowledge_snippets:
            knowledge_text = "\n\n".join(knowledge_snippets)
            # 截断
            knowledge_text = knowledge_text[: self.MAX_KNOWLEDGE_CHARS]
            sections.append(f"\n## 参考知识\n{knowledge_text}")

        result = "\n".join(sections)
        logger.debug(
            f"[ContextBuilder] assembled system prompt for [{section_label}]: "
            f"{len(result)} chars"
        )
        return result

    # ------------------------------------------------------------------
    # 工具函数
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_topics(text: str) -> str:
        """从文本中提取话题关键词"""
        # 简单策略：提取动词+名词短语
        # 去除标点，保留中文和英文
        clean = re.sub(r"[^\w\u4e00-\u9fff]", " ", text)
        words = clean.split()
        # 过滤停用词
        stopwords = {"的", "了", "是", "在", "我", "你", "请", "和", "与", "对", "把", "被", "到", "从", "给", "用"}
        meaningful = [w for w in words if w not in stopwords and len(w) > 1]
        return " ".join(meaningful[:6])

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """简单分词（用于关键词匹配）"""
        # 中文按字分 + 英文按词分
        tokens = []
        # 英文单词
        tokens.extend(re.findall(r"[A-Za-z_]+", text.lower()))
        # 中文 2-gram
        chinese = re.findall(r"[\u4e00-\u9fff]+", text)
        for segment in chinese:
            for i in range(len(segment) - 1):
                tokens.append(segment[i : i + 2])
            if len(segment) == 1:
                tokens.append(segment)
        return tokens

    @staticmethod
    def _truncate_by_chars(turns: List[Dict], max_chars: int) -> List[Dict]:
        """从前往后截断，确保总字符数不超过 max_chars"""
        total = sum(len(t.get("content", "")) for t in turns)
        if total <= max_chars:
            return turns

        # 从前面（最旧的）开始移除
        result = list(turns)
        while result and sum(len(t.get("content", "")) for t in result) > max_chars:
            result.pop(0)

        return result
