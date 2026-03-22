"""
Orchestrator Agent - 主控协调Agent
负责意图识别、任务分发和结果整合

上下文工程优化 Pipeline:
① Query Rewrite → ② Schema-Aware Intent → ③ Knowledge Routing
→ ④⑤⑥ Context Compression & Assembly → ⑦ Response Generation → ⑧ Result Validation
"""

import json
import math
from typing import Any, Dict, List, Optional
from langchain_openai import ChatOpenAI

from app.core.a2a_protocol import a2a_protocol, A2AMessage
from app.core.session_manager import session_manager
from app.models.schemas import UserQuery, IntentClassification
from app.utils.logger import get_logger
from app.config import settings

# Context Engine 模块
from app.context_engine.query_rewriter import QueryRewriter
from app.context_engine.schema_context import SchemaContext
from app.context_engine.knowledge_router import KnowledgeRouter
from app.context_engine.context_builder import ContextBuilder
from app.context_engine.result_validator import ResultValidator

logger = get_logger(__name__)


class _NumpyEncoder(json.JSONEncoder):
    """将 numpy/pandas 数值类型统一转为原生 Python 类型，防止 JSON 序列化报错"""

    def default(self, obj):
        try:
            import numpy as np

            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return None if math.isnan(obj) else float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, np.bool_):
                return bool(obj)
        except ImportError:
            pass
        return super().default(obj)


class OrchestratorAgent:
    """
    主控协调Agent

    职责:
    1. 接收用户自然语言输入
    2. Query Rewrite (指代消解/省略补全)
    3. Schema-Aware 意图识别与任务拆解
    4. 知识库路由 (注入领域知识)
    5. 分发任务给子Agent
    6. 上下文压缩 + 结构化拼接
    7. 整合结果生成最终回复
    8. 结果校验 (幻觉防护)
    """

    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.LLM_MODEL,
            api_key=settings.DEEPSEEK_API_KEY,
            base_url=settings.LLM_BASE_URL,
            temperature=0.1,
        )
        self.session_manager = None  # 将在初始化时设置

        # ── Context Engine 模块初始化 ──
        self.query_rewriter = QueryRewriter()
        self.schema_context = SchemaContext()
        self.knowledge_router = KnowledgeRouter()
        self.context_builder = ContextBuilder()
        self.result_validator = ResultValidator()

        self._setup_prompts()

    def _setup_prompts(self):
        """设置提示词模板（增强版）"""

        # ── 意图分类 System Prompt ──
        # schema / knowledge 由 ContextBuilder 动态注入，此处只定义静态规则
        self.intent_system_prompt = (
            "你是一个专业的意图分类器，负责分析用户对泰坦尼克号数据集的分析意图。\n"
            "\n"
            "# 支持的意图类型\n"
            '1. 统计摘要 (summary) - 如"统计一下数据"、"均值"、"描述性统计"\n'
            '2. 可视化   (plot)    - 如"画图"、"分布"、"柱状图"\n'
            '3. 模型训练 (train)   - 如"训练模型"、"随机森林"、"预测"\n'
            '4. 数据查询 (query)   - 如"过滤"、"查看"、"筛选"\n'
            '5. 预测     (predict) - 如"预测这个乘客"\n'
            "\n"
            "# 分析规则\n"
            "- 结合上下文对话历史和**数据集结构**分析用户输入\n"
            "- 如果用户提到的列名不存在，使用最接近的列名\n"
            "- 对于模糊请求，根据数据集特征选择最合适的分析方式\n"
            "- 必须返回合法 JSON 格式的意图分类结果\n"
            "\n"
            "# 输出示例\n"
            '用户: "画一个年龄的柱状图" → {{"primary_intent": "plot", "target_agents": ["viz_agent"], '
            '"confidence": 0.95, "extracted_params": {{"chart_type": "histogram", "column": "Age"}}}}\n'
            '用户: "各舱位生存率的柱状图" → {{"primary_intent": "plot", "target_agents": ["viz_agent"], '
            '"confidence": 0.95, "extracted_params": {{"chart_type": "survival", "x": "Pclass"}}}}\n'
            '用户: "训练一个随机森林" → {{"primary_intent": "train", "target_agents": ["model_agent"], '
            '"confidence": 0.9, "extracted_params": {{"model_type": "rf"}}}}\n'
            '用户: "总体的生存率是多少" → {{"primary_intent": "summary", "target_agents": ["stats_agent"], '
            '"confidence": 0.85, "extracted_params": {{"group_by": "Survived"}}}}'
        )

        # ── 意图分类 Query Template ──
        # 使用双花括号 {{ }} 转义，避免与 str.format() 的 {query} 占位符冲突
        self.intent_query_template = (
            "用户输入: {query}\n"
            "\n"
            "请严格按照以下 JSON 格式返回，不要输出任何额外内容：\n"
            "{{\n"
            '    "primary_intent": "summary|plot|train|predict|query|complex",\n'
            '    "target_agents": ["stats_agent|viz_agent|model_agent|data_agent"],\n'
            '    "confidence": 0.0,\n'
            '    "extracted_params": {{\n'
            '        "columns": ["Age", "Fare"],\n'
            '        "features": ["Pclass", "Sex"],\n'
            '        "chart_type": "histogram"\n'
            "    }}\n"
            "}}\n"
        )

        # ── 回复生成 System Prompt ──
        # 要求严格基于子 Agent 数据，防止 LLM 幻觉
        self.response_system_prompt = (
            "你是一个专业的数据分析助手，擅长解读数据分析结果。\n"
            "\n"
            "# 回复规范\n"
            "1. 先用一句话总结核心结论\n"
            "2. 再展开具体数据解读，引用准确的数字和指标\n"
            "3. 如果有多个维度，使用结构化列表展示\n"
            "4. 必要时给出洞察建议和后续分析方向\n"
            "5. 语言专业、准确、易懂\n"
            "6. **严格基于子 Agent 返回的数据生成回复，不要编造不存在的数据**"
        )

        # ── 回复生成 Query Template ──
        self.response_query_template = (
            "用户原始查询: {query}\n"
            "子Agent处理结果: {agent_results}\n"
            "\n"
            "请生成友好的自然语言回复。"
        )

    async def process_query(self, user_query: UserQuery) -> Dict[str, Any]:
        """
        处理用户查询 —— 完整的上下文工程 Pipeline

        Pipeline:
        ① Query Rewrite → ② Intent Classification → ③ Knowledge Routing
        → ④ Task Dispatch → ⑤ Response Generation → ⑥ Result Validation
        """
        logger.info(f"Processing query: {user_query.query}")

        # ── 获取对话历史 ──
        history: List[Dict] = user_query.history or []
        # 如果没有对话历史，从session_manager中获取
        if not history and user_query.session_id:
            history = await session_manager.get_history(user_query.session_id)

        # ── Step 0: 获取 Schema 上下文 ──
        schema_info = await self.schema_context.get_schema_summary(
            user_query.session_id or "system_default"
        )
        schema_text = self.schema_context.format_for_prompt(schema_info)

        # ── Step ①: Query Rewrite ──
        rewritten_query = await self.query_rewriter.rewrite(
            user_query.query, history, schema_info
        )
        # 如果发生了改写，记录到日志
        if rewritten_query != user_query.query:
            logger.info(f"Query rewritten: '{user_query.query}' → '{rewritten_query}'")

        # ── Step ②: 意图识别（Schema-Aware + 知识增强）──
        intent_result = await self._classify_intent(
            rewritten_query, history, schema_text
        )
        logger.info(f"Intent classified: {intent_result}")

        # ── Step ③: 知识库路由 ──
        knowledge_snippets = self.knowledge_router.route(
            intent_result.primary_intent, rewritten_query, schema_info
        )

        # ── Step ④: 根据意图分发任务 ──
        if intent_result.primary_intent == "complex":
            agent_results = await self._handle_complex_intent(
                user_query, intent_result, history
            )
        else:
            agent_results = await self._dispatch_task(
                user_query, intent_result, history
            )

        # ── Step ⑤: 生成最终回复（上下文压缩 + 结构化拼接）──
        final_response = await self._generate_response(
            rewritten_query,
            agent_results,
            history,
            schema_text,
            knowledge_snippets,
        )

        # ── Step ⑥: 结果校验 ──
        if getattr(settings, "ENABLE_RESULT_VALIDATION", True):
            validation = self.result_validator.validate(
                final_response, agent_results, schema_info
            )
            if validation.get("warnings"):
                warning_text = "；".join(validation["warnings"])
                logger.warning(f"[ResultValidator] {warning_text}")
                final_response += f"\n\n⚠️ 数据校验提示: {warning_text}"

        # ── 提取制品（图表、表格等）──
        artifacts = self._extract_artifacts(agent_results)

        # 合并所有 agent 结果数据（供前端面板更新使用）
        merged_result = {}
        for ar in agent_results:
            if ar.get("status") == "success" and isinstance(ar.get("result"), dict):
                merged_result.update(ar["result"])

        return {
            "session_id": user_query.session_id,
            "text_response": final_response,
            "artifacts": artifacts,
            "result": merged_result,
            "query_rewrite": rewritten_query
            if rewritten_query != user_query.query
            else None,
            "status": "success",
        }

    async def _classify_intent(
        self,
        query: str,
        history: Optional[List[Dict]] = None,
        schema_text: Optional[str] = None,
    ) -> IntentClassification:
        """
        意图识别（Schema-Aware + ContextBuilder 结构化拼接）

        Args:
            query: 用户查询（已改写）
            history: 对话历史
            schema_text: 格式化后的 Schema 文本
        """
        try:
            # 使用 ContextBuilder 构建上下文
            messages = self.context_builder.build_intent_context(
                system_prompt=self.intent_system_prompt,
                query=query,
                query_template=self.intent_query_template,
                history=history,
                schema_text=schema_text,
            )

            result = await self.llm.ainvoke(messages)

            # 解析JSON结果
            intent_data = json.loads(result.content)
            return IntentClassification(**intent_data)

        except Exception as e:
            logger.error(f"Intent classification failed: {str(e)}")
            return IntentClassification(
                primary_intent="query",
                target_agents=["data_agent"],
                confidence=0.5,
                extracted_params={},
            )

    async def _dispatch_task(
        self,
        user_query: UserQuery,
        intent: IntentClassification,
        history: Optional[List[Dict]] = None,
    ) -> List[Dict]:
        """分发任务到子Agent"""
        results = []

        for agent_name in intent.target_agents:
            df_id = await session_manager.get_current_df(user_query.session_id)

            a2a_message = A2AMessage(
                from_agent="orchestrator",
                to_agent=agent_name,
                intent=intent.primary_intent,
                payload={"query": user_query.query, **intent.extracted_params},
                session_context={
                    "session_id": user_query.session_id,
                    "history": history or [],
                    "loaded_df_id": df_id,
                },
                callback_url=f"{settings.A2A_CALLBACK_BASE_URL}/{'{task_id}'}",
            )

            result = await a2a_protocol.send_async_message(a2a_message)
            results.append(result.dict())

        return results

    async def _handle_complex_intent(
        self,
        user_query: UserQuery,
        intent: IntentClassification,
        history: Optional[List[Dict]] = None,
    ) -> List[Dict]:
        """处理复杂意图（多步执行）"""
        all_results = []

        # 步骤1: 数据准备
        data_message = A2AMessage(
            from_agent="orchestrator",
            to_agent="data_agent",
            intent="prepare",
            payload={"query": user_query.query},
            session_context={
                "session_id": user_query.session_id,
                "history": history or [],
            },
        )
        data_result = await a2a_protocol.send_async_message(data_message)
        all_results.append(data_result.dict())

        # 步骤2: 分析与建模
        for agent in ["stats_agent", "viz_agent", "model_agent"]:
            if agent in intent.target_agents:
                msg = A2AMessage(
                    from_agent="orchestrator",
                    to_agent=agent,
                    intent=intent.primary_intent,
                    payload=intent.extracted_params,
                    session_context={
                        "session_id": user_query.session_id,
                        "history": history or [],
                    },
                )
                result = await a2a_protocol.send_async_message(msg)
                all_results.append(result.dict())

        return all_results

    async def _generate_response(
        self,
        query: str,
        agent_results: List[Dict],
        history: Optional[List[Dict]] = None,
        schema_text: Optional[str] = None,
        knowledge_snippets: Optional[List[str]] = None,
    ) -> str:
        """
        生成最终回复（ContextBuilder 结构化拼接 + 知识增强）

        Args:
            query: 用户查询
            agent_results: 子Agent处理结果
            history: 对话历史
            schema_text: Schema 文本
            knowledge_snippets: 知识片段
        """
        try:
            agent_results_text = json.dumps(
                agent_results, ensure_ascii=False, cls=_NumpyEncoder
            )

            # 使用 ContextBuilder 构建上下文
            messages = self.context_builder.build_response_context(
                system_prompt=self.response_system_prompt,
                query=query,
                agent_results_text=agent_results_text,
                response_template=self.response_query_template,
                history=history,
                schema_text=schema_text,
                knowledge_snippets=knowledge_snippets,
            )

            result = await self.llm.ainvoke(messages)
            return result.content
        except Exception as e:
            logger.error(f"Response generation failed: {str(e)}")
            return f"分析完成，但生成回复时出错: {str(e)}"

    def _extract_artifacts(self, agent_results: List[Dict]) -> List[Dict]:
        """
        从各子 Agent 的结果中提取可供前端渲染的制品（artifacts）。

        支持的制品类型：
        - ``heatmap_data``: 热力图相关性矩阵，由 viz_agent 生成，
                           含 ``corr_data``（columns / matrix / title）；
        - ``chart_data``:   通用图表数据（histogram / bar / boxplot / scatter /
                           pie / survival_analysis），含 ``chart_data`` 数组；
        - ``table``:        表格数据，含 ``table_data`` 数组；
        - ``metrics``:      模型性能指标，含 ``model_metrics`` 字典。

        处理优先级：
        1. result 中内嵌 ``artifacts`` 子列表（viz_agent._plot_correlation 路径）；
        2. result 中含 ``corr_data`` 字段（_handle_visualization 热力图路径）；
        3. result 中含 ``chart_data``、``table_data`` 或 ``model_metrics`` 字段。

        Args:
            agent_results: Orchestrator 汇总的所有子 Agent 返回列表，
                           每项格式为 ``{"status": str, "result": dict, ...}``。

        Returns:
            制品列表，每项格式为 ``{"type": str, "data": any, "metadata": dict}``。
        """
        artifacts = []

        for result in agent_results:
            if result.get("status") != "success":
                continue
            result_data = result.get("result", {})

            # ① 优先处理已打包好的内嵌 artifacts 列表
            #    （viz_agent._plot_correlation 已将 heatmap_data 封装好）
            if "artifacts" in result_data and isinstance(
                result_data["artifacts"], list
            ):
                artifacts.extend(result_data["artifacts"])
                # 若已包含 heatmap_data，跳过后续 corr_data 兜底，避免重复
                if any(
                    a.get("type") == "heatmap_data" for a in result_data["artifacts"]
                ):
                    continue

            # ② 兜底路径：_handle_visualization 调用 plot_heatmap 时
            #    corr_data 直接在 result 中，未被包装为内嵌 artifacts
            if "corr_data" in result_data:
                artifacts.append(
                    {
                        "type": "heatmap_data",
                        "data": result_data["corr_data"],
                        "metadata": {
                            "chart_type": "heatmap",
                            "title": result_data["corr_data"].get(
                                "title", "特征相关性热力图"
                            ),
                        },
                    }
                )
                continue

            # ③ 通用图表数据（histogram / bar / boxplot / scatter / pie 等）
            if "chart_data" in result_data:
                metadata = dict(result_data.get("metadata", {}))
                metadata["chart_type"] = result_data.get("chart_type", "bar")
                artifacts.append(
                    {
                        "type": "chart_data",
                        "data": result_data["chart_data"],
                        "metadata": metadata,
                    }
                )

            # ④ 表格数据
            elif "table_data" in result_data:
                artifacts.append(
                    {
                        "type": "table",
                        "data": result_data["table_data"],
                        "metadata": result_data.get("metadata", {}),
                    }
                )

            # ⑤ 模型性能指标
            elif "model_metrics" in result_data:
                artifacts.append(
                    {
                        "type": "metrics",
                        "data": result_data["model_metrics"],
                        "metadata": result_data.get("metadata", {}),
                    }
                )

        return artifacts


# 单例模式
orchestrator_agent = OrchestratorAgent()
