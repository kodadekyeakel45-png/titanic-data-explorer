"""
Context Engine 单元测试
测试 Query Rewriter, Knowledge Router, Context Builder, Result Validator
"""
import asyncio
import pytest
from unittest.mock import AsyncMock, patch


# ======================================================================
# QueryRewriter Tests
# ======================================================================

class TestQueryRewriter:
    """测试查询改写器"""

    def setup_method(self):
        from app.context_engine.query_rewriter import QueryRewriter
        self.rewriter = QueryRewriter()

    def test_no_rewrite_without_history(self):
        """无历史记录时不应改写"""
        assert not self.rewriter._needs_rewrite("显示年龄分布直方图", [])

    def test_needs_rewrite_with_coreference(self):
        """含代词时应触发改写"""
        history = [{"role": "user", "content": "显示年龄分布"}]
        assert self.rewriter._needs_rewrite("它的中位数是多少", history)

    def test_needs_rewrite_with_ellipsis(self):
        """省略表达应触发改写"""
        history = [{"role": "user", "content": "显示年龄分布直方图"}]
        assert self.rewriter._needs_rewrite("那票价呢", history)

    def test_no_rewrite_long_complete_query(self):
        """完整的长查询不应触发改写"""
        history = [{"role": "user", "content": "hello"}]
        assert not self.rewriter._needs_rewrite(
            "请显示泰坦尼克号乘客年龄分布的直方图", history
        )

    def test_needs_rewrite_short_query(self):
        """短查询（<=6字）+ 有历史 → 应触发改写"""
        history = [{"role": "user", "content": "显示年龄分布"}]
        assert self.rewriter._needs_rewrite("换票价", history)

    def test_format_schema_empty(self):
        """空 schema 应返回占位文本"""
        result = self.rewriter._format_schema({"columns": []})
        assert "无列信息" in result

    def test_format_schema_with_columns(self):
        """有列信息应正确格式化"""
        schema = {
            "columns": [
                {"name": "Age", "type": "float", "sample_values": "0.42 ~ 80.00"},
                {"name": "Sex", "type": "object", "sample_values": "male, female"},
            ]
        }
        result = self.rewriter._format_schema(schema)
        assert "Age" in result
        assert "Sex" in result


# ======================================================================
# KnowledgeRouter Tests
# ======================================================================

class TestKnowledgeRouter:
    """测试知识库路由器"""

    def setup_method(self):
        from app.context_engine.knowledge_router import KnowledgeRouter
        self.router = KnowledgeRouter()

    def test_route_survival_query(self):
        """生存率查询应匹配领域知识"""
        results = self.router.route("summary", "生存率是多少")
        assert len(results) > 0
        assert any("生存" in r for r in results)

    def test_route_plot_query(self):
        """可视化查询应返回图表建议"""
        results = self.router.route("plot", "显示年龄分布直方图")
        assert len(results) > 0

    def test_route_model_query(self):
        """训练查询应返回模型建议"""
        results = self.router.route("train", "训练一个随机森林模型")
        assert len(results) > 0
        assert any("随机森林" in r or "模型" in r for r in results)

    def test_route_max_snippets(self):
        """结果数不应超过 max_snippets"""
        results = self.router.route("summary", "生存率年龄分布相关性", max_snippets=2)
        assert len(results) <= 2

    def test_route_no_match(self):
        """完全无关的意图和查询应返回空"""
        results = self.router.route("__nonexistent__", "xyzzyspoon123")
        assert len(results) == 0

    def test_intent_matching(self):
        """意图匹配应生效"""
        results_train = self.router.route("train", "训练模型")
        results_plot = self.router.route("plot", "训练模型")
        # "train" 的意图匹配应使训练相关知识排位更高
        assert len(results_train) > 0


# ======================================================================
# ContextBuilder Tests
# ======================================================================

class TestContextBuilder:
    """测试上下文构建器"""

    def setup_method(self):
        from app.context_engine.context_builder import ContextBuilder
        self.builder = ContextBuilder()

    def test_compress_short_history(self):
        """短历史不应被压缩"""
        history = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ]
        result = self.builder._compress_and_rerank(history, "test")
        assert len(result) == 2

    def test_compress_long_history(self):
        """长历史应被压缩"""
        history = [
            {"role": "user", "content": f"问题{i}"}
            for i in range(20)
        ]
        result = self.builder._compress_and_rerank(history, "问题1")
        # 压缩后应远少于 20
        assert len(result) < 20
        # 最近的消息应被保留
        assert any("问题19" in t.get("content", "") for t in result)

    def test_build_intent_context(self):
        """意图上下文应包含 system + user 消息"""
        messages = self.builder.build_intent_context(
            system_prompt="你是意图分类器",
            query="显示年龄分布",
            query_template="用户输入: {query}",
            history=[],
            schema_text="| Age | float |",
        )
        assert len(messages) >= 2  # at least system + user
        assert "意图分类器" in messages[0].content
        assert "Age" in messages[0].content  # schema 应被注入

    def test_build_response_context(self):
        """回复上下文应包含 Agent 结果"""
        messages = self.builder.build_response_context(
            system_prompt="你是数据分析助手",
            query="统计摘要",
            agent_results_text='{"status": "success"}',
            response_template="用户: {query}\n结果: {agent_results}",
            history=[],
        )
        assert len(messages) >= 2
        assert "success" in messages[-1].content

    def test_tokenize(self):
        """分词应同时处理中英文"""
        tokens = self.builder._tokenize("显示Age分布")
        assert "age" in tokens
        assert len(tokens) > 1

    def test_truncate_by_chars(self):
        """字符截断应从旧到新"""
        turns = [
            {"role": "user", "content": "a" * 100},
            {"role": "user", "content": "b" * 100},
            {"role": "user", "content": "c" * 100},
        ]
        result = self.builder._truncate_by_chars(turns, 250)
        # 最新的 "c" 应保留
        assert any("c" in t["content"] for t in result)


# ======================================================================
# ResultValidator Tests
# ======================================================================

class TestResultValidator:
    """测试结果校验器"""

    def setup_method(self):
        from app.context_engine.result_validator import ResultValidator
        self.validator = ResultValidator()

    def test_valid_response(self):
        """正常回复应通过校验"""
        result = self.validator.validate(
            response="年龄的平均值为29.7岁",
            agent_results=[{"status": "success", "result": {}}],
            schema={"column_names": ["Age", "Fare", "Survived"]},
        )
        assert result["valid"] is True
        assert len(result["warnings"]) == 0

    def test_percentage_out_of_range(self):
        """超过100%的百分比应被检测"""
        result = self.validator.validate(
            response="生存率高达 150.5%",
            agent_results=[],
            schema=None,
        )
        assert any("150.5%" in w for w in result["warnings"])

    def test_column_hallucination(self):
        """不存在的列名应被检测"""
        result = self.validator.validate(
            response="Cabin列和Deck列显示了舱位分布情况",
            agent_results=[],
            schema={"column_names": ["Age", "Fare", "Survived", "Sex"]},
        )
        # Cabin 或 Deck 至少有一个应被检测为幻觉列
        assert any("不存在的列" in w for w in result["warnings"])

    def test_extract_numbers(self):
        """数字提取应正确"""
        numbers = self.validator._extract_numbers_from_text(
            "均值 29.7，标准差 14.5，最大值 80"
        )
        assert 29.7 in numbers
        assert 14.5 in numbers
        assert 80.0 in numbers

    def test_no_false_positive_on_real_columns(self):
        """真实列名不应被误报为幻觉"""
        result = self.validator.validate(
            response="Age列的均值为29.7，Fare列的中位数为14.45",
            agent_results=[],
            schema={"column_names": ["Age", "Fare", "Survived"]},
        )
        # 不应报告 Age 或 Fare 为幻觉
        hallucination_warnings = [w for w in result["warnings"] if "不存在的列" in w]
        assert len(hallucination_warnings) == 0


# ======================================================================
# SchemaContext Tests
# ======================================================================

class TestSchemaContext:
    """测试 Schema 上下文"""

    def setup_method(self):
        from app.context_engine.schema_context import SchemaContext
        self.schema_ctx = SchemaContext()

    def test_empty_schema(self):
        """空 schema 应返回正确格式"""
        result = self.schema_ctx._empty_schema()
        assert result["df_id"] is None
        assert result["rows"] == 0
        assert result["columns"] == []

    def test_simplify_dtype(self):
        """dtype 简化应正确"""
        assert self.schema_ctx._simplify_dtype("int64") == "整数"
        assert self.schema_ctx._simplify_dtype("float64") == "浮点数"
        assert self.schema_ctx._simplify_dtype("object") == "文本"

    def test_format_for_prompt_empty(self):
        """空 schema 格式化应返回占位文本"""
        result = self.schema_ctx.format_for_prompt({"columns": []})
        assert "无已加载" in result

    def test_format_for_prompt_with_data(self):
        """有数据的 schema 格式化应包含 Markdown 表格"""
        schema = {
            "rows": 891,
            "col_count": 12,
            "columns": [
                {
                    "name": "Age",
                    "type": "浮点数",
                    "sample_values": "0.42 ~ 80.00",
                    "missing_rate": "19.9%",
                    "note": "连续",
                }
            ],
            "target_column": "Survived",
        }
        result = self.schema_ctx.format_for_prompt(schema)
        assert "891" in result
        assert "Age" in result
        assert "Survived" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
