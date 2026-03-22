"""
Knowledge Router - 知识库路由模块
Pipeline Step ③: 基于意图和关键词，注入领域知识片段到 LLM 上下文

策略: 使用关键词匹配 + 意图映射（轻量，无需向量库）
每次最多注入 3 条知识片段，控制 token 消耗
"""
import re
from typing import List, Dict, Optional

from app.utils.logger import get_logger

logger = get_logger(__name__)


# ======================================================================
# 领域知识库（静态定义，可后续迁移到 JSON / DB）
# ======================================================================

_TITANIC_DOMAIN_KNOWLEDGE = [
    {
        "id": "survival_factors",
        "keywords": ["生存", "存活", "死亡", "影响因素", "关键因素"],
        "intents": ["summary", "statistics", "plot"],
        "content": (
            "泰坦尼克号生存率的主要影响因素包括：\n"
            "1. 性别（Sex）：女性生存率约 74%，男性仅约 19%（'妇女和儿童优先'原则）\n"
            "2. 舱位等级（Pclass）：头等舱 63%，二等舱 47%，三等舱 24%\n"
            "3. 年龄（Age）：儿童及老人生存率相对较高\n"
            "4. 登船港口（Embarked）：Cherbourg 登船的乘客生存率较高（多为头等舱）"
        ),
    },
    {
        "id": "fare_analysis",
        "keywords": ["票价", "Fare", "费用", "价格"],
        "intents": ["summary", "statistics", "plot", "query"],
        "content": (
            "泰坦尼克号票价分析要点：\n"
            "- 票价范围 0 ~ 512.33，均值约 32.20，中位数 14.45（右偏分布）\n"
            "- 票价与舱位等级强负相关：头等舱均价约 84，三等舱均价约 13\n"
            "- 高票价乘客生存率显著更高"
        ),
    },
    {
        "id": "age_distribution",
        "keywords": ["年龄", "Age", "岁", "老", "幼", "儿童"],
        "intents": ["summary", "statistics", "plot"],
        "content": (
            "泰坦尼克号年龄分布特征：\n"
            "- 年龄范围 0.42 ~ 80 岁，均值约 29.7 岁\n"
            "- 约 20% 的乘客年龄数据缺失（已用均值填充）\n"
            "- 20-40 岁年龄段人数最多"
        ),
    },
    {
        "id": "class_analysis",
        "keywords": ["舱位", "等级", "Pclass", "头等", "二等", "三等"],
        "intents": ["summary", "statistics", "plot", "query"],
        "content": (
            "泰坦尼克号舱位等级分析：\n"
            "- 三等舱乘客最多（约 55%），头等舱约 24%，二等舱约 21%\n"
            "- 舱位等级与生存率强相关：Pclass=1 生存率 63%，Pclass=3 仅 24%\n"
            "- 头等舱乘客平均年龄更大、票价更高"
        ),
    },
    {
        "id": "embarked_info",
        "keywords": ["登船", "港口", "Embarked", "Southampton", "Cherbourg", "Queenstown"],
        "intents": ["summary", "plot", "query"],
        "content": (
            "泰坦尼克号三个登船港口：\n"
            "- S（Southampton）：最多，约 72%\n"
            "- C（Cherbourg）：约 19%，头等舱比例高\n"
            "- Q（Queenstown）：约 9%，三等舱为主"
        ),
    },
]

_STATS_GUIDE = [
    {
        "id": "correlation_guide",
        "keywords": ["相关性", "相关", "关联", "correlation", "热力图"],
        "intents": ["statistics", "summary", "plot"],
        "content": (
            "相关性分析解读指南：\n"
            "- 正相关（0 ~ 1）：两变量同增同减\n"
            "- 负相关（-1 ~ 0）：一增一减\n"
            "- 强相关：|r| > 0.5；弱相关：|r| < 0.3\n"
            "- 注意：相关 ≠ 因果"
        ),
    },
    {
        "id": "outlier_guide",
        "keywords": ["异常值", "离群", "outlier", "箱线图"],
        "intents": ["statistics", "plot", "query"],
        "content": (
            "异常值检测方法：\n"
            "- IQR 法：低于 Q1 − 1.5×IQR 或高于 Q3 + 1.5×IQR\n"
            "- 箱线图可视化异常值\n"
            "- 处理策略：删除、截断（winsorize）、或标记"
        ),
    },
    {
        "id": "distribution_guide",
        "keywords": ["分布", "偏度", "峰度", "正态", "直方图", "histogram"],
        "intents": ["statistics", "plot"],
        "content": (
            "分布分析要点：\n"
            "- 偏度（skewness）：> 0 右偏，< 0 左偏\n"
            "- 峰度（kurtosis）：> 0 尖峰，< 0 平峰\n"
            "- 直方图的 bins 数建议：sqrt(N) 或 Sturges 公式"
        ),
    },
]

_CHART_SELECTION_GUIDE = [
    {
        "id": "chart_recommendation",
        "keywords": ["什么图", "用什么图", "可视化", "图表", "推荐", "建议"],
        "intents": ["plot", "visualization"],
        "content": (
            "图表选择建议：\n"
            "- 连续变量分布 → 直方图 (histogram)\n"
            "- 分类对比 → 柱状图 (bar)\n"
            "- 变量关系 → 散点图 (scatter)\n"
            "- 特征相关性 → 热力图 (heatmap)\n"
            "- 分布 + 异常值 → 箱线图 (boxplot)\n"
            "- 占比分析 → 饼图 (pie)\n"
            "- 生存率对比 → 生存分析图 (survival)"
        ),
    },
]

_MODEL_TUNING_GUIDE = [
    {
        "id": "model_selection",
        "keywords": ["模型", "算法", "训练", "选择", "对比", "比较"],
        "intents": ["train", "training", "compare", "predict"],
        "content": (
            "泰坦尼克号建模建议：\n"
            "- 随机森林（RF）：通常表现最好，不易过拟合\n"
            "- 逻辑回归（LR）：可解释性强，适合基线\n"
            "- 决策树（DT）：直观但容易过拟合\n"
            "- SVM：对特征缩放敏感，需标准化\n"
            "- 推荐先用 RF 跑基线，再用 compare 横向对比"
        ),
    },
    {
        "id": "feature_engineering",
        "keywords": ["特征", "feature", "重要性", "工程"],
        "intents": ["train", "training", "feature_importance"],
        "content": (
            "泰坦尼克号特征工程建议：\n"
            "- 推荐特征：Pclass, Sex, Age, SibSp, Parch, Fare, Embarked\n"
            "- Sex 和 Embarked 需要编码（已在数据清洗时处理）\n"
            "- FamilySize = SibSp + Parch + 1 可作为衍生特征\n"
            "- Title 可从 Name 中提取作为高价值特征"
        ),
    },
]


class KnowledgeRouter:
    """
    知识库路由器

    根据用户意图 + 查询关键词匹配领域知识片段，
    返回 Top-K 最相关的知识条目注入到 LLM 上下文。
    """

    def __init__(self):
        # 合并所有知识源
        self._knowledge_base: List[Dict] = (
            _TITANIC_DOMAIN_KNOWLEDGE
            + _STATS_GUIDE
            + _CHART_SELECTION_GUIDE
            + _MODEL_TUNING_GUIDE
        )

    def route(
        self,
        intent: str,
        query: str,
        schema: Optional[Dict] = None,
        max_snippets: int = 3,
    ) -> List[str]:
        """
        根据意图 + 关键词匹配返回 Top-K 知识片段

        Args:
            intent: 主意图 (e.g. "summary", "plot")
            query: 用户查询
            schema: 数据集 schema (暂未使用，预留)
            max_snippets: 最多返回的知识片段数

        Returns:
            知识片段内容列表
        """
        scored = []

        for entry in self._knowledge_base:
            score = self._score_entry(entry, intent, query)
            if score > 0:
                scored.append((score, entry))

        # 按分数降序排序
        scored.sort(key=lambda x: x[0], reverse=True)

        results = [entry["content"] for _, entry in scored[:max_snippets]]

        if results:
            logger.debug(
                f"[KnowledgeRouter] intent={intent}, "
                f"matched {len(results)} snippets: "
                f"{[e['id'] for _, e in scored[:max_snippets]]}"
            )

        return results

    def _score_entry(self, entry: Dict, intent: str, query: str) -> float:
        """为知识条目打分"""
        score = 0.0

        # 意图匹配 (权重 2)
        if intent in entry.get("intents", []):
            score += 2.0

        # 关键词匹配 (每个匹配 +1)
        query_lower = query.lower()
        for keyword in entry.get("keywords", []):
            if keyword.lower() in query_lower:
                score += 1.5

        # 如果意图不匹配且无关键词命中，直接返回 0
        if score == 0:
            return 0.0

        return score
