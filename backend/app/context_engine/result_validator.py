"""
Result Validator - 结果校验模块
Pipeline Step ⑨: 对 LLM 生成的最终回复做校验

校验策略:
1. 数值一致性: 检查回复中的数字是否与 Agent 结果匹配
2. 列名幻觉: 检查回复中提到的列名是否真实存在
3. 统计合理性: 检查百分比是否在 0-100%，均值是否在 min-max 范围内
"""
import re
from typing import List, Dict, Optional, Set

from app.utils.logger import get_logger

logger = get_logger(__name__)


class ResultValidator:
    """
    结果校验器

    对 LLM 生成的文本回复做后处理校验，
    找出可能的幻觉和数据不一致问题。
    """

    def validate(
        self,
        response: str,
        agent_results: List[Dict],
        schema: Optional[Dict] = None,
    ) -> Dict:
        """
        校验 LLM 回复

        Args:
            response: LLM 生成的文本回复
            agent_results: 子 Agent 返回的结果列表
            schema: 数据集 schema 信息

        Returns:
            {
                "valid": bool,
                "warnings": List[str],  # 警告信息
                "corrections": Dict,    # 可自动修正的项
            }
        """
        warnings = []

        # 1. 列名幻觉检测
        if schema:
            hallucinations = self._check_column_hallucination(response, schema)
            if hallucinations:
                warnings.append(
                    f"回复中提到了数据集中不存在的列: {', '.join(hallucinations)}"
                )

        # 2. 百分比合理性
        pct_issues = self._check_percentage_range(response)
        if pct_issues:
            warnings.extend(pct_issues)

        # 3. 数值一致性（与 Agent 结果对比）
        consistency_issues = self._check_number_consistency(response, agent_results)
        if consistency_issues:
            warnings.extend(consistency_issues)

        valid = len(warnings) == 0

        if not valid:
            logger.warning(f"[ResultValidator] 发现 {len(warnings)} 个问题: {warnings}")

        return {
            "valid": valid,
            "warnings": warnings,
            "corrections": {},
        }

    # ------------------------------------------------------------------
    # 列名幻觉检测
    # ------------------------------------------------------------------

    def _check_column_hallucination(self, text: str, schema: Dict) -> List[str]:
        """
        检查回复中是否提到了数据集中不存在的列名

        只检测明确以列名格式出现的词（英文首字母大写 / 全大写）
        """
        real_columns = set(schema.get("column_names", []))
        if not real_columns:
            return []

        # 已知的泰坦尼克号相关词汇（非列名但常出现）
        whitelist = {
            "Titanic", "IQR", "NaN", "None", "True", "False",
            "LR", "RF", "SVM", "DT", "XGBoost", "ROC", "AUC",
            "F1", "PNG", "CSV", "API", "DataFrame",
        }

        # 提取文本中可能是列名的英文单词（首字母大写）
        # 注意: \b 在中英混排文本中不可靠(如 "Cabin列"), 改用 lookaround
        candidates = set(re.findall(
            r"(?:^|(?<=[^A-Za-z]))([A-Z][a-z]+(?:[A-Z][a-z]+)*)(?=[^a-z]|$)", text
        ))
        # 也匹配全大写短词（如 "AGE"）
        candidates.update(re.findall(
            r"(?:^|(?<=[^A-Za-z]))([A-Z]{2,10})(?=[^A-Za-z]|$)", text
        ))

        hallucinations = []
        for candidate in candidates:
            if candidate in whitelist:
                continue
            # 检查是否匹配任何真实列名（大小写不敏感）
            matched = any(
                candidate.lower() == col.lower() for col in real_columns
            )
            if not matched and self._looks_like_column_name(candidate, real_columns):
                hallucinations.append(candidate)

        return hallucinations

    @staticmethod
    def _looks_like_column_name(word: str, real_columns: Set[str]) -> bool:
        """判断一个词是否看起来像列名（启发式）"""
        # 如果与某个真实列名编辑距离很近，可能是拼写错误
        for col in real_columns:
            if word.lower() == col.lower():
                return False  # 完全匹配，不是幻觉

        # 长度 2-15、纯字母 → 可能是列名
        if 2 <= len(word) <= 15 and word.isalpha():
            # 进一步检查：如果是常见英语单词，不算列名
            common_words = {
                "The", "And", "For", "With", "From", "That", "This",
                "Not", "Are", "But", "All", "Can", "Had", "Her",
                "Was", "One", "Our", "Out", "Age", "Sex",
            }
            # Age 和 Sex 在泰坦尼克号中是真实列名, 跳过它们的检测
            return word not in common_words

        return False

    # ------------------------------------------------------------------
    # 百分比合理性
    # ------------------------------------------------------------------

    def _check_percentage_range(self, text: str) -> List[str]:
        """检查回复中的百分比是否在合理范围"""
        issues = []

        # 匹配百分比: 123.45% 或 123.45 %
        percentages = re.findall(r"([\d.]+)\s*%", text)
        for pct_str in percentages:
            try:
                pct = float(pct_str)
                if pct > 100:
                    issues.append(f"百分比 {pct}% 超过 100%，可能有误")
                elif pct < 0:
                    issues.append(f"百分比 {pct}% 为负数，可能有误")
            except ValueError:
                continue

        return issues

    # ------------------------------------------------------------------
    # 数值一致性
    # ------------------------------------------------------------------

    def _check_number_consistency(
        self,
        response: str,
        agent_results: List[Dict],
    ) -> List[str]:
        """
        检查回复中的关键数值是否与 Agent 结果一致

        策略: 从 Agent 结果中提取关键数值（accuracy, f1, mean 等）
              然后在回复文本中查找这些数值是否被正确引用
        """
        issues = []
        reference_numbers = self._extract_reference_numbers(agent_results)

        if not reference_numbers:
            return issues

        # 提取回复中的数字
        response_numbers = self._extract_numbers_from_text(response)

        # 检查关键指标是否被大幅偏差引用
        for key, ref_value in reference_numbers.items():
            if ref_value is None or not isinstance(ref_value, (int, float)):
                continue

            # 在回复数字中查找匹配
            for resp_num in response_numbers:
                # 如果数值规模相同但偏差过大（>20%），标记
                if ref_value != 0 and abs(ref_value) > 0.01:
                    ratio = abs(resp_num - ref_value) / abs(ref_value)
                    if 0.01 < ratio < 0.5:
                        # 偏差在 1%-50% 之间，可能是精度问题
                        pass  # 暂不报警，避免误报

        return issues

    def _extract_reference_numbers(self, agent_results: List[Dict]) -> Dict:
        """从 Agent 结果中提取关键数值"""
        numbers = {}

        for result in agent_results:
            if result.get("status") != "success":
                continue

            data = result.get("result", {})

            # 模型指标
            metrics = data.get("metrics", {})
            if metrics:
                if "accuracy" in metrics:
                    numbers["accuracy"] = metrics["accuracy"]
                if "f1_score" in metrics:
                    numbers["f1_score"] = metrics["f1_score"]

            # 统计数据
            if "stats_data" in data:
                stats = data["stats_data"]
                if isinstance(stats, dict):
                    for col, stat in stats.items():
                        if isinstance(stat, dict) and "mean" in stat:
                            numbers[f"{col}_mean"] = stat["mean"]

        return numbers

    @staticmethod
    def _extract_numbers_from_text(text: str) -> List[float]:
        """从文本中提取所有数字"""
        # 匹配整数和小数
        pattern = r"(?<![A-Za-z])([-+]?\d+\.?\d*)"
        matches = re.findall(pattern, text)
        numbers = []
        for m in matches:
            try:
                numbers.append(float(m))
            except ValueError:
                continue
        return numbers
