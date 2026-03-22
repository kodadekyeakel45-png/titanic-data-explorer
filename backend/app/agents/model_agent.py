"""
建模 Agent

负责机器学习模型的训练、预测、评估、对比和特征重要性分析。
通过 A2A 协议接收 Orchestrator 分发的任务，调用
:class:`~app.mcp_servers.sklearn_mcp.SklearnMCPServer` 执行计算。

支持的意图（intent）：
    - ``train`` / ``training``: 训练分类模型（随机森林、逻辑回归、SVM、决策树）
    - ``predict``:              使用已训练模型进行预测
    - ``evaluate``:             在测试集上评估模型性能
    - ``compare``:              多模型横向对比
    - ``feature_importance``:  获取特征重要性排序
    - 其他:                     默认训练随机森林

支持的模型类型（``model_type`` 参数）：
    - ``rf``  / ``random forest``: 随机森林
    - ``lr``  / ``logistic``:      逻辑回归
    - ``svm`` / ``svc``:           支持向量机
    - ``dt``  / ``decision tree``: 决策树
    - ``xgb``:                     XGBoost
"""
import pandas as pd
from typing import Dict, List, Optional

from app.agents.base_agent import BaseAgent
from app.core.a2a_protocol import A2AMessage, A2AResult
from app.core.session_manager import session_manager
from app.mcp_servers.sklearn_mcp import sklearn_mcp_server
from app.utils.logger import get_logger

logger = get_logger(__name__)


class ModelAgent(BaseAgent):
    """
    建模预测 Agent。

    功能：
    1. 多算法模型训练（随机森林、逻辑回归、SVM、决策树）
    2. 单样本预测（含生还概率）
    3. 测试集模型评估
    4. 多模型对比分析
    5. 特征重要性分析
    """

    AGENT_NAME = "model_agent"

    # 模型类型代码 → 中文名称映射
    MODEL_TYPE_NAMES: Dict[str, str] = {
        "rf":  "随机森林",
        "lr":  "逻辑回归",
        "svm": "支持向量机",
        "xgb": "XGBoost",
        "dt":  "决策树",
    }

    # 默认特征列表（泰坦尼克号任务）
    DEFAULT_FEATURES: List[str] = [
        "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"
    ]

    async def process_message(self, message: A2AMessage) -> A2AResult:
        """
        处理 A2A 消息，根据 ``intent`` 路由到对应的建模方法。

        Args:
            message: 来自 Orchestrator 的 A2A 消息。

        Returns:
            包含建模结果和文本解读的 :class:`~app.models.schemas.A2AResult`。
        """
        logger.info(f"[{self.AGENT_NAME}] Processing task: {message.task_id}")

        try:
            session_id = message.session_context.get("session_id")
            if not session_id:
                raise ValueError("Missing session_id in session_context")

            # 使用基类方法解析 df_id（含三级 fallback 逻辑）
            df_id = await self._resolve_df_id(
                session_id,
                context_df_id=message.session_context.get("loaded_df_id"),
            )

            intent = message.intent
            payload = message.payload

            if intent in ("train", "training"):
                result = await self._train_model(session_id, df_id, payload)
            elif intent == "predict":
                result = await self._predict(session_id, payload)
            elif intent == "evaluate":
                result = await self._evaluate_model(session_id, payload)
            elif intent == "compare":
                result = await self._compare_models(session_id, df_id, payload)
            elif intent == "feature_importance":
                result = await self._get_feature_importance(session_id, payload)
            else:
                # 未知意图：默认训练随机森林
                result = await self._train_model(session_id, df_id, payload)

            return A2AResult(
                task_id=message.task_id,
                from_agent=self.AGENT_NAME,
                status="success",
                result=result,
            )

        except Exception as e:
            return self._error_result(message.task_id, e)

    # ─────────────────── 模型训练 ────────────────────────────── #

    async def _train_model(self, session_id: str, df_id: str, params: Dict) -> Dict:
        """
        训练分类模型。

        若指定特征不存在，自动回退到 :attr:`DEFAULT_FEATURES` 中存在的列。
        训练完成后将模型信息（model_id、类型、准确率）记录到会话。

        Args:
            session_id: 会话 ID。
            df_id:      DataFrame ID。
            params:     可含 ``features`` (list)、``target`` (str)、
                        ``model_type`` (str)、``test_size`` (float)、
                        ``cross_validate`` (bool)。

        Returns:
            dict，包含 ``model_id``、``metrics``、``cv_scores``
            和 ``interpretation``。
        """
        features: List[str] = params.get("features") or self.DEFAULT_FEATURES
        target: str = params.get("target") or "Survived"
        test_size: float = float(params.get("test_size") or 0.2)
        cross_validate: bool = params.get("cross_validate", True)
        model_params: Dict = params.get("params") or {}

        # 模型类型标准化
        model_type = self._normalize_model_type(str(params.get("model_type") or "rf"))

        # 验证特征列是否存在，自动 fallback
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")

        missing_features = [f for f in features if f not in df.columns]
        if missing_features:
            available = [f for f in self.DEFAULT_FEATURES if f in df.columns]
            if available:
                logger.warning(
                    f"[{self.AGENT_NAME}] Features not found: {missing_features}. "
                    f"Falling back to: {available}"
                )
                features = available
            else:
                raise ValueError(f"No usable features found. Missing: {missing_features}")

        result = await sklearn_mcp_server.execute_tool("train_model", {
            "df_id":          df_id,
            "features":       features,
            "target":         target,
            "model_type":     model_type,
            "params":         model_params,
            "test_size":      test_size,
            "cross_validate": cross_validate,
        })

        result["interpretation"] = self._interpret_model_result(result, features)

        # 记录模型信息到会话（用于后续 predict/evaluate）
        await session_manager.record_model(session_id, {
            "model_id":   result["model_id"],
            "model_type": model_type,
            "features":   features,
            "accuracy":   result["metrics"]["accuracy"],
        })

        return result

    # ─────────────────── 模型预测 ────────────────────────────── #

    async def _predict(self, session_id: str, params: Dict) -> Dict:
        """
        使用已训练模型对单条样本进行预测。

        若未指定 ``model_id``，自动使用会话中最新训练的模型。

        Args:
            session_id: 会话 ID。
            params:     可含 ``model_id`` (str) 和 ``input_data`` (dict，特征名→值）。

        Returns:
            dict，包含 ``prediction``（0/1）、``probability`` 和 ``interpretation``。
        """
        model_id: Optional[str] = params.get("model_id")
        input_data: Dict = params.get("input_data", {})

        if not model_id:
            models = await session_manager.list_models(session_id)
            if not models:
                raise ValueError("未找到已训练的模型，请先训练再进行预测。")
            model_id = models[-1]["model_id"]

        result = await sklearn_mcp_server.execute_tool("predict", {
            "model_id":   model_id,
            "input_data": input_data,
        })
        result["interpretation"] = self._interpret_prediction(result)
        return result

    # ─────────────────── 模型评估 ────────────────────────────── #

    async def _evaluate_model(self, session_id: str, params: Dict) -> Dict:
        """
        在测试集上评估模型性能。

        Args:
            session_id: 会话 ID。
            params:     可含 ``model_id`` (str) 和 ``test_df_id`` (str) 指定测试集。

        Returns:
            dict，包含 ``metrics``、``classification_report`` 和 ``interpretation``。
        """
        model_id: Optional[str] = params.get("model_id")
        if not model_id:
            models = await session_manager.list_models(session_id)
            if not models:
                raise ValueError("未找到已训练的模型，请先训练再进行评估。")
            model_id = models[-1]["model_id"]

        test_df_id = params.get("test_df_id") or params.get("df_id")

        result = await sklearn_mcp_server.execute_tool("evaluate_model", {
            "model_id":    model_id,
            "test_df_id":  test_df_id,
        })
        result["interpretation"] = self._interpret_evaluation(result)
        return result

    # ─────────────────── 多模型对比 ─────────────────────────── #

    async def _compare_models(self, session_id: str, df_id: str, params: Dict) -> Dict:
        """
        在同一数据集上训练多个模型并横向对比性能指标。

        Args:
            session_id: 会话 ID（保留参数）。
            df_id:      DataFrame ID。
            params:     可含 ``model_types`` (list)、``features`` (list)、
                        ``target`` (str)、``test_size`` (float)。

        Returns:
            dict，包含各模型指标对比和 ``interpretation``（最佳模型说明）。
        """
        result = await sklearn_mcp_server.execute_tool("compare_models", {
            "df_id":       df_id,
            "features":    params.get("features", self.DEFAULT_FEATURES),
            "target":      params.get("target", "Survived"),
            "model_types": params.get("model_types", ["rf", "lr", "dt"]),
            "test_size":   params.get("test_size", 0.2),
        })

        if result.get("best_model"):
            best_name = self.MODEL_TYPE_NAMES.get(
                result["best_model"], result["best_model"]
            )
            result["interpretation"] = f"在对比的模型中，{best_name}表现最好。"

        return result

    # ─────────────────── 特征重要性 ─────────────────────────── #

    async def _get_feature_importance(self, session_id: str, params: Dict) -> Dict:
        """
        获取已训练模型的特征重要性排序（仅支持树模型）。

        Args:
            session_id: 会话 ID。
            params:     可含 ``model_id`` (str)。

        Returns:
            dict，包含 ``feature_importance`` 列表、``top_features`` 和 ``interpretation``。
        """
        model_id: Optional[str] = params.get("model_id")
        if not model_id:
            models = await session_manager.list_models(session_id)
            if not models:
                raise ValueError("未找到已训练的模型，请先训练再查看特征重要性。")
            model_id = models[-1]["model_id"]

        result = await sklearn_mcp_server.execute_tool("feature_importance", {
            "model_id": model_id,
        })

        if result:
            top_features = sorted(result, key=lambda x: x["importance"], reverse=True)[:3]
            result = {
                "feature_importance": result,
                "top_features":       top_features,
                "interpretation":     (
                    f"最重要的特征是：{', '.join(f['feature'] for f in top_features)}。"
                ),
            }

        return result

    # ──────────────────── 辅助方法 ───────────────────────────── #

    @staticmethod
    def _normalize_model_type(raw: str) -> str:
        """
        将用户输入的模型类型字符串标准化为内部代码。

        Args:
            raw: 原始模型类型字符串（大小写不敏感）。

        Returns:
            标准化后的模型类型代码（"rf"/"lr"/"svm"/"dt"），默认为 "rf"。
        """
        raw = raw.lower()
        if "random" in raw or raw == "rf":
            return "rf"
        if "log" in raw or "lr" in raw or "linear" in raw:
            return "lr"
        if "svm" in raw or "svc" in raw:
            return "svm"
        if "tree" in raw or "dt" in raw or "decision" in raw:
            return "dt"
        return "rf"  # 无法识别时默认随机森林

    def _interpret_model_result(self, result: Dict, features: List[str]) -> str:
        """根据训练结果生成文本解读（准确率、F1、交叉验证）。"""
        metrics = result.get("metrics", {})
        accuracy = metrics.get("accuracy", 0)
        f1 = metrics.get("f1_score", 0)

        perf = "优秀" if accuracy > 0.8 else ("良好" if accuracy > 0.7 else "一般，建议调参或特征工程")
        text = (
            f"模型训练完成：准确率 {accuracy:.2%}，F1 分数 {f1:.3f}，表现{perf}。"
            f"使用了 {len(features)} 个特征。"
        )
        if result.get("cv_scores"):
            cv_mean = result.get("cv_mean", 0)
            cv_std = result.get("cv_std", 0)
            text += f" 五折交叉验证均值 {cv_mean:.2%}（±{cv_std:.3f}）。"
        return text

    def _interpret_prediction(self, result: Dict) -> str:
        """根据预测结果生成自然语言解读。"""
        prediction = result.get("prediction", 0)
        probability = result.get("probability", 0)

        if prediction == 1:
            base = f"预测结果：**生还**（生还概率 {probability:.2%}）。"
            if probability > 0.7:
                return base + "该乘客生还可能性很高。"
            if probability > 0.5:
                return base + "该乘客生还可能性较大。"
            return base + "该乘客生还可能性不高，但模型倾向于生还。"
        else:
            base = f"预测结果：**未生还**（生还概率 {probability:.2%}）。"
            if probability < 0.3:
                return base + "该乘客生还可能性很低。"
            if probability < 0.5:
                return base + "该乘客生还可能性不高。"
            return base + "该乘客有一定生还可能，但模型倾向于未生还。"

    def _interpret_evaluation(self, result: Dict) -> str:
        """根据评估结果生成自然语言解读。"""
        metrics = result.get("metrics", {})
        accuracy = metrics.get("accuracy", 0)
        f1 = metrics.get("f1_score", 0)

        text = f"模型评估完成：测试集准确率 {accuracy:.2%}，F1 分数 {f1:.3f}。"
        report = result.get("classification_report", {})
        survived_metrics = report.get("生还", {})
        if survived_metrics:
            precision = survived_metrics.get("precision", 0)
            recall = survived_metrics.get("recall", 0)
            text += f" 对生还者预测精确率 {precision:.2%}，召回率 {recall:.2%}。"
        return text


# 单例实例，由 main.py 注册到 A2A 协议
model_agent = ModelAgent()