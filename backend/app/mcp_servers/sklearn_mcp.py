"""
Sklearn MCP Server - 机器学习工具集
提供模型训练、预测、评估等功能
"""
import pandas as pd
import numpy as np
import time
import json
from typing import List, Dict, Any, Optional, Tuple
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import joblib
import base64
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO

from app.core.session_manager import session_manager
from app.utils.logger import get_logger

logger = get_logger(__name__)


class SklearnMCPServer:
    """
    Sklearn MCP Server
    
    提供机器学习工具:
    - train_model: 训练模型
    - predict: 预测
    - evaluate_model: 评估模型
    - feature_importance: 特征重要性
    - compare_models: 多模型对比
    """
    
    def __init__(self):
        self.tools = {
            "train_model": self.train_model,
            "predict": self.predict,
            "evaluate_model": self.evaluate_model,
            "feature_importance": self.feature_importance,
            "compare_models": self.compare_models
        }
        
        # 模型类型映射
        self.model_map = {
            "rf": RandomForestClassifier,
            "lr": LogisticRegression,
            "svm": SVC,
            "dt": DecisionTreeClassifier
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
        
        logger.info(f"Executing Sklearn tool: {tool_name}")
        return await self.tools[tool_name](**params)
    
    def _prepare_data(self, df: pd.DataFrame, features: List[str], target: str) -> Tuple:
        """
        准备训练数据
        
        Args:
            df: DataFrame
            features: 特征列
            target: 目标列
            
        Returns:
            X, y
        """
        # 处理缺失值
        X = df[features].copy()
        y = df[target].copy()
        
        # 处理分类特征
        categorical_cols = X.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            X[col] = pd.Categorical(X[col]).codes
        
        # 处理数值特征的缺失值
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            # 修复 Bug #13: 使用赋值语法替代 inplace=True，兼容 pandas >= 2.0
            X[col] = X[col].fillna(X[col].mean())
        
        return X, y
    
    def _fig_to_base64(self, fig) -> str:
        """将matplotlib图表转换为base64编码"""
        buf = BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close(fig)
        return img_base64
    
    async def train_model(self, df_id: str, features: List[str], target: str = "Survived",
                        model_type: str = "rf", params: Optional[Dict] = None,
                        test_size: float = 0.2, cross_validate: bool = True) -> Dict:
        """
        训练模型
        
        Args:
            df_id: DataFrame ID
            features: 特征列
            target: 目标列
            model_type: 模型类型 (rf, lr, svm, dt)
            params: 模型参数
            test_size: 测试集比例
            cross_validate: 是否进行交叉验证
            
        Returns:
            训练结果
        """
        df = await session_manager.load_dataframe_by_id(df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {df_id}")
        
        session_id = session_manager._extract_session_from_df_id(df_id)
        
        # 准备数据
        X, y = self._prepare_data(df, features, target)
        
        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # 获取模型类
        model_class = self.model_map.get(model_type)
        if model_class is None:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # 设置默认参数
        default_params = {
            "rf": {"n_estimators": 100, "max_depth": 10, "random_state": 42},
            "lr": {"max_iter": 1000, "random_state": 42},
            "svm": {"probability": True, "random_state": 42},
            "dt": {"max_depth": 10, "random_state": 42}
        }
        
        if params is None:
            params = default_params.get(model_type, {})
        
        # 训练模型
        model = model_class(**params)
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        # 预测
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
        
        # 计算指标
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # ROC AUC
        if y_pred_proba is not None:
            roc_auc = roc_auc_score(y_test, y_pred_proba[:, 1])
        else:
            roc_auc = None
        
        # 混淆矩阵
        cm = confusion_matrix(y_test, y_pred).tolist()
        
        # 交叉验证
        cv_scores = None
        if cross_validate:
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            cv_scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
            cv_scores = cv_scores.tolist()
        
        # 保存模型
        model_data = {
            "model": model,
            "type": model_type,
            "features": features,
            "target": target,
            "params": params,
            "metrics": {
                "accuracy": accuracy,
                "f1": f1,
                "roc_auc": roc_auc
            },
            "training_time": training_time,
            "feature_names": features
        }
        
        model_id = await session_manager.save_model(session_id, model_data)
        
        # 生成混淆矩阵热力图
        cm_fig, cm_ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['未生还', '生还'], 
                    yticklabels=['未生还', '生还'],
                    ax=cm_ax)
        cm_ax.set_xlabel('预测')
        cm_ax.set_ylabel('实际')
        cm_ax.set_title('混淆矩阵')
        cm_base64 = self._fig_to_base64(cm_fig)
        
        return {
            "model_id": model_id,
            "model_type": model_type,
            "metrics": {
                "accuracy": round(accuracy, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(roc_auc, 4) if roc_auc else None,
                "training_time": round(training_time, 3)
            },
            "confusion_matrix": cm,
            "confusion_matrix_image": cm_base64,
            "cv_scores": cv_scores,
            "cv_mean": round(np.mean(cv_scores), 4) if cv_scores else None,
            "cv_std": round(np.std(cv_scores), 4) if cv_scores else None,
            "feature_importance": await self._get_feature_importance(model, features)
        }
    
    async def _get_feature_importance(self, model, feature_names: List[str]) -> List[Dict]:
        """获取特征重要性"""
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_[0]) if model.coef_.ndim > 1 else np.abs(model.coef_)
        else:
            return []
        
        # 排序
        feature_importance = [
            {"feature": name, "importance": round(float(imp), 4)}
            for name, imp in zip(feature_names, importances)
        ]
        feature_importance.sort(key=lambda x: x["importance"], reverse=True)
        
        return feature_importance
    
    async def predict(self, model_id: str, input_data: Dict[str, Any]) -> Dict:
        """
        使用模型进行预测
        
        Args:
            model_id: 模型ID
            input_data: 输入特征
            
        Returns:
            预测结果
        """
        # 加载模型
        model_data = await session_manager.load_model_by_id(model_id)
        if model_data is None:
            raise ValueError(f"Model not found: {model_id}")
        
        model = model_data["model"]
        features = model_data["features"]
        
        # 准备输入数据
        X_input = pd.DataFrame([input_data])[features]
        
        # 处理分类特征
        categorical_cols = X_input.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            X_input[col] = pd.Categorical(X_input[col]).codes
        
        # 预测
        prediction = int(model.predict(X_input)[0])
        
        # 预测概率
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_input)[0]
            probability = float(proba[1])  # 生还概率
        else:
            probability = float(prediction)
        
        return {
            "prediction": prediction,
            "probability": round(probability, 4),
            "class_name": "生还" if prediction == 1 else "未生还",
            "input_features": input_data
        }
    
    async def evaluate_model(self, model_id: str, test_df_id: str) -> Dict:
        """
        评估模型
        
        Args:
            model_id: 模型ID
            test_df_id: 测试DataFrame ID
            
        Returns:
            评估结果
        """
        # 加载模型
        model_data = await session_manager.load_model_by_id(model_id)
        if model_data is None:
            raise ValueError(f"Model not found: {model_id}")
        
        model = model_data["model"]
        features = model_data["features"]
        target = model_data.get("target", "Survived")
        
        # 加载测试数据
        df = await session_manager.load_dataframe_by_id(test_df_id)
        if df is None:
            raise ValueError(f"DataFrame not found: {test_df_id}")
        
        # 准备数据
        X, y = self._prepare_data(df, features, target)
        
        # 预测
        y_pred = model.predict(X)
        y_pred_proba = model.predict_proba(X) if hasattr(model, "predict_proba") else None
        
        # 计算指标
        accuracy = accuracy_score(y, y_pred)
        f1 = f1_score(y, y_pred)
        
        if y_pred_proba is not None:
            roc_auc = roc_auc_score(y, y_pred_proba[:, 1])
        else:
            roc_auc = None
        
        # 分类报告
        report = classification_report(y, y_pred, output_dict=True, target_names=['未生还', '生还'])
        
        # 混淆矩阵
        cm = confusion_matrix(y, y_pred).tolist()
        
        return {
            "metrics": {
                "accuracy": round(accuracy, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(roc_auc, 4) if roc_auc else None
            },
            "classification_report": report,
            "confusion_matrix": cm,
            "test_size": len(df)
        }
    
    async def feature_importance(self, model_id: str) -> List[Dict]:
        """
        获取特征重要性
        
        Args:
            model_id: 模型ID
            
        Returns:
            特征重要性列表
        """
        model_data = await session_manager.load_model_by_id(model_id)
        if model_data is None:
            raise ValueError(f"Model not found: {model_id}")
        
        model = model_data["model"]
        features = model_data.get("feature_names", model_data.get("features", []))
        
        return await self._get_feature_importance(model, features)
    
    async def compare_models(self, df_id: str, features: List[str], target: str = "Survived",
                            model_types: List[str] = ["rf", "lr", "dt"],
                            test_size: float = 0.2) -> Dict:
        """
        多模型对比
        
        Args:
            df_id: DataFrame ID
            features: 特征列
            target: 目标列
            model_types: 模型类型列表
            test_size: 测试集比例
            
        Returns:
            模型对比结果
        """
        results = []
        
        for model_type in model_types:
            try:
                result = await self.train_model(
                    df_id=df_id,
                    features=features,
                    target=target,
                    model_type=model_type,
                    test_size=test_size,
                    cross_validate=True
                )
                results.append({
                    "model_type": model_type,
                    "metrics": result["metrics"],
                    "cv_mean": result.get("cv_mean"),
                    "cv_std": result.get("cv_std")
                })
            except Exception as e:
                logger.error(f"Model {model_type} training failed: {str(e)}")
        
        # 按准确率排序
        results.sort(key=lambda x: x["metrics"]["accuracy"], reverse=True)
        
        # 生成对比图
        fig, ax = plt.subplots(figsize=(10, 6))
        
        model_names = [r["model_type"] for r in results]
        accuracies = [r["metrics"]["accuracy"] for r in results]
        f1_scores = [r["metrics"]["f1_score"] for r in results]
        
        x = np.arange(len(model_names))
        width = 0.35
        
        ax.bar(x - width/2, accuracies, width, label='准确率', color='#4ecdc4')
        ax.bar(x + width/2, f1_scores, width, label='F1分数', color='#ff6b6b')
        
        ax.set_xlabel('模型类型')
        ax.set_ylabel('分数')
        ax.set_title('模型性能对比')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # 添加数值标签
        for i, v in enumerate(accuracies):
            ax.text(i - width/2, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
        for i, v in enumerate(f1_scores):
            ax.text(i + width/2, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
        
        comparison_img = self._fig_to_base64(fig)
        
        return {
            "results": results,
            "best_model": results[0]["model_type"] if results else None,
            "comparison_chart": comparison_img,
            "features": features
        }


# 单例模式
sklearn_mcp_server = SklearnMCPServer()