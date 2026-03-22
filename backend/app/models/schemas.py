"""
数据模型模块 - 定义所有数据结构和Schema
"""
from typing import Optional, List, Dict, Any, Union
from pydantic import BaseModel, Field
from datetime import datetime
import uuid


class A2AMessage(BaseModel):
    """A2A协议消息模型"""
    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    from_agent: str
    to_agent: str
    intent: str
    payload: Dict[str, Any] = Field(default_factory=dict)
    session_context: Dict[str, Any] = Field(default_factory=dict)
    callback_url: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.now)


class A2AResult(BaseModel):
    """A2A协议结果模型"""
    task_id: str
    from_agent: str
    status: str  # "success", "error", "processing"
    result: Dict[str, Any] = Field(default_factory=dict)
    artifacts: Optional[List[Dict[str, Any]]] = None
    error_message: Optional[str] = None


class UserQuery(BaseModel):
    """用户查询模型"""
    session_id: Optional[str] = None
    query: str
    history: Optional[List[Dict[str, str]]] = None


class AgentResponse(BaseModel):
    """Agent响应模型"""
    session_id: str
    task_id: str
    text_response: str
    artifacts: Optional[List[Dict[str, Any]]] = None
    status: str = "success"


class DataFrameInfo(BaseModel):
    """DataFrame信息模型"""
    df_id: str
    shape: tuple
    columns: List[str]
    dtypes: Dict[str, str]
    memory_usage: int
    created_at: datetime


class StatSummary(BaseModel):
    """统计摘要模型"""
    columns: List[str]
    basic_stats: Dict[str, Dict[str, float]]
    missing_values: Dict[str, int]
    data_types: Dict[str, str]
    correlation_matrix: Optional[Dict[str, Dict[str, float]]] = None
    group_stats: Optional[Dict[str, Any]] = None


class VisualizationResult(BaseModel):
    """可视化结果模型"""
    chart_type: str
    image_base64: str
    title: Optional[str] = None
    description: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ModelTrainingResult(BaseModel):
    """模型训练结果模型"""
    model_id: str
    model_type: str
    accuracy: float
    f1_score: float
    roc_auc: Optional[float] = None
    confusion_matrix: List[List[int]]
    feature_importance: Optional[List[Dict[str, float]]] = None
    cv_scores: Optional[List[float]] = None
    training_time: float


class PredictionResult(BaseModel):
    """预测结果模型"""
    prediction: int
    probability: float
    class_name: str = Field(default="未生还/生还", description="0:未生还, 1:生还")
    input_features: Dict[str, Any]


class FunctionCall(BaseModel):
    """Function Call模型"""
    name: str
    description: str
    parameters: Dict[str, Any]


class IntentClassification(BaseModel):
    """意图分类结果"""
    primary_intent: str  # "summary", "plot", "train", "predict", "query", "complex"
    target_agents: List[str]
    confidence: float
    extracted_params: Dict[str, Any]