"""
会话管理模块 - 管理用户会话和DataFrame状态
"""
import pickle
import hashlib
import redis.asyncio as redis
from typing import Optional, Dict, Any
from datetime import timedelta
import pandas as pd

from app.config import settings
from app.utils.logger import get_logger
from app.models.schemas import DataFrameInfo

logger = get_logger(__name__)


class SessionManager:
    """
    会话管理器
    负责用户会话状态、DataFrame缓存的管理
    """
    
    def __init__(self):
        self.redis_client = None
        self._dataframes: Dict[str, pd.DataFrame] = {}  # 内存缓存：key = "df:{session_id}:{df_id}"
        self._models: Dict[str, Any] = {}               # 内存缓存：key = "model:{session_id}:{model_id}"
        self._sessions: Dict[str, Dict] = {}            # 会话信息：key = "session:{session_id}"
    async def initialize(self):
        """初始化Redis连接"""
        try:
            self.redis_client = redis.Redis(
                host=settings.REDIS_HOST,
                port=settings.REDIS_PORT,
                db=settings.REDIS_DB,
                password=settings.REDIS_PASSWORD,
                decode_responses=False  # 二进制数据需要保持bytes
            )
            await self.redis_client.ping()
            logger.info("Redis connection established")
        except Exception as e:
            logger.warning(f"Redis connection failed, using in-memory storage: {str(e)}")
            self.redis_client = None
    
    async def create_session(self, session_id: str) -> bool:
        """
        创建新会话
        
        Args:
            session_id: 会话ID
            
        Returns:
            是否成功
        """
        session_data = {
            "created_at": pd.Timestamp.now().isoformat(),
            "last_active": pd.Timestamp.now().isoformat(),
            "dataframes": [],
            "models": [],
            "conversation_history": []  # 对话历史: [{"role": "user"|"assistant", "content": ...}]
        }
        
        if self.redis_client:
            await self.redis_client.setex(
                f"session:{session_id}",
                timedelta(hours=24),
                pickle.dumps(session_data)
            )
        else:
            self._sessions[f"session:{session_id}"] = session_data
            
        logger.info(f"Session {session_id} created")
        return True
    
    async def get_session(self, session_id: str) -> Optional[Dict]:
        """获取会话信息"""
        if self.redis_client:
            data = await self.redis_client.get(f"session:{session_id}")
            return pickle.loads(data) if data else None
        else:
            return self._sessions.get(f"session:{session_id}")
    
    async def save_dataframe(self, session_id: str, df: pd.DataFrame, name: str = "main") -> str:
        """
        保存DataFrame到会话
        
        Args:
            session_id: 会话ID
            df: DataFrame对象
            name: DataFrame名称
            
        Returns:
            DataFrame ID
        """
        df_id = hashlib.md5(f"{session_id}_{name}_{pd.Timestamp.now()}".encode()).hexdigest()[:12]
        
        # 保存DataFrame
        df_key = f"df:{session_id}:{df_id}"
        df_data = pickle.dumps(df)
        
        if self.redis_client:
            await self.redis_client.setex(df_key, timedelta(hours=24), df_data)
        else:
            self._dataframes[df_key] = df
        
        # 更新会话信息
        session = await self.get_session(session_id)
        if session:
            session["dataframes"].append({
                "df_id": df_id,
                "name": name,
                "shape": df.shape,
                "columns": df.columns.tolist(),
                "saved_at": pd.Timestamp.now().isoformat()
            })
            session["last_active"] = pd.Timestamp.now().isoformat()
            
            if self.redis_client:
                await self.redis_client.setex(
                    f"session:{session_id}",
                    timedelta(hours=24),
                    pickle.dumps(session)
                )
            else:
                self._sessions[f"session:{session_id}"] = session
        
        logger.info(f"DataFrame saved: {df_id}, shape: {df.shape}")
        return df_id
    
    async def load_dataframe(self, session_id: str, df_id: str) -> Optional[pd.DataFrame]:
        """
        加载DataFrame
        
        Args:
            session_id: 会话ID
            df_id: DataFrame ID
            
        Returns:
            DataFrame对象或None
        """
        df_key = f"df:{session_id}:{df_id}"
        
        if self.redis_client:
            data = await self.redis_client.get(df_key)
            return pickle.loads(data) if data else None
        else:
            return self._dataframes.get(df_key)
    
    async def list_dataframes(self, session_id: str) -> list:
        """列出会话中的所有DataFrame"""
        session = await self.get_session(session_id)
        return session.get("dataframes", []) if session else []
    
    async def save_model(self, session_id: str, model_data: Dict) -> str:
        """
        保存模型到会话
        
        Args:
            session_id: 会话ID
            model_data: 模型数据
            
        Returns:
            模型ID
        """
        model_id = hashlib.md5(f"{session_id}_model_{pd.Timestamp.now()}".encode()).hexdigest()[:12]
        
        # 保存模型
        model_key = f"model:{session_id}:{model_id}"
        model_bytes = pickle.dumps(model_data)
        
        if self.redis_client:
            await self.redis_client.setex(model_key, timedelta(hours=24), model_bytes)
        else:
            self._models[model_key] = model_data
        
        # 更新会话
        session = await self.get_session(session_id)
        if session:
            session["models"].append({
                "model_id": model_id,
                "type": model_data.get("type"),
                "saved_at": pd.Timestamp.now().isoformat()
            })
            session["last_active"] = pd.Timestamp.now().isoformat()
            
            if self.redis_client:
                await self.redis_client.setex(
                    f"session:{session_id}",
                    timedelta(hours=24),
                    pickle.dumps(session)
                )
            else:
                self._sessions[f"session:{session_id}"] = session
        
        return model_id
    
    async def load_model(self, session_id: str, model_id: str) -> Optional[Dict]:
        """加载模型"""
        model_key = f"model:{session_id}:{model_id}"
        
        if self.redis_client:
            data = await self.redis_client.get(model_key)
            return pickle.loads(data) if data else None
        else:
            return self._models.get(model_key)
        
    # 添加到 app/core/session_manager.py 的 SessionManager 类中
    async def set_current_df(self, session_id: str, df_id: str):
        """
        设置当前使用的DataFrame
        
        Args:
            session_id: 会话ID
            df_id: DataFrame ID
        """
        session = await self.get_session(session_id)
        if session:
            session["current_df_id"] = df_id
            await self._save_session(session_id, session)


    async def get_current_df(self, session_id: str) -> Optional[str]:
        """
        获取当前使用的DataFrame ID
        
        Args:
            session_id: 会话ID
            
        Returns:
            DataFrame ID
        """
        session = await self.get_session(session_id)
        return session.get("current_df_id") if session else None


    async def list_models(self, session_id: str) -> list:
        """
        列出会话中的所有模型
        
        Args:
            session_id: 会话ID
            
        Returns:
            模型列表
        """
        session = await self.get_session(session_id)
        return session.get("models", []) if session else []


    async def record_model(self, session_id: str, model_info: Dict):
        """
        记录模型信息
        
        Args:
            session_id: 会话ID
            model_info: 模型信息
        """
        session = await self.get_session(session_id)
        if session:
            if "models" not in session:
                session["models"] = []
            session["models"].append(model_info)
            await self._save_session(session_id, session)


    async def load_model_by_id(self, model_id: str) -> Optional[Dict]:
        """
        根据model_id加载模型（自动在内存/Redis中搜索）
        
        Args:
            model_id: 模型ID（12位短hash）
            
        Returns:
            模型数据
        """
        if self.redis_client:
            # Redis 模式：使用 KEYS 模式搜索
            try:
                pattern = f"model:*:{model_id}"
                keys = await self.redis_client.keys(pattern)
                if keys:
                    data = await self.redis_client.get(keys[0])
                    return pickle.loads(data) if data else None
            except Exception as e:
                logger.error(f"Redis search failed: {str(e)}")
            return None
        else:
            # 内存模式：遍历查找匹配的key
            suffix = f":{model_id}"
            for key, value in self._models.items():
                if key.endswith(suffix):
                    return value
            return None


    async def load_dataframe_by_id(self, df_id: str) -> Optional[pd.DataFrame]:
        """
        根据df_id加载DataFrame（自动在内存/Redis中搜索）
        
        Args:
            df_id: DataFrame ID（12位短hash）
            
        Returns:
            DataFrame对象
        """
        if self.redis_client:
            # Redis 模式：使用 KEYS 模式搜索
            try:
                pattern = f"df:*:{df_id}"
                keys = await self.redis_client.keys(pattern)
                if keys:
                    data = await self.redis_client.get(keys[0])
                    return pickle.loads(data) if data else None
            except Exception as e:
                logger.error(f"Redis search failed: {str(e)}")
            return None
        else:
            # 内存模式：遍历查找匹配的key
            suffix = f":{df_id}"
            for key, value in self._dataframes.items():
                if key.startswith("df:") and key.endswith(suffix):
                    return value
            return None


    def _extract_session_from_df_id(self, df_id: str) -> Optional[str]:
        """
        从DataFrame ID中提取会话ID
        
        Args:
            df_id: DataFrame ID
            
        Returns:
            会话ID
        """
        parts = df_id.split(":")
        if len(parts) >= 2:
            return parts[1]
        return None


    async def _save_session(self, session_id: str, session_data: Dict):
        """
        保存会话数据
        
        Args:
            session_id: 会话ID
            session_data: 会话数据
        """
        if self.redis_client:
            await self.redis_client.setex(
                f"session:{session_id}",
                timedelta(hours=24),
                pickle.dumps(session_data)
            )
        else:
            self._sessions[f"session:{session_id}"] = session_data


    async def append_history(self, session_id: str, role: str, content: str, max_turns: int = 20):
        """
        追加一条消息到会话对话历史

        Args:
            session_id: 会话ID
            role: 角色，'user' 或 'assistant'
            content: 消息内容
            max_turns: 保留的最大对话轮数（每轮含 user+assistant 两条消息）
        """
        session = await self.get_session(session_id)
        if not session:
            return
        history = session.get("conversation_history", [])
        history.append({"role": role, "content": content})
        # 只保留最近 max_turns 轮（每轮2条），防止 token 爆炸
        max_msgs = max_turns * 2
        if len(history) > max_msgs:
            history = history[-max_msgs:]
        session["conversation_history"] = history
        session["last_active"] = pd.Timestamp.now().isoformat()
        await self._save_session(session_id, session)

    async def get_history(self, session_id: str) -> list:
        """
        获取会话对话历史

        Args:
            session_id: 会话ID

        Returns:
            对话历史列表 [{"role": ..., "content": ...}]
        """
        session = await self.get_session(session_id)
        return session.get("conversation_history", []) if session else []


# 单例模式
session_manager = SessionManager()