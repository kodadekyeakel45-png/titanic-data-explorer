"""
A2A协议模块 - Agent间通信协议实现
"""
import asyncio
import json
import aiohttp
from typing import Dict, Any, Optional, Callable, Awaitable
from datetime import datetime
import uuid

from app.models.schemas import A2AMessage, A2AResult
from app.utils.logger import get_logger
from app.config import settings

logger = get_logger(__name__)


class A2AProtocol:
    """
    Agent-to-Agent通信协议处理器
    负责Agent之间的消息路由、分发和结果回调
    """
    
    def __init__(self):
        self._message_handlers: Dict[str, Callable[[A2AMessage], Awaitable[A2AResult]]] = {}
        self._pending_tasks: Dict[str, asyncio.Future] = {}
        self._session_manager = None  # 将在初始化时设置
    
    def register_agent(self, agent_name: str, handler: Callable[[A2AMessage], Awaitable[A2AResult]]):
        """
        注册Agent消息处理器
        
        Args:
            agent_name: Agent名称
            handler: 消息处理函数
        """
        self._message_handlers[agent_name] = handler
        logger.info(f"Agent {agent_name} registered")
    
    async def send_message(self, message: A2AMessage) -> A2AResult:
        """
        发送A2A消息
        
        Args:
            message: A2A消息对象
            
        Returns:
            A2A结果对象
        """
        logger.info(f"Sending A2A message: {message.task_id} from {message.from_agent} to {message.to_agent}")
        
        # 如果目标Agent已注册，直接调用
        if message.to_agent in self._message_handlers:
            handler = self._message_handlers[message.to_agent]
            try:
                result = await handler(message)
                logger.info(f"Message {message.task_id} processed successfully by {message.to_agent}")
                return result
            except Exception as e:
                logger.error(f"Error processing message {message.task_id}: {str(e)}")
                return A2AResult(
                    task_id=message.task_id,
                    from_agent=message.to_agent,
                    status="error",
                    error_message=str(e)
                )
        
        # 否则，通过HTTP发送（分布式部署）
        else:
            return await self._send_http_message(message)
    
    async def _send_http_message(self, message: A2AMessage) -> A2AResult:
        """
        通过HTTP发送消息（用于分布式部署）
        """
        # 这里实现HTTP发送逻辑
        # 根据agent名称从服务发现获取URL
        agent_url = f"http://{message.to_agent}-service:8001/a2a/message"
        
        async with aiohttp.ClientSession() as session:
            try:
                async with session.post(
                    agent_url,
                    json=message.dict(),
                    timeout=aiohttp.ClientTimeout(total=30)
                ) as response:
                    result_data = await response.json()
                    return A2AResult(**result_data)
            except Exception as e:
                logger.error(f"HTTP message failed: {str(e)}")
                return A2AResult(
                    task_id=message.task_id,
                    from_agent=message.to_agent,
                    status="error",
                    error_message=f"HTTP communication failed: {str(e)}"
                )
    
    async def handle_callback(self, task_id: str, result: A2AResult):
        """
        处理异步回调结果
        
        Args:
            task_id: 任务ID
            result: 处理结果
        """
        if task_id in self._pending_tasks:
            future = self._pending_tasks.pop(task_id)
            future.set_result(result)
            logger.info(f"Callback received for task {task_id}")
    
    async def send_async_message(self, message: A2AMessage, timeout: int = 60) -> A2AResult:
        """
        发送异步消息并等待回调
        
        如果目标 Agent 已在本地注册，直接同步调用（避免 Future 死锁）。
        如果目标 Agent 是远程HTTP服务，才使用 Future + 回调 机制。
        
        Args:
            message: A2A消息
            timeout: 超时时间（秒）
            
        Returns:
            处理结果
        """
        # 如果目标 Agent 已本地注册，直接同步调用，不需要 Future
        if message.to_agent in self._message_handlers:
            return await self.send_message(message)
        
        # 远程 Agent：使用 Future + 回调机制
        future = asyncio.get_event_loop().create_future()
        self._pending_tasks[message.task_id] = future
        
        # 发送 HTTP 消息（不阻塞等待）
        await self._send_http_message(message)
        
        try:
            # 等待回调
            result = await asyncio.wait_for(future, timeout=timeout)
            return result
        except asyncio.TimeoutError:
            logger.error(f"Task {message.task_id} timeout")
            return A2AResult(
                task_id=message.task_id,
                from_agent=message.to_agent,
                status="error",
                error_message="Task timeout"
            )
        finally:
            self._pending_tasks.pop(message.task_id, None)


# 单例模式
a2a_protocol = A2AProtocol()