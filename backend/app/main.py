"""
主应用入口 - FastAPI应用
"""
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import json
import uuid

from app.config import settings
from app.core.session_manager import session_manager
from app.core.a2a_protocol import a2a_protocol
from app.agents.orchestrator_agent import orchestrator_agent, _NumpyEncoder
from app.agents.stats_agent import stats_agent
from app.agents.viz_agent import viz_agent
from app.agents.model_agent import model_agent
from app.agents.data_agent import data_agent
from app.models.schemas import UserQuery, A2AMessage, A2AResult
from app.utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动时
    logger.info("Starting Titanic Data Explorer API")
    
    # 初始化会话管理器
    await session_manager.initialize()
    
    # 注册Agent
    a2a_protocol.register_agent("stats_agent", stats_agent.process_message)
    a2a_protocol.register_agent("viz_agent", viz_agent.process_message)
    a2a_protocol.register_agent("model_agent", model_agent.process_message)
    a2a_protocol.register_agent("data_agent", data_agent.process_message)
    
    # 加载初始数据
    await _load_initial_data()
    
    yield
    
    # 关闭时
    logger.info("Shutting down Titanic Data Explorer API")


async def _load_initial_data():
    """加载初始数据 - 预加载泰坦尼克数据集到全局会话"""
    import os
    try:
        system_session_id = "system_default"
        await session_manager.create_session(system_session_id)
        
        # 检查数据文件是否存在
        data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "titanic_cleaned.csv")
        if os.path.exists(data_path):
            from app.mcp_servers.pandas_mcp import pandas_mcp_server
            await pandas_mcp_server.load_csv(path=data_path, session_id=system_session_id)
            logger.info(f"Default dataset loaded from {data_path}")
        else:
            logger.warning(f"Default dataset not found at {data_path}")
    except Exception as e:
        logger.error(f"Failed to load initial data: {str(e)}")


# 创建FastAPI应用
app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="泰坦尼克号数据探索助手API",
    lifespan=lifespan
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境需要限制
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """根路径"""
    return {
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "status": "running"
    }


@app.get("/api/health")
async def health_check():
    """健康检查"""
    return {"status": "healthy"}


@app.post("/api/v1/query")
async def process_query(query: UserQuery):
    """
    处理用户查询（HTTP接口）
    """
    if not query.session_id:
        query.session_id = str(uuid.uuid4())
        await session_manager.create_session(query.session_id)

    try:
        result = await orchestrator_agent.process_query(query)
        # 将本轮对话同步到服务端 session（防客户端刷新后丢失历史）
        if result.get("status") == "success" and query.session_id:
            await session_manager.append_history(query.session_id, "user", query.query)
            ai_text = result.get("text_response", "")
            if ai_text:
                await session_manager.append_history(query.session_id, "assistant", ai_text)
        # 使用 _NumpyEncoder 将结果安全序列化，防止 numpy.int64 等类型传入 JSONResponse 导致报错
        safe_content = json.loads(json.dumps(result, cls=_NumpyEncoder, ensure_ascii=False))
        return JSONResponse(content=safe_content)
    except Exception as e:
        logger.error(f"Query processing failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.websocket("/api/v1/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket接口，支持流式响应
    """
    await websocket.accept()
    
    try:
        # 获取或创建会话
        session_id = str(uuid.uuid4())
        await session_manager.create_session(session_id)
        await websocket.send_json({"type": "session", "session_id": session_id})
        
        while True:
            # 接收用户消息
            data = await websocket.receive_text()
            message = json.loads(data)
            
            query = UserQuery(
                session_id=message.get("session_id", session_id),
                query=message.get("query", ""),
                history=message.get("history", [])
            )
            
            # 处理查询
            await websocket.send_json({"type": "status", "status": "processing"})
            
            try:
                result = await orchestrator_agent.process_query(query)
                
                # 发送结果
                await websocket.send_json({
                    "type": "result",
                    "data": result
                })
                
                # 如果有制品，单独发送
                if result.get("artifacts"):
                    for artifact in result["artifacts"]:
                        await websocket.send_json({
                            "type": "artifact",
                            "data": artifact
                        })
                
            except Exception as e:
                await websocket.send_json({
                    "type": "error",
                    "error": str(e)
                })
            
    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected for session {session_id}")
    except Exception as e:
        logger.error(f"WebSocket error: {str(e)}")
    finally:
        await websocket.close()


@app.post("/a2a/message")
async def a2a_message_handler(message: A2AMessage):
    """
    A2A协议消息处理（用于Agent间通信）
    """
    logger.info(f"A2A message received: {message.task_id}")
    
    try:
        result = await a2a_protocol.send_message(message)
        return result
    except Exception as e:
        logger.error(f"A2A message handling failed: {str(e)}")
        return A2AResult(
            task_id=message.task_id,
            from_agent=message.to_agent,
            status="error",
            error_message=str(e)
        )


@app.post("/a2a/result/{task_id}")
async def a2a_callback_handler(task_id: str, result: A2AResult):
    """
    A2A协议回调处理
    """
    logger.info(f"A2A callback received for task {task_id}")
    await a2a_protocol.handle_callback(task_id, result)
    return {"status": "ok"}


@app.get("/api/v1/session/{session_id}/dataframes")
async def list_dataframes(session_id: str):
    """列出会话中的DataFrame"""
    dataframes = await session_manager.list_dataframes(session_id)
    return {"session_id": session_id, "dataframes": dataframes}


@app.get("/api/v1/session/{session_id}/dataframe/{df_id}/preview")
async def preview_dataframe(session_id: str, df_id: str, rows: int = 10):
    """预览DataFrame"""
    df = await session_manager.load_dataframe(session_id, df_id)
    if df is None:
        raise HTTPException(status_code=404, detail="DataFrame not found")
    
    return {
        "df_id": df_id,
        "shape": list(df.shape),
        "columns": df.columns.tolist(),
        "preview": df.head(rows).to_dict(orient="records")
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )