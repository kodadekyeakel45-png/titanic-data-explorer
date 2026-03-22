"""
配置文件模块 - 管理应用所有配置项
"""

import os
from typing import Optional
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):
    """应用配置类"""

    # 项目基本信息
    PROJECT_NAME: str = "泰坦尼克号数据探索助手"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"

    # 环境配置
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")
    DEBUG: bool = ENVIRONMENT == "development"

    # 服务器配置
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))

    # 数据库配置
    DATAFRAME_STORAGE_PATH: str = os.getenv(
        "DATAFRAME_STORAGE_PATH", "./data/dataframes"
    )

    # Redis配置（用于会话管理）
    REDIS_HOST: str = os.getenv("REDIS_HOST", "localhost")
    REDIS_PORT: int = int(os.getenv("REDIS_PORT", "6379"))
    REDIS_DB: int = int(os.getenv("REDIS_DB", "0"))
    REDIS_PASSWORD: Optional[str] = os.getenv("REDIS_PASSWORD")

    # LLM配置（DeepSeek）
    LLM_MODEL: str = os.getenv("LLM_MODEL", "deepseek-chat")
    DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "")
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")

    # A2A协议配置
    A2A_CALLBACK_BASE_URL: str = os.getenv(
        "A2A_CALLBACK_BASE_URL", "http://localhost:8000/a2a/result"
    )

    # MCP Server配置
    MCP_PANDAS_SERVER: str = os.getenv("MCP_PANDAS_SERVER", "stdio")
    MCP_VIZ_SERVER: str = os.getenv("MCP_VIZ_SERVER", "stdio")
    MCP_SKLEARN_SERVER: str = os.getenv("MCP_SKLEARN_SERVER", "stdio")

    # 日志配置
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE: str = os.getenv("LOG_FILE", "./logs/app.log")

    # Context Engine 配置
    ENABLE_QUERY_REWRITE: bool = (
        os.getenv("ENABLE_QUERY_REWRITE", "true").lower() == "true"
    )
    CONTEXT_MAX_HISTORY_TURNS: int = int(os.getenv("CONTEXT_MAX_HISTORY_TURNS", "6"))
    CONTEXT_MAX_KNOWLEDGE_SNIPPETS: int = int(
        os.getenv("CONTEXT_MAX_KNOWLEDGE_SNIPPETS", "3")
    )
    CONTEXT_MAX_TOTAL_TOKENS: int = int(os.getenv("CONTEXT_MAX_TOTAL_TOKENS", "4000"))
    ENABLE_RESULT_VALIDATION: bool = (
        os.getenv("ENABLE_RESULT_VALIDATION", "true").lower() == "true"
    )

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
