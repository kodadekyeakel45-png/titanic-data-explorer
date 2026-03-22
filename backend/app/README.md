# 泰坦尼克号数据探索助手

基于LangChain和大语言模型的数据探索助手，支持通过自然语言对话完成数据分析工作流。

## 功能特性

- 📊 **数据摘要**：自动统计均值、方差、缺失值、相关性矩阵
- 📈 **可视化探索**：生成直方图、热力图、箱线图、生存率分析图
- 🤖 **机器学习**：训练分类模型（随机森林、逻辑回归、SVM、决策树）
- 🔍 **数据过滤**：支持条件查询、分组统计
- 📝 **报告生成**：自动生成Markdown格式的分析报告

## 技术架构

- **后端框架**：FastAPI
- **Agent框架**：LangChain + 通义千问
- **通信协议**：A2A (Agent-to-Agent)
- **工具封装**：MCP Server (Pandas, Visualization, Sklearn)
- **数据存储**：Redis + 内存缓存
- **部署方式**：支持单体或微服务部署

## 快速开始

### 环境要求

- Python 3.9+
- Redis (可选)
- 阿里云通义千问API密钥

### 安装步骤

1. 克隆项目

```bash
git clone https://github.com/your-repo/titanic-data-explorer.git
cd titanic-data-explorer
