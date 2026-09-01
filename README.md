# RAG Demo - 基于 LangChain 的知识库问答系统

一个基于 **LangChain + Milvus + Ollama + Chainlit** 构建的 RAG（检索增强生成）知识库问答演示项目。

## 功能特性

- 📄 **多格式文档上传**：支持 TXT、PDF、DOCX、XLSX、Markdown 等格式
- 🧠 **智能文本分割**：基于语义的多级分割策略，保证检索质量
- 🔍 **向量检索**：使用 Milvus 向量数据库 + BGE-M3 Embedding 模型
- 🤖 **Agent 智能问答**：基于 LangGraph 构建的 Agent，支持工具调用和多步推理
- 💬 **双界面支持**：
  - **管理端**（Gradio）：知识库管理、文档上传、内容预览
  - **用户端**（Chainlit）：对话式问答交互
- 🌐 **多模型支持**：DeepSeek、OpenAI、Anthropic、通义千问、Ollama 等
- 🔗 **MCP 集成**：支持 MCP Server 工具扩展
- 🔎 **联网搜索**：集成 Tavily 搜索工具

## 技术栈

| 组件 | 技术 |
|------|------|
| 框架 | LangChain 1.x + LangGraph |
| 向量数据库 | Milvus |
| Embedding | BGE-M3 (1024维) |
| LLM | DeepSeek / Ollama / OpenAI / 通义千问 |
| 管理界面 | Gradio |
| 用户界面 | Chainlit |
| Agent 编排 | LangGraph + MCP |
| Web 服务 | FastAPI + Uvicorn |

## 项目结构

```
RAG_demo/
├── main.py                  # 项目入口
├── requirements_full.txt    # 依赖清单
├── rag/                     # 核心包
│   ├── app_admin.py         # 管理端（Gradio）
│   ├── app_user.py          # 用户端（Chainlit）
│   ├── config.py            # 配置文件
│   ├── knowledge_base.py    # 知识库服务
│   └── agent/               # Agent 模块
│       ├── agent_core.py    # Agent 核心逻辑
│       └── tools.py         # Agent 工具集
├── .chainlit/               # Chainlit 配置
└── .env                     # 环境变量（不提交）
```

## 快速开始

### 1. 环境准备

```bash
# 创建虚拟环境
python -m venv .venv

# 激活虚拟环境（Windows）
.venv\Scripts\activate

# 安装依赖
pip install -r requirements_full.txt
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env`，根据实际情况修改配置：

```env
# DeepSeek
DEEPSEEK_API_KEY=sk-xxx
DEEPSEEK_BASE_URL=https://api.deepseek.com

# Milvus
MILVUS_URI=http://localhost:19530
DB_NAME=rag_tutorial
COLLECTION_NAME=docs

# Embedding
EMBED_MODEL_NAME=Pro/BAAI/bge-m3
EMBED_DIM=1024

# Tavily 搜索
TAVILY_API_KEY=tvly-xxx
```

### 3. 启动服务

```bash
# 启动 Milvus（Docker）
docker-compose up -d

# 启动管理端（Gradio）
python -m rag.app_admin

# 启动用户端（Chainlit）
chainlit run rag/app_user.py
```

## 环境要求

- Python 3.11+
- Milvus 2.3+
- Ollama（可选，用于本地大模型）
- Docker（运行 Milvus）

## License

MIT