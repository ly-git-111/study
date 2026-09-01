# app_user.py
import sys
import os

# =========================
# 修复 Windows asyncio 问题
# =========================
if sys.platform == 'win32':
    import asyncio
    try:
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except Exception as e:
        print(f"⚠️ 设置事件循环策略失败: {e}")

# 添加当前目录和父目录到 Python 路径
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import chainlit as cl
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 尝试导入外部模块 - 使用完整的包路径
try:
    from rag.agent.agent_core import RAGAgent, create_default_agent, create_advanced_agent
    from rag.knowledge_base import KnowledgeBaseService
    from rag.agent.tools import get_all_tools, create_kb_tools
    HAS_MODULES = True
    logger.info("✅ 所有模块导入成功")
except ImportError as e:
    HAS_MODULES = False
    logger.warning(f"⚠️ 模块导入失败: {e}")
    logger.warning("将使用模拟模式运行")

# 全局变量
_kb_service = None
_agent = None


def get_kb_service():
    """获取知识库服务实例"""
    global _kb_service
    if _kb_service is None:
        if HAS_MODULES:
            try:
                _kb_service = KnowledgeBaseService()
                logger.info("✅ 知识库服务初始化成功")
            except Exception as e:
                logger.error(f"❌ 知识库服务初始化失败: {e}")
                _kb_service = None
        else:
            _kb_service = None
    return _kb_service


def get_agent(use_advanced: bool = False):
    """获取 Agent 实例"""
    global _agent
    if _agent is None:
        if HAS_MODULES:
            kb = get_kb_service()
            if kb is None:
                logger.error("❌ 知识库服务未初始化")
                return None

            logger.info(f"✅ kb 类型: {type(kb)}")

            if use_advanced:
                _agent = create_advanced_agent(kb)
            else:
                _agent = create_default_agent(kb)
        else:
            _agent = None
    return _agent


@cl.on_chat_start
async def start():
    """用户开始新会话时触发"""

    if HAS_MODULES:
        agent = get_agent(use_advanced=False)
        if agent is None:
            await cl.Message(
                content="""
⚠️ **知识库服务初始化失败**

请检查：
1. Milvus 服务是否已启动
2. 环境变量是否正确配置
3. 查看终端错误信息
                """
            ).send()
            return

        cl.user_session.set("agent", agent)

        # 显示工具列表
        tool_names = agent.get_tool_list()
        tools_info = "\n".join([f"- {name}" for name in tool_names])

        await cl.Message(
            content=f"""
🤖 **智能问答助手**

欢迎使用！我是基于知识库的智能问答系统。

💡 **功能已完整启用！**
- 📖 基于知识库回答问题
- 🔍 快速查找相关信息
- 💬 进行多轮对话
- 🛠️ 支持多种工具

**可用工具：**
{tools_info}

**试试问我：**
- "atguigu 助手是什么？"
- "基础版的价格是多少？"
- "帮我计算 123 * 456"
            """
        ).send()
    else:
        # 模拟模式
        await cl.Message(
            content="""
⚠️ **模拟模式运行**

当前以模拟模式运行，因为某些模块导入失败。

**可能的原因：**
1. agent_core.py 或 tools.py 存在语法错误
2. knowledge_base.py 中缺少 KnowledgeBaseService 类
3. 依赖包未安装

**请检查：**
- 运行 `pip install -r requirements.txt`
- 确认所有 .py 文件语法正确
- 查看终端错误信息
            """
        ).send()

    # 快捷按钮
    actions = [
        cl.Action(
            name="quick_q1",
            payload={"question": "什么是 atguigu 助手？"},
            label="📖 产品介绍"
        ),
        cl.Action(
            name="quick_q2",
            payload={"question": "基础版的价格是多少？"},
            label="💰 价格查询"
        ),
    ]

    await cl.Message(
        content="**快捷操作：** 点击下方按钮快速提问",
        actions=actions,
    ).send()


@cl.on_message
async def main(message: cl.Message):
    """处理用户消息"""
    user_input = message.content.strip()
    logger.info(f"用户输入: {user_input}")
    if not user_input:
        await cl.Message(content="❌ 请输入有效的问题").send()
        return

    msg = cl.Message(content="⏳ 正在思考...")
    await msg.send()

    try:
        if HAS_MODULES:
            agent = cl.user_session.get("agent")
            if agent is None:
                agent = get_agent()
                if agent is None:
                    msg.content = "❌ Agent 未初始化，请检查服务状态"
                    await msg.update()
                    return
                cl.user_session.set("agent", agent)

            result = await cl.make_async(agent.chat)(user_input)
            logger.info(f"Agent 回答 result: {result}")
            answer = result.get("answer", "抱歉，我无法回答这个问题。")

            # 如果有来源信息，添加到回答中
            sources = result.get("sources", [])
            if sources:
                answer += "\n\n📚 **参考来源：**\n"
                for i, src in enumerate(sources, 1):
                    answer += f"{i}. {src.get('source', '未知')}\n"

            msg.content = answer
        else:
            # 模拟回答
            msg.content = f"📝 模拟回答：你问了 '{user_input}'\n\n（请检查模块导入问题）"

        await msg.update()

    except Exception as e:
        logger.error(f"❌ 处理消息失败: {e}")
        msg.content = f"❌ 处理失败：{str(e)}"
        await msg.update()


@cl.action_callback("quick_q1")
async def on_quick_q1(action: cl.Action):
    """处理快捷问题1"""
    question = action.payload.get("question", "什么是 atguigu 助手？")
    await main(cl.Message(content=question))


@cl.action_callback("quick_q2")
async def on_quick_q2(action: cl.Action):
    """处理快捷问题2"""
    question = action.payload.get("question", "基础版的价格是多少？")
    await main(cl.Message(content=question))


@cl.on_chat_end
async def end():
    """会话结束"""
    agent = cl.user_session.get("agent")
    if agent:
        agent.clear_memory()
    logger.info("📝 会话已结束")


if __name__ == "__main__":
    print(current_dir)
    print("请使用 chainlit run .\app_user.py -w --port 8001 启动")