# agent/agent_core.py
"""
Agent 核心类 - 适配 LangChain 1.2 版本
"""

import os
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool, BaseTool
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware

from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

from dotenv import load_dotenv
from .tools import get_all_tools

load_dotenv(override=True)

logger = logging.getLogger(__name__)


class RAGAgent:
    """RAG 智能问答 Agent (LangChain 1.2 兼容)"""

    def __init__(
            self,
            kb_service,
            model_name: str = "deepseek-v4-flash",
            tools: Optional[List] = None,
            system_prompt: Optional[str] = None,
            temperature: float = 0.7,
            max_tokens: int = 2048,
            use_memory: bool = True,
            session_id: str = "default_session",
    ):
        self.kb_service = kb_service
        self.session_id = session_id
        self.use_memory = use_memory
        self.use_streaming = False

        # 初始化模型
        self.model = self._init_model(model_name, temperature, max_tokens)

        # 设置工具
        if tools is not None:
            self.tools = tools
        else:
            try:
                self.tools = get_all_tools(kb_service)
                logger.info(f"✅ 成功创建 {len(self.tools)} 个工具")
                for t in self.tools:
                    logger.info(f"   - {t.name}")
            except Exception as e:
                logger.error(f"❌ 创建工具失败: {e}")
                from .tools import calculate, summarize_text, extract_keywords, get_current_time
                self.tools = [calculate, summarize_text, extract_keywords, get_current_time]

        # 设置系统提示词
        self.system_prompt = system_prompt or self._default_system_prompt()

        # 创建 Agent (Runnable)
        self.agent = self._create_agent()

        # 对话历史
        self.chat_history = ChatMessageHistory() if use_memory else None

        # 创建带历史的运行器
        if use_memory:
            self.agent_with_history = self._create_agent_with_history()
        else:
            self.agent_with_history = None

        logger.info(f"✅ Agent 初始化完成，已加载 {len(self.tools)} 个工具")

    def _init_model(self, model_name: str, temperature: float, max_tokens: int):
        """初始化语言模型"""
        try:
            if model_name == "deepseek-v4-flash":
                model_name = "deepseek-v4-flash"
                logger.info(f"📌 使用模型: {model_name}")

            api_key = os.getenv("DEEPSEEK_API_KEY")
            base_url = os.getenv("DEEPSEEK_BASE_URL")

            if not api_key:
                raise ValueError("未找到 DeepSeek API Key")

            model = init_chat_model(
                model=model_name,
                model_provider="openai",
                api_key=api_key,
                base_url=base_url,
                temperature=temperature,
                max_tokens=max_tokens,
                streaming=False,
            )

            logger.info(f"✅ 模型初始化成功: {model_name}")
            return model

        except Exception as e:
            logger.error(f"❌ 模型初始化失败: {e}")
            raise

    def _default_system_prompt(self) -> str:
        """默认系统提示词"""
        return """你是一个智能问答助手，专门回答基于知识库的问题。

**核心规则：**
1. 当用户询问任何需要知识库信息的问题时，**必须**使用 search_knowledge_base 工具
2. 如果知识库中没有相关信息，请诚实地说"知识库中未找到相关信息"
3. 不要编造或猜测答案
4. 回答要简洁、准确、有条理

**工具使用指南：**
- search_knowledge_base: 当用户询问产品信息、文档内容、知识库中的任何问题时使用
- get_knowledge_base_stats: 当用户询问知识库统计信息时使用
- calculate: 当用户需要数学计算时使用
- get_current_time: 当用户询问当前时间时使用
- summarize_text: 当用户需要总结文本时使用
- extract_keywords: 当用户需要提取关键词时使用

**重要：** 对于知识库相关问题，必须先调用 search_knowledge_base 工具获取信息，然后基于检索结果回答。

记住：你的目标是帮助用户从知识库中找到准确的信息。"""

    def _create_agent(self):
        """创建 Agent (返回 Runnable)"""
        try:
            if not self.tools:
                logger.warning("⚠️ 没有工具可用")

            agent = create_agent(
                model=self.model,
                tools=self.tools,
                system_prompt=self.system_prompt,
            )
            logger.info(f"✅ Agent 创建成功，工具: {[t.name for t in self.tools]}")
            return agent
        except Exception as e:
            logger.error(f"❌ Agent 创建失败: {e}")
            raise

    def _create_agent_with_history(self):
        """创建带对话历史的 Agent"""
        if not self.agent:
            return None

        def get_session_history(session_id: str) -> BaseChatMessageHistory:
            return self.chat_history

        return RunnableWithMessageHistory(
            self.agent,
            get_session_history,
            input_messages_key="messages",
            history_messages_key="chat_history",
        )

    def chat(self, user_input: str) -> Dict[str, Any]:
        """与 Agent 对话"""
        try:
            logger.info(f"用户输入: {user_input}")

            # 构建输入消息
            messages = [HumanMessage(content=user_input)]

            # 执行 Agent
            if self.use_memory and self.agent_with_history:
                result = self.agent_with_history.invoke(
                    {"messages": messages},
                    config={"configurable": {"session_id": self.session_id}}
                )
            else:
                result = self.agent.invoke({"messages": messages})

            # 日志记录
            logger.info(f"Agent 返回结果类型: {type(result)}")
            if isinstance(result, dict):
                logger.info(f"Agent 返回结果 keys: {result.keys()}")
                if "messages" in result:
                    logger.info(f"messages 数量: {len(result['messages'])}")
                    for i, msg in enumerate(result['messages']):
                        logger.info(
                            f"  message[{i}] 类型: {type(msg).__name__}, 内容: {str(msg.content)[:100] if hasattr(msg, 'content') else 'N/A'}")

            # 提取最终回答
            answer = self._extract_answer(result)
            logger.info(f"提取的回答: {answer[:100] if answer else 'None'}...")

            # 提取来源
            sources = self._extract_sources(result)

            # 提取工具调用信息
            tool_calls = self._extract_tool_calls(result)

            return {
                "answer": answer,
                "sources": sources,
                "tool_calls": tool_calls,
                "confidence": 0.8 if sources else 0.5,
                "timestamp": datetime.now().isoformat(),
            }

        except Exception as e:
            logger.error(f"❌ Agent 对话失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {
                "answer": f"处理您的问题时出现错误: {str(e)}",
                "sources": [],
                "tool_calls": [],
                "confidence": 0.0,
                "timestamp": datetime.now().isoformat(),
            }

    def _extract_answer(self, result: Any) -> str:
        """
        从 Agent 返回结果中提取最终回答

        LangChain 1.2 的 create_agent 返回格式：
        - {'messages': [HumanMessage, AIMessage, ...]}
        - 最后一条 AIMessage 包含最终回答
        """
        try:
            # 情况1: 如果是字典且有 'messages' 键
            if isinstance(result, dict) and "messages" in result:
                messages = result["messages"]
                if messages and len(messages) > 0:
                    # 从后往前找 AIMessage
                    for msg in reversed(messages):
                        # 检查是否是 AIMessage 对象
                        if isinstance(msg, AIMessage):
                            content = msg.content
                            if content:
                                return content
                        # 检查是否是字典格式的 AIMessage
                        elif isinstance(msg, dict) and msg.get("type") == "ai":
                            content = msg.get("content", "")
                            if content:
                                return content
                        # 检查是否有 content 属性的对象
                        elif hasattr(msg, "content") and hasattr(msg, "type"):
                            if getattr(msg, "type", "") == "ai":
                                content = msg.content
                                if content:
                                    return content

            # 情况2: 如果是字典且有 'output' 键
            if isinstance(result, dict) and "output" in result:
                return result["output"]

            # 情况3: 如果是 AIMessage
            if isinstance(result, AIMessage):
                return result.content or ""

            # 情况4: 如果是列表，从后往前找 AIMessage
            if isinstance(result, list):
                for item in reversed(result):
                    if isinstance(item, AIMessage):
                        return item.content or ""
                    if isinstance(item, dict) and item.get("type") == "ai":
                        return item.get("content", "")

            # 情况5: 如果是字符串
            if isinstance(result, str):
                return result

            # 情况6: 通用 fallback
            logger.warning(f"无法提取回答，result 类型: {type(result)}")
            return str(result) if result else "抱歉，无法获取回答内容。"

        except Exception as e:
            logger.error(f"提取回答失败: {e}")
            return f"提取回答时出错: {str(e)}"

    def _extract_sources(self, result: Any) -> List[Dict]:
        """提取引用来源"""
        sources = []
        try:
            # 从 intermediate_steps 提取
            intermediate_steps = []
            if isinstance(result, dict):
                intermediate_steps = result.get("intermediate_steps", [])
            elif hasattr(result, "intermediate_steps"):
                intermediate_steps = result.intermediate_steps

            for step in intermediate_steps:
                if isinstance(step, (list, tuple)) and len(step) >= 2:
                    action, output = step[0], step[1]
                    tool_name = None
                    if hasattr(action, "tool"):
                        tool_name = action.tool
                    elif isinstance(action, dict) and "tool" in action:
                        tool_name = action["tool"]

                    if tool_name and "search_knowledge_base" in tool_name:
                        sources.append({
                            "source": "知识库",
                            "content": str(output)[:500] if output else "",
                            "type": "retrieval",
                            "tool": tool_name,
                        })

            # 如果没有 intermediate_steps，尝试从 messages 中提取工具调用
            if not sources and isinstance(result, dict):
                messages = result.get("messages", [])
                for msg in messages:
                    # 检查 ToolMessage
                    if isinstance(msg, ToolMessage):
                        sources.append({
                            "source": "工具调用",
                            "content": str(msg.content)[:500] if hasattr(msg, "content") else "",
                            "type": "tool_result",
                            "tool": msg.name if hasattr(msg, "name") else "unknown",
                        })
                    elif isinstance(msg, dict) and msg.get("type") == "tool":
                        sources.append({
                            "source": "工具调用",
                            "content": str(msg.get("content", ""))[:500],
                            "type": "tool_result",
                            "tool": msg.get("name", "unknown"),
                        })

        except Exception as e:
            logger.warning(f"⚠️ 提取来源失败: {e}")

        return sources

    def _extract_tool_calls(self, result: Any) -> List[Dict]:
        """提取工具调用信息"""
        tool_calls = []
        try:
            # 从 intermediate_steps 提取
            intermediate_steps = []
            if isinstance(result, dict):
                intermediate_steps = result.get("intermediate_steps", [])
            elif hasattr(result, "intermediate_steps"):
                intermediate_steps = result.intermediate_steps

            for step in intermediate_steps:
                if isinstance(step, (list, tuple)) and len(step) >= 2:
                    action = step[0]
                    output = step[1]

                    tool_name = None
                    tool_input = None

                    if hasattr(action, "tool"):
                        tool_name = action.tool
                    elif isinstance(action, dict) and "tool" in action:
                        tool_name = action["tool"]

                    if hasattr(action, "tool_input"):
                        tool_input = action.tool_input
                    elif isinstance(action, dict) and "tool_input" in action:
                        tool_input = action["tool_input"]

                    if tool_name:
                        tool_calls.append({
                            "tool": tool_name,
                            "input": str(tool_input)[:200] if tool_input else "",
                            "output": str(output)[:500] if output else "",
                        })

            # 如果从 messages 中提取工具调用
            if not tool_calls and isinstance(result, dict):
                messages = result.get("messages", [])
                for msg in messages:
                    # 检查是否有 tool_calls 属性
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        for tc in msg.tool_calls:
                            tool_calls.append({
                                "tool": tc.get("name", "unknown"),
                                "input": str(tc.get("args", {}))[:200],
                                "output": "N/A",
                            })
                    elif isinstance(msg, dict) and "tool_calls" in msg:
                        for tc in msg["tool_calls"]:
                            tool_calls.append({
                                "tool": tc.get("name", "unknown"),
                                "input": str(tc.get("args", {}))[:200],
                                "output": "N/A",
                            })

        except Exception as e:
            logger.warning(f"提取工具调用失败: {e}")

        return tool_calls

    def clear_memory(self):
        """清空对话记忆"""
        if self.chat_history:
            self.chat_history.clear()
            logger.info("🗑️ 对话记忆已清空")

    def get_tool_list(self) -> List[str]:
        """获取当前工具列表"""
        return [tool.name for tool in self.tools]

    def get_info(self) -> Dict[str, Any]:
        """获取 Agent 信息"""
        return {
            "model": str(self.model),
            "tools": self.get_tool_list(),
            "use_memory": self.use_memory,
            "session_id": self.session_id,
        }


# =========================
# 快捷创建函数
# =========================

def create_default_agent(kb_service) -> RAGAgent:
    """创建默认配置的 Agent"""
    return RAGAgent(
        kb_service=kb_service,
        model_name="deepseek-v4-flash",
        temperature=0.7,
        max_tokens=2048,
        use_memory=True,
    )


def create_advanced_agent(kb_service) -> RAGAgent:
    """创建高级配置的 Agent"""
    return RAGAgent(
        kb_service=kb_service,
        model_name="deepseek-v4-flash",
        temperature=0.5,
        max_tokens=4096,
        use_memory=True,
        system_prompt="""你是一个智能助手，可以：
1. 从知识库中检索信息
2. 执行计算
3. 处理文本
4. 提供时间信息

请根据用户需求选择最合适的工具来回答问题。""",
    )