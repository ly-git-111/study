# agent/tools.py - 简化版（移除 BASE_TOOLS 兼容性代码）
"""
工具函数模块 - LangChain 1.1 兼容
"""

from typing import List, Dict, Any, Optional
from langchain_core.tools import tool, BaseTool
import logging
from dotenv import load_dotenv
from langchain_tavily import TavilySearch
import os

from rag import config

load_dotenv(override=True)
logger = logging.getLogger(__name__)


# =========================
# 1. 知识库检索工具（类封装）
# =========================

class KnowledgeBaseSearchTool(BaseTool):
    """知识库检索工具"""
    name: str = "search_knowledge_base"
    description: str = "从知识库中检索相关信息，用于回答用户问题"

    kb_service: Any = None

    def _run(self, query: str) -> str:
        """执行知识库检索"""
        try:
            if self.kb_service is None:
                return "错误: 知识库服务未初始化，请使用 get_all_tools(kb_service) 创建工具"

            results = self.kb_service.query(query, top_k=5)

            if not results:
                return "未找到相关信息"

            formatted_results = []
            for i, item in enumerate(results, 1):
                source = item.get('source', '未知')
                score = item.get('score', 0)
                text = item.get('text', '')[:500]
                formatted_results.append(
                    f"[{i}] 来源: {source} | 相关度: {score:.3f}\n{text}"
                )

            return "\n\n---\n\n".join(formatted_results)

        except Exception as e:
            logger.error(f"知识库检索失败: {e}")
            return f"检索失败: {str(e)}"

    async def _arun(self, query: str) -> str:
        return self._run(query)


class KnowledgeBaseStatsTool(BaseTool):
    """知识库统计工具"""
    name: str = "get_knowledge_base_stats"
    description: str = "获取知识库的统计信息，如文档数量、数据库名称等"

    kb_service: Any = None

    def _run(self, query: str = "") -> str:
        """获取统计信息"""
        try:
            if self.kb_service is None:
                return "错误: 知识库服务未初始化，请使用 get_all_tools(kb_service) 创建工具"

            stats = self.kb_service.get_stats()
            return f"""
📊 知识库统计:
- 总文档片段数: {stats.get('row_count', 0)}
- 数据库: {stats.get('database', 'N/A')}
- 向量维度: {stats.get('embed_dim', 'N/A')}
            """
        except Exception as e:
            return f"获取统计信息失败: {str(e)}"

    async def _arun(self, query: str = "") -> str:
        return self._run(query)


# =========================
# 2. 其他工具
# =========================

@tool
def calculate(expression: str) -> str:
    """计算数学表达式"""
    try:
        allowed_chars = set("0123456789+-*/(). ")
        if not all(c in allowed_chars for c in expression):
            return "错误: 表达式包含非法字符"
        result = eval(expression)
        return f"计算结果: {result}"
    except Exception as e:
        return f"计算失败: {str(e)}"


@tool
def summarize_text(text: str, max_length: int = 100) -> str:
    """对文本进行摘要"""
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."


@tool
def extract_keywords(text: str, top_n: int = 5) -> str:
    """提取文本中的关键词"""
    from collections import Counter
    import re

    words = re.findall(r'[\u4e00-\u9fa5]{2,}', text)
    stopwords = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人',
                 '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去',
                 '你', '会', '着', '没有', '看', '好', '自己', '这', '那'}
    words = [w for w in words if w not in stopwords]

    if not words:
        return "未提取到有效关键词"

    word_counts = Counter(words)
    keywords = [word for word, _ in word_counts.most_common(top_n)]
    return f"关键词: {', '.join(keywords)}"


@tool
def get_current_time() -> str:
    """获取当前时间"""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def create_web_search_tool(max_results: int = 2) -> Optional[BaseTool]:
    """
    创建 Tavily 搜索工具

    Args:
        max_results: 最大返回结果数

    Returns:
        TavilySearch 实例，如果 API Key 未配置则返回 None
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        logger.warning("⚠️ TAVILY_API_KEY 未设置，Web 搜索工具不可用")
        return None

    try:
        return TavilySearch(
            tavily_api_key=api_key,
            max_results=max_results
        )
    except Exception as e:
        logger.error(f"❌ 创建 Web 搜索工具失败: {e}")
        return None


# =========================
# 高德天气预报工具
# =========================
import requests
import json
from typing import Optional


class WeatherTool(BaseTool):
    """高德天气预报工具"""
    name: str = "get_weather"
    description: str = "查询中国城市的实时天气和未来天气预报。输入城市名称即可获取天气信息。"

    api_key: Optional[str] = None

    def __init__(self, api_key: Optional[str] = None, **kwargs):
        """初始化天气工具

        Args:
            api_key: 高德地图 API Key，如果不传入则从环境变量读取
        """
        super().__init__(**kwargs)
        if api_key:
            self.api_key = api_key
        else:
            self.api_key = os.getenv("AMAP_API_KEY")

        if not self.api_key:
            logger.warning("⚠️ AMAP_API_KEY 未设置，天气工具不可用")

    def _get_city_code(self, city_name: str) -> Optional[str]:
        """获取城市编码"""
        try:
            url = "https://restapi.amap.com/v3/geocode/geo"
            params = {
                "key": self.api_key,
                "address": city_name,
                "output": "json"
            }

            response = requests.get(url, params=params, timeout=10)
            data = response.json()

            if data.get("status") != "1":
                logger.error(f"获取城市编码失败: {data.get('info', '未知错误')}")
                return None

            geocodes = data.get("geocodes", [])
            if not geocodes:
                return None

            # 返回第一个匹配的城市编码
            return geocodes[0].get("adcode")

        except Exception as e:
            logger.error(f"获取城市编码异常: {e}")
            return None

    def _get_weather_data(self, city_code: str) -> dict:
        """获取天气数据"""
        try:
            # 实时天气
            live_url = "https://restapi.amap.com/v3/weather/weatherInfo"
            live_params = {
                "key": self.api_key,
                "city": city_code,
                "output": "json",
                "extensions": "base"  # 实时天气
            }

            live_response = requests.get(live_url, params=live_params, timeout=10)
            live_data = live_response.json()

            # 天气预报
            forecast_url = "https://restapi.amap.com/v3/weather/weatherInfo"
            forecast_params = {
                "key": self.api_key,
                "city": city_code,
                "output": "json",
                "extensions": "all"  # 预报天气
            }

            forecast_response = requests.get(forecast_url, params=forecast_params, timeout=10)
            forecast_data = forecast_response.json()

            return {
                "live": live_data,
                "forecast": forecast_data
            }

        except Exception as e:
            logger.error(f"获取天气数据异常: {e}")
            return {}

    def _format_weather_info(self, city_name: str, weather_data: dict) -> str:
        """格式化天气信息"""
        if not weather_data:
            return f"❌ 无法获取 {city_name} 的天气信息"

        live_data = weather_data.get("live", {})
        forecast_data = weather_data.get("forecast", {})

        # 处理实时天气
        if live_data.get("status") != "1":
            return f"❌ 获取天气失败: {live_data.get('info', '未知错误')}"

        lives = live_data.get("lives", [])
        if not lives:
            return f"❌ 未找到 {city_name} 的天气信息"

        live = lives[0]

        # 构建天气信息
        result = []
        result.append(f"🌤️ **{city_name} 天气信息**")
        result.append("=" * 40)
        result.append(f"📍 城市: {live.get('city', '未知')}")
        result.append(f"🌡️ 温度: {live.get('temperature', 'N/A')}°C")
        result.append(f"☁️ 天气: {live.get('weather', 'N/A')}")
        result.append(f"💨 风向: {live.get('winddirection', 'N/A')}")
        result.append(f"🌬️ 风力: {live.get('windpower', 'N/A')}级")
        result.append(f"💧 湿度: {live.get('humidity', 'N/A')}%")
        result.append(f"🕐 更新时间: {live.get('reporttime', 'N/A')}")

        # 处理天气预报
        if forecast_data.get("status") == "1":
            forecasts = forecast_data.get("forecasts", [])
            if forecasts:
                forecast = forecasts[0]
                casts = forecast.get("casts", [])[:3]  # 只取前3天

                if casts:
                    result.append("")
                    result.append("📅 **未来天气预报:**")
                    result.append("-" * 40)

                    for cast in casts:
                        result.append(f"📆 {cast.get('date', 'N/A')} ({cast.get('week', 'N/A')})")
                        result.append(f"   ☀️ 白天: {cast.get('dayweather', 'N/A')} {cast.get('daytemp', 'N/A')}°C")
                        result.append(f"   🌙 夜晚: {cast.get('nightweather', 'N/A')} {cast.get('nighttemp', 'N/A')}°C")
                        result.append(f"   💨 风向: {cast.get('daywind', 'N/A')}")
                        result.append("")

        return "\n".join(result)

    def _run(self, city_name: str) -> str:
        """执行天气查询"""
        if not self.api_key:
            return "❌ 天气工具未配置: 请设置 AMAP_API_KEY 环境变量"

        if not city_name or not city_name.strip():
            return "❌ 请输入城市名称"

        city_name = city_name.strip()

        # 获取城市编码
        city_code = self._get_city_code(city_name)
        if not city_code:
            return f"❌ 未找到城市: {city_name}，请检查城市名称是否正确"

        # 获取天气数据
        weather_data = self._get_weather_data(city_code)

        # 格式化天气信息
        return self._format_weather_info(city_name, weather_data)

    async def _arun(self, city_name: str) -> str:
        """异步执行天气查询"""
        return self._run(city_name)


def create_weather_tool(api_key: Optional[str] = None) -> Optional[BaseTool]:
    """
    创建高德天气预报工具

    Args:
        api_key: 高德地图 API Key，如果不传入则从环境变量读取

    Returns:
        WeatherTool 实例，如果 API Key 未配置则返回 None
    """
    if not api_key:
        api_key = os.getenv("AMAP_API_KEY")

    if not api_key:
        logger.warning("⚠️ AMAP_API_KEY 未设置，天气工具不可用")
        return None

    return WeatherTool(api_key=api_key)
# =========================
# 3. 工具创建函数（推荐使用）
# =========================

def create_kb_tools(kb_service):
    """
    创建知识库相关的工具实例

    Args:
        kb_service: 知识库服务实例

    Returns:
        工具列表
    """
    search_tool = KnowledgeBaseSearchTool(kb_service=kb_service)
    stats_tool = KnowledgeBaseStatsTool(kb_service=kb_service)
    return [search_tool, stats_tool]


def get_all_tools(kb_service):
    """
    获取所有工具（包含知识库工具）

    Args:
        kb_service: 知识库服务实例

    Returns:
        工具列表
    """
    kb_tools = create_kb_tools(kb_service)
    other_tools = [calculate, summarize_text, extract_keywords, get_current_time]
    # 添加天气工具
    weather_tool = create_weather_tool()
    if weather_tool:
        other_tools.append(weather_tool)
        logger.info("✅ 天气工具已加载")
    # 添加Web搜索工具
    web_tool = create_web_search_tool(config.web_max_results)
    if web_tool:
        other_tools.append(web_tool)
        logger.info("✅ Web 搜索工具已加载")

    return kb_tools + other_tools


# =========================
# 4. 工具信息
# =========================

def get_available_tools_info() -> str:
    """获取所有可用工具的信息"""
    info = "📚 可用工具列表:\n"
    info += "=" * 40 + "\n"

    # 列出所有工具
    tool_info = [
        ("search_knowledge_base", "从知识库中检索相关信息"),
        ("get_knowledge_base_stats", "获取知识库的统计信息"),
        ("calculate", "计算数学表达式"),
        ("summarize_text", "对文本进行摘要"),
        ("extract_keywords", "提取文本中的关键词"),
        ("get_current_time", "获取当前时间"),
    ]

    for name, desc in tool_info:
        info += f"🔧 {name}\n"
        info += f"   {desc}\n\n"

    return info


# =========================
# 5. 工具名称映射
# =========================

TOOL_MAP = {
    "search_knowledge_base": KnowledgeBaseSearchTool,
    "get_knowledge_base_stats": KnowledgeBaseStatsTool,
    "calculate": calculate,
    "summarize_text": summarize_text,
    "extract_keywords": extract_keywords,
    "get_current_time": get_current_time,
}


def get_tools_by_names(tool_names: List[str], kb_service=None):
    """
    根据名称列表获取工具实例

    Args:
        tool_names: 工具名称列表
        kb_service: 知识库服务实例（知识库工具需要）

    Returns:
        工具实例列表
    """
    tools = []
    for name in tool_names:
        if name in TOOL_MAP:
            tool_cls = TOOL_MAP[name]
            # 如果是知识库工具，需要传入 kb_service
            if name in ["search_knowledge_base", "get_knowledge_base_stats"]:
                if kb_service is None:
                    raise ValueError(f"工具 {name} 需要 kb_service 参数")
                tools.append(tool_cls(kb_service=kb_service))
            else:
                tools.append(tool_cls)
    return tools

if __name__ == "__main__":
    other_tools = [calculate, summarize_text, extract_keywords, get_current_time]
    web_tool = create_web_search_tool(config.web_max_results)
    other_tools.append(web_tool)
    print(other_tools)
