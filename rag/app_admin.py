# admin_ui.py
import gradio as gr
import os
import tempfile
from datetime import datetime
from typing import List, Dict, Any
import logging
from knowledge_base import KnowledgeBaseService

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 全局知识库服务实例
kb_service = KnowledgeBaseService()

# 存储已上传文件信息的全局变量
uploaded_files_cache = []


def process_uploaded_files(files) -> str:
    """
    处理上传的文件，存入知识库

    Args:
        files: Gradio 上传的文件列表

    Returns:
        处理结果信息
    """
    global uploaded_files_cache

    if not files:
        return "⚠️ 请选择要上传的文件"

    results = []
    success_count = 0
    failed_count = 0

    for file in files:
        try:
            # 获取文件路径和名称
            file_path = file.name if hasattr(file, 'name') else str(file)
            file_name = os.path.basename(file_path)

            # 上传到知识库
            result = kb_service.upload_file(file_path, operator="管理员")

            if "成功" in result:
                success_count += 1
                # 保存文件信息到缓存
                uploaded_files_cache.append({
                    "filename": file_name,
                    "upload_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "status": "✅ 成功",
                })
                results.append(f"✅ {file_name}: {result}")
            else:
                failed_count += 1
                results.append(f"❌ {file_name}: {result}")

        except Exception as e:
            failed_count += 1
            results.append(f"❌ {file_name}: 上传失败 - {str(e)}")
            logger.error(f"上传文件失败: {e}")

    # 生成总结信息
    summary = f"""
📊 **上传完成！**
- ✅ 成功: {success_count} 个文件
- ❌ 失败: {failed_count} 个文件
- 📚 知识库总文档数: {kb_service.get_stats().get('row_count', 0)} 个片段
- 📄 已上传文件总数: {len(uploaded_files_cache)} 个
    """

    return summary + "\n\n" + "\n".join(results)


def preview_file_content(file) -> tuple:
    """
    预览文件内容

    Args:
        file: 上传的文件对象

    Returns:
        (预览文本, 文件信息)
    """
    if not file:
        return "请先上传文件", ""

    try:
        file_path = file.name if hasattr(file, 'name') else str(file)
        file_name = os.path.basename(file_path)
        file_size = os.path.getsize(file_path)

        # 根据文件类型读取内容
        content_preview = ""
        file_ext = os.path.splitext(file_name)[1].lower()

        # 尝试读取文本内容
        if file_ext in ['.txt', '.md']:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read(500)  # 只读取前500字符
                content_preview = content
        elif file_ext in ['.pdf', '.docx', '.xlsx']:
            # 对于二进制文件，只显示元数据
            content_preview = f"[二进制文件] 无法直接预览文本内容"
        else:
            content_preview = f"[不支持预览的文件格式: {file_ext}]"

        # 文件信息
        file_info = f"""
📄 **文件信息**
- 文件名: {file_name}
- 文件大小: {file_size / 1024:.2f} KB
- 文件类型: {file_ext.upper() if file_ext else '未知'}
- 上传时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        """

        # 内容预览
        preview_text = f"""
📝 **内容预览** (前500字符)
{'=' * 50}
{content_preview}
{'=' * 50}
...
        """

        return preview_text, file_info

    except Exception as e:
        return f"预览失败: {str(e)}", ""


def show_file_list() -> str:
    """
    显示已上传的文件列表
    """
    global uploaded_files_cache

    if not uploaded_files_cache:
        return "📭 还没有上传任何文件"

    # 按上传时间倒序排序
    sorted_files = sorted(
        uploaded_files_cache,
        key=lambda x: x["upload_time"],
        reverse=True
    )

    result = f"📚 **已上传文件列表** (共 {len(sorted_files)} 个)\n"
    result += "=" * 60 + "\n"

    for i, file_info in enumerate(sorted_files, 1):
        result += f"{i}. 📄 {file_info['filename']}\n"
        result += f"   ⏰ {file_info['upload_time']}\n"
        result += f"   {file_info['status']}\n\n"

    return result


def get_kb_stats() -> str:
    """
    获取知识库统计信息
    """
    try:
        stats = kb_service.get_stats()
        row_count = stats.get('row_count', 0)

        # 计算文件数量（通过统计不同来源）
        result = f"""
📊 **知识库统计信息**
{'=' * 40}

📚 总文档片段数: {row_count}
📄 已上传文件数: {len(uploaded_files_cache)}
💾 存储引擎: Milvus
📦 数据库: {stats.get('database', 'N/A')}
📋 Collection: {stats.get('collection_name', 'N/A')}
🔢 向量维度: {stats.get('embed_dim', 'N/A')}

🕐 最后更新时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        """
        return result
    except Exception as e:
        return f"获取统计信息失败: {str(e)}"


def clear_all_files() -> str:
    """
    清空所有文件
    """
    global uploaded_files_cache

    try:
        count = kb_service.clear_all()
        uploaded_files_cache = []
        return f"🗑️ 已清空所有文件，删除了 {count} 个文档片段"
    except Exception as e:
        return f"清空失败: {str(e)}"


def get_file_preview_from_path(file_path: str) -> tuple:
    """
    根据文件路径获取预览（用于已上传文件的预览）
    """
    if not file_path:
        return "请选择文件", ""

    try:
        file_name = os.path.basename(file_path)
        file_size = os.path.getsize(file_path)

        # 读取内容预览
        content_preview = ""
        file_ext = os.path.splitext(file_name)[1].lower()

        if file_ext in ['.txt', '.md']:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read(500)
                content_preview = content
        else:
            content_preview = f"[{file_ext.upper()}] 文件不支持文本预览"

        file_info = f"""
📄 **文件信息**
- 文件名: {file_name}
- 文件大小: {file_size / 1024:.2f} KB
- 文件类型: {file_ext.upper() if file_ext else '未知'}
        """

        preview_text = f"""
📝 **内容预览** (前500字符)
{'=' * 50}
{content_preview}
{'=' * 50}
...
        """

        return preview_text, file_info

    except Exception as e:
        return f"预览失败: {str(e)}", ""


# =========================
# 创建 Gradio 界面
# =========================

with gr.Blocks(
        title="知识库管理系统",
        theme=gr.themes.Soft(),
        css="""
        .gradio-container {
            max-width: 1200px !important;
            margin: auto !important;
        }
        .upload-section {
            border: 2px dashed #4CAF50;
            padding: 20px;
            border-radius: 10px;
            background-color: #f9f9f9;
        }
        .stats-section {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            border-radius: 10px;
            color: white;
        }
        .file-list {
            max-height: 400px;
            overflow-y: auto;
            border: 1px solid #ddd;
            padding: 10px;
            border-radius: 5px;
        }
    """
) as demo:
    gr.Markdown("""
    # 📚 知识库管理系统

    上传文档到向量知识库，支持 TXT, PDF, Word, Excel 等格式。
    """)
    file_upload = gr.File()
    chatbot = gr.Chatbot()
    with gr.Row():
        # 左侧：上传区域
        with gr.Column(scale=2):
            gr.Markdown("### 📤 文件上传")

            with gr.Group(elem_classes="upload-section"):
                file_upload = gr.File(
                    label="选择文件",
                    file_count="multiple",  # 支持多文件上传
                    file_types=[".txt", ".pdf", ".docx", ".doc", ".xlsx", ".xls", ".md"],
                    interactive=True,
                )

                with gr.Row():
                    upload_btn = gr.Button("🚀 上传文件", variant="primary", size="lg")
                    clear_btn = gr.Button("🗑️ 清空所有", variant="stop", size="lg")

            # 状态显示
            upload_status = gr.Textbox(
                label="上传状态",
                lines=10,
                interactive=False,
                placeholder="等待上传...",
            )

        # 右侧：统计信息
        with gr.Column(scale=1):
            gr.Markdown("### 📊 知识库状态")

            stats_display = gr.Textbox(
                label="",
                lines=12,
                interactive=False,
                value=get_kb_stats(),
                elem_classes="stats-section"
            )

            refresh_stats_btn = gr.Button("🔄 刷新统计", size="sm")

    # 分隔线
    gr.Markdown("---")

    # 文件列表和预览区域
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📄 已上传文件")

            file_list_btn = gr.Button("📋 显示文件列表", variant="secondary")
            file_list_display = gr.Textbox(
                label="",
                lines=15,
                interactive=False,
                placeholder="点击'显示文件列表'查看...",
                elem_classes="file-list"
            )

        with gr.Column(scale=1):
            gr.Markdown("### 🔍 文件预览")

            preview_file = gr.File(
                label="选择要预览的文件",
                file_count="single",
            )

            preview_btn = gr.Button("👁️ 预览文件", variant="secondary")

            preview_content = gr.Textbox(
                label="内容预览",
                lines=8,
                interactive=False,
                placeholder="上传文件后点击预览...",
            )

            file_info_display = gr.Textbox(
                label="文件信息",
                lines=6,
                interactive=False,
            )

    # =========================
    # 事件绑定
    # =========================

    # 1. 上传文件
    upload_btn.click(
        fn=process_uploaded_files,
        inputs=[file_upload],
        outputs=[upload_status]
    ).then(
        fn=get_kb_stats,
        inputs=[],
        outputs=[stats_display]
    )

    # 2. 清空所有文件
    clear_btn.click(
        fn=clear_all_files,
        inputs=[],
        outputs=[upload_status]
    ).then(
        fn=get_kb_stats,
        inputs=[],
        outputs=[stats_display]
    )

    # 3. 刷新统计
    refresh_stats_btn.click(
        fn=get_kb_stats,
        inputs=[],
        outputs=[stats_display]
    )

    # 4. 显示文件列表
    file_list_btn.click(
        fn=show_file_list,
        inputs=[],
        outputs=[file_list_display]
    )

    # 5. 预览文件
    preview_btn.click(
        fn=get_file_preview_from_path,
        inputs=[preview_file],
        outputs=[preview_content, file_info_display]
    )

    # 6. 上传文件后自动预览
    file_upload.change(
        fn=process_uploaded_files,
        inputs=[file_upload],
        outputs=[upload_status]
    ).then(
        fn=get_kb_stats,
        inputs=[],
        outputs=[stats_display]
    )

    # 7. 选择文件时自动预览
    preview_file.change(
        fn=get_file_preview_from_path,
        inputs=[preview_file],
        outputs=[preview_content, file_info_display]
    )
# with gr.Blocks() as demo:
#     # 定义上传组件和聊天组件
#     file_upload = gr.File()
#     chatbot = gr.Chatbot()
# =========================
# 启动应用
# =========================
if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        debug=True,
    )