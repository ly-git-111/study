# config.py
import os

# =========================
# Milvus 配置
# =========================
MILVUS_URI = os.getenv("MILVUS_URI", "http://localhost:19530")
MILVUS_DB_NAME = os.getenv("MILVUS_DB_NAME", "rag_database")
MILVUS_COLLECTION_NAME = os.getenv("MILVUS_COLLECTION_NAME", "knowledge_base")

# =========================
# Embedding 模型配置
# =========================
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "Pro/BAAI/bge-m3")
EMBED_DIM = int(os.getenv("EMBED_DIM", 1024))  # BGE-M3 固定 1024 维

# =========================
# 文本分割配置
# =========================
chunk_size = 500  # 每个片段的最大长度
chunk_overlap = 80  # 片段之间的重叠长度
max_split_char_number = 2000  # 触发分割的阈值

separators = [
    "\n==============================\n",  # 特殊分隔符（最高优先级）
    "\n\n",  # 段落
    "\n",   # 换行
    "。",   # 中文句号
    "，",   # 中文逗号
    " ",    # 空格
    ""      # 字符级别（最低优先级）
]

# =========================
# 文件上传配置
# =========================
ALLOWED_EXTENSIONS = ['.txt', '.pdf', '.docx', '.doc', '.xlsx', '.xls', '.md']
MAX_FILE_SIZE_MB = 50
# =========================
# 最大返回结果数
# =========================
web_max_results = 2