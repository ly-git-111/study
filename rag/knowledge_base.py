import os
import hashlib
from datetime import datetime
from typing import List, Optional, Dict, Any
from pymilvus import MilvusClient, CollectionSchema, FieldSchema, DataType
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader,
    UnstructuredExcelLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import config
import logging

# 加载环境变量
load_dotenv(override=True)
logger = logging.getLogger(__name__)

"""
向量库服务，负责处理知识库的存储和查询
"""

# MD5 缓存相关函数（需要实现）
def get_string_md5(data: str) -> str:
    """计算字符串的 MD5 值"""
    return hashlib.md5(data.encode('utf-8')).hexdigest()


def check_md5(md5_hex: str) -> bool:
    """检查 MD5 是否已存在"""
    # 这里需要实现你的 MD5 检查逻辑
    # 可以存储在文件或 Redis 中
    cache_file = "md5_cache.txt"
    if not os.path.exists(cache_file):
        return False
    with open(cache_file, 'r', encoding='utf-8') as f:
        return md5_hex in f.read()


def save_md5(md5_hex: str):
    """保存 MD5 到缓存"""
    cache_file = "md5_cache.txt"
    with open(cache_file, 'a', encoding='utf-8') as f:
        f.write(md5_hex + '\n')


class KnowledgeBaseService:
    def __init__(self):
        """初始化 Milvus 向量数据库服务"""

        # =========================
        # 1. Milvus 配置
        # =========================
        self.milvus_uri = getattr(config, 'MILVUS_URI', "http://localhost:19530")
        self.db_name = getattr(config, 'MILVUS_DB_NAME', "rag_tutorial")
        self.collection_name = getattr(config, 'MILVUS_COLLECTION_NAME', "docs")
        self.embed_dim = getattr(config, 'EMBED_DIM', 1024)  # BGE-M3 是 1024 维

        # =========================
        # 2. 初始化 Milvus 客户端
        # =========================
        self.client = MilvusClient(self.milvus_uri)

        # 创建数据库（如果不存在）
        existing_dbs = self.client.list_databases()
        if self.db_name not in existing_dbs:
            self.client.create_database(db_name=self.db_name)
        self.client.use_database(db_name=self.db_name)

        # =========================
        # 3. 初始化 Embedding 模型
        # =========================
        self.embedding_model = OpenAIEmbeddings(
            model=getattr(config, 'EMBED_MODEL_NAME', "Pro/BAAI/bge-m3"),
            base_url=os.getenv("SILICONFLOW_BASE_URL"),
            api_key=os.getenv("SILICONFLOW_API_KEY"),
        )

        # =========================
        # 4. 初始化文本分割器
        # =========================
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=getattr(config, 'chunk_size', 500),
            chunk_overlap=getattr(config, 'chunk_overlap', 80),
            separators=getattr(config, 'separators', [
                "\n==============================\n",
                "\n\n",
                "\n",
                "。",
                "，",
                " ",
                ""
            ]),
            length_function=len,
        )

        # =========================
        # 5. 创建 Collection（如果不存在）
        # =========================
        self._ensure_collection()

    def _ensure_collection(self):
        """确保 Collection 存在，如果不存在则创建"""
        from pymilvus import Collection, CollectionSchema, FieldSchema, DataType, connections

        # 确保连接
        if not connections.has_connection("default"):
            connections.connect(
                uri=self.milvus_uri,
                db_name=self.db_name
            )
        # 检查 collection 是否存在
        if self.client.has_collection(collection_name=self.collection_name):
            logger.info(f"✅ Collection 已存在: {self.collection_name}")
            # 检查是否已加载
            try:
                self.client.load_collection(self.collection_name)
            except:
                pass
            return

        # 如果不存在，创建新的
        logger.info(f"创建新的 Collection: {self.collection_name}")

        # 定义字段
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=self.embed_dim),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=255),
            FieldSchema(name="create_time", dtype=DataType.VARCHAR, max_length=50),
            FieldSchema(name="operator", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="chunk_id", dtype=DataType.INT64),
            FieldSchema(name="md5", dtype=DataType.VARCHAR, max_length=32),
        ]

        # 创建 Schema
        schema = CollectionSchema(fields=fields, description="Knowledge base collection")

        # 使用 Collection 类创建
        collection = Collection(
            name=self.collection_name,
            schema=schema
        )
        logger.info(f"✅ 创建 Collection: {self.collection_name}")

        # 创建索引
        index_params = {
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 128}
        }
        collection.create_index(
            field_name="vector",
            index_params=index_params
        )
        logger.info(f"✅ 创建索引成功")

        # 加载 collection
        collection.load()
        logger.info(f"✅ 加载 Collection: {self.collection_name}")

    def upload_by_str(self, data: str, filename: str, operator: str = "我"):
        """
        将传入的字符串进行向量化，存入 Milvus 向量数据库中

        Args:
            data: 文本内容
            filename: 文件名（用于元数据）
            operator: 操作人

        Returns:
            状态信息
        """
        # 1. 计算 MD5
        md5_hex = get_string_md5(data)

        # 2. 检查是否已存在
        if check_md5(md5_hex):
            return "[跳过]内容已经存在知识库中"

        # 3. 文本分割
        if len(data) > getattr(config, 'max_split_char_number', 2000):
            knowledge_chunks = self.spliter.split_text(data)
        else:
            knowledge_chunks = [data]

        # 4. 生成向量
        vectors = self.embedding_model.embed_documents(knowledge_chunks)

        # 5. 准备元数据
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 6. 构造 Milvus 数据格式
        milvus_data = []
        for i, (chunk, vector) in enumerate(zip(knowledge_chunks, vectors)):
            milvus_data.append({
                "id": self._get_next_id(),  # 需要实现 ID 生成
                "vector": vector,
                "text": chunk,
                "source": filename,
                "create_time": current_time,
                "operator": operator,
                "chunk_id": i,
                "md5": md5_hex,
            })

        # 7. 插入到 Milvus
        try:
            insert_result = self.client.upsert(
                collection_name=self.collection_name,
                data=milvus_data
            )
            logger.info(f"成功插入 {len(milvus_data)} 条数据到 Milvus")

            # 8. 强制刷新
            self.client.flush(collection_name=self.collection_name)

            # 9. 保存 MD5
            save_md5(md5_hex)

            return f"[成功]内容已经成功载入向量库，共 {len(milvus_data)} 个片段"

        except Exception as e:
            logger.error(f"插入 Milvus 失败: {e}")
            raise Exception(f"向量化存储失败: {e}")

    def upload_file(self, file_path: str, operator: str = "我") -> str:
        """
        上传文件到知识库

        Args:
            file_path: 文件路径
            operator: 操作人

        Returns:
            状态信息
        """
        try:
            # 根据文件类型选择加载器
            loader = self._get_loader(file_path)
            if loader is None:
                return f"[失败]不支持的文件格式: {os.path.splitext(file_path)[1]}"

            # 加载文档
            documents = loader.load()

            # 合并所有文档内容
            full_text = "\n".join([doc.page_content for doc in documents])
            filename = os.path.basename(file_path)

            # 调用 upload_by_str
            return self.upload_by_str(full_text, filename, operator)

        except Exception as e:
            logger.error(f"上传文件失败: {e}")
            return f"[失败]上传文件出错: {str(e)}"

    def query(self, query_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        查询知识库

        Args:
            query_text: 查询文本
            top_k: 返回最相关的 K 个结果

        Returns:
            包含文本和元数据的字典列表
        """
        try:
            # 1. 将查询文本转换为向量
            query_vector = self.embedding_model.embed_query(query_text)

            # 2. 在 Milvus 中执行向量搜索
            results = self.client.search(
                collection_name=self.collection_name,
                data=[query_vector],
                limit=top_k,
                output_fields=["text", "source", "create_time", "operator", "chunk_id"]
            )

            # 3. 格式化返回结果
            formatted_results = []
            for hit in results[0]:  # results[0] 是第一个查询的结果
                formatted_results.append({
                    "text": hit["entity"]["text"],
                    "source": hit["entity"].get("source", "未知来源"),
                    "create_time": hit["entity"].get("create_time", "未知时间"),
                    "operator": hit["entity"].get("operator", "未知"),
                    "chunk_id": hit["entity"].get("chunk_id", -1),
                    "score": hit["distance"],  # COSINE 模式下，值越大越相似
                })

            return formatted_results

        except Exception as e:
            logger.error(f"查询失败: {e}")
            return []

    def delete_by_source(self, source: str) -> int:
        """
        删除指定来源的所有文档

        Args:
            source: 文档来源（文件名）

        Returns:
            删除的记录数
        """
        try:
            # 先查询有多少条记录
            result = self.client.query(
                collection_name=self.collection_name,
                filter=f'source == "{source}"',
                output_fields=["id"]
            )

            if not result:
                return 0

            # 删除这些记录
            ids_to_delete = [item["id"] for item in result]
            self.client.delete(
                collection_name=self.collection_name,
                ids=ids_to_delete
            )

            logger.info(f"删除了 {len(ids_to_delete)} 条记录，来源: {source}")
            return len(ids_to_delete)

        except Exception as e:
            logger.error(f"删除失败: {e}")
            return 0

    def clear_all(self) -> int:
        """
        清空整个 Collection

        Returns:
            删除的记录数
        """
        try:
            stats = self.client.get_collection_stats(
                collection_name=self.collection_name
            )
            count = stats.get("row_count", 0)

            # 删除并重新创建 Collection
            self.client.drop_collection(collection_name=self.collection_name)
            self._ensure_collection()

            logger.info(f"已清空 Collection，删除了 {count} 条记录")
            return count

        except Exception as e:
            logger.error(f"清空 Collection 失败: {e}")
            return 0

    def get_stats(self) -> Dict[str, Any]:
        """获取知识库统计信息"""
        try:
            stats = self.client.get_collection_stats(
                collection_name=self.collection_name
            )
            return {
                "collection_name": self.collection_name,
                "row_count": stats.get("row_count", 0),
                "database": self.db_name,
                "embed_dim": self.embed_dim,
            }
        except Exception as e:
            logger.error(f"获取统计信息失败: {e}")
            return {"error": str(e)}

    def _get_next_id(self) -> int:
        """生成下一个 ID（简单实现，生产环境建议用 UUID）"""
        stats = self.client.get_collection_stats(
            collection_name=self.collection_name
        )
        return stats.get("row_count", 0) + 1

    def get_file_list(self) -> List[Dict[str, Any]]:
        """
        获取所有已上传文件的列表（去重统计）

        Returns:
            文件列表，每个文件包含名称、上传时间、片段数量
        """
        try:
            # 查询所有不同的 source（文件名）
            # 使用 Milvus 的 query 功能
            result = self.client.query(
                collection_name=self.collection_name,
                filter="source != ''",
                output_fields=["source", "create_time", "operator"],
                limit=10000  # 最大返回数
            )

            # 按 source 分组统计
            file_map = {}
            for item in result:
                source = item.get("source", "未知文件")
                if source not in file_map:
                    file_map[source] = {
                        "filename": source,
                        "create_time": item.get("create_time", "未知时间"),
                        "operator": item.get("operator", "未知"),
                        "chunk_count": 0
                    }
                file_map[source]["chunk_count"] += 1

            return list(file_map.values())

        except Exception as e:
            logger.error(f"获取文件列表失败: {e}")
            return []

    def get_file_count(self) -> int:
        """获取文件总数"""
        files = self.get_file_list()
        return len(files)

    @staticmethod
    def _get_loader(file_path: str):
        """根据文件扩展名返回对应的加载器"""
        file_ext = os.path.splitext(file_path)[1].lower()

        if file_ext == '.txt':
            return TextLoader(file_path, encoding='utf-8')
        elif file_ext == '.pdf':
            return PyPDFLoader(file_path)
        elif file_ext in ['.docx', '.doc']:
            return Docx2txtLoader(file_path)
        elif file_ext in ['.xlsx', '.xls']:
            return UnstructuredExcelLoader(file_path)
        else:
            return None


# 在文件末尾添加以下代码

if __name__ == "__main__":
    """
    简单的测试入口，用于验证向量库服务能否正常初始化
    """
    print("=" * 60)
    print("向量库服务初始化测试")
    print("=" * 60)

    try:
        # 1. 初始化服务
        print("\n⏳ 正在初始化 KnowledgeBaseService...")
        kb = KnowledgeBaseService()
        print("✅ 初始化成功！")

        # 2. 获取统计信息
        print("\n📊 获取知识库统计信息...")
        stats = kb.get_stats()
        print(f"   - Collection 名称: {stats.get('collection_name')}")
        print(f"   - 数据库名称: {stats.get('database')}")
        print(f"   - 向量维度: {stats.get('embed_dim')}")
        print(f"   - 记录总数: {stats.get('row_count', 0)}")

        # 3. 获取文件列表
        print("\n📁 获取已上传文件列表...")
        files = kb.get_file_list()
        if files:
            print(f"   共 {len(files)} 个文件:")
            for f in files[:5]:  # 只显示前5个
                print(f"   - {f['filename']} ({f['chunk_count']} 个片段)")
            if len(files) > 5:
                print(f"   ... 还有 {len(files) - 5} 个文件")
        else:
            print("   暂无文件")

        print("\n" + "=" * 60)
        print("✅ 测试完成！向量库服务运行正常")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ 初始化失败: {e}")
        print("\n请检查:")
        print("1. Milvus 服务是否已启动")
        print("2. config.py 中的配置是否正确")
        print("3. 环境变量 SILICONFLOW_API_KEY 是否已设置")
        print("=" * 60)
        raise