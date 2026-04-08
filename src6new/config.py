# src/config.py
import os
from dotenv import load_dotenv

load_dotenv()

# ===== EFundGPT 基础配置 =====
EFUND_BASE_URL = os.getenv("EFUND_BASE_URL", "").rstrip("/")
if not EFUND_BASE_URL:
    raise RuntimeError("EFUND_BASE_URL 未配置，请在 .env 中设置")

EFUND_API_KEY = os.getenv("EFUND_API_KEY")
if not EFUND_API_KEY:
    raise RuntimeError("EFUND_API_KEY 未配置，请在 .env 中设置")

EFUND_USER_NAME = os.getenv("EFUND_USER_NAME", "")
EFUND_ACC_TOKEN = os.getenv("EFUND_ACC_TOKEN", "")
EFUND_SOURCE = os.getenv("EFUND_SOURCE", "FundAssistantDemo")

# ===== 向量库后端：当前用 FAISS，将来可切为 Milvus =====
VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "faiss").lower()  # faiss / milvus
VECTORSTORE_PATH = os.getenv("VECTORSTORE_PATH", "data/index/fund_faiss")

# Milvus 服务配置（将来用得到）
MILVUS_HOST = os.getenv("MILVUS_HOST", "127.0.0.1")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
MILVUS_COLLECTION = os.getenv("MILVUS_COLLECTION", "fund_exam_docs")

# ===== 教材路径（两本官方教材） =====
TEXTBOOK_PATHS = [
    "data/raw/基金从业资格考试官方教材（证券投资基金上册）.pdf",
    "data/raw/基金从业资格考试官方教材（证券投资基金下册）.pdf",
]

# ===== 评估集路径 =====
DEV_EXCEL_PATH = os.getenv("DEV_EXCEL_PATH", "data/eval/从业考试验证集.xlsx")

# ===== 文本切分参数 =====
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# ===== 检索参数 =====
TOP_K = 5
