import os
from dotenv import load_dotenv

load_dotenv()

# ===== 版本隔离：改这个就能避免和旧版本冲突 =====
PROJECT_TAG = os.getenv("PROJECT_TAG", "v6")

# ===== EFundGPT 基础配置 =====
EFUND_BASE_URL = os.getenv("EFUND_BASE_URL", "https://aigc.efunds.com.cn/v1").rstrip("/")
EFUND_API_KEY = os.getenv("EFUND_API_KEY")
if not EFUND_API_KEY:
    raise RuntimeError("EFUND_API_KEY 未配置，请在 .env 中设置")

EFUND_USER_NAME = os.getenv("EFUND_USER_NAME", "")
EFUND_ACC_TOKEN = os.getenv("EFUND_ACC_TOKEN", "")
EFUND_SOURCE = os.getenv("EFUND_SOURCE", f"FundAssistant-{PROJECT_TAG}")

# ===== 模型 =====
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "EFundGPT-emb-qwen3-0.6b")
RERANK_MODEL = os.getenv("RERANK_MODEL", "EFundGPT-reranker")
CHAT_MODEL = os.getenv("CHAT_MODEL", "EFundGPT-air")

# ===== 向量库（强隔离：按版本 + embedding 分目录） =====
VECTORSTORE_ROOT = os.getenv("VECTORSTORE_ROOT", f"data/index_{PROJECT_TAG}")
VECTORSTORE_NAME = os.getenv("VECTORSTORE_NAME", f"fund_faiss__{EMBEDDING_MODEL.replace('/', '_')}")
VECTORSTORE_PATH = os.path.join(VECTORSTORE_ROOT, VECTORSTORE_NAME)

# BM25 语料缓存（和向量库同目录）
BM25_CORPUS_PATH = os.getenv("BM25_CORPUS_PATH", os.path.join(VECTORSTORE_PATH, "bm25_corpus.jsonl"))
INDEX_META_PATH = os.getenv("INDEX_META_PATH", os.path.join(VECTORSTORE_PATH, "index_meta.json"))

# ===== 教材路径 =====
TEXTBOOK_PATHS = [
    "data/raw/基金从业资格考试官方教材（证券投资基金上册）.pdf",
    "data/raw/基金从业资格考试官方教材（证券投资基金下册）.pdf",
]

# ===== 评估集路径 =====
DEV_EXCEL_PATH = os.getenv("DEV_EXCEL_PATH", "data/eval/从业考试验证集.xlsx")

# 输出文件隔离
EVAL_OUT_XLSX = os.getenv("EVAL_OUT_XLSX", f"data/eval/dev_with_pred_{PROJECT_TAG}.xlsx")

# ===== 文本切分参数（最关键改动：缩小 chunk）=====
# 原来 800/150 -> 对“硬规则句”不友好
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))

# ===== 检索参数 =====
TOP_K = int(os.getenv("TOP_K", "5"))
VEC_K = int(os.getenv("VEC_K", "16"))
BM25_K = int(os.getenv("BM25_K", "24"))
CANDIDATE_K = int(os.getenv("CANDIDATE_K", "18"))  # 融合后候选数，再 rerank -> top_k

ENABLE_RERANK = os.getenv("ENABLE_RERANK", "1") not in ("0", "false", "False")
ENABLE_HYBRID_RETRIEVAL = os.getenv("ENABLE_HYBRID_RETRIEVAL", "1") not in ("0", "false", "False")

# ===== v6 新增：多 query 检索（考试风格 query rewrite）=====
ENABLE_MULTI_QUERY = os.getenv("ENABLE_MULTI_QUERY", "1") not in ("0", "false", "False")
N_MULTI_QUERY = int(os.getenv("N_MULTI_QUERY", "3"))

# ===== v6 新增：选择性 HyDE（只在不确定时触发）=====
ENABLE_SELECTIVE_HYDE = os.getenv("ENABLE_SELECTIVE_HYDE", "1") not in ("0", "false", "False")
HYDE_TRIGGER_TOPSCORE = float(os.getenv("HYDE_TRIGGER_TOPSCORE", "0.18"))
HYDE_TRIGGER_GAP = float(os.getenv("HYDE_TRIGGER_GAP", "0.03"))
HYDE_MAX_CHARS = int(os.getenv("HYDE_MAX_CHARS", "380"))

# ===== 生成策略 =====
FORCE_CHOICE_IF_MISSING = os.getenv("FORCE_CHOICE_IF_MISSING", "1") not in ("0", "false", "False")

# ===== v6.1 最优：Option-aware + 二阶段扩大检索 =====
ENABLE_OPTION_AWARE_RERANK = os.getenv("ENABLE_OPTION_AWARE_RERANK", "1") not in ("0", "false", "False")
OPTION_AWARE_MAX_CANDIDATES = int(os.getenv("OPTION_AWARE_MAX_CANDIDATES", "18"))  # 候选太多会很慢

# 二阶段扩大检索（当证据弱时触发）
LOW_CONF_TOP1_THRESHOLD = float(os.getenv("LOW_CONF_TOP1_THRESHOLD", "0.75"))
EXPAND_CANDIDATE_K = int(os.getenv("EXPAND_CANDIDATE_K", "60"))
EXPAND_TOP_K = int(os.getenv("EXPAND_TOP_K", "10"))
