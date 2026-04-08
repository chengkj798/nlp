import os
from dotenv import load_dotenv

load_dotenv()

PROJECT_TAG = os.getenv("PROJECT_TAG", "v4e")

EFUND_BASE_URL = os.getenv("EFUND_BASE_URL", "https://aigc.efunds.com.cn/v1").rstrip("/")
EFUND_API_KEY = os.getenv("EFUND_API_KEY")
if not EFUND_API_KEY:
    raise RuntimeError("EFUND_API_KEY 未配置，请在 .env 中设置")

EFUND_USER_NAME = os.getenv("EFUND_USER_NAME", "")
EFUND_ACC_TOKEN = os.getenv("EFUND_ACC_TOKEN", "")
EFUND_SOURCE = os.getenv("EFUND_SOURCE", f"FundAssistant-{PROJECT_TAG}")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "EFundGPT-emb-qwen3-0.6b")
RERANK_MODEL = os.getenv("RERANK_MODEL", "EFundGPT-reranker")
CHAT_MODEL = os.getenv("CHAT_MODEL", "EFundGPT-air")

VECTORSTORE_ROOT = os.getenv("VECTORSTORE_ROOT", f"data/index_{PROJECT_TAG}")
VECTORSTORE_NAME = os.getenv("VECTORSTORE_NAME", f"fund_faiss__{EMBEDDING_MODEL.replace('/', '_')}")
VECTORSTORE_PATH = os.path.join(VECTORSTORE_ROOT, VECTORSTORE_NAME)
INDEX_META_PATH = os.getenv("INDEX_META_PATH", os.path.join(VECTORSTORE_PATH, "index_meta.json"))

TEXTBOOK_PATHS = [
    "data/raw/基金从业资格考试官方教材（证券投资基金上册）.pdf",
    "data/raw/基金从业资格考试官方教材（证券投资基金下册）.pdf",
]

DEV_EXCEL_PATH = os.getenv("DEV_EXCEL_PATH", "data/eval/从业考试验证集.xlsx")
EVAL_OUT_XLSX = os.getenv("EVAL_OUT_XLSX", f"data/eval/dev_with_pred_{PROJECT_TAG}.xlsx")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

TOP_K = int(os.getenv("TOP_K", "5"))
VEC_K = int(os.getenv("VEC_K", "18"))

ENABLE_RERANK = os.getenv("ENABLE_RERANK", "1") not in ("0", "false", "False")
FORCE_CHOICE_IF_MISSING = os.getenv("FORCE_CHOICE_IF_MISSING", "1") not in ("0", "false", "False")

# Evidence Consistency Guard
ENABLE_EVIDENCE_GUARD = os.getenv("ENABLE_EVIDENCE_GUARD", "1") not in ("0", "false", "False")
CONSISTENCY_PAGE_WINDOW = int(os.getenv("CONSISTENCY_PAGE_WINDOW", "1"))
CONSISTENCY_MIN_SUPPORT = int(os.getenv("CONSISTENCY_MIN_SUPPORT", "2"))
CONSISTENCY_MAX_PAGES = int(os.getenv("CONSISTENCY_MAX_PAGES", "3"))
NEGATION_STRICT = os.getenv("NEGATION_STRICT", "1") not in ("0", "false", "False")
