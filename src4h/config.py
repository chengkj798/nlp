# v6plus config (accuracy-first, no-conflict)
import os
from dotenv import load_dotenv
load_dotenv()

PROJECT_TAG = os.getenv("PROJECT_TAG", "v6plus")
DEV_EXCEL_PATH = os.getenv("DEV_EXCEL_PATH", "data/eval/从业考试验证集.xlsx")
TOP_K = int(os.getenv("TOP_K", "5"))

# Multi-query / HyDE
N_MULTI_QUERY = int(os.getenv("N_MULTI_QUERY", "2"))
ENABLE_SELECTIVE_HYDE = True
HYDE_TRIGGER_TOPSCORE = float(os.getenv("HYDE_TRIGGER_TOPSCORE", "0.25"))
HYDE_TRIGGER_GAP = float(os.getenv("HYDE_TRIGGER_GAP", "0.05"))

# Evidence guard
ENABLE_EVIDENCE_GUARD = True
CONSISTENCY_MIN_SUPPORT = 2
CONSISTENCY_PAGE_WINDOW = 1

# Timeouts (critical for stability)
CHAT_TIMEOUT_S = int(os.getenv("CHAT_TIMEOUT_S", "45"))
RERANK_TIMEOUT_S = int(os.getenv("RERANK_TIMEOUT_S", "25"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "4"))
