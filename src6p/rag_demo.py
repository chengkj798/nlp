# src6p/rag_demo.py
from __future__ import annotations

import os
import json
import time
import re
import math
import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional

import requests
from openai import OpenAI

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from config import (
    # EFund
    EFUND_BASE_URL,
    EFUND_API_KEY,
    EFUND_USER_NAME,
    EFUND_ACC_TOKEN,
    EFUND_SOURCE,
    # Models
    EMBEDDING_MODEL,
    RERANK_MODEL,
    CHAT_MODEL,
    # Paths
    VECTORSTORE_PATH,
    BM25_CORPUS_PATH,
    INDEX_META_PATH,
    # Retrieval params
    TOP_K,
    VEC_K,
    BM25_K,
    CANDIDATE_K,
    ENABLE_RERANK,
    ENABLE_HYBRID_RETRIEVAL,
    ENABLE_MULTI_QUERY,
    N_MULTI_QUERY,
    ENABLE_SELECTIVE_HYDE,
    HYDE_TRIGGER_TOPSCORE,
    HYDE_TRIGGER_GAP,
    HYDE_MAX_CHARS,
    FORCE_CHOICE_IF_MISSING,
    ENABLE_OPTION_AWARE_RERANK,
    OPTION_AWARE_MAX_CANDIDATES,
    # v6.1 params
    LOW_CONF_TOP1_THRESHOLD,
    EXPAND_CANDIDATE_K,
    EXPAND_TOP_K,
)

# ============================================================
# Compatibility: rag_answer return object supports:
#   - dict style: res["answer"]
#   - unpack style: ans, docs, debug = rag_answer(...)
# ============================================================

@dataclass
class RagResult:
    answer: str
    docs: List[Document]
    debug: Dict[str, Any]
    confidence: float
    citations: List[Dict[str, Any]]

    def __iter__(self):
        # backward-compat: allow `ans, docs, debug = rag_answer(...)`
        yield self.answer
        yield self.docs
        yield self.debug

    def __getitem__(self, key: str):
        return getattr(self, key)


# ============================================================
# Embeddings (ingest.py imports SafeOpenAIEmbeddings from here)
# ============================================================

class SafeOpenAIEmbeddings(OpenAIEmbeddings):
    """
    Wrapper for LangChain OpenAIEmbeddings using EFundGPT OpenAI-compatible endpoint.
    """
    def __init__(self, model: str, api_key: str, base_url: str):
        super().__init__(model=model, api_key=api_key, base_url=base_url)


# ============================================================
# Global clients / stores (lazy init)
# ============================================================

_openai_client: Optional[OpenAI] = None
_vectorstore: Optional[FAISS] = None
_bm25_docs: Optional[List[Document]] = None
_bm25_index: Optional[Any] = None  # rank_bm25.BM25Okapi

def _get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is not None:
        return _openai_client

    headers = {
        # Must be ASCII
        "Efunds-User-Name": EFUND_USER_NAME,
        "Efunds-Acc-Token": EFUND_ACC_TOKEN,
        "Efunds-Source": EFUND_SOURCE,
    }
    _openai_client = OpenAI(
        base_url=EFUND_BASE_URL,
        api_key=EFUND_API_KEY,
        default_headers=headers,
    )
    return _openai_client


def _load_vectorstore() -> FAISS:
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore

    if not os.path.exists(VECTORSTORE_PATH):
        raise FileNotFoundError(
            f"FAISS 向量库路径不存在：{VECTORSTORE_PATH}\n"
            f"请先运行：python src6p/ingest.py"
        )

    embeddings = SafeOpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=EFUND_API_KEY,
        base_url=EFUND_BASE_URL,
    )

    # allow_dangerous_deserialization=True for local FAISS artifacts
    _vectorstore = FAISS.load_local(
        VECTORSTORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return _vectorstore


def _ensure_bm25():
    """
    Ensure BM25 corpus/index available.
    If BM25_CORPUS_PATH doesn't exist, we build it from FAISS docstore.
    """
    global _bm25_docs, _bm25_index

    if _bm25_docs is not None and _bm25_index is not None:
        return

    try:
        from rank_bm25 import BM25Okapi  # type: ignore
    except Exception as e:
        # If user disabled hybrid retrieval, we can proceed.
        if ENABLE_HYBRID_RETRIEVAL:
            raise RuntimeError(
                "ENABLE_HYBRID_RETRIEVAL=1 但缺少依赖 rank_bm25。\n"
                "请安装：pip install rank-bm25"
            ) from e
        _bm25_docs, _bm25_index = [], None
        return

    docs: List[Document] = []

    # 1) load cached corpus if exists
    if os.path.exists(BM25_CORPUS_PATH):
        with open(BM25_CORPUS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                docs.append(Document(page_content=obj["text"], metadata=obj.get("metadata", {})))
    else:
        # 2) build from FAISS docstore
        vs = _load_vectorstore()
        # FAISS docstore is a dict-like mapping id -> Document
        try:
            all_docs = list(vs.docstore._dict.values())  # type: ignore
        except Exception:
            # fallback: no direct access, cannot build bm25
            all_docs = []
        docs = [d for d in all_docs if isinstance(d, Document)]

        os.makedirs(os.path.dirname(BM25_CORPUS_PATH), exist_ok=True)
        with open(BM25_CORPUS_PATH, "w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps({"text": d.page_content, "metadata": d.metadata}, ensure_ascii=False) + "\n")

    # tokenize
    tokenized = [_bm25_tokenize(d.page_content) for d in docs]
    _bm25_docs = docs
    _bm25_index = BM25Okapi(tokenized)


def _bm25_tokenize(text: str) -> List[str]:
    # simple tokenizer for Chinese: split by common separators + keep short tokens
    text = re.sub(r"\s+", " ", text)
    # keep Chinese characters + digits + letters as tokens by rough segmentation
    # (good enough for bm25 baseline)
    tokens = re.findall(r"[\u4e00-\u9fff]{1,}|[A-Za-z0-9]{2,}", text)
    return tokens


# ============================================================
# Core building blocks
# ============================================================

def parse_options(question: str) -> Dict[str, str]:
    """
    Parse options A/B/C/D.
    Supports:
      A. xxx
      A、xxx
    """
    options: Dict[str, str] = {}
    pattern = r"(?m)^\s*([A-D])[\.\、]\s*(.+?)\s*$"
    for m in re.finditer(pattern, question):
        options[m.group(1).upper()] = m.group(2).strip()
    return options


def _dedup_docs(docs: List[Document]) -> List[Document]:
    seen = set()
    out: List[Document] = []
    for d in docs:
        meta = d.metadata or {}
        key = (
            str(meta.get("source", "")),
            str(meta.get("page", "")),
            hashlib.md5((d.page_content or "").encode("utf-8")).hexdigest(),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
    return out


def evidence_guard(docs: List[Document], max_docs: int = 6, max_chars_each: int = 1800) -> List[Document]:
    """
    Keep docs compact & safe.
    """
    docs = _dedup_docs(docs)
    guarded: List[Document] = []
    for d in docs[:max_docs]:
        text = d.page_content or ""
        if len(text) > max_chars_each:
            text = text[:max_chars_each]
        guarded.append(Document(page_content=text, metadata=d.metadata))
    return guarded


def format_citations(docs: List[Document]) -> List[Dict[str, Any]]:
    cites = []
    for d in docs:
        meta = d.metadata or {}
        cites.append({"source": meta.get("source", "教材"), "page": meta.get("page")})
    return cites


def _rrf_merge(list_of_ranked_docs: List[List[Document]], k: int = 60) -> List[Document]:
    """
    Reciprocal Rank Fusion merge for multiple ranked lists.
    """
    scores: Dict[int, float] = {}
    id_to_doc: Dict[int, Document] = {}

    def _doc_id(doc: Document) -> int:
        # stable id by hash of content+meta
        meta = doc.metadata or {}
        raw = f"{meta.get('source','')}|{meta.get('page','')}|{doc.page_content[:200]}"
        return int(hashlib.md5(raw.encode("utf-8")).hexdigest()[:8], 16)

    for ranked in list_of_ranked_docs:
        for rank, doc in enumerate(ranked):
            did = _doc_id(doc)
            id_to_doc[did] = doc
            scores[did] = scores.get(did, 0.0) + 1.0 / (k + rank + 1)

    merged = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [id_to_doc[did] for did, _ in merged]


def _vector_search(query: str, k: int) -> List[Document]:
    vs = _load_vectorstore()
    # similarity_search_with_score might be available; if not, use similarity_search
    try:
        pairs = vs.similarity_search_with_score(query, k=k)
        docs = [p[0] for p in pairs]
    except Exception:
        docs = vs.similarity_search(query, k=k)
    return docs


def _bm25_search(query: str, k: int) -> List[Document]:
    _ensure_bm25()
    if _bm25_docs is None or _bm25_index is None:
        return []
    tokens = _bm25_tokenize(query)
    scores = _bm25_index.get_scores(tokens)
    ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [_bm25_docs[i] for i in ranked_idx]


def retrieve_candidates(query: str, candidate_k: int = CANDIDATE_K) -> Tuple[List[Document], Dict[str, Any]]:
    """
    Hybrid retrieval (vector + bm25) + multi-query + selective hyde handled outside.
    Returns candidate docs + meta.
    """
    t0 = time.time()

    vec_docs = _vector_search(query, k=VEC_K)
    bm25_docs: List[Document] = []
    if ENABLE_HYBRID_RETRIEVAL:
        bm25_docs = _bm25_search(query, k=BM25_K)

    if ENABLE_HYBRID_RETRIEVAL:
        fused = _rrf_merge([vec_docs, bm25_docs])
    else:
        fused = vec_docs

    fused = _dedup_docs(fused)[:candidate_k]

    meta = {
        "vec_k": VEC_K,
        "bm25_k": BM25_K if ENABLE_HYBRID_RETRIEVAL else 0,
        "candidate_k": candidate_k,
        "latency_ms": int((time.time() - t0) * 1000),
    }
    return fused, meta


def _rerank_endpoint() -> str:
    base = EFUND_BASE_URL.rstrip("/")
    if base.endswith("/v1"):
        return base + "/rerank"
    return base + "/v1/rerank"


def rerank_docs(query: str, candidates: List[Document], top_n: int = TOP_K) -> Tuple[List[Document], List[Dict[str, Any]]]:
    """
    Call EFundGPT rerank API if ENABLE_RERANK. Fallback to no-rerank ordering.
    Returns (docs_sorted, rerank_items=[{index, score}...])
    """
    if not candidates:
        return [], []

    if not ENABLE_RERANK:
        docs = candidates[:top_n]
        items = [{"index": i, "score": 0.0} for i in range(len(docs))]
        return docs, items

    url = _rerank_endpoint()
    headers = {
        "Authorization": f"Bearer {EFUND_API_KEY}",
        "Content-Type": "application/json",
        "Efunds-User-Name": EFUND_USER_NAME,
        "Efunds-Acc-Token": EFUND_ACC_TOKEN,
        "Efunds-Source": EFUND_SOURCE,
    }

    documents = []
    for i, d in enumerate(candidates):
        documents.append({
            "id": str(i),
            "text": (d.page_content or "")[:2000],
        })

    payload = {
        "model": RERANK_MODEL,
        "query": query,
        "documents": documents,
        "top_n": min(top_n, len(documents)),
    }

    try:
        resp = requests.post(url, headers=headers, data=json.dumps(payload), timeout=60)
        resp.raise_for_status()
        obj = resp.json()
    except Exception:
        # fallback: no rerank
        docs = candidates[:top_n]
        items = [{"index": i, "score": 0.0} for i in range(len(docs))]
        return docs, items

    # Parse multiple possible schemas
    results = None
    if isinstance(obj, dict):
        if "results" in obj and isinstance(obj["results"], list):
            results = obj["results"]
        elif "data" in obj and isinstance(obj["data"], list):
            results = obj["data"]
        elif "output" in obj and isinstance(obj["output"], list):
            results = obj["output"]

    items: List[Dict[str, Any]] = []
    if isinstance(results, list):
        for r in results:
            if not isinstance(r, dict):
                continue
            # common fields
            idx = r.get("index")
            if idx is None and "id" in r:
                try:
                    idx = int(r["id"])
                except Exception:
                    idx = None
            score = r.get("score")
            if score is None:
                score = r.get("relevance_score")
            if score is None:
                score = r.get("relevanceScore")
            if idx is None:
                continue
            items.append({"index": int(idx), "score": float(score) if score is not None else 0.0})

    if not items:
        docs = candidates[:top_n]
        items = [{"index": i, "score": 0.0} for i in range(len(docs))]
        return docs, items

    items_sorted = sorted(items, key=lambda x: x["score"], reverse=True)
    picked = items_sorted[:top_n]
    docs_sorted = [candidates[it["index"]] for it in picked if 0 <= it["index"] < len(candidates)]
    return docs_sorted, picked


def _score_gap(rerank_items: List[Dict[str, Any]]) -> float:
    if not rerank_items:
        return 0.0
    top1 = float(rerank_items[0].get("score", 0.0))
    top2 = float(rerank_items[1].get("score", 0.0)) if len(rerank_items) > 1 else 0.0
    return top1 - top2


def estimate_confidence_from_items(rerank_items: List[Dict[str, Any]]) -> float:
    if not rerank_items:
        return 0.3
    top1 = float(rerank_items[0].get("score", 0.0))
    gap = _score_gap(rerank_items)
    return round(min(0.95, max(0.4, 0.6 + gap)), 2)


# ============================================================
# LLM helpers: multi-query + hyde + chat
# ============================================================

def llm_chat(prompt: str, docs: List[Document], temperature: float = 0.0) -> str:
    """
    Chat with citations context (docs).
    """
    client = _get_openai_client()

    context_blocks = []
    for i, d in enumerate(docs):
        meta = d.metadata or {}
        src = meta.get("source", "教材")
        page = meta.get("page", "")
        context_blocks.append(f"[{i+1}] {src} p.{page}\n{d.page_content}")

    context = "\n\n".join(context_blocks).strip()
    sys = (
        "你是严谨的基金从业资格考试助教。"
        "只能依据提供的教材证据作答；若证据不足，请明确说明。"
    )

    user_msg = prompt
    if context:
        user_msg = f"教材证据：\n{context}\n\n用户问题：\n{prompt}"

    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": sys},
            {"role": "user", "content": user_msg},
        ],
        temperature=temperature,
        stream=False,
    )
    return (resp.choices[0].message.content or "").strip()


def _multi_query_rewrite(question: str, n: int) -> List[str]:
    """
    Generate N exam-style retrieval queries.
    """
    prompt = (
        "请基于用户问题生成用于检索教材的多个简洁查询（每行一个），"
        f"共 {n} 条，尽量包含关键法条词（如“应当/不得/不少于/冷静期/托管人”等）。\n"
        f"用户问题：{question}"
    )
    txt = llm_chat(prompt, docs=[], temperature=0.2)
    lines = [ln.strip(" -•\t") for ln in txt.splitlines() if ln.strip()]
    # keep unique
    out = []
    for ln in lines:
        if ln not in out:
            out.append(ln)
        if len(out) >= n:
            break
    return out or [question]


def _hyde_generate(question: str) -> str:
    """
    Generate a hypothetical answer passage for HyDE retrieval.
    """
    prompt = (
        "请生成一段“可能的教材风格答案”，用于帮助检索教材。"
        f"要求不超过 {HYDE_MAX_CHARS} 字。\n"
        f"问题：{question}"
    )
    txt = llm_chat(prompt, docs=[], temperature=0.2)
    return txt[:HYDE_MAX_CHARS]


# ============================================================
# Retrieval + rerank pipeline used by rag_answer
# ============================================================

def _retrieve_and_rerank(
    query: str,
    candidate_k: int,
    top_n: int,
    enable_multi_query: bool = True,
    enable_selective_hyde: bool = True,
) -> Tuple[List[Document], List[Dict[str, Any]], float, float, Dict[str, Any]]:
    """
    Returns:
      docs, rerank_items, top1_score, gap, meta
    """
    meta: Dict[str, Any] = {
        "query": query,
        "candidate_k": candidate_k,
        "top_n": top_n,
        "multi_query_used": False,
        "hyde_used": False,
    }

    # 1) multi query retrieval
    ranked_lists: List[List[Document]] = []

    if ENABLE_MULTI_QUERY and enable_multi_query:
        rewrites = _multi_query_rewrite(query, N_MULTI_QUERY)
        meta["multi_query_used"] = True
    else:
        rewrites = [query]

    for q in rewrites:
        cands, m = retrieve_candidates(q, candidate_k=candidate_k)
        ranked_lists.append(cands)
        meta.setdefault("retrieval_meta", []).append({"q": q, **m})

    merged = _rrf_merge(ranked_lists) if len(ranked_lists) > 1 else ranked_lists[0]
    merged = _dedup_docs(merged)[:candidate_k]

    # 2) initial rerank
    docs, rerank_items = rerank_docs(query, merged, top_n=top_n)
    top1 = float(rerank_items[0].get("score", 0.0)) if rerank_items else 0.0
    gap = _score_gap(rerank_items)

    meta["top1"] = round(top1, 4)
    meta["gap"] = round(gap, 4)

    # 3) selective HyDE trigger (only when uncertain)
    #    NOTE: HyDE is useful when retrieval is weak/ambiguous
    if ENABLE_SELECTIVE_HYDE and enable_selective_hyde:
        trigger = (top1 < HYDE_TRIGGER_TOPSCORE) or (gap < HYDE_TRIGGER_GAP)
        if trigger:
            meta["hyde_used"] = True
            hyde = _hyde_generate(query)

            # retrieve again with hyde text as query expansion
            cands_h, m_h = retrieve_candidates(hyde, candidate_k=candidate_k)
            merged2 = _rrf_merge([merged, cands_h])
            merged2 = _dedup_docs(merged2)[:candidate_k]

            docs, rerank_items = rerank_docs(query, merged2, top_n=top_n)
            top1 = float(rerank_items[0].get("score", 0.0)) if rerank_items else 0.0
            gap = _score_gap(rerank_items)

            meta["top1_after_hyde"] = round(top1, 4)
            meta["gap_after_hyde"] = round(gap, 4)
            meta.setdefault("retrieval_meta", []).append({"q": "[HyDE]", **m_h})

    docs = evidence_guard(docs)
    return docs, rerank_items, top1, gap, meta


# ============================================================
# MAIN: rag_answer (optimal for exam MCQ)
# ============================================================

def rag_answer(
    question: str,
    top_k: int = TOP_K,
    candidate_k: int = CANDIDATE_K,
) -> RagResult:
    """
    Optimal pipeline:
      - If MCQ and ENABLE_OPTION_AWARE_RERANK:
          per option do retrieval+rerank with (question + option_text)
          if top1 < threshold -> expand candidate_k/top_k and retry
          pick argmax(top1)
      - Else: normal retrieval+rerank on question

    Returns RagResult (supports both dict and tuple-unpack usage).
    """
    t0 = time.time()
    options = parse_options(question)

    debug: Dict[str, Any] = {
        "option_aware": False,
        "forced_choice": False,
    }

    # -------------------------
    # Non-MCQ or disabled
    # -------------------------
    if len(options) < 2 or not ENABLE_OPTION_AWARE_RERANK:
        docs, rerank_items, top1, gap, meta = _retrieve_and_rerank(
            question,
            candidate_k=candidate_k,
            top_n=top_k,
        )
        answer = llm_chat(question, docs, temperature=0.0)

        debug.update({
            "option_aware": False,
            "forced_choice": False,
            "top1": round(top1, 4),
            "gap": round(gap, 4),
            "meta": meta,
            "latency_ms": int((time.time() - t0) * 1000),
        })

        citations = format_citations(docs)
        conf = estimate_confidence_from_items(rerank_items)
        return RagResult(answer=answer, docs=docs, debug=debug, confidence=conf, citations=citations)

    # -------------------------
    # MCQ option-aware scoring
    # -------------------------
    debug["option_aware"] = True
    debug["forced_choice"] = True

    per_option: Dict[str, Dict[str, Any]] = {}
    option_docs: Dict[str, List[Document]] = {}

    # cap candidates for option-aware to control latency
    base_candidate_k = min(candidate_k, OPTION_AWARE_MAX_CANDIDATES)

    for opt, opt_text in options.items():
        opt_query = f"{question}\n选项{opt}：{opt_text}"

        docs, rerank_items, top1, gap, meta = _retrieve_and_rerank(
            opt_query,
            candidate_k=base_candidate_k,
            top_n=top_k,
        )

        used_expand = False
        expand_meta = None

        # Step2: low confidence -> expand search
        if top1 < LOW_CONF_TOP1_THRESHOLD:
            used_expand = True
            docs2, rerank_items2, top1_2, gap_2, meta2 = _retrieve_and_rerank(
                opt_query,
                candidate_k=EXPAND_CANDIDATE_K,
                top_n=EXPAND_TOP_K,
            )
            # keep better
            if top1_2 >= top1:
                docs, rerank_items, top1, gap, meta = docs2, rerank_items2, top1_2, gap_2, meta2
            expand_meta = {
                "top1_after_expand": round(top1, 4),
                "gap_after_expand": round(gap, 4),
            }

        per_option[opt] = {
            "top1": round(top1, 4),
            "gap": round(gap, 4),
            "used_expand": used_expand,
            "meta": meta,
        }
        if expand_meta:
            per_option[opt].update(expand_meta)

        option_docs[opt] = docs

    final_choice = max(per_option.items(), key=lambda kv: kv[1]["top1"])[0]
    best_docs = option_docs.get(final_choice, [])

    # forced-choice output: deterministic (do not let model “free guess”)
    answer = f"最终答案：{final_choice}"

    # confidence from option scores
    scores = {k: float(v["top1"]) for k, v in per_option.items()}
    vals = sorted(scores.values(), reverse=True)
    if len(vals) >= 2:
        conf = round(min(0.95, max(0.45, 0.6 + (vals[0] - vals[1]))), 2)
    else:
        conf = round(min(0.95, max(0.45, vals[0] if vals else 0.3)), 2)

    citations = format_citations(best_docs)
    debug.update({
        "per_option": per_option,
        "final_choice": final_choice,
        "scores": scores,
        "latency_ms": int((time.time() - t0) * 1000),
    })

    return RagResult(answer=answer, docs=best_docs, debug=debug, confidence=conf, citations=citations)


# ============================================================
# Question generation (keep)
# ============================================================

def generate_mcq_from_kp(kp: str, docs: List[Document]):
    prompt = f"""
基于以下知识点生成一道【单选题】：
知识点：{kp}

要求：
- 不得复用现有题目
- 题干使用教材风格
- 给出4个选项，仅1个正确
- 给出答案和解析
"""
    return llm_chat(prompt, docs=docs, temperature=0.5)
