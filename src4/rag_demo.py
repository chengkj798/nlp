from __future__ import annotations

import json
import time
import re
from dataclasses import dataclass
from typing import Tuple, List, Dict, Any, Optional

import httpx
from openai import OpenAI, RateLimitError
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from config import (
    EFUND_BASE_URL, EFUND_API_KEY, EFUND_USER_NAME, EFUND_ACC_TOKEN, EFUND_SOURCE,
    VECTORSTORE_PATH, INDEX_META_PATH,
    TOP_K, VEC_K,
    ENABLE_RERANK, EMBEDDING_MODEL, RERANK_MODEL, CHAT_MODEL,
    FORCE_CHOICE_IF_MISSING,
    ENABLE_EVIDENCE_GUARD, CONSISTENCY_PAGE_WINDOW, CONSISTENCY_MIN_SUPPORT,
    CONSISTENCY_MAX_PAGES, NEGATION_STRICT,
)

def _join_efund_url(path: str) -> str:
    base = (EFUND_BASE_URL or "").rstrip("/")
    if not path.startswith("/"):
        path = "/" + path
    if base.endswith("/v1") and path.startswith("/v1/"):
        path = path[len("/v1"):]
    return base + path

def _default_headers() -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {EFUND_API_KEY}",
        "Efunds-User-Name": EFUND_USER_NAME,
        "Efunds-Acc-Token": EFUND_ACC_TOKEN,
        "Efunds-Source": EFUND_SOURCE,
        "Content-Type": "application/json",
    }

class SafeOpenAIEmbeddings(OpenAIEmbeddings):
    def embed_documents(self, texts, chunk_size: int = 32):
        all_embeddings = []
        for i in range(0, len(texts), chunk_size):
            batch = texts[i:i+chunk_size]
            retries = 0
            while True:
                try:
                    embs = super().embed_documents(batch)
                    all_embeddings.extend(embs)
                    break
                except RateLimitError:
                    retries += 1
                    if retries > 6:
                        raise
                    wait = 1.5 * retries
                    print(f"⚠️ embedding 限流，等待 {wait:.1f}s 重试 {retries}/6 ...")
                    time.sleep(wait)
        return all_embeddings

    def embed_query(self, text: str):
        retries = 0
        while True:
            try:
                return super().embed_query(text)
            except RateLimitError:
                retries += 1
                if retries > 6:
                    raise
                wait = 1.5 * retries
                print(f"⚠️ embed_query 限流，等待 {wait:.1f}s 重试 {retries}/6 ...")
                time.sleep(wait)

_embeddings_singleton: Optional[SafeOpenAIEmbeddings] = None
_vectorstore_singleton: Optional[FAISS] = None
_llm_client_singleton: Optional[OpenAI] = None

def get_embeddings() -> SafeOpenAIEmbeddings:
    global _embeddings_singleton
    if _embeddings_singleton is None:
        _embeddings_singleton = SafeOpenAIEmbeddings(
            model=EMBEDDING_MODEL, api_key=EFUND_API_KEY, base_url=EFUND_BASE_URL
        )
    return _embeddings_singleton

def _load_index_meta() -> Optional[Dict[str, Any]]:
    try:
        with open(INDEX_META_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def _verify_index_compatibility(embeddings: SafeOpenAIEmbeddings):
    meta = _load_index_meta()
    if not meta:
        print("⚠️ 未找到 index_meta.json（建议重建索引）")
        return
    if meta.get("embedding_model") != EMBEDDING_MODEL:
        raise RuntimeError(
            f"索引 embedding_model={meta.get('embedding_model')} 与当前 EMBEDDING_MODEL={EMBEDDING_MODEL} 不一致。\n"
            f"请用当前 embedding 重新运行: python src/ingest.py\n"
            f"或改 PROJECT_TAG/VECTORSTORE_ROOT 指向正确索引目录。"
        )

def get_vectorstore() -> FAISS:
    global _vectorstore_singleton
    if _vectorstore_singleton is None:
        emb = get_embeddings()
        _verify_index_compatibility(emb)
        _vectorstore_singleton = FAISS.load_local(
            VECTORSTORE_PATH, emb, allow_dangerous_deserialization=True
        )
    return _vectorstore_singleton

def get_llm_client() -> OpenAI:
    global _llm_client_singleton
    if _llm_client_singleton is None:
        _llm_client_singleton = OpenAI(
            base_url=EFUND_BASE_URL,
            api_key=EFUND_API_KEY,
            default_headers={
                "Efunds-User-Name": EFUND_USER_NAME,
                "Efunds-Acc-Token": EFUND_ACC_TOKEN,
                "Efunds-Source": EFUND_SOURCE,
            },
        )
    return _llm_client_singleton

@dataclass
class RerankItem:
    index: int
    score: float

def rerank_docs(query: str, candidates: List[Document], top_n: int = 5) -> Tuple[List[Document], List[RerankItem]]:
    if not candidates:
        return [], []
    url = _join_efund_url("/rerank")
    payload = {"model": RERANK_MODEL, "query": query, "documents": [c.page_content or "" for c in candidates]}
    retries = 0
    while True:
        try:
            with httpx.Client(timeout=60.0) as c:
                r = c.post(url, headers=_default_headers(), json=payload)
            if r.status_code in (429, 500, 502, 503, 504):
                raise RuntimeError(f"rerank http {r.status_code}: {r.text[:200]}")
            r.raise_for_status()
            data = r.json()
            break
        except Exception as e:
            retries += 1
            if retries > 5:
                return candidates[:top_n], []
            wait = 1.5 * retries
            print(f"⚠️ rerank 失败：{e}，等待 {wait:.1f}s 后重试 ({retries}/5)")
            time.sleep(wait)

    items: List[RerankItem] = []
    for rr in (data.get("results", []) or []):
        idx = rr.get("index")
        sc = rr.get("relevance_score")
        if idx is None or sc is None:
            continue
        items.append(RerankItem(index=int(idx), score=float(sc)))
    items.sort(key=lambda x: x.score, reverse=True)
    picked = items[: max(1, min(top_n, len(items)))]
    top_docs = [candidates[it.index] for it in picked] if picked else candidates[:top_n]
    return top_docs, picked

_NEG_PAT = re.compile(r"(不正确|错误|不包括|不属于|不可能|不应当|不能|不需要|不必|不允许|不符合)")

def _is_negation_question(q: str) -> bool:
    return bool(_NEG_PAT.search(q or ""))

def _doc_page(d: Document) -> Optional[int]:
    p = (d.metadata or {}).get("page", None)
    try:
        return int(p) if p is not None else None
    except Exception:
        return None

def enforce_evidence_consistency(question: str, docs: List[Document], scores: Optional[List[float]] = None) -> Tuple[List[Document], Dict[str, Any]]:
    if not docs:
        return docs, {"guard_applied": False}

    pages = [_doc_page(d) for d in docs]
    unique_pages = sorted({p for p in pages if p is not None})
    page_spread = len(unique_pages)

    strict = False
    if page_spread > CONSISTENCY_MAX_PAGES:
        strict = True
    if NEGATION_STRICT and _is_negation_question(question):
        strict = True

    best_count = 0
    best_avg = -1.0
    best_center = None
    best_idxs: List[int] = []

    for center in unique_pages if unique_pages else [None]:
        idxs = []
        for i, p in enumerate(pages):
            if center is None:
                if p is None:
                    idxs.append(i)
            else:
                if p is not None and abs(p - center) <= CONSISTENCY_PAGE_WINDOW:
                    idxs.append(i)

        if not idxs:
            continue
        cnt = len(idxs)
        avg = (sum(scores[i] for i in idxs) / cnt) if (scores and len(scores) == len(docs)) else 0.0
        if (cnt > best_count) or (cnt == best_count and avg > best_avg):
            best_count, best_avg, best_center, best_idxs = cnt, avg, center, idxs

    applied = False
    kept = docs
    if strict or (best_count >= CONSISTENCY_MIN_SUPPORT):
        if best_count >= CONSISTENCY_MIN_SUPPORT:
            kept = [docs[i] for i in best_idxs]
            applied = True
        else:
            kept = [docs[0]]
            applied = True

    dbg = {
        "guard_applied": applied,
        "guard_strict": strict,
        "pages": pages,
        "unique_pages": unique_pages,
        "best_cluster_center_page": (best_center + 1) if isinstance(best_center, int) else None,
        "best_cluster_count": best_count,
        "kept_n": len(kept),
    }
    return kept, dbg

def extract_choice(text: str) -> Optional[str]:
    if not text:
        return None
    m = re.search(r"最终答案\s*[:：]\s*([A-D])\b", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"(答案是|选择|选)\s*([A-D])\b", text, re.IGNORECASE)
    if m2:
        return m2.group(2).upper()
    m3 = re.search(r"(?m)^\s*([A-D])\s*$", text.strip())
    if m3:
        return m3.group(1).upper()
    return None

SYSTEM_PROMPT = (
    "你是一名熟悉《证券投资基金》官方教材的基金从业考试辅导老师。\n"
    "任务：根据【参考资料】回答问题。\n"
    "要求：\n"
    "1) 严格依据【参考资料】，不要编造教材外信息。\n"
    "2) 单选题第一行必须输出：最终答案：X（A/B/C/D）\n"
    "3) 用 2~4 句解释，可用排除法。\n"
    "4) 如【参考资料】出现表述冲突，优先采用与题干术语最一致、且同一页/相邻页可相互印证的片段。"
)

FORCE_CHOICE_SYSTEM_PROMPT = (
    "你是基金从业考试单选题阅卷老师。你必须从 A/B/C/D 里选出唯一正确选项。\n"
    "规则：\n- 第1行：最终答案：X（X 必须是 A/B/C/D）\n- 第2行起：1~3 句解释\n- 禁止输出不确定/资料不足"
)

def format_context(docs: List[Document]) -> str:
    parts = []
    for idx, d in enumerate(docs, start=1):
        page = (d.metadata or {}).get("page", None)
        page_info = f"(第 {page + 1} 页)" if page is not None else ""
        text = (d.page_content or "").strip()
        if len(text) > 1200:
            text = text[:1200]
        parts.append(f"[片段 {idx}] {page_info}\n{text}")
    return "\n\n".join(parts)

def build_user_prompt(question: str, context: str) -> str:
    return f"【问题】\n{question}\n\n【参考资料】\n{context}\n\n请作答：单选题第一行输出“最终答案：X”，然后解释理由。"

def rag_answer(question: str, top_k: int = TOP_K) -> Tuple[str, List[Document], Dict[str, Any]]:
    client = get_llm_client()

    candidates = get_vectorstore().similarity_search(question, k=max(VEC_K, top_k))

    rerank_items: List[RerankItem] = []
    docs_used = candidates[:top_k]
    scores_used: Optional[List[float]] = None
    if ENABLE_RERANK and candidates:
        docs_used, rerank_items = rerank_docs(question, candidates, top_n=top_k)
        if rerank_items and len(rerank_items) == len(docs_used):
            scores_used = [it.score for it in rerank_items]

    guard_dbg = {}
    if ENABLE_EVIDENCE_GUARD and docs_used:
        docs_used, guard_dbg = enforce_evidence_consistency(question, docs_used, scores=scores_used)

    context = format_context(docs_used)
    user_prompt = build_user_prompt(question, context)

    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
        temperature=0.1,
        stream=False,
    )
    answer = resp.choices[0].message.content or ""
    choice = extract_choice(answer)

    forced = False
    if FORCE_CHOICE_IF_MISSING and choice is None:
        resp2 = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[{"role": "system", "content": FORCE_CHOICE_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
            temperature=0.0,
            stream=False,
        )
        answer2 = resp2.choices[0].message.content or ""
        if extract_choice(answer2):
            answer = answer2
            forced = True

    debug = {
        "embedding_model": EMBEDDING_MODEL,
        "vectorstore_path": VECTORSTORE_PATH,
        "vec_k": VEC_K,
        "top_k": top_k,
        "rerank": ENABLE_RERANK,
        "rerank_top": [{"index": it.index, "score": it.score} for it in (rerank_items or [])],
        "evidence_guard": guard_dbg,
        "forced_choice": forced,
    }
    return answer, docs_used, debug
