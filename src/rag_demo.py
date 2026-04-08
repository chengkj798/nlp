from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import httpx
from openai import OpenAI, RateLimitError
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from config import (
    EFUND_BASE_URL,
    EFUND_API_KEY,
    EFUND_USER_NAME,
    EFUND_ACC_TOKEN,
    EFUND_SOURCE,
    VECTORSTORE_PATH,
    BM25_CORPUS_PATH,
    INDEX_META_PATH,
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
    EMBEDDING_MODEL,
    RERANK_MODEL,
    CHAT_MODEL,
    FORCE_CHOICE_IF_MISSING,
    ENABLE_OPTION_AWARE_RERANK,
    OPTION_AWARE_MAX_CANDIDATES,
)


# ================= v6plus additions =================
from collections import defaultdict

def evidence_guard(docs, min_support=2, page_window=1):
    if not docs:
        return docs
    buckets = defaultdict(list)
    for d in docs:
        page = (d.metadata or {}).get("page", None)
        if page is not None:
            buckets[page].append(d)
    clusters = []
    for p in buckets:
        cluster = []
        for pp in range(p-page_window, p+page_window+1):
            cluster.extend(buckets.get(pp, []))
        clusters.append(cluster)
    clusters.sort(key=len, reverse=True)
    if clusters and len(clusters[0]) >= min_support:
        return clusters[0]
    return docs[:1]
# ====================================================


# ----------------- low-level helpers -----------------
def _join_efund_url(path: str) -> str:
    base = (EFUND_BASE_URL or "").rstrip("/")
    if not path.startswith("/"):
        path = "/" + path
    # 防止 base_url 已含 /v1 又传 /v1/xxx
    if base.endswith("/v1") and path.startswith("/v1/"):
        path = path[len("/v1") :]
    return base + path


def _default_headers() -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {EFUND_API_KEY}",
        "Efunds-User-Name": EFUND_USER_NAME,
        "Efunds-Acc-Token": EFUND_ACC_TOKEN,
        "Efunds-Source": EFUND_SOURCE,
        "Content-Type": "application/json",
    }


# ----------------- Embeddings / Vectorstore -----------------
class SafeOpenAIEmbeddings(OpenAIEmbeddings):
    """对 embed 做指数退避，避免评测时偶发 429。"""

    def embed_documents(self, texts, chunk_size: int = 32):
        all_embeddings = []
        for i in range(0, len(texts), chunk_size):
            batch = texts[i : i + chunk_size]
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
                    print(f"⚠️ embedding 限流，batch={len(batch)}，等待 {wait:.1f}s 重试 {retries}/6 ...")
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
        _embeddings_singleton = SafeOpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=EFUND_API_KEY, base_url=EFUND_BASE_URL)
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
            f"或修改 PROJECT_TAG/VECTORSTORE_ROOT 指向正确索引目录。"
        )
    if "dim" in meta:
        try:
            dim_now = len(embeddings.embed_query("dim_check"))
            if int(meta["dim"]) != int(dim_now):
                raise RuntimeError(f"索引 dim={meta['dim']} 与当前 embedding dim={dim_now} 不一致。请重建索引。")
        except Exception:
            pass


def get_vectorstore() -> FAISS:
    global _vectorstore_singleton
    if _vectorstore_singleton is None:
        embeddings = get_embeddings()
        _verify_index_compatibility(embeddings)
        _vectorstore_singleton = FAISS.load_local(VECTORSTORE_PATH, embeddings, allow_dangerous_deserialization=True)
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


# ----------------- BM25 -----------------
_bm25_docs_singleton: Optional[List[Document]] = None
_bm25_tokens_singleton: Optional[List[List[str]]] = None
_bm25_model_singleton: Any = None


def _tokenize_cn(text: str) -> List[str]:
    if not text:
        return []
    text = text.lower()
    pieces = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text)
    toks: List[str] = []
    for p in pieces:
        if re.fullmatch(r"[a-z0-9]+", p):
            toks.append(p)
        else:
            if len(p) == 1:
                toks.append(p)
            else:
                toks.extend(list(p))
                toks.extend([p[i : i + 2] for i in range(len(p) - 1)])
    return toks


def _load_bm25_corpus() -> Tuple[List[Document], List[List[str]]]:
    if not os.path.exists(BM25_CORPUS_PATH):
        raise RuntimeError(f"未找到 BM25 语料缓存: {BM25_CORPUS_PATH}\n请先运行: python src/ingest.py")
    docs: List[Document] = []
    toks: List[List[str]] = []
    with open(BM25_CORPUS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            d = Document(page_content=obj.get("page_content", ""), metadata=obj.get("metadata", {}))
            docs.append(d)
            toks.append(obj.get("tokens") or _tokenize_cn(d.page_content))
    return docs, toks


def get_bm25():
    global _bm25_docs_singleton, _bm25_tokens_singleton, _bm25_model_singleton
    if _bm25_model_singleton is None:
        from rank_bm25 import BM25Okapi

        _bm25_docs_singleton, _bm25_tokens_singleton = _load_bm25_corpus()
        _bm25_model_singleton = BM25Okapi(_bm25_tokens_singleton)
    return _bm25_model_singleton, _bm25_docs_singleton


def bm25_search(query: str, k: int) -> List[Document]:
    model, docs = get_bm25()
    q_toks = _tokenize_cn(query)
    if not q_toks:
        return []
    scores = model.get_scores(q_toks)
    idxs = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [docs[i] for i in idxs]


# ----------------- Rerank -----------------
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


# ----------------- Fusion -----------------
def rrf_fuse(doc_lists: List[List[Document]], k: int = 60) -> List[Document]:
    def _key(d: Document) -> str:
        page = (d.metadata or {}).get("page", "")
        return f"{page}::{hash(d.page_content)}"

    scores: Dict[str, float] = {}
    id2doc: Dict[str, Document] = {}
    for docs in doc_lists:
        for rank, d in enumerate(docs):
            kk = _key(d)
            id2doc[kk] = d
            scores[kk] = scores.get(kk, 0.0) + 1.0 / (k + rank + 1)
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [id2doc[i] for i, _ in fused]


# ----------------- v6: Multi-query rewrite -----------------
QUERY_REWRITE_SYS = "你是基金从业考试检索 Query 生成器。"
QUERY_REWRITE_USER = (
    "给定题干，输出 {n} 条用于检索教材的查询语句（尽量短，保留教材术语与约束）。\n"
    "只输出 JSON 数组，例如 [\"q1\",\"q2\",\"q3\"]，不要多余文字。\n"
    "题干：\n{q}"
)


def gen_queries(question: str, n: int) -> List[str]:
    if n <= 1:
        return [question.strip()]
    client = get_llm_client()
    try:
        resp = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[{"role": "system", "content": QUERY_REWRITE_SYS}, {"role": "user", "content": QUERY_REWRITE_USER.format(q=question, n=n)}],
            temperature=0.2,
            stream=False,
        )
        txt = (resp.choices[0].message.content or "").strip()
        arr = json.loads(txt)
        if isinstance(arr, list):
            out = []
            for s in arr:
                s = str(s).strip()
                if s:
                    out.append(s[:120])
            return out[:n] if out else [question.strip()]
    except Exception:
        pass
    return [question.strip()]


# ----------------- v6: Selective HyDE -----------------
HYDE_SYS = "你是基金从业考试教材检索助手。"
HYDE_USER = (
    "根据题干，生成一段可能出现在教材中的检索线索文本（不超过 {max_chars} 字），用于召回教材片段。\n"
    "要求：包含关键术语/定义要点/主体职责/条件限制；不要输出选项答案。\n"
    "题干：\n{q}"
)


def hyde_pseudo_doc(question: str, max_chars: int) -> str:
    client = get_llm_client()
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "system", "content": HYDE_SYS}, {"role": "user", "content": HYDE_USER.format(q=question, max_chars=max_chars)}],
        temperature=0.3,
        stream=False,
    )
    txt = (resp.choices[0].message.content or "").strip()
    return txt[:max_chars]


# ----------------- options & answer -----------------
def parse_options(question: str) -> Tuple[str, Optional[Dict[str, str]]]:
    if not question:
        return "", None
    pat = re.compile(r"(?:^|\n|\r)\s*([A-D])[\.、:：]\s*(.+?)(?=(?:\n\s*[A-D][\.、:：])|$)", re.S)
    m = pat.findall(question)
    if len(m) >= 4:
        opts = {k.strip().upper(): v.strip() for k, v in m[:4]}
        stem = pat.sub("", question).strip()
        return stem, opts
    return question.strip(), None


def option_aware_scores(stem: str, options: Dict[str, str], candidates: List[Document]) -> Dict[str, Any]:
    out = {"option_top": {}}
    for k, txt in options.items():
        q = f"{stem}\n选项{k}:{txt}"
        top_docs, items = rerank_docs(q, candidates, top_n=min(3, len(candidates)))
        out["option_top"][k] = {
            "score": items[0].score if items else None,
            "evidence_pages": [((d.metadata or {}).get("page", None) + 1) if (d.metadata or {}).get("page", None) is not None else None for d in top_docs],
        }
    return out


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
    "3) 用 2~4 句解释，可用排除法。"
)

FORCE_CHOICE_SYSTEM_PROMPT = (
    "你是基金从业考试单选题阅卷老师。你必须从 A/B/C/D 里选出唯一正确选项。\n"
    "规则：\n"
    "- 第1行：最终答案：X（X 必须是 A/B/C/D）\n"
    "- 第2行起：1~3 句解释（可排除法）\n"
    "- 禁止输出“不确定/资料不足/无法判断”"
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


def build_user_prompt(question: str, context: str, option_dbg: Optional[Dict[str, Any]] = None) -> str:
    extra = ""
    if option_dbg and option_dbg.get("option_top"):
        lines = []
        for k, v in option_dbg["option_top"].items():
            lines.append(f"- 选项{k}：相关度={v.get('score')}，证据页码={v.get('evidence_pages')}")
        extra = "\n【选项相关性提示（来自 rerank）】\n" + "\n".join(lines) + "\n"
    return f"【问题】\n{question}\n\n{extra}【参考资料】\n{context}\n\n请作答：单选题第一行输出“最终答案：X”，然后解释理由。"


def vec_search(query: str, k: int) -> List[Document]:
    return get_vectorstore().similarity_search(query, k=k)


def retrieve_candidates(stem: str) -> Tuple[List[Document], List[str]]:
    queries = [stem]
    if ENABLE_MULTI_QUERY:
        qs = gen_queries(stem, n=N_MULTI_QUERY)
        queries = list(dict.fromkeys([q.strip() for q in qs if q.strip()])) or [stem]
    vec_lists = [vec_search(q, k=VEC_K) for q in queries]
    bm_lists = [bm25_search(q, k=BM25_K) for q in queries] if ENABLE_HYBRID_RETRIEVAL else []
    fused = rrf_fuse(vec_lists + bm_lists)
    return fused[: max(CANDIDATE_K, TOP_K)], queries


def should_trigger_hyde(rerank_items: List[RerankItem]) -> bool:
    if not rerank_items or len(rerank_items) < 2:
        return True
    top1 = rerank_items[0].score
    top2 = rerank_items[1].score
    return (top1 < HYDE_TRIGGER_TOPSCORE) or ((top1 - top2) < HYDE_TRIGGER_GAP)


def rag_answer(question: str, top_k: int = TOP_K) -> Tuple[str, List[Document], Dict[str, Any]]:
    client = get_llm_client()
    stem, options = parse_options(question)

    candidates, queries = retrieve_candidates(stem)

    # pass 1 rerank
    rerank_items: List[RerankItem] = []
    docs_used = candidates[:top_k]
    if ENABLE_RERANK and candidates:
        docs_used, rerank_items = rerank_docs(stem, candidates, top_n=top_k)
    docs_used = evidence_guard(docs_used)

    # v6: selective HyDE
    hyde_used = False
    if ENABLE_SELECTIVE_HYDE and should_trigger_hyde(rerank_items):
        try:
            hyde_text = hyde_pseudo_doc(stem, max_chars=HYDE_MAX_CHARS)
            hyde_query = stem + "\n" + hyde_text
            vec2 = vec_search(hyde_query, k=VEC_K)
            bm2 = bm25_search(hyde_query, k=BM25_K) if ENABLE_HYBRID_RETRIEVAL else []
            cand2 = rrf_fuse([vec2, bm2])[: max(CANDIDATE_K, top_k)]
            if cand2:
                docs_used2, rerank_items2 = rerank_docs(stem, cand2, top_n=top_k) if ENABLE_RERANK else (cand2[:top_k], [])
                if rerank_items2 and (not rerank_items or rerank_items2[0].score >= rerank_items[0].score):
                    candidates, docs_used, rerank_items = cand2, docs_used2, rerank_items2
                    hyde_used = True
        except Exception:
            pass

    option_dbg = None
    if ENABLE_OPTION_AWARE_RERANK and options and candidates and len(candidates) <= OPTION_AWARE_MAX_CANDIDATES:
        option_dbg = option_aware_scores(stem, options, candidates)

    context = format_context(docs_used)
    user_prompt = build_user_prompt(question, context, option_dbg)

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
        "bm25_corpus_path": BM25_CORPUS_PATH,
        "hybrid": ENABLE_HYBRID_RETRIEVAL,
        "multi_query": ENABLE_MULTI_QUERY,
        "queries": queries,
        "hyde_used": hyde_used,
        "candidate_k": len(candidates),
        "rerank_top": [{"index": it.index, "score": it.score} for it in (rerank_items or [])],
        "option_aware": bool(option_dbg is not None),
        "forced_choice": forced,
    }
    return answer, docs_used, debug


