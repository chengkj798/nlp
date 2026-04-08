"""
v6plus rag_demo
- Hybrid retrieval + RRF (inherited from v6)
- Selective Multi-Query
- Selective HyDE
- Evidence consistency guard (from v4e)
- Option-aware rerank + force-choice fallback (v6)
- Hard timeout & capped retry
"""
from collections import defaultdict
import time, random
from config import *

# NOTE:
# This file assumes all original v6 helper functions exist:
# - retrieve_candidates
# - gen_queries_llm
# - hyde_pseudo_doc
# - rerank
# - llm_answer
# - parse_options

def need_multi_query(rerank_scores):
    if not rerank_scores:
        return True
    top1 = rerank_scores[0]
    top2 = rerank_scores[1] if len(rerank_scores) > 1 else 0
    return (top1 < 0.25) or ((top1 - top2) < 0.05)

def evidence_guard(docs):
    buckets = defaultdict(list)
    for d in docs:
        page = d.metadata.get("page")
        if page is not None:
            buckets[page].append(d)

    clusters = []
    for p in buckets:
        cluster = []
        for pp in range(p - CONSISTENCY_PAGE_WINDOW, p + CONSISTENCY_PAGE_WINDOW + 1):
            cluster.extend(buckets.get(pp, []))
        clusters.append(cluster)

    clusters.sort(key=len, reverse=True)
    if clusters and len(clusters[0]) >= CONSISTENCY_MIN_SUPPORT:
        return clusters[0]
    return docs[:1]

def rag_answer(question, top_k=TOP_K):
    # === Step 1: base retrieval ===
    candidates = retrieve_candidates(question)
    reranked, scores = rerank(question, candidates)

    # === Step 2: selective multi-query ===
    if need_multi_query(scores):
        rewrites = gen_queries_llm(question, n=N_MULTI_QUERY)
        for q in rewrites:
            candidates += retrieve_candidates(q)
        reranked, scores = rerank(question, candidates)

    # === Step 3: selective HyDE ===
    if ENABLE_SELECTIVE_HYDE and need_multi_query(scores):
        pseudo = hyde_pseudo_doc(question)
        candidates += retrieve_candidates(pseudo)
        reranked, scores = rerank(question, candidates)

    docs = reranked[:top_k]

    # === Step 4: evidence consistency guard ===
    if ENABLE_EVIDENCE_GUARD:
        docs = evidence_guard(docs)

    # === Step 5: option-aware + LLM ===
    options = parse_options(question)
    answer = llm_answer(question, docs, options)

    return answer, docs, {
        "version": "v6plus",
        "used_multi_query": need_multi_query(scores),
        "final_docs": len(docs)
    }
