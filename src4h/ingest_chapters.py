from __future__ import annotations
import os, json, time, re
from typing import List, Dict, Any

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from rag_demo import SafeOpenAIEmbeddings
from config import (
    CHAPTERS_JSON, CHAPTER_INDEX_PATH, CHAPTER_INDEX_META,
    EMBEDDING_MODEL, EFUND_API_KEY, EFUND_BASE_URL,
    TEXTBOOK_UPPER, TEXTBOOK_LOWER
)
from utils_pdf import read_page_texts

def load_chapters() -> Dict[str, Any]:
    if not os.path.exists(CHAPTERS_JSON):
        raise FileNotFoundError(f"{CHAPTERS_JSON} 不存在，请先运行 python src4h/parse_chapters.py")
    with open(CHAPTERS_JSON, "r", encoding="utf-8") as f:
        return json.load(f)

def key_terms(text: str, top_n: int = 12) -> List[str]:
    words = re.findall(r"[A-Za-z]+|[\u4e00-\u9fa5]{2,}", text)
    stop = set(["基金","投资","证券","管理","以及","根据","包括","可以","应当","不得","本章","本节","内容","规定"])
    freq = {}
    for w in words:
        if w in stop or len(w) < 2:
            continue
        freq[w] = freq.get(w, 0) + 1
    return [w for w,_ in sorted(freq.items(), key=lambda x: x[1], reverse=True)[:top_n]]

def build_summary(pdf_texts: List[str], chap: Dict[str, Any]) -> str:
    s = chap.get("pdf_page_start_0", 0)
    e = chap.get("pdf_page_end_0", None)
    if e is None:
        e = min(len(pdf_texts) - 1, s + 8)
    sample_pages = []
    for i in range(s, min(e+1, s+3)):
        t = (pdf_texts[i] or "").strip()
        if t:
            sample_pages.append(t[:1600])
    raw = "\n".join(sample_pages).strip()
    if not raw:
        raw = f"{chap.get('title','')}（该章文本提取较少，可能包含较多表格/图片）"
    raw = re.sub(r"\s+", " ", raw)
    if len(raw) > 900:
        raw = raw[:900]
    terms = key_terms(raw, 10)
    return f"章节：第{chap['chapter']}章 {chap.get('title','')}\n关键词：{', '.join(terms)}\n摘要片段：{raw}"

def main():
    meta = load_chapters()
    upper_texts = read_page_texts(TEXTBOOK_UPPER, max_pages=None)
    lower_texts = read_page_texts(TEXTBOOK_LOWER, max_pages=None)

    docs: List[Document] = []
    for book in meta["books"]:
        texts = upper_texts if book["book"] == "upper" else lower_texts
        for chap in book["chapters"]:
            cid = f"{book['book']}-{chap['chapter']}"
            summ = build_summary(texts, chap)
            md = {
                "chapter_id": cid,
                "title": chap.get("title",""),
                "book": book["book"],
                "pdf_page_start_0": chap.get("pdf_page_start_0"),
                "pdf_page_end_0": chap.get("pdf_page_end_0"),
                "book_page_start": chap.get("book_page_start"),
                "book_page_end": chap.get("book_page_end"),
            }
            docs.append(Document(page_content=summ, metadata=md))

    print(f"📌 章节摘要条目数: {len(docs)}")
    emb = SafeOpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=EFUND_API_KEY, base_url=EFUND_BASE_URL)
    vs = FAISS.from_documents(docs, embedding=emb)

    os.makedirs(os.path.dirname(CHAPTER_INDEX_PATH), exist_ok=True)
    vs.save_local(CHAPTER_INDEX_PATH)

    with open(CHAPTER_INDEX_META, "w", encoding="utf-8") as f:
        json.dump({"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "embedding_model": EMBEDDING_MODEL, "type":"chapter_summary"}, f, ensure_ascii=False, indent=2)

    print("✅ chapter index saved:", CHAPTER_INDEX_PATH)
    print("META:", CHAPTER_INDEX_META)

if __name__ == "__main__":
    main()
