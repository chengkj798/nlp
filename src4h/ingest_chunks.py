from __future__ import annotations
import os, json, time
from typing import List, Dict, Any

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_demo import SafeOpenAIEmbeddings
from config import (
    CHAPTERS_JSON, CHUNK_INDEX_PATH, CHUNK_INDEX_META,
    EMBEDDING_MODEL, EFUND_API_KEY, EFUND_BASE_URL,
    TEXTBOOK_UPPER, TEXTBOOK_LOWER,
    CHUNK_SIZE, CHUNK_OVERLAP,
)

def load_chapters() -> Dict[str, Any]:
    if not os.path.exists(CHAPTERS_JSON):
        raise FileNotFoundError(f"{CHAPTERS_JSON} 不存在，请先运行 python src4h/parse_chapters.py")
    with open(CHAPTERS_JSON, "r", encoding="utf-8") as f:
        return json.load(f)

def load_pdf_docs(pdf_path: str) -> List[Document]:
    loader = PyPDFLoader(pdf_path)
    return loader.load()

def main():
    meta = load_chapters()

    upper_pages = load_pdf_docs(TEXTBOOK_UPPER)
    lower_pages = load_pdf_docs(TEXTBOOK_LOWER)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "；", "，", " "],
    )

    all_chunks: List[Document] = []
    for book in meta["books"]:
        pages = upper_pages if book["book"] == "upper" else lower_pages
        for chap in book["chapters"]:
            cid = f"{book['book']}-{chap['chapter']}"
            s = chap.get("pdf_page_start_0", 0)
            e = chap.get("pdf_page_end_0", None)
            if e is None:
                e = len(pages) - 1
            s = max(0, min(int(s), len(pages)-1))
            e = max(s, min(int(e), len(pages)-1))

            chap_pages = pages[s:e+1]
            for d in chap_pages:
                md = dict(d.metadata or {})
                md["chapter_id"] = cid
                md["book"] = book["book"]
                d.metadata = md

            chunks = splitter.split_documents(chap_pages)
            for c in chunks:
                md = dict(c.metadata or {})
                md["chapter_id"] = cid
                md["book"] = book["book"]
                c.metadata = md

            all_chunks.extend(chunks)

    print(f"📌 chunk 数量: {len(all_chunks)}")
    emb = SafeOpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=EFUND_API_KEY, base_url=EFUND_BASE_URL)
    vs = FAISS.from_documents(all_chunks, embedding=emb)

    os.makedirs(os.path.dirname(CHUNK_INDEX_PATH), exist_ok=True)
    vs.save_local(CHUNK_INDEX_PATH)

    with open(CHUNK_INDEX_META, "w", encoding="utf-8") as f:
        json.dump({"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "embedding_model": EMBEDDING_MODEL, "type":"chunk"}, f, ensure_ascii=False, indent=2)

    print("✅ chunk index saved:", CHUNK_INDEX_PATH)
    print("META:", CHUNK_INDEX_META)

if __name__ == "__main__":
    main()
