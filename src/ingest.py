import os
import json
import time
import re
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from rag_demo import SafeOpenAIEmbeddings
from config import (
    TEXTBOOK_PATHS,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EFUND_BASE_URL,
    EFUND_API_KEY,
    VECTORSTORE_PATH,
    EMBEDDING_MODEL,
    BM25_CORPUS_PATH,
    INDEX_META_PATH,
)

def tokenize_cn(text: str) -> List[str]:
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
                toks.extend([p[i:i+2] for i in range(len(p)-1)])
    return toks

def load_docs() -> List[Document]:
    docs: List[Document] = []
    for path in TEXTBOOK_PATHS:
        if not os.path.exists(path):
            raise FileNotFoundError(f"教材未找到：{path}")
        print(f"📕 加载教材: {path}")
        loader = PyPDFLoader(path)
        pdf_docs = loader.load()
        print(f"  -> {len(pdf_docs)} 页")
        docs.extend(pdf_docs)
    return docs

def split_docs(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "；", "，", " "],
    )
    return splitter.split_documents(docs)

def main():
    print("Step 1: 读取教材 ...")
    docs = load_docs()

    print("Step 2: 切分文本 ...")
    chunks = split_docs(docs)
    print(f"  -> 共 {len(chunks)} 个 chunks")

    print("Step 3: 构建 FAISS 向量库 ...")
    embeddings = SafeOpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=EFUND_API_KEY,
        base_url=EFUND_BASE_URL,
    )
    vectorstore = FAISS.from_documents(chunks, embedding=embeddings)

    os.makedirs(os.path.dirname(VECTORSTORE_PATH), exist_ok=True)
    vectorstore.save_local(VECTORSTORE_PATH)

    meta = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
    }
    try:
        meta["dim"] = len(embeddings.embed_query("dim_check"))
    except Exception:
        pass
    os.makedirs(os.path.dirname(INDEX_META_PATH), exist_ok=True)
    with open(INDEX_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    os.makedirs(os.path.dirname(BM25_CORPUS_PATH), exist_ok=True)
    with open(BM25_CORPUS_PATH, "w", encoding="utf-8") as f:
        for d in chunks:
            obj = {
                "page_content": d.page_content,
                "metadata": d.metadata,
                "tokens": tokenize_cn(d.page_content),
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print("✅ 索引构建完成")
    print("FAISS:", VECTORSTORE_PATH)
    print("BM25 :", BM25_CORPUS_PATH)
    print("META :", INDEX_META_PATH)

if __name__ == "__main__":
    main()
