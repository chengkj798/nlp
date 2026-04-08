import os
import json
import time

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from rag_demo import SafeOpenAIEmbeddings
from config import (
    TEXTBOOK_PATHS, CHUNK_SIZE, CHUNK_OVERLAP,
    EFUND_BASE_URL, EFUND_API_KEY,
    VECTORSTORE_PATH, EMBEDDING_MODEL, INDEX_META_PATH,
)


def load_docs() -> list[Document]:
    docs: list[Document] = []
    for path in TEXTBOOK_PATHS:
        if not os.path.exists(path):
            raise FileNotFoundError(f"教材未找到：{path}")
        print(f"📕 加载教材: {path}")
        loader = PyPDFLoader(path)
        pdf_docs = loader.load()
        print(f"  -> {len(pdf_docs)} 页")
        docs.extend(pdf_docs)
    return docs


def split_docs(docs: list[Document]) -> list[Document]:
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
    print(f"  -> 共 {len(chunks)} 个 chunks (chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")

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
        "vectorstore_path": VECTORSTORE_PATH,
    }
    os.makedirs(os.path.dirname(INDEX_META_PATH), exist_ok=True)
    with open(INDEX_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("✅ 索引构建完成")
    print("FAISS:", VECTORSTORE_PATH)
    print("META :", INDEX_META_PATH)


if __name__ == "__main__":
    main()
