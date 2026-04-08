# src/ingest.py
import os
import time
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from openai import RateLimitError  # 429

from config import (
    TEXTBOOK_PATHS,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EFUND_BASE_URL,
    EFUND_API_KEY,
    VECTORSTORE_PATH,
    EMBEDDING_MODEL,
)


# ========= 限流友好版 Embedding =========
class SafeOpenAIEmbeddings(OpenAIEmbeddings):
    """小批量 + RateLimit 重试"""

    def embed_documents(self, texts, chunk_size: int = 16):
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
                    print(f"⚠️ embedding 限流，batch={len(batch)}，等待 {wait:.1f}s，第 {retries} 次重试 ...")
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
                print(f"⚠️ embed_query 限流，等待 {wait:.1f}s，第 {retries} 次重试 ...")
                time.sleep(wait)


def load_docs() -> List:
    docs = []
    for path in TEXTBOOK_PATHS:
        if not os.path.exists(path):
            raise FileNotFoundError(f"教材未找到：{path}")
        print(f"📕 加载教材: {path}")
        loader = PyPDFLoader(path)
        pdf_docs = loader.load()
        print(f"  -> {len(pdf_docs)} 页")
        docs.extend(pdf_docs)
    return docs


def split_docs(docs: List):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],
    )
    return splitter.split_documents(docs)


def build_embeddings():
    """使用公司统一 OpenAI 兼容接口的 embedding 模型"""
    return SafeOpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=EFUND_API_KEY,
        base_url=EFUND_BASE_URL,
    )


def main():
    print("Step 1: 读取教材 ...")
    docs = load_docs()

    print("Step 2: 切分文本 ...")
    chunks = split_docs(docs)
    print(f"  -> 共 {len(chunks)} 个 chunks")

    print("Step 3: 构建 FAISS 向量库 ...")
    embeddings = build_embeddings()
    vectorstore = FAISS.from_documents(chunks, embedding=embeddings)

    # 确保目录存在
    os.makedirs(os.path.dirname(VECTORSTORE_PATH), exist_ok=True)
    vectorstore.save_local(VECTORSTORE_PATH)

    print("✅ FAISS 索引构建完成")
    print("索引路径:", VECTORSTORE_PATH)


if __name__ == "__main__":
    main()
