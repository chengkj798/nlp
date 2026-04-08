# src/test_efund_api.py
"""快速自测 EFundGPT 接口：chat / embedding / rerank"""

from __future__ import annotations
import json
import httpx
from openai import OpenAI

from config import (
    EFUND_BASE_URL,
    EFUND_API_KEY,
    EFUND_USER_NAME,
    EFUND_ACC_TOKEN,
    EFUND_SOURCE,
    LLM_MODEL,
    EMBEDDING_MODEL,
    RERANK_MODEL,
)


def _join_url(path: str) -> str:
    base = EFUND_BASE_URL.rstrip("/")
    p = path if path.startswith("/") else "/" + path
    if base.endswith("/v1") and p.startswith("/v1/"):
        p = p[len("/v1") :]
    return base + p


def headers():
    return {
        "Authorization": f"Bearer {EFUND_API_KEY}",
        "Efunds-User-Name": EFUND_USER_NAME,
        "Efunds-Acc-Token": EFUND_ACC_TOKEN,
        "Efunds-Source": EFUND_SOURCE,
        "Content-Type": "application/json",
    }


def test_chat():
    client = OpenAI(
        base_url=EFUND_BASE_URL,
        api_key=EFUND_API_KEY,
        default_headers={
            "Efunds-User-Name": EFUND_USER_NAME,
            "Efunds-Acc-Token": EFUND_ACC_TOKEN,
            "Efunds-Source": EFUND_SOURCE,
        },
    )
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": "用一句话解释什么是开放式基金。"}],
        temperature=0.0,
        stream=False,
    )
    print("CHAT OK:", resp.choices[0].message.content)


def test_embedding():
    client = OpenAI(
        base_url=EFUND_BASE_URL,
        api_key=EFUND_API_KEY,
        default_headers={
            "Efunds-User-Name": EFUND_USER_NAME,
            "Efunds-Acc-Token": EFUND_ACC_TOKEN,
            "Efunds-Source": EFUND_SOURCE,
        },
    )
    # openai sdk 的 embeddings endpoint 是 /embeddings（不要手拼 /v1/embeddings）
    resp = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=["基金的募集与运作", "开放式基金与封闭式基金的区别"],
    )
    print("EMB OK: dims=", len(resp.data[0].embedding))


def test_rerank():
    url = _join_url("/rerank")
    payload = {
        "model": RERANK_MODEL,
        "query": "开放式基金和封闭式基金的主要区别是什么？",
        "documents": [
            "封闭式基金的基金份额在基金合同期限内固定不变，可以在证券交易所上市交易。",
            "开放式基金的基金份额不固定，投资者可以按基金合同约定随时申购和赎回。",
            "股票的市盈率用于衡量估值水平。",
        ],
    }
    with httpx.Client(timeout=30.0) as c:
        r = c.post(url, headers=headers(), json=payload)
        r.raise_for_status()
        data = r.json()
    print("RERANK OK:", json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    test_chat()
    test_embedding()
    test_rerank()
