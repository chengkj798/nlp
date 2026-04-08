import os
import httpx
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

EFUND_BASE_URL = os.getenv("EFUND_BASE_URL", "https://aigc.efunds.com.cn/v1").rstrip("/")
EFUND_API_KEY = os.getenv("EFUND_API_KEY")
EFUND_USER_NAME = os.getenv("EFUND_USER_NAME", "")
EFUND_ACC_TOKEN = os.getenv("EFUND_ACC_TOKEN", "")
EFUND_SOURCE = os.getenv("EFUND_SOURCE", "FundAssistantDemo")

def join_url(path: str) -> str:
    base = EFUND_BASE_URL.rstrip("/")
    if not path.startswith("/"):
        path = "/" + path
    if base.endswith("/v1") and path.startswith("/v1/"):
        path = path[len("/v1"):]
    return base + path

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
        model="EFundGPT-air",
        messages=[{"role":"user","content":"用一句中文自我介绍一下你自己。"}],
        temperature=0.2,
        stream=False,
    )
    print("[chat] OK:", resp.choices[0].message.content)

def test_rerank():
    url = join_url("/rerank")
    payload = {
        "model": "EFundGPT-reranker",
        "query": "开放式基金赎回",
        "documents": [
            "开放式基金可以随时申购和赎回。",
            "封闭式基金份额固定。",
            "ETF 是交易型开放式指数基金。",
        ],
    }
    with httpx.Client(timeout=60.0) as c:
        r = c.post(url, headers=headers(), json=payload)
    r.raise_for_status()
    data = r.json()
    print("[rerank] OK:", data.get("results", [])[:3])

if __name__ == "__main__":
    if not EFUND_API_KEY:
        raise RuntimeError("请先在 .env 中设置 EFUND_API_KEY")
    print("EFUND_BASE_URL:", EFUND_BASE_URL)
    test_chat()
    test_rerank()
