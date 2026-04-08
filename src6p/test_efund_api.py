# optional
# src/test_efund_api.py
from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

EFUND_BASE_URL = os.getenv("EFUND_BASE_URL", "").rstrip("/")
EFUND_API_KEY = os.getenv("EFUND_API_KEY")
EFUND_USER_NAME = os.getenv("EFUND_USER_NAME", "")
EFUND_ACC_TOKEN = os.getenv("EFUND_ACC_TOKEN", "")
EFUND_SOURCE = os.getenv("EFUND_SOURCE", "FundAssistantDemo")


def main():
    if not EFUND_BASE_URL or not EFUND_API_KEY:
        raise RuntimeError("请先在 .env 中设置 EFUND_BASE_URL 和 EFUND_API_KEY")

    headers = {
        # 这些必须是英文/ASCII，不能写中文
        "Efunds-User-Name": EFUND_USER_NAME,
        "Efunds-Acc-Token": EFUND_ACC_TOKEN,
        "Efunds-Source": EFUND_SOURCE,
    }

    client = OpenAI(
        base_url=EFUND_BASE_URL,
        api_key=EFUND_API_KEY,
        default_headers=headers,
    )

    resp = client.chat.completions.create(
        model="EFundGPT-air",  # 外网域名下也会走统一模型路由
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "用一句中文自我介绍一下你自己。"},
        ],
        temperature=0.5,
        stream=False,
    )

    print("EFundGPT调用成功：")
    print(resp.choices[0].message.content)


if __name__ == "__main__":
    main()
