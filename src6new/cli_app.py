# src/cli_app.py
from rag_demo import rag_answer
from config import TOP_K


def main():
    print("====== 基金从业知识小助手（RAG Demo）======")
    print("输入与《证券投资基金》教材相关的问题。")
    print("输入 q / quit 退出。\n")

    while True:
        q = input("👩‍💻 请输入你的问题：").strip()
        if q.lower() in {"q", "quit", "exit"}:
            print("再见～")
            break
        if not q:
            continue

        print("\n🔍 检索 & 生成中...\n")
        ans, docs = rag_answer(q, top_k=TOP_K)

        print("📌【答案】")
        print(ans)

        print("\n📚【参考片段位置（debug 用，不一定给最终用户看）】")
        for i, d in enumerate(docs, start=1):
            page = d.metadata.get("page", None)
            page_info = f"第 {page + 1} 页" if page is not None else "未知页"
            print(f"- 片段 {i}: {page_info}")

        print("\n" + "=" * 40 + "\n")


if __name__ == "__main__":
    main()


# ===== v6plus CLI extensions =====
import time
from rag_demo import generate_mcq_by_kp

def detect_intent(text):
    if text.startswith("出题"):
        return "gen"
    if text.startswith("帮助"):
        return "help"
    return "qa"

def stream_print(text, delay=0.01):
    for ch in text:
        print(ch, end="", flush=True)
        time.sleep(delay)
    print()
# =================================
