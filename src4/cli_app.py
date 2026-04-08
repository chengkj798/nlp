from rag_demo import rag_answer
from config import TOP_K, PROJECT_TAG, VECTORSTORE_PATH

def main():
    print(f"====== 基金从业知识小助手（RAG Demo {PROJECT_TAG}）======")
    print("v4e：v4 baseline + Evidence Consistency Guard（更稳）")
    print("索引目录：", VECTORSTORE_PATH)
    print("输入 q / quit 退出。\n")

    while True:
        q = input("👩‍💻 请输入你的问题：").strip()
        if q.lower() in {"q", "quit", "exit"}:
            print("再见～")
            break
        if not q:
            continue
        ans, docs, debug = rag_answer(q, top_k=TOP_K)
        print("\n📌【答案】\n", ans)
        print("\n🧾【debug.evidence_guard】\n", debug.get("evidence_guard"))
        print("\n" + "=" * 40 + "\n")

if __name__ == "__main__":
    main()
