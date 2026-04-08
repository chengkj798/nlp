from rag_demo import rag_answer
from config import TOP_K, PROJECT_TAG, VECTORSTORE_PATH

def main():
    print(f"====== 基金从业知识小助手（RAG Demo {PROJECT_TAG}）======")
    print("特点：Hybrid Retrieval(BM25+向量+RRF) + Option-aware rerank + 强制输出选项")
    print("索引目录：", VECTORSTORE_PATH)
    print("输入 q / quit 退出。\n")

    while True:
        q = input("👩‍💻 请输入你的问题：").strip()
        if q.lower() in {"q", "quit", "exit"}:
            print("再见～")
            break
        if not q:
            continue

        print("\n🔍 检索 & 生成中...\n")
        ans, docs, debug = rag_answer(q, top_k=TOP_K)

        print("📌【答案】")
        print(ans)

        print("\n📚【参考片段位置】")
        for i, d in enumerate(docs, start=1):
            page = (d.metadata or {}).get("page", None)
            page_info = f"第 {page + 1} 页" if page is not None else "未知页"
            print(f"- 片段 {i}: {page_info}")

        print("\n🧾【debug摘要】")
        keys = ["hybrid","vec_k","bm25_k","candidate_k","option_aware","forced_choice"]
        print({k: debug.get(k) for k in keys})

        print("\n" + "=" * 40 + "\n")

if __name__ == "__main__":
    main()
