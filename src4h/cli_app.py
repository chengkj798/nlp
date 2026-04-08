# src/cli_app.py
from rag_demo import rag_answer
from config import TOP_K


def _print_sources(docs, debug):
    print("\n------ 引用片段（用于自查）------")
    for i, d in enumerate(docs, start=1):
        meta = d.metadata or {}
        page = meta.get("page", None)
        page_info = f"第 {page + 1} 页" if page is not None else "页码未知"
        print(f"[{i}] {page_info} | {meta.get('source', '')}")
        print((d.page_content or "")[:240].replace("\n", " "))
        print()

    if debug.get("rerank_used"):
        print("------ Rerank Top Scores ------")
        for it in debug.get("rerank_top", [])[: len(docs)]:
            print(f"candidate_idx={it['index']} score={it['score']:.4f}")


def main():
    print("====== 基金从业知识小助手（RAG Demo）======")
    print("输入与《证券投资基金》教材相关的问题。")
    print("输入 q / quit 退出。\n")

    while True:
        q = input("👩‍💻 请输入你的问题：").strip()
        if not q:
            continue
        if q.lower() in {"q", "quit", "exit"}:
            print("再见～")
            break

        ans, docs, debug = rag_answer(q, top_k=TOP_K)
        print("\n====== 模型回答 ======")
        print(ans)
        _print_sources(docs, debug)
        print("=================================\n")


if __name__ == "__main__":
    main()
