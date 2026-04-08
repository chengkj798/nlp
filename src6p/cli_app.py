import sys, time
from rag_demo import rag_answer, generate_mcq_from_kp

def detect_intent(text: str):
    if text.startswith("出题"):
        return "generate"
    if text.startswith("帮助"):
        return "help"
    return "qa"

def stream_print(text: str):
    for ch in text:
        print(ch, end="", flush=True)
        time.sleep(0.01)
    print()

def main():
    print("FundAssistant v6plus (输入 exit 退出)")
    while True:
        q = input(">> ").strip()
        if q == "exit":
            break

        intent = detect_intent(q)

        if intent == "help":
            print("可用指令：\n- 直接提问\n- 出题 <知识点>")
        elif intent == "generate":
            kp = q.replace("出题", "").strip()
            res = generate_mcq_from_kp(kp, [])
            stream_print(res)
        else:
            res = rag_answer(q)
            stream_print(res["answer"])
            print(f"\n置信度：{res['confidence']}")
            print("引文：")
            for c in res["citations"]:
                print(f"- {c['source']} p.{c['page']}")

if __name__ == "__main__":
    main()
