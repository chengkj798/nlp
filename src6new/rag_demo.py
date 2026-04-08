from __future__ import annotations

# src/rag_demo.py
from typing import Tuple, List, Optional, Dict, Any
import time
import re
from collections import Counter

from openai import OpenAI, RateLimitError
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from config import (
    EFUND_BASE_URL,
    EFUND_API_KEY,
    EFUND_USER_NAME,
    EFUND_ACC_TOKEN,
    EFUND_SOURCE,
    VECTORSTORE_PATH,
    TOP_K,
)


# ==========================
# 1) Embeddings / Vectorstore
# ==========================
class SafeOpenAIEmbeddings(OpenAIEmbeddings):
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
                    if retries > 5:
                        print("❌ embed_documents 重试超过 5 次，抛出异常")
                        raise
                    wait = 2 * retries
                    print(f"⚠️ embed_documents 被限流，休息 {wait} 秒后第 {retries} 次重试 ...")
                    time.sleep(wait)
        return all_embeddings

    def embed_query(self, text: str):
        retries = 0
        while True:
            try:
                return super().embed_query(text)
            except RateLimitError:
                retries += 1
                if retries > 5:
                    print("❌ embed_query 重试超过 5 次，抛出异常")
                    raise
                wait = 2 * retries
                print(f"⚠️ embed_query 被限流，休息 {wait} 秒后第 {retries} 次重试 ...")
                time.sleep(wait)


def get_embeddings():
    return SafeOpenAIEmbeddings(
        model="text-embedding-ada-002",
        api_key=EFUND_API_KEY,
        base_url=EFUND_BASE_URL,
    )


def get_vectorstore():
    embeddings = get_embeddings()
    vs = FAISS.load_local(
        VECTORSTORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return vs


def get_llm_client() -> OpenAI:
    headers = {
        "Efunds-User-Name": EFUND_USER_NAME,
        "Efunds-Acc-Token": EFUND_ACC_TOKEN,
        "Efunds-Source": EFUND_SOURCE,
    }
    client = OpenAI(
        base_url=EFUND_BASE_URL,
        api_key=EFUND_API_KEY,
        default_headers=headers,
    )
    return client


# ==========================
# 2) Intent detection
# ==========================
EXAM_PATTERNS = [
    r"下列.*(正确|错误|不正确|不属于|属于).*是",
    r"以下.*(正确|错误|不正确|不属于|属于).*是",
    r"下列.*说法.*(正确|错误|不正确)",
    r"(单选题|多选题|判断题)",
    r"关于.*(正确|错误|不正确).*说法",
    r"请选择.*(正确|错误|不正确)",
]


def detect_exam_intent(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    return any(re.search(p, t) for p in EXAM_PATTERNS)


def has_options(text: str) -> bool:
    # 支持 A. / A、/ A: / A：/ A) 以及全角Ａ-Ｄ
    return bool(re.search(r"(?:^|\n)\s*[A-DＡ-Ｄ][\.\、:：\)\]]\s*", text))


# ==========================
# 3) Confidence + citations (heuristic)
# ==========================
def _doc_page(meta: Dict[str, Any]) -> Optional[int]:
    p = (meta or {}).get("page", None)
    return p if isinstance(p, int) else None


def extract_citations(docs) -> List[Dict[str, Any]]:
    cites = []
    for d in docs:
        meta = d.metadata or {}
        cites.append(
            {
                "source": meta.get("source", "教材"),
                "page": (meta.get("page") + 1) if isinstance(meta.get("page"), int) else None,
            }
        )
    return cites


def estimate_confidence_from_docs(docs) -> float:
    """
    在没有 rerank score 的情况下，用证据“页码一致性”做启发式置信度：
    - 同页/邻页聚集越强，越可信
    - 证据数量越多，越可信（但上限封顶）
    """
    if not docs:
        return 0.30

    pages = []
    for d in docs:
        p = _doc_page(d.metadata or {})
        if p is not None:
            pages.append(p)

    if not pages:
        # 没有页码信息，保守一些
        return 0.45

    # 统计页码出现次数
    cnt = Counter(pages)
    most_page, most_n = cnt.most_common(1)[0]

    # 计算同页/邻页覆盖
    near_n = 0
    for p in pages:
        if abs(p - most_page) <= 1:
            near_n += 1

    coverage = near_n / max(1, len(pages))  # 0~1
    base = 0.55 + 0.25 * coverage  # 0.55~0.80
    bonus = min(0.10, 0.02 * len(docs))  # docs 越多略增
    conf = min(0.90, base + bonus)
    return round(conf, 2)


# ==========================
# 4) Prompts
# ==========================
SYSTEM_PROMPT_EXAM_WITH_OPTIONS = """
你是一名熟悉《证券投资基金》官方教材的基金从业考试辅导老师。
你的任务：根据提供的“教材片段”，回答用户提出的考试问题。

要求：
1. 严格根据【参考资料】作答，避免编造教材未出现的内容。
2. 如果是单选题（用户题干中包含 A/B/C/D 选项），请：
   - 第一行输出“最终答案：X”（X 为 A/B/C/D之一）
   - 后面用 2~4 句话解释理由，并引用关键概念（尽量贴教材表述）。
3. 如果【参考资料】明显不足以回答，请坦诚说明“不确定/资料不足”。
4. 不要输出与参考资料无关的知识点。
"""

SYSTEM_PROMPT_EXAM_NO_OPTIONS = """
你是一名熟悉《证券投资基金》官方教材的基金从业考试辅导老师。
用户给的是“考试题干语气”，但没有提供 A/B/C/D 选项。

要求：
1. 严格根据【参考资料】作答，避免编造教材未出现的内容。
2. 不要输出 A/B/C/D 字母，不要猜“最终答案：X”。
3. 你要输出“正确结论/正确表述”（相当于把正确选项的内容说出来），并给出依据。
4. 如果资料不足，明确说“不确定/资料不足”，并说明需要哪些信息（例如用户提供选项）。
输出格式必须为：
【正确结论】
...
【依据】
- 教材 pX: ...
【提示】
...
"""

SYSTEM_PROMPT_NORMAL_QA = """
你是一名熟悉《证券投资基金》官方教材的讲解老师。
你的任务：根据提供的“教材片段”，回答用户的问题。

要求：
1. 严格根据【参考资料】作答，避免编造教材未出现的内容。
2. 给出清晰、简洁、可学习的解释，尽量使用教材术语。
3. 如果资料不足，明确说明“不确定/资料不足”，并提示用户补充信息。
"""

def build_user_prompt(question: str, context: str) -> str:
    return f"""
【问题】
{question}

【参考资料】
{context}

请根据以上资料作答。
"""

def build_user_prompt_exam_with_options(question: str, context: str) -> str:
    return f"""
【问题】
{question}

【参考资料】
{context}

请根据以上资料作答。
如果是单选题且题干包含 A/B/C/D 选项，请务必在第一行给出“最终答案：X”，然后再解释理由。
"""

def build_user_prompt_exam_no_options(question: str, context: str) -> str:
    return f"""
【问题】
{question}

【参考资料】
{context}

请严格按 system 要求输出“正确结论/依据/提示”，不要输出 A/B/C/D 字母。
"""


# ==========================
# 5) Core RAG
# ==========================
def rag_answer(
    question: str,
    top_k: int = TOP_K,
) -> Tuple[str, List]:
    """
    返回：
      - answer_text: LLM 生成的答案文本（已经根据意图选择输出风格）
      - docs: 使用到的 top_k 个检索文档
    """
    vs = get_vectorstore()
    client = get_llm_client()

    # 1) 检索
    docs = vs.similarity_search(question, k=top_k)
    context_parts = []
    for idx, d in enumerate(docs, start=1):
        meta = d.metadata or {}
        page = meta.get("page", None)
        page_info = f"(第 {page + 1} 页)" if isinstance(page, int) else ""
        context_parts.append(f"[片段 {idx}] {page_info}\n{d.page_content}")
    context = "\n\n".join(context_parts)

    # 2) 判意图：做题 / 普通问答；以及是否含选项
    is_exam = detect_exam_intent(question)
    opt_present = has_options(question)

    # 3) 选 prompt
    if is_exam and opt_present:
        system_prompt = SYSTEM_PROMPT_EXAM_WITH_OPTIONS
        user_prompt = build_user_prompt_exam_with_options(question, context)
    elif is_exam and (not opt_present):
        system_prompt = SYSTEM_PROMPT_EXAM_NO_OPTIONS
        user_prompt = build_user_prompt_exam_no_options(question, context)
    else:
        system_prompt = SYSTEM_PROMPT_NORMAL_QA
        user_prompt = build_user_prompt(question, context)

    # 4) 调模型
    resp = client.chat.completions.create(
        model="EFundGPT-air",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
        stream=False,
    )
    answer = resp.choices[0].message.content or ""

    # 5) 追加：引文 + 置信度（让 CLI/用户可核验）
    conf = estimate_confidence_from_docs(docs)
    cites = extract_citations(docs)

    # 只在“非强制字母的情况”追加一个结构化尾巴，避免影响 eval 的 A/B/C/D 抽取
    # - 做题且含选项：eval 需要抓“最终答案：X”，所以不要在第一行前插任何东西
    # - 其余两种：追加即可
    if not (is_exam and opt_present):
        cite_lines = []
        for c in cites[:3]:
            if c["page"] is not None:
                cite_lines.append(f"- {c['source']} p.{c['page']}")
        cite_block = "\n".join(cite_lines) if cite_lines else "- （无页码信息）"

        answer = (
            answer.strip()
            + f"\n\n【置信度】\n{conf}\n"
            + "【引文】\n"
            + cite_block
        )

        # 做题但无选项：再补一句提示（不打断回答）
        if is_exam and (not opt_present):
            answer += "\n\n【提示】\n如果你粘贴 A–D 选项，我可以进一步映射出对应的“最终答案：X”。"

    return answer, docs


if __name__ == "__main__":
    q = "下列关于基金托管人职责的说法中，正确的是？"
    ans, docs = rag_answer(q)
    print("====== 答案 ======")
    print(ans)
    print("\n====== 参考片段页码（调试用）======")
    for i, d in enumerate(docs, start=1):
        page = d.metadata.get("page", None)
        print(f"片段 {i}: 第 {page + 1} 页" if isinstance(page, int) else f"片段 {i}: 未知页")
