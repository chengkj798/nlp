# src/eval_dev.py
import os
import re
import time
from typing import List, Dict, Any, Optional, Tuple

from openpyxl import load_workbook, Workbook
from tqdm import tqdm

from rag_demo import rag_answer
from config import DEV_EXCEL_PATH, TOP_K

QUESTION_COL = "问题"
LABEL_COL = "答案"
NO_COL = "No."
OUT_XLSX = "data/eval/dev_with_pred.xlsx"


def _norm_label(x: str) -> str:
    if not x:
        return ""
    x = str(x).strip().upper()
    # 兼容 “A.” “A、” “A ” 等
    m = re.search(r"\b([ABCD])\b", x)
    return m.group(1) if m else x[:1]


def _extract_pred_letter(ans: str) -> str:
    """更稳健地从模型输出中抽取选项字母，避免把“XXX A股”等误判成答案。"""
    if not ans:
        return ""

    ans = str(ans).strip()

    # 1) 优先：第一行“最终答案：A”
    first_line = ans.splitlines()[0].strip() if ans.splitlines() else ans.strip()
    m = re.search(r"最终答案\s*[:：]\s*([ABCD])\b", first_line, flags=re.I)
    if m:
        return m.group(1).upper()

    # 2) 其次：前 3 行里出现“答案是 A / 答案：A / 选择A”
    head = "\n".join(ans.splitlines()[:3])
    m = re.search(r"(?:答案|选择)\s*(?:是|为)?\s*[:：]?\s*([ABCD])\b", head, flags=re.I)
    if m:
        return m.group(1).upper()

    # 3) 再其次：第一行只有一个字母
    m = re.match(r"^\s*([ABCD])\s*$", first_line, flags=re.I)
    if m:
        return m.group(1).upper()

    # 4) 最后兜底：全文独立字母，但排除 “A股/B股”等常见干扰
    m = re.search(r"\b([ABCD])\b(?!\s*股)", ans, flags=re.I)
    return m.group(1).upper() if m else ""
def load_dev_rows() -> Tuple[List[str], List[List[Any]]]:
    wb = load_workbook(DEV_EXCEL_PATH)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))

    header_idx = None
    headers: List[str] = []
    for i, row in enumerate(rows):
        if row is None:
            continue
        cells = [("" if c is None else str(c).strip()) for c in row]
        if QUESTION_COL in cells and LABEL_COL in cells:
            header_idx = i
            headers = cells
            break

    if header_idx is None:
        raise RuntimeError(f"未在 {DEV_EXCEL_PATH} 中找到表头（需包含 {QUESTION_COL}/{LABEL_COL}）")

    data_rows = rows[header_idx + 1 :]
    return headers, [list(r) for r in data_rows if r and any(v is not None for v in r)]


def ensure_out_dir():
    os.makedirs(os.path.dirname(OUT_XLSX), exist_ok=True)


def main():
    print(f"加载验证集: {DEV_EXCEL_PATH}")
    headers, data_rows = load_dev_rows()
    print(f"共解析出 {len(data_rows)} 条记录")
    ensure_out_dir()

    # 追加输出列
    out_headers = headers + [
        "pred_answer",
        "pred_choice",
        "is_correct",
        "latency_s",
        "candidate_k",
        "rerank_used",
        "retrieved_pages",
        "rerank_top_scores",
    ]

    wb_out = Workbook()
    ws_out = wb_out.active
    ws_out.title = "pred"
    ws_out.append(out_headers)

    # 找列索引
    def idx_of(col: str) -> int:
        return headers.index(col)

    q_idx = idx_of(QUESTION_COL)
    y_idx = idx_of(LABEL_COL)

    correct = 0
    total = 0
    t0 = time.time()

    for row in tqdm(data_rows, total=len(data_rows)):
        question = "" if row[q_idx] is None else str(row[q_idx]).strip()
        gold = _norm_label("" if row[y_idx] is None else str(row[y_idx]))

        if not question:
            continue

        start = time.time()
        ans, docs, debug = rag_answer(question, top_k=TOP_K)
        latency = time.time() - start

        pred = _extract_pred_letter(ans)
        is_ok = int(pred == gold) if pred and gold else 0

        total += 1
        correct += is_ok

        pages = debug.get("pages", [])
        pages_str = ",".join([str(p + 1) for p in pages if isinstance(p, int)])

        rerank_scores = debug.get("rerank_top", [])
        rerank_str = ";".join([f"{x['index']}:{x['score']:.4f}" for x in rerank_scores[:TOP_K]])

        ws_out.append(row + [
            ans,
            pred,
            is_ok,
            round(latency, 3),
            debug.get("candidate_k", ""),
            int(bool(debug.get("rerank_used"))),
            pages_str,
            rerank_str,
        ])

    acc = correct / max(1, total)
    print(f"✅ Done. total={total}, correct={correct}, acc={acc:.4f}, time={(time.time()-t0):.1f}s")
    wb_out.save(OUT_XLSX)
    print("输出:", OUT_XLSX)


if __name__ == "__main__":
    main()