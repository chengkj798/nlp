import os
import re
import time
import json
from typing import Optional, List, Dict, Any

from openpyxl import load_workbook, Workbook
from tqdm import tqdm

from rag_demo import rag_answer
from config import DEV_EXCEL_PATH, TOP_K, EVAL_OUT_XLSX, PROJECT_TAG

QUESTION_COL = "问题"
LABEL_COL = "答案"
NO_COL = "No."

def load_eval_records(path: str) -> List[Dict[str, Any]]:
    wb = load_workbook(path, data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows: List[List[Any]] = []
    for row in ws.iter_rows(values_only=True):
        rows.append(list(row))

    header_idx = None
    headers: List[str] = []
    for i, row in enumerate(rows):
        cells = [("" if c is None else str(c).strip()) for c in row]
        if QUESTION_COL in cells and LABEL_COL in cells:
            header_idx = i
            headers = cells
            break
    if header_idx is None:
        raise ValueError("未找到包含 '问题' 和 '答案' 的表头行")

    q_idx = headers.index(QUESTION_COL)
    a_idx = headers.index(LABEL_COL)
    no_idx = headers.index(NO_COL) if NO_COL in headers else None

    recs: List[Dict[str, Any]] = []
    for row in rows[header_idx+1:]:
        cells = [("" if c is None else str(c)) for c in row]
        if q_idx >= len(cells) or a_idx >= len(cells):
            continue
        q = (cells[q_idx] or "").strip()
        a = (cells[a_idx] or "").strip()
        if not q:
            continue
        if not a or a.lower() == "nan":
            continue
        rec = {QUESTION_COL: q, LABEL_COL: a, NO_COL: (cells[no_idx] if (no_idx is not None and no_idx < len(cells)) else "")}
        recs.append(rec)
    print(f"共 {len(recs)} 条有效记录（过滤 gold 空/NaN）")
    return recs

def extract_choice(text: str) -> Optional[str]:
    if not text:
        return None
    m = re.search(r"最终答案\s*[:：]\s*([A-D])\b", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"(答案是|选择|选)\s*([A-D])\b", text, re.IGNORECASE)
    if m2:
        return m2.group(2).upper()
    m3 = re.search(r"(?m)^\s*([A-D])\s*$", text.strip())
    if m3:
        return m3.group(1).upper()
    return None

def main():
    print("加载验证集:", DEV_EXCEL_PATH)
    records = load_eval_records(DEV_EXCEL_PATH)

    correct = 0
    total_time = 0.0
    for r in tqdm(records):
        q = r[QUESTION_COL]
        gold = str(r[LABEL_COL]).strip().upper()

        t0 = time.time()
        ans, docs, debug = rag_answer(q, top_k=TOP_K)
        dt = time.time() - t0
        total_time += dt

        pred = extract_choice(ans) or ""
        ok = (pred == gold)
        correct += int(ok)

        r["pred_answer"] = pred
        r["correct"] = bool(ok)
        r["latency_s"] = round(dt, 3)
        r["llm_raw_answer"] = ans
        r["evidence_guard"] = json.dumps(debug.get("evidence_guard", {}), ensure_ascii=False)
        r["debug"] = json.dumps(debug, ensure_ascii=False)

        time.sleep(0.01)

    total = len(records)
    acc = correct / total if total else 0.0
    print(f"\n✅ Done ({PROJECT_TAG}). total={total}, correct={correct}, acc={acc:.4f}, time={total_time:.1f}s")

    os.makedirs(os.path.dirname(EVAL_OUT_XLSX), exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "eval_result"
    ws.append([NO_COL, QUESTION_COL, LABEL_COL, "pred_answer", "correct", "latency_s", "llm_raw_answer", "evidence_guard", "debug"])
    for r in records:
        ws.append([
            r.get(NO_COL, ""),
            r.get(QUESTION_COL, ""),
            r.get(LABEL_COL, ""),
            r.get("pred_answer", ""),
            r.get("correct", False),
            r.get("latency_s", ""),
            r.get("llm_raw_answer", ""),
            r.get("evidence_guard", ""),
            r.get("debug", ""),
        ])
    wb.save(EVAL_OUT_XLSX)
    print("输出:", EVAL_OUT_XLSX)

if __name__ == "__main__":
    main()
