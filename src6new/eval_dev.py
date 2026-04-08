# src/eval_dev.py
import re
import time
from typing import Optional, List, Dict, Any

from openpyxl import load_workbook, Workbook
from tqdm import tqdm

from rag_demo import rag_answer
from rag_demo import has_options  # ✅ 新增：用于判断题干是否含选项
from config import DEV_EXCEL_PATH, TOP_K

QUESTION_COL = "问题"
LABEL_COL = "答案"
NO_COL = "No."
OUT_XLSX = "data/eval/dev_with_pred.xlsx"


def load_eval_records(path: str) -> List[Dict[str, Any]]:
    print(f"使用 openpyxl 手工解析验证集: {path}")
    wb = load_workbook(path, data_only=True)
    sheet_name = wb.sheetnames[0]
    ws = wb[sheet_name]
    print("工作表名称:", sheet_name)

    rows: List[List[Any]] = []
    for row in ws.iter_rows(values_only=True):
        rows.append(list(row))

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
        raise ValueError("在 Excel 中没有找到同时包含 '问题' 和 '答案' 的表头行")

    print("检测到表头行索引:", header_idx)
    print("表头内容:", headers)

    q_idx = headers.index(QUESTION_COL)
    a_idx = headers.index(LABEL_COL)
    no_idx = headers.index(NO_COL) if NO_COL in headers else None

    records: List[Dict[str, Any]] = []
    for row in rows[header_idx + 1 :]:
        if row is None:
            continue
        cells = [("" if c is None else str(c)) for c in row]

        if q_idx >= len(cells) or a_idx >= len(cells):
            continue

        question = cells[q_idx].strip()
        answer = cells[a_idx].strip()
        if not question and not answer:
            continue

        rec: Dict[str, Any] = {
            QUESTION_COL: question,
            LABEL_COL: answer,
        }
        if no_idx is not None and no_idx < len(cells):
            rec[NO_COL] = cells[no_idx]
        else:
            rec[NO_COL] = ""

        records.append(rec)

    print(f"共解析出 {len(records)} 条记录")
    return records


def extract_option_from_answer(text: str) -> Optional[str]:
    if not text:
        return None

    m = re.search(r"[答最]*\s*终?\s*案?\s*[:：]?\s*([A-D])\b", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()

    m2 = re.search(r"\b([A-D])\b", text)
    if m2:
        return m2.group(1).upper()

    return None


def main():
    print("加载验证集:", DEV_EXCEL_PATH)
    records = load_eval_records(DEV_EXCEL_PATH)
    print(f"共 {len(records)} 道题，开始评估 RAG ...")

    for r in records:
        r["pred_answer"] = None
        r["llm_raw_answer"] = None
        r["correct"] = None

    correct_cnt = 0
    scored_cnt = 0  # ✅ 实际参与打分的题数（题干含选项）

    for r in tqdm(records):
        question = r[QUESTION_COL]
        gold = str(r[LABEL_COL]).strip().upper()

        answer_text, _docs = rag_answer(question, top_k=TOP_K)
        r["llm_raw_answer"] = answer_text

        # ✅ 如果题干不含选项，则这个版本不会输出 A/B/C/D（这是设计目标）
        #    这种题不参与“选项字母准确率”的打分，避免误报
        if not has_options(question):
            r["pred_answer"] = None
            r["correct"] = ""
        else:
            pred_opt = extract_option_from_answer(answer_text)
            r["pred_answer"] = pred_opt

            scored_cnt += 1
            if pred_opt is not None and pred_opt == gold:
                r["correct"] = True
                correct_cnt += 1
            else:
                r["correct"] = False

        time.sleep(0.05)

    acc = correct_cnt / scored_cnt if scored_cnt > 0 else 0.0
    print(f"\n✅ Eval 完成. Accuracy = {acc:.4f} ({correct_cnt}/{scored_cnt})")
    print(f"（其中 {len(records) - scored_cnt} 道题因题干无选项，按设计不输出字母，未计入准确率）")

    wb = Workbook()
    ws = wb.active
    ws.title = "eval_result"

    header = [NO_COL, QUESTION_COL, LABEL_COL, "pred_answer", "llm_raw_answer", "correct"]
    ws.append(header)

    for r in records:
        row = [
            r.get(NO_COL, ""),
            r.get(QUESTION_COL, ""),
            r.get(LABEL_COL, ""),
            r.get("pred_answer", ""),
            r.get("llm_raw_answer", ""),
            str(r.get("correct", "")),
        ]
        ws.append(row)

    import os
    os.makedirs(os.path.dirname(OUT_XLSX), exist_ok=True)
    wb.save(OUT_XLSX)
    print("详细结果已保存到:", OUT_XLSX)


if __name__ == "__main__":
    main()
