from __future__ import annotations
import os, json, time
from typing import Dict, Any, List, Tuple, Optional

from config import TEXTBOOK_UPPER, TEXTBOOK_LOWER, META_DIR, CHAPTERS_JSON
from utils_pdf import read_page_texts, find_toc_pages, parse_toc, fallback_scan_chapters, locate_chapter_starts_by_heading

def _pick_stable_chapters(toc_chaps: List[Dict[str, Any]]) -> List[int]:
    # ✅ 自适应：按本册章节号选择稳定章（跳过本册最前2章）
    ch_nums = sorted({c["chapter"] for c in toc_chaps if isinstance(c.get("chapter"), int)})
    if not ch_nums:
        return []
    mn, mx = ch_nums[0], ch_nums[-1]
    start = mn + 2
    end = min(mx, start + 7)
    stable = [x for x in ch_nums if start <= x <= end]
    if len(stable) < 2:
        start = mn + 1
        end = min(mx, start + 10)
        stable = [x for x in ch_nums if start <= x <= end]
    return stable

def _estimate_offset(toc_chaps: List[Dict[str, Any]], heading_map: Dict[int, int], texts: List[str]) -> Tuple[Optional[int], Dict[str, Any]]:
    stable = _pick_stable_chapters(toc_chaps)
    offsets: List[int] = []
    used = []
    for c in toc_chaps:
        chap_no = c["chapter"]
        if chap_no not in stable:
            continue
        if chap_no not in heading_map:
            continue

        book_page = int(c["book_page_start"])
        pdf_1idx = int(heading_map[chap_no]) + 1
        if pdf_1idx < 1 or book_page < 1:
            continue

        head = "\n".join((texts[heading_map[chap_no]] or "").splitlines()[:120])
        
        if f"第{chap_no}章" not in head and "第" not in head:
            continue

        off = pdf_1idx - book_page
        offsets.append(off)
        used.append({"chapter": chap_no, "book_page": book_page, "pdf_1idx": pdf_1idx, "offset": off})

    dbg = {"stable_chapters": stable, "used_pairs": used, "offsets": offsets}
    if len(offsets) < 2:
        dbg["reason"] = "not_enough_pairs"
        return None, dbg

    offsets_sorted = sorted(offsets)
    median = offsets_sorted[len(offsets_sorted)//2]

    # ✅ 鲁棒过滤离群点（关键）
    keep = [o for o in offsets if abs(o - median) <= 5]
    dbg["raw_median_offset"] = median
    dbg["kept_offsets"] = keep

    if len(keep) >= 2:
        keep_sorted = sorted(keep)
        median = keep_sorted[len(keep_sorted)//2]
        spread = max(keep_sorted) - min(keep_sorted)
    else:
        spread = max(offsets_sorted) - min(offsets_sorted)

    dbg["median_offset"] = median
    dbg["spread"] = spread

    if median < 0 or median > 60:
        dbg["reason"] = f"offset_out_of_range({median})"
        return None, dbg
    if spread > 8:
        dbg["reason"] = f"spread_too_large({spread})"
        return None, dbg

    clean_used = []
    for u in used:
        if abs(u["offset"] - median) <= 8:
            clean_used.append(u)
    dbg["used_pairs"] = clean_used

    
    dbg["reason"] = "ok"
    return int(median), dbg

def _fix_ranges(chapters: List[Dict[str, Any]], total_pages: int, default_span: int = 18):
    chapters.sort(key=lambda x: x["chapter"])
    for i in range(len(chapters)):
        cur = chapters[i]
        nxt = chapters[i + 1] if i + 1 < len(chapters) else None
        s = cur.get("pdf_page_start_0", 0) or 0
        s = max(0, min(int(s), total_pages - 1))
        cur["pdf_page_start_0"] = s
        if nxt and nxt.get("pdf_page_start_0") is not None:
            e = int(nxt["pdf_page_start_0"]) - 1
        else:
            e = total_pages - 1
        if e < s:
            e = min(s + default_span, total_pages - 1)
        cur["pdf_page_end_0"] = e

def build_one(pdf_path: str, book_name: str) -> Dict[str, Any]:
    texts = read_page_texts(pdf_path, max_pages=None)
    total_pages = len(texts)

    toc_pages = find_toc_pages(texts, max_scan=15)
    toc_chaps = parse_toc(texts, toc_pages) if toc_pages else []
    heading_map = locate_chapter_starts_by_heading(texts, toc_chaps) if toc_chaps else {}

    if toc_chaps:
        offset, dbg = _estimate_offset(toc_chaps, heading_map, texts)
        if offset is not None:
            chapters = []
            for c in toc_chaps:
                c2 = dict(c)
                c2["pdf_page_start_0"] = max(0, int(c["book_page_start"]) + offset - 1)
                chapters.append(c2)
            source = {"mode": "toc+stable_align", "toc_pages": toc_pages, "offset_pdf1idx_minus_book": offset, "align_debug": dbg}
            _fix_ranges(chapters, total_pages)
            return {"book": book_name, "pdf_path": pdf_path, "chapters": chapters, "source": source}

        source = {"mode": "heading_fallback_due_to_align_fail", "toc_pages": toc_pages, "align_debug": dbg}
        chapters = fallback_scan_chapters(texts)
        _fix_ranges(chapters, total_pages)
        return {"book": book_name, "pdf_path": pdf_path, "chapters": chapters, "source": source}

    chapters = fallback_scan_chapters(texts)
    source = {"mode": "heading_fallback_no_toc", "toc_pages": toc_pages}
    _fix_ranges(chapters, total_pages)
    return {"book": book_name, "pdf_path": pdf_path, "chapters": chapters, "source": source}

def main():
    os.makedirs(META_DIR, exist_ok=True)
    upper = build_one(TEXTBOOK_UPPER, "upper")
    lower = build_one(TEXTBOOK_LOWER, "lower")
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "books": [upper, lower]}
    with open(CHAPTERS_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("✅ chapters parsed:", CHAPTERS_JSON)
    for b in out["books"]:
        src = b.get("source", {})
        print(f"- {b['book']}: chapters={len(b['chapters'])}, mode={src.get('mode')}, offset={src.get('offset_pdf1idx_minus_book')}")
        if "align_debug" in src:
            ad = src["align_debug"]
            print("  align_reason:", ad.get("reason"))
            print("  median_offset:", ad.get("median_offset"))
            print("  spread:", ad.get("spread"))
            pairs = ad.get("used_pairs", [])[:6]
            if pairs:
                print("  sample_pairs:", pairs)

if __name__ == "__main__":
    main()
