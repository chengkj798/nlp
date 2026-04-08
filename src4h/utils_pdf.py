from __future__ import annotations
import re
from typing import List, Optional, Dict, Any
from pypdf import PdfReader

CHAPTER_HEAD_RE = re.compile(r"^\s*第\s*([一二三四五六七八九十\d]+)\s*章\s*(.+?)\s*$")
TOC_LINE_RE = re.compile(r"(第\s*([一二三四五六七八九十\d]+)\s*章)\s*([^\d]{2,}?)\s*(\d{1,4})\s*$")

CN_NUM = {"一":1,"二":2,"三":3,"四":4,"五":5,"六":6,"七":7,"八":8,"九":9,"十":10}

def cn_to_int(s: str) -> int:
    s = (s or "").strip()
    if s.isdigit():
        return int(s)
    if s == "十":
        return 10
    if "十" in s:
        parts = s.split("十")
        a = parts[0]
        b = parts[1] if len(parts) > 1 else ""
        tens = CN_NUM.get(a, 1) if a else 1
        ones = CN_NUM.get(b, 0) if b else 0
        return tens * 10 + ones
    return CN_NUM.get(s, 0)

def read_page_texts(pdf_path: str, max_pages: Optional[int] = None) -> List[str]:
    reader = PdfReader(pdf_path)
    n = len(reader.pages)
    max_pages = n if max_pages is None else min(max_pages, n)
    out = []
    for i in range(max_pages):
        try:
            out.append(reader.pages[i].extract_text() or "")
        except Exception:
            out.append("")
    return out

def find_toc_pages(texts: List[str], max_scan: int = 12) -> List[int]:
    toc_pages = []
    for i, t in enumerate(texts[:max_scan]):
        tt = (t or "").replace(" ", "")
        if "目录" in tt:
            toc_pages.append(i)
        elif ("章" in tt and ("……" in tt or "...." in tt or "…" in tt) and sum(ch.isdigit() for ch in tt) >= 3):
            toc_pages.append(i)
    return toc_pages[:3]

def parse_toc(texts: List[str], toc_pages: List[int]) -> List[Dict[str, Any]]:
    buf = "\n".join(texts[i] for i in toc_pages if i < len(texts))
    lines = [ln.strip() for ln in buf.splitlines() if ln.strip()]
    chapters = []
    for ln in lines:
        norm = ln.replace("……", " ").replace("…", " ").replace(".", " ")
        m = TOC_LINE_RE.search(norm)
        if not m:
            continue
        chap_cn = m.group(2)
        chap_no = cn_to_int(chap_cn)
        title = re.sub(r"\s+", " ", m.group(3)).strip()
        book_page = int(m.group(4))
        if chap_no <= 0 or not title:
            continue
        chapters.append({"chapter": chap_no, "title": title, "book_page_start": book_page})
    seen = set()
    uniq = []
    for c in chapters:
        if c["chapter"] in seen:
            continue
        seen.add(c["chapter"])
        uniq.append(c)
    uniq.sort(key=lambda x: x["chapter"])
    return uniq

def fallback_scan_chapters(texts: List[str]):
    chapters = []
    for i, t in enumerate(texts):
        head = "\n".join((t or "").splitlines()[:12])
        for ln in head.splitlines():
            m = CHAPTER_HEAD_RE.match(ln.strip())
            if m:
                chap_no = cn_to_int(m.group(1))
                title = re.sub(r"\s+", " ", (m.group(2) or "")).strip()
                if chap_no > 0 and title:
                    chapters.append({"chapter": chap_no, "title": title, "pdf_page_start_0": i})
                break
    seen = set()
    uniq = []
    for c in chapters:
        if c["chapter"] in seen:
            continue
        seen.add(c["chapter"])
        uniq.append(c)
    uniq.sort(key=lambda x: x["chapter"])
    return uniq

def locate_chapter_starts_by_heading(texts: List[str], chapters: List[Dict[str, Any]]) -> Dict[int, int]:
    """
    更稳章起始页定位：
    - 跳过目录/疑似目录页（同页出现大量“第X章”）
    - 要求“第X章” + （标题强匹配 或 标题关键词弱匹配）
    - 扫描更大范围（前80行 + 整页兜底）
    """
    def norm(s: str) -> str:
        return re.sub(r"\s+", "", (s or "")).replace("（", "(").replace("）", ")")

    def is_toc_like(page_text: str) -> bool:
        t = norm(page_text)
        if "目录" in t:
            return True
        n = len(re.findall(r"第\s*[一二三四五六七八九十\d]+\s*章", page_text))
        return n >= 4

    def title_keywords(title: str) -> List[str]:
        t = norm(title)
        kws = []
        parts = re.findall(r"[\u4e00-\u9fa5]{2,}", t)
        for p in parts:
            kws.append(p[:4])
            if len(kws) >= 4:
                break
        return [k for k in kws if k]

    chap_targets = {c["chapter"] for c in chapters}
    chap_title = {c["chapter"]: c.get("title", "") for c in chapters}

    mapping: Dict[int, int] = {}
    for i, page in enumerate(texts):
        if not page:
            continue
        if is_toc_like(page):
            continue

        lines = page.splitlines() or []
        head = "\n".join(lines[:80])
        head_n = norm(head)
        page_n = norm(page)

        m = re.search(r"第\s*([一二三四五六七八九十\d]+)\s*章", head)
        if not m:
            m = re.search(r"第\s*([一二三四五六七八九十\d]+)\s*章", page)
        if not m:
            continue

        chap_no = cn_to_int(m.group(1))
        if chap_no not in chap_targets or chap_no in mapping:
            continue

        title = chap_title.get(chap_no, "")
        tn = norm(title)

        strong = bool(tn and (tn in head_n or tn in page_n))

        weak = False
        kws = title_keywords(title)
        if kws:
            weak = any((kw in head_n or kw in page_n) for kw in kws)

        if not (strong or weak):
            continue

        mapping[chap_no] = i

    return mapping
