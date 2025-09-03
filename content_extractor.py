#!/usr/bin/env python3
# content_extractor_pdfminer.py
# Parse PDFs -> section/subsection-aware paragraph records with citation markers.
# Output: JSONL (one record per paragraph) ready for RAG indexing.

from __future__ import annotations
import argparse, json, re, os
from dataclasses import dataclass, asdict
from pathlib import Path
from statistics import median
from typing import List, Dict, Tuple, Optional

from pdfminer.high_level import extract_pages
from pdfminer.layout import LTTextContainer, LTTextLine, LTChar, LAParams

# ------- (Optional) tiny summarizer via OpenAI (set OPENAI_API_KEY or disable) -------
USE_SUMMARY = False
OPENAI_MODEL = "gpt-4o-mini"
try:
    from langchain_openai import ChatOpenAI
except Exception:
    ChatOpenAI = None

# ---------------- Config / Heuristics ----------------
HEAD_KEYWORDS = {
    "abstract", "introduction", "background", "related work", "methods",
    "materials", "experiments", "results", "discussion", "conclusion",
    "references", "acknowledgments", "acknowledgements", "appendix"
}
SECTION_NUMBER_RE = re.compile(r"^(?:\d+)(?:\.\d+)*([)\.]|\s)\s*.+$")  # 1 / 2.1 / 3.2.4 ...
COLUMN_SPLIT_MIN_GAP = 40.0      # points; gap in x0 suggesting two columns
FONT_SIZE_HEAD_DELTA = 1.2       # header if >= median_size * this
LINE_GAP_FACTOR = 1.15           # new paragraph if vgap > avg_line_height * this
INDENT_DELTA = 20.0              # new paragraph if indent jump exceeds this (points)

# --------------- Citation regexes ---------------
ENUM = re.compile(r"\[(\d+(?:\s*[-–]\s*\d+)?(?:\s*,\s*\d+)*)\]")
NAME = re.compile(r"\(([A-Z][A-Za-z\-\s.&]+?),\s*(\d{4}[a-z]?)\)")

def _expand_ranges(s: str) -> List[str]:    #  [1-5, 7, 10] -> [1, 2, 3, 4, 5, 7, 10]
    out = []
    for part in [p.strip() for p in s.split(",") if p.strip()]:
        m = re.match(r"(\d+)\s*[-–]\s*(\d+)$", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            step = 1 if b >= a else -1
            out.extend([str(x) for x in range(a, b + step, step)])
        else:
            out.append(re.sub(r"\D", "", part))
    return [x for x in out if x]

def extract_citation_markers(text: str) -> Tuple[List[str], List[str]]:
    enum = []
    for m in ENUM.finditer(text):
        enum += [f"[{n}]" for n in _expand_ranges(m.group(1))]
    named = [f"({m.group(1)}, {m.group(2)})" for m in NAME.finditer(text)]
    return enum, named

# ---------------- Data classes ----------------
@dataclass
class Line:
    page: int
    text: str
    x0: float; x1: float; y0: float; y1: float
    font_size: float
    indent: float
    col: int = 0

@dataclass
class ParagraphRecord:
    doc_id: str
    page: int
    section_path: Tuple[str, ...]
    paragraph: str
    summary: Optional[str]
    metadata: Dict

# ---------------- pdfminer helpers ----------------
def _iter_textlines(layout):
    for el in layout:
        if isinstance(el, LTTextContainer):
            for obj in el:
                if isinstance(obj, LTTextLine):
                    yield obj
        if hasattr(el, "__iter__"):
            for ch in el:
                if ch is not el and isinstance(ch, LTTextContainer):
                    for obj in ch:
                        if isinstance(obj, LTTextLine):
                            yield obj

def _line_features(ltline: LTTextLine):
    chars = [c for c in ltline if isinstance(c, LTChar)]
    text = ltline.get_text().strip()
    if not chars:
        return text, ltline.x0, ltline.x1, ltline.y0, ltline.y1, 0.0
    sizes = [c.size for c in chars]
    return text, ltline.x0, ltline.x1, ltline.y0, ltline.y1, (sum(sizes) / max(1, len(sizes)))

def _detect_columns(lines: List[Line], page_width: float) -> None:
    if not lines: return
    xs = sorted([ln.x0 for ln in lines])
    gaps = [(xs[i+1] - xs[i], i) for i in range(len(xs)-1)]
    if not gaps:
        for ln in lines: ln.col = 0
        return
    max_gap, idx = max(gaps, key=lambda t: t[0])
    if max_gap < COLUMN_SPLIT_MIN_GAP:
        for ln in lines: ln.col = 0
        return
    split_x = (xs[idx] + xs[idx+1]) / 2.0
    for ln in lines:
        ln.col = 0 if ln.x0 <= split_x else 1

def _is_header(text: str, font_size: float, med_size: float) -> bool:
    t = text.lower().strip(": ").strip()
    if not t: return False
    if SECTION_NUMBER_RE.match(text): return True
    if any(t.startswith(k) for k in HEAD_KEYWORDS): return True
    if font_size >= med_size * FONT_SIZE_HEAD_DELTA: return True
    return False

# ---------------- Optional LLM summarizer ----------------
def maybe_summarize(text: str) -> Optional[str]:
    if not USE_SUMMARY or ChatOpenAI is None or not os.getenv("OPENAI_API_KEY"):
        return None
    llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0)
    prompt = (
        "Summarize the following paragraph in 1–2 sentences for retrieval. "
        "No citations; keep it factual.\n\n" + text
    )
    return llm.invoke(prompt).content.strip()

# ---------------- Core extraction ----------------
def extract_paragraphs(pdf_path: str, doc_id: Optional[str] = None) -> List[ParagraphRecord]:
    doc_id = doc_id or Path(pdf_path).name
    out: List[ParagraphRecord] = []
    sections: List[str] = []
    laparams = LAParams()

    for page_idx, layout in enumerate(extract_pages(pdf_path, laparams=laparams), start=1):
        page_width = getattr(layout, "width", 612.0)
        lines: List[Line] = []

        for ltline in _iter_textlines(layout):
            text, x0, x1, y0, y1, fsz = _line_features(ltline)
            if not text: continue
            lines.append(Line(page=page_idx, text=text, x0=x0, x1=x1, y0=y0, y1=y1, font_size=fsz, indent=x0))

        # sort visual order: top→bottom, then left→right
        lines.sort(key=lambda ln: (-ln.y0, ln.x0))
        if not lines: continue

        med_size = median([ln.font_size for ln in lines if ln.font_size > 0] or [10.0])
        avg_line_h = median([(ln.y1 - ln.y0) for ln in lines]) or 12.0
        _detect_columns(lines, page_width)

        curr: List[Line] = []
        curr_col = lines[0].col
        last_y = None; last_indent = None

        def flush():
            nonlocal curr
            if not curr: return
            text = " ".join([l.text for l in curr]).strip()
            if text:
                enum, named = extract_citation_markers(text)
                meta = {
                    "is_reference_section": any("reference" in s.lower() for s in sections),
                    "ref_markers_enum": enum,
                    "ref_markers_named": named,
                    "ref_marker_count": len(enum) + len(named),
                    "col": curr[0].col,
                    "font_size_med": med_size,
                    "lines_in_para": len(curr),
                }
                out.append(ParagraphRecord(
                    doc_id=doc_id,
                    page=curr[0].page,
                    section_path=tuple(sections),
                    paragraph=text,
                    summary=maybe_summarize(text),
                    metadata=meta
                ))
            curr = []

        for ln in lines:
            # new section/subsection?
            if _is_header(ln.text, ln.font_size, med_size):
                flush()
                header = ln.text.strip().rstrip(".:")
                if SECTION_NUMBER_RE.match(header):
                    depth = header.split()[0].count(".") + 1
                    sections[:] = sections[:depth-1]
                    sections.append(header)
                else:
                    sections[:] = [header]
                last_y = None; last_indent = None
                curr_col = ln.col
                continue

            # paragraph boundary?
            new_para = False
            if last_y is not None:
                vgap = (last_y - ln.y1)
                if vgap > avg_line_h * LINE_GAP_FACTOR:
                    new_para = True
            if last_indent is not None and abs(ln.indent - last_indent) > INDENT_DELTA:
                new_para = True
            if ln.col != curr_col:
                new_para = True
                curr_col = ln.col

            if new_para:
                flush()
            curr.append(ln)
            last_y = ln.y0
            last_indent = ln.indent

        flush()  # page-end

    return out

# ---------------- CLI ----------------
def main():
    ap = argparse.ArgumentParser(description="Extract section-aware paragraph records (with citations) from PDFs.")
    ap.add_argument("pdfs", nargs="+", help="Input PDF paths")
    ap.add_argument("--out", default="paragraphs.jsonl", help="Output JSONL file")
    ap.add_argument("--summarize", action="store_true", help="Add 1–2 sentence summaries via OpenAI")
    args = ap.parse_args()

    global USE_SUMMARY
    USE_SUMMARY = bool(args.summarize)

    total = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for pdf in args.pdfs:
            recs = extract_paragraphs(pdf, doc_id=Path(pdf).name)
            for r in recs:
                f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
            print(f"{Path(pdf).name}: {len(recs)} paragraphs")
            total += len(recs)
    print(f"Wrote {total} paragraphs → {args.out}")

if __name__ == "__main__":
    main()
## output format ##
"""  
  {
  "doc_id": "paper1.pdf",
  "page": 3,
  "section_path": ["2 Methods", "2.2 Model"],
  "paragraph": "Direct S2ST reduces latency [1,2,5] ...",
  "summary": "Direct S2ST lowers latency but may underperform cascaded.",
  "metadata": {
    "is_reference_section": false,
    "ref_markers_enum": ["[1]", "[2]", "[5]"],
    "ref_markers_named": ["(Jia et al., 2021)"],
    "ref_marker_count": 4,
    "col": 1,
    "font_size_med": 9.7,
    "lines_in_para": 3
  }
} 
"""