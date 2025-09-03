from __future__ import annotations
import json, re
from typing import Dict, List, Tuple, Optional, Iterable, Any
from collections import defaultdict
from langchain.schema import Document

# --------- Regexes for citations and reference entries ---------
ENUM_MARKER = re.compile(r"\[(\d+)\]")  # [12]
NAMED_MARKER = re.compile(r"\(([A-Z][A-Za-z\-\s.&]+?),\s*(\d{4}[a-z]?)\)")  # (Lee, 2019a)

# Reference-entry starters like: [7] Author..., or sometimes "7." Author...
ENUM_ENTRY_START = re.compile(r"^\s*\[?(\d+)\]?[)\.]?\s+(.*)$")

def _norm_author_year(author: str, year: str) -> str:
    return f"{author.strip()}, {year.strip()}".replace("  ", " ")

# --------- Build indices from JSONL (or from Documents) ---------
def load_jsonl_as_docs(path: str) -> List[Document]:
    """Utility: turn your JSONL (extractor output) into LangChain Documents."""
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            meta = {
                "doc_id": r["doc_id"],
                "page": r["page"],
                "section_path": r.get("section_path", []),
                "is_reference_section": r["metadata"].get("is_reference_section", False),
                "ref_markers_enum": r["metadata"].get("ref_markers_enum", []),
                "ref_markers_named": r["metadata"].get("ref_markers_named", []),
            }
            docs.append(Document(page_content=r["paragraph"], metadata=meta))
    return docs

def _group_reference_entries(ref_paras: List[str]) -> List[str]:
    """
    Group consecutive reference-section paragraphs into full entries.
    Start a new entry when a line begins with an enum number like [n] or 'n.' or 'n)'.
    Otherwise, treat as continuation of the previous entry (hanging indent).
    """
    entries: List[str] = []
    cur: List[str] = []
    for line in ref_paras:
        text = line.strip()
        start = ENUM_ENTRY_START.match(text)
        if start and (not cur or cur and ENUM_ENTRY_START.match(cur[0].strip())):
            # New numbered start; if we had an existing entry, flush it
            if cur:
                entries.append(" ".join(cur).strip())
                cur = []
            cur.append(text)
        elif start and cur and not ENUM_ENTRY_START.match(cur[0].strip()):
            # Defensive: if first cur line wasn't numbered, flush; start new
            entries.append(" ".join(cur).strip())
            cur = [text]
        else:
            # Continuation line
            if not cur:
                # Sometimes entries don't start with [n]; start anyway
                cur = [text]
            else:
                cur.append(text)
    if cur:
        entries.append(" ".join(cur).strip())
    return entries

def build_reference_index(docs: Iterable[Document]) -> Dict[str, Dict[str, str]]:
    """
    Build per-doc_id indices mapping:
      - '[n]' -> full entry text
      - '(Author, 2021)' -> full entry text
    Return structure: { doc_id: { marker: entry_text, ... }, ... }
    """
    refs_by_doc: Dict[str, List[str]] = defaultdict(list)

    # collect all reference-paragraphs per doc_id
    for d in docs:
        if d.metadata.get("is_reference_section"):
            refs_by_doc[d.metadata["doc_id"]].append(d.page_content)

    # build indices
    index: Dict[str, Dict[str, str]] = defaultdict(dict)
    for doc_id, paras in refs_by_doc.items():
        entries = _group_reference_entries(paras)

        for entry in entries:
            # 1) enumerated like: [7] ...
            m = ENUM_ENTRY_START.match(entry)
            if m:
                num = m.group(1)
                index[doc_id][f"[{num}]"] = entry

            # 2) also index any (Author, Year) pairs visible inside entry text
            for nm in NAMED_MARKER.finditer(entry):
                a, y = nm.group(1), nm.group(2)
                index[doc_id][f"({_norm_author_year(a, y)})"] = entry

    return index

# --------- Build bibliography from final answer ---------
def extract_markers_from_answer(answer: str) -> List[str]:
    markers = set()
    for m in ENUM_MARKER.finditer(answer):
        markers.add(f"[{m.group(1)}]")
    for m in NAMED_MARKER.finditer(answer):
        markers.add(f"({_norm_author_year(m.group(1), m.group(2))})")
    # preserve a stable order: numeric first ascending, then named alpha
    nums = sorted([x for x in markers if x.startswith("[")], key=lambda z: int(z.strip("[]")))
    named = sorted([x for x in markers if x.startswith("(")])
    return nums + named

def build_bibliography(
    answer: str,
    ref_index: Dict[str, Dict[str, str]],
    scope_doc_ids: Optional[List[str]] = None
) -> List[str]:
    """
    Given the final answer and a reference index, return a deduped list of entries.
    We search in 'scope_doc_ids' first (documents actually used in context),
    then fall back to any doc if not found.
    """
    markers = extract_markers_from_answer(answer)
    entries: List[str] = []
    seen_entries = set()

    # helper to try lookup in a doc_id map
    def lookup(marker: str, doc_id: str) -> Optional[str]:
        return ref_index.get(doc_id, {}).get(marker)

    for marker in markers:
        entry_text: Optional[str] = None
        # 1) prefer references from the docs actually cited in context
        if scope_doc_ids:
            for did in scope_doc_ids:
                entry_text = lookup(marker, did)
                if entry_text:
                    break
        # 2) global fallback (any doc that has this marker)
        if not entry_text:
            for did, m in ref_index.items():
                if marker in m:
                    entry_text = m[marker]
                    break

        if entry_text and entry_text not in seen_entries:
            seen_entries.add(entry_text)
            entries.append(entry_text)

    return entries

def append_references(answer: str, refs: List[str], title: str = "References") -> str:
    if not refs:
        return answer
    lines = [answer.strip(), "", f"{title}", "-" * len(title)]
    for i, r in enumerate(refs, 1):
        lines.append(f"{i}. {r}")
    return "\n".join(lines)