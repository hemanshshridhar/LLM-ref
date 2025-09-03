# context_retriever_llm_rank.py
from __future__ import annotations
import json, re, math
from typing import List, Dict, Any, Tuple
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma

# ---------- Load JSONL ----------
def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows

def to_docs(rows: List[Dict[str, Any]]) -> Tuple[List[Document], Dict[str, Document]]:
    """Return summary_docs and an id->original_doc map."""
    summary_docs = []
    originals = {}
    for i, r in enumerate(rows):
        pid = f"{r['doc_id']}::{r['page']}::{i}"
        para = r["paragraph"]
        summ = r.get("summary") or r["paragraph"]  # fallback to paragraph if no summary
        md = {
            "pid": pid,
            "doc_id": r["doc_id"],
            "page": r["page"],
            "section_path": r.get("section_path", []),
            "is_reference_section": r["metadata"].get("is_reference_section", False),
            "ref_markers_enum": r["metadata"].get("ref_markers_enum", []),
            "ref_markers_named": r["metadata"].get("ref_markers_named", []),
        }
        # one doc for summary index
        summary_docs.append(Document(page_content=summ, metadata=md))
        # keep original paragraph separately
        originals[pid] = Document(page_content=para, metadata=md)
    return summary_docs, originals

# ---------- Build summary index ----------
def build_summary_index(summary_docs: List[Document], persist_dir="chroma_summ"):
    emb = OpenAIEmbeddings(model="text-embedding-3-small")
    vs = Chroma.from_documents(
        summary_docs, emb,
        collection_name="summaries",
        persist_directory=persist_dir
    )
    vs.persist()
    return vs

# ---------- LLM scoring ----------
RATING_RE = re.compile(r"(?P<score>\b\d{1,3}\b)")

def score_one(llm: ChatOpenAI, query: str, summary: str) -> float:
    prompt = (
        "Rate how useful the SUMMARY is to answer the QUERY.\n"
        "Return only an integer from 0 to 100.\n\n"
        f"QUERY:\n{query}\n\nSUMMARY:\n{summary}\n\nScore:"
    )
    txt = llm.invoke(prompt).content.strip()
    m = RATING_RE.search(txt)
    if not m:
        return 0.0
    s = int(m.group("score"))
    s = max(0, min(100, s))
    return float(s)

def rerank_with_llm(query: str, candidates: List[Document], max_to_score=60) -> List[Tuple[Document, float]]:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    pairs = []
    for d in candidates[:max_to_score]:
        s = score_one(llm, query, d.page_content)
        pairs.append((d, s))
    # sort high → low
    pairs.sort(key=lambda t: t[1], reverse=True)
    return pairs

# ---------- Main retrieval ----------
def retrieve_context(
    vs_summ: Chroma,
    originals: Dict[str, Document],
    query: str,
    pool_k: int = 60,              # how many to consider from embeddings
    max_to_score: int = 60,        # cap LLM scoring
    keep_k: int = 12,              # final number to return
    score_threshold: float = 70.0, # 0-100 from LLM
    exclude_refs: bool = True,
) -> List[Document]:
    # 1) fast pool via embeddings over summaries
    pairs = vs_summ.similarity_search_with_relevance_scores(query, k=pool_k)
    candidates = [doc for doc, _ in pairs]

    # optional filter: drop Reference-section summaries
    if exclude_refs:
        candidates = [d for d in candidates if not d.metadata.get("is_reference_section")]

    # 2) LLM scoring
    ranked = rerank_with_llm(query, candidates, max_to_score=max_to_score)

    # 3) threshold + swap to originals
    kept = []
    seen = set()
    for d, s in ranked:
        if s < score_threshold:
            continue
        pid = d.metadata["pid"]
        if pid in seen:
            continue
        seen.add(pid)
        kept.append(originals[pid])
        if len(kept) >= keep_k:
            break

    return kept

# ---------- Example ----------
if __name__ == "__main__":
    rows = load_jsonl("paragraphs.jsonl")
    summary_docs, originals = to_docs(rows)
    vs_summ = build_summary_index(summary_docs)

    query = "Explain latency vs quality tradeoffs of direct S2ST vs cascaded systems."
    context_docs = retrieve_context(
        vs_summ, originals, query,
        pool_k=60, max_to_score=60, keep_k=12, score_threshold=72.0, exclude_refs=True
    )

    print(f"Kept {len(context_docs)} paragraphs:")
    for i, d in enumerate(context_docs, 1):
        md = d.metadata
        sp = " > ".join(md.get("section_path", []))
        print(f"{i:02d}. {md['doc_id']} p{md['page']} • {sp} • markers={md.get('ref_markers_enum')[:3]}")