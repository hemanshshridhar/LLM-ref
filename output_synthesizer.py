from __future__ import annotations
from typing import List, Tuple
from dataclasses import dataclass
import re
import tiktoken

from langchain_openai import ChatOpenAI
from langchain.schema import Document

# -------------------- Config --------------------
MODEL = "gpt-4o-mini"
# conservative budgets to leave headroom for system/instructions
TOKENS_PER_BATCH = 1800
TOKENS_FOR_PROMPT_OVERHEAD = 400
TOKENS_FOR_MERGE_OVERHEAD = 600

# -------------------- Paper-style prompts --------------------
# Figure 4 (initial synthesis)
INITIAL_SYNTH_PROMPT = """You are a researcher writing a research paper.
Paragraph: {paragraph}
Query: {query}
Instructions: Summarize and synthesize the provided paragraph to create a cohesive paragraph that addresses the query.
Ensure the synthesis uses the vocabulary and writing style of the original paragraph.
"""

# Figure 5 (iterative integration)
ITERATIVE_INTEGRATE_PROMPT = """You are a researcher writing a research paper.
Existing Synthesis: {response}
New Paragraph: {paragraph}
Query: {query}
Instructions: Integrate the information from the new paragraph into the existing synthesis to create a cohesive and informative paragraph that addresses the query.
"""

# -------------------- Token utils --------------------
def count_tokens(text: str, model: str = MODEL) -> int:
    enc = tiktoken.encoding_for_model(model)
    return len(enc.encode(text or ""))

def fit_docs_to_budget(docs: List[Document], per_batch_budget: int) -> List[List[Document]]:
    """Greedy pack documents into batches under token budget (approx)."""
    batches, cur, cur_tokens = [], [], 0
    for d in docs:
        block = format_block(d)
        t = count_tokens(block)
        if cur and cur_tokens + t > per_batch_budget:
            batches.append(cur)
            cur, cur_tokens = [], 0
        cur.append(d)
        cur_tokens += t
    if cur:
        batches.append(cur)
    return batches

# -------------------- Formatting --------------------
def format_block(d: Document) -> str:
    md = d.metadata or {}
    spath = " > ".join(md.get("section_path", []))
    lead = f"{md.get('doc_id','?')} • p{md.get('page','?')}"
    if spath:
        lead += f" • {spath}"
    # keep raw paragraph; it includes inline citations
    return f"({lead})\n{d.page_content.strip()}"

def format_context_for_batch(docs: List[Document]) -> str:
    lines = []
    for i, d in enumerate(docs, 1):
        lines.append(f"[{i}]\n{format_block(d)}")
    return "\n\n".join(lines)

# -------------------- Core synthesis --------------------
@dataclass
class SynthesisResult:
    partials: List[str]
    final_answer: str

def _initial_synthesize_one(llm: ChatOpenAI, query: str, paragraph_text: str) -> str:
    prompt = INITIAL_SYNTH_PROMPT.format(paragraph=paragraph_text, query=query)
    return llm.invoke(prompt).content.strip()

def _integrate_one(llm: ChatOpenAI, query: str, existing: str, new_paragraph_text: str) -> str:
    prompt = ITERATIVE_INTEGRATE_PROMPT.format(response=existing, paragraph=new_paragraph_text, query=query)
    return llm.invoke(prompt).content.strip()

def iterative_synthesize(query: str, context_docs: List[Document]) -> SynthesisResult:
    """
    Uses paper-style prompts:
      - First batch: Figure 4 (initial synthesis) from the first paragraph in the batch,
        then iteratively integrate remaining paragraphs in that batch (Figure 5).
      - If multiple batches: merge batch-level drafts pairwise using Figure 5 prompt
        (treating each draft as 'Existing Synthesis' and the other as 'New Paragraph').
    """
    llm = ChatOpenAI(model=MODEL, temperature=0)

    # 1) Create batches sized to budget (budget applies to context text only)
    per_batch_budget = max(600, TOKENS_PER_BATCH - TOKENS_FOR_PROMPT_OVERHEAD)
    batches = fit_docs_to_budget(context_docs, per_batch_budget)

    # 2) Produce a draft per batch using paper's prompts
    partials: List[str] = []
    for batch in batches:
        # Format batch context as raw paragraphs (we will feed them one by one)
        # Start the batch draft from the FIRST paragraph (Fig.4)
        first_para = batch[0].page_content
        draft = _initial_synthesize_one(llm, query, first_para)

        # Then iteratively integrate the REMAINING paragraphs in the batch (Fig.5)
        for d in batch[1:]:
            draft = _integrate_one(llm, query, existing=draft, new_paragraph_text=d.page_content)

        partials.append(draft)

    # 3) If more than one batch, iteratively merge partials pairwise using Fig.5 prompt
    def merge_two(a: str, b: str) -> str:
        # Guard against prompt token overflow by truncating long sides if needed
        merged_prompt = ITERATIVE_INTEGRATE_PROMPT.format(response=a, paragraph=b, query=query)
        if count_tokens(merged_prompt) > (TOKENS_PER_BATCH + TOKENS_FOR_MERGE_OVERHEAD):
            def truncate_to_tokens(s: str, limit: int) -> str:
                enc = tiktoken.encoding_for_model(MODEL)
                ids = enc.encode(s)
                if len(ids) <= limit:
                    return s
                return enc.decode(ids[:limit])
            a = truncate_to_tokens(a, 1200)
            b = truncate_to_tokens(b, 1200)
        # Rebuild prompt after truncation
        return _integrate_one(llm, query, existing=a, new_paragraph_text=b)

    cur = partials[:]
    while len(cur) > 1:
        nxt = []
        for i in range(0, len(cur), 2):
            if i + 1 < len(cur):
                nxt.append(merge_two(cur[i], cur[i+1]))
            else:
                nxt.append(cur[i])
        cur = nxt

    final_answer = cur[0] if cur else ""
    # Optional normalization
    final_answer = re.sub(r"[ \t]+\n", "\n", final_answer).strip()
    return SynthesisResult(partials=partials, final_answer=final_answer)

# -------------------- Example usage --------------------
if __name__ == "__main__":
    # For a quick smoke test:
    from langchain.schema import Document
    query = "What are the tradeoffs between direct and cascaded S2ST?"
    context_docs = [
        Document(page_content="Direct S2ST reduces latency by avoiding intermediate text [2,5].", metadata={"doc_id":"a.pdf","page":3,"section_path":["2 Methods"]}),
        Document(page_content="However, cascaded pipelines often yield higher BLEU in low-resource settings [7].", metadata={"doc_id":"b.pdf","page":5,"section_path":["3 Results"]}),
        Document(page_content="User studies report improved perceived responsiveness with direct S2ST (Lee, 2019).", metadata={"doc_id":"c.pdf","page":7,"section_path":["4 Discussion"]}),
    ]

    res = iterative_synthesize(query, context_docs)
    print("\n--- Partials ---")
    for i, p in enumerate(res.partials, 1):
        print(f"[Partial {i}]\n{p}\n")
    print("\n--- Final ---")
    print(res.final_answer)