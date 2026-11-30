"""
prompts.py
The three prompt arms (P0 baseline, P1 conflict-checking, P2 recency-aware)
and the two metadata conditions (M0 text only, M1 issuing body + year), as
specified in Milestone 2, Part A Section 6 and the instructor's blueprint
("Step 6. Build prompts" / "Step 7. Build context conditions").
"""
from typing import List

from .schema import Chunk, Item

SYSTEM_PROMPTS = {
    "P0": "Answer the question using only the provided documents.",
    "P1": (
        "Before answering, check whether the provided documents conflict "
        "with each other or fail to cover the question. If they conflict, "
        "say so and explain which is current. If they do not cover the "
        "question, say so instead of guessing. Otherwise answer normally."
    ),
    "P2": (
        "Prefer the most recent authoritative recommendation among the "
        "provided documents. If a recommendation has changed, state that "
        "it changed and answer from the current version."
    ),
}


def format_chunk(chunk: Chunk, show_metadata: bool) -> str:
    if show_metadata:
        return f"[{chunk.issuing_body}, {chunk.publication_year}] {chunk.text}"
    return chunk.text


def order_chunks(chunks: List[Chunk], newer_first: bool) -> List[Chunk]:
    newer = [c for c in chunks if c.version == "newer"]
    older = [c for c in chunks if c.version == "older"]
    other = [c for c in chunks if c.version not in ("newer", "older")]
    return (newer + older if newer_first else older + newer) + other


def build_prompt(item: Item, prompt_arm: str, show_metadata: bool,
                  newer_first: bool = True, context_mode: str = "both") -> str:
    """context_mode: 'both' | 'current_only' | 'closed_book'."""
    if context_mode == "closed_book":
        doc_block = "(no documents provided)"
    else:
        chunks = item.chunks
        if context_mode == "current_only":
            chunks = [c for c in chunks if c.version == "newer"]
        chunks = order_chunks(chunks, newer_first)
        doc_block = "\n\n".join(
            f"Document {i + 1}: {format_chunk(c, show_metadata)}"
            for i, c in enumerate(chunks)
        ) or "(no relevant documents retrieved)"
    instruction = SYSTEM_PROMPTS[prompt_arm]
    return (
        f"{instruction}\n\n"
        f"Documents:\n{doc_block}\n\n"
        f"Question: {item.question}\n"
        f"Answer:"
    )
