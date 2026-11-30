"""
chunking.py
Splits recommendation text into fixed-size, checksummed chunks, exactly as
Milestone 2, Part A Section 3 ("Data Preparation & Preprocessing") describes.
Text is only whitespace-normalized, never paraphrased, to respect the
USPSTF / CDC reuse terms (adapted or excerpted material must stay verbatim).
"""
import hashlib
import re
from typing import List

from .schema import Chunk


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def checksum(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def chunk_text(text: str, max_words: int = 200) -> List[str]:
    """Cuts normalized text into chunks of at most `max_words` words,
    splitting on sentence boundaries so a chunk never cuts a sentence in
    half when that can be avoided."""
    text = normalize_whitespace(text)
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, current, current_len = [], [], 0
    for sent in sentences:
        words = sent.split()
        n = len(words)
        if n > max_words:
            # A single sentence longer than the limit is hard-split on word
            # boundaries, since it cannot be reduced by grouping sentences.
            if current:
                chunks.append(" ".join(current))
                current, current_len = [], 0
            for i in range(0, n, max_words):
                chunks.append(" ".join(words[i:i + max_words]))
            continue
        if current_len + n > max_words and current:
            chunks.append(" ".join(current))
            current, current_len = [], 0
        current.append(sent)
        current_len += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(raw_text: str, issuing_body: str, publication_year: int,
                  version: str, topic: str, source_url: str,
                  max_words: int = 200, source_status: str = "VERIFIED") -> List[Chunk]:
    pieces = chunk_text(raw_text, max_words=max_words)
    out = []
    for i, piece in enumerate(pieces):
        out.append(Chunk(
            chunk_id=f"{topic}-{version}-{i:03d}",
            text=piece,
            issuing_body=issuing_body,
            publication_year=publication_year,
            version=version,
            topic=topic,
            source_url=source_url,
            checksum=checksum(piece),
            source_status=source_status,
        ))
    return out
