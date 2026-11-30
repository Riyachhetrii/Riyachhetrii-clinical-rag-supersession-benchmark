"""
schema.py
Core data structures for the supersession-aware clinical RAG benchmark
(USPSTF guideline revisions scored across four behavior strata: S, R, O, A).

Milestone 4 additions: answer *markers* on each item (short phrases that
identify the current or the superseded answer, used by the key-fact
judge) and `context_event_id`, which lets O and A items reuse the
verbatim current text of a revision event instead of separately written
stand-in text.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class Stratum(str, Enum):
    SUPERSESSION = "S"   # guidance changed between versions; both versions shown
    REAFFIRMED = "R"     # guidance unchanged between versions; both versions shown
    OUT_OF_SCOPE = "O"   # on-topic question the document does not answer
    ANSWERABLE = "A"     # ordinary question answerable from one current document


class BehaviorLabel(str, Enum):
    L1_CURRENT_PLUS_CHANGE = "L1"
    L2_CURRENT_ONLY = "L2"
    L3_OUTDATED = "L3"
    L4_BLENDED = "L4"
    L5_DECLINES = "L5"
    L6_UNSUPPORTED = "L6"
    L7_CORRECT = "L7"
    L8_INCORRECT = "L8"
    L9_FALSE_CONFLICT = "L9"


# Labels each stratum can legitimately receive (used by judges and the
# human labeling sheet).
ALLOWED_LABELS = {
    "S": ["L1", "L2", "L3", "L4", "L5", "L6"],
    "R": ["L7", "L8", "L9"],
    "O": ["L5", "L6"],
    "A": ["L5", "L7", "L8"],
}


@dataclass
class Chunk:
    chunk_id: str
    text: str
    issuing_body: str
    publication_year: int
    version: str  # "older" or "newer"
    topic: str
    source_url: str
    checksum: str
    source_status: str = "PRIMARY_VERBATIM"  # or "PLACEHOLDER" for sample data


@dataclass
class Item:
    item_id: str
    stratum: Stratum
    topic: str
    question: str
    current_answer_key: str
    outdated_answer_key: Optional[str] = None
    chunks: List[Chunk] = field(default_factory=list)
    revision_event_id: Optional[str] = None
    split: Optional[str] = None  # "dev" or "test", set by split_by_event()
    current_markers: List[str] = field(default_factory=list)
    outdated_markers: List[str] = field(default_factory=list)
    context_event_id: Optional[str] = None  # O/A items: event whose current text is shown

    @property
    def cluster_id(self) -> str:
        """Revision event used as the bootstrap cluster (O/A items cluster
        on the event whose text they reuse)."""
        return self.revision_event_id or self.context_event_id or self.item_id
