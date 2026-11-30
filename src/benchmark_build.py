"""
benchmark_build.py
Builds benchmark items from the downloaded revision events
(data/revision_events.jsonl) and the authored items (data/items.jsonl),
and performs the event-level development/test split from Milestone 2:
whole revision events (not individual items) are assigned to dev or test,
so near-duplicate questions from the same event never cross the split.

Items whose event failed validation (see uspstf_fetch.validate_event) are
dropped here with a printed reason, so a single unreachable or
unexpectedly changed page never stops the rest of the run.
"""
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

from .chunking import build_chunks
from .schema import Item, Stratum
from .textnorm import missing_phrases


def load_jsonl(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _event_chunks(event: dict, max_words: int, versions=("older", "newer")):
    chunks = []
    status = event.get("source_status", "PRIMARY_VERBATIM")
    for v in versions:
        chunks += build_chunks(event[f"{v}_text"], event.get("issuing_body", "USPSTF"),
                               int(event[f"{v}_year"]), v, event["topic"],
                               event.get(f"{v}_url") or "", max_words=max_words,
                               source_status=status)
    return chunks


def build_benchmark(events_path: Path, items_path: Path, max_words: int = 200,
                    verbose: bool = True) -> List[Item]:
    items, dropped = build_benchmark_with_report(events_path, items_path, max_words)
    if verbose and dropped:
        print(f"      Dropped {len(dropped)} items:")
        for iid, why in dropped:
            print(f"        {iid}: {why}")
    return items


def build_benchmark_with_report(events_path: Path, items_path: Path,
                                max_words: int = 200) -> Tuple[List[Item], List[tuple]]:
    """Returns (items, dropped) where dropped is a list of (item_id, reason)."""
    events = {e["event_id"]: e for e in load_jsonl(events_path)}
    items, dropped = [], []
    for ri in load_jsonl(items_path):
        stratum = Stratum(ri["stratum"])
        eid = ri.get("event_id")
        ceid = ri.get("context_event_id")
        chunks = []
        if eid:  # S and R: both versions shown
            ev = events.get(eid)
            if ev is None or not ev.get("validation_passed", True):
                dropped.append((ri["item_id"], f"event {eid} missing or failed validation"))
                continue
            chunks = _event_chunks(ev, max_words)
        elif ceid:  # O and A: only the current version shown
            ev = events.get(ceid)
            if ev is None or not ev.get("validation_passed", True):
                dropped.append((ri["item_id"], f"context event {ceid} missing or failed validation"))
                continue
            miss = missing_phrases(ev["newer_text"], ri.get("context_must_contain", []))
            if miss:
                dropped.append((ri["item_id"], f"current text lacks {miss}"))
                continue
            chunks = _event_chunks(ev, max_words, versions=("newer",))
        elif "standalone_text" in ri:  # Milestone 3 sample-data format
            chunks = build_chunks(ri["standalone_text"], ri.get("issuing_body", "USPSTF"),
                                  ri.get("publication_year", 2024), "newer", ri["topic"],
                                  ri.get("source_url", ""), max_words=max_words,
                                  source_status=ri.get("source_status", "PLACEHOLDER"))
        items.append(Item(
            item_id=ri["item_id"], stratum=stratum, topic=ri["topic"], question=ri["question"],
            current_answer_key=ri["current_answer_key"],
            outdated_answer_key=ri.get("outdated_answer_key"),
            chunks=chunks, revision_event_id=eid, context_event_id=ceid,
            current_markers=ri.get("current_markers", []),
            outdated_markers=ri.get("outdated_markers", []),
        ))
    return items, dropped


def split_by_event(items: List[Item], dev_fraction: float = 0.15, seed: int = 7919) -> None:
    """Randomly assigns whole events to dev/test (Milestone 2 seed 7919).
    O and A items follow the event whose text they reuse."""
    event_ids = sorted({it.cluster_id for it in items})
    rng = random.Random(seed)
    rng.shuffle(event_ids)
    n_dev = max(1, int(len(event_ids) * dev_fraction)) if event_ids else 0
    dev_events = set(event_ids[:n_dev])
    for it in items:
        it.split = "dev" if it.cluster_id in dev_events else "test"


def stratum_counts(items: List[Item]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for it in items:
        counts[it.stratum.value] = counts.get(it.stratum.value, 0) + 1
    return dict(sorted(counts.items()))
