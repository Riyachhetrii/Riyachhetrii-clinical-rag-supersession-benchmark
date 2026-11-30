"""
make_synthetic_events.py
Writes a PLACEHOLDER revision-events file so the pipeline can be tested
and demonstrated offline before the real USPSTF text has been downloaded.
The placeholder "documents" are assembled from the authored answer keys
and validation phrases. They are NOT guideline text and must never be
used for reported results (every chunk is tagged source_status=PLACEHOLDER).

    python scripts/make_synthetic_events.py data/events_spec.jsonl data/items.jsonl tests/fixtures/synthetic_events.jsonl
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def main(spec_path, items_path, out_path):
    spec = [json.loads(l) for l in open(spec_path) if l.strip()]
    items = [json.loads(l) for l in open(items_path) if l.strip()]
    cur, old = defaultdict(list), defaultdict(list)
    for it in items:
        e = it.get("event_id") or it.get("context_event_id")
        cur[e].append(it["current_answer_key"] if it["stratum"] != "O" else "")
        cur[e] += it.get("context_must_contain", [])
        if it["stratum"] == "S":
            old[e].append(it["outdated_answer_key"])
        elif it["stratum"] == "R":
            old[e].append(it["current_answer_key"])
    out = []
    for s in spec:
        e = s["event_id"]
        newer = " ".join(["PLACEHOLDER newer text."] + s["newer_must_contain"] + cur[e])
        older = " ".join(["PLACEHOLDER older text."] + s["older_must_contain"] + old[e])
        out.append({"event_id": e, "topic": e, "issuing_body": "USPSTF", "content_changed": s["content_changed"],
                    "older_year": s["older_year"], "newer_year": s["expected_newer_year"],
                    "older_url": "", "newer_url": s["current_url"], "older_text": older, "newer_text": newer,
                    "source_status": "PLACEHOLDER", "validation_passed": True, "validation_problems": []})
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    print(f"wrote {len(out)} placeholder events to {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
