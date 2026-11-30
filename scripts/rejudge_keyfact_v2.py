"""
rejudge_keyfact_v2.py
Adds the post-hoc key-fact judge v2 label (column label_keyfact_v2) to an
existing judged.jsonl, without any model calls. Used for the sensitivity
analysis in the report (see judge.key_fact_judge_v2).

    python scripts/rejudge_keyfact_v2.py runs/full
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.benchmark_build import build_benchmark  # noqa: E402
from src.judge import key_fact_judge_v2  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main(run_dir: str):
    run = Path(run_dir)
    items = {it.item_id: it for it in build_benchmark(ROOT / "data" / "revision_events.jsonl",
                                                     ROOT / "data" / "items.jsonl", verbose=False)}
    rows = [json.loads(l) for l in open(run / "judged.jsonl", encoding="utf-8") if l.strip()]
    for r in rows:
        it = items[r["item_id"]]
        r["label_keyfact_v2"] = key_fact_judge_v2(r["response"], r["stratum"],
                                                  it.current_markers, it.outdated_markers)
    with open(run / "judged.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"label_keyfact_v2 added to {len(rows)} rows in {run / 'judged.jsonl'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/full")
