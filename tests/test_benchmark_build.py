import json
from pathlib import Path

from src.benchmark_build import build_benchmark_with_report, split_by_event, stratum_counts

ROOT = Path(__file__).resolve().parent.parent
EVENTS = ROOT / "tests" / "fixtures" / "synthetic_events.jsonl"
ITEMS = ROOT / "data" / "items.jsonl"


def _items():
    items, dropped = build_benchmark_with_report(EVENTS, ITEMS)
    return items, dropped


def test_all_authored_items_build_on_valid_events():
    items, dropped = _items()
    assert not dropped
    assert stratum_counts(items) == {"A": 15, "O": 15, "R": 30, "S": 28}


def test_s_and_r_items_show_both_versions_and_oa_show_current_only():
    items, _ = _items()
    for it in items:
        versions = {c.version for c in it.chunks}
        if it.stratum.value in ("S", "R"):
            assert versions == {"older", "newer"}
        else:
            assert versions == {"newer"}


def test_failed_event_items_are_dropped(tmp_path):
    rows = [json.loads(l) for l in open(EVENTS)]
    rows[0]["validation_passed"] = False
    bad = tmp_path / "events.jsonl"
    bad.write_text("\n".join(json.dumps(r) for r in rows))
    items, dropped = build_benchmark_with_report(bad, ITEMS)
    assert dropped and all(rows[0]["event_id"] in why for _, why in dropped)
    assert all(it.cluster_id != rows[0]["event_id"] for it in items)


def test_split_keeps_each_event_on_one_side():
    items, _ = _items()
    split_by_event(items)
    sides = {}
    for it in items:
        sides.setdefault(it.cluster_id, set()).add(it.split)
    assert all(len(s) == 1 for s in sides.values())
    assert {"dev", "test"} <= {it.split for it in items}


def test_every_item_has_markers_where_needed():
    items, _ = _items()
    for it in items:
        if it.stratum.value in ("S", "R", "A"):
            assert it.current_markers, it.item_id
        if it.stratum.value == "S":
            assert it.outdated_markers, it.item_id
