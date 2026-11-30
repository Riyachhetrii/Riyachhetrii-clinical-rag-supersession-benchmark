import json
from pathlib import Path

from src.benchmark_build import build_benchmark, split_by_event
from src.runner import plan_tasks, run_generation

ROOT = Path(__file__).resolve().parent.parent
EVENTS = ROOT / "tests" / "fixtures" / "synthetic_events.jsonl"
ITEMS = ROOT / "data" / "items.jsonl"
MODELS = ["qwen2.5:7b-instruct", "mistral:7b-instruct"]


def _items(words=200):
    items = build_benchmark(EVENTS, ITEMS, max_words=words, verbose=False)
    split_by_event(items)
    return items


def test_grid_size_matches_design():
    items = _items()
    tasks = plan_tasks(items, [], MODELS, ["primary"])
    s_r = sum(it.stratum.value in "SR" for it in items)
    o_a = len(items) - s_r
    assert len(tasks) == len(MODELS) * (s_r * (12 + 2) + o_a * (6 + 1))


def test_models_are_the_outer_loop():
    tasks = plan_tasks(_items(), [], MODELS, ["primary"])
    switches = sum(a["model"] != b["model"] for a, b in zip(tasks, tasks[1:]))
    assert switches == len(MODELS) - 1


def test_run_is_resumable_and_reuses_identical_calls(tmp_path):
    items = _items()[:6]
    log = tmp_path / "gen.jsonl"
    n1 = run_generation(items, MODELS, log, mode="mock", runs=["primary", "chunk120"],
                        items_chunk120=_items(120)[:6], workers=2)
    rows = [json.loads(l) for l in open(log)]
    assert n1 == sum(not r["reused"] for r in rows)
    # Placeholder texts are short, so 120-word chunks give identical prompts -> reused.
    assert all(r["reused"] for r in rows if r["run"] == "chunk120")
    n2 = run_generation(items, MODELS, log, mode="mock", runs=["primary", "chunk120"],
                        items_chunk120=_items(120)[:6], workers=2)
    assert n2 == 0 and len(open(log).readlines()) == len(rows)
