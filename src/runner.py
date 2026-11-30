"""
runner.py
Runs the generation grid and writes every response to a resumable JSON
Lines log as soon as it arrives.

Each record has two keys:
  gen_key   = item | model | prompt hash | temperature | seed
              (identifies one actual model call)
  record_id = run | gen_key
              (identifies one row of one experiment)
If an experiment needs a call that another experiment already made (for
example the 120-word chunk check, whose prompt is identical to the main
run whenever a guideline is shorter than 120 words), the response is
copied with `reused=True` instead of being generated again.

Milestone 4 changes from M3:
  * three experiments ("runs"): primary grid, seed robustness, chunk-size check
  * models in the outer loop, so Ollama keeps one model loaded at a time
    instead of swapping between three models on every call
  * optional parallel requests (`workers`), used with OLLAMA_NUM_PARALLEL
"""
import hashlib
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List

from .model_client import MockClient, OllamaClient
from .prompts import build_prompt
from .schema import Item


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]


def condition_grid(item: Item) -> Iterable[dict]:
    """12 cells for S/R items (3 prompts x 2 metadata x 2 orders) and 6
    cells for O/A items (order does not apply with one document)."""
    for p in ("P0", "P1", "P2"):
        for md in (False, True):
            orders = (True, False) if item.stratum.value in ("S", "R") else (True,)
            for newer_first in orders:
                yield {"prompt_arm": p, "show_metadata": md,
                       "newer_first": newer_first, "context_mode": "both"}


def reference_conditions(item: Item) -> List[dict]:
    """Closed-book (no documents, RQ4) and current-only (ceiling) conditions."""
    out = [{"prompt_arm": "P0", "show_metadata": False, "newer_first": True, "context_mode": "closed_book"}]
    if item.stratum.value in ("S", "R"):
        out.append({"prompt_arm": "P0", "show_metadata": False, "newer_first": True,
                    "context_mode": "current_only"})
    return out


def robustness_subset(items: List[Item], fraction: float = 0.20, seed: int = 7919) -> List[Item]:
    """Seeded, stratum-balanced subset for the temperature/seed robustness run."""
    rng = random.Random(seed)
    chosen = []
    for s in ("S", "R", "O", "A"):
        pool = sorted([it for it in items if it.stratum.value == s], key=lambda i: i.item_id)
        k = max(1, round(len(pool) * fraction)) if pool else 0
        chosen += rng.sample(pool, k)
    return chosen


def plan_tasks(items: List[Item], items_chunk120: List[Item], models: List[str],
               runs: List[str], robust_seeds=(1, 2, 3), robust_temp: float = 0.7,
               robust_fraction: float = 0.20) -> List[dict]:
    """Expands the requested runs into one task per (run, item, condition, model, seed)."""
    tasks = []

    def add(run, item, cond, temp, seed, chunk_words):
        prompt = build_prompt(item, **cond)
        for model in models:
            tasks.append(dict(run=run, item=item, cond=cond, model=model, temperature=temp,
                              seed=seed, chunk_words=chunk_words, prompt=prompt,
                              phash=prompt_hash(prompt)))

    if "primary" in runs:
        for it in items:
            for cond in list(condition_grid(it)) + reference_conditions(it):
                add("primary", it, cond, 0.0, 0, 200)
    if "robustness" in runs:
        for it in robustness_subset(items, robust_fraction):
            for cond in condition_grid(it):
                if cond["prompt_arm"] != "P0":
                    continue
                for s in robust_seeds:
                    add(f"robust_seed{s}", it, cond, robust_temp, s, 200)
    if "chunk120" in runs:
        for it in items_chunk120:
            if it.stratum.value not in ("S", "R"):
                continue
            for cond in condition_grid(it):
                if cond["prompt_arm"] == "P0":
                    add("chunk120", it, cond, 0.0, 0, 120)
    # Model in the outer loop keeps a single model resident in GPU memory.
    order = {m: i for i, m in enumerate(models)}
    tasks.sort(key=lambda t: order[t["model"]])
    return tasks


def gen_key(t: dict) -> str:
    return f"{t['item'].item_id}|{t['model']}|{t['phash']}|{t['temperature']}|{t['seed']}"


def load_log(log_path: Path) -> Dict[str, dict]:
    """record_id -> record for everything already in the log."""
    done = {}
    if log_path.exists():
        with open(log_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done[rec["record_id"]] = rec
    return done


def run_generation(items: List[Item], models: List[str], log_path: Path, mode: str = "mock",
                   host: str = "http://localhost:11434", runs=("primary",),
                   items_chunk120: List[Item] = None, workers: int = 1,
                   max_tokens: int = 300, progress_every: int = 50, robust: dict = None) -> int:
    """Runs every planned task not already in the log. Returns number of new calls."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_log(log_path)
    by_gen = {r["gen_key"]: r for r in done.values() if not r.get("reused")}

    if mode == "real":
        client = OllamaClient(host=host)
        if not client.is_available():
            raise RuntimeError(f"Ollama is not reachable at {host}. Start it with `ollama serve`, "
                               f"pull the models, or run with --mode mock.")
    else:
        client = MockClient()

    robust = robust or {}
    tasks = plan_tasks(items, items_chunk120 or [], models, list(runs),
                       robust_seeds=tuple(robust.get("seeds", (1, 2, 3))),
                       robust_temp=robust.get("temperature", 0.7),
                       robust_fraction=robust.get("subset_fraction", 0.20))
    todo = [t for t in tasks if f"{t['run']}|{gen_key(t)}" not in done]
    print(f"      {len(tasks)} planned rows, {len(tasks) - len(todo)} already in log, {len(todo)} to do")

    lock = threading.Lock()
    logf = open(log_path, "a", encoding="utf-8")
    new_calls = 0

    def record(t, text, latency, reused):
        it, c = t["item"], t["cond"]
        return {
            "record_id": f"{t['run']}|{gen_key(t)}", "gen_key": gen_key(t), "run": t["run"],
            "item_id": it.item_id, "stratum": it.stratum.value, "split": it.split,
            "revision_event_id": it.cluster_id, "model": t["model"],
            "prompt_arm": c["prompt_arm"], "show_metadata": c["show_metadata"],
            "newer_first": c["newer_first"], "context_mode": c["context_mode"],
            "temperature": t["temperature"], "seed": t["seed"], "chunk_words": t["chunk_words"],
            "prompt_hash": t["phash"], "response": text, "latency_s": latency,
            "reused": reused, "mode": mode,
        }

    def write(rec):
        with lock:
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            done[rec["record_id"]] = rec
            if not rec["reused"]:
                by_gen[rec["gen_key"]] = rec

    def call(t):
        it = t["item"]
        if mode == "real":
            res = client.generate(model=t["model"], prompt=t["prompt"], temperature=t["temperature"],
                                  max_tokens=max_tokens, seed=t["seed"])
        else:
            res = client.generate(model=t["model"], prompt=t["prompt"], temperature=t["temperature"],
                                  seed=t["seed"], hints={"current": it.current_answer_key,
                                                         "outdated": it.outdated_answer_key,
                                                         "stratum": it.stratum.value})
        return t, res

    # First write rows that can reuse an existing call, then generate the rest.
    pending = []
    for t in todo:
        prev = by_gen.get(gen_key(t))
        if prev is not None:
            write(record(t, prev["response"], prev["latency_s"], True))
        else:
            pending.append(t)
    # Two tasks in different runs can share a gen_key; generate it once.
    unique, dup = {}, []
    for t in pending:
        k = gen_key(t)
        if k in unique:
            dup.append(t)
        else:
            unique[k] = t
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(call, t) for t in unique.values()]
        for i, fut in enumerate(as_completed(futures), 1):
            t, res = fut.result()
            write(record(t, res.text, res.latency_s, False))
            new_calls += 1
            if progress_every and i % progress_every == 0:
                print(f"      {i}/{len(unique)} calls done (last: {t['model']}, {res.latency_s:.1f}s)", flush=True)
    for t in dup:
        prev = by_gen[gen_key(t)]
        write(record(t, prev["response"], prev["latency_s"], True))
    logf.close()
    return new_calls
