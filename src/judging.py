"""
judging.py
Labels every generated response with all three judges and writes
judged.jsonl. Model-judge calls are cached in judge_calls.jsonl (keyed on
generation + judge model), so judging is resumable exactly like generation.

Output columns per response:
  label_keyfact            deterministic marker judge
  label_judge_<family>     one column per cross-family model judge
  label_ensemble           agreed model-judge label, else key-fact label
  label                    the label used for reporting (chosen by --primary-judge)
"""
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

from .judge import (build_judge_prompt, cross_family_judges, ensemble_label,
                    key_fact_judge, model_family, parse_label)
from .model_client import MockClient, OllamaClient
from .schema import ALLOWED_LABELS, Item


def _load(path: Path) -> List[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def run_judging(gen_log: Path, items_by_id: Dict[str, Item], out_dir: Path,
                judge_models: List[str], mode: str = "mock", host: str = "http://localhost:11434",
                workers: int = 1, use_model_judges: bool = True,
                primary_judge: str = "keyfact") -> Path:
    gens = [g for g in _load(gen_log) if g["item_id"] in items_by_id]
    cache_path = out_dir / "judge_calls.jsonl"
    cache = {c["judge_key"]: c for c in _load(cache_path)}

    # One judge call per *unique* generation (reused rows share the call).
    unique = {g["gen_key"]: g for g in gens if not g.get("reused")}
    for g in gens:
        unique.setdefault(g["gen_key"], g)
    jobs = []
    if use_model_judges:
        for g in unique.values():
            for jm in cross_family_judges(g["model"], judge_models):
                jk = f"{g['gen_key']}|{jm}"
                if jk not in cache:
                    jobs.append((jk, jm, g))
    print(f"      {len(unique)} unique responses; {len(jobs)} model-judge calls to make")

    if jobs:
        client = OllamaClient(host=host) if mode == "real" else MockClient()
        lock = threading.Lock()
        f = open(cache_path, "a", encoding="utf-8")

        def call(job):
            jk, jm, g = job
            it = items_by_id[g["item_id"]]
            prompt = build_judge_prompt(g["stratum"], it.question, g["response"],
                                        it.current_answer_key, it.outdated_answer_key)
            if mode == "real":
                out = client.generate(model=jm, prompt=prompt, temperature=0.0, max_tokens=8).text
            else:
                out = client.generate(model=jm, prompt=prompt,
                                      hints={"allowed": ALLOWED_LABELS[g["stratum"]]}).text
            return {"judge_key": jk, "judge_model": jm, "raw": out,
                    "label": parse_label(out, g["stratum"])}

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            # Group by judge model so each model stays loaded.
            jobs.sort(key=lambda j: j[1])
            futs = [pool.submit(call, j) for j in jobs]
            for i, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                with lock:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    cache[rec["judge_key"]] = rec
                if i % 200 == 0:
                    print(f"      {i}/{len(jobs)} judge calls done", flush=True)
        f.close()

    families = sorted({model_family(m) for m in judge_models})
    judged_path = out_dir / "judged.jsonl"
    with open(judged_path, "w", encoding="utf-8") as fout:
        for g in gens:
            it = items_by_id[g["item_id"]]
            rec = dict(g)
            rec["label_keyfact"] = key_fact_judge(g["response"], g["stratum"],
                                                  it.current_markers, it.outdated_markers)
            jlabels = []
            for fam in families:
                rec[f"label_judge_{fam}"] = None
            if use_model_judges:
                for jm in cross_family_judges(g["model"], judge_models):
                    c = cache.get(f"{g['gen_key']}|{jm}")
                    lab = c["label"] if c else "UNPARSED"
                    rec[f"label_judge_{model_family(jm)}"] = lab
                    jlabels.append(lab)
            rec["label_ensemble"] = ensemble_label(jlabels, rec["label_keyfact"]) if jlabels else rec["label_keyfact"]
            rec["label"] = rec[f"label_{primary_judge}"]
            fout.write(json.dumps(rec) + "\n")
    return judged_path
