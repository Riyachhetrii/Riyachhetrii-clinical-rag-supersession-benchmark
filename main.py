"""
main.py
Command-line entry point for the supersession-aware clinical RAG benchmark
(DTSC 5525 final project, Riya Chhetri).

Stages (run `python main.py <stage> --help` for options):
  fetch        download USPSTF pages, extract verbatim text, validate   [needs internet]
  build        build items from data/ and print stratum counts
  generate     run the generation grid (resumable)                       [real mode needs Ollama]
  judge        label responses with the key-fact judge and model judges  [real mode needs Ollama]
  label-sheet  write the blind human-labeling sheet
  agreement    Cohen's kappa of every judge vs. the filled human sheet
  analyze      write all results tables
  figures      write all results figures
  reproduce    agreement + analyze + figures in one step, from an existing run (no GPU)
  all          build -> generate -> judge -> analyze -> figures

Quick demo with no GPU and no Ollama (after data/revision_events.jsonl exists):
  python main.py all --mode mock --out-dir runs/demo
Full experiment (see README and notebooks/run_on_colab.ipynb):
  python main.py fetch
  python main.py all --mode real --out-dir runs/full --workers 4
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

from src.benchmark_build import build_benchmark, split_by_event, stratum_counts

ROOT = Path(__file__).resolve().parent
# Every fixed experimental setting comes from configs/config.yaml.
CONFIG = yaml.safe_load(open(ROOT / "configs" / "config.yaml", encoding="utf-8"))
DEFAULT_MODELS = CONFIG["models"]["generators_and_judges"]


def load_items(args, max_words=None, verbose=True):
    events = Path(args.events)
    if not events.exists():
        sys.exit(f"{events} not found. Run `python main.py fetch` first (needs internet), "
                 f"or pass --events to another revision-events file.")
    if max_words is None:
        max_words = CONFIG["chunking"]["max_words"]
    items = build_benchmark(events, Path(args.items), max_words=max_words, verbose=verbose)
    split_by_event(items, dev_fraction=CONFIG["split"]["dev_fraction"], seed=CONFIG["split"]["seed"])
    if getattr(args, "limit_items", None):
        # Demo only: the first N items of each stratum, so a real run finishes in minutes.
        keep, seen = [], {}
        for it in items:
            seen[it.stratum.value] = seen.get(it.stratum.value, 0) + 1
            if seen[it.stratum.value] <= args.limit_items:
                keep.append(it)
        items = keep
    return items


def cmd_fetch(args):
    from src.uspstf_fetch import fetch_all
    print("[fetch] Downloading USPSTF recommendation pages...")
    events = fetch_all(Path(args.spec), Path(args.events), ROOT / "data" / "raw_html",
                       ROOT / "data" / "manual_overrides.jsonl")
    rep = ROOT / "data" / "validation_report.csv"
    with open(rep, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["event_id", "passed", "older_url", "newer_url", "older_words", "newer_words",
                    "newer_title", "problems"])
        for e in events:
            w.writerow([e["event_id"], e["validation_passed"], e.get("older_url"), e.get("newer_url"),
                        len(e.get("older_text", "").split()), len(e.get("newer_text", "").split()),
                        e.get("newer_title", ""), "; ".join(e["validation_problems"])])
    ok = sum(e["validation_passed"] for e in events)
    print(f"[fetch] {ok}/{len(events)} events passed validation. Report: {rep}")


def cmd_build(args):
    items = load_items(args)
    print(f"{len(items)} items. Strata: {stratum_counts(items)}. "
          f"Events: {len({it.cluster_id for it in items})}. "
          f"Splits: { {s: sum(it.split == s for it in items) for s in ('dev', 'test')} }")
    return items


def cmd_generate(args):
    from src.runner import run_generation
    items = load_items(args)
    ch = CONFIG["chunking"]["sensitivity_check_words"]
    items120 = load_items(args, max_words=ch, verbose=False) if "chunk120" in args.runs else []
    out = Path(args.out_dir)
    print(f"[generate] {len(items)} items {stratum_counts(items)}, runs={args.runs}, mode={args.mode}")
    n = run_generation(items, args.models, out / "generations.jsonl", mode=args.mode, host=args.host,
                       runs=args.runs, items_chunk120=items120, workers=args.workers,
                       max_tokens=CONFIG["decoding"]["primary"]["max_tokens"],
                       robust=CONFIG["decoding"]["robustness"])
    print(f"[generate] {n} new model calls. Log: {out / 'generations.jsonl'}")


def cmd_judge(args):
    from src.judging import run_judging
    items = load_items(args, verbose=False)
    out = Path(args.out_dir)
    path = run_judging(out / "generations.jsonl", {it.item_id: it for it in items}, out,
                       judge_models=args.judges or args.models, mode=args.mode, host=args.host,
                       workers=args.workers, use_model_judges=not args.no_model_judges,
                       primary_judge=args.primary_judge)
    print(f"[judge] Judged log: {path} (primary label = {args.primary_judge})")


def cmd_label_sheet(args):
    from src.human_labels import labeling_guide, make_label_sheet
    items = load_items(args, verbose=False)
    out = Path(args.out_dir)
    sheet = make_label_sheet(out / "judged.jsonl", {it.item_id: it for it in items},
                             out / "human_labels_TODO.csv")
    (out / "LABELING_GUIDE.md").write_text(labeling_guide())
    print(f"[label-sheet] {len(sheet)} rows -> {out / 'human_labels_TODO.csv'} (guide: LABELING_GUIDE.md)")


def cmd_agreement(args):
    from src.human_labels import agreement
    out = Path(args.out_dir)
    sheet = Path(args.sheet) if args.sheet else out / "human_labels_DONE.csv"
    t = agreement(sheet, out / "judged.jsonl")
    t.to_csv(out / "judge_agreement.csv", index=False)
    print(t.to_string(index=False))
    overall = t[t["stratum"] == "ALL"].set_index("judge")["kappa"]
    passing = overall[overall >= 0.70]
    print(f"\n[agreement] judges passing kappa >= 0.70: {list(passing.index) or 'none'}")


def cmd_analyze(args):
    from src.analysis import run_all
    out = Path(args.out_dir)
    summary = run_all(out / "judged.jsonl", out, label_col=f"label_{args.primary_judge}")
    print(json.dumps(summary["counts"], indent=2))
    import pandas as pd
    print(pd.read_csv(out / "tables" / "T1_headline.csv").round(3).to_string(index=False))
    print(f"[analyze] Tables in {out / 'tables'}")


def cmd_figures(args):
    from src.figures import make_all
    out = Path(args.out_dir)
    names = make_all(out / "judged.jsonl", out, label_col=f"label_{args.primary_judge}",
                     agree_csv=out / "judge_agreement.csv")
    print(f"[figures] {names} in {out / 'figures'}")


def cmd_reproduce(args):
    """One command that rebuilds every table and figure in the report from
    an existing run folder (no GPU or Ollama needed): the post-hoc key-fact
    v2 labels, judge agreement, the primary tables and figures, and the same
    tables under the two alternative judges (judge sensitivity analysis)."""
    import subprocess
    from src.analysis import judge_sensitivity, load_judged, run_all
    out = Path(args.out_dir)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "rejudge_keyfact_v2.py"), str(out)], check=True)
    if (out / "human_labels_DONE.csv").exists():
        cmd_agreement(args)
    cmd_analyze(args)
    for lab in ("keyfact_v2", "ensemble"):
        run_all(out / "judged.jsonl", out / f"sensitivity_{lab}", label_col=f"label_{lab}")
    sens = judge_sensitivity(load_judged(out / "judged.jsonl"))
    sens.to_csv(out / "tables" / "T14_judge_sensitivity.csv", index=False)
    cmd_figures(args)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_pipeline_figure.py"),
                    str(out / "figures" / "fig1_pipeline.png")], check=True)
    print(f"[reproduce] All tables and figures rebuilt in {out}")


def cmd_all(args):
    cmd_build(args)
    cmd_generate(args)
    cmd_judge(args)
    cmd_analyze(args)
    cmd_figures(args)


def main():
    ap = argparse.ArgumentParser(description="Supersession-aware clinical RAG benchmark")
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p):
        p.add_argument("--events", default=str(ROOT / "data" / "revision_events.jsonl"))
        p.add_argument("--items", default=str(ROOT / "data" / "items.jsonl"))
        p.add_argument("--out-dir", default=str(ROOT / "runs" / "demo"))
        p.add_argument("--mode", choices=["mock", "real"], default="mock")
        p.add_argument("--host", default="http://localhost:11434")
        p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
        p.add_argument("--judges", nargs="+", default=None, help="judge pool (default: --models)")
        p.add_argument("--workers", type=int, default=1, help="parallel requests to Ollama")
        p.add_argument("--runs", nargs="+", default=["primary", "robustness", "chunk120"],
                       choices=["primary", "robustness", "chunk120"])
        p.add_argument("--no-model-judges", action="store_true")
        p.add_argument("--primary-judge", default="keyfact",
                       help="keyfact | ensemble | judge_qwen | judge_mistral | judge_olmo")
        p.add_argument("--sheet", default=None, help="filled human-label CSV (agreement stage)")
        p.add_argument("--limit-items", type=int, default=None,
                       help="demo only: keep the first N items per stratum")
        return p

    p = sub.add_parser("fetch")
    p.add_argument("--spec", default=str(ROOT / "data" / "events_spec.jsonl"))
    p.add_argument("--events", default=str(ROOT / "data" / "revision_events.jsonl"))
    p.set_defaults(fn=cmd_fetch)
    for name, fn in [("build", cmd_build), ("generate", cmd_generate), ("judge", cmd_judge),
                     ("label-sheet", cmd_label_sheet), ("agreement", cmd_agreement),
                     ("analyze", cmd_analyze), ("figures", cmd_figures), ("reproduce", cmd_reproduce),
                     ("all", cmd_all)]:
        common(sub.add_parser(name)).set_defaults(fn=fn)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
