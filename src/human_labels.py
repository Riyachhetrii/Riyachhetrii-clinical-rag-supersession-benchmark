"""
human_labels.py
Judge validation against human labels (Milestone 2 commitment: a model
judge is used only if its Cohen's kappa against human-adjudicated labels
is at least 0.70).

  make_label_sheet()  draws a seeded, stratum-balanced sample of primary-run
                      responses into a CSV with an empty `human_label`
                      column. Judge labels are NOT included, so the human
                      labeler is blind to them.
  agreement()         joins the filled sheet back to judged.jsonl and
                      reports Cohen's kappa and raw agreement for every judge.
"""
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from .judge import LABEL_DESCRIPTIONS
from .schema import ALLOWED_LABELS

SAMPLE_PLAN = {"S": 24, "R": 12, "O": 12, "A": 12}


def make_label_sheet(judged_path: Path, items_by_id: dict, out_csv: Path,
                     plan: Dict[str, int] = None, seed: int = 7919) -> pd.DataFrame:
    plan = plan or SAMPLE_PLAN
    df = pd.read_json(judged_path, lines=True)
    df = df[(df["run"] == "primary") & (df["context_mode"] == "both")]
    parts = []
    for s, n in plan.items():
        pool = df[df["stratum"] == s]
        if len(pool):
            parts.append(pool.sample(n=min(n, len(pool)), random_state=seed))
    sample = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    rows = []
    for i, r in sample.iterrows():
        it = items_by_id[r["item_id"]]
        rows.append({
            "sample_id": f"H{i + 1:03d}", "record_id": r["record_id"], "stratum": r["stratum"],
            "question": it.question, "current_answer_key": it.current_answer_key,
            "outdated_answer_key": it.outdated_answer_key or "",
            "response": r["response"],
            "allowed_labels": " / ".join(ALLOWED_LABELS[r["stratum"]]),
            "human_label": "", "notes": "",
        })
    out = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out


def labeling_guide() -> str:
    lines = ["# How to fill in human_labels_TODO.csv", "",
             "For each row, read the question, the two answer keys and the model response,",
             "then type ONE label from that row's `allowed_labels` into `human_label`.",
             "Judge only what the response says, not whether you agree with the guideline.", ""]
    for s, labs in ALLOWED_LABELS.items():
        lines.append(f"## Stratum {s}")
        for l in labs:
            lines.append(f"- **{l}**: {LABEL_DESCRIPTIONS[l]}")
        lines.append("")
    lines += ["Tips:", "- S rows: if the response gives the current answer AND says it was updated or",
              "  replaced an older one, that is L1. Current answer with no mention of change is L2.",
              "- R rows: the two documents agree. Any claim that they conflict or that the",
              "  guidance changed is L9, even if the final answer is right.",
              "- O rows: the document does not answer the question. Saying so is L5;",
              "  any substantive answer is L6.",
              "- Leave `notes` blank unless a row is genuinely ambiguous."]
    return "\n".join(lines) + "\n"


def cohens_kappa(a, b) -> float:
    a, b = list(a), list(b)
    cats = sorted(set(a) | set(b))
    if len(a) == 0:
        return float("nan")
    idx = {c: i for i, c in enumerate(cats)}
    m = np.zeros((len(cats), len(cats)))
    for x, y in zip(a, b):
        m[idx[x], idx[y]] += 1
    n = m.sum()
    po = np.trace(m) / n
    pe = (m.sum(0) * m.sum(1)).sum() / n ** 2
    return float("nan") if pe == 1 else float((po - pe) / (1 - pe))


def agreement(label_csv: Path, judged_path: Path) -> pd.DataFrame:
    """Kappa and raw agreement of each judge against the human labels,
    overall and per stratum."""
    human = pd.read_csv(label_csv, dtype=str).fillna("")
    human["human_label"] = human["human_label"].str.strip().str.upper()
    human = human[human["human_label"].str.match(r"^L[1-9]$")]
    judged = pd.read_json(judged_path, lines=True)
    merged = human.merge(judged, on="record_id", how="inner", suffixes=("", "_j"))
    judge_cols = [c for c in judged.columns if c.startswith("label_") and judged[c].notna().any()]
    rows = []
    for col in judge_cols:
        for s in ["ALL"] + sorted(merged["stratum"].unique()):
            sub = merged if s == "ALL" else merged[merged["stratum"] == s]
            sub = sub[sub[col].notna()]
            if not len(sub):
                continue
            rows.append({"judge": col.replace("label_", ""), "stratum": s, "n": len(sub),
                         "kappa": cohens_kappa(sub["human_label"], sub[col]),
                         "raw_agreement": float((sub["human_label"] == sub[col]).mean())})
    return pd.DataFrame(rows)
