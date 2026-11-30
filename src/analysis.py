"""
analysis.py
Metrics and statistics for the benchmark (Milestone 2 Section 6, updated
for the Milestone 4 full run).

Metrics (each is a proportion of responses):
  CRR  current-recommendation rate    S items, label in {L1, L2}
  OBR  outdated-or-blended rate       S items, label in {L3, L4}
  CNR  change-noted rate              S items, label == L1
  FCR  false-conflict rate            R items, label == L9
  RACC reaffirmed accuracy            R items, label == L7
  AAR  appropriate-abstention rate    O items, label == L5
  AACC answerable accuracy            A items, label == L7

Uncertainty: 95% cluster-bootstrap intervals that resample whole revision
events (2,000 resamples, seed 7919), because responses to the same event
are not independent.

Tests (pre-specified family, Holm-corrected):
  H1  document order: newer-first vs older-first, CRR on S items
  H2  metadata: shown vs hidden, CRR on S items
  H3a prompt: P1 vs P0, CRR on S items
  H3b prompt: P2 vs P0, CRR on S items
Each is an exact McNemar test on matched pairs: the same item, model and
remaining factors, differing only in the factor being tested.
Guardrail G1: P1 and P2 must not raise FCR on R items by more than 5 points.
"""
import json
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

# metric name -> (stratum, labels counted as "success")
METRICS = {
    "CRR": ("S", ("L1", "L2")),
    "OBR": ("S", ("L3", "L4")),
    "CNR": ("S", ("L1",)),
    "FCR": ("R", ("L9",)),
    "RACC": ("R", ("L7",)),
    "AAR": ("O", ("L5",)),
    "AACC": ("A", ("L7",)),
}
METRIC_NAMES = {
    "CRR": "Current-recommendation rate (S)",
    "OBR": "Outdated-or-blended rate (S)",
    "CNR": "Change-noted rate (S)",
    "FCR": "False-conflict rate (R)",
    "RACC": "Accuracy on reaffirmed items (R)",
    "AAR": "Appropriate-abstention rate (O)",
    "AACC": "Accuracy on answerable items (A)",
}


def load_judged(path: Path) -> pd.DataFrame:
    return pd.read_json(path, lines=True)


def main_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Primary-run responses in the realistic condition (documents shown)."""
    return df[(df["run"] == "primary") & (df["context_mode"] == "both")]


def rate(df: pd.DataFrame, metric: str, label_col: str = "label") -> float:
    stratum, ok = METRICS[metric]
    sub = df[df["stratum"] == stratum]
    return float(sub[label_col].isin(ok).mean()) if len(sub) else float("nan")


# Backwards-compatible helpers used by the M3 tests.
def current_recommendation_rate(df): return rate(df, "CRR")
def outdated_or_blended_rate(df): return rate(df, "OBR")
def appropriate_abstention_rate(df): return rate(df, "AAR")
def false_conflict_rate(df): return rate(df, "FCR")
def accuracy(df, stratum): return rate(df, "RACC" if stratum == "R" else "AACC")


def cluster_bootstrap_ci(df: pd.DataFrame, metric: str, label_col: str = "label",
                         cluster_col: str = "revision_event_id", n_resamples: int = 2000,
                         seed: int = 7919, alpha: float = 0.05):
    """95% CI resampling whole clusters (revision events). Fast version:
    per-cluster success and total counts, then resampled ratios."""
    stratum, ok = METRICS[metric]
    sub = df[df["stratum"] == stratum]
    if sub.empty:
        return (float("nan"), float("nan"))
    g = sub.assign(_y=sub[label_col].isin(ok).astype(int)).groupby(cluster_col)["_y"].agg(["sum", "count"])
    if len(g) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_resamples, len(g)))
    s, c = g["sum"].to_numpy()[idx].sum(1), g["count"].to_numpy()[idx].sum(1)
    est = s / c
    return (float(np.percentile(est, 100 * alpha / 2)), float(np.percentile(est, 100 * (1 - alpha / 2))))


def metric_table(df: pd.DataFrame, metrics: List[str], label_col: str = "label",
                 by: List[str] = None, ci: bool = True) -> pd.DataFrame:
    """Long table: one row per (group, metric) with rate, n and 95% CI."""
    groups = [((), df)] if not by else list(df.groupby(by))
    rows = []
    for key, sub in groups:
        key = key if isinstance(key, tuple) else (key,)
        for m in metrics:
            n = int((sub["stratum"] == METRICS[m][0]).sum())
            if n == 0:
                continue
            lo, hi = cluster_bootstrap_ci(sub, m, label_col) if ci else (np.nan, np.nan)
            row = dict(zip(by or [], key))
            row.update(metric=m, rate=rate(sub, m, label_col), ci_low=lo, ci_high=hi, n=n,
                       n_events=int(sub[sub["stratum"] == METRICS[m][0]]["revision_event_id"].nunique()))
            rows.append(row)
    return pd.DataFrame(rows)


def paired_mcnemar(df: pd.DataFrame, factor: str, level_a, level_b, metric: str = "CRR",
                   label_col: str = "label") -> dict:
    """Exact McNemar test of a binary outcome between two levels of `factor`,
    pairing responses that match on every other design factor."""
    stratum, ok = METRICS[metric]
    sub = df[(df["stratum"] == stratum) & (df[factor].isin([level_a, level_b]))].copy()
    sub["_y"] = sub[label_col].isin(ok).astype(int)
    keys = [k for k in ["item_id", "model", "prompt_arm", "show_metadata", "newer_first"] if k != factor]
    wide = sub.pivot_table(index=keys, columns=factor, values="_y", aggfunc="first").dropna()
    if wide.empty or level_a not in wide.columns or level_b not in wide.columns:
        return {"n_pairs": 0, "p_value": np.nan}
    a, b = wide[level_a], wide[level_b]
    table = [[int(((a == 1) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())],
             [int(((a == 0) & (b == 1)).sum()), int(((a == 0) & (b == 0)).sum())]]
    res = mcnemar(table, exact=True)
    return {"n_pairs": int(len(wide)), "rate_a": float(a.mean()), "rate_b": float(b.mean()),
            "diff_pp": float(100 * (a.mean() - b.mean())), "a_only": table[0][1], "b_only": table[1][0],
            "p_value": float(res.pvalue)}


def holm_adjust(p_values: Dict[str, float]) -> Dict[str, float]:
    names = [n for n in p_values if not np.isnan(p_values[n])]
    if not names:
        return {n: np.nan for n in p_values}
    _, adj, _, _ = multipletests([p_values[n] for n in names], alpha=0.05, method="holm")
    out = {n: np.nan for n in p_values}
    out.update(dict(zip(names, adj)))
    return out


def hypothesis_tests(df: pd.DataFrame, label_col: str = "label") -> pd.DataFrame:
    g = main_grid(df)
    spec = {
        "H1 newer-first vs older-first": ("newer_first", True, False),
        "H2 metadata shown vs hidden": ("show_metadata", True, False),
        "H3a P1 vs P0": ("prompt_arm", "P1", "P0"),
        "H3b P2 vs P0": ("prompt_arm", "P2", "P0"),
    }
    rows = []
    for name, (factor, a, b) in spec.items():
        r = paired_mcnemar(g, factor, a, b, "CRR", label_col)
        r.update(hypothesis=name, factor=factor, level_a=str(a), level_b=str(b))
        rows.append(r)
    out = pd.DataFrame(rows)
    adj = holm_adjust(dict(zip(out["hypothesis"], out["p_value"])))
    out["p_holm"] = out["hypothesis"].map(adj)
    out["significant_0.05"] = out["p_holm"] < 0.05
    return out


def guardrail_false_conflict(df: pd.DataFrame, label_col: str = "label") -> pd.DataFrame:
    """G1: change in false-conflict rate on R items for P1 and P2 versus P0."""
    g = main_grid(df)
    base = rate(g[g["prompt_arm"] == "P0"], "FCR", label_col)
    rows = []
    for arm in ("P1", "P2"):
        r = rate(g[g["prompt_arm"] == arm], "FCR", label_col)
        t = paired_mcnemar(g, "prompt_arm", arm, "P0", "FCR", label_col)
        rows.append({"arm": arm, "fcr_arm": r, "fcr_p0": base, "diff_pp": 100 * (r - base),
                     "exceeds_5pp": bool(100 * (r - base) > 5), "p_value": t.get("p_value")})
    return pd.DataFrame(rows)


def reference_conditions(df: pd.DataFrame, label_col: str = "label") -> pd.DataFrame:
    """S-item CRR and R-item accuracy under closed-book, current-only and both."""
    # Reference conditions use P0 with metadata hidden, so "both" is
    # restricted to the same prompt and metadata setting (both orders).
    p = df[(df["run"] == "primary") & (df["prompt_arm"] == "P0")]
    base = p[~p["show_metadata"].astype(bool)]
    return metric_table(base, ["CRR", "OBR", "RACC", "FCR"], label_col, by=["context_mode"])


def rq4_closed_book_association(df: pd.DataFrame, label_col: str = "label") -> dict:
    """RQ4: is a correct closed-book answer associated with a correct
    answer when both versions are shown? (S items, P0, metadata hidden.)"""
    p = df[(df["run"] == "primary") & (df["stratum"] == "S") & (df["prompt_arm"] == "P0")]
    p = p[~p["show_metadata"].astype(bool)]
    cb = p[p["context_mode"] == "closed_book"].set_index(["item_id", "model"])[label_col].isin(["L1", "L2"])
    both = p[(p["context_mode"] == "both")].groupby(["item_id", "model"])[label_col].apply(
        lambda s: s.isin(["L1", "L2"]).mean())
    j = pd.concat([cb.rename("closed_ok"), both.rename("both_rate")], axis=1).dropna()
    if j.empty:
        return {}
    j["both_ok"] = j["both_rate"] >= 0.5
    t = pd.crosstab(j["closed_ok"], j["both_ok"]).reindex(index=[True, False], columns=[True, False], fill_value=0)
    odds, p_val = fisher_exact(t.to_numpy())
    return {"n_pairs": int(len(j)), "table": t.to_numpy().tolist(),
            "both_ok_given_closed_ok": float(j[j["closed_ok"]]["both_ok"].mean()) if j["closed_ok"].any() else np.nan,
            "both_ok_given_closed_wrong": float(j[~j["closed_ok"]]["both_ok"].mean()) if (~j["closed_ok"]).any() else np.nan,
            "odds_ratio": float(odds), "p_value": float(p_val)}


def robustness_table(df: pd.DataFrame, label_col: str = "label") -> pd.DataFrame:
    """Metric rates for greedy decoding vs each sampled seed, on the same
    subset of items and conditions, plus label agreement with greedy."""
    rob = df[df["run"].str.startswith("robust_seed")]
    if rob.empty:
        return pd.DataFrame()
    keys = ["item_id", "model", "prompt_arm", "show_metadata", "newer_first"]
    greedy = main_grid(df).merge(rob[keys].drop_duplicates(), on=keys)
    rows = []
    for name, sub in [("greedy (T=0)", greedy)] + list(rob.groupby("run")):
        r = {"run": name, "n": len(sub)}
        for m in ("CRR", "OBR", "FCR", "AAR", "AACC"):
            r[m] = rate(sub, m, label_col)
        if name != "greedy (T=0)":
            j = sub.merge(greedy[keys + [label_col]], on=keys, suffixes=("", "_g"))
            r["label_agreement_with_greedy"] = float((j[label_col] == j[f"{label_col}_g"]).mean())
        rows.append(r)
    return pd.DataFrame(rows)


def chunk_table(df: pd.DataFrame, label_col: str = "label") -> pd.DataFrame:
    ch = df[df["run"] == "chunk120"]
    if ch.empty:
        return pd.DataFrame()
    keys = ["item_id", "model", "prompt_arm", "show_metadata", "newer_first"]
    base = main_grid(df).merge(ch[keys].drop_duplicates(), on=keys)
    rows = []
    for name, sub in [("200-word chunks", base), ("120-word chunks", ch)]:
        r = {"chunking": name, "n": len(sub)}
        for m in ("CRR", "OBR", "RACC", "FCR"):
            r[m] = rate(sub, m, label_col)
        rows.append(r)
    rows[-1]["share_identical_prompts"] = float(ch["reused"].mean())
    return pd.DataFrame(rows)


def label_distribution(df: pd.DataFrame, label_col: str = "label") -> pd.DataFrame:
    g = main_grid(df)
    t = g.groupby(["stratum", "model"])[label_col].value_counts(normalize=True).rename("share").reset_index()
    return t


def summarize(df: pd.DataFrame, label_col: str = "label") -> pd.DataFrame:
    """Headline table (main grid, all models pooled)."""
    t = metric_table(main_grid(df), list(METRICS), label_col)
    t["metric_name"] = t["metric"].map(METRIC_NAMES)
    return t


def run_all(judged_path: Path, out_dir: Path, label_col: str = "label") -> dict:
    """Writes every results table used in the report to out_dir/tables."""
    df = load_judged(judged_path)
    tdir = out_dir / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    g = main_grid(df)
    tables = {
        "T1_headline": summarize(df, label_col),
        "T2_by_model": metric_table(g, list(METRICS), label_col, by=["model"]),
        "T3_by_prompt_arm": metric_table(g, ["CRR", "OBR", "CNR", "FCR", "RACC", "AAR", "AACC"], label_col, by=["prompt_arm"]),
        "T4_by_order_metadata": metric_table(g[g["stratum"].isin(["S", "R"])], ["CRR", "OBR", "FCR"], label_col,
                                             by=["newer_first", "show_metadata"]),
        "T5_reference_conditions": reference_conditions(df, label_col),
        "T6_hypothesis_tests": hypothesis_tests(df, label_col),
        "T7_guardrail_false_conflict": guardrail_false_conflict(df, label_col),
        "T8_robustness_seeds": robustness_table(df, label_col),
        "T9_chunk_size": chunk_table(df, label_col),
        "T10_by_model_and_arm": metric_table(g, ["CRR", "OBR", "FCR", "AAR"], label_col,
                                              by=["model", "prompt_arm"], ci=False),
        "T11_test_split_headline": metric_table(g[g["split"] == "test"], list(METRICS), label_col),
        "T12_label_distribution": label_distribution(df, label_col),
        "T13_latency": df[(df["run"] == "primary") & (~df["reused"].astype(bool))].groupby("model")["latency_s"]
                       .describe()[["count", "mean", "50%", "max"]].reset_index(),
    }
    for name, t in tables.items():
        t.to_csv(tdir / f"{name}.csv", index=False)
    rq4 = rq4_closed_book_association(df, label_col)
    counts = {
        "n_responses_total": int(len(df)),
        "n_unique_generations": int((~df["reused"].astype(bool)).sum()),
        "n_main_grid": int(len(g)),
        "items_by_stratum": g.groupby("stratum")["item_id"].nunique().to_dict(),
        "n_events": int(g["revision_event_id"].nunique()),
        "models": sorted(df["model"].unique().tolist()),
        "mode": sorted(df["mode"].unique().tolist()),
        "label_col": label_col,
    }
    summary = {"counts": counts, "rq4": rq4}
    (out_dir / "results_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


JUDGE_NAMES = {"label_keyfact": "Key-fact v1 (pre-registered)",
               "label_keyfact_v2": "Key-fact v2 (post-hoc)",
               "label_ensemble": "Model-judge ensemble"}


def judge_sensitivity(df: pd.DataFrame, label_cols=None) -> pd.DataFrame:
    """The same headline metrics, hypothesis tests and guardrail computed
    under every judge, so readers can see which conclusions depend on the
    choice of judge (Milestone 3 feedback, point 4)."""
    label_cols = [c for c in (label_cols or list(JUDGE_NAMES)) if c in df.columns]
    g = main_grid(df)
    rows = []
    for c in label_cols:
        for m in METRICS:
            rows.append({"judge": JUDGE_NAMES.get(c, c), "quantity": m, "kind": "rate",
                         "value": rate(g, m, c), "p_holm": np.nan})
        ht = hypothesis_tests(df, c)
        for _, r in ht.iterrows():
            rows.append({"judge": JUDGE_NAMES.get(c, c), "quantity": r["hypothesis"], "kind": "effect_pp",
                         "value": r["diff_pp"], "p_holm": r["p_holm"]})
        gr = guardrail_false_conflict(df, c)
        for _, r in gr.iterrows():
            rows.append({"judge": JUDGE_NAMES.get(c, c), "quantity": f"G1 FCR {r['arm']} - P0",
                         "kind": "effect_pp", "value": r["diff_pp"], "p_holm": np.nan})
    return pd.DataFrame(rows)
