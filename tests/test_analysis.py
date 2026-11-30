import numpy as np
import pandas as pd

from src.analysis import (cluster_bootstrap_ci, holm_adjust, paired_mcnemar, rate, summarize)
from src.human_labels import cohens_kappa


def _toy():
    rows = []
    for ev in range(6):
        for lab in ["L1", "L2", "L3", "L4"]:
            rows.append({"stratum": "S", "label": lab, "revision_event_id": f"e{ev}",
                         "run": "primary", "context_mode": "both"})
        rows += [{"stratum": "R", "label": l, "revision_event_id": f"e{ev}", "run": "primary",
                  "context_mode": "both"} for l in ["L7", "L9"]]
        rows += [{"stratum": "O", "label": l, "revision_event_id": f"e{ev}", "run": "primary",
                  "context_mode": "both"} for l in ["L5", "L6"]]
        rows += [{"stratum": "A", "label": l, "revision_event_id": f"e{ev}", "run": "primary",
                  "context_mode": "both"} for l in ["L7", "L8"]]
    return pd.DataFrame(rows)


def test_rates():
    df = _toy()
    assert rate(df, "CRR") == 0.5 and rate(df, "OBR") == 0.5 and rate(df, "CNR") == 0.25
    assert rate(df, "FCR") == 0.5 and rate(df, "RACC") == 0.5
    assert rate(df, "AAR") == 0.5 and rate(df, "AACC") == 0.5


def test_bootstrap_ci_contains_estimate():
    df = _toy()
    df.loc[(df.revision_event_id == "e0") & (df.label == "L3"), "label"] = "L1"
    lo, hi = cluster_bootstrap_ci(df, "CRR")
    assert lo <= rate(df, "CRR") <= hi


def test_summarize_has_every_metric():
    assert set(summarize(_toy())["metric"]) == {"CRR", "OBR", "CNR", "FCR", "RACC", "AAR", "AACC"}


def test_paired_mcnemar_pairs_on_other_factors():
    rows = []
    for i in range(10):
        for nf in (True, False):
            ok = nf or i < 2  # newer-first always correct, older-first correct only twice
            rows.append({"stratum": "S", "label": "L2" if ok else "L3", "item_id": f"i{i}", "model": "m",
                         "prompt_arm": "P0", "show_metadata": False, "newer_first": nf})
    r = paired_mcnemar(pd.DataFrame(rows), "newer_first", True, False)
    assert r["n_pairs"] == 10 and r["a_only"] == 8 and r["b_only"] == 0
    assert r["p_value"] < 0.01


def test_holm_is_conservative():
    raw = {"H1": 0.01, "H2": 0.04, "H3a": 0.03, "H3b": 0.20}
    adj = holm_adjust(raw)
    assert all(adj[k] >= raw[k] for k in raw)


def test_kappa():
    assert cohens_kappa(["L1", "L2", "L3"], ["L1", "L2", "L3"]) == 1.0
    assert abs(cohens_kappa(["L1", "L1", "L2", "L2"], ["L1", "L2", "L1", "L2"])) < 1e-9
