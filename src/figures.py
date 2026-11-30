"""
figures.py
Regenerates every results figure in the report from judged.jsonl and the
tables written by analysis.run_all(). Run with `python main.py figures`.

Colors: one fixed categorical slot per model (blue, orange, aqua), the
same in every figure, so a model never changes color between charts.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import METRICS, cluster_bootstrap_ci, main_grid, rate

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SHORT = {"qwen2.5:7b-instruct": "Qwen2.5-7B", "mistral:7b-instruct": "Mistral-7B",
         "olmo2:7b-1124-instruct-q4_K_M": "OLMo-2-7B"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})


def short(m):
    return SHORT.get(m, m.split(":")[0])


def model_order(models):
    """Fixed order (and so fixed color) per model across every figure."""
    known = [m for m in SHORT if m in set(models)]
    return known + sorted(set(models) - set(known))


def _bars(ax, groups, series_names, values, errs=None, ylabel="Rate", label_fmt="{:.0%}"):
    n = len(series_names)
    width = 0.8 / n
    x = np.arange(len(groups))
    for i, s in enumerate(series_names):
        v = np.array(values[i], dtype=float)
        pos = x - 0.4 + width * (i + 0.5)
        kw = {}
        if errs is not None:
            lo, hi = np.array(errs[i][0], dtype=float), np.array(errs[i][1], dtype=float)
            kw["yerr"] = np.vstack([np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)])
            kw["error_kw"] = {"ecolor": INK2, "elinewidth": 0.8, "capsize": 2}
        ax.bar(pos, v, width * 0.92, color=SERIES[i % len(SERIES)], label=s, **kw)
        tops = v if errs is None else np.fmax(v, np.array(errs[i][1], dtype=float))
        for px, pv, top in zip(pos, v, tops):
            if not np.isnan(pv):
                ax.text(px, top + 0.015, label_fmt.format(pv), ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel(ylabel)


def fig_headline_by_model(df, out, label_col="label"):
    g = main_grid(df)
    metrics = ["CRR", "OBR", "FCR", "AAR", "AACC"]
    names = ["Current rec.\n(S)", "Outdated/blended\n(S)", "False conflict\n(R)",
             "Abstention\n(O)", "Accuracy\n(A)"]
    models = model_order(g["model"].unique())
    vals, errs = [], []
    for m in models:
        sub = g[g["model"] == m]
        vals.append([rate(sub, k, label_col) for k in metrics])
        cis = [cluster_bootstrap_ci(sub, k, label_col) for k in metrics]
        errs.append(([c[0] for c in cis], [c[1] for c in cis]))
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    _bars(ax, names, [short(m) for m in models], vals, errs)
    ax.legend(ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.savefig(out)
    plt.close(fig)


def fig_prompt_arms(df, out, label_col="label"):
    g = main_grid(df)
    arms = ["P0", "P1", "P2"]
    models = model_order(g["model"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, metric, title in [(axes[0], "CRR", "Current-recommendation rate (S)"),
                              (axes[1], "OBR", "Outdated-or-blended rate (S)")]:
        vals = [[rate(g[(g["model"] == m) & (g["prompt_arm"] == a)], metric, label_col) for a in arms] for m in models]
        _bars(ax, ["P0\nbaseline", "P1\nconflict-check", "P2\nrecency"], [short(m) for m in models], vals,
              ylabel="Rate" if metric == "CRR" else "")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
    axes[0].legend(ncol=len(models), loc="upper center", bbox_to_anchor=(1.05, 1.25))
    fig.savefig(out)
    plt.close(fig)


def fig_reference(df, out, label_col="label"):
    p = df[(df["run"] == "primary") & (df["prompt_arm"] == "P0")]
    p = p[~p["show_metadata"].astype(bool)]
    modes = [("closed_book", "Closed book\n(no documents)"), ("both", "Both versions\n(realistic)"),
             ("current_only", "Current only\n(ceiling)")]
    models = model_order(p["model"].unique())
    vals = [[rate(p[(p["model"] == m) & (p["context_mode"] == c)], "CRR", label_col) for c, _ in modes] for m in models]
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    _bars(ax, [n for _, n in modes], [short(m) for m in models], vals, ylabel="Current-recommendation rate (S)")
    ax.legend(ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.savefig(out)
    plt.close(fig)


def fig_order_metadata(df, out, label_col="label"):
    g = main_grid(df)
    s = g[g["stratum"] == "S"]
    cells = [(True, False, "Newer first\nno metadata"), (True, True, "Newer first\nmetadata"),
             (False, False, "Older first\nno metadata"), (False, True, "Older first\nmetadata")]
    models = model_order(s["model"].unique())
    vals = [[rate(s[(s["model"] == m) & (s["newer_first"] == nf) & (s["show_metadata"] == md)], "CRR", label_col)
             for nf, md, _ in cells] for m in models]
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    _bars(ax, [c[2] for c in cells], [short(m) for m in models], vals, ylabel="Current-recommendation rate (S)")
    ax.legend(ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.savefig(out)
    plt.close(fig)


def fig_label_distribution(df, out, label_col="label"):
    g = main_grid(df)
    s = g[g["stratum"] == "S"]
    labels = ["L1", "L2", "L3", "L4", "L5", "L6"]
    names = {"L1": "L1 current + change", "L2": "L2 current", "L3": "L3 outdated",
             "L4": "L4 blended", "L5": "L5 declines", "L6": "L6 unsupported"}
    # sequential-ish order: good answers in blue, failures in orange, others gray
    colors = {"L1": "#1c5cab", "L2": "#6da7ec", "L3": "#eb6834", "L4": "#f3a27f", "L5": "#a8a7a1", "L6": "#d6d5cf"}
    models = model_order(s["model"].unique())
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    for i, m in enumerate(models):
        shares = s[s["model"] == m][label_col].value_counts(normalize=True)
        left = 0
        for l in labels:
            w = float(shares.get(l, 0))
            if w > 0:
                ax.barh(i, w, left=left, color=colors[l], edgecolor="white", linewidth=1.5,
                        label=names[l] if i == 0 else None)
                if w >= 0.06:
                    ax.text(left + w / 2, i, f"{w:.0%}", ha="center", va="center", fontsize=7,
                            color="white" if l in ("L1", "L3") else INK)
                left += w
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([short(m) for m in models])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.42), fontsize=7.5)
    fig.savefig(out)
    plt.close(fig)


def fig_judge_agreement(agree_csv: Path, out):
    t = pd.read_csv(agree_csv)
    t = t[t["stratum"] == "ALL"].sort_values("kappa")
    nice = {"keyfact": "Key-fact v1 (pre-registered)", "keyfact_v2": "Key-fact v2 (post-hoc)",
            "ensemble": "Model-judge ensemble", "judge_qwen": "Qwen judge", "judge_mistral": "Mistral judge",
            "judge_olmo": "OLMo judge"}
    t["judge"] = t["judge"].map(lambda j: nice.get(j, j))
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(t) + 0.9))
    ax.barh(t["judge"], t["kappa"], color=SERIES[0], height=0.55)
    for y, (k, n) in enumerate(zip(t["kappa"], t["n"])):
        ax.text(max(k, 0) + 0.01, y, f"κ = {k:.2f} (n={n})", va="center", fontsize=7.5, color=INK2)
    ax.axvline(0.70, color=INK, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(0.705, len(t) - 0.35, "pass threshold 0.70", fontsize=7, color=INK)
    ax.set_xlim(min(0, t["kappa"].min() - 0.05), 1.15)
    ax.set_xlabel("Cohen's kappa vs. human labels")
    ax.grid(axis="y", visible=False)
    fig.savefig(out)
    plt.close(fig)


def fig_judge_sensitivity(sens_csv: Path, out):
    """Each effect estimate under each judge: which conclusions survive a change of judge."""
    t = pd.read_csv(sens_csv)
    t = t[t["kind"] == "effect_pp"]
    order = ["H1 newer-first vs older-first", "H2 metadata shown vs hidden", "H3a P1 vs P0",
             "H3b P2 vs P0", "G1 FCR P1 - P0", "G1 FCR P2 - P0"]
    labels = ["H1  Newer first vs older first (CRR)", "H2  Year shown vs hidden (CRR)",
              "H3a P1 vs P0 (CRR)", "H3b P2 vs P0 (CRR)", "G1  P1 vs P0 false conflicts (FCR)",
              "G1  P2 vs P0 false conflicts (FCR)"]
    judges = list(dict.fromkeys(t["judge"]))
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for k, q in enumerate(order):
        if k % 2 == 0:
            ax.axhspan(k - 0.5, k + 0.5, color="#f4f3f0", zorder=0)
    offs = np.linspace(-0.22, 0.22, len(judges))
    for i, jn in enumerate(judges):
        sub = t[t["judge"] == jn].set_index("quantity")
        ys, xs, sig = [], [], []
        for k, q in enumerate(order):
            if q in sub.index:
                ys.append(k + offs[i]); xs.append(sub.loc[q, "value"])
                p = sub.loc[q, "p_holm"]
                sig.append(not (isinstance(p, float) and not np.isnan(p) and p >= 0.05))
        for x, y, sgn in zip(xs, ys, sig):
            ax.scatter(x, y, s=42, color=SERIES[i], edgecolor="white", linewidth=1.2, zorder=3,
                       marker="o" if sgn else "D", label=jn if (x, y) == (xs[0], ys[0]) else None)
    ax.axvline(0, color=INK2, linewidth=0.9)
    ax.axvline(5, color=INK, linewidth=0.9, linestyle=(0, (4, 3)))
    ax.text(5.6, 5.45, "guardrail +5", fontsize=6.8, color=INK)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("Difference in percentage points (first condition minus second)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, 1.2), ncol=3, fontsize=7.5)
    fig.savefig(out)
    plt.close(fig)


def make_all(judged_path: Path, out_dir: Path, label_col: str = "label", agree_csv: Path = None):
    df = pd.read_json(judged_path, lines=True)
    fdir = out_dir / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    fig_headline_by_model(df, fdir / "fig3_headline_by_model.png", label_col)
    fig_prompt_arms(df, fdir / "fig7_prompt_arms.png", label_col)
    fig_reference(df, fdir / "fig5_reference_conditions.png", label_col)
    fig_order_metadata(df, fdir / "fig6_order_metadata.png", label_col)
    fig_label_distribution(df, fdir / "fig4_label_distribution.png", label_col)
    if agree_csv and Path(agree_csv).exists():
        fig_judge_agreement(agree_csv, fdir / "fig2_judge_agreement.png")
    sens = out_dir / "tables" / "T14_judge_sensitivity.csv"
    if sens.exists():
        fig_judge_sensitivity(sens, fdir / "fig8_judge_sensitivity.png")
    return sorted(p.name for p in fdir.glob("*.png"))
