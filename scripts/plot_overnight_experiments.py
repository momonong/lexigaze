"""Render the two December 2026 research figures from aggregate result files."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


NAVY, TEAL, GREY = "#254860", "#087C76", "#63747D"
MODEL_LABELS = {
    "spatial": "Nearest word centre",
    "hmm": "HMM",
    "transformer": "Causal Transformer",
    "transformer_zipf": "Transformer + Zipf duration",
}


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def paper_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": "#A5AEB2", "axes.labelcolor": "#23353E",
        "text.color": "#23353E", "xtick.color": "#334B56", "ytick.color": "#23353E",
        "savefig.dpi": 320, "savefig.facecolor": "white",
    })


def agreement(correct, eligible):
    if not (eligible > 0 and 0 <= correct <= eligible):
        raise ValueError(f"Invalid counts {correct}/{eligible}")
    return correct / eligible


def error_figure(reference, model_path, destination):
    with reference.open(encoding="utf-8") as stream:
        ref = json.load(stream)
    results = load_csv(model_path)
    by_name = {row["model"]: row for row in results}
    if len(by_name) != len(results) or set(by_name) != set(MODEL_LABELS):
        raise ValueError("Expected exactly four WebEye comparison rows")
    oz, untreated = ref["oz_validation"], ref["webeye_untreated"]
    entries = [("Transformer", oz["correct"], oz["eligible"], 6.3, NAVY, "D"),
               ("Author webcam label", untreated["correct"], untreated["eligible"], 4.25, GREY, "s")]
    for index, (method, label) in enumerate(MODEL_LABELS.items()):
        row = by_name[method]
        correct, eligible = int(row["correct"]), int(row["eligible"])
        if eligible != untreated["eligible"] or not math.isclose(
                agreement(correct, eligible), float(row["pooled_accuracy"]), abs_tol=0.00005):
            raise ValueError(f"Inconsistent full-denominator score for {method}")
        entries.append((label, correct, eligible, 3.45 - 0.80 * index, TEAL, "o"))
    fig, ax = plt.subplots(figsize=(9.15, 4.35))
    fig.subplots_adjust(left=0.265, right=0.715, top=0.91, bottom=0.19)
    ax.set_xlim(-0.025, 1.025)
    ax.set_ylim(0.54, 7.17)
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Error among all eligible validation records")
    ax.set_yticks([r[3] for r in entries], [r[0] for r in entries])
    ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(axis="x", lw=0.7, color="#DCE2E5")
    ax.set_axisbelow(True)
    ax.axhline(5.6, color="#D4DCE0", lw=0.8)
    ax.text(-0.005, 6.95, "OZ  ·  line assignment", color=NAVY, fontweight="bold", ha="left")
    ax.text(-0.005, 4.98, "WebEye  ·  strict word agreement", color=NAVY, fontweight="bold", ha="left")
    ax.text(1.055, 6.95, "Agreement (correct / eligible)", transform=ax.get_yaxis_transform(),
            fontsize=8.4, fontweight="bold")
    for _, correct, eligible, y, color, marker in entries:
        score = agreement(correct, eligible)
        ax.hlines(y, 0, 1 - score, color=color, alpha=0.42, linewidth=2)
        ax.plot(1 - score, y, marker=marker, color=color, markersize=7, clip_on=False)
        ax.text(1.055, y, f"{score:.2%}   ({correct:,} / {eligible:,})",
                transform=ax.get_yaxis_transform(), va="center", fontsize=9)
    fig.text(.016, .035, "The studies use different sensors, readers and scoring units. "
             "Markers show empirical error for each task.", fontsize=8.1, color=GREY)
    fig.savefig(destination, metadata={"Description": "Observed validation error by task and method."})
    plt.close(fig)


def forest_figure(metrics_path, destination):
    rows = [r for r in load_csv(metrics_path) if r["metric"] == "spearman"
            and r["contrast"] in {"B-A", "C-B", "D-C"}]
    indexed = {(r["corpus"].lower(), r["weighting"], r["contrast"]): r for r in rows}
    corpora = list(dict.fromkeys(key[0] for key in indexed))
    if len(indexed) != len(rows) or len(corpora) != 2 or len(indexed) != 12:
        raise ValueError("Expected 12 unique Spearman contrasts for two corpora and weighting schemes")
    low = min(0.0, min(float(r["ci_low"]) for r in rows))
    high = max(0.0, max(float(r["ci_high"]) for r in rows))
    pad = max(0.002, 0.08 * (high - low))
    fig, axes = plt.subplots(1, 2, figsize=(8.55, 3.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.175, right=0.97, top=0.82, bottom=0.29, wspace=0.17)
    labels = {"B-A": "Add frequency", "C-B": "Add surprisal", "D-C": "Add entropy"}
    for ax, corpus in zip(axes, sorted(corpora, key=lambda z: "onestop" not in z)):
        ax.set_title("OneStop" if "onestop" in corpus else "GECO L2", loc="left", fontweight="bold")
        ax.set_xlim(low - pad, high + pad)
        ax.set_ylim(-.48, 2.5)
        ax.axvline(0, lw=1.15, linestyle="--", color="#46535B")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="x", lw=.6, color="#DCE2E5")
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.set_yticks([2, 1, 0], labels.values())
        for i, contrast in enumerate(labels):
            for weight, color, marker, offset in [("reader", NAVY, "o", .105), ("text", TEAL, "D", -.105)]:
                row = indexed[(corpus, weight, contrast)]
                lo, mid, hi = (float(row[k]) for k in ("ci_low", "estimate", "ci_high"))
                if not all(math.isfinite(x) for x in [lo, mid, hi]) or lo > hi:
                    raise ValueError(f"Invalid interval for {corpus} {weight} {contrast}")
                y = 2 - i + offset
                ax.hlines(y, lo, hi, color=color, lw=1.65)
                ax.vlines([lo, hi], y - .047, y + .047, color=color, lw=1)
                ax.plot(mid, y, marker=marker, color=color, markersize=5,
                        label=("Reader-equal" if weight == "reader" else "Text-equal") if i == 0 else None)
        ax.set_xlabel("Change in Spearman correlation (Δρ)")
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", bbox_to_anchor=(.54, .087), ncol=2,
               frameon=False, handletextpad=.35, columnspacing=1.7)
    fig.text(.015, .025, "Whiskers show paired 95% cluster-bootstrap intervals. "
             "Each contrast uses the same held-out predictions and scoring rows.", fontsize=8.1, color=GREY)
    fig.savefig(destination, metadata={"Description": "Incremental reading-time prediction by corpus."})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--webeye", type=Path, required=True)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    paper_style()
    error_figure(args.reference, args.webeye, args.figures / "oz_vs_webeye_error_ceiling.png")
    forest_figure(args.text, args.figures / "text_feature_delta_rho.png")


if __name__ == "__main__":
    main()
