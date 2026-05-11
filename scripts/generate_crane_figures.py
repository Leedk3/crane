"""
Generate performance comparison figures for the CRANE paper.

Produces:
  paper/figures/crane_sr_comparison.{pdf,png}    — SR bar chart (120s and 10s)
  paper/figures/crane_len_comparison.{pdf,png}   — Plan length comparison (120s)

Usage:
    cd /home/leedk/crane
    conda run -n flax python scripts/generate_crane_figures.py
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Output directory ──────────────────────────────────────────────────────────
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, "paper", "figures")
RESULTS_DIR = os.path.join(REPO, "results")

# ── Method display names and colors ──────────────────────────────────────────
METHOD_NAMES = {
    "pure":        "Pure FD",
    "flax":        "Flax",
    "crane-no-lock": "CRANE-no-lock",
    "crane-no-pin":  "CRANE-no-pin",
    "llmflax":     "LLM-Flax",
    "crane":       "CRANE",
}
METHOD_ORDER = ["pure", "flax", "crane-no-lock", "crane-no-pin", "llmflax", "crane"]

METHOD_COLOR = {
    "pure":          "#7F7F7F",   # gray
    "flax":          "#4878CF",   # blue
    "crane-no-lock": "#E87828",   # orange
    "crane-no-pin":  "#E8C020",   # yellow-ish
    "llmflax":       "#6ACC65",   # green
    "crane":         "#D65F5F",   # red
}

def load_results(fname):
    path = os.path.join(RESULTS_DIR, fname)
    with open(path) as f:
        return json.load(f)


def make_sr_comparison():
    """Two-panel SR bar chart: (a) 120s, (b) 10s tight timeout."""
    data_120_10x10  = load_results("crane_10x10_n20_t120s.json")
    data_120_12x12  = load_results("crane_12x12hard_n12_t120s.json")
    data_10_12x12   = load_results("crane_12x12hard_n12_t10s.json")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=False)
    fig.subplots_adjust(wspace=0.35)

    datasets = [
        (axes[0], data_120_10x10,  "10×10 (120 s)",       "n=20"),
        (axes[1], data_120_12x12,  "12×12 Hard (120 s)",  "n=12"),
        (axes[2], data_10_12x12,   "12×12 Hard (10 s)",   "n=12"),
    ]

    for ax, data, title, subtitle in datasets:
        methods = data["methods"]
        xs = np.arange(len(METHOD_ORDER))
        bars = []
        for i, key in enumerate(METHOD_ORDER):
            sr = methods[key]["success_rate"]
            color = METHOD_COLOR[key]
            bar = ax.bar(i, sr, color=color, edgecolor="white", linewidth=0.8,
                         zorder=3, width=0.7)
            bars.append(bar)
            # Label value on top
            ypos = sr + 0.01 if sr < 1.0 else sr - 0.07
            color_text = "white" if sr >= 1.0 else "black"
            ax.text(i, ypos, f"{sr:.2f}", ha="center", va="bottom",
                    fontsize=8, fontweight="bold", color="black")

        ax.set_xticks(xs)
        ax.set_xticklabels([METHOD_NAMES[m] for m in METHOD_ORDER],
                           rotation=30, ha="right", fontsize=8)
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_ylabel("Success Rate" if ax == axes[0] else "", fontsize=10)
        ax.set_title(f"{title}\n({subtitle})", fontsize=10)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Highlight CRANE bar
    for ax in axes:
        ax.patches[METHOD_ORDER.index("crane")].set_edgecolor("#8B0000")
        ax.patches[METHOD_ORDER.index("crane")].set_linewidth(2.0)

    plt.suptitle("Success Rate Comparison", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()

    for ext in ["pdf", "png"]:
        path = os.path.join(OUT_DIR, f"crane_sr_comparison.{ext}")
        plt.savefig(path, bbox_inches="tight", dpi=150)
        print(f"Saved {path}")
    plt.close()


def make_plan_length_comparison():
    """Plan length bar chart for 12x12 Hard at 120s (full SR group)."""
    data = load_results("crane_12x12hard_n12_t120s.json")
    methods = data["methods"]

    fig, ax = plt.subplots(figsize=(7, 4))

    xs = np.arange(len(METHOD_ORDER))
    for i, key in enumerate(METHOD_ORDER):
        m = methods[key]
        if m["num_solved"] == 0:
            continue
        length = m["avg_plan_length"]
        sr = m["success_rate"]
        color = METHOD_COLOR[key]
        hatch = "/" if sr < 1.0 else None
        bar = ax.bar(i, length, color=color, edgecolor="white", linewidth=0.8,
                     hatch=hatch, zorder=3, width=0.7, alpha=0.9)
        # Label: length value + SR annotation
        label = f"{length:.1f}"
        if sr < 1.0:
            label += f"\n(SR={sr:.2f}*)"
        ax.text(i, length + 0.5, label, ha="center", va="bottom", fontsize=8,
                fontweight="bold")

    ax.set_xticks(xs)
    ax.set_xticklabels([METHOD_NAMES[m] for m in METHOD_ORDER],
                       rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Avg. Plan Length (steps)", fontsize=11)
    ax.set_title("Plan Length — 12×12 Hard (120 s timeout, n=12)", fontsize=11)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, 65)

    # Highlight CRANE
    ax.patches[METHOD_ORDER.index("crane")].set_edgecolor("#8B0000")
    ax.patches[METHOD_ORDER.index("crane")].set_linewidth(2.5)

    # Legend for hatch
    hatch_patch = mpatches.Patch(facecolor="lightgray", hatch="/",
                                 edgecolor="gray", label="SR < 1.0 (biased)")
    ax.legend(handles=[hatch_patch], fontsize=9, loc="upper left")

    plt.tight_layout()
    for ext in ["pdf", "png"]:
        path = os.path.join(OUT_DIR, f"crane_len_comparison.{ext}")
        plt.savefig(path, bbox_inches="tight", dpi=150)
        print(f"Saved {path}")
    plt.close()


def make_timeout_sensitivity():
    """SR vs timeout showing CRANE robustness (10s vs 120s)."""
    data_120 = load_results("crane_12x12hard_n12_t120s.json")
    data_10  = load_results("crane_12x12hard_n12_t10s.json")

    fig, ax = plt.subplots(figsize=(6, 4))

    timeouts = [10, 120]
    datasets = [data_10, data_120]

    x_off = np.linspace(-0.3, 0.3, len(METHOD_ORDER))
    markers = {"pure": "s", "flax": "^", "crane-no-lock": "D",
               "crane-no-pin": "v", "llmflax": "o", "crane": "*"}
    sizes = {"crane": 220, "pure": 100, "flax": 80, "crane-no-lock": 80,
             "crane-no-pin": 80, "llmflax": 80}

    for key in METHOD_ORDER:
        srs = [d["methods"][key]["success_rate"] for d in datasets]
        color = METHOD_COLOR[key]
        ax.plot(timeouts, srs, color=color, linewidth=1.5, linestyle="--",
                alpha=0.4, zorder=2)
        for t, sr in zip(timeouts, srs):
            ax.scatter(t, sr, color=color, marker=markers[key], s=sizes.get(key, 80),
                       zorder=5, edgecolors="white", linewidth=0.8,
                       label=METHOD_NAMES[key] if t == 10 else "_nolegend_")

    ax.set_xticks([10, 120])
    ax.set_xticklabels(["10 s (tight)", "120 s (standard)"], fontsize=10)
    ax.set_ylabel("Success Rate", fontsize=11)
    ax.set_ylim(-0.05, 1.1)
    ax.set_title("Timeout Sensitivity — 12×12 Hard", fontsize=11)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend: sorted with CRANE last (highlighted)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, fontsize=8, loc="lower right", framealpha=0.9)

    plt.tight_layout()
    for ext in ["pdf", "png"]:
        path = os.path.join(OUT_DIR, f"crane_timeout_sensitivity.{ext}")
        plt.savefig(path, bbox_inches="tight", dpi=150)
        print(f"Saved {path}")
    plt.close()


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Generating CRANE performance figures...")
    make_sr_comparison()
    make_plan_length_comparison()
    make_timeout_sensitivity()
    print("Done.")
