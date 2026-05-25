"""
Run the 2x2 comparison matrix and print a summary table + save plots.
  chunking  × retrieval → Precision@k, MRR, Faithfulness

Usage: python scripts/compare_strategies.py [--with-generation]
  --with-generation  : call Ollama for answers (requires Ollama running)
  (default)          : retrieval-only mode; faithfulness via top-1 chunk proxy
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from src.vector_store import FAISSStore
from src.pipeline import RAGPipeline
import src.evaluation as evaluation

CHUNKING_STRATEGIES = ["fixed", "sentence"]
RETRIEVAL_STRATEGIES = ["dense", "hybrid"]


def run(retrieval_only: bool = True):
    summaries = []

    for chunking in CHUNKING_STRATEGIES:
        index_dir = config.INDEX_DIR / chunking
        if not index_dir.exists():
            print(f"[SKIP] No index for chunking='{chunking}'. Run: python main.py build --strategy {chunking}")
            continue

        store = FAISSStore.load(index_dir)

        for retrieval in RETRIEVAL_STRATEGIES:
            print(f"\nEvaluating: chunking={chunking}, retrieval={retrieval} ...")
            pipeline = RAGPipeline(store, retrieval_strategy=retrieval, chunking_strategy=chunking)
            out = evaluation.evaluate(pipeline, retrieval_only=retrieval_only)
            s = out["summary"]
            summaries.append(s)
            evaluation.print_summary(out)

            out_path = config.DATA_DIR / f"eval_{chunking}_{retrieval}.json"
            with open(out_path, "w") as f:
                json.dump(out, f, indent=2)

    if not summaries:
        print("No results — check that indexes exist.")
        return

    _print_table(summaries)
    _save_plots(summaries)


def _print_table(summaries: list[dict]):
    print("\n" + "=" * 72)
    print(f"{'Chunking':<12} {'Retrieval':<10} {'P@5':>6} {'MRR':>7} {'Faithful':>10}")
    print("=" * 72)
    for s in summaries:
        print(
            f"{s['chunking_strategy']:<12} "
            f"{s['retrieval_strategy']:<10} "
            f"{s['mean_precision_at_k']:>6.3f} "
            f"{s['MRR']:>7.3f} "
            f"{s['mean_faithfulness']:>10.3f}"
        )
    print("=" * 72)
    note = "(faithfulness = top-1 chunk proxy)" if summaries[0].get("retrieval_only") else "(faithfulness = LLM answer vs context)"
    print(f"  {note}")
    print(f"\nFull per-query results saved to data/eval_*.json\n")


def _save_plots(summaries: list[dict]):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("[INFO] matplotlib not installed — skipping plots")
        return

    labels = [f"{s['chunking_strategy']}\n{s['retrieval_strategy']}" for s in summaries]
    p_at_k = [s["mean_precision_at_k"] for s in summaries]
    mrr    = [s["MRR"] for s in summaries]
    faith  = [s["mean_faithfulness"] for s in summaries]

    metrics = {"Precision@5": p_at_k, "MRR": mrr, "Faithfulness": faith}
    colors  = ["#4C72B0", "#55A868", "#C44E52"]

    x = np.arange(len(labels))
    width = 0.22

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("RAG Strategy Comparison — Biomedical NSCLC Corpus", fontsize=13, fontweight="bold")

    # ── Grouped bar chart ────────────────────────────────────────────────────
    ax = axes[0]
    for i, (metric, vals) in enumerate(metrics.items()):
        ax.bar(x + i * width, vals, width, label=metric, color=colors[i], alpha=0.88)
    ax.set_xticks(x + width)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("All Metrics by Strategy Combination")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # ── Heatmap ───────────────────────────────────────────────────────────────
    ax2 = axes[1]
    metric_names = list(metrics.keys())
    matrix = np.array([[s["mean_precision_at_k"], s["MRR"], s["mean_faithfulness"]] for s in summaries])
    im = ax2.imshow(matrix, cmap="YlGn", vmin=0, vmax=1, aspect="auto")
    ax2.set_xticks(range(len(metric_names)))
    ax2.set_xticklabels(metric_names, fontsize=9)
    ax2.set_yticks(range(len(summaries)))
    ax2.set_yticklabels(labels, fontsize=9)
    ax2.set_title("Score Heatmap")
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    for i in range(len(summaries)):
        for j in range(len(metric_names)):
            ax2.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                     fontsize=10, color="black" if matrix[i, j] < 0.7 else "white")

    plt.tight_layout()
    plot_path = config.DATA_DIR / "strategy_comparison.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved → {plot_path}")

    # ── Per-metric bar charts ─────────────────────────────────────────────────
    fig2, axes2 = plt.subplots(1, 3, figsize=(14, 4))
    fig2.suptitle("Per-Metric Breakdown", fontsize=12, fontweight="bold")
    for ax, (metric, vals), color in zip(axes2, metrics.items(), colors):
        bars = ax.bar(labels, vals, color=color, alpha=0.85, edgecolor="white")
        ax.set_ylim(0, 1.05)
        ax.set_title(metric, fontsize=11)
        ax.set_ylabel("Score")
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plot2_path = config.DATA_DIR / "per_metric_breakdown.png"
    plt.savefig(plot2_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved → {plot2_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-generation", action="store_true",
                        help="Use Ollama for LLM generation (requires ollama serve)")
    args = parser.parse_args()
    run(retrieval_only=not args.with_generation)
