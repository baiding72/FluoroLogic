from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


FEATURE_ORDER = [
    "descriptor",
    "mechanistic_safe",
    "hybrid_safe",
    "mechanistic_oracle",
    "hybrid_oracle",
    "mechanistic_full",
    "hybrid_full",
]

FEATURE_LABELS = {
    "descriptor": "Descriptor",
    "mechanistic_safe": "Mechanistic Safe",
    "hybrid_safe": "Hybrid Safe",
    "mechanistic_oracle": "Mechanistic Oracle",
    "hybrid_oracle": "Hybrid Oracle",
    "mechanistic_full": "Mechanistic Full",
    "hybrid_full": "Hybrid Full",
}

SPLIT_ORDER = ["random", "scaffold"]
SPLIT_LABELS = {"random": "Random Split", "scaffold": "Scaffold Split"}


def load_summary(summary_csv: str | Path) -> pd.DataFrame:
    df = pd.read_csv(summary_csv)
    df["feature_set"] = pd.Categorical(df["feature_set"], FEATURE_ORDER, ordered=True)
    df["split_strategy"] = pd.Categorical(df["split_strategy"], SPLIT_ORDER, ordered=True)
    return df.sort_values(["split_strategy", "feature_set", "mae_mean"]).reset_index(drop=True)


def build_best_model_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    best_rows = []
    for split in SPLIT_ORDER:
        split_df = summary_df[summary_df["split_strategy"] == split]
        for feature_set in FEATURE_ORDER:
            feature_df = split_df[split_df["feature_set"] == feature_set]
            if feature_df.empty:
                continue
            best_row = feature_df.nsmallest(1, "mae_mean").iloc[0].copy()
            best_rows.append(best_row)
    return pd.DataFrame(best_rows).reset_index(drop=True)


def _style_axes(ax, title: str, xlabel: str):
    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.2, linestyle="--")
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)


def plot_best_mae(best_df: pd.DataFrame, output_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    palette = sns.color_palette("crest", n_colors=len(FEATURE_ORDER))

    for idx, split in enumerate(SPLIT_ORDER):
        ax = axes[idx]
        split_df = best_df[best_df["split_strategy"] == split].copy()
        split_df["feature_label"] = split_df["feature_set"].map(FEATURE_LABELS)
        split_df = split_df.sort_values("mae_mean", ascending=True)
        bars = ax.barh(split_df["feature_label"], split_df["mae_mean"], color=palette[: len(split_df)])
        for bar, (_, row) in zip(bars, split_df.iterrows()):
            label = f"{row['mae_mean']:.3f} ({row['model']})"
            ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2, label, va="center", fontsize=9)
        _style_axes(ax, f"Best MAE by Feature Set\n{SPLIT_LABELS[split]}", "MAE")

    fig.suptitle("BODIPY Potential Benchmark: Best Model Per Feature Set", fontsize=16, y=0.98)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_best_r2(best_df: pd.DataFrame, output_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    palette = sns.color_palette("mako", n_colors=len(FEATURE_ORDER))

    for idx, split in enumerate(SPLIT_ORDER):
        ax = axes[idx]
        split_df = best_df[best_df["split_strategy"] == split].copy()
        split_df["feature_label"] = split_df["feature_set"].map(FEATURE_LABELS)
        split_df = split_df.sort_values("r2_mean", ascending=False)
        bars = ax.barh(split_df["feature_label"], split_df["r2_mean"], color=palette[: len(split_df)])
        for bar, (_, row) in zip(bars, split_df.iterrows()):
            label = f"{row['r2_mean']:.3f} ({row['model']})"
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2, label, va="center", fontsize=9)
        _style_axes(ax, f"Best R² by Feature Set\n{SPLIT_LABELS[split]}", "R²")

    fig.suptitle("BODIPY Potential Benchmark: Best R² Per Feature Set", fontsize=16, y=0.98)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_heatmaps(summary_df: pd.DataFrame, output_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    metric_specs = [
        ("mae_mean", "MAE", False),
        ("r2_mean", "R²", True),
    ]

    for row_idx, split in enumerate(SPLIT_ORDER):
        split_df = summary_df[summary_df["split_strategy"] == split].copy()
        split_df["feature_label"] = split_df["feature_set"].map(FEATURE_LABELS)
        for col_idx, (metric, metric_label, higher_better) in enumerate(metric_specs):
            ax = axes[row_idx, col_idx]
            pivot = split_df.pivot(index="feature_label", columns="model", values=metric)
            pivot = pivot.reindex([FEATURE_LABELS[f] for f in FEATURE_ORDER if FEATURE_LABELS[f] in pivot.index])
            cmap = "YlGnBu" if higher_better else "YlOrRd_r"
            sns.heatmap(
                pivot,
                annot=True,
                fmt=".3f",
                cmap=cmap,
                linewidths=0.5,
                cbar=True,
                ax=ax,
            )
            ax.set_title(f"{SPLIT_LABELS[split]} {metric_label}", fontsize=13, pad=10)
            ax.set_xlabel("")
            ax.set_ylabel("")

    fig.suptitle("Benchmark Heatmaps by Feature Set and Model", fontsize=16, y=0.98)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate benchmark figures from summary_metrics.csv")
    parser.add_argument("--summary-csv", default="results/benchmark_v3/summary_metrics.csv")
    parser.add_argument("--output-dir", default="results/benchmark_v3/figures")
    args = parser.parse_args()

    sns.set_theme(style="whitegrid", context="talk")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_df = load_summary(args.summary_csv)
    best_df = build_best_model_table(summary_df)

    best_df.to_csv(output_dir / "best_model_by_feature_set.csv", index=False)
    plot_best_mae(best_df, output_dir / "best_mae_by_feature_set.png")
    plot_best_r2(best_df, output_dir / "best_r2_by_feature_set.png")
    plot_heatmaps(summary_df, output_dir / "heatmaps_mae_r2.png")

    print(f"Saved figures to {output_dir}")


if __name__ == "__main__":
    main()
