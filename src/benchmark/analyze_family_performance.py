from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.benchmark.data import load_benchmark_dataset
from src.benchmark.features import compute_rdkit_descriptors
from src.benchmark.mechanistic import build_mechanistic_feature_frame, get_mechanistic_feature_groups
from src.benchmark.models import build_models
from src.benchmark.splits import build_splits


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

FAMILY_ORDER = ["legacy", "orthogonal", "DPA", "steric"]
FAMILY_LABELS = {
    "legacy": "Legacy",
    "orthogonal": "Orthogonal",
    "DPA": "DPA",
    "steric": "Steric",
}


def infer_family(molecule_id: str) -> str:
    mol_id = str(molecule_id)
    if mol_id.startswith("mol_DPA_"):
        return "DPA"
    if mol_id.startswith("mol_steric_"):
        return "steric"
    if mol_id.startswith("mol_"):
        return "orthogonal"
    return "legacy"


def load_best_model_table(summary_csv: str | Path, selected_feature_sets: list[str]) -> pd.DataFrame:
    summary_df = pd.read_csv(summary_csv)
    summary_df = summary_df[summary_df["feature_set"].isin(selected_feature_sets)].copy()
    best_rows = []
    for split_strategy, split_df in summary_df.groupby("split_strategy"):
        for feature_set in selected_feature_sets:
            feature_df = split_df[split_df["feature_set"] == feature_set]
            if feature_df.empty:
                continue
            best_rows.append(feature_df.nsmallest(1, "mae_mean").iloc[0].to_dict())
    return pd.DataFrame(best_rows)


def _build_feature_matrices(frame: pd.DataFrame, data_path: str | Path) -> dict[str, np.ndarray]:
    descriptor_df = compute_rdkit_descriptors(frame["smiles_cano"].tolist())
    mechanistic_df = build_mechanistic_feature_frame(frame, data_path=data_path)
    mechanistic_groups = get_mechanistic_feature_groups()
    matrices = {"descriptor": descriptor_df.to_numpy(dtype=float)}
    for group_name, columns in mechanistic_groups.items():
        matrices[group_name] = mechanistic_df[columns].to_numpy(dtype=float)
        matrices[f"hybrid_{group_name.replace('mechanistic_', '')}"] = np.hstack(
            [
                descriptor_df.to_numpy(dtype=float),
                mechanistic_df[columns].to_numpy(dtype=float),
            ]
        )
    return matrices


def generate_family_predictions(
    data_path: str | Path,
    summary_csv: str | Path,
    selected_feature_sets: list[str],
    n_splits: int,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dataset = load_benchmark_dataset(data_path=data_path)
    frame = dataset.frame.copy()
    frame["family"] = frame[dataset.id_col].apply(infer_family)

    feature_matrices = _build_feature_matrices(frame, data_path=data_path)
    y = frame[dataset.target_col].to_numpy(dtype=float)

    best_table = load_best_model_table(summary_csv, selected_feature_sets)
    predictions: list[dict] = []

    for split_strategy in sorted(best_table["split_strategy"].unique()):
        split_rows = best_table[best_table["split_strategy"] == split_strategy]
        splits = build_splits(frame, strategy=split_strategy, n_splits=n_splits, random_state=random_state)
        for _, row in split_rows.iterrows():
            feature_set = row["feature_set"]
            model_name = row["model"]
            model = build_models(random_state=random_state, selected_models=[model_name])[model_name]
            X = feature_matrices[feature_set]

            for fold_idx, (train_idx, test_idx) in enumerate(splits, start=1):
                fitted = model.fit(X[train_idx], y[train_idx])
                y_pred = fitted.predict(X[test_idx])
                for idx, pred in zip(test_idx, y_pred):
                    record = frame.iloc[idx]
                    predictions.append(
                        {
                            "split_strategy": split_strategy,
                            "fold": fold_idx,
                            "feature_set": feature_set,
                            "model": model_name,
                            "MOLECULEID": record[dataset.id_col],
                            "family": record["family"],
                            "scaffold": record["scaffold"],
                            "y_true": float(y[idx]),
                            "y_pred": float(pred),
                            "abs_error": float(abs(pred - y[idx])),
                            "signed_error": float(pred - y[idx]),
                        }
                    )

    prediction_df = pd.DataFrame(predictions)

    family_metrics = (
        prediction_df.groupby(["split_strategy", "feature_set", "model", "family"], as_index=False)
        .agg(
            n_samples=("MOLECULEID", "size"),
            mae=("abs_error", "mean"),
            rmse=("signed_error", lambda s: float(np.sqrt(np.mean(np.square(s))))),
            bias=("signed_error", "mean"),
        )
        .sort_values(["split_strategy", "feature_set", "family"])
        .reset_index(drop=True)
    )

    counts_df = (
        frame.groupby("family", as_index=False)
        .agg(n_samples=("MOLECULEID", "size"))
        .sort_values("family")
        .reset_index(drop=True)
    )
    return prediction_df, family_metrics, counts_df


def build_improvement_table(family_metrics: pd.DataFrame) -> pd.DataFrame:
    descriptor_df = family_metrics[family_metrics["feature_set"] == "descriptor"][
        ["split_strategy", "family", "mae"]
    ].rename(columns={"mae": "descriptor_mae"})
    merged = family_metrics.merge(descriptor_df, on=["split_strategy", "family"], how="left")
    merged["mae_delta_vs_descriptor"] = merged["descriptor_mae"] - merged["mae"]
    return merged.sort_values(["split_strategy", "family", "mae"]).reset_index(drop=True)


def plot_family_mae_bars(family_metrics: pd.DataFrame, output_path: Path):
    plot_df = family_metrics.copy()
    plot_df = plot_df[plot_df["family"].isin(FAMILY_ORDER)]
    plot_df = plot_df[plot_df["feature_set"].isin(FEATURE_ORDER)]
    plot_df["family_label"] = plot_df["family"].map(FAMILY_LABELS)
    plot_df["feature_label"] = plot_df["feature_set"].map(FEATURE_LABELS)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)
    for ax, split_strategy in zip(axes, ["random", "scaffold"]):
        split_df = plot_df[plot_df["split_strategy"] == split_strategy].copy()
        sns.barplot(
            data=split_df,
            x="family_label",
            y="mae",
            hue="feature_label",
            hue_order=[FEATURE_LABELS[f] for f in FEATURE_ORDER if f in split_df["feature_set"].unique()],
            ax=ax,
        )
        ax.set_title(f"{split_strategy.title()} Split Family MAE", fontsize=14, pad=12)
        ax.set_xlabel("")
        ax.set_ylabel("MAE")
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.tick_params(axis="x", rotation=15)
        if ax is axes[0]:
            ax.legend(title="", bbox_to_anchor=(1.02, 1), loc="upper left")
        else:
            ax.legend_.remove()

    fig.suptitle("Family-Stratified Out-of-Fold Error", fontsize=16, y=0.98)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_improvement_heatmap(improvement_df: pd.DataFrame, output_path: Path):
    plot_df = improvement_df[
        improvement_df["feature_set"].isin(["mechanistic_safe", "hybrid_safe", "mechanistic_full"])
    ].copy()
    plot_df["family_label"] = plot_df["family"].map(FAMILY_LABELS)
    plot_df["feature_label"] = plot_df["feature_set"].map(FEATURE_LABELS)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for ax, split_strategy in zip(axes, ["random", "scaffold"]):
        split_df = plot_df[plot_df["split_strategy"] == split_strategy]
        pivot = split_df.pivot(index="family_label", columns="feature_label", values="mae_delta_vs_descriptor")
        pivot = pivot.reindex([FAMILY_LABELS[f] for f in FAMILY_ORDER if FAMILY_LABELS[f] in pivot.index])
        sns.heatmap(
            pivot,
            annot=True,
            fmt=".3f",
            cmap="RdYlGn",
            center=0.0,
            linewidths=0.5,
            cbar=True,
            ax=ax,
        )
        ax.set_title(f"{split_strategy.title()} Split: MAE Gain vs Descriptor", fontsize=13, pad=10)
        ax.set_xlabel("")
        ax.set_ylabel("")

    fig.suptitle("Family-Level Improvement over Descriptor Baseline", fontsize=16, y=0.98)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Analyze family-stratified benchmark performance.")
    parser.add_argument("--data-path", default="data")
    parser.add_argument("--summary-csv", default="results/benchmark_with_bdp_ml/summary_metrics.csv")
    parser.add_argument("--output-dir", default="results/benchmark_with_bdp_ml/family_analysis")
    parser.add_argument(
        "--feature-sets",
        nargs="+",
        default=["descriptor", "mechanistic_safe", "hybrid_safe", "mechanistic_full"],
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    sns.set_theme(style="whitegrid", context="talk")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prediction_df, family_metrics, counts_df = generate_family_predictions(
        data_path=args.data_path,
        summary_csv=args.summary_csv,
        selected_feature_sets=args.feature_sets,
        n_splits=args.n_splits,
        random_state=args.random_state,
    )
    improvement_df = build_improvement_table(family_metrics)

    prediction_df.to_csv(output_dir / "sample_predictions.csv", index=False)
    family_metrics.to_csv(output_dir / "family_metrics.csv", index=False)
    improvement_df.to_csv(output_dir / "family_improvement_vs_descriptor.csv", index=False)
    counts_df.to_csv(output_dir / "family_counts.csv", index=False)

    plot_family_mae_bars(family_metrics, output_dir / "family_mae_by_split.png")
    plot_improvement_heatmap(improvement_df, output_dir / "family_improvement_heatmap.png")

    print(f"Saved family analysis outputs to {output_dir}")


if __name__ == "__main__":
    main()
