from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ConstantInputWarning
from sklearn.exceptions import ConvergenceWarning

from src.benchmark.data import load_benchmark_dataset
from src.benchmark.features import compute_rdkit_descriptors
from src.benchmark.mechanistic import build_mechanistic_feature_frame, get_mechanistic_feature_groups
from src.benchmark.metrics import regression_metrics
from src.benchmark.models import build_models
from src.benchmark.splits import build_splits


def run_benchmark(
    data_path: str,
    split_strategies: list[str],
    n_splits: int,
    random_state: int,
    output_dir: str,
    feature_sets: list[str],
    model_names: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dataset = load_benchmark_dataset(data_path=data_path)
    frame = dataset.frame.copy()
    descriptor_df = compute_rdkit_descriptors(frame[dataset.smiles_col].tolist())
    mechanistic_df = build_mechanistic_feature_frame(frame, data_path=data_path)
    mechanistic_groups = get_mechanistic_feature_groups()
    feature_matrices = {"descriptor": descriptor_df.to_numpy(dtype=float)}
    for group_name, columns in mechanistic_groups.items():
        feature_matrices[group_name] = mechanistic_df[columns].to_numpy(dtype=float)
        feature_matrices[f"hybrid_{group_name.replace('mechanistic_', '')}"] = np.hstack(
            [
                descriptor_df.to_numpy(dtype=float),
                mechanistic_df[columns].to_numpy(dtype=float),
            ]
        )
    y = frame[dataset.target_col].to_numpy(dtype=float)
    models = build_models(random_state=random_state, selected_models=model_names)

    fold_rows: list[dict] = []
    for strategy in split_strategies:
        splits = build_splits(frame, strategy=strategy, n_splits=n_splits, random_state=random_state)
        for fold_index, (train_idx, test_idx) in enumerate(splits, start=1):
            y_train, y_test = y[train_idx], y[test_idx]
            for feature_set in feature_sets:
                X = feature_matrices[feature_set]
                X_train, X_test = X[train_idx], X[test_idx]
                for model_name, model in models.items():
                    print(
                        f"[benchmark] split={strategy} fold={fold_index}/{len(splits)} "
                        f"features={feature_set} model={model_name}",
                        flush=True,
                    )
                    fitted = model.fit(X_train, y_train)
                    y_pred = fitted.predict(X_test)
                    metrics = regression_metrics(y_test, y_pred)
                    fold_rows.append(
                        {
                            "split_strategy": strategy,
                            "feature_set": feature_set,
                            "fold": fold_index,
                            "model": model_name,
                            "n_train": int(len(train_idx)),
                            "n_test": int(len(test_idx)),
                            **metrics,
                        }
                    )

    fold_df = pd.DataFrame(fold_rows)
    summary_df = (
        fold_df.groupby(["split_strategy", "feature_set", "model"], as_index=False)
        .agg(
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            r2_mean=("r2", "mean"),
            r2_std=("r2", "std"),
            spearman_mean=("spearman", "mean"),
            spearman_std=("spearman", "std"),
        )
        .sort_values(["split_strategy", "feature_set", "mae_mean", "rmse_mean"])
        .reset_index(drop=True)
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    fold_df.to_csv(output_path / "fold_metrics.csv", index=False)
    summary_df.to_csv(output_path / "summary_metrics.csv", index=False)
    metadata = {
        "data_path": data_path,
        "n_samples": int(len(frame)),
        "n_descriptors": int(descriptor_df.shape[1]),
        "n_mechanistic_features": int(mechanistic_df.shape[1]),
        "mechanistic_feature_groups": mechanistic_groups,
        "split_strategies": split_strategies,
        "feature_sets": feature_sets,
        "models": list(models.keys()),
        "n_splits": n_splits,
        "random_state": random_state,
    }
    (output_path / "run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    return fold_df, summary_df


def main():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=ConstantInputWarning)
    warnings.filterwarnings(
        "ignore",
        message=".*Skipping features without any observed values.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=".*'alphas=None' is deprecated.*",
    )
    parser = argparse.ArgumentParser(description="Run descriptor-based benchmark baselines.")
    parser.add_argument("--data-path", default="data")
    parser.add_argument("--split-strategies", nargs="+", default=["random", "scaffold"])
    parser.add_argument(
        "--feature-sets",
        nargs="+",
        default=[
            "descriptor",
            "mechanistic_safe",
            "mechanistic_oracle",
            "mechanistic_full",
            "hybrid_safe",
            "hybrid_oracle",
            "hybrid_full",
        ],
    )
    parser.add_argument("--models", nargs="+", default=["elasticnet", "random_forest", "xgboost"])
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output-dir", default="results/benchmark")
    args = parser.parse_args()

    _, summary_df = run_benchmark(
        data_path=args.data_path,
        split_strategies=args.split_strategies,
        n_splits=args.n_splits,
        random_state=args.random_state,
        output_dir=args.output_dir,
        feature_sets=args.feature_sets,
        model_names=args.models,
    )
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
