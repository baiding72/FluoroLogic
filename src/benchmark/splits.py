from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold


def build_splits(
    frame: pd.DataFrame,
    strategy: str,
    n_splits: int = 5,
    random_state: int = 42,
):
    indices = np.arange(len(frame))
    if strategy == "random":
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return list(splitter.split(indices))
    if strategy == "scaffold":
        groups = frame["scaffold"].to_numpy()
        unique_groups = np.unique(groups)
        effective_splits = min(n_splits, len(unique_groups))
        if effective_splits < 2:
            raise ValueError("Need at least two unique scaffolds for scaffold split.")
        splitter = GroupKFold(n_splits=effective_splits)
        return list(splitter.split(indices, groups=groups))
    raise ValueError(f"Unsupported split strategy: {strategy}")

