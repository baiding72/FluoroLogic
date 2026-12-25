from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.ML.Descriptors import MoleculeDescriptors
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin


DESC_NAMES = [desc[0] for desc in Descriptors._descList]
DESC_CALCULATOR = MoleculeDescriptors.MolecularDescriptorCalculator(DESC_NAMES)
OVERFLOW_FEATURES = {"Ipc"}


def _safe_log10(values: np.ndarray) -> np.ndarray:
    return np.log10(np.clip(values, 1e-9, None))


def compute_rdkit_descriptors(smiles_list: list[str]) -> pd.DataFrame:
    rows = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")
        mol = Chem.AddHs(mol)
        rows.append(DESC_CALCULATOR.CalcDescriptors(mol))

    matrix = np.asarray(rows, dtype=float)
    for index, name in enumerate(DESC_NAMES):
        if name in OVERFLOW_FEATURES:
            matrix[:, index] = _safe_log10(matrix[:, index])
    return pd.DataFrame(matrix, columns=DESC_NAMES)


@dataclass
class FeatureBundle:
    matrix: np.ndarray
    feature_names: list[str]


class ModeVarianceFilter(BaseEstimator, TransformerMixin):
    """Drop quasi-constant columns based on modal ratio."""

    def __init__(self, threshold: float = 0.97):
        self.threshold = threshold
        self.keep_mask_: np.ndarray | None = None

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        keep_mask = np.ones(X.shape[1], dtype=bool)
        for col in range(X.shape[1]):
            mode_result = stats.mode(X[:, col], keepdims=False)
            mode_count = np.asarray(mode_result.count).item()
            mode_ratio = mode_count / X.shape[0]
            if mode_ratio >= self.threshold:
                keep_mask[col] = False
        self.keep_mask_ = keep_mask
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if self.keep_mask_ is None:
            raise RuntimeError("ModeVarianceFilter must be fitted before transform.")
        return X[:, self.keep_mask_]

