from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


DEFAULT_DATA_PATH = Path("data")
DEFAULT_SMILES_COL = "smiles_cano"
DEFAULT_TARGET_COL = "E_AgAgCl_V"
DEFAULT_ID_COL = "MOLECULEID"
TARGET_COLUMN_CANDIDATES = (
    "E_AgAgCl_V",
    "dft_potential_csv_V",
    "potential_agagcl_v",
)


@dataclass
class DatasetBundle:
    frame: pd.DataFrame
    smiles_col: str = DEFAULT_SMILES_COL
    target_col: str = DEFAULT_TARGET_COL
    id_col: str = DEFAULT_ID_COL
    source_files: list[Path] | None = None


def _safe_murcko_scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "INVALID"
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    return scaffold or "NO_SCAFFOLD"


def _normalize_csv_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if "smiles_cano" in frame.columns:
        smiles_col = "smiles_cano"
    elif "smiles" in frame.columns:
        smiles_col = "smiles"
    else:
        raise ValueError("CSV schema missing required smiles column: smiles_cano or smiles")

    target_col = next((col for col in TARGET_COLUMN_CANDIDATES if col in frame.columns), None)
    if target_col is None:
        raise ValueError(
            "CSV schema missing required target column: "
            "E_AgAgCl_V, dft_potential_csv_V, or potential_agagcl_v"
        )

    id_col = "MOLECULEID" if "MOLECULEID" in frame.columns else "id"
    normalized = frame.rename(
        columns={
            smiles_col: DEFAULT_SMILES_COL,
            target_col: DEFAULT_TARGET_COL,
            id_col: DEFAULT_ID_COL,
        }
    ).copy()
    if DEFAULT_ID_COL not in normalized.columns:
        normalized[DEFAULT_ID_COL] = [f"csv_{idx}" for idx in range(len(normalized))]
    return normalized[[DEFAULT_SMILES_COL, DEFAULT_ID_COL, DEFAULT_TARGET_COL]]


def _normalize_json_records(records: list[dict]) -> pd.DataFrame:
    rows = []
    for record in records:
        smiles = record.get("smiles") or record.get(DEFAULT_SMILES_COL)
        target = (
            record.get(DEFAULT_TARGET_COL)
            if DEFAULT_TARGET_COL in record
            else record.get("potential_info", {}).get("dft_potential_csv_V")
        )
        mol_id = record.get("id") or record.get(DEFAULT_ID_COL)
        if smiles is None or target is None:
            continue
        rows.append(
            {
                DEFAULT_SMILES_COL: smiles,
                DEFAULT_ID_COL: mol_id or f"json_{len(rows)}",
                DEFAULT_TARGET_COL: target,
            }
        )
    return pd.DataFrame(rows)


def _load_single_source(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return _normalize_csv_frame(pd.read_csv(path))
    if path.suffix.lower() == ".json":
        records = json.loads(path.read_text())
        if isinstance(records, dict):
            records = records.get("records", [])
        return _normalize_json_records(records)
    raise ValueError(f"Unsupported source file: {path}")


def discover_source_files(data_path: Path) -> list[Path]:
    if data_path.is_file():
        return [data_path]

    candidates = []
    for pattern in ("*.csv", "*.json"):
        candidates.extend(sorted(data_path.rglob(pattern)))
    return [
        path
        for path in candidates
        if path.name != ".DS_Store"
        and "raw_DFT" not in path.parts
        and "raw_Hammett" not in path.parts
        and "source_csv" not in path.parts
        and "Hammett" not in path.name
    ]


def load_benchmark_dataset(
    data_path: str | Path = DEFAULT_DATA_PATH,
    smiles_col: str = DEFAULT_SMILES_COL,
    target_col: str = DEFAULT_TARGET_COL,
    id_col: str = DEFAULT_ID_COL,
) -> DatasetBundle:
    data_path = Path(data_path)
    source_files = discover_source_files(data_path)
    if not source_files:
        raise FileNotFoundError(f"No benchmark sources found under: {data_path}")

    frames = []
    compatible_sources = []
    for path in source_files:
        try:
            frame = _load_single_source(path)
        except ValueError:
            continue
        if frame.empty:
            continue
        frames.append(frame)
        compatible_sources.append(path)
    if not frames:
        raise FileNotFoundError(f"No benchmark-compatible sources found under: {data_path}")
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=[smiles_col, target_col]).copy()
    df = df.drop_duplicates(subset=[smiles_col], keep="first").reset_index(drop=True)

    valid_mask = df[smiles_col].apply(lambda smi: Chem.MolFromSmiles(smi) is not None)
    df = df.loc[valid_mask].reset_index(drop=True)
    df["scaffold"] = df[smiles_col].apply(_safe_murcko_scaffold)
    return DatasetBundle(
        frame=df,
        smiles_col=smiles_col,
        target_col=target_col,
        id_col=id_col,
        source_files=compatible_sources,
    )


def load_structured_json_records(data_path: str | Path = DEFAULT_DATA_PATH) -> list[dict]:
    source_files = discover_source_files(Path(data_path))
    records: list[dict] = []
    for path in source_files:
        if path.suffix.lower() != ".json":
            continue
        payload = json.loads(path.read_text())
        if isinstance(payload, dict):
            payload = payload.get("records", [])
        if isinstance(payload, list):
            records.extend(item for item in payload if isinstance(item, dict))
    return records
