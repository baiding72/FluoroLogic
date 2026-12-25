from __future__ import annotations

import argparse
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from rdkit import Chem


SHE_ABSOLUTE_POTENTIAL = 4.44
AG_AGCL_VS_SHE = 0.197
ABS_TO_AG_AGCL_OFFSET = SHE_ABSOLUTE_POTENTIAL + AG_AGCL_VS_SHE

RESULT_FILES = [
    "FINAL_BODIPY_Potentials.csv",
    "neutral_results.csv",
    "reduced_opt_results.csv",
    "final_neutral_energies.csv",
    "dataset_physical_features.csv",
]

ORTHOGONAL_CORE = "F[B-]1(F)N2C=C([*:2])C=C2C([*:8])=C3C=C([*:6])C=[N+]13"
STERIC_CORE = "F[B-]1(F)N2C=CC([*:1])=C2C([*:8])=C3C([*:7])=CC=[N+]13"
PROBE_CORE = "F[B-]1(F)N2C([*:3])=C([*:2])C=C2C([*:8])=C3C=C([*:6])C([*:5])=[N+]13"

ORTHOGONAL_SUBSTITUENTS = {
    "H": "",
    "Me": "C",
    "tBu": "C(C)(C)C",
    "Ph": "C9=CC=CC=C9",
    "F": "F",
    "Cl": "Cl",
    "CN": "C#N",
    "CF3": "C(F)(F)F",
    "OMe": "OC",
    "NMe2": "N(C)C",
}

STERIC_SUBSTITUENTS = {
    "H": "[H]",
    "Me": "-C",
    "iPr": "-C(C)C",
    "tBu": "-C(C)(C)C",
    "Ph": "-C9=CC=CC=C9",
    "Mesityl": "-C9=C(C)C=C(C)C=C9C",
    "CF3": "-C(F)(F)F",
    "Cyclohexyl": "-C9CCCCC9",
}

PROBE_MESO = {
    "COOPh": "-OC(=O)C9=CC=CC=C9",
    "COOPhNO2": "-OC(=O)C9=CC=C([N+](=O)[O-])C=C9",
    "COOPhN3": "-OC(=O)C9=CC=C(N=[N+]=[N-])C=C9",
}

PROBE_35 = {
    "Styryl_H": "-C=CC9=CC=CC=C9",
    "Styryl_OMe": "-C=CC9=CC=C(OC)C=C9",
    "Styryl_CF3": "-C=CC9=CC=C(C(F)(F)F)C=C9",
    "Styryl_NMe2": "-C=CC9=CC=C(N(C)C)C=C9",
}

PROBE_26 = {
    "H": "[H]",
    "F": "-F",
    "Cl": "-Cl",
    "Me": "-C",
    "OMe": "-OC",
}


@dataclass
class ImportRecord:
    basename: str
    family: str
    smiles_cano: str
    potential_absolute_v: float
    potential_agagcl_v: float
    source_neutral_spe: str
    source_reduced_spe: str
    used_rescue_reduced_spe: bool
    source_gjf: str
    imported_neutral_log: str
    imported_reduced_log: str
    imported_gjf: str


def _canonicalize_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        raise ValueError(f"Failed to parse generated SMILES: {smiles}")
    Chem.SanitizeMol(
        mol,
        sanitizeOps=(
            Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
        ),
    )
    return Chem.MolToSmiles(mol, canonical=True)


def _build_symmetric_smiles(core: str, meso: str, sym: str) -> str:
    smiles = core
    meso_r = ORTHOGONAL_SUBSTITUENTS[meso]
    sym_r = ORTHOGONAL_SUBSTITUENTS[sym]
    smiles = smiles.replace("([*:8])", "") if meso == "H" else smiles.replace("[*:8]", meso_r)
    smiles = smiles.replace("([*:2])", "") if sym == "H" else smiles.replace("[*:2]", sym_r)
    smiles = smiles.replace("([*:6])", "") if sym == "H" else smiles.replace("[*:6]", sym_r)
    return smiles


def _build_dpa_smiles(meso: str, donor: str, acceptor: str) -> str:
    smiles = ORTHOGONAL_CORE
    meso_r = ORTHOGONAL_SUBSTITUENTS[meso]
    donor_r = ORTHOGONAL_SUBSTITUENTS[donor]
    acceptor_r = ORTHOGONAL_SUBSTITUENTS[acceptor]
    smiles = smiles.replace("([*:8])", "") if meso == "H" else smiles.replace("[*:8]", meso_r)
    smiles = smiles.replace("([*:2])", "") if donor == "H" else smiles.replace("[*:2]", donor_r)
    smiles = smiles.replace("([*:6])", "") if acceptor == "H" else smiles.replace("[*:6]", acceptor_r)
    return smiles


def _build_steric_smiles(meso: str, sym_17: str) -> str:
    smiles = STERIC_CORE
    smiles = smiles.replace("[*:8]", STERIC_SUBSTITUENTS[meso])
    smiles = smiles.replace("[*:1]", STERIC_SUBSTITUENTS[sym_17])
    smiles = smiles.replace("[*:7]", STERIC_SUBSTITUENTS[sym_17])
    return smiles


def _build_probe_smiles(meso: str, sym_35: str, sym_26: str) -> str:
    smiles = PROBE_CORE
    smiles = smiles.replace("[*:8]", PROBE_MESO[meso])
    smiles = smiles.replace("[*:3]", PROBE_35[sym_35])
    smiles = smiles.replace("[*:5]", PROBE_35[sym_35])
    smiles = smiles.replace("[*:2]", PROBE_26[sym_26])
    smiles = smiles.replace("[*:6]", PROBE_26[sym_26])
    return smiles


def smiles_from_basename(basename: str) -> tuple[str, str]:
    if match := re.fullmatch(r"mol_(\d+)_meso_([^_]+)_26_([^_]+)", basename):
        _, meso, sym = match.groups()
        return "orthogonal", _canonicalize_smiles(_build_symmetric_smiles(ORTHOGONAL_CORE, meso, sym))

    if match := re.fullmatch(r"mol_steric_(\d+)_meso_([^_]+)_17_([^_]+)", basename):
        _, meso, sym_17 = match.groups()
        return "steric", _canonicalize_smiles(_build_steric_smiles(meso, sym_17))

    if match := re.fullmatch(r"mol_DPA_(\d+)_meso_([^_]+)_2_([^_]+)_6_([^_]+)", basename):
        _, meso, donor, acceptor = match.groups()
        return "DPA", _canonicalize_smiles(_build_dpa_smiles(meso, donor, acceptor))

    if match := re.fullmatch(
        r"mol_probe_(\d+)_meso_([^_]+)_35_([^_]+(?:_[^_]+)?)_26_([^_]+)",
        basename,
    ):
        _, meso, sym_35, sym_26 = match.groups()
        return "probe", _canonicalize_smiles(_build_probe_smiles(meso, sym_35, sym_26))

    raise ValueError(f"Unsupported basename pattern: {basename}")


def _copy_if_needed(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _build_log_index(log_root: Path) -> dict[str, Path]:
    return {path.name: path for path in log_root.rglob("*.log")}


def _build_gjf_index(root: Path) -> dict[str, Path]:
    return {path.name: path for path in root.rglob("*.gjf")}


def _resolve_sources(basename: str, log_index: dict[str, Path], gjf_index: dict[str, Path]) -> tuple[Path, Path, bool, Path]:
    neutral_name = f"{basename}_spe.log"
    reduced_candidates = [f"{basename}_red_spe.log", f"{basename}_red_rescue_spe.log"]
    gjf_name = f"{basename}.gjf"

    if neutral_name not in log_index:
        raise FileNotFoundError(f"Missing neutral SPE log for {basename}")

    reduced_name = next((name for name in reduced_candidates if name in log_index), None)
    if reduced_name is None:
        raise FileNotFoundError(f"Missing reduced SPE log for {basename}")

    if gjf_name not in gjf_index:
        raise FileNotFoundError(f"Missing initial GJF for {basename}")

    return (
        log_index[neutral_name],
        log_index[reduced_name],
        reduced_name.endswith("_red_rescue_spe.log"),
        gjf_index[gjf_name],
    )


def _upsert_metadata(metadata_csv: Path, new_rows: list[dict]) -> pd.DataFrame:
    existing = pd.read_csv(metadata_csv)
    expected_cols = [
        "smiles_cano",
        "MOLECULEID",
        "Absorbance maximum wavelength",
        "E_AgAgCl_V",
    ]
    for col in expected_cols:
        if col not in existing.columns:
            existing[col] = None

    incoming = pd.DataFrame(new_rows, columns=expected_cols)
    combined = pd.concat([existing, incoming], ignore_index=True)
    combined = combined.drop_duplicates(subset=["MOLECULEID"], keep="last")
    combined = combined[expected_cols]
    combined.to_csv(metadata_csv, index=False)
    return combined


def import_bdp_ml(
    bdp_ml_root: Path,
    project_root: Path,
    offset_v: float = ABS_TO_AG_AGCL_OFFSET,
    copy_result_files: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    result_dir = bdp_ml_root / "result"
    final_csv = result_dir / "FINAL_BODIPY_Potentials.csv"
    final_df = pd.read_csv(final_csv)

    import_root = project_root / "data" / "imports" / "bdp_ml"
    source_csv_dir = import_root / "source_csv"
    gjf_dir = import_root / "gjf" / "neutral"
    raw_dft_dir = project_root / "data" / "raw_DFT"
    metadata_csv = project_root / "data" / "data.csv"
    manifest_csv = import_root / "import_manifest.csv"

    import_root.mkdir(parents=True, exist_ok=True)
    source_csv_dir.mkdir(parents=True, exist_ok=True)
    gjf_dir.mkdir(parents=True, exist_ok=True)

    if copy_result_files:
        for filename in RESULT_FILES:
            source = result_dir / filename
            if source.exists():
                _copy_if_needed(source, source_csv_dir / filename)

    log_index = _build_log_index(bdp_ml_root / "logs")
    gjf_index = _build_gjf_index(bdp_ml_root)

    manifest_rows: list[ImportRecord] = []
    metadata_rows: list[dict] = []

    for row in final_df.itertuples(index=False):
        basename = row.Basename
        family, smiles = smiles_from_basename(basename)
        potential_agagcl = round(float(row.Potential_V) - offset_v, 6)
        neutral_spe, reduced_spe, used_rescue, gjf_path = _resolve_sources(
            basename, log_index, gjf_index
        )

        imported_neutral = raw_dft_dir / f"{basename}_sp.log"
        imported_reduced = raw_dft_dir / f"{basename}_reduced_sp.log"
        imported_gjf = gjf_dir / f"{basename}.gjf"

        _copy_if_needed(neutral_spe, imported_neutral)
        _copy_if_needed(reduced_spe, imported_reduced)
        _copy_if_needed(gjf_path, imported_gjf)

        manifest_rows.append(
            ImportRecord(
                basename=basename,
                family=family,
                smiles_cano=smiles,
                potential_absolute_v=round(float(row.Potential_V), 6),
                potential_agagcl_v=potential_agagcl,
                source_neutral_spe=str(neutral_spe),
                source_reduced_spe=str(reduced_spe),
                used_rescue_reduced_spe=used_rescue,
                source_gjf=str(gjf_path),
                imported_neutral_log=str(imported_neutral.relative_to(project_root)),
                imported_reduced_log=str(imported_reduced.relative_to(project_root)),
                imported_gjf=str(imported_gjf.relative_to(project_root)),
            )
        )

        metadata_rows.append(
            {
                "smiles_cano": smiles,
                "MOLECULEID": basename,
                "Absorbance maximum wavelength": None,
                "E_AgAgCl_V": potential_agagcl,
            }
        )

    manifest_df = pd.DataFrame([record.__dict__ for record in manifest_rows])
    manifest_df.to_csv(manifest_csv, index=False)
    metadata_df = _upsert_metadata(metadata_csv, metadata_rows)
    return manifest_df, metadata_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import completed BDP-ML molecules into FluoroLogic."
    )
    parser.add_argument(
        "--bdp-ml-root",
        type=Path,
        default=Path.home() / "Desktop" / "BDP-ML",
        help="Path to the BDP-ML workspace.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Path to the FluoroLogic project root.",
    )
    parser.add_argument(
        "--offset-v",
        type=float,
        default=ABS_TO_AG_AGCL_OFFSET,
        help="Absolute-to-Ag/AgCl potential offset in volts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_df, metadata_df = import_bdp_ml(
        bdp_ml_root=args.bdp_ml_root.resolve(),
        project_root=args.project_root.resolve(),
        offset_v=args.offset_v,
    )
    print(
        f"Imported {len(manifest_df)} BDP-ML molecules into {args.project_root.resolve()}"
    )
    print(
        f"Updated metadata table now contains {len(metadata_df)} molecules total."
    )
    print(
        f"Rescue reduced SPE used for {int(manifest_df['used_rescue_reduced_spe'].sum())} molecules."
    )


if __name__ == "__main__":
    main()
