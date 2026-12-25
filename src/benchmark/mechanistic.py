from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import rdMolDescriptors

from src.benchmark.data import DEFAULT_ID_COL, DEFAULT_SMILES_COL, load_structured_json_records
from src.tools.electronic import HammettCalculator
from src.utils.chem_utils import BodipyScaffoldMatcher, BodipyStericAnalyzer


SUBSTITUENT_TYPES = ["meso", "meso_flanking", "alpha", "beta", "nitrogen"]
FUNCTIONAL_GROUP_SMARTS = {
    "fg_nitro_count": "[N+](=O)[O-]",
    "fg_cyano_count": "C#N",
    "fg_halogen_count": "[F,Cl,Br,I]",
    "fg_trifluoromethyl_count": "C(F)(F)F",
    "fg_carbonyl_count": "[CX3]=[OX1]",
    "fg_ester_count": "[CX3](=O)[OX2H0][#6]",
    "fg_amide_count": "[NX3][CX3](=[OX1])[#6]",
    "fg_sulfonyl_count": "S(=O)(=O)",
    "fg_alkoxy_count": "[OX2][#6]",
    "fg_aryl_count": "a1aaaaa1",
    "fg_heteroaryl_count": "[a;r6;$([n,o,s])]",
    "fg_alkynyl_count": "C#C",
    "fg_vinyl_count": "C=C",
}
CONFORMER_STATS = [
    "core_rmsd",
    "max_out_of_plane",
    "mass_asymmetry",
    "meso_dihedral",
    "max_height_overall",
    "max_height_meso_flanking",
    "max_height_beta",
    "max_height_alpha",
    "min_dist_meso_flanking",
    "min_dist_beta",
    "min_dist_alpha",
    "max_conjugation_length",
    "total_conjugation_length",
    "max_beta_dihedral",
    "avg_beta_dihedral",
]
SAFE_MECHANISTIC_COLUMNS = [
    "is_bodipy_match",
    "lowcost_embed_success",
    "lowcost_num_conformers",
    "lowcost_energy_min",
    "lowcost_energy_span",
    "meso_connection_hydrogen",
    "meso_connection_alkyl",
    "meso_connection_aryl",
    "meso_connection_conjugated",
    "meso_connection_alkynyl",
    "meso_connection_heteroatom",
    "count_meso",
    "count_meso_flanking",
    "count_alpha",
    "count_beta",
    "count_nitrogen",
    "count_total_substituents",
    "sigma_meso",
    "sigma_meso_flanking",
    "sigma_alpha",
    "sigma_beta",
    "sigma_nitrogen",
    "hammett_total_sigma",
    "hammett_meso_sigma",
    "hammett_sigma_count",
    "subst_avg_heavy_atoms",
    "subst_max_heavy_atoms",
    "subst_avg_hetero_atoms",
    "subst_avg_rotatable_bonds",
    "subst_avg_ring_count",
    "subst_avg_aromatic_ring_count",
    "subst_avg_tpsa",
    "subst_avg_logp",
    "subst_max_heavy_atoms_site_meso",
    "subst_max_heavy_atoms_site_alpha",
    "subst_max_heavy_atoms_site_beta",
    "subst_max_heavy_atoms_site_meso_flanking",
    *FUNCTIONAL_GROUP_SMARTS.keys(),
]
for _metric in CONFORMER_STATS:
    SAFE_MECHANISTIC_COLUMNS.extend(
        [
            f"lowcost_{_metric}_mean",
            f"lowcost_{_metric}_std",
            f"lowcost_{_metric}_min",
            f"lowcost_{_metric}_max",
        ]
    )
ORACLE_MECHANISTIC_COLUMNS = [
    "core_rmsd",
    "max_out_of_plane",
    "mass_asymmetry",
    "left_mass",
    "right_mass",
    "meso_dihedral",
    "max_height_overall",
    "max_height_meso_flanking",
    "max_height_beta",
    "max_height_alpha",
    "min_dist_meso_flanking",
    "min_dist_beta",
    "min_dist_alpha",
    "max_conjugation_length",
    "total_conjugation_length",
    "max_beta_dihedral",
    "avg_beta_dihedral",
    "delta_energy_ev",
    "delta_dihedral",
    "delta_rmsd",
    "delta_max_height",
]


def _safe_nested(mapping: dict | None, *keys):
    value = mapping or {}
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
        if value is None:
            return None
    return value


def _count_non_h_substituents(record: dict) -> dict[str, float]:
    counts = defaultdict(float)
    substituents = record.get("substituents") or {}
    for _, sub_list in substituents.items():
        for sub in sub_list:
            sub_type = sub.get("type", "unknown")
            smiles = sub.get("smiles")
            if smiles and smiles != "[H]":
                counts[f"count_{sub_type}"] += 1.0
    counts["count_total_substituents"] = float(sum(v for k, v in counts.items() if k.startswith("count_")))
    return counts


def _count_non_h_substituents_from_detailed(substituents_detailed: dict) -> dict[str, float]:
    counts = defaultdict(float)
    for _, sub_list in substituents_detailed.items():
        for sub in sub_list:
            smiles = sub.get("smiles")
            if smiles and smiles != "[H]":
                counts[f"count_{sub.get('type', 'unknown')}"] += 1.0
    counts["count_total_substituents"] = float(sum(v for k, v in counts.items() if k.startswith("count_")))
    return counts


def _calc_hammett_features(record: dict, calculator: HammettCalculator) -> dict[str, float]:
    substituents = record.get("substituents") or {}
    total_sigma = 0.0
    meso_sigma = 0.0
    sigma_count = 0.0
    for _, sub_list in substituents.items():
        for sub in sub_list:
            smiles = sub.get("smiles")
            if not smiles or smiles == "[H]":
                continue
            result = calculator.get_sigma(smiles, position="para")
            sigma = result.get("sigma")
            if sigma is None:
                continue
            sigma = float(sigma)
            total_sigma += sigma
            sigma_count += 1.0
            if sub.get("type") == "meso":
                meso_sigma += sigma
    return {
        "hammett_total_sigma": total_sigma,
        "hammett_meso_sigma": meso_sigma,
        "hammett_sigma_count": sigma_count,
    }


def _calc_hammett_features_from_detailed(substituents_detailed: dict, calculator: HammettCalculator) -> dict[str, float]:
    total_sigma = 0.0
    meso_sigma = 0.0
    sigma_count = 0.0
    site_sums = defaultdict(float)
    for _, sub_list in substituents_detailed.items():
        for sub in sub_list:
            smiles = sub.get("smiles")
            sub_type = sub.get("type", "unknown")
            if not smiles or smiles == "[H]" or sub_type == "boron_fragment":
                continue
            result = calculator.get_sigma(smiles, position="para")
            sigma = result.get("sigma")
            if sigma is None:
                continue
            sigma = float(sigma)
            total_sigma += sigma
            sigma_count += 1.0
            site_sums[f"sigma_{sub_type}"] += sigma
            if sub_type == "meso":
                meso_sigma += sigma
    return {
        "sigma_meso": site_sums["sigma_meso"],
        "sigma_meso_flanking": site_sums["sigma_meso_flanking"],
        "sigma_alpha": site_sums["sigma_alpha"],
        "sigma_beta": site_sums["sigma_beta"],
        "sigma_nitrogen": site_sums["sigma_nitrogen"],
        "hammett_total_sigma": total_sigma,
        "hammett_meso_sigma": meso_sigma,
        "hammett_sigma_count": sigma_count,
    }


def _fragment_feature_stats(substituents_detailed: dict) -> dict[str, float]:
    compiled_patterns = {
        name: Chem.MolFromSmarts(smarts)
        for name, smarts in FUNCTIONAL_GROUP_SMARTS.items()
    }
    values = defaultdict(list)
    site_max = defaultdict(float)
    fg_counts = {name: 0.0 for name in FUNCTIONAL_GROUP_SMARTS}

    for _, sub_list in substituents_detailed.items():
        for sub in sub_list:
            smiles = sub.get("smiles")
            sub_type = sub.get("type", "unknown")
            if not smiles or smiles == "[H]" or sub_type == "boron_fragment":
                continue
            frag = Chem.MolFromSmiles(smiles)
            if frag is None:
                continue

            heavy_atoms = float(frag.GetNumHeavyAtoms())
            hetero_atoms = float(sum(1 for atom in frag.GetAtoms() if atom.GetAtomicNum() not in [1, 6]))
            rot_bonds = float(rdMolDescriptors.CalcNumRotatableBonds(frag))
            ring_count = float(rdMolDescriptors.CalcNumRings(frag))
            aromatic_ring_count = float(rdMolDescriptors.CalcNumAromaticRings(frag))
            tpsa = float(rdMolDescriptors.CalcTPSA(frag))
            logp = float(rdMolDescriptors.CalcCrippenDescriptors(frag)[0])

            values["heavy_atoms"].append(heavy_atoms)
            values["hetero_atoms"].append(hetero_atoms)
            values["rotatable_bonds"].append(rot_bonds)
            values["ring_count"].append(ring_count)
            values["aromatic_ring_count"].append(aromatic_ring_count)
            values["tpsa"].append(tpsa)
            values["logp"].append(logp)
            site_max[f"subst_max_heavy_atoms_site_{sub_type}"] = max(
                site_max[f"subst_max_heavy_atoms_site_{sub_type}"],
                heavy_atoms,
            )

            for fg_name, pattern in compiled_patterns.items():
                if pattern is None:
                    continue
                fg_counts[fg_name] += float(len(frag.GetSubstructMatches(pattern)))

    return {
        "subst_avg_heavy_atoms": float(np.mean(values["heavy_atoms"])) if values["heavy_atoms"] else 0.0,
        "subst_max_heavy_atoms": float(np.max(values["heavy_atoms"])) if values["heavy_atoms"] else 0.0,
        "subst_avg_hetero_atoms": float(np.mean(values["hetero_atoms"])) if values["hetero_atoms"] else 0.0,
        "subst_avg_rotatable_bonds": float(np.mean(values["rotatable_bonds"])) if values["rotatable_bonds"] else 0.0,
        "subst_avg_ring_count": float(np.mean(values["ring_count"])) if values["ring_count"] else 0.0,
        "subst_avg_aromatic_ring_count": float(np.mean(values["aromatic_ring_count"])) if values["aromatic_ring_count"] else 0.0,
        "subst_avg_tpsa": float(np.mean(values["tpsa"])) if values["tpsa"] else 0.0,
        "subst_avg_logp": float(np.mean(values["logp"])) if values["logp"] else 0.0,
        "subst_max_heavy_atoms_site_meso": site_max["subst_max_heavy_atoms_site_meso"],
        "subst_max_heavy_atoms_site_alpha": site_max["subst_max_heavy_atoms_site_alpha"],
        "subst_max_heavy_atoms_site_beta": site_max["subst_max_heavy_atoms_site_beta"],
        "subst_max_heavy_atoms_site_meso_flanking": site_max["subst_max_heavy_atoms_site_meso_flanking"],
        **fg_counts,
    }


def _build_lowcost_3d_mol(smiles: str, num_confs: int = 6):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, []
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.pruneRmsThresh = 0.35
    try:
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, params=params))
        if not conf_ids:
            return mol, []
        mmff_props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
        energies = []
        for conf_id in conf_ids:
            try:
                if mmff_props is not None:
                    ff = AllChem.MMFFGetMoleculeForceField(mol, mmff_props, confId=conf_id)
                    if ff is not None:
                        ff.Minimize(maxIts=500)
                        energies.append((conf_id, float(ff.CalcEnergy())))
                        continue
            except Exception:
                pass
            energies.append((conf_id, float("nan")))
        return mol, energies
    except Exception:
        return mol, []


def _one_hot_meso_connection(connection_type: str | None) -> dict[str, float]:
    categories = ["hydrogen", "alkyl", "aryl", "conjugated", "alkynyl", "heteroatom"]
    return {
        f"meso_connection_{category}": float(connection_type == category)
        for category in categories
    }


def _compute_safe_features_from_smiles(smiles: str, calculator: HammettCalculator) -> dict[str, float]:
    base = {column: np.nan for column in SAFE_MECHANISTIC_COLUMNS}
    for column in SAFE_MECHANISTIC_COLUMNS:
        if (
            column.startswith("meso_connection_")
            or column.startswith("count_")
            or column.startswith("sigma_")
            or column.startswith("hammett_")
            or column.startswith("subst_")
            or column.startswith("fg_")
            or column in {"is_bodipy_match", "lowcost_embed_success", "lowcost_num_conformers", "lowcost_energy_span"}
        ):
            base[column] = 0.0
    mol, conf_energies = _build_lowcost_3d_mol(smiles)
    if mol is None:
        return base

    matcher = BodipyScaffoldMatcher()
    success, scaffold_info = matcher.analyze(mol)
    base["is_bodipy_match"] = float(success)
    base["lowcost_embed_success"] = float(len(conf_energies) > 0)
    base["lowcost_num_conformers"] = float(len(conf_energies))
    if not success or not scaffold_info:
        return base

    meso_info = matcher.analyze_meso_structure(mol, scaffold_info) or {}
    base.update(_one_hot_meso_connection(meso_info.get("connection_type")))

    substituents_detailed = matcher.extract_substituents_detailed(mol, scaffold_info) or {}
    base.update(_count_non_h_substituents_from_detailed(substituents_detailed))
    base.update(_calc_hammett_features_from_detailed(substituents_detailed, calculator))
    base.update(_fragment_feature_stats(substituents_detailed))

    if not conf_energies:
        return base

    finite_energies = [energy for _, energy in conf_energies if np.isfinite(energy)]
    if finite_energies:
        base["lowcost_energy_min"] = float(np.min(finite_energies))
        base["lowcost_energy_span"] = float(np.max(finite_energies) - np.min(finite_energies))

    conformer_rows = []
    ranked_confs = sorted(conf_energies, key=lambda item: item[1] if np.isfinite(item[1]) else float("inf"))[:3]
    for conf_id, energy in ranked_confs:
        try:
            conf = mol.GetConformer(conf_id)
            conf_mol = Chem.Mol(mol)
            conf_mol.RemoveAllConformers()
            conf_mol.AddConformer(conf, assignId=True)

            matcher_local = BodipyScaffoldMatcher()
            success_local, scaffold_local = matcher_local.analyze(conf_mol)
            if not success_local or not scaffold_local:
                continue

            meso_local = matcher_local.analyze_meso_structure(conf_mol, scaffold_local) or {}
            subs_local = matcher_local.extract_substituents_detailed(conf_mol, scaffold_local) or {}
            analyzer = BodipyStericAnalyzer(conf_mol, scaffold_local)
            rmsd_info = analyzer.calc_core_rmsd()
            symmetry_info = analyzer.calc_symmetry_index()
            steric_heights = analyzer.calc_steric_heights(subs_local)
            proximal_distances = analyzer.calc_proximal_distances(subs_local)
            beta_dihedrals = analyzer.calc_beta_dihedrals(subs_local)
            conjugation_lengths = analyzer.calc_conjugation_lengths(subs_local)

            conformer_rows.append(
                {
                    "energy": energy,
                    "core_rmsd": rmsd_info.get("core_rmsd"),
                    "max_out_of_plane": rmsd_info.get("max_out_of_plane"),
                    "mass_asymmetry": symmetry_info.get("mass_asymmetry"),
                    "meso_dihedral": meso_local.get("dihedral_angle"),
                    "max_height_overall": steric_heights.get("max_height_overall"),
                    "max_height_meso_flanking": steric_heights.get("max_height_meso_flanking"),
                    "max_height_beta": steric_heights.get("max_height_beta"),
                    "max_height_alpha": steric_heights.get("max_height_alpha"),
                    "min_dist_meso_flanking": proximal_distances.get("min_dist_meso_flanking"),
                    "min_dist_beta": proximal_distances.get("min_dist_beta"),
                    "min_dist_alpha": proximal_distances.get("min_dist_alpha"),
                    "max_conjugation_length": conjugation_lengths.get("max_conjugation_length"),
                    "total_conjugation_length": conjugation_lengths.get("total_conjugation_length"),
                    "max_beta_dihedral": beta_dihedrals.get("max_beta_dihedral"),
                    "avg_beta_dihedral": beta_dihedrals.get("avg_beta_dihedral"),
                }
            )
        except Exception:
            continue

    if conformer_rows:
        conf_df = pd.DataFrame(conformer_rows)
        for metric in CONFORMER_STATS:
            series = pd.to_numeric(conf_df[metric], errors="coerce").dropna()
            if series.empty:
                continue
            base[f"lowcost_{metric}_mean"] = float(series.mean())
            base[f"lowcost_{metric}_std"] = float(series.std(ddof=0)) if len(series) > 1 else 0.0
            base[f"lowcost_{metric}_min"] = float(series.min())
            base[f"lowcost_{metric}_max"] = float(series.max())
    return base


def build_mechanistic_feature_frame(
    benchmark_frame: pd.DataFrame,
    data_path: str = "data",
) -> pd.DataFrame:
    raw_records = load_structured_json_records(data_path)
    calculator = HammettCalculator()

    by_id: dict[str, dict] = {}
    by_smiles: dict[str, dict] = {}
    for record in raw_records:
        record_id = record.get("id")
        record_smiles = record.get("smiles")
        if record_id:
            by_id[record_id] = record
        if record_smiles:
            by_smiles[record_smiles] = record

    rows = []
    for _, row in benchmark_frame.iterrows():
        record = by_id.get(row.get(DEFAULT_ID_COL)) or by_smiles.get(row.get(DEFAULT_SMILES_COL))
        safe_features = _compute_safe_features_from_smiles(row.get(DEFAULT_SMILES_COL), calculator)
        neutral_geom = _safe_nested(record, "states", "neutral", "geometry") or {}
        steric_heights = neutral_geom.get("steric_heights") or {}
        proximal_distances = neutral_geom.get("proximal_distances") or {}
        conjugation_lengths = neutral_geom.get("conjugation_lengths") or {}
        beta_dihedrals = neutral_geom.get("beta_dihedrals") or {}
        reorg = (record or {}).get("reorganization_metrics") or {}

        feature_row = {
            **safe_features,
            "core_rmsd": neutral_geom.get("core_rmsd"),
            "max_out_of_plane": neutral_geom.get("max_out_of_plane"),
            "mass_asymmetry": neutral_geom.get("mass_asymmetry"),
            "left_mass": neutral_geom.get("left_mass"),
            "right_mass": neutral_geom.get("right_mass"),
            "meso_dihedral": neutral_geom.get("meso_dihedral"),
            "max_height_overall": steric_heights.get("max_height_overall"),
            "max_height_meso_flanking": steric_heights.get("max_height_meso_flanking"),
            "max_height_beta": steric_heights.get("max_height_beta"),
            "max_height_alpha": steric_heights.get("max_height_alpha"),
            "min_dist_meso_flanking": proximal_distances.get("min_dist_meso_flanking"),
            "min_dist_beta": proximal_distances.get("min_dist_beta"),
            "min_dist_alpha": proximal_distances.get("min_dist_alpha"),
            "max_conjugation_length": conjugation_lengths.get("max_conjugation_length"),
            "total_conjugation_length": conjugation_lengths.get("total_conjugation_length"),
            "max_beta_dihedral": beta_dihedrals.get("max_beta_dihedral"),
            "avg_beta_dihedral": beta_dihedrals.get("avg_beta_dihedral"),
            "delta_energy_ev": reorg.get("delta_energy_ev"),
            "delta_dihedral": reorg.get("delta_dihedral"),
            "delta_rmsd": reorg.get("delta_rmsd"),
            "delta_max_height": reorg.get("delta_max_height"),
        }

        rows.append(feature_row)

    feature_df = pd.DataFrame(rows)
    for sub_type in SUBSTITUENT_TYPES:
        column = f"count_{sub_type}"
        if column not in feature_df.columns:
            feature_df[column] = np.nan
        sigma_column = f"sigma_{sub_type}"
        if sigma_column not in feature_df.columns:
            feature_df[sigma_column] = np.nan
    return feature_df


def get_mechanistic_feature_groups() -> dict[str, list[str]]:
    return {
        "mechanistic_safe": SAFE_MECHANISTIC_COLUMNS.copy(),
        "mechanistic_oracle": ORACLE_MECHANISTIC_COLUMNS.copy(),
        "mechanistic_full": SAFE_MECHANISTIC_COLUMNS.copy() + ORACLE_MECHANISTIC_COLUMNS.copy(),
    }
