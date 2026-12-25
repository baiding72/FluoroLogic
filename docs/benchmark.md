# Benchmark Pipeline

## What it does

This benchmark pipeline evaluates descriptor-based ML baselines for BODIPY reduction-potential prediction.

Current defaults:

- Data discovery: recursively scans `data/`
- Benchmark-ready tabular sources currently include:
  - `data/data.csv`
  - `data/benchmark_sources/*.csv`
  - `data/imports/*/import_manifest.csv`
- Structured JSON for oracle/mechanistic features is read from:
  - `data/processed/molecules.json`
- Provenance-only folders such as `data/imports/*/source_csv/` are skipped during benchmark tabular loading
- Feature family: RDKit 2D descriptors
- Split strategies:
  - `random` 5-fold CV
  - `scaffold` 5-fold GroupKFold using Murcko scaffolds
- Metrics:
  - `MAE`
  - `RMSE`
  - `R2`
  - `Spearman`

## Mechanistic feature layers

### `mechanistic_safe`

These are intended to approximate features that can be obtained from structure parsing or low-cost tools:

- topology / parsing status:
  - `is_bodipy_match`
  - `lowcost_embed_success`
  - `lowcost_num_conformers`
  - `lowcost_energy_min`
  - `lowcost_energy_span`
- meso connection typing:
  - `meso_connection_hydrogen`
  - `meso_connection_alkyl`
  - `meso_connection_aryl`
  - `meso_connection_conjugated`
  - `meso_connection_alkynyl`
  - `meso_connection_heteroatom`
- substituent counts:
  - `count_meso`
  - `count_meso_flanking`
  - `count_alpha`
  - `count_beta`
  - `count_nitrogen`
  - `count_total_substituents`
- site-wise Hammett summaries:
  - `sigma_meso`
  - `sigma_meso_flanking`
  - `sigma_alpha`
  - `sigma_beta`
  - `sigma_nitrogen`
- global Hammett summaries:
  - `hammett_total_sigma`
  - `hammett_meso_sigma`
  - `hammett_sigma_count`
- fragment-level substituent complexity:
  - `subst_avg_heavy_atoms`
  - `subst_max_heavy_atoms`
  - `subst_avg_hetero_atoms`
  - `subst_avg_rotatable_bonds`
  - `subst_avg_ring_count`
  - `subst_avg_aromatic_ring_count`
  - `subst_avg_tpsa`
  - `subst_avg_logp`
  - `subst_max_heavy_atoms_site_meso`
  - `subst_max_heavy_atoms_site_alpha`
  - `subst_max_heavy_atoms_site_beta`
  - `subst_max_heavy_atoms_site_meso_flanking`
- functional-group family counts:
  - `fg_nitro_count`
  - `fg_cyano_count`
  - `fg_halogen_count`
  - `fg_trifluoromethyl_count`
  - `fg_carbonyl_count`
  - `fg_ester_count`
  - `fg_amide_count`
  - `fg_sulfonyl_count`
  - `fg_alkoxy_count`
  - `fg_aryl_count`
  - `fg_heteroaryl_count`
  - `fg_alkynyl_count`
  - `fg_vinyl_count`
- low-cost multi-conformer geometry from `ETKDG + MMFF`:
  - for each metric, benchmark stores `mean / std / min / max` over low-energy conformers:
    - `core_rmsd`
    - `max_out_of_plane`
    - `mass_asymmetry`
    - `meso_dihedral`
    - `max_height_overall`
    - `max_height_meso_flanking`
    - `max_height_beta`
    - `max_height_alpha`
    - `min_dist_meso_flanking`
    - `min_dist_beta`
    - `min_dist_alpha`
    - `max_conjugation_length`
    - `total_conjugation_length`
    - `max_beta_dihedral`
    - `avg_beta_dihedral`

### `mechanistic_oracle`

These are upper-bound features extracted from structured post-processing and should be treated as oracle-style:

- neutral-geometry features:
  - `core_rmsd`
  - `max_out_of_plane`
  - `mass_asymmetry`
  - `left_mass`
  - `right_mass`
  - `meso_dihedral`
  - `max_height_overall`
  - `max_height_meso_flanking`
  - `max_height_beta`
  - `max_height_alpha`
  - `min_dist_meso_flanking`
  - `min_dist_beta`
  - `min_dist_alpha`
  - `max_conjugation_length`
  - `total_conjugation_length`
  - `max_beta_dihedral`
  - `avg_beta_dihedral`
- reorganization features:
  - `delta_energy_ev`
  - `delta_dihedral`
  - `delta_rmsd`
  - `delta_max_height`

### `mechanistic_full`

Union of `mechanistic_safe` and `mechanistic_oracle`.

## Important caveat

`mechanistic_oracle`, `mechanistic_full`, `hybrid_oracle`, and `hybrid_full` include post-DFT or
post-processing information from `molecules.json`.

These are useful for:

- upper-bound studies
- feature ablations
- understanding how much signal exists in structured chemistry annotations

But they should not be reported as deployment-ready performance for truly unseen molecules unless the
same information is available at inference time.

## How to run

```bash
python -m src.benchmark.run_benchmark --output-dir results/benchmark
```

## Extending with new molecules

Recommended workflow:

1. Put new benchmarkable samples under `data/benchmark_sources/`
2. Use either:
   - CSV with `smiles_cano`/`smiles` and `E_AgAgCl_V`/`dft_potential_csv_V`
   - CSV with `smiles_cano` and `potential_agagcl_v` such as an import manifest
   - JSON records with `smiles`, `id`, and `potential_info.dft_potential_csv_V`
3. Re-run the benchmark command

The loader will automatically:

- discover new source files
- ignore provenance-only source dumps that do not contain benchmark schema
- normalize schemas
- merge sources
- deduplicate by SMILES
- generate scaffold labels

## Outputs

The benchmark writes:

- `results/benchmark/fold_metrics.csv`
- `results/benchmark/summary_metrics.csv`
- `results/benchmark/run_metadata.json`

## Figure generation

Generate presentation-ready figures from a summary file with:

```bash
python -m src.benchmark.plot_benchmark \
  --summary-csv results/benchmark_v3/summary_metrics.csv \
  --output-dir results/benchmark_v3/figures
```

This will produce:

- `best_mae_by_feature_set.png`
- `best_r2_by_feature_set.png`
- `heatmaps_mae_r2.png`
- `best_model_by_feature_set.csv`

## Family-stratified analysis

To analyze how `legacy`, `orthogonal`, `DPA`, and `steric` subsets behave under the best benchmark models:

```bash
python -m src.benchmark.analyze_family_performance \
  --data-path data \
  --summary-csv results/benchmark_with_bdp_ml/summary_metrics.csv \
  --output-dir results/benchmark_with_bdp_ml/family_analysis
```

This will produce:

- `family_counts.csv`
- `family_metrics.csv`
- `family_improvement_vs_descriptor.csv`
- `sample_predictions.csv`
- `family_mae_by_split.png`
- `family_improvement_heatmap.png`
