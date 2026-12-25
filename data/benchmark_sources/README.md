# Benchmark Sources

Put new benchmarkable molecules into this folder and rerun:

```bash
python -m src.benchmark.run_benchmark
```

Supported source formats:

- CSV with columns:
  - `smiles_cano` or `smiles`
  - `E_AgAgCl_V` or `dft_potential_csv_V`
  - optional `MOLECULEID` or `id`
- JSON list of records with fields:
  - `smiles`
  - `id`
  - `potential_info.dft_potential_csv_V` or top-level `dft_potential_csv_V`

The benchmark loader will recursively discover all `*.csv` and `*.json` files in this folder,
merge them, deduplicate by SMILES, and generate scaffold labels automatically.

Current default practice:

- Keep your canonical benchmark CSV snapshots here.
- If you have processed FluoroLogic records, you can also drop a `molecules.json`-style file here.
