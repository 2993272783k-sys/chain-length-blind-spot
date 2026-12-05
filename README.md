# The Chain-Length Blind Spot

Code and derived data for the manuscript:

> **The Chain-Length Blind Spot: Auditing Binary Fingerprint Degeneracy and Read-Across Failure Across Homologous Environmental Contaminants**
>
> Haobo Kui, College of Chemistry and Chemical Engineering, Harbin Normal University

This repository contains the analysis code, curated analysis-ready datasets, result tables, and publication figures needed to reproduce the numerical results and figures in the manuscript. Raw third-party datasets are not redistributed; download instructions are in [`data/README.md`](data/README.md).

## What is included

- `src/` — data curation, main experiments, q-RASAR audit, figure generation, and graphical abstract
- `data/processed/` — curated analysis-ready CSV files for the 10 benchmarks
- `results/` — result tables and per-dataset leave-one-out predictions
- `figures/` — 300 dpi PNG and vector PDF versions of Figs. 1–5 and the graphical abstract
- `requirements.txt`, `environment.yml` — Python dependencies

The manuscript itself is not included while it is under review.

## Reproduce

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python src/run_main_experiments.py
python src/run_qrasar_audit.py
python src/run_grouped_qrasar.py
python src/make_figures.py
python src/make_graphical_abstract.py
```

`run_main_experiments.py` uses the curated files in `data/processed/` and writes tables and predictions to `results/`. `run_qrasar_audit.py` performs the random-fold q-RASAR audit, while `run_grouped_qrasar.py` performs the formula-homology-grouped five-fold sensitivity analysis. `make_figures.py` reads those tables and writes `figures/`.

To rebuild `data/processed/` from the raw public data, follow [`data/README.md`](data/README.md) and run:

```bash
python src/data_prep.py
```

## Data sources

- US EPA OPERA S1 archive: <https://gaftp.epa.gov/COMPTOX/NCCT_Publication_Data/Williams_A/Opera_Model_Paper/S1.zip>
- HESI EnviroTox: <https://github.com/poissonconsulting/envirotox>
- FF-DMPNN BCF predictor data: <https://github.com/yaozhao9529/FF-DMPNN_BCFpredictor>

Please cite the original data providers in addition to the manuscript.

## Citation

If you use this code or derived data, please cite the accompanying manuscript. The archived release is available at <https://doi.org/10.5281/zenodo.24771366> (version 1.0.0).

## License

Code: MIT (see [`LICENSE`](LICENSE)). Derived data in `data/processed/` and `results/`: CC BY 4.0, subject to the terms of the original data providers. Raw third-party data are not redistributed.

## Contact

Haobo Kui — 2993272783@qq.com  
College of Chemistry and Chemical Engineering, Harbin Normal University, Harbin 150025, China
