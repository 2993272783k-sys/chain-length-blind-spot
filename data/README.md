# Data

`data/processed/` contains the curated, analysis-ready CSV files used by the code in this repository. These files are included so that the main experiments, q-RASAR audit, and figures can be reproduced without downloading the raw third-party datasets.

The raw files are **not** redistributed here because of their size and upstream terms. To rebuild `data/processed/` from source:

## 1. OPERA endpoints

Download the US EPA OPERA S1 archive:

<https://gaftp.epa.gov/COMPTOX/NCCT_Publication_Data/Williams_A/Opera_Model_Paper/S1.zip>

Extract it so that each endpoint has its own directory under `data/opera/extracted/`, for example:

```text
data/opera/extracted/
  OPERA_LogP/
    TR_LogP_*.sdf
    TST_LogP_*.sdf
  OPERA_WS/
  OPERA_VP/
  OPERA_BP/
  OPERA_MP/
  OPERA_RBioDeg/
```

## 2. BCF data

Clone the FF-DMPNN BCF predictor repository:

```bash
git clone https://github.com/yaozhao9529/FF-DMPNN_BCFpredictor.git data/bcf/repo
```

The curation script expects:

```text
data/bcf/repo/data/BCF_model_dataset.csv
data/bcf/repo/data/External_dataset.csv
```

## 3. EnviroTox data

Clone the EnviroTox repository:

```bash
git clone https://github.com/poissonconsulting/envirotox.git data/envirotox/repo
```

The curation script expects:

```text
data/envirotox/repo/data-raw/envirotox.xlsx
```

## 4. Rebuild the curated files

From the repository root:

```bash
python src/data_prep.py
```

This writes the CSV files to `data/processed/` and the curation log to `results/curation_audit.csv`.

## Included processed files

The `data/processed/` directory contains the 10 analysis-ready benchmarks used in the manuscript:

- `OPERA_LogP.csv`
- `OPERA_WS.csv`
- `OPERA_VP.csv`
- `OPERA_BP.csv`
- `OPERA_MP.csv`
- `OPERA_RBioDeg.csv`
- `BCF_Curated.csv`
- `EnviroTox_FISH.csv`
- `EnviroTox_INVERT.csv`
- `EnviroTox_GHS_Min.csv`
