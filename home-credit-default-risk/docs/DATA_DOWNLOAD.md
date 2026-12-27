# Official Data Download Guide

## 1. Source

Download only from the official Kaggle competition data page:

https://www.kaggle.com/competitions/home-credit-default-risk/data

The account must have accepted the competition's rules/terms before downloading. Review the current competition rules and data terms before use or redistribution.

## 2. Expected local layout

Extract the ten expected CSV files into:

data/raw/original/

Do not rename source files unless the rename is recorded in the manifest and configuration. Keep the original downloaded archive separately under data/raw/download/ if disk space permits.

## 3. Browser download

1. Open the official Data page.
2. Download the competition archive.
3. Extract its CSV files into data/raw/original/.
4. Confirm that all expected files listed in the project README are present.

## 4. Kaggle CLI on Windows PowerShell

Install the CLI in the active project environment if it is not already installed:

python -m pip install kaggle

Configure the Kaggle API credential using the official Kaggle account settings. Keep kaggle.json outside the repository, normally under the user's profile directory. Never paste the token into source code, notebooks, chat logs, or Git.

From the home-credit-default-risk project directory:

New-Item -ItemType Directory -Force -Path data/raw/download, data/raw/original

kaggle competitions download -c home-credit-default-risk -p data/raw/download

Expand-Archive -Path .\data\raw\download\home-credit-default-risk.zip -DestinationPath .\data\raw\original -Force

If the archive filename differs, inspect the downloaded filename and adjust the extraction command. Do not assume the extraction succeeded; verify all expected files.

## 5. Generate metadata manifest

After extraction, run:

python -m hcdr.data_audit --data-dir data/raw/original --output data/manifest.local.yaml

The command records:
- filename and relative path;
- byte size;
- SHA-256;
- row and column counts;
- inferred schema;
- local Python, operating-system, and Polars versions.

It does not perform the full P1 data-quality audit. A successful metadata scan is not a P1 approval.

## 6. Security and Git checks

Before committing anything, run:

git status --short

Confirm that no CSV, ZIP, kaggle.json, API token, local manifest, model, or row-level prediction is staged. Raw and intermediate data paths are ignored by the repository.

## 7. Troubleshooting

- HTTP 403 or permission errors: revisit the official competition page and confirm the account accepted the rules.
- Missing kaggle.json: reconfigure the CLI credential using Kaggle's official instructions.
- Missing CSVs: inspect the archive contents and extraction destination.
- Out-of-memory during later analysis: do not load all tables into Pandas; use the planned lazy/streaming Polars or DuckDB workflow.
