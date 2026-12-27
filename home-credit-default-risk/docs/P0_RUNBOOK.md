# P0 Runbook — Local Bootstrap

This runbook takes the project from a Git checkout to a verified local data manifest. It does not start model training.

## 1. Get the project branch

If the pull request has not yet been merged, check out bootstrap/p0-foundation. Otherwise use main.

## 2. Create the environment (Windows PowerShell)

From the home-credit-default-risk directory:

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"

If PowerShell blocks activation, use the Python executable directly at .venv\Scripts\python.exe or follow your local execution-policy rules. Do not weaken machine-wide security settings just for this project.

## 3. Download the official files

Follow DATA_DOWNLOAD.md. Place the ten expected CSV files under data/raw/original/.

## 4. Generate the local manifest

python -m hcdr.data_audit --data-dir data/raw/original --output data/manifest.local.yaml

Expected completion:
- ten files metadata-audited;
- no expected file marked MISSING;
- SHA-256 populated for every source file;
- row and column counts populated;
- inferred schema recorded;
- one aggregate data_version generated.

The manifest is ignored by Git because it may contain machine-specific paths. Share a copy through the project conversation if it needs review; do not force-add it to Git.

## 5. Run project checks

pytest
ruff check src tests

## 6. P0 review package

Before requesting P0 sign-off, provide:
- Python version and operating system;
- command output from the metadata audit;
- manifest summary (file names, sizes, hashes, row/column counts);
- pytest and Ruff results;
- available disk space and observed peak memory;
- any missing file, parsing warning, or unexpected count.

Do not send Kaggle API credentials or kaggle.json.

## 7. Exit condition

P0 passes when the repository can be installed from a clean checkout, tests and lint pass, all expected source files are present locally, the metadata manifest is generated, and no raw data or credentials are tracked by Git.

P1 begins only after the P0 review package is checked.
