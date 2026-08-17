# Setup

This project uses a local virtual environment so notebooks, scripts, the API,
and the dashboard run with the same package versions.

## Create the environment

If `python` is not available in PowerShell, use the bundled Codex Python:

```powershell
& "C:\Users\ahnuc\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\activate
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Register the VS Code/Jupyter kernel:

```powershell
python -m ipykernel install --user --name nyc311-wfp --display-name "NYC311 WFP"
```

In VS Code, select the notebook kernel named `NYC311 WFP`.

## Notes

- Raw and processed data files are intentionally ignored by Git.
- The 15+ GB NYC311 source CSV stays outside the repository.
- `requirements.txt` uses version ranges that support Python 3.12.

## Train and Save the Best Model

After notebooks 03-06 have created `data/processed/nyc311_model/`, retrain and
save the best tree model locally:

```powershell
python scripts/train_best_model.py
```

The model artifact is saved to:

```text
artifacts/nyc311_wfp_demand_model.joblib
```

## Docker Training

Build the project image:

```powershell
docker compose build train-model
```

Run training inside Docker while saving outputs back to the local project folder:

```powershell
docker compose run --rm train-model
```

The compose service mounts the project folder into `/app`, so updated reports and
the saved model artifact appear in the same local `reports/` and `artifacts/`
folders.
