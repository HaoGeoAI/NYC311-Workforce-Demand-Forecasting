# Production Pipeline

This project starts with notebooks for exploration, then promotes the selected LightGBM model into reusable production code.

## Pipeline Flow

```text
raw NYC311 data
-> 00 extract scoped data and time split
-> 01 clean request-level records
-> 02 EDA and leakage checks
-> 03 create hourly borough feature table
-> 04-06 compare baselines and models
-> 07 tune selected LightGBM
-> 08 explainability and error analysis
-> 09 final holdout evaluation
-> scripts/train_final_lightgbm.py
-> artifacts/nyc311_wfp_final_lightgbm_model.joblib
-> batch scoring or FastAPI scoring
```

## Production Commands

Train the final tuned model:

```powershell
python scripts/train_final_lightgbm.py
```

Batch score feature rows:

```powershell
python scripts/batch_predict.py --input data/processed/nyc311_model/holdout_untouched.csv --output reports/nyc311/models/holdout_batch_scored.csv
```

Run the API locally:

```powershell
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

Build and run with Docker:

```powershell
docker compose build train-model
docker compose run --rm train-model
docker compose up api
```

## Production Monitoring

The main model limitation is peak-hour underforecasting. In production, monitoring should track:

- MAE, RMSE, R2, and WAPE overall
- WAPE by borough, channel, weekday, and hour
- Peak-hour underforecast rate
- Error around holidays, storms, major events, and benefit/payment cycles
- Data drift for lag and rolling-demand features
- Staffing impact: forecasted demand vs scheduled capacity

## Real Workforce Planning Extension

A real Chase project would connect request forecasts to staffing decisions:

```text
forecasted demand
-> average handle time or processing time
-> required labor hours
-> service-level constraints
-> staffing and schedule recommendation
```

This prototype forecasts demand. The next production step is capacity optimization.

