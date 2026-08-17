# NYC311 Workforce Demand Forecasting

Forecasting hourly service demand as a public-data prototype for workforce planning.

**Project summary:** End-to-end workforce demand forecasting project using NYC 311 service requests as a public-data proxy for operational demand planning. The workflow covers data cleaning, EDA, leakage-aware feature engineering, baseline testing, LightGBM model selection, final holdout evaluation, and production deployment through batch scoring, FastAPI, and Docker.

This project uses NYC 311 service requests as a proxy for operational demand. The goal is to forecast hourly request volume by borough so a workforce planning team can anticipate staffing needs, identify high-risk demand periods, and connect demand forecasts to capacity planning.

The project was designed for a Chase-style Workforce Planning Data Science use case: demand forecasting, feature engineering, model comparison, explainability, final holdout testing, and productionization.

## Business Problem

Workforce planning teams need to answer:

- How much customer/service demand should we expect by time and location?
- Which hours are most likely to need more staffing capacity?
- How accurate is the forecast compared with simple planning baselines?
- Where does the model fail, especially during peak demand?
- How can a notebook prototype become a reusable production pipeline?

In a real bank setting, the same framework could apply to call-center contacts, back-office work items, branch appointments, fraud cases, or digital support requests.

## Data

Source: NYC Open Data 311 Service Requests from 2020 to Present.

For this prototype, the project scoped recent request records and created a time-based train, validation, and holdout split.

| Split | Cleaned Rows | Valid Location Rate |
|---|---:|---:|
| Train | 5,310,562 | 98.26% |
| Validation | 508,047 | 98.09% |
| Holdout | 307,036 | 98.12% |

The modeling target is:

```text
request_count = number of 311 service requests per borough per hour
```

This produces an hourly borough-level demand table used for forecasting.

## Exploratory Data Analysis

### Demand By Borough

Brooklyn and Queens generate the largest share of service demand in the training data.

| Borough | Requests | Share | Median Resolution Hours |
|---|---:|---:|---:|
| Brooklyn | 1,591,430 | 29.97% | 7.00 |
| Queens | 1,286,351 | 24.22% | 4.33 |
| Bronx | 1,174,890 | 22.12% | 10.91 |
| Manhattan | 1,048,172 | 19.74% | 11.81 |
| Staten Island | 209,719 | 3.95% | 12.83 |

![Demand by borough](docs/images/demand-by-borough.png)

### Demand By Channel

Online and phone requests dominate the demand channels, which is useful for workforce planning because each channel may require different staffing capacity.

| Channel | Requests | Share |
|---|---:|---:|
| Online | 2,356,532 | 44.37% |
| Phone | 1,353,208 | 25.48% |
| Mobile | 1,182,953 | 22.28% |
| Unknown | 417,710 | 7.87% |

![Demand by channel](docs/images/demand-by-channel.png)

### Top Request Types

The top request types show that demand is operationally mixed: parking, noise, heat/hot water, blocked driveways, and street conditions have different seasonality and service-time patterns.

| Problem Type | Requests | Share | Median Resolution Hours |
|---|---:|---:|---:|
| Illegal Parking | 835,642 | 15.74% | 1.49 |
| Noise - Residential | 619,024 | 11.66% | 1.21 |
| HEAT/HOT WATER | 514,062 | 9.68% | 41.28 |
| Blocked Driveway | 257,170 | 4.84% | 1.69 |
| Noise - Street/Sidewalk | 225,167 | 4.24% | 0.94 |

![Top problem demand](docs/images/top-problem-demand.png)

### Time Patterns

The hourly and weekday patterns show why simple daily averages are not enough for staffing. Demand changes by hour, weekday, and borough.

![Citywide hourly demand profile](docs/images/citywide-hourly-demand-profile.png)

![Weekday hour demand heatmap](docs/images/weekday-hour-demand-heatmap.png)

![Borough hour demand heatmap](docs/images/borough-hour-demand-heatmap.png)

## Feature Engineering

The model uses calendar, borough, lag, rolling-window, and channel-demand features.

The strongest target correlations came from recent and seasonal lag features:

| Feature | Correlation With Request Count |
|---|---:|
| Lag 1 hour request count | 0.898 |
| Lag 24 hour request count | 0.832 |
| Lag 168 hour request count | 0.820 |
| Rolling mean 24 hours | 0.667 |
| Rolling std 168 hours | 0.589 |
| Hour | 0.329 |

![Target feature correlation](docs/images/target-feature-correlation.png)

The final model avoided leakage by excluding same-hour channel counts and same-hour resolution outcomes. Only lagged channel features were used.

## Model Comparison

The project compared business baselines, linear models, and tree-based models.

### Business Baselines

| Model | MAE | RMSE | R2 | WAPE |
|---|---:|---:|---:|---:|
| Borough x weekday x hour median | 18.53 | 33.02 | 0.754 | 19.69% |
| Borough x hour median | 22.05 | 37.11 | 0.690 | 23.43% |
| Same hour last week | 22.54 | 39.68 | 0.645 | 23.96% |
| Borough median | 37.72 | 52.11 | 0.388 | 40.09% |
| Global median | 55.10 | 67.54 | -0.028 | 58.57% |

The strongest baseline is already good because demand has stable borough, weekday, and hourly patterns.

### Tree-Based Models

| Model | MAE | RMSE | R2 | WAPE |
|---|---:|---:|---:|---:|
| LightGBM | 13.59 | 20.83 | 0.902 | 14.45% |
| HistGradientBoosting | 13.69 | 21.46 | 0.896 | 14.55% |
| XGBoost | 13.70 | 21.27 | 0.898 | 14.56% |

LightGBM was selected because it delivered strong accuracy with a small, deployable model artifact.

### Tuned LightGBM

| Model | MAE | RMSE | R2 | WAPE |
|---|---:|---:|---:|---:|
| Tuned LightGBM | 13.49 | 20.77 | 0.903 | 14.33% |

Selected parameters:

| Parameter | Value |
|---|---:|
| n_estimators | 1000 |
| learning_rate | 0.025 |
| num_leaves | 63 |
| min_child_samples | 20 |
| subsample | 0.95 |
| colsample_bytree | 0.95 |
| reg_lambda | 0.1 |

## Final Holdout Test

The final production artifact trains on train + validation and evaluates once on the untouched holdout set.

| Model | MAE | RMSE | R2 | WAPE |
|---|---:|---:|---:|---:|
| LightGBM Production Artifact | 12.45 | 17.71 | 0.918 | 14.17% |

![Final holdout actual vs predicted](docs/images/final-holdout-actual-vs-predicted.png)

## Explainability And Error Analysis

Feature importance confirms that the model relies heavily on lagged demand, weekly seasonality, and hour-of-day behavior.

![LightGBM feature importance](docs/images/lightgbm-feature-importance.png)

Validation errors vary by borough and hour, which matters because workforce planning decisions are local and time-sensitive.

![LightGBM error by borough](docs/images/lightgbm-error-by-borough.png)

![LightGBM error by hour](docs/images/lightgbm-error-by-hour.png)

### Key Limitation

The most important limitation is peak-hour underforecasting.

| Peak Threshold | Peak Rows | Peak MAE | Mean Residual | Underforecast Rate |
|---:|---:|---:|---:|---:|
| 180 requests/hour | 544 | 30.84 | 23.01 | 76.10% |

This matters for workforce planning because underforecasting peak demand can lead to understaffing, longer wait times, SLA misses, and poor customer experience.

## Production Pipeline

The notebook prototype was promoted into reusable production code.

```text
raw data
-> cleaning and time split
-> hourly borough demand table
-> feature engineering
-> model training and tuning
-> final holdout evaluation
-> saved model artifact
-> batch scoring or API scoring
```

Production components:

| Component | Path |
|---|---|
| Production package | `src/nyc311_wfp/` |
| Final training script | `scripts/train_final_lightgbm.py` |
| Batch scoring script | `scripts/batch_predict.py` |
| FastAPI app | `app/api.py` |
| Docker support | `Dockerfile`, `docker-compose.yml` |
| Tests | `tests/` |
| Production guide | `PRODUCTION_PIPELINE.md` |

Run the final model training:

```powershell
python scripts/train_final_lightgbm.py
```

Batch score feature rows:

```powershell
python scripts/batch_predict.py --input data/processed/nyc311_model/holdout_untouched.csv --output reports/nyc311/models/holdout_batch_scored.csv
```

Run the prediction API:

```powershell
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

Run tests:

```powershell
pytest tests
```

## Real-World Workforce Planning Next Steps

In a real Chase workforce planning project, the forecast would be connected to operational staffing decisions:

```text
forecasted demand
-> average handle time or processing time
-> required labor hours
-> staffing capacity
-> schedule recommendation
```

The next real-project improvements would be:

- Add holiday, payday, weather, incident, campaign, and local event features
- Use quantile forecasting to protect against peak underforecasting
- Penalize underforecasting more heavily than overforecasting
- Connect forecasts to service-level targets and staffing optimization
- Monitor WAPE and underforecast rate by borough, channel, weekday, and hour
- Add human review and planner override for high-risk demand periods

## Project Structure

```text
NYC311-Workforce-Demand-Forecasting/
├── app/                         # FastAPI model serving
├── artifacts/                   # Saved model artifacts
├── docs/images/                 # EDA and model figures
├── notebooks/                   # 00-09 analysis workflow
├── reports/nyc311/              # CSV metrics, audits, and model reports
├── scripts/                     # Pipeline and scoring entrypoints
├── src/nyc311_wfp/              # Reusable production code
├── tests/                       # Unit tests
├── Dockerfile
├── docker-compose.yml
├── PRODUCTION_PIPELINE.md
├── requirements.txt
└── SETUP.md
```

## Interview Summary

This project demonstrates an end-to-end workforce demand forecasting workflow: public-data problem framing, time-aware validation, leakage-controlled feature engineering, baseline comparison, LightGBM modeling, explainability, holdout testing, and production deployment structure. The final model achieved about 14.17% WAPE on the untouched holdout set, with peak-hour underforecasting identified as the main limitation to address before operational staffing automation.
