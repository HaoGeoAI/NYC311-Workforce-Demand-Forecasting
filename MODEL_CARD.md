# Model Card: NYC311 Workforce Demand Forecasting

## Model Overview

| Item | Description |
|---|---|
| Model name | NYC311 Workforce Demand Forecasting LightGBM |
| Model type | Supervised regression |
| Algorithm | LightGBM Regressor |
| Prediction target | Hourly request count by borough |
| Use case | Forecast short-term service demand for workforce planning |
| Output | Predicted number of service requests for a borough-hour |
| Final artifact | `artifacts/nyc311_wfp_final_lightgbm_model.joblib` |

This model forecasts hourly NYC 311 request volume by borough. The project is a public-data prototype for workforce demand forecasting, similar to how a bank could forecast call-center contacts, branch demand, digital support volume, or back-office case volume.

## Intended Use

The model is intended to support planning questions such as:

- Which borough-hours are likely to have higher service demand?
- How much demand should a planning team expect in the next operating window?
- Where could staffing capacity be misaligned with expected demand?
- Which time periods should receive additional review before schedules are finalized?

The model should be used as a decision-support tool, not as a fully automated staffing decision system.

## Out-of-Scope Use

The model should not be used to:

- Make individual-level decisions about customers or employees
- Evaluate employee performance
- Replace workforce planners without human review
- Predict demand for geographies, channels, or time periods outside the model's data scope without validation
- Automatically reduce staffing in low-forecast periods without service-level review

## Data

| Item | Description |
|---|---|
| Source | NYC Open Data 311 Service Requests from 2020 to Present |
| Modeling grain | Borough-hour |
| Target | `request_count` |
| Train/validation strategy | Time-based split |
| Final training data | Train + validation |
| Final training rows | 66,480 borough-hour rows |
| Holdout use | Untouched final test set |

The raw public dataset was cleaned, scoped, and aggregated into hourly borough-level demand. Request-level fields were used to create time, lag, rolling-window, and channel-demand features.

## Feature Contract

### Categorical Features

| Feature | Meaning |
|---|---|
| `borough` | NYC borough |
| `day_of_week` | Calendar weekday name |

### Numeric Features

| Feature | Meaning |
|---|---|
| `hour` | Hour of day, 0-23 |
| `day_of_week_num` | Weekday number |
| `month` | Calendar month |
| `is_weekend` | Weekend indicator |
| `is_business_hour` | Business-hour indicator |
| `is_morning_peak` | Morning peak-period indicator |
| `is_evening_peak` | Evening peak-period indicator |
| `is_month_start` | Month-start indicator |
| `is_month_end` | Month-end indicator |
| `lag_1h_request_count` | Demand one hour earlier |
| `lag_2h_request_count` | Demand two hours earlier |
| `lag_3h_request_count` | Demand three hours earlier |
| `lag_24h_request_count` | Demand same hour previous day |
| `lag_48h_request_count` | Demand same hour two days earlier |
| `lag_168h_request_count` | Demand same hour previous week |
| `rolling_mean_3h` | Recent 3-hour average demand |
| `rolling_mean_24h` | Recent 24-hour average demand |
| `rolling_std_24h` | Recent 24-hour demand volatility |
| `rolling_std_168h` | Recent weekly demand volatility |
| `lag_24h_phone_requests` | Phone requests same hour previous day |
| `lag_24h_online_requests` | Online requests same hour previous day |
| `lag_24h_mobile_requests` | Mobile requests same hour previous day |

Same-hour channel counts and same-hour resolution metrics are excluded to avoid target leakage.

## Model Selection

The project compared simple business baselines, linear models, and tree-based models. LightGBM was selected because it provided strong performance with a small, deployable artifact.

Although ExtraTrees produced slightly lower validation MAE in one advanced comparison, LightGBM was retained because it is more practical for production deployment, faster to score, and much smaller to store.

## Final Model Parameters

| Parameter | Value |
|---|---:|
| `n_estimators` | 1000 |
| `learning_rate` | 0.025 |
| `num_leaves` | 63 |
| `min_child_samples` | 20 |
| `subsample` | 0.95 |
| `colsample_bytree` | 0.95 |
| `reg_alpha` | 0.0 |
| `reg_lambda` | 0.1 |

## Final Holdout Performance

The final production artifact was trained on train + validation and tested once on the untouched holdout set.

| Metric | Value |
|---|---:|
| MAE | 12.45 requests |
| RMSE | 17.71 |
| R2 | 0.918 |
| WAPE | 14.17% |

WAPE is useful for workforce planning because it expresses total forecast error as a share of total actual demand. A WAPE of 14.17% means the model's total absolute error is about 14.17% of total holdout demand.

## Known Limitations

### Peak-Hour Underforecasting

The most important limitation is that the model tends to underforecast high-demand periods.

| Peak Definition | Rows | MAE | Mean Residual | Underforecast Rate |
|---|---:|---:|---:|---:|
| Demand above 180 requests/hour | 544 | 30.84 | 23.01 | 76.10% |

This is important because underforecasting is usually more costly than overforecasting in workforce planning. Underforecasting can lead to understaffing, longer wait times, SLA misses, backlog growth, and weaker customer experience.

### Public-Data Proxy

NYC 311 is a strong public-data proxy for service demand, but it is not Chase internal data. A real financial-services deployment would need internal operational data such as call volume, case volume, average handle time, staffing schedules, absenteeism, SLA outcomes, and campaign calendars.

### Aggregation Level

The model forecasts borough-hour demand, not individual service queues, employee skills, or exact staffing requirements. A real workforce planning system would need a second step that converts demand into labor hours and staffing schedules.

## Monitoring Plan

Production monitoring should track both model accuracy and business impact.

| Monitoring Area | Example Metrics |
|---|---|
| Overall accuracy | MAE, RMSE, R2, WAPE |
| Segment accuracy | WAPE by borough, weekday, hour, and channel |
| Peak risk | Peak-hour underforecast rate, high-demand MAE |
| Bias/drift | Feature drift for lag and rolling features |
| Business impact | Forecasted demand vs scheduled capacity |
| Service quality | SLA misses, backlog, wait time, abandonment rate |

The peak-hour underforecast rate should be treated as a priority monitoring metric before using the model for automated staffing recommendations.

## Recommended Improvements

The next modeling improvements should focus on high-demand periods and business context:

- Add holiday, payday, weather, major event, and policy/campaign indicators
- Use quantile forecasting to generate upper-bound staffing scenarios
- Train a separate peak-demand model or use asymmetric loss
- Add service-time features such as average handle time or processing time
- Connect forecasts to queueing models or staffing optimization
- Build planner override workflows for high-risk periods

## Ethical And Operational Considerations

This model forecasts aggregate operational demand. It should not be used for individual-level decisions about customers, employees, or neighborhoods. Forecasts should be reviewed by planners, especially when they imply staffing reductions or materially affect customer service capacity.

The model should support better planning, not replace operational judgment.

## Deployment Notes

The model can be used through:

- Batch scoring: `scripts/batch_predict.py`
- Final training: `scripts/train_final_lightgbm.py`
- API scoring: `app/api.py`
- Docker: `Dockerfile` and `docker-compose.yml`

The production pipeline is documented in `PRODUCTION_PIPELINE.md`.

