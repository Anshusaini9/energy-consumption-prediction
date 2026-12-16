# Energy Consumption Prediction & Anomaly Detection

**Live demo:** https://energy-anomaly-dashboard.streamlit.app

Predict household appliance energy use (10-minute intervals) and flag unusual spikes, with an interactive Streamlit dashboard.

**Dataset:** UCI Appliances Energy Prediction (19,735 rows, Jan-May 2016)

## Approach
1. **EDA:** target is right-skewed; strong daily pattern (peak around 17:00-18:00).
2. **Features:** lag features (10 min, 1 h, 24 h), 1-hour rolling mean, hour (sin/cos), day of week, weekend flag, lights.
3. **Chronological split:** first 80% train, last 20% test (no shuffling, to avoid leakage). Hyperparameters tuned on a validation slice inside the train set.
4. **Models:** Linear Regression, Random Forest, XGBoost.
5. **Anomaly detection:** prediction-error thresholds (global 3σ, hourly 3σ, hourly + high-side + minimum size).
6. **Explainability:** SHAP.

## Results (test set, same features)
| Model | MAE (Wh) | R² |
|---|---|---|
| Linear Regression | 25.97 | 0.538 |
| Random Forest | 25.42 | 0.550 |
| XGBoost | 25.26 | 0.556 |

*Note: The Dashboard shows R² 0.559 (computed from saved predictions).*

## Key findings
- With all weather features, Random Forest overfit (train R² 0.94, test R² -0.61): slowly drifting weather columns act like a timestamp. Restricting to lag/time features fixed this.
- `lag_1` dominates SHAP importance; the signal is mostly recent history and time of day.
- The model under-predicts spikes and detects them late.

## Limitations
- Anomalies are model-surprise spikes, not confirmed faults.
- This is a next-10-minute forecast that uses recent history, not long-horizon forecasting.
- Differences between models are small (R² 0.54-0.56).

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Dashboard
![Dashboard](dashboard.png)