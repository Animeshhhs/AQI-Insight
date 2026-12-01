# AQI Insight — Streamlit frontend

This frontend loads the **original trained Task A and Task B models** saved by your notebook. It does not retrain either model.
 **[Live Demo](https://aqi-insight-ani.streamlit.app/)**: https://aqi-insight-ani.streamlit.app/

## Files to put in this folder

```text
aq i_insight_frontend/
  app.py
  requirements.txt
  README.md
  city_day.csv
  best_estimation_model.joblib
  best_forecast_model.joblib
  best_category_model.joblib   # optional, see below
```

Keep the exact filenames. The two required `.joblib` bundles must be copied from the same Colab runtime where the notebook saved them. Each bundle must contain `model` and `features` keys, as in the notebook.

## Run on Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Important note about Task C

The notebook trains the Task C classifier (`clf`) but its final saving cell currently exports only Task A and Task B. To export the actual trained classifier, add this line immediately after the existing two `joblib.dump(...)` calls in the notebook's final cell, then rerun that cell while `clf` and `FEATURES_A` are still in memory:

```python
joblib.dump({"model": clf, "features": FEATURES_A}, "best_category_model.joblib")
```

Download `best_category_model.joblib` into this folder. Until then, the Category Classification page explicitly uses the notebook's AQI bin thresholds as a rule-based category conversion; it does **not** claim to run the trained classifier.

## Feature handling

The app reads the saved feature lists from the model bundles and creates inputs in that exact order, including calendar features, season dummies and city dummies. For Task B it also collects today's AQI, lag-1, lag-2, lag-7 and the 7-day rolling average, matching the notebook's feature definitions.

## Caveats

- The dataset supplied with the notebook is historical (2015–2020); the dashboard is not a live AQI service.
- Task A requires pollutant values. Task B requires pollutant values plus the current and lagged AQI values.
- For a city not represented in the saved training feature columns, all city dummy variables will be zero. Prefer a city present in the training dataset.
- Only load joblib files you created/trust; pickle-based formats can execute code when loaded.
