# Used Car Price Predictor

A Streamlit machine-learning application that estimates Indian used-car listing prices and compares predictions from seven regression models. Enter vehicle specifications or load an example to see model estimates, rankings and visual comparisons.

## What it demonstrates

- Regression across seven trained models, including tree ensembles and linear baselines.
- A 41-feature preprocessing pipeline covering vehicle specifications, engine, dimensions and location.
- A Streamlit interface with example presets, model comparison tables and Plotly charts.
- Model availability checks: missing or unreadable model artifacts are skipped rather than assumed to work.

## Pipeline

```text
Vehicle details → feature encoding → saved scaler → model predictions (log-price)
                → exponentiation → estimates in INR → comparison and range
```

## Recorded model performance

These are the recorded metrics stored in [`utils/predictor.py`](utils/predictor.py), not new benchmark measurements. All seven corresponding model files are present under `models/` on the default branch.

| Model | R² (log-price target) | RMSE (log-price units) |
|---|---:|---:|
| XGBoost | 0.9494 | 0.1714 |
| Random Forest | 0.9464 | 0.1764 |
| Gradient Boosting | 0.9295 | 0.2023 |
| Linear Regression | 0.8701 | 0.2746 |
| Ridge Regression | 0.8701 | 0.2746 |
| AdaBoost | 0.8351 | 0.3094 |
| Lasso Regression | 0.8221 | 0.3213 |

The target is the natural logarithm of the listed price, so RMSE is **not an error in rupees**. Predictions are converted to INR using `exp(log_prediction)`. The UI's estimated range is calculated as `price × exp(±RMSE)`; it is a heuristic, not a calibrated confidence or prediction interval.

## Run locally

From the repository root, install the dependencies in a virtual environment:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the URL reported by Streamlit (normally http://localhost:8501). Choose an example or enter details in the sidebar and click **Predict Price**.

## Repository layout

```text
app.py                   Streamlit application
utils/
  predictor.py           Model loading, prediction and ranking
  preprocess.py          Feature encoding and scaling
  ui_config.py           Example vehicles and UI configuration
models/                  Seven trained regression artifacts
data/                    Saved scaler, feature names and label encoders
requirements.txt
```

## Limitations

- High-cardinality fields use approximate deterministic hash encoding. Results may be less reliable for unseen or manually entered vehicle variants.
- The recorded model scores have not been independently reproduced from a training dataset in this README. The repository specifies no guaranteed market-price accuracy.
- Model artifacts depend on compatible library versions. If an artifact cannot load, use the application's warning to identify the failing model.
- Treat estimates as exploratory comparisons, not verified vehicle appraisals.
