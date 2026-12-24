# Interest Rate Prediction with LSTM (CS 583 Final Project)

A time-series forecasting project from **CS 583 (Machine Learning) at Stevens Institute of Technology** that predicts U.S. **interest rates (effective federal funds rate)** using a **LSTM neural network** trained on macroeconomic indicators.

## What It Does

1. **Data collection** — merges historical macroeconomic time series from CSV files (FRED-style data):
   - `FEDFUNDS.csv` — effective federal funds rate (target variable)
   - `CPI.csv` — consumer price index / core stickiness measure
   - `GDP.csv` / `NormalizedGdpUSA.csv` — gross domestic product
   - `Unemployment Rate.csv` — unemployment rate
   - `Commodity Prices.csv` — commodity price indices
2. **Preprocessing** — aligns the series by date, normalizes features with `MinMaxScaler` so no single feature dominates, and builds sliding-window sequences (12-month lookback) for the LSTM.
3. **Model** — a Keras sequential model:
   - 2 stacked `LSTM` layers (50 units, tanh) with dropout
   - Dense layer (1024 units, LeakyReLU) with dropout
   - Single-unit dense output for the rate prediction
4. **Training & evaluation** — compiled with Adam (lr = 0.001), MSE loss; evaluated with RMSE and MAE via scikit-learn.

## Repository Structure

```
├── interest_rates_prediction.ipynb   # Main pipeline: preprocessing → LSTM → training → evaluation
├── interestRates.ipynb               # Alternate/development version of the notebook
├── cs583 final_harshul.ipynb         # Team member's notebook version
├── cs583 final_matthew.ipynb         # Team member's notebook version
├── CPI.csv                           # Consumer price index data
├── Commodity Prices.csv              # Commodity price indices
├── FEDFUNDS.csv                      # Effective federal funds rate (target)
├── GDP.csv                           # GDP data
├── NormalizedGdpUSA.csv              # Normalized U.S. GDP
├── Unemployment Rate.csv             # Unemployment rate
└── README.md
```

## Team

Atharva Belamkar · Amir Ali · Harshil Cherukuri · Matthew Mandelbaum · Utkarsh Shanker

## Requirements

- Python 3.x
- TensorFlow / Keras
- pandas, numpy, matplotlib
- scikit-learn

Install:

```bash
pip install tensorflow pandas numpy matplotlib scikit-learn
```

## Usage

Open `interest_rates_prediction.ipynb` in Jupyter and run the cells top-to-bottom: the notebook loads and merges the macro data, normalizes it, builds LSTM sequences, trains the model, and reports RMSE/MAE on the test set.