PLTR, ORCL, COIN LSTM Stock Predictor
This project implements an LSTM-based stock price forecasting model for PLTR, ORCL, and COIN, followed by portfolio optimization.
Model Overview

Data Acquisition: Historical closing prices from 2020 via yfinance API.
Preprocessing: MinMaxScaler normalization; sequences of 60 timesteps for training.
LSTM Architecture: Two stacked LSTM layers (50 units each), Dense output layer. Trained with Adam optimizer, MSE loss, 10 epochs.
Forecasting: Iterative 30-business-day predictions using autoregressive updates.
Optimization: SciPy minimize for mean-variance portfolio (minimize risk subject to unit sum weights).

Key Results
Optimal weights: PLTR 14%, ORCL 82%, COIN 4%.
Annualized return: 0.44; Volatility: 0.37.


Tech Stack

Python 3.12
TensorFlow/Keras (LSTM)
Pandas/NumPy (data handling)
Matplotlib (visualization)
Scikit-learn (scaling)
SciPy (optimization)
yfinance (data fetch)

Run Instructions

Clone: git clone https://github.com/MarceloF21/stock-predictor.git
In Colab/Jupyter: !pip install yfinance pandas numpy scikit-learn tensorflow matplotlib scipy
Execute notebook cells sequentially.
