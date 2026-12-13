# LSTM equity forecasting

**Marcelo Farez · Python, TensorFlow/Keras, scikit-learn and SciPy**

[Open the notebook](PLTR_ORCL_COIN_LSTM_Optimizer_py.ipynb) · [Research portfolio](https://github.com/MarceloF21)

This exploratory notebook asks two separate questions. How can a recurrent neural network generate a 30-business-day price path? How would a minimum-variance portfolio allocate capital among the same three stocks?

## What the optimization produced

| Equity | Portfolio weight |
|---|---:|
| Oracle (ORCL) | 81.82% |
| Palantir (PLTR) | 14.06% |
| Coinbase (COIN) | 4.12% |

The saved run reports an annualized historical return of 44% and volatility of 37%. The allocation relies on **historical return covariance**. The optimizer does not use the LSTM forecasts. Oracle alone accounts for more than four-fifths of the portfolio.

## How the forecast works

Each model takes 60 scaled closing prices as input. Two 50-unit LSTM layers feed a dense output layer. After ten training epochs, each predicted price enters the next input window, so errors can accumulate across the forecast horizon.

## What remains untested

The notebook illustrates forecast generation. It does not establish predictive accuracy. A follow-up test should reserve the most recent observations, fit each scaler on training data only and compare forecast errors with a baseline that repeats the last observed price.

## Run the notebook

In a fresh Jupyter or Colab environment, install the dependencies and run the cells in order.

```python
%pip install yfinance pandas numpy scikit-learn tensorflow matplotlib scipy
```

Price downloads and model initialization can change the results between runs.
