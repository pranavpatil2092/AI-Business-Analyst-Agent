import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
import plotly.graph_objects as go

def run_sales_forecast(df, date_col, target_col, forecast_months=6):
    """
    Groups historical data by month, trains a time-series model (Trend + Seasonality),
    forecasts values for the next N months with simulated confidence intervals,
    and returns a summary table + a Plotly figure.
    """
    # 1. Prepare time series
    df_clean = df[[date_col, target_col]].dropna()
    df_clean[date_col] = pd.to_datetime(df_clean[date_col])
    
    # Resample to monthly sums
    ts = df_clean.set_index(date_col).resample('MS')[target_col].sum().reset_index()
    ts.columns = ['Date', 'Actual']
    
    # Check if we have enough data points (at least 6 months of historical data)
    if len(ts) < 6:
        raise ValueError(
            f"Insufficient historical data (found {len(ts)} months). "
            f"Forecasting requires at least 6 months of monthly sales data."
        )

    # 2. Feature Engineering
    ts['TimeIndex'] = np.arange(len(ts))
    ts['Month'] = ts['Date'].dt.month
    
    # Convert month to cyclical features (sine/cosine) to capture seasonality
    ts['Month_Sin'] = np.sin(2 * np.pi * ts['Month'] / 12)
    ts['Month_Cos'] = np.cos(2 * np.pi * ts['Month'] / 12)

    X = ts[['TimeIndex', 'Month_Sin', 'Month_Cos']]
    y = ts['Actual']

    # 3. Train Model
    # We use a combination of Ridge (for stable trend) and Random Forest (for seasonality)
    # Since Ridge is robust and won't extrapolate wildly, we use it for final trend extrapolation
    model = Ridge(alpha=1.0)
    model.fit(X, y)
    
    # Predict historical values
    ts['Fitted'] = model.predict(X)
    ts['Fitted'] = ts['Fitted'].clip(lower=0) # Sales cannot be negative

    # Calculate residuals and model standard deviation for confidence intervals
    residuals = ts['Actual'] - ts['Fitted']
    std_dev = residuals.std()
    if np.isnan(std_dev) or std_dev == 0:
        std_dev = y.mean() * 0.1 # Fallback to 10% of mean

    # 4. Generate Future Forecast Dates and Features
    last_date = ts['Date'].max()
    future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=forecast_months, freq='MS')
    
    future_time_index = np.arange(len(ts), len(ts) + forecast_months)
    future_months = future_dates.month
    future_sin = np.sin(2 * np.pi * future_months / 12)
    future_cos = np.cos(2 * np.pi * future_months / 12)
    
    X_future = pd.DataFrame({
        'TimeIndex': future_time_index,
        'Month_Sin': future_sin,
        'Month_Cos': future_cos
    })

    # Predict future values
    future_pred = model.predict(X_future)
    future_pred = np.clip(future_pred, a_min=0, a_max=None) # Keep sales non-negative

    # Simulate upper and lower confidence intervals (90% confidence interval ~ 1.645 * std_dev)
    # We also increase uncertainty over time (compounding error)
    growth_uncertainty = np.sqrt(np.arange(1, forecast_months + 1))
    lower_bound = np.clip(future_pred - (1.645 * std_dev * growth_uncertainty), a_min=0, a_max=None)
    upper_bound = future_pred + (1.645 * std_dev * growth_uncertainty)

    # 5. Format results
    forecast_df = pd.DataFrame({
        'Date': future_dates,
        'Forecast': future_pred,
        'Lower_CI': lower_bound,
        'Upper_CI': upper_bound
    })

    # Create unified display dataframe
    ts_display = ts[['Date', 'Actual', 'Fitted']].copy()
    ts_display = pd.merge(ts_display, forecast_df, on='Date', how='outer')
    
    # 6. Generate Plotly Visual
    fig = go.Figure()

    # Historical Actual Sales
    fig.add_trace(go.Scatter(
        x=ts['Date'], 
        y=ts['Actual'],
        mode='lines+markers',
        name='Historical Sales',
        line=dict(color='#6366F1', width=3),
        marker=dict(size=6)
    ))

    # Fitted line (historical prediction)
    fig.add_trace(go.Scatter(
        x=ts['Date'], 
        y=ts['Fitted'],
        mode='lines',
        name='Historical Fit',
        line=dict(color='rgba(99, 102, 241, 0.4)', width=2, dash='dot')
    ))

    # Future Forecasted Sales
    fig.add_trace(go.Scatter(
        x=forecast_df['Date'], 
        y=forecast_df['Forecast'],
        mode='lines+markers',
        name='Forecasted Sales',
        line=dict(color='#10B981', width=3),
        marker=dict(size=6)
    ))

    # Confidence Interval Area (Upper & Lower)
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast_df['Date'], forecast_df['Date'].iloc[::-1]]),
        y=pd.concat([forecast_df['Upper_CI'], forecast_df['Lower_CI'].iloc[::-1]]),
        fill='toself',
        fillcolor='rgba(16, 185, 129, 0.12)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo="skip",
        showlegend=True,
        name='90% Confidence Interval'
    ))

    fig.update_layout(
        title="Revenue & Sales Forecasting (3 - 6 Months)",
        xaxis_title="Timeline",
        yaxis_title="Sales / Revenue Amount",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    return ts_display, forecast_df, fig
