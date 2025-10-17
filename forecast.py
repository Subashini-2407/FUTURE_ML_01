import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
print(" Starting Sales Forecasting with YOUR Data...")
data = pd.read_csv('retail_sales.csv.csv')  
data['ds'] = pd.to_datetime(data['ds'])
print(f"Loaded {len(data)} records from your dataset")
print(f"Data from {data['ds'].min()} to {data['ds'].max()}")
print(f" Average sales: ${data['y'].mean():.0f}")
plt.figure(figsize=(12, 5))
plt.plot(data['ds'], data['y'], linewidth=1.5, color='blue')
plt.title('Your Retail Sales History')
plt.xlabel('Date')
plt.ylabel('Sales ($)')
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
print("🤖 Training AI model on YOUR data...")
model = Prophet(
    daily_seasonality=False,
    weekly_seasonality=True, 
    yearly_seasonality=True,
    changepoint_prior_scale=0.05
)
model.fit(data)
future = model.make_future_dataframe(periods=90, freq='D')
forecast = model.predict(future)
print(" Model training completed!")
print(" Showing forecast for YOUR business...")
model.plot(forecast)
plt.title('Your Sales Forecast: Past & Future')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.show()
model.plot_components(forecast)
plt.suptitle('Patterns Found in Your Sales Data', y=1.02)
plt.show()
future_data = forecast[forecast['ds'] > data['ds'].max()]
print(f"\n BUSINESS INSIGHTS FOR YOUR STORE:")
print("=" * 45)
print(f"• Next 90 days average: ${future_data['yhat'].mean():.0f}")
print(f"• Predicted growth: {((future_data['yhat'].iloc[0] - data['y'].iloc[-1]) / data['y'].iloc[-1] * 100):+.1f}%")
print(f"• Highest sales day: {future_data.loc[future_data['yhat'].idxmax(), 'ds'].strftime('%Y-%m-%d')}")
print(f"• Confidence range: ±${(future_data['yhat_upper'] - future_data['yhat_lower']).mean() / 2:.0f}")
print("\n YOUR DATA FORECAST COMPLETE! 🎉")