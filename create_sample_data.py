"""
Sample Data Generator
Creates realistic sample stock data for testing when Yahoo Finance is unavailable
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import joblib
from config import STOCKS, START_DATE, END_DATE, DATA_DIR


def generate_sample_stock_data(symbol, start_date, end_date):
    """
    Generate realistic sample stock data
    
    Args:
        symbol: Stock symbol
        start_date: Start date string
        end_date: End date string
        
    Returns:
        DataFrame with sample stock data
    """
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    
    # Generate date range (business days only)
    dates = pd.bdate_range(start=start_dt, end=end_dt)
    n_days = len(dates)
    
    # Base price (different for each stock)
    base_prices = {
        'AAPL': 150.0,
        'MSFT': 300.0,
        'GOOGL': 2500.0,
        'AMZN': 3000.0,
        'TSLA': 200.0
    }
    
    base_price = base_prices.get(symbol, 100.0)
    
    # Generate price data using random walk with drift
    np.random.seed(hash(symbol) % 2**32)  # Consistent seed per symbol
    
    # Daily returns (log-normal distribution)
    daily_returns = np.random.normal(0.0005, 0.02, n_days)  # ~0.05% daily return, 2% volatility
    
    # Add some autocorrelation to make it more realistic
    for i in range(1, n_days):
        daily_returns[i] += 0.1 * daily_returns[i-1]  # Some momentum
    
    # Generate prices
    prices = [base_price]
    for ret in daily_returns[1:]:
        prices.append(prices[-1] * (1 + ret))
    
    prices = np.array(prices)
    
    # Generate OHLC data
    data = []
    for i, (date, price) in enumerate(zip(dates, prices)):
        # High and Low based on price with some volatility
        daily_vol = abs(np.random.normal(0, 0.01))
        high = price * (1 + daily_vol)
        low = price * (1 - daily_vol)
        
        # Open (previous close with gap)
        if i == 0:
            open_price = price
        else:
            gap = np.random.normal(0, 0.005)
            open_price = prices[i-1] * (1 + gap)
            open_price = max(low, min(high, open_price))  # Ensure open is within high/low
        
        # Close (the generated price)
        close = price
        
        # Volume (random with some correlation to price movement)
        price_change = abs(close - open_price) / open_price if i > 0 else 0
        base_volume = np.random.normal(10000000, 2000000)  # Base volume
        volume_multiplier = 1 + price_change * 5  # Higher volume on larger moves
        volume = max(1000000, int(base_volume * volume_multiplier))
        
        data.append({
            'Date': date,
            'Open': round(open_price, 2),
            'High': round(high, 2),
            'Low': round(low, 2),
            'Close': round(close, 2),
            'Volume': volume,
            'Symbol': symbol
        })
    
    df = pd.DataFrame(data)
    
    # Ensure High >= Low, High >= Open, High >= Close, Low <= Open, Low <= Close
    df['High'] = df[['Open', 'High', 'Close']].max(axis=1)
    df['Low'] = df[['Open', 'Low', 'Close']].min(axis=1)
    
    return df


def create_sample_data_for_all_stocks():
    """
    Create sample data for all configured stocks
    
    Returns:
        Dictionary with stock data
    """
    print("="*60)
    print("Generating Sample Stock Data")
    print("="*60)
    print(f"\nWARNING: This generates SAMPLE data for testing purposes only!")
    print(f"This is NOT real market data - use only for development/testing!\n")
    
    stock_data = {}
    
    for symbol in STOCKS:
        print(f"Generating sample data for {symbol}...")
        df = generate_sample_stock_data(symbol, START_DATE, END_DATE)
        stock_data[symbol] = df
        print(f"  ✓ Generated {len(df)} days of sample data")
    
    # Save to file
    filepath = os.path.join(DATA_DIR, 'stock_data.pkl')
    joblib.dump(stock_data, filepath)
    print(f"\n✓ Sample data saved to {filepath}")
    print(f"\nYou can now run the main pipeline with this sample data.")
    print(f"Remember: This is SAMPLE data, not real market data!\n")
    
    return stock_data


if __name__ == "__main__":
    create_sample_data_for_all_stocks()


