"""
Data Collection Module
Fetches stock market data using yfinance with retry logic and error handling
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
import os
import time
from config import STOCKS, START_DATE, END_DATE, DATA_DIR
import joblib


class DataCollector:
    """Collects stock market data from Yahoo Finance"""
    
    def __init__(self):
        self.stocks = STOCKS
        self.start_date = START_DATE
        self.end_date = END_DATE
        self.data_dir = DATA_DIR
        self.max_retries = 1  # Reduced to minimize fetch attempts
        self.retry_delay = 2  # seconds
        
    def fetch_stock_data(self, symbol, retry_count=0):
        """
        Fetch historical stock data for a given symbol with retry logic
        
        Args:
            symbol: Stock ticker symbol
            retry_count: Current retry attempt
            
        Returns:
            pandas DataFrame with OHLCV data
        """
        try:
            if retry_count == 0:
                print(f"Fetching data for {symbol}...")
            else:
                print(f"Retrying {symbol} (attempt {retry_count + 1}/{self.max_retries})...")
                time.sleep(self.retry_delay * (retry_count + 1))  # Exponential backoff
            
            ticker = yf.Ticker(symbol)
            
            # Try multiple methods to fetch data
            data = None
            
            # Method 1: Try with date range
            try:
                data = ticker.history(start=self.start_date, end=self.end_date, timeout=30)
                if data is not None and not data.empty:
                    # Success - skip other methods
                    pass
            except Exception as e1:
                pass  # Continue to next method instead of retrying immediately
            
            # Method 2: Try with period if date range fails (only if we don't have data yet)
            if data is None or data.empty:
                try:
                    # Calculate period from start date
                    start_dt = pd.to_datetime(self.start_date)
                    end_dt = pd.to_datetime(self.end_date)
                    days_diff = (end_dt - start_dt).days
                    
                    if days_diff <= 365:
                        period = "1y"
                    elif days_diff <= 730:
                        period = "2y"
                    else:
                        period = "5y"
                    
                    data = ticker.history(period=period, timeout=30)
                    
                    # Filter to date range if we got data
                    if data is not None and not data.empty:
                        data = data[(data.index >= start_dt) & (data.index <= end_dt)]
                        
                except Exception as e2:
                    pass  # Continue to next method
            
            # Method 3: Try download method (only if previous methods failed)
            if data is None or data.empty:
                try:
                    data = yf.download(symbol, start=self.start_date, end=self.end_date, 
                                     progress=False, timeout=30, show_errors=False)
                    # Handle multi-index columns
                    if isinstance(data.columns, pd.MultiIndex):
                        data.columns = data.columns.get_level_values(1)
                except Exception as e3:
                    pass  # All methods failed, will retry if retry_count < max_retries
            
            # Only retry if all methods failed AND we haven't exceeded retry limit
            if (data is None or data.empty) and retry_count < self.max_retries:
                return self.fetch_stock_data(symbol, retry_count + 1)
            elif data is None or data.empty:
                # All methods failed and retries exhausted
                print(f"Warning: No data retrieved for {symbol} after trying {self.max_retries + 1} times")
                print(f"  This may be due to:")
                print(f"  - Yahoo Finance API blocking/rate limiting")
                print(f"  - Network connectivity issues")
                print(f"  - Invalid stock symbol: {symbol}")
                print(f"  - Stock may be delisted or not available")
                return None
            
            # Check for required columns
            required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
            if not all(col in data.columns for col in required_cols):
                print(f"Warning: Missing required columns for {symbol}")
                if retry_count < self.max_retries:
                    return self.fetch_stock_data(symbol, retry_count + 1)
                return None
                
            # Reset index to make Date a column
            data.reset_index(inplace=True)
            
            # Rename Date column if it exists with different name
            if 'Date' not in data.columns and len(data.columns) > 0:
                # Check if first column is datetime
                if pd.api.types.is_datetime64_any_dtype(data.iloc[:, 0]):
                    data.columns.values[0] = 'Date'
            
            data['Symbol'] = symbol
            
            # Remove any rows with NaN in critical columns
            data = data.dropna(subset=['Close', 'Volume'])
            
            if len(data) == 0:
                print(f"Warning: No valid data rows for {symbol}")
                return None
            
            print(f"✓ Successfully fetched {len(data)} days of data for {symbol}")
            return data
            
        except Exception as e:
            error_msg = str(e)
            if "Expecting value" in error_msg or "JSON" in error_msg:
                if retry_count < self.max_retries:
                    print(f"  Yahoo Finance API issue (may be rate limiting), retrying once...")
                    time.sleep(self.retry_delay)
                    return self.fetch_stock_data(symbol, retry_count + 1)
                else:
                    print(f"  ✗ Yahoo Finance API error: Rate limiting or API blocking detected")
                    print(f"  Suggestions:")
                    print(f"    1. Wait 5-10 minutes and try again")
                    print(f"    2. Check your internet connection")
                    print(f"    3. Try accessing finance.yahoo.com in a browser")
                    print(f"    4. Update yfinance: pip install --upgrade yfinance")
                    print(f"    5. Use sample data: python create_sample_data.py")
            else:
                # For other errors, don't retry unnecessarily
                print(f"Error fetching data for {symbol}: {error_msg[:100]}")
            
            # Only retry once for unexpected errors
            if retry_count < self.max_retries and "Expecting value" not in error_msg and "JSON" not in error_msg:
                time.sleep(self.retry_delay)
                return self.fetch_stock_data(symbol, retry_count + 1)
            
            return None
    
    def fetch_single_stock(self, symbol):
        """
        Fetch data for a single stock (used when only one stock is needed)
        
        Args:
            symbol: Stock ticker symbol
            
        Returns:
            Dictionary with stock symbol as key and DataFrame as value, or None if failed
        """
        data = self.fetch_stock_data(symbol)
        if data is not None:
            return {symbol: data}
        return None
    
    def collect_all_stocks(self):
        """
        Collect data for all configured stocks with delays to avoid rate limiting
        
        Returns:
            Dictionary with stock symbols as keys and DataFrames as values
        """
        stock_data = {}
        successful = 0
        failed = 0
        
        print(f"\nCollecting data for {len(self.stocks)} stocks...")
        print(f"Date range: {self.start_date} to {self.end_date}\n")
        
        for i, symbol in enumerate(self.stocks, 1):
            print(f"[{i}/{len(self.stocks)}] Processing {symbol}...")
            
            data = self.fetch_stock_data(symbol)
            
            if data is not None and len(data) > 0:
                stock_data[symbol] = data
                successful += 1
            else:
                failed += 1
                print(f"  ✗ Failed to fetch data for {symbol}\n")
            
            # Add delay between requests to avoid rate limiting
            if i < len(self.stocks):
                time.sleep(2)  # 2 second delay to reduce rate limiting issues
        
        print(f"\n{'='*60}")
        print(f"Data Collection Summary:")
        print(f"  Successful: {successful}/{len(self.stocks)}")
        print(f"  Failed: {failed}/{len(self.stocks)}")
        print(f"{'='*60}\n")
        
        return stock_data
    
    def save_data(self, stock_data, filename='stock_data.pkl'):
        """Save collected data to disk"""
        filepath = os.path.join(self.data_dir, filename)
        joblib.dump(stock_data, filepath)
        print(f"Data saved to {filepath}")
    
    def load_data(self, filename='stock_data.pkl'):
        """Load saved data from disk"""
        filepath = os.path.join(self.data_dir, filename)
        if os.path.exists(filepath):
            stock_data = joblib.load(filepath)
            print(f"Data loaded from {filepath}")
            return stock_data
        else:
            print(f"File not found: {filepath}")
            return None


if __name__ == "__main__":
    collector = DataCollector()
    stock_data = collector.collect_all_stocks()
    collector.save_data(stock_data)



