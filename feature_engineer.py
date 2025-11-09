"""
Feature Engineering Module
Creates technical indicators and prepares features for modeling
"""

import pandas as pd
import numpy as np
import ta
from config import TECHNICAL_INDICATORS, LOOKBACK_DAYS


class FeatureEngineer:
    """Engineers features from raw stock data"""
    
    def __init__(self):
        self.indicators = TECHNICAL_INDICATORS
        
    def calculate_rsi(self, df, period=14):
        """Calculate Relative Strength Index"""
        return ta.momentum.RSIIndicator(df['Close'], window=period).rsi()
    
    def calculate_sma(self, df, period):
        """Calculate Simple Moving Average"""
        return ta.trend.SMAIndicator(df['Close'], window=period).sma_indicator()
    
    def calculate_ema(self, df, period):
        """Calculate Exponential Moving Average"""
        return ta.trend.EMAIndicator(df['Close'], window=period).ema_indicator()
    
    def calculate_macd(self, df):
        """Calculate MACD"""
        macd = ta.trend.MACD(df['Close'])
        return macd.macd(), macd.macd_signal(), macd.macd_diff()
    
    def calculate_bollinger_bands(self, df, period=20, std=2):
        """Calculate Bollinger Bands"""
        bb = ta.volatility.BollingerBands(df['Close'], window=period, window_dev=std)
        return bb.bollinger_hband(), bb.bollinger_lband(), bb.bollinger_mavg()
    
    def calculate_atr(self, df, period=14):
        """Calculate Average True Range"""
        return ta.volatility.AverageTrueRange(
            df['High'], df['Low'], df['Close'], window=period
        ).average_true_range()
    
    def calculate_adx(self, df, period=14):
        """Calculate Average Directional Index"""
        return ta.trend.ADXIndicator(
            df['High'], df['Low'], df['Close'], window=period
        ).adx()
    
    def calculate_stochastic(self, df, period=14):
        """Calculate Stochastic Oscillator"""
        stoch = ta.momentum.StochasticOscillator(
            df['High'], df['Low'], df['Close'], window=period
        )
        return stoch.stoch(), stoch.stoch_signal()
    
    def calculate_volume_indicators(self, df):
        """Calculate volume-based indicators"""
        # Volume Moving Average
        df['Volume_SMA_10'] = df['Volume'].rolling(window=10).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA_10']
        
        # On Balance Volume
        df['OBV'] = ta.volume.OnBalanceVolumeIndicator(
            df['Close'], df['Volume']
        ).on_balance_volume()
        
        return df
    
    def calculate_price_features(self, df):
        """Calculate price-based features"""
        # Price change
        df['Price_Change'] = df['Close'].pct_change()
        df['Price_Change_5'] = df['Close'].pct_change(5)
        df['Price_Change_10'] = df['Close'].pct_change(10)
        
        # High-Low spread
        df['HL_Spread'] = (df['High'] - df['Low']) / df['Close']
        
        # Open-Close spread
        df['OC_Spread'] = (df['Close'] - df['Open']) / df['Open']
        
        # Volatility (rolling standard deviation)
        df['Volatility_5'] = df['Price_Change'].rolling(window=5).std()
        df['Volatility_10'] = df['Price_Change'].rolling(window=10).std()
        df['Volatility_20'] = df['Price_Change'].rolling(window=20).std()
        
        return df
    
    def create_target(self, df, lookback_days=LOOKBACK_DAYS):
        """
        Create binary target variable: 1 if price increases, 0 if decreases
        
        NOTE: This function uses shift(-lookback_days) to look ahead at future prices.
        This is CORRECT for a prediction task - we want to predict future price movements.
        The target at time t uses the price at time t+lookback_days, which is what we're trying to predict.
        
        Args:
            df: DataFrame with stock data
            lookback_days: Number of days ahead to predict
            
        Returns:
            Series with target values
        """
        future_price = df['Close'].shift(-lookback_days)
        target = (future_price > df['Close']).astype(int)
        return target
    
    def engineer_features(self, df):
        """
        Engineer all features for a given stock dataframe
        
        IMPORTANT: All features use only past data (no future data leakage).
        - Technical indicators (RSI, SMA, EMA, MACD, etc.) use rolling windows that only look backward
        - Price features use pct_change() and rolling() which only use past values
        - Volume indicators use rolling windows on past volume data
        - The target variable uses shift(-lookback_days) to look ahead, which is correct for prediction
        
        Args:
            df: Raw stock data DataFrame
            
        Returns:
            DataFrame with engineered features
        """
        df = df.copy()
        
        # Ensure we have the required columns
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"Missing required columns. Need: {required_cols}")
        
        # RSI
        if 'RSI' in self.indicators:
            period = self.indicators['RSI']['period']
            df['RSI'] = self.calculate_rsi(df, period)
        
        # Simple Moving Averages
        if 'SMA' in self.indicators:
            for period in self.indicators['SMA']['periods']:
                df[f'SMA_{period}'] = self.calculate_sma(df, period)
                df[f'Price_SMA_{period}_Ratio'] = df['Close'] / df[f'SMA_{period}']
        
        # Exponential Moving Averages
        if 'EMA' in self.indicators:
            for period in self.indicators['EMA']['periods']:
                df[f'EMA_{period}'] = self.calculate_ema(df, period)
                df[f'Price_EMA_{period}_Ratio'] = df['Close'] / df[f'EMA_{period}']
        
        # MACD
        if 'MACD' in self.indicators:
            macd, signal, diff = self.calculate_macd(df)
            df['MACD'] = macd
            df['MACD_Signal'] = signal
            df['MACD_Diff'] = diff
        
        # Bollinger Bands
        if 'BB' in self.indicators:
            period = self.indicators['BB']['period']
            std = self.indicators['BB']['std']
            hband, lband, mband = self.calculate_bollinger_bands(df, period, std)
            df['BB_High'] = hband
            df['BB_Low'] = lband
            df['BB_Mid'] = mband
            df['BB_Width'] = (hband - lband) / mband
            df['BB_Position'] = (df['Close'] - lband) / (hband - lband)
        
        # ATR
        if 'ATR' in self.indicators:
            period = self.indicators['ATR']['period']
            df['ATR'] = self.calculate_atr(df, period)
            df['ATR_Ratio'] = df['ATR'] / df['Close']
        
        # ADX
        if 'ADX' in self.indicators:
            period = self.indicators['ADX']['period']
            df['ADX'] = self.calculate_adx(df, period)
        
        # Stochastic
        if 'STOCH' in self.indicators:
            period = self.indicators['STOCH']['period']
            stoch, stoch_signal = self.calculate_stochastic(df, period)
            df['Stoch'] = stoch
            df['Stoch_Signal'] = stoch_signal
        
        # Volume indicators
        df = self.calculate_volume_indicators(df)
        
        # Price features
        df = self.calculate_price_features(df)
        
        # Create target variable
        df['Target'] = self.create_target(df)
        
        # Drop rows with NaN values (created by indicators)
        df = df.dropna()
        
        return df
    
    def prepare_model_data(self, df):
        """
        Prepare data for modeling by separating features and target
        
        Args:
            df: DataFrame with engineered features
            
        Returns:
            X: Feature matrix
            y: Target vector
            feature_names: List of feature names
        """
        # Exclude non-feature columns
        exclude_cols = ['Date', 'Symbol', 'Open', 'High', 'Low', 'Close', 'Volume', 'Target']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        X = df[feature_cols].values
        y = df['Target'].values
        feature_names = feature_cols
        
        return X, y, feature_names


if __name__ == "__main__":
    from data_collector import DataCollector
    
    # Test feature engineering
    collector = DataCollector()
    stock_data = collector.load_data()
    
    if stock_data:
        engineer = FeatureEngineer()
        symbol = list(stock_data.keys())[0]
        df = stock_data[symbol]
        df_engineered = engineer.engineer_features(df)
        print(f"Engineered features for {symbol}")
        print(f"Features: {len(df_engineered.columns)} columns")
        print(f"Samples: {len(df_engineered)} rows")
        print(f"\nFeature columns: {[col for col in df_engineered.columns if col not in ['Date', 'Symbol', 'Open', 'High', 'Low', 'Close', 'Volume', 'Target']]}")



