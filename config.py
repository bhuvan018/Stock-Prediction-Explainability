"""
Configuration file for the Ensemble Prediction System
"""

import os
from datetime import datetime, timedelta

# Data Configuration
STOCKS = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
START_DATE = (datetime.now() - timedelta(days=730)).strftime('%Y-%m-%d')  # 2 years
END_DATE = datetime.now().strftime('%Y-%m-%d')

# Feature Engineering
TECHNICAL_INDICATORS = {
    'RSI': {'period': 14},
    'SMA': {'periods': [5, 10, 20, 50]},
    'EMA': {'periods': [12, 26]},
    'MACD': {},
    'BB': {'period': 20, 'std': 2},
    'ATR': {'period': 14},
    'ADX': {'period': 14},
    'STOCH': {'period': 14}
}

# Model Configuration
TEST_SIZE = 0.2
RANDOM_STATE = 42
LSTM_SEQUENCE_LENGTH = 60  # Days to look back
LSTM_EPOCHS = 50
LSTM_BATCH_SIZE = 32
LSTM_UNITS = [64, 32]  # LSTM layers units

# Prediction Configuration
PREDICTION_THRESHOLD = 0.5  # For binary classification
LOOKBACK_DAYS = 1  # Predict next day

# Lag Detection Configuration
MAX_LAG_DAYS = 5  # Maximum lag to test
LAG_CORRELATION_THRESHOLD = 0.7  # Threshold for lag detection

# Ensemble Configuration
ENSEMBLE_WEIGHTS = {
    'logistic_regression': 0.3,
    'random_forest': 0.4,
    'lstm': 0.3
}

# Output Directories
OUTPUT_DIR = 'outputs'
MODELS_DIR = os.path.join(OUTPUT_DIR, 'models')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')
REPORTS_DIR = os.path.join(OUTPUT_DIR, 'reports')
DATA_DIR = os.path.join(OUTPUT_DIR, 'data')

# Create directories if they don't exist
for directory in [OUTPUT_DIR, MODELS_DIR, FIGURES_DIR, REPORTS_DIR, DATA_DIR]:
    os.makedirs(directory, exist_ok=True)

# Gemini API Configuration
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY', '')  # Set via environment variable
GEMINI_MODEL = 'gemini-1.5-pro'  # or 'gemini-1.5-flash' for faster/cheaper responses



