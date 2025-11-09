"""
Baseline Models Module
Implements simple baseline models for comparison with ML models
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class BaselineModels:
    """Simple baseline models for stock prediction"""
    
    def __init__(self):
        pass
    
    def random_walk_baseline(self, prices, lookback_days=1):
        """
        Random Walk baseline: Predict tomorrow = today
        Predicts based on the last observed price movement (past data only)
        
        Args:
            prices: Array of closing prices
            lookback_days: Number of days ahead to predict (default 1)
            
        Returns:
            predictions: Binary predictions (1 if price goes up, 0 if down)
        """
        predictions = []
        
        # For each prediction point, use only past price movements
        for i in range(len(prices) - lookback_days):
            if i == 0:
                # First prediction: no previous data, default to 1 (up)
                # This is conservative and represents no prior information
                prediction = 1
            else:
                # Predict based on previous day's movement
                # If price went up from day i-1 to day i, predict up for day i+1
                previous_price = prices[i - 1]
                current_price = prices[i]
                prediction = 1 if current_price >= previous_price else 0
            predictions.append(prediction)
        
        # For the last lookback_days, use the last available prediction
        if len(predictions) < len(prices) - lookback_days:
            last_pred = predictions[-1] if predictions else 1
            predictions.extend([last_pred] * (len(prices) - lookback_days - len(predictions)))
        
        return np.array(predictions)
    
    def sma_baseline(self, prices, sma_period=20, lookback_days=1):
        """
        Simple Moving Average baseline: If price above SMA, predict up
        Uses only past data for predictions (no future data leakage)
        
        Args:
            prices: Array of closing prices
            sma_period: Period for moving average (default 20)
            lookback_days: Number of days ahead to predict (default 1)
            
        Returns:
            predictions: Binary predictions (1 if price above SMA, 0 otherwise)
        """
        predictions = []
        
        # Calculate SMA (this uses only past data due to rolling window)
        sma = pd.Series(prices).rolling(window=sma_period, min_periods=1).mean().values
        
        for i in range(len(prices) - lookback_days):
            if i == 0:
                # First prediction: no previous data, default to 1 (up)
                prediction = 1
            elif i < sma_period - 1:
                # Not enough data for SMA, use random walk based on previous day's movement
                previous_price = prices[i - 1]
                current_price = prices[i]
                prediction = 1 if current_price >= previous_price else 0
            else:
                # If current price above SMA, predict up
                # SMA at index i uses only prices up to and including index i (past data)
                prediction = 1 if prices[i] > sma[i] else 0
            predictions.append(prediction)
        
        # Pad if needed
        if len(predictions) < len(prices) - lookback_days:
            last_pred = predictions[-1] if predictions else 1
            predictions.extend([last_pred] * (len(prices) - lookback_days - len(predictions)))
        
        return np.array(predictions)
    
    def evaluate_baseline(self, predictions, y_true, baseline_name):
        """
        Evaluate baseline model performance
        
        Args:
            predictions: Baseline predictions
            y_true: True labels
            baseline_name: Name of the baseline model
            
        Returns:
            Dictionary with evaluation metrics
        """
        # Align lengths
        min_len = min(len(predictions), len(y_true))
        predictions = predictions[:min_len]
        y_true = y_true[:min_len]
        
        metrics = {
            'baseline_name': baseline_name,
            'accuracy': accuracy_score(y_true, predictions),
            'precision': precision_score(y_true, predictions, zero_division=0),
            'recall': recall_score(y_true, predictions, zero_division=0),
            'f1_score': f1_score(y_true, predictions, zero_division=0)
        }
        
        return metrics
    
    def evaluate_all_baselines(self, prices, y_true, lookback_days=1):
        """
        Evaluate all baseline models
        
        Args:
            prices: Array of closing prices
            y_true: True labels
            lookback_days: Number of days ahead to predict
            
        Returns:
            Dictionary with results for all baselines
        """
        results = {}
        
        # Random Walk baseline
        rw_predictions = self.random_walk_baseline(prices, lookback_days)
        results['random_walk'] = self.evaluate_baseline(rw_predictions, y_true, 'random_walk')
        results['random_walk']['predictions'] = rw_predictions
        
        # SMA baseline (20-day)
        sma_predictions = self.sma_baseline(prices, sma_period=20, lookback_days=lookback_days)
        results['sma_20'] = self.evaluate_baseline(sma_predictions, y_true, 'sma_20')
        results['sma_20']['predictions'] = sma_predictions
        
        # SMA baseline (50-day)
        sma50_predictions = self.sma_baseline(prices, sma_period=50, lookback_days=lookback_days)
        results['sma_50'] = self.evaluate_baseline(sma50_predictions, y_true, 'sma_50')
        results['sma_50']['predictions'] = sma50_predictions
        
        return results

