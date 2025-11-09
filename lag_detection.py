"""
Lag Detection Module
Detects whether models are truly predicting or just memorizing past patterns
"""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from scipy import signal
import matplotlib.pyplot as plt
import seaborn as sns
import os
from config import MAX_LAG_DAYS, LAG_CORRELATION_THRESHOLD, FIGURES_DIR


class LagDetector:
    """Detects lagging behavior in predictions"""
    
    def __init__(self):
        self.max_lag = MAX_LAG_DAYS
        self.correlation_threshold = LAG_CORRELATION_THRESHOLD
        
    def calculate_lag_correlation(self, predictions, actuals, lag=0):
        """
        Calculate correlation between predictions and actuals with a given lag
        
        Args:
            predictions: Model predictions
            actuals: Actual target values
            lag: Lag in days (positive = predictions lag behind actuals)
            
        Returns:
            correlation coefficient
        """
        if lag == 0:
            return pearsonr(predictions, actuals)[0]
        elif lag > 0:
            # Predictions lag behind actuals
            return pearsonr(predictions[:-lag], actuals[lag:])[0]
        else:
            # Predictions lead actuals (ideal case)
            return pearsonr(predictions[-lag:], actuals[:lag])[0]
    
    def detect_lag(self, predictions, actuals):
        """
        Detect optimal lag between predictions and actuals
        
        Args:
            predictions: Model predictions
            actuals: Actual target values
            
        Returns:
            Dictionary with lag analysis results
        """
        lags = range(-self.max_lag, self.max_lag + 1)
        correlations = []
        
        for lag in lags:
            try:
                corr = self.calculate_lag_correlation(predictions, actuals, lag)
                correlations.append(corr)
            except:
                correlations.append(0)
        
        correlations = np.array(correlations)
        optimal_lag = lags[np.argmax(np.abs(correlations))]
        max_correlation = correlations[np.argmax(np.abs(correlations))]
        
        # Check if there's a lag issue
        has_lag_issue = optimal_lag > 0 and abs(max_correlation) > self.correlation_threshold
        
        results = {
            'lags': list(lags),
            'correlations': correlations.tolist(),
            'optimal_lag': optimal_lag,
            'max_correlation': max_correlation,
            'has_lag_issue': has_lag_issue,
            'lag_severity': 'high' if abs(optimal_lag) > 2 else 'medium' if abs(optimal_lag) > 0 else 'none'
        }
        
        return results
    
    def analyze_prediction_alignment(self, predictions, actuals, dates):
        """
        Analyze how well predictions align with actuals over time
        
        Args:
            predictions: Model predictions
            actuals: Actual target values
            dates: Date index
            
        Returns:
            DataFrame with alignment analysis
        """
        df = pd.DataFrame({
            'date': dates,
            'prediction': predictions,
            'actual': actuals
        })
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date')
        
        # Calculate rolling correlation
        window = min(60, len(df) // 4)
        rolling_corr = []
        
        for i in range(window, len(df)):
            window_pred = df['prediction'].iloc[i-window:i]
            window_actual = df['actual'].iloc[i-window:i]
            corr = pearsonr(window_pred, window_actual)[0]
            rolling_corr.append(corr if not np.isnan(corr) else 0)
        
        # Pad with NaN for initial window
        rolling_corr = [np.nan] * window + rolling_corr
        df['rolling_correlation'] = rolling_corr
        
        return df
    
    def detect_false_positives(self, predictions, actuals, confidence_threshold=0.7):
        """
        Detect false positive predictions (high confidence but wrong)
        
        Args:
            predictions: Prediction probabilities
            actuals: Actual target values
            confidence_threshold: Threshold for high confidence
            
        Returns:
            Dictionary with false positive analysis
        """
        predicted_classes = (predictions > 0.5).astype(int)
        high_confidence_mask = (predictions > confidence_threshold) | (predictions < (1 - confidence_threshold))
        
        false_positives = (predicted_classes != actuals) & high_confidence_mask
        false_negative_rate = false_positives.sum() / len(predictions) if len(predictions) > 0 else 0
        
        # Analyze false positives by confidence level
        fp_by_confidence = []
        confidence_bins = np.arange(0, 1.1, 0.1)
        
        for i in range(len(confidence_bins) - 1):
            bin_mask = (predictions >= confidence_bins[i]) & (predictions < confidence_bins[i+1])
            if bin_mask.sum() > 0:
                fp_rate = ((predicted_classes[bin_mask] != actuals[bin_mask]).sum() / 
                          bin_mask.sum())
                fp_by_confidence.append({
                    'confidence_range': f"{confidence_bins[i]:.1f}-{confidence_bins[i+1]:.1f}",
                    'false_positive_rate': fp_rate,
                    'count': bin_mask.sum()
                })
        
        results = {
            'false_positive_rate': false_negative_rate,
            'false_positives': false_positives.tolist(),
            'fp_by_confidence': fp_by_confidence,
            'high_confidence_fp_count': false_positives.sum()
        }
        
        return results
    
    def cross_correlation_analysis(self, predictions, actuals):
        """
        Perform cross-correlation analysis to detect lag patterns
        
        Args:
            predictions: Model predictions
            actuals: Actual target values
            
        Returns:
            Dictionary with cross-correlation results
        """
        # Normalize
        predictions_norm = (predictions - np.mean(predictions)) / np.std(predictions)
        actuals_norm = (actuals - np.mean(actuals)) / np.std(actuals)
        
        # Calculate cross-correlation
        correlation = np.correlate(predictions_norm, actuals_norm, mode='full')
        lags = np.arange(-len(predictions) + 1, len(predictions))
        
        # Find peak correlation
        peak_idx = np.argmax(np.abs(correlation))
        peak_lag = lags[peak_idx]
        peak_correlation = correlation[peak_idx]
        
        # Analyze if peak is at lag 0 (good) or elsewhere (bad)
        is_lagged = abs(peak_lag) > 1
        
        results = {
            'correlation': correlation.tolist(),
            'lags': lags.tolist(),
            'peak_lag': int(peak_lag),
            'peak_correlation': float(peak_correlation),
            'is_lagged': is_lagged
        }
        
        return results
    
    def comprehensive_lag_analysis(self, model_predictions, actuals, dates, model_name=''):
        """
        Perform comprehensive lag analysis for a model
        
        Args:
            model_predictions: Model prediction probabilities
            actuals: Actual target values
            dates: Date index
            model_name: Name of the model
            
        Returns:
            Dictionary with all lag analysis results
        """
        predicted_classes = (model_predictions > 0.5).astype(int)
        
        # Basic lag detection
        lag_results = self.detect_lag(predicted_classes, actuals)
        
        # Prediction alignment
        alignment_df = self.analyze_prediction_alignment(predicted_classes, actuals, dates)
        
        # False positive detection
        fp_results = self.detect_false_positives(model_predictions, actuals)
        
        # Cross-correlation analysis
        cross_corr_results = self.cross_correlation_analysis(predicted_classes, actuals)
        
        # Summary
        summary = {
            'model_name': model_name,
            'has_lag_issue': lag_results['has_lag_issue'],
            'optimal_lag': lag_results['optimal_lag'],
            'lag_severity': lag_results['lag_severity'],
            'false_positive_rate': fp_results['false_positive_rate'],
            'is_cross_correlated': cross_corr_results['is_lagged'],
            'overall_reliability': 'low' if (lag_results['has_lag_issue'] or 
                                            fp_results['false_positive_rate'] > 0.3) else 'medium' if (
                                            lag_results['has_lag_issue'] or 
                                            fp_results['false_positive_rate'] > 0.2) else 'high'
        }
        
        results = {
            'lag_detection': lag_results,
            'alignment_analysis': alignment_df,
            'false_positive_analysis': fp_results,
            'cross_correlation': cross_corr_results,
            'summary': summary
        }
        
        return results



