"""
Explainability Module
Implements feature importance, SHAP values, confidence analysis, and temporal performance
"""

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import os
from config import FIGURES_DIR


class ExplainabilityAnalyzer:
    """Analyzes model explainability and interpretability"""
    
    def __init__(self, models, feature_names):
        """
        Initialize explainability analyzer
        
        Args:
            models: Dictionary with trained models {'logistic': model, 'rf': model, 'lstm': model}
            feature_names: List of feature names
        """
        self.models = models
        self.feature_names = feature_names
        self.shap_values = {}
        self.shap_explainers = {}
        
    def calculate_feature_importance_logistic(self, model, X_train_scaled):
        """Calculate feature importance for Logistic Regression (coefficients)"""
        coefficients = model.coef_[0]
        importance = np.abs(coefficients)
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance,
            'coefficient': coefficients
        }).sort_values('importance', ascending=False)
        return importance_df
    
    def calculate_feature_importance_rf(self, model):
        """Calculate feature importance for Random Forest"""
        importance = model.feature_importances_
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        return importance_df
    
    def calculate_feature_importance_lstm(self, model, X_seq, y_true, lstm_scaler=None, n_samples=50):
        """
        Calculate feature importance for LSTM using permutation importance
        
        Args:
            model: Trained LSTM model
            X_seq: Sequence data (3D array: n_samples, sequence_length, n_features)
            y_true: True labels
            lstm_scaler: Optional scaler for LSTM data
            n_samples: Number of samples to use for permutation importance (for efficiency)
        
        Returns:
            importance_df: DataFrame with feature importance scores
        """
        try:
            from sklearn.metrics import accuracy_score
            
            # Limit samples for efficiency
            n_samples = min(n_samples, len(X_seq))
            X_sample = X_seq[:n_samples]
            y_sample = y_true[:n_samples]
            
            # Scale if scaler provided
            if lstm_scaler is not None:
                X_sample_scaled = lstm_scaler.transform(X_sample.reshape(-1, X_sample.shape[2]))
                X_sample_scaled = X_sample_scaled.reshape(X_sample.shape)
            else:
                X_sample_scaled = X_sample
            
            # Get baseline accuracy
            baseline_pred = (model.predict(X_sample_scaled, verbose=0).flatten() > 0.5).astype(int)
            baseline_acc = accuracy_score(y_sample, baseline_pred)
            
            # Calculate permutation importance for each feature
            feature_importance = np.zeros(X_sample.shape[2])  # n_features
            
            for feature_idx in range(X_sample.shape[2]):
                # Create permuted copy
                X_permuted = X_sample_scaled.copy()
                
                # Permute the feature across all timesteps
                np.random.seed(42)  # For reproducibility
                for sample_idx in range(X_permuted.shape[0]):
                    # Shuffle this feature across the sequence
                    permuted_values = X_permuted[sample_idx, :, feature_idx].copy()
                    np.random.shuffle(permuted_values)
                    X_permuted[sample_idx, :, feature_idx] = permuted_values
                
                # Calculate accuracy with permuted feature
                permuted_pred = (model.predict(X_permuted, verbose=0).flatten() > 0.5).astype(int)
                permuted_acc = accuracy_score(y_sample, permuted_pred)
                
                # Importance is the decrease in accuracy
                feature_importance[feature_idx] = baseline_acc - permuted_acc
            
            # Create DataFrame
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': feature_importance
            }).sort_values('importance', ascending=False)
            
            return importance_df
            
        except Exception as e:
            print(f"Error calculating LSTM feature importance: {str(e)}")
            # Return empty DataFrame with correct structure
            return pd.DataFrame({
                'feature': self.feature_names,
                'importance': np.zeros(len(self.feature_names))
            })
    
    def calculate_shap_values(self, model, X_sample, model_type='rf', scaler=None, 
                              lstm_scaler=None, sequence_length=None):
        """
        Calculate SHAP values for model explanations
        
        Args:
            model: Trained model
            X_sample: Sample data for SHAP (use subset for efficiency)
            model_type: Type of model ('rf', 'logistic', 'lstm')
            scaler: Optional scaler for data preprocessing (for 2D models)
            lstm_scaler: Optional scaler for LSTM sequences
            sequence_length: Sequence length for LSTM (if X_sample is 3D, inferred from shape)
        """
        # Limit sample size for efficiency (SHAP can be slow)
        sample_size = min(100, len(X_sample))
        X_sample_shap = X_sample[:sample_size] if len(X_sample) > sample_size else X_sample
        
        try:
            if model_type == 'rf':
                if scaler is not None:
                    X_sample_shap = scaler.transform(X_sample_shap)
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_sample_shap)
                # For binary classification, take the second array (class 1)
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]
            elif model_type == 'logistic':
                if scaler is not None:
                    X_sample_shap = scaler.transform(X_sample_shap)
                explainer = shap.LinearExplainer(model, X_sample_shap)
                shap_values = explainer.shap_values(X_sample_shap)
            elif model_type == 'lstm':
                # LSTM uses 3D sequences
                # Ensure X_sample_shap is 3D
                if len(X_sample_shap.shape) == 2:
                    # If 2D, we need sequence_length to reshape
                    if sequence_length is None:
                        raise ValueError("sequence_length required when X_sample is 2D for LSTM")
                    # This shouldn't happen in normal flow, but handle it
                    n_features = X_sample_shap.shape[1]
                    X_sample_shap = X_sample_shap.reshape(-1, sequence_length, n_features)
                
                # Scale if scaler provided
                if lstm_scaler is not None:
                    X_sample_scaled = lstm_scaler.transform(X_sample_shap.reshape(-1, X_sample_shap.shape[2]))
                    X_sample_shap = X_sample_scaled.reshape(X_sample_shap.shape)
                
                # Use DeepExplainer for neural networks (more efficient than KernelExplainer)
                try:
                    # Use a small background set
                    background_size = min(10, len(X_sample_shap))
                    background = X_sample_shap[:background_size]
                    
                    # Ensure background is numpy array
                    background = np.array(background, dtype=np.float32)
                    
                    # For Keras/TensorFlow models, DeepExplainer should work directly
                    # Test model output format first
                    test_output = model.predict(background[:1], verbose=0)
                    if isinstance(test_output, (tuple, list)):
                        # Model returns tuple/list, we need to handle this
                        test_output = test_output[0]
                    
                    # Create explainer
                    explainer = shap.DeepExplainer(model, background)
                    shap_values = explainer.shap_values(X_sample_shap)
                    
                    # DeepExplainer returns list for multi-output, extract single output
                    if isinstance(shap_values, list):
                        shap_values = shap_values[0]
                    elif isinstance(shap_values, tuple):
                        shap_values = shap_values[0]
                    
                    # Convert to numpy array if needed
                    if not isinstance(shap_values, np.ndarray):
                        try:
                            shap_values = np.array(shap_values)
                        except:
                            # If conversion fails, might be tensorflow tensor
                            import tensorflow as tf
                            if hasattr(shap_values, 'numpy'):
                                shap_values = shap_values.numpy()
                            else:
                                shap_values = np.array(shap_values)
                    
                    # Average across sequence length to get per-feature importance per sample
                    # Shape: (n_samples, sequence_length, n_features) -> (n_samples, n_features)
                    # Keep as matrix for visualization (don't collapse to vector)
                    if len(shap_values.shape) == 3:
                        # Average across sequence, but keep per-sample dimension
                        shap_values = np.mean(shap_values, axis=1)  # Keep sign, average across time
                    elif len(shap_values.shape) == 2 and shap_values.shape[1] != X_sample_shap.shape[2]:
                        # If shape doesn't match expected, might need reshaping
                        print(f"  Warning: SHAP shape {shap_values.shape} doesn't match expected, attempting reshape...")
                        if shap_values.shape[1] == X_sample_shap.shape[1] * X_sample_shap.shape[2]:
                            # Reshape from flattened
                            shap_values = shap_values.reshape(shap_values.shape[0], X_sample_shap.shape[1], X_sample_shap.shape[2])
                            shap_values = np.mean(shap_values, axis=1)
                    
                except Exception as e:
                    print(f"  DeepExplainer failed, using KernelExplainer: {str(e)}")
                    # Fallback to KernelExplainer
                    background_size = min(5, len(X_sample_shap))
                    background = X_sample_shap[:background_size]
                    
                    def predict_wrapper(x):
                        # Reshape to 3D if needed
                        if len(x.shape) == 2:
                            n_samples = x.shape[0]
                            n_features = X_sample_shap.shape[2]
                            sequence_length = X_sample_shap.shape[1]
                            x = x.reshape(n_samples, sequence_length, n_features)
                        pred = model.predict(x, verbose=0)
                        # Handle tuple/list outputs
                        if isinstance(pred, (tuple, list)):
                            return pred[0].flatten()
                        return pred.flatten()
                    
                    # Flatten background for KernelExplainer (it expects 2D)
                    background_flat = background.reshape(background_size, -1)
                    X_sample_flat = X_sample_shap.reshape(len(X_sample_shap), -1)[:20]  # Limit for efficiency
                    
                    explainer = shap.KernelExplainer(
                        predict_wrapper,
                        background_flat
                    )
                    shap_values = explainer.shap_values(X_sample_flat)
                    
                    # Reshape back to (n_samples, sequence_length, n_features)
                    # Then average across sequence to get (n_samples, n_features)
                    if isinstance(shap_values, np.ndarray):
                        n_samples = shap_values.shape[0]
                        sequence_length = X_sample_shap.shape[1]
                        n_features = X_sample_shap.shape[2]
                        
                        # Reshape to 3D: (n_samples, sequence_length * n_features) -> (n_samples, sequence_length, n_features)
                        if len(shap_values.shape) == 2 and shap_values.shape[1] == sequence_length * n_features:
                            shap_values = shap_values.reshape(n_samples, sequence_length, n_features)
                            # Average across sequence length to get per-feature importance per sample
                            shap_values = np.mean(shap_values, axis=1)  # (n_samples, n_features)
                        elif len(shap_values.shape) == 2 and shap_values.shape[1] == n_features:
                            # Already in correct format
                            pass
                        else:
                            # If shape doesn't match, try to reshape or use as-is
                            print(f"  Warning: Unexpected SHAP shape {shap_values.shape}, attempting to fix...")
                            if shap_values.shape[1] > n_features:
                                # Take mean to reduce to n_features
                                shap_values = np.mean(shap_values.reshape(n_samples, -1, n_features), axis=1)
            
            return explainer, shap_values
            
        except Exception as e:
            print(f"Error calculating SHAP values for {model_type}: {str(e)}")
            return None, None
    
    def analyze_confidence(self, y_pred_proba, y_true, model_name):
        """
        Analyze prediction confidence distribution
        
        Args:
            y_pred_proba: Prediction probabilities
            y_true: True labels
            model_name: Name of the model
        """
        confidence_data = {
            'confidence': y_pred_proba,
            'correct': (y_pred_proba > 0.5) == y_true,
            'predicted_class': (y_pred_proba > 0.5).astype(int),
            'true_class': y_true
        }
        
        df = pd.DataFrame(confidence_data)
        
        # Calculate confidence by correctness
        df['confidence_bin'] = pd.cut(df['confidence'], bins=10, labels=False)
        
        # Accuracy by confidence level
        accuracy_by_confidence = df.groupby('confidence_bin')['correct'].mean()
        
        return df, accuracy_by_confidence
    
    def calculate_calibration_curve(self, y_pred_proba, y_true, n_bins=10):
        """
        Calculate calibration curve (predicted vs actual probability)
        
        Args:
            y_pred_proba: Prediction probabilities
            y_true: True labels
            n_bins: Number of bins for calibration
            
        Returns:
            Dictionary with calibration metrics
        """
        from sklearn.calibration import calibration_curve
        
        y_pred_proba = np.array(y_pred_proba)
        y_true = np.array(y_true)
        
        # Align lengths
        min_len = min(len(y_pred_proba), len(y_true))
        y_pred_proba = y_pred_proba[:min_len]
        y_true = y_true[:min_len]
        
        # Calculate calibration curve
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true, y_pred_proba, n_bins=n_bins, strategy='uniform'
        )
        
        # Calculate calibration error (ECE - Expected Calibration Error)
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        for i in range(n_bins):
            bin_mask = (y_pred_proba > bin_lowers[i]) & (y_pred_proba <= bin_uppers[i])
            if bin_mask.sum() > 0:
                bin_accuracy = y_true[bin_mask].mean()
                bin_confidence = y_pred_proba[bin_mask].mean()
                bin_weight = bin_mask.sum() / len(y_pred_proba)
                ece += bin_weight * abs(bin_accuracy - bin_confidence)
        
        return {
            'fraction_of_positives': fraction_of_positives,
            'mean_predicted_value': mean_predicted_value,
            'ece': ece,
            'n_bins': n_bins
        }
    
    def recommend_confidence_threshold(self, y_pred_proba, y_true, min_confidence=0.6):
        """
        Recommend confidence threshold for high-confidence predictions
        
        Args:
            y_pred_proba: Prediction probabilities
            y_true: True labels
            min_confidence: Minimum confidence level to consider
            
        Returns:
            Dictionary with threshold recommendations
        """
        y_pred_proba = np.array(y_pred_proba)
        y_true = np.array(y_true)
        
        # Align lengths
        min_len = min(len(y_pred_proba), len(y_true))
        y_pred_proba = y_pred_proba[:min_len]
        y_true = y_true[:min_len]
        
        # Test different confidence thresholds
        confidence_levels = np.arange(min_confidence, 1.0, 0.05)
        recommendations = []
        
        for conf_threshold in confidence_levels:
            # High confidence predictions (either very high or very low probability)
            high_conf_mask = (y_pred_proba > conf_threshold) | (y_pred_proba < (1 - conf_threshold))
            
            if high_conf_mask.sum() > 0:
                high_conf_accuracy = (y_pred_proba[high_conf_mask] > 0.5) == y_true[high_conf_mask]
                high_conf_accuracy = high_conf_accuracy.mean()
                
                recommendations.append({
                    'confidence_threshold': conf_threshold,
                    'high_confidence_accuracy': high_conf_accuracy,
                    'coverage': high_conf_mask.sum() / len(y_pred_proba),  # Fraction of predictions
                    'num_predictions': high_conf_mask.sum()
                })
        
        if not recommendations:
            return {
                'recommended_threshold': min_confidence,
                'expected_accuracy': 0.0,
                'coverage': 0.0,
                'all_recommendations': []
            }
        
        rec_df = pd.DataFrame(recommendations)
        
        # Find threshold with best accuracy while maintaining reasonable coverage (>10%)
        rec_df_filtered = rec_df[rec_df['coverage'] > 0.1]
        if len(rec_df_filtered) > 0:
            best_idx = rec_df_filtered['high_confidence_accuracy'].idxmax()
            best_rec = rec_df_filtered.loc[best_idx]
        else:
            # If no threshold has >10% coverage, use the one with best accuracy
            best_idx = rec_df['high_confidence_accuracy'].idxmax()
            best_rec = rec_df.loc[best_idx]
        
        return {
            'recommended_threshold': best_rec['confidence_threshold'],
            'expected_accuracy': best_rec['high_confidence_accuracy'],
            'coverage': best_rec['coverage'],
            'num_predictions': best_rec['num_predictions'],
            'all_recommendations': rec_df.to_dict('records')
        }
    
    def analyze_temporal_performance(self, y_pred, y_true, dates, prices=None):
        """
        Analyze model performance over time with market condition labels
        
        Args:
            y_pred: Predictions
            y_true: True labels
            dates: Date index for temporal analysis
            prices: Optional price array for market condition analysis
        """
        df = pd.DataFrame({
            'date': dates,
            'prediction': y_pred,
            'actual': y_true,
            'correct': (y_pred == y_true)
        })
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date')
        
        # Add price data if available for market condition analysis
        if prices is not None and len(prices) == len(df):
            df['price'] = prices
            df['price_change'] = df['price'].pct_change()
            df['price_change_abs'] = df['price_change'].abs()
            
            # Calculate rolling volatility (20-day window)
            df['volatility_20'] = df['price_change'].rolling(window=20).std()
            
            # Market condition labels
            # High/Low volatility (based on 75th/25th percentile)
            vol_threshold_high = df['volatility_20'].quantile(0.75)
            vol_threshold_low = df['volatility_20'].quantile(0.25)
            
            df['market_condition'] = 'Normal'
            df.loc[df['volatility_20'] > vol_threshold_high, 'market_condition'] = 'High Volatility'
            df.loc[df['volatility_20'] < vol_threshold_low, 'market_condition'] = 'Low Volatility'
            
            # Bull/Bear market (based on price direction)
            df.loc[df['price_change'] > 0.02, 'market_condition'] = 'Bull Market'
            df.loc[df['price_change'] < -0.02, 'market_condition'] = 'Bear Market'
            
            # Rolling F1 score (30-day window)
            rolling_f1 = []
            for i in range(len(df)):
                start_idx = max(0, i - 29)
                end_idx = i + 1
                window_y_true = df['actual'].iloc[start_idx:end_idx]
                window_y_pred = df['prediction'].iloc[start_idx:end_idx]
                if len(window_y_true) > 0:
                    from sklearn.metrics import f1_score
                    f1 = f1_score(window_y_true, window_y_pred, zero_division=0)
                    rolling_f1.append(f1)
                else:
                    rolling_f1.append(0.0)
            df['rolling_f1_30'] = rolling_f1
        
        # Calculate rolling accuracy
        df['rolling_accuracy_30'] = df['correct'].rolling(window=30).mean()
        df['rolling_accuracy_60'] = df['correct'].rolling(window=60).mean()
        
        return df
    
    def generate_explainability_report(self, X_train, X_test, y_train, y_test, 
                                      dates_train, dates_test, scaler=None, symbol='',
                                      lstm_data=None, optimal_thresholds=None, test_prices=None):
        """
        Generate comprehensive explainability report
        
        Args:
            X_train: Training features
            X_test: Test features
            y_train: Training labels
            y_test: Test labels
            dates_train: Training dates
            dates_test: Test dates
            scaler: Optional scaler
            symbol: Stock symbol
            lstm_data: Optional dict with LSTM-specific data:
                - X_test_seq: LSTM test sequences (3D array)
                - y_test_lstm: LSTM test labels (aligned)
                - dates_test_lstm: LSTM test dates (aligned)
                - lstm_scaler: LSTM scaler
                - lstm_predictions: LSTM prediction probabilities
        """
        results = {}
        
        # Analyze each model
        for model_name, model in self.models.items():
            print(f"\nAnalyzing {model_name}...")
            model_results = {}
            
            # Initialize variables for all models
            y_pred_proba_test = None
            y_pred_test = None
            y_test_for_metrics = y_test
            dates_test_for_metrics = dates_test
            
            # Get threshold for this model (use optimal if available, else default 0.5)
            threshold = 0.5
            if optimal_thresholds is not None and model_name in optimal_thresholds:
                threshold = optimal_thresholds[model_name]
            
            # Get predictions
            if model_name == 'logistic':
                X_train_scaled = scaler.transform(X_train) if scaler else X_train
                X_test_scaled = scaler.transform(X_test) if scaler else X_test
                y_pred_proba_test = model.predict_proba(X_test_scaled)[:, 1]
                y_pred_test = (y_pred_proba_test > threshold).astype(int)
                
                # Feature importance
                importance_df = self.calculate_feature_importance_logistic(model, X_train_scaled)
                model_results['feature_importance'] = importance_df
                
                # SHAP values
                explainer, shap_values = self.calculate_shap_values(
                    model, X_test, 'logistic', scaler
                )
                if explainer is not None:
                    model_results['shap_explainer'] = explainer
                    model_results['shap_values'] = shap_values
                
            elif model_name == 'rf':
                y_pred_proba_test = model.predict_proba(X_test)[:, 1]
                y_pred_test = (y_pred_proba_test > threshold).astype(int)
                
                # Feature importance
                importance_df = self.calculate_feature_importance_rf(model)
                model_results['feature_importance'] = importance_df
                
                # SHAP values
                explainer, shap_values = self.calculate_shap_values(
                    model, X_test, 'rf'
                )
                if explainer is not None:
                    model_results['shap_explainer'] = explainer
                    model_results['shap_values'] = shap_values
                    
            elif model_name == 'lstm':
                # LSTM predictions require sequence format
                # Skip if model is None (training failed)
                if model is None:
                    print(f"  LSTM model is None, skipping explainability analysis for {model_name}")
                    results[model_name] = {}  # Return empty dict
                    continue
                
                # Check if LSTM data is provided
                if lstm_data is None or lstm_data.get('lstm_predictions') is None:
                    print(f"  LSTM data not provided, skipping explainability analysis for {model_name}")
                    results[model_name] = {}  # Return empty dict
                    continue
                
                # Extract LSTM-specific data
                y_pred_proba_test = lstm_data['lstm_predictions']
                y_test_lstm = lstm_data.get('y_test_lstm')
                dates_test_lstm = lstm_data.get('dates_test_lstm')
                
                # Use LSTM-specific test data if available, otherwise use standard test data
                y_test_for_metrics = y_test_lstm if y_test_lstm is not None else y_test
                dates_test_for_metrics = dates_test_lstm if dates_test_lstm is not None else dates_test
                
                # Ensure alignment
                min_len = min(len(y_pred_proba_test), len(y_test_for_metrics), len(dates_test_for_metrics))
                y_pred_proba_test = y_pred_proba_test[:min_len]
                y_test_for_metrics = y_test_for_metrics[:min_len]
                dates_test_for_metrics = dates_test_for_metrics[:min_len]
                
                y_pred_test = (y_pred_proba_test > threshold).astype(int)
                
                # Feature importance using permutation importance
                X_test_seq = lstm_data.get('X_test_seq')
                lstm_scaler = lstm_data.get('lstm_scaler')
                
                if X_test_seq is not None and len(X_test_seq.shape) == 3:
                    print(f"  Calculating LSTM feature importance (permutation-based)...")
                    importance_df = self.calculate_feature_importance_lstm(
                        model, X_test_seq, y_test_for_metrics, lstm_scaler, n_samples=30
                    )
                    model_results['feature_importance'] = importance_df
                else:
                    print(f"  Warning: LSTM sequence data not available for feature importance")
                
                # SHAP values for LSTM
                if X_test_seq is not None and len(X_test_seq.shape) == 3:
                    print(f"  Calculating LSTM SHAP values...")
                    explainer, shap_values = self.calculate_shap_values(
                        model, X_test_seq, 'lstm', 
                        lstm_scaler=lstm_scaler,
                        sequence_length=X_test_seq.shape[1] if len(X_test_seq.shape) == 3 else None
                    )
                    if explainer is not None and shap_values is not None:
                        model_results['shap_explainer'] = explainer
                        model_results['shap_values'] = shap_values
                        
                        # Store averaged feature data for visualization
                        # Average across sequence length: (n_samples, sequence_length, n_features) -> (n_samples, n_features)
                        if lstm_scaler is not None:
                            X_test_seq_scaled = lstm_scaler.transform(X_test_seq.reshape(-1, X_test_seq.shape[2]))
                            X_test_seq_scaled = X_test_seq_scaled.reshape(X_test_seq.shape)
                        else:
                            X_test_seq_scaled = X_test_seq
                        
                        # Average across sequence to get per-feature values per sample
                        X_test_features = np.mean(X_test_seq_scaled, axis=1)  # (n_samples, n_features)
                        # Align with SHAP values
                        min_len = min(len(X_test_features), len(shap_values))
                        model_results['X_test_features'] = X_test_features[:min_len]
                    else:
                        print(f"  Warning: SHAP calculation failed for LSTM")
                else:
                    print(f"  Warning: LSTM sequence data not available for SHAP")
            
            # Skip if predictions weren't generated (shouldn't happen, but safety check)
            if y_pred_proba_test is None or y_pred_test is None:
                print(f"  Warning: No predictions generated for {model_name}, skipping")
                results[model_name] = {}
                continue
            
            # Confidence analysis
            confidence_df, accuracy_by_confidence = self.analyze_confidence(
                y_pred_proba_test, y_test_for_metrics, model_name
            )
            model_results['confidence_analysis'] = confidence_df
            model_results['accuracy_by_confidence'] = accuracy_by_confidence
            
            # Calibration curve
            calibration_data = self.calculate_calibration_curve(
                y_pred_proba_test, y_test_for_metrics, n_bins=10
            )
            model_results['calibration_curve'] = calibration_data
            
            # Confidence threshold recommendations
            confidence_recommendations = self.recommend_confidence_threshold(
                y_pred_proba_test, y_test_for_metrics, min_confidence=0.6
            )
            model_results['confidence_recommendations'] = confidence_recommendations
            
            # Temporal performance (with prices for market condition analysis)
            prices_for_temporal = None
            if test_prices is not None:
                # Align prices with predictions
                if len(test_prices) >= len(dates_test_for_metrics):
                    prices_for_temporal = test_prices[:len(dates_test_for_metrics)]
                else:
                    prices_for_temporal = test_prices
            
            temporal_df = self.analyze_temporal_performance(
                y_pred_test, y_test_for_metrics, dates_test_for_metrics, prices=prices_for_temporal
            )
            model_results['temporal_performance'] = temporal_df
            
            # Classification metrics
            model_results['classification_report'] = classification_report(
                y_test_for_metrics, y_pred_test, output_dict=True, zero_division=0
            )
            model_results['confusion_matrix'] = confusion_matrix(y_test_for_metrics, y_pred_test)
            
            # Prediction probabilities
            model_results['y_pred_proba'] = y_pred_proba_test
            model_results['y_pred'] = y_pred_test
            model_results['y_true'] = y_test_for_metrics
            
            results[model_name] = model_results
        
        return results



