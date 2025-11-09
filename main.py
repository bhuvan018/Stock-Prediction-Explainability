"""
Main Execution Script
Orchestrates the entire pipeline: data collection, modeling, explainability, and visualization
"""

import numpy as np
import pandas as pd
import os
import warnings
warnings.filterwarnings('ignore')

from data_collector import DataCollector
from feature_engineer import FeatureEngineer
from models import StockPredictorModels
from explainability import ExplainabilityAnalyzer
from lag_detection import LagDetector
from ensemble import EnsemblePredictor
from visualizations import VisualizationGenerator
from baselines import BaselineModels
from threshold_optimizer import ThresholdOptimizer
from config import STOCKS, TEST_SIZE, RANDOM_STATE, LOOKBACK_DAYS
from sklearn.model_selection import train_test_split
import joblib

class StockPredictionPipeline:
    """Main pipeline for stock prediction with explainability"""
    
    def __init__(self):
        self.data_collector = DataCollector()
        self.feature_engineer = FeatureEngineer()
        self.models = None
        self.explainability_analyzer = None
        self.lag_detector = LagDetector()
        self.ensemble = EnsemblePredictor()
        self.visualizer = VisualizationGenerator()
        self.baselines = BaselineModels()
        self.results = {}
        
    def run_full_pipeline(self, symbol, use_saved_data=True):
        """
        Run the complete pipeline for a stock
        
        Args:
            symbol: Stock ticker symbol
            use_saved_data: Whether to use saved data or fetch new
        """
        print(f"\n{'='*60}")
        print(f"Processing {symbol}")
        print(f"{'='*60}\n")
        
        # Step 1: Data Collection
        print("Step 1: Data Collection")
        
        # Load existing data if available
        stock_data = self.data_collector.load_data() if use_saved_data else None
        if stock_data is None:
            stock_data = {}
        
        # Check if we have data for this specific symbol
        if symbol not in stock_data:
            print(f"No saved data for {symbol}, fetching new data...")
            # Only fetch the specific stock needed (not all stocks)
            single_stock_data = self.data_collector.fetch_single_stock(symbol)
            
            if single_stock_data is not None and symbol in single_stock_data:
                # Merge with existing data
                stock_data.update(single_stock_data)
                # Save updated data
                self.data_collector.save_data(stock_data)
                print(f"✓ Data for {symbol} fetched and saved")
            else:
                print(f"\n{'!'*60}")
                print(f"ERROR: Failed to fetch data for {symbol}")
                print(f"{'!'*60}")
                print(f"\nPossible solutions:")
                print(f"  1. Check your internet connection")
                print(f"  2. Wait 5-10 minutes (Yahoo Finance may be rate limiting)")
                print(f"  3. Verify the stock symbol is correct: {symbol}")
                print(f"  4. Try updating yfinance: pip install --upgrade yfinance")
                print(f"  5. Check if finance.yahoo.com is accessible in your browser")
                print(f"  6. Generate sample data for testing: python create_sample_data.py")
                print(f"{'!'*60}\n")
                return None
        else:
            print(f"✓ Using saved data for {symbol} ({len(stock_data[symbol])} days)")
        
        # Verify we have the data
        if symbol not in stock_data:
            print(f"ERROR: No data available for {symbol}")
            return None
        
        df_raw = stock_data[symbol]
        
        # Step 2: Feature Engineering
        print("\nStep 2: Feature Engineering")
        df_engineered = self.feature_engineer.engineer_features(df_raw)
        print(f"Engineered {len(df_engineered)} samples with {len(df_engineered.columns)} features")
        
        # Prepare model data
        X, y, feature_names = self.feature_engineer.prepare_model_data(df_engineered)
        dates = df_engineered['Date'].values
        
        # Step 3: Train-Test Split
        print("\nStep 3: Train-Test Split")
        # IMPORTANT: shuffle=False ensures chronological split (no future data leakage)
        # Training data comes before test data in time
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=False
        )
        dates_train = dates[:len(X_train)]
        dates_test = dates[len(X_train):]
        
        # Split for validation (from training set)
        val_size = int(0.2 * len(X_train))
        X_val = X_train[-val_size:]
        y_val = y_train[-val_size:]
        X_train = X_train[:-val_size]
        y_train = y_train[:-val_size]
        
        print(f"Training samples: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
        
        # Step 4: Model Training
        print("\nStep 4: Model Training")
        self.models = StockPredictorModels()
        self.models.feature_names = feature_names
        
        # Train Logistic Regression
        self.models.train_logistic_regression(X_train, y_train, X_val, y_val)
        
        # Train Random Forest
        self.models.train_random_forest(X_train, y_train, X_val, y_val)
        
        # Train LSTM
        # For LSTM, we need to prepare sequences from training data
        from models import LSTM_SEQUENCE_LENGTH
        
        # Initialize LSTM-related variables
        X_train_seq, y_train_seq, X_val_seq, y_val_seq = None, None, None, None
        X_test_seq, y_test_seq = None, None
        dates_test_lstm = None
        y_test_lstm = None
        
        # Check if we have enough data for LSTM sequences
        if len(X_train) >= LSTM_SEQUENCE_LENGTH + 10:
            # Prepare sequences
            try:
                X_train_seq, y_train_seq = self.models.prepare_lstm_data(X_train, y_train)
                X_val_seq, y_val_seq = self.models.prepare_lstm_data(X_val, y_val)
                
                # Train LSTM only if we have valid sequences
                if X_train_seq is not None and X_val_seq is not None and len(X_train_seq.shape) == 3:
                    try:
                        # Pass sequences directly to train_lstm (already in 3D format)
                        self.models.train_lstm(X_train_seq, y_train_seq, X_val_seq, y_val_seq)
                        
                        # Prepare test sequences only if training was successful
                        # Combine last LSTM_SEQUENCE_LENGTH training samples with all test samples
                        X_combined = np.vstack([X_train[-LSTM_SEQUENCE_LENGTH:], X_test])
                        y_combined = np.hstack([y_train[-LSTM_SEQUENCE_LENGTH:], y_test])
                        
                        X_test_seq, y_test_seq = self.models.prepare_lstm_data(X_combined, y_combined)
                        
                        # Adjust dates for LSTM
                        if y_test_seq is not None and len(y_test_seq) > 0:
                            if len(y_test_seq) != len(dates_test):
                                # Truncate to match
                                min_len = min(len(dates_test), len(y_test_seq))
                                dates_test_lstm = dates_test[:min_len]
                                y_test_lstm = y_test_seq[:min_len]
                            else:
                                dates_test_lstm = dates_test
                                y_test_lstm = y_test_seq
                    except Exception as e:
                        print(f"Error training LSTM: {str(e)}")
                        print(f"Continuing without LSTM model for {symbol}")
                        self.models.lstm_model = None
                        X_test_seq, y_test_seq = None, None
                else:
                    print(f"Skipping LSTM training - invalid sequence shapes")
                    self.models.lstm_model = None
            except Exception as e:
                print(f"Error preparing LSTM sequences: {str(e)}")
                print(f"Skipping LSTM training for {symbol}")
                self.models.lstm_model = None
        else:
            print(f"Warning: Not enough training data for LSTM (need at least {LSTM_SEQUENCE_LENGTH + 10} samples, got {len(X_train)})")
            print(f"Skipping LSTM training for {symbol}")
        
        # Save models
        self.models.save_models(symbol)
        
        # Step 4.5: Threshold Optimization
        print("\nStep 4.5: Optimizing Prediction Thresholds")
        threshold_optimizer = ThresholdOptimizer()
        
        # Get validation predictions for threshold optimization
        val_predictions = {}
        model_specific_y_true = {}
        
        # Logistic Regression and Random Forest use same validation set
        X_val_scaled = self.models.scaler.transform(X_val)
        val_predictions['logistic'] = self.models.predict_logistic_regression(X_val)
        val_predictions['rf'] = self.models.predict_random_forest(X_val)
        model_specific_y_true['logistic'] = y_val
        model_specific_y_true['rf'] = y_val
        
        # LSTM uses sequence validation set (may have different length)
        if self.models.lstm_model is not None and X_val_seq is not None:
            try:
                lstm_pred = self.models.predict_lstm(X_val_seq)
                val_predictions['lstm'] = lstm_pred
                model_specific_y_true['lstm'] = y_val_seq
                
                # Align LSTM predictions and labels
                min_len = min(len(lstm_pred), len(y_val_seq))
                val_predictions['lstm'] = lstm_pred[:min_len]
                model_specific_y_true['lstm'] = y_val_seq[:min_len]
            except Exception as e:
                print(f"  Warning: Could not get LSTM validation predictions for threshold optimization: {str(e)}")
                val_predictions['lstm'] = None
        
        # Find optimal thresholds for each model
        # Use expanded threshold range for LSTM (it may have skewed probabilities)
        # Logistic and RF typically have well-calibrated probabilities, so standard range is fine
        model_specific_threshold_ranges = {
            'lstm': [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]  # Wider range for LSTM
        }
        
        optimal_thresholds = threshold_optimizer.optimize_all_models(
            val_predictions, y_val, metric='f1', 
            model_specific_y_true=model_specific_y_true,
            model_specific_threshold_ranges=model_specific_threshold_ranges
        )
        
        # Store optimal thresholds (will use for test set evaluation)
        # Note: Diagnostic output is already printed in threshold_optimizer.find_optimal_threshold
        model_thresholds = {}
        for model_name, opt_result in optimal_thresholds.items():
            model_thresholds[model_name] = opt_result['threshold']
            # Summary output (detailed diagnostics already printed in threshold_optimizer)
            print(f"  {model_name}: optimal threshold = {opt_result['threshold']:.3f} "
                  f"(F1: {opt_result['f1_score']:.4f}, "
                  f"Recall: {opt_result['recall']:.4f}, "
                  f"Precision: {opt_result['precision']:.4f})")
        
        # Step 5: Predictions
        print("\nStep 5: Generating Predictions")
        predictions = {}
        
        # Logistic Regression predictions
        X_test_scaled = self.models.scaler.transform(X_test)
        predictions['logistic'] = self.models.predict_logistic_regression(X_test)
        
        # Random Forest predictions
        predictions['rf'] = self.models.predict_random_forest(X_test)
        
        # LSTM predictions (only if model exists and sequences are available)
        if self.models.lstm_model is not None and X_test_seq is not None:
            try:
                predictions['lstm'] = self.models.predict_lstm(X_test_seq)
                
                # Verify LSTM predictions are varied (not all the same class)
                lstm_pred_proba = predictions['lstm']
                lstm_pred_binary = (lstm_pred_proba > 0.5).astype(int)
                pred_dist = np.bincount(lstm_pred_binary, minlength=2)
                unique_proba_count = len(np.unique(np.round(lstm_pred_proba, decimals=2)))
                
                print(f"  LSTM Test Predictions - Class 0: {pred_dist[0]}, Class 1: {pred_dist[1]}")
                print(f"  LSTM Test Predictions - Proba range: [{lstm_pred_proba.min():.4f}, {lstm_pred_proba.max():.4f}], mean: {lstm_pred_proba.mean():.4f}")
                print(f"  LSTM Test Predictions - Unique probability values (rounded): {unique_proba_count}")
                
                # Warn if LSTM is always predicting one class
                if pred_dist[0] == 0 or pred_dist[1] == 0:
                    print(f"  ⚠️  WARNING: LSTM is always predicting one class on test set!")
                    print(f"     Class distribution: {pred_dist}")
                    print(f"     This indicates the model is not learning properly.")
                elif unique_proba_count < 5:
                    print(f"  ⚠️  WARNING: LSTM predictions have very low diversity ({unique_proba_count} unique values).")
                    print(f"     This may indicate the model is not learning properly.")
                else:
                    print(f"  ✓ LSTM predictions show reasonable diversity")
                
                # Ensure all arrays are aligned (predictions, targets, and dates should match)
                if y_test_lstm is not None and dates_test_lstm is not None:
                    pred_len = len(predictions['lstm'])
                    target_len = min(pred_len, len(y_test_lstm), len(dates_test_lstm))
                    
                    # Align all to the minimum length
                    predictions['lstm'] = predictions['lstm'][:target_len]
                    y_test_lstm = y_test_lstm[:target_len]
                    dates_test_lstm = dates_test_lstm[:target_len]
                    
                    # Verify final alignment
                    if len(predictions['lstm']) != len(y_test_lstm) or len(y_test_lstm) != len(dates_test_lstm):
                        print(f"Warning: Final alignment issue - predictions={len(predictions['lstm'])}, y_test={len(y_test_lstm)}, dates={len(dates_test_lstm)}")
            except Exception as e:
                print(f"Error making LSTM predictions: {str(e)}")
                print(f"Continuing without LSTM predictions for {symbol}")
                predictions['lstm'] = None
        else:
            predictions['lstm'] = None
            print("LSTM model not available, skipping LSTM predictions")
        
        # Step 6: Explainability Analysis
        print("\nStep 6: Explainability Analysis")
        models_dict = {
            'logistic': self.models.logistic_model,
            'rf': self.models.random_forest_model,
            'lstm': self.models.lstm_model
        }
        
        self.explainability_analyzer = ExplainabilityAnalyzer(models_dict, feature_names)
        
        # Prepare LSTM data if available
        lstm_data = None
        if self.models.lstm_model is not None and predictions.get('lstm') is not None:
            lstm_data = {
                'lstm_predictions': predictions['lstm'],
                'y_test_lstm': y_test_lstm,
                'dates_test_lstm': dates_test_lstm,
                'X_test_seq': X_test_seq,
                'lstm_scaler': self.models.lstm_scaler if hasattr(self.models, 'lstm_scaler') else None
            }
        
        # Get test prices for temporal analysis (market conditions)
        test_prices_for_analysis = None
        if 'df_engineered' in locals():
            test_start_idx = len(X_train) + len(X_val)
            test_prices_for_analysis = df_engineered['Close'].values[test_start_idx:test_start_idx + len(y_test)]
        
        # Generate explainability report (now handles LSTM in the main loop)
        explainability_results = self.explainability_analyzer.generate_explainability_report(
            X_train, X_test, y_train, y_test, 
            dates_train, dates_test, 
            scaler=self.models.scaler, symbol=symbol,
            lstm_data=lstm_data, optimal_thresholds=model_thresholds,
            test_prices=test_prices_for_analysis
        )
        
        # Step 7: Lag Detection
        print("\nStep 7: Lag Detection Analysis")
        lag_results = {}
        
        for model_name in ['logistic', 'rf']:
            lag_results[model_name] = self.lag_detector.comprehensive_lag_analysis(
                predictions[model_name], y_test, dates_test, model_name
            )
        
        # LSTM lag detection (only if LSTM model exists)
        if predictions.get('lstm') is not None and y_test_lstm is not None and dates_test_lstm is not None:
            lag_results['lstm'] = self.lag_detector.comprehensive_lag_analysis(
                predictions['lstm'], y_test_lstm, dates_test_lstm, 'lstm'
            )
        else:
            lag_results['lstm'] = {'summary': {'model_name': 'lstm', 'overall_reliability': 'not_available'}}
        
        # Step 8: Ensemble Analysis
        print("\nStep 8: Ensemble Analysis")
        self.ensemble = EnsemblePredictor()
        
        # Add models to ensemble
        if predictions.get('lstm') is not None and y_test_lstm is not None:
            # Align all predictions to LSTM length (shortest)
            lstm_len = len(predictions['lstm'])
            self.ensemble.add_model('logistic_regression', predictions['logistic'][:lstm_len])
            self.ensemble.add_model('random_forest', predictions['rf'][:lstm_len])
            self.ensemble.add_model('lstm', predictions['lstm'])
            y_ensemble_test = y_test_lstm
        else:
            # Use logistic and RF only if LSTM is not available
            min_len = min(len(predictions['logistic']), len(predictions['rf']))
            self.ensemble.add_model('logistic_regression', predictions['logistic'][:min_len])
            self.ensemble.add_model('random_forest', predictions['rf'][:min_len])
            y_ensemble_test = y_test[:min_len]
            print("  Note: LSTM not available, using Logistic Regression and Random Forest only")
        
        # Compare ensemble with individual models (using performance-weighted ensemble)
        # Use average optimal threshold for ensemble if available
        ensemble_threshold = np.mean(list(model_thresholds.values())) if model_thresholds else 0.5
        ensemble_comparison = self.ensemble.compare_with_individual_models(
            y_ensemble_test, threshold=ensemble_threshold
        )
        
        # Step 8.5: Baseline Evaluation
        print("\nStep 8.5: Baseline Evaluation")
        # Get closing prices for test set from engineered dataframe
        # The test set corresponds to the last portion of the engineered dataframe
        test_start_idx = len(X_train) + len(X_val)
        # Get prices from the original raw data, matching the test indices
        # Since train_test_split with shuffle=False preserves order, we can use indices
        all_prices = df_raw['Close'].values
        # After feature engineering, some rows are dropped (NaN removal)
        # So we need to get prices from df_engineered which has the same indices as X, y
        test_prices = df_engineered['Close'].values[test_start_idx:test_start_idx + len(y_test)]
        
        # Verify we have matching lengths for baseline evaluation
        if len(test_prices) != len(y_test):
            min_len = min(len(test_prices), len(y_test))
            test_prices = test_prices[:min_len]
            y_test_for_baseline = y_test[:min_len]
            print(f"  Warning: Aligned test prices and labels to length {min_len} for baseline evaluation")
        else:
            y_test_for_baseline = y_test
        
        # Evaluate baselines
        baseline_results = self.baselines.evaluate_all_baselines(
            test_prices, y_test_for_baseline, lookback_days=LOOKBACK_DAYS
        )
        
        # Print baseline results with verification
        rw_f1 = baseline_results['random_walk']['f1_score']
        sma20_f1 = baseline_results['sma_20']['f1_score']
        sma50_f1 = baseline_results['sma_50']['f1_score']
        
        print(f"  Random Walk - Acc: {baseline_results['random_walk']['accuracy']:.4f}, F1: {rw_f1:.4f}")
        print(f"  SMA-20 - Acc: {baseline_results['sma_20']['accuracy']:.4f}, F1: {sma20_f1:.4f}")
        print(f"  SMA-50 - Acc: {baseline_results['sma_50']['accuracy']:.4f}, F1: {sma50_f1:.4f}")
        
        # Verify baseline F1 is reasonable (should be ~0.50-0.55, not 1.0)
        if rw_f1 > 0.95:
            print(f"  ⚠️  WARNING: Random Walk baseline F1 = {rw_f1:.4f} is suspiciously high (>0.95).")
            print(f"     This may indicate data leakage. Expected: ~0.50-0.55")
        elif rw_f1 < 0.45:
            print(f"  ⚠️  WARNING: Random Walk baseline F1 = {rw_f1:.4f} is lower than expected.")
            print(f"     Expected: ~0.50-0.55. This may indicate a problem with the baseline implementation.")
        else:
            print(f"  ✓ Baseline F1 score is reasonable (expected: ~0.50-0.55)")
        
        # Step 9: Skip individual visualizations - will generate aggregated ones after all stocks
        print("\nStep 9: Results stored (aggregated visualizations will be generated after all stocks)")
        
        # Step 10: Store Results
        results = {
            'symbol': symbol,
            'predictions': predictions,
            'explainability_results': explainability_results,
            'lag_results': lag_results,
            'ensemble_comparison': ensemble_comparison,
            'baseline_results': baseline_results,
            'optimal_thresholds': model_thresholds,
            'feature_names': feature_names,
            'test_metrics': {
                'logistic': explainability_results['logistic']['classification_report'],
                'rf': explainability_results['rf']['classification_report'],
            },
            # Store X_test for non-LSTM SHAP visualization
            'X_test': X_test[:100] if len(X_test) > 100 else X_test
        }
        
        self.results[symbol] = results
        
        # Step 10.5: Summary Comparison with Baseline
        print(f"\n{'='*60}")
        print(f"Performance Summary for {symbol}")
        print(f"{'='*60}")
        
        # Baseline F1
        baseline_f1_raw = baseline_results['random_walk']['f1_score']
        baseline_f1 = float(baseline_f1_raw) if not isinstance(baseline_f1_raw, (list, tuple)) else float(baseline_f1_raw[0])
        print(f"\nBaseline (Random Walk): F1 = {baseline_f1:.4f}")
        
        def _to_float(value, default=0.0):
            """Safely convert metric to float."""
            if value is None:
                return default
            try:
                if hasattr(value, 'item'):
                    return float(value.item())
                return float(value)
            except Exception:
                return default
        
        # Model F1 scores (from classification reports)
        logistic_f1 = _to_float(
            explainability_results.get('logistic', {}).get('classification_report', {}).get('weighted avg', {}).get('f1-score', 0)
        )
        rf_f1 = _to_float(
            explainability_results.get('rf', {}).get('classification_report', {}).get('weighted avg', {}).get('f1-score', 0)
        )
        lstm_f1_value = None
        if 'lstm' in explainability_results:
            lstm_f1_value = _to_float(
                explainability_results.get('lstm', {}).get('classification_report', {}).get('weighted avg', {}).get('f1-score', 0),
                default=None
            )
        
        print(f"\nModel Performance (F1 scores):")
        print(f"  Logistic Regression: F1 = {logistic_f1:.4f} (improvement: {logistic_f1 - baseline_f1:+.4f})")
        print(f"  Random Forest:       F1 = {rf_f1:.4f} (improvement: {rf_f1 - baseline_f1:+.4f})")
        if lstm_f1_value is not None:
            print(f"  LSTM:                F1 = {lstm_f1_value:.4f} (improvement: {lstm_f1_value - baseline_f1:+.4f})")
        else:
            print(f"  LSTM:                Not available")
        
        # Ensemble F1 (if available)
        ensemble_f1 = None
        if isinstance(ensemble_comparison, dict) and 'f1_score' in ensemble_comparison:
            ensemble_f1 = _to_float(ensemble_comparison['f1_score'], default=None)
        elif hasattr(ensemble_comparison, 'loc'):
            try:
                row = ensemble_comparison.loc[ensemble_comparison['model'] == 'ensemble_performance_weighted']
                if row.empty:
                    row = ensemble_comparison.loc[ensemble_comparison['type'] == 'ensemble']
                if not row.empty and 'f1_score' in row.columns:
                    ensemble_f1 = _to_float(row.iloc[0]['f1_score'], default=None)
            except Exception:
                pass
        
        if ensemble_f1 is not None:
            print(f"  Ensemble:            F1 = {ensemble_f1:.4f} (improvement: {ensemble_f1 - baseline_f1:+.4f})")
        else:
            print(f"  Ensemble:            Not available")
        
        print(f"\n{'='*60}")
        print(f"Completed processing {symbol}")
        print(f"{'='*60}\n")
        
        return results
    
    def run_all_stocks(self, use_saved_data=True):
        """Run pipeline for all configured stocks"""
        # First, try to load or fetch data for all stocks at once (more efficient)
        print("="*60)
        print("Pre-fetching data for all stocks")
        print("="*60)
        
        stock_data = self.data_collector.load_data() if use_saved_data else None
        if stock_data is None:
            stock_data = {}
        
        # Check which stocks need data
        missing_stocks = [s for s in STOCKS if s not in stock_data]
        
        if missing_stocks:
            print(f"Need to fetch data for: {', '.join(missing_stocks)}")
            # Fetch only missing stocks (one at a time to avoid rate limiting)
            for symbol in missing_stocks:
                print(f"\nFetching {symbol}...")
                single_data = self.data_collector.fetch_single_stock(symbol)
                if single_data and symbol in single_data:
                    stock_data.update(single_data)
                    # Save after each successful fetch
                    self.data_collector.save_data(stock_data)
                    print(f"✓ {symbol} fetched and saved")
                else:
                    print(f"✗ Failed to fetch {symbol}")
                # Small delay to avoid rate limiting
                import time
                time.sleep(2)  # 2 second delay to reduce rate limiting
        else:
            print("✓ All stocks have saved data available")
        
        print("\n" + "="*60)
        print("Starting pipeline for each stock")
        print("="*60 + "\n")
        
        # Now run pipeline for each stock (data should already be available)
        for symbol in STOCKS:
            if symbol not in stock_data:
                print(f"\n⚠ Skipping {symbol} - no data available\n")
                continue
            try:
                self.run_full_pipeline(symbol, use_saved_data=True)  # Use saved data now
            except Exception as e:
                print(f"Error processing {symbol}: {str(e)}")
                import traceback
                traceback.print_exc()
                continue
        
        # Generate aggregated visualizations after all stocks are processed
        print("\n" + "="*60)
        print("Generating Aggregated Visualizations (17 figures for all stocks)")
        print("="*60 + "\n")
        self.generate_aggregated_visualizations()
        
        return self.results
    
    def generate_aggregated_visualizations(self):
        """Generate 17 aggregated visualizations combining data from all stocks"""
        if not self.results:
            print("No results available for visualization")
            return
        
        print("Generating aggregated visualizations...")
        
        # 1-3. Feature Importance (3 models)
        for model_name in ['logistic', 'rf', 'lstm']:
            self.visualizer.plot_feature_importance_aggregated(
                self.results, model_name
            )
        
        # 4-6. SHAP Summary (3 models)
        for model_name in ['logistic', 'rf', 'lstm']:
            self.visualizer.plot_shap_summary_aggregated(
                self.results, model_name
            )
        
        # 7-9. Confidence Analysis (3 models)
        for model_name in ['logistic', 'rf', 'lstm']:
            self.visualizer.plot_confidence_distribution_aggregated(
                self.results, model_name
            )
        
        # 10-12. Temporal Performance (3 models)
        for model_name in ['logistic', 'rf', 'lstm']:
            self.visualizer.plot_temporal_performance_aggregated(
                self.results, model_name
            )
        
        # 13-15. Lag Analysis (3 models)
        for model_name in ['logistic', 'rf', 'lstm']:
            self.visualizer.plot_lag_analysis_aggregated(
                self.results, model_name
            )
        
        # 16. Model Comparison
        self.visualizer.plot_model_comparison_aggregated(self.results)
        
        # 17. Confusion Matrices
        self.visualizer.plot_confusion_matrices_aggregated(self.results)
        
        print(f"\n✓ Generated 17 aggregated visualizations")
    
    def clean_results_for_pickling(self, results):
        """
        Remove unpicklable objects from results dictionary before saving.
        SHAP explainers contain nested functions and TensorFlow models that can't be pickled.
        Selectively copies only picklable objects to avoid errors.
        """
        cleaned_results = {}
        
        for symbol, result in results.items():
            # Start with a shallow copy of the result
            cleaned_result = {}
            
            # Copy all top-level keys except we'll clean explainability_results
            for key, value in result.items():
                if key == 'explainability_results':
                    # Clean explainability results
                    cleaned_exp_results = {}
                    for model_name, model_results in value.items():
                        cleaned_model_results = {}
                        for exp_key, exp_value in model_results.items():
                            # Skip SHAP explainers (unpicklable)
                            if exp_key == 'shap_explainer':
                                print(f"  Removed SHAP explainer for {model_name} ({symbol})")
                                continue
                            # Copy all other values (SHAP values, feature importance, etc.)
                            cleaned_model_results[exp_key] = exp_value
                        
                        cleaned_exp_results[model_name] = cleaned_model_results
                    
                    cleaned_result[key] = cleaned_exp_results
                else:
                    # Copy other keys as-is
                    cleaned_result[key] = value
            
            cleaned_results[symbol] = cleaned_result
        
        return cleaned_results


if __name__ == "__main__":
    # Initialize pipeline
    pipeline = StockPredictionPipeline()
    
    # Run for all stocks
    print("Starting Stock Prediction Pipeline with Explainability")
    print(f"Processing stocks: {STOCKS}")
    
    results = pipeline.run_all_stocks(use_saved_data=True)
    
    # Clean results to remove unpicklable objects (SHAP explainers, etc.)
    print("\nCleaning results for saving (removing unpicklable objects)...")
    cleaned_results = pipeline.clean_results_for_pickling(results)
    
    # Save results
    import joblib
    joblib.dump(cleaned_results, os.path.join('outputs', 'results.pkl'))
    print("\nPipeline completed! Results saved to outputs/results.pkl")
    print("Note: SHAP explainers were removed before saving (they contain unpicklable objects)")
    print("SHAP values are still saved and can be used for analysis")
    print(f"Generated visualizations saved to outputs/figures/ directory")

