"""
Example usage script
Demonstrates how to use individual components of the system
"""

from data_collector import DataCollector
from feature_engineer import FeatureEngineer
from models import StockPredictorModels
from explainability import ExplainabilityAnalyzer
from lag_detection import LagDetector
from ensemble import EnsemblePredictor
from visualizations import VisualizationGenerator
from config import TEST_SIZE, RANDOM_STATE
from sklearn.model_selection import train_test_split
import numpy as np


def example_single_stock():
    """Example: Process a single stock"""
    
    symbol = 'AAPL'
    
    # Step 1: Collect data
    print(f"Step 1: Collecting data for {symbol}")
    collector = DataCollector()
    stock_data = collector.collect_all_stocks()
    df = stock_data[symbol]
    
    # Step 2: Engineer features
    print("Step 2: Engineering features")
    engineer = FeatureEngineer()
    df_engineered = engineer.engineer_features(df)
    X, y, feature_names = engineer.prepare_model_data(df_engineered)
    
    # Step 3: Split data
    print("Step 3: Splitting data")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=False
    )
    
    # Create validation set
    val_size = int(0.2 * len(X_train))
    X_val = X_train[-val_size:]
    y_val = y_train[-val_size:]
    X_train = X_train[:-val_size]
    y_train = y_train[:-val_size]
    
    # Step 4: Train models
    print("Step 4: Training models")
    models = StockPredictorModels()
    models.feature_names = feature_names
    
    # Train Logistic Regression
    models.train_logistic_regression(X_train, y_train, X_val, y_val)
    
    # Train Random Forest
    models.train_random_forest(X_train, y_train, X_val, y_val)
    
    # For LSTM, prepare sequences
    X_train_seq, y_train_seq = models.prepare_lstm_data(X_train, y_train)
    X_val_seq, y_val_seq = models.prepare_lstm_data(X_val, y_val)
    
    # Train LSTM
    models.train_lstm(X_train_seq, y_train_seq, X_val_seq, y_val_seq)
    
    # Step 5: Make predictions
    print("Step 5: Making predictions")
    X_test_scaled = models.scaler.transform(X_test)
    predictions_lr = models.predict_logistic_regression(X_test)
    predictions_rf = models.predict_random_forest(X_test)
    
    # LSTM predictions
    X_test_seq, _ = models.prepare_lstm_data(
        np.vstack([X_train[-60:], X_test]), 
        np.hstack([y_train[-60:], y_test])
    )
    predictions_lstm = models.predict_lstm(X_test_seq)
    
    # Step 6: Explainability
    print("Step 6: Explainability analysis")
    models_dict = {
        'logistic': models.logistic_model,
        'rf': models.random_forest_model,
        'lstm': models.lstm_model
    }
    
    analyzer = ExplainabilityAnalyzer(models_dict, feature_names)
    
    # Feature importance
    importance_lr = analyzer.calculate_feature_importance_logistic(
        models.logistic_model, X_test_scaled
    )
    print("\nTop 5 Features (Logistic Regression):")
    print(importance_lr.head(5))
    
    importance_rf = analyzer.calculate_feature_importance_rf(models.random_forest_model)
    print("\nTop 5 Features (Random Forest):")
    print(importance_rf.head(5))
    
    # Step 7: Lag detection
    print("\nStep 7: Lag detection")
    detector = LagDetector()
    
    y_pred_lr = (predictions_lr > 0.5).astype(int)
    lag_results_lr = detector.detect_lag(y_pred_lr, y_test)
    print(f"Optimal Lag (Logistic Regression): {lag_results_lr['optimal_lag']} days")
    print(f"Has Lag Issue: {lag_results_lr['has_lag_issue']}")
    
    # Step 8: Ensemble
    print("\nStep 8: Ensemble prediction")
    ensemble = EnsemblePredictor()
    ensemble.add_model('logistic', predictions_lr[:len(predictions_lstm)])
    ensemble.add_model('rf', predictions_rf[:len(predictions_lstm)])
    ensemble.add_model('lstm', predictions_lstm)
    
    comparison = ensemble.compare_with_individual_models(y_test[:len(predictions_lstm)])
    print("\nModel Comparison:")
    print(comparison)
    
    print("\nExample completed successfully!")


if __name__ == "__main__":
    example_single_stock()



