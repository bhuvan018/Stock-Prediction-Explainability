"""
Model Implementation Module
Contains implementations for Logistic Regression, Random Forest, and LSTM
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
# Use keras directly (Keras 3.x is installed as standalone package)
import keras  # type: ignore
from keras.models import Sequential  # type: ignore
from keras.layers import LSTM, Dense, Dropout  # type: ignore
from keras.optimizers import Adam  # type: ignore
from keras.callbacks import EarlyStopping  # type: ignore
import joblib
import os
from config import (
    TEST_SIZE, RANDOM_STATE, LSTM_SEQUENCE_LENGTH, 
    LSTM_EPOCHS, LSTM_BATCH_SIZE, LSTM_UNITS, MODELS_DIR
)


class StockPredictorModels:
    """Container class for all prediction models"""
    
    def __init__(self):
        self.logistic_model = None
        self.random_forest_model = None
        self.lstm_model = None
        self.scaler = StandardScaler()  # For logistic regression
        self.lstm_scaler = MinMaxScaler()  # Separate scaler for LSTM (scales features to 0-1 range)
        self.feature_names = None
        
    def prepare_lstm_data(self, X, y, sequence_length=LSTM_SEQUENCE_LENGTH):
        """
        Prepare data for LSTM (sequence format)
        
        Args:
            X: Feature matrix (2D array: n_samples, n_features)
            y: Target vector (1D array)
            sequence_length: Length of sequences
            
        Returns:
            X_seq: Sequential features (3D array: n_samples, sequence_length, n_features)
            y_seq: Sequential targets (1D array)
        """
        # Convert to numpy arrays if needed
        X = np.array(X)
        y = np.array(y)
        
        # Ensure X is 2D
        if len(X.shape) == 1:
            X = X.reshape(-1, 1)
        elif len(X.shape) != 2:
            raise ValueError(f"X must be 2D (n_samples, n_features), got shape: {X.shape}")
        
        # Check if we have enough data
        if len(X) < sequence_length:
            raise ValueError(f"Not enough data for sequences. Need at least {sequence_length} samples, got {len(X)}")
        
        if len(X) != len(y):
            raise ValueError(f"X and y must have same length. Got X: {len(X)}, y: {len(y)}")
        
        n_samples = len(X) - sequence_length
        n_features = X.shape[1]
        
        # Pre-allocate arrays for efficiency
        X_seq = np.zeros((n_samples, sequence_length, n_features))
        y_seq = np.zeros(n_samples)
        
        # Create sequences
        for i in range(sequence_length, len(X)):
            idx = i - sequence_length
            X_seq[idx] = X[i-sequence_length:i]
            y_seq[idx] = y[i]
        
        return X_seq, y_seq
    
    def train_logistic_regression(self, X_train, y_train, X_val, y_val):
        """Train Logistic Regression model"""
        print("Training Logistic Regression...")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # Train model
        self.logistic_model = LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=1000,
            solver='lbfgs',
            class_weight='balanced'
        )
        self.logistic_model.fit(X_train_scaled, y_train)
        
        # Evaluate
        train_score = self.logistic_model.score(X_train_scaled, y_train)
        val_score = self.logistic_model.score(X_val_scaled, y_val)
        
        print(f"Logistic Regression - Train Score: {train_score:.4f}, Val Score: {val_score:.4f}")
        
        return self.logistic_model
    
    def train_random_forest(self, X_train, y_train, X_val, y_val):
        """Train Random Forest model"""
        print("Training Random Forest...")
        
        self.random_forest_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            class_weight='balanced',
            n_jobs=-1
        )
        self.random_forest_model.fit(X_train, y_train)
        
        # Evaluate
        train_score = self.random_forest_model.score(X_train, y_train)
        val_score = self.random_forest_model.score(X_val, y_val)
        
        print(f"Random Forest - Train Score: {train_score:.4f}, Val Score: {val_score:.4f}")
        
        return self.random_forest_model
    
    def train_lstm(self, X_train, y_train, X_val, y_val):
        """Train LSTM model
        
        Args:
            X_train: Training features (2D array) or sequences (3D array)
            y_train: Training targets (1D array) or sequence targets (1D array)
            X_val: Validation features (2D array) or sequences (3D array)
            y_val: Validation targets (1D array) or sequence targets (1D array)
        """
        print("Training LSTM...")
        
        # Check if data is already in sequence format (3D) or needs preparation (2D)
        X_train = np.array(X_train)
        X_val = np.array(X_val)
        
        if len(X_train.shape) == 3:
            # Data is already in sequence format
            X_train_seq = X_train
            y_train_seq = np.array(y_train)
            X_val_seq = X_val
            y_val_seq = np.array(y_val)
        elif len(X_train.shape) == 2:
            # Data needs to be prepared into sequences
            X_train_seq, y_train_seq = self.prepare_lstm_data(X_train, y_train)
            X_val_seq, y_val_seq = self.prepare_lstm_data(X_val, y_val)
        else:
            raise ValueError(f"X_train must be 2D or 3D, got shape: {X_train.shape}")
        
        # Verify shapes
        if len(X_train_seq.shape) != 3:
            raise ValueError(f"X_train_seq must be 3D, got shape: {X_train_seq.shape}")
        if len(X_val_seq.shape) != 3:
            raise ValueError(f"X_val_seq must be 3D, got shape: {X_val_seq.shape}")
        
        # Scale features for LSTM
        # Reshape for scaling
        n_samples, n_timesteps, n_features = X_train_seq.shape
        X_train_reshaped = X_train_seq.reshape(-1, n_features)
        X_val_reshaped = X_val_seq.reshape(-1, n_features)
        
        X_train_scaled = self.lstm_scaler.fit_transform(X_train_reshaped)
        X_val_scaled = self.lstm_scaler.transform(X_val_reshaped)
        
        # Reshape back
        X_train_seq_scaled = X_train_scaled.reshape(n_samples, n_timesteps, n_features)
        n_val_samples = X_val_seq.shape[0]
        X_val_seq_scaled = X_val_scaled.reshape(n_val_samples, n_timesteps, n_features)
        
        # Build LSTM model
        self.lstm_model = Sequential()
        
        # First LSTM layer
        self.lstm_model.add(LSTM(
            units=LSTM_UNITS[0],
            return_sequences=True,
            input_shape=(n_timesteps, n_features)
        ))
        self.lstm_model.add(Dropout(0.3))  # Increased from 0.2 to 0.3 for better regularization
        
        # Second LSTM layer (if specified)
        if len(LSTM_UNITS) > 1:
            self.lstm_model.add(LSTM(units=LSTM_UNITS[1], return_sequences=False))
            self.lstm_model.add(Dropout(0.3))  # Increased from 0.2 to 0.3 for better regularization
        
        # Output layer
        self.lstm_model.add(Dense(1, activation='sigmoid'))
        
        # Compile model
        self.lstm_model.compile(
            optimizer=Adam(learning_rate=0.0005),  # Reduced from 0.001 to prevent overfitting to majority class
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Calculate class weights with moderate scaling to prevent over-compensation
        # Option A: Scale down balanced weights by 50% to reduce aggressiveness
        classes = np.unique(y_train_seq)
        class_weights = compute_class_weight('balanced', classes=classes, y=y_train_seq)
        class_weight_dict_balanced = dict(zip(classes, class_weights))
        
        # Scale down balanced weights to moderate level (50% of balanced weight impact)
        # This prevents the model from over-compensating and always predicting the minority class
        weight_scale = 0.5
        class_weight_dict = {
            k: 1.0 + (v - 1.0) * weight_scale 
            for k, v in class_weight_dict_balanced.items()
        }
        
        # Print class distribution and weights for debugging
        class_counts = np.bincount(y_train_seq.astype(int))
        print(f"  LSTM Training - Class distribution: {dict(zip(classes, class_counts))}")
        print(f"  LSTM Training - Balanced weights: {class_weight_dict_balanced}")
        print(f"  LSTM Training - Moderate weights (scaled by {weight_scale}): {class_weight_dict}")
        
        # Convert to sample weights for Keras
        sample_weights = np.array([class_weight_dict[y] for y in y_train_seq])
        
        # Early stopping
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        # Train model with class weights
        history = self.lstm_model.fit(
            X_train_seq_scaled, y_train_seq,
            batch_size=LSTM_BATCH_SIZE,
            epochs=LSTM_EPOCHS,
            validation_data=(X_val_seq_scaled, y_val_seq),
            callbacks=[early_stopping],
            sample_weight=sample_weights,
            verbose=1
        )
        
        # Evaluate
        train_loss, train_acc = self.lstm_model.evaluate(X_train_seq_scaled, y_train_seq, verbose=0)
        val_loss, val_acc = self.lstm_model.evaluate(X_val_seq_scaled, y_val_seq, verbose=0)
        
        # Monitor prediction distribution to detect class bias
        train_pred_proba = self.lstm_model.predict(X_train_seq_scaled, verbose=0).flatten()
        val_pred_proba = self.lstm_model.predict(X_val_seq_scaled, verbose=0).flatten()
        
        train_pred_binary = (train_pred_proba > 0.5).astype(int)
        val_pred_binary = (val_pred_proba > 0.5).astype(int)
        
        train_pred_dist = np.bincount(train_pred_binary, minlength=2)
        val_pred_dist = np.bincount(val_pred_binary, minlength=2)
        
        print(f"LSTM - Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
        print(f"  LSTM Training - Train prediction distribution: Class 0: {train_pred_dist[0]}, Class 1: {train_pred_dist[1]}")
        print(f"  LSTM Training - Val prediction distribution: Class 0: {val_pred_dist[0]}, Class 1: {val_pred_dist[1]}")
        print(f"  LSTM Training - Train proba range: [{train_pred_proba.min():.4f}, {train_pred_proba.max():.4f}], mean: {train_pred_proba.mean():.4f}")
        print(f"  LSTM Training - Val proba range: [{val_pred_proba.min():.4f}, {val_pred_proba.max():.4f}], mean: {val_pred_proba.mean():.4f}")
        
        # Warn if model is always predicting one class
        if train_pred_dist[0] == 0 or train_pred_dist[1] == 0:
            print(f"  WARNING: LSTM is always predicting one class on training set!")
        if val_pred_dist[0] == 0 or val_pred_dist[1] == 0:
            print(f"  WARNING: LSTM is always predicting one class on validation set!")
        
        return self.lstm_model, history
    
    def predict_logistic_regression(self, X):
        """Make predictions with Logistic Regression"""
        if self.logistic_model is None:
            raise ValueError("Logistic Regression model not trained")
        X_scaled = self.scaler.transform(X)
        return self.logistic_model.predict_proba(X_scaled)[:, 1]
    
    def predict_random_forest(self, X):
        """Make predictions with Random Forest"""
        if self.random_forest_model is None:
            raise ValueError("Random Forest model not trained")
        return self.random_forest_model.predict_proba(X)[:, 1]
    
    def predict_lstm(self, X):
        """Make predictions with LSTM"""
        if self.lstm_model is None:
            raise ValueError("LSTM model not trained")
        
        # X should already be in sequence format (3D) from prepare_lstm_data
        if len(X.shape) == 2:
            # If 2D, we can't create sequences without historical data
            # This should not happen in normal workflow, but handle it gracefully
            raise ValueError(f"X must be 3D (n_samples, sequence_length, n_features) for LSTM prediction, got shape: {X.shape}. Use prepare_lstm_data first.")
        elif len(X.shape) != 3:
            raise ValueError(f"X must be 3D (n_samples, sequence_length, n_features), got shape: {X.shape}")
        
        X_seq = X
        
        # Scale
        n_samples, n_timesteps, n_features = X_seq.shape
        X_reshaped = X_seq.reshape(-1, n_features)
        X_scaled = self.lstm_scaler.transform(X_reshaped)
        X_seq_scaled = X_scaled.reshape(n_samples, n_timesteps, n_features)
        
        return self.lstm_model.predict(X_seq_scaled, verbose=0).flatten()
    
    def save_models(self, symbol):
        """Save all trained models"""
        base_path = os.path.join(MODELS_DIR, symbol)
        os.makedirs(base_path, exist_ok=True)
        
        if self.logistic_model is not None:
            joblib.dump(self.logistic_model, os.path.join(base_path, 'logistic_model.pkl'))
            joblib.dump(self.scaler, os.path.join(base_path, 'logistic_scaler.pkl'))
        
        if self.random_forest_model is not None:
            joblib.dump(self.random_forest_model, os.path.join(base_path, 'random_forest_model.pkl'))
        
        if self.lstm_model is not None:
            self.lstm_model.save(os.path.join(base_path, 'lstm_model.h5'))
            joblib.dump(self.lstm_scaler, os.path.join(base_path, 'lstm_scaler.pkl'))
        
        if self.feature_names is not None:
            joblib.dump(self.feature_names, os.path.join(base_path, 'feature_names.pkl'))
        
        print(f"Models saved to {base_path}")
    
    def load_models(self, symbol):
        """Load saved models"""
        base_path = os.path.join(MODELS_DIR, symbol)
        
        if os.path.exists(os.path.join(base_path, 'logistic_model.pkl')):
            self.logistic_model = joblib.load(os.path.join(base_path, 'logistic_model.pkl'))
            self.scaler = joblib.load(os.path.join(base_path, 'logistic_scaler.pkl'))
        
        if os.path.exists(os.path.join(base_path, 'random_forest_model.pkl')):
            self.random_forest_model = joblib.load(os.path.join(base_path, 'random_forest_model.pkl'))
        
        if os.path.exists(os.path.join(base_path, 'lstm_model.h5')):
            self.lstm_model = keras.models.load_model(os.path.join(base_path, 'lstm_model.h5'))
            self.lstm_scaler = joblib.load(os.path.join(base_path, 'lstm_scaler.pkl'))
        
        if os.path.exists(os.path.join(base_path, 'feature_names.pkl')):
            self.feature_names = joblib.load(os.path.join(base_path, 'feature_names.pkl'))
        
        print(f"Models loaded from {base_path}")

