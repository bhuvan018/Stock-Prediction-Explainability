"""
Threshold Optimization Module
Finds optimal prediction threshold for binary classification based on F1 score
"""

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score


class ThresholdOptimizer:
    """Optimizes prediction threshold for binary classification"""
    
    def __init__(self, threshold_range=None):
        """
        Initialize threshold optimizer
        
        Args:
            threshold_range: List of thresholds to test (default: expanded range)
                            Can also be a dict with model-specific ranges
        """
        if threshold_range is None:
            # Expanded default range to handle skewed probabilities (e.g., LSTM)
            self.threshold_range = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
        elif isinstance(threshold_range, dict):
            # Model-specific threshold ranges
            self.threshold_range = threshold_range
        else:
            self.threshold_range = threshold_range
    
    def get_threshold_range_for_model(self, model_name, default_range=None):
        """
        Get threshold range for a specific model
        
        Args:
            model_name: Name of the model
            default_range: Default range to use if model-specific range not found
            
        Returns:
            List of thresholds to test
        """
        if isinstance(self.threshold_range, dict):
            return self.threshold_range.get(model_name, default_range or self._get_default_range())
        else:
            return self.threshold_range
    
    def _get_default_range(self):
        """Get default threshold range"""
        return [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
    
    def find_optimal_threshold(self, y_pred_proba, y_true, metric='f1', model_name=None, threshold_range=None):
        """
        Find optimal threshold that maximizes specified metric
        
        Args:
            y_pred_proba: Prediction probabilities
            y_true: True labels
            metric: Metric to optimize ('f1', 'accuracy', 'precision', 'recall')
            model_name: Name of the model (for model-specific threshold ranges)
            threshold_range: Optional custom threshold range (overrides default)
            
        Returns:
            Dictionary with optimal threshold and metrics
        """
        # Convert to numpy arrays and align lengths
        y_pred_proba = np.array(y_pred_proba)
        y_true = np.array(y_true)
        
        # Align lengths (take minimum length)
        min_len = min(len(y_pred_proba), len(y_true))
        if min_len == 0:
            raise ValueError("Empty arrays provided to find_optimal_threshold")
        
        y_pred_proba = y_pred_proba[:min_len]
        y_true = y_true[:min_len]
        
        # Get threshold range (prioritize: provided > model-specific > default)
        if threshold_range is not None:
            test_range = threshold_range
        elif model_name is not None:
            test_range = self.get_threshold_range_for_model(model_name)
        else:
            test_range = self._get_default_range() if isinstance(self.threshold_range, dict) else self.threshold_range
        
        # Diagnostic: print probability distribution
        if model_name:
            proba_min = y_pred_proba.min()
            proba_max = y_pred_proba.max()
            proba_mean = y_pred_proba.mean()
            proba_std = y_pred_proba.std()
            print(f"  {model_name} threshold optimization - Probabilities: min={proba_min:.4f}, max={proba_max:.4f}, mean={proba_mean:.4f}, std={proba_std:.4f}")
        
        best_threshold = 0.5
        best_score = 0.0
        all_results = []
        
        for threshold in test_range:
            y_pred = (y_pred_proba > threshold).astype(int)
            
            # Calculate metrics
            f1 = f1_score(y_true, y_pred, zero_division=0)
            accuracy = accuracy_score(y_true, y_pred)
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            
            # Select metric to optimize
            if metric == 'f1':
                score = f1
            elif metric == 'accuracy':
                score = accuracy
            elif metric == 'precision':
                score = precision
            elif metric == 'recall':
                score = recall
            else:
                raise ValueError(f"Unknown metric: {metric}")
            
            all_results.append({
                'threshold': threshold,
                'f1': f1,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'score': score
            })
            
            # Update best threshold
            if score > best_score:
                best_score = score
                best_threshold = threshold
        
        # Get metrics at optimal threshold
        optimal_y_pred = (y_pred_proba > best_threshold).astype(int)
        optimal_metrics = {
            'threshold': best_threshold,
            'f1_score': f1_score(y_true, optimal_y_pred, zero_division=0),
            'accuracy': accuracy_score(y_true, optimal_y_pred),
            'precision': precision_score(y_true, optimal_y_pred, zero_division=0),
            'recall': recall_score(y_true, optimal_y_pred, zero_division=0),
            'all_threshold_results': all_results
        }
        
        # Diagnostic: print optimal threshold and metrics
        if model_name:
            print(f"  {model_name} optimal threshold: {best_threshold:.3f} "
                  f"(F1: {optimal_metrics['f1_score']:.4f}, "
                  f"Precision: {optimal_metrics['precision']:.4f}, "
                  f"Recall: {optimal_metrics['recall']:.4f})")
            # Check if optimal threshold is at boundary (might indicate skewed probabilities)
            if best_threshold == test_range[0]:
                print(f"    Warning: Optimal threshold at lower bound ({best_threshold:.3f}), consider expanding range lower")
            elif best_threshold == test_range[-1]:
                print(f"    Warning: Optimal threshold at upper bound ({best_threshold:.3f}), consider expanding range higher")
        
        return optimal_metrics
    
    def optimize_all_models(self, predictions_dict, y_true, metric='f1', model_specific_y_true=None, model_specific_threshold_ranges=None):
        """
        Find optimal threshold for each model
        
        Args:
            predictions_dict: Dictionary with model predictions (probabilities)
            y_true: True labels (default for all models, unless model_specific_y_true is provided)
            metric: Metric to optimize
            model_specific_y_true: Optional dict with model-specific y_true values
            model_specific_threshold_ranges: Optional dict with model-specific threshold ranges
            
        Returns:
            Dictionary with optimal thresholds for each model
        """
        optimal_thresholds = {}
        
        for model_name, y_pred_proba in predictions_dict.items():
            if y_pred_proba is not None:
                # Use model-specific y_true if provided, else use default
                y_true_for_model = model_specific_y_true.get(model_name, y_true) if model_specific_y_true else y_true
                
                # Get model-specific threshold range if provided
                threshold_range = None
                if model_specific_threshold_ranges and model_name in model_specific_threshold_ranges:
                    threshold_range = model_specific_threshold_ranges[model_name]
                
                try:
                    optimal_thresholds[model_name] = self.find_optimal_threshold(
                        y_pred_proba, y_true_for_model, metric, 
                        model_name=model_name, threshold_range=threshold_range
                    )
                except ValueError as e:
                    print(f"  Warning: Could not optimize threshold for {model_name}: {str(e)}")
                    # Use default threshold if optimization fails
                    optimal_thresholds[model_name] = {
                        'threshold': 0.5,
                        'f1_score': 0.0,
                        'accuracy': 0.0,
                        'precision': 0.0,
                        'recall': 0.0,
                        'all_threshold_results': []
                    }
        
        return optimal_thresholds

