"""
Ensemble Prediction Module
Combines predictions from multiple models
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from config import ENSEMBLE_WEIGHTS


class EnsemblePredictor:
    """Combines predictions from multiple models"""
    
    def __init__(self, weights=None):
        """
        Initialize ensemble predictor
        
        Args:
            weights: Dictionary with model weights (default from config)
        """
        self.weights = weights if weights else ENSEMBLE_WEIGHTS
        self.models = {}
        
    def add_model(self, model_name, predictions):
        """
        Add model predictions to ensemble
        
        Args:
            model_name: Name of the model
            predictions: Prediction probabilities
        """
        self.models[model_name] = predictions
    
    def calculate_performance_weights(self, y_true, threshold=0.5, min_f1=0.10):
        """
        Calculate weights based on model F1 scores
        
        Args:
            y_true: True labels
            threshold: Classification threshold
            min_f1: Minimum F1 score to include model (default 0.10)
            
        Returns:
            Dictionary with model weights based on F1 scores
        """
        performance_weights = {}
        f1_scores = {}
        
        # Calculate F1 score for each model
        for model_name, predictions in self.models.items():
            y_pred = (predictions > threshold).astype(int)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            f1_scores[model_name] = f1
            
            # Only include models with F1 >= min_f1
            if f1 >= min_f1:
                performance_weights[model_name] = f1
            else:
                print(f"  Excluding {model_name} from ensemble (F1={f1:.4f} < {min_f1})")
        
        # Normalize weights to sum to 1
        total_weight = sum(performance_weights.values())
        if total_weight > 0:
            performance_weights = {k: v / total_weight for k, v in performance_weights.items()}
        else:
            # Fallback: equal weights if all models filtered out
            print("  Warning: All models filtered out, using equal weights")
            performance_weights = {name: 1.0 / len(self.models) for name in self.models.keys()}
        
        return performance_weights, f1_scores
    
    def weighted_average(self, predictions_dict, weights=None):
        """
        Calculate weighted average of predictions
        
        Args:
            predictions_dict: Dictionary with model predictions
            weights: Optional dictionary with model weights (if None, uses self.weights)
            
        Returns:
            Ensemble predictions
        """
        # Use provided weights or fall back to self.weights
        use_weights = weights if weights is not None else self.weights
        
        # Normalize weights to sum to 1
        total_weight = sum(use_weights.get(name, 0) for name in predictions_dict.keys())
        
        if total_weight == 0:
            # Equal weights if no weights specified
            weight_sum = len(predictions_dict)
            ensemble_pred = sum(predictions_dict.values()) / weight_sum
        else:
            # Weighted average
            ensemble_pred = np.zeros(len(list(predictions_dict.values())[0]))
            for name, pred in predictions_dict.items():
                weight = use_weights.get(name, 0) / total_weight
                ensemble_pred += weight * pred
        
        return ensemble_pred
    
    def majority_voting(self, predictions_dict, threshold=0.5):
        """
        Majority voting ensemble
        
        Args:
            predictions_dict: Dictionary with model predictions
            threshold: Threshold for binary classification
            
        Returns:
            Ensemble predictions (binary)
        """
        binary_predictions = {}
        for name, pred in predictions_dict.items():
            binary_predictions[name] = (pred > threshold).astype(int)
        
        # Sum binary predictions and take majority
        ensemble_pred = sum(binary_predictions.values()) >= (len(binary_predictions) / 2)
        return ensemble_pred.astype(int)
    
    def predict_ensemble(self, method='weighted_average', threshold=0.5, use_performance_weights=False, y_true=None):
        """
        Generate ensemble predictions
        
        Args:
            method: 'weighted_average' or 'majority_voting'
            threshold: Threshold for binary classification
            use_performance_weights: If True, calculate weights based on F1 scores
            y_true: True labels (required if use_performance_weights=True)
            
        Returns:
            Ensemble predictions
        """
        if not self.models:
            raise ValueError("No models added to ensemble")
        
        if method == 'weighted_average':
            # Use performance-based weights if requested
            if use_performance_weights:
                if y_true is None:
                    raise ValueError("y_true required when use_performance_weights=True")
                performance_weights, _ = self.calculate_performance_weights(y_true, threshold)
                ensemble_proba = self.weighted_average(self.models, weights=performance_weights)
            else:
                ensemble_proba = self.weighted_average(self.models)
            ensemble_pred = (ensemble_proba > threshold).astype(int)
            return ensemble_pred, ensemble_proba
        elif method == 'majority_voting':
            ensemble_pred = self.majority_voting(self.models, threshold)
            # For majority voting, we approximate probabilities
            ensemble_proba = ensemble_pred.astype(float)
            return ensemble_pred, ensemble_proba
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def evaluate_ensemble(self, y_true, method='weighted_average', threshold=0.5, use_performance_weights=False):
        """
        Evaluate ensemble performance
        
        Args:
            y_true: True labels
            method: Ensemble method
            threshold: Classification threshold
            use_performance_weights: If True, use F1-based weights
            
        Returns:
            Dictionary with evaluation metrics
        """
        y_pred, y_pred_proba = self.predict_ensemble(method, threshold, use_performance_weights, y_true)
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0)
        }
        
        return metrics, y_pred, y_pred_proba
    
    def compare_with_individual_models(self, y_true, threshold=0.5, use_performance_weights=True):
        """
        Compare ensemble performance with individual models
        
        Args:
            y_true: True labels
            threshold: Classification threshold
            use_performance_weights: If True, use F1-based weights for ensemble
            
        Returns:
            DataFrame with comparison metrics
        """
        results = []
        
        # Individual model performance
        for model_name, predictions in self.models.items():
            y_pred = (predictions > threshold).astype(int)
            results.append({
                'model': model_name,
                'type': 'individual',
                'accuracy': accuracy_score(y_true, y_pred),
                'precision': precision_score(y_true, y_pred, zero_division=0),
                'recall': recall_score(y_true, y_pred, zero_division=0),
                'f1_score': f1_score(y_true, y_pred, zero_division=0)
            })
        
        # Ensemble performance (weighted average with performance weights)
        ensemble_metrics, _, _ = self.evaluate_ensemble(
            y_true, 'weighted_average', threshold, 
            use_performance_weights=use_performance_weights
        )
        ensemble_name = 'ensemble_performance_weighted' if use_performance_weights else 'ensemble_weighted'
        results.append({
            'model': ensemble_name,
            'type': 'ensemble',
            **ensemble_metrics
        })
        
        # Also include fixed-weight ensemble for comparison
        ensemble_metrics_fixed, _, _ = self.evaluate_ensemble(
            y_true, 'weighted_average', threshold, 
            use_performance_weights=False
        )
        results.append({
            'model': 'ensemble_fixed_weights',
            'type': 'ensemble',
            **ensemble_metrics_fixed
        })
        
        # Ensemble performance (majority voting)
        ensemble_metrics_mv, _, _ = self.evaluate_ensemble(y_true, 'majority_voting', threshold)
        results.append({
            'model': 'ensemble_majority',
            'type': 'ensemble',
            **ensemble_metrics_mv
        })
        
        comparison_df = pd.DataFrame(results)
        return comparison_df
    
    def explain_ensemble_performance(self, y_true, threshold=0.5, use_performance_weights=True):
        """
        Explain why ensemble succeeds or fails compared to individual models
        
        Args:
            y_true: True labels
            threshold: Classification threshold
            use_performance_weights: If True, use F1-based weights
            
        Returns:
            Dictionary with performance explanation
        """
        # Get individual model performances
        individual_performances = {}
        for model_name, predictions in self.models.items():
            y_pred = (predictions > threshold).astype(int)
            individual_performances[model_name] = {
                'f1': f1_score(y_true, y_pred, zero_division=0),
                'accuracy': accuracy_score(y_true, y_pred, zero_division=0),
                'precision': precision_score(y_true, y_pred, zero_division=0),
                'recall': recall_score(y_true, y_pred, zero_division=0)
            }
        
        # Get ensemble performance
        ensemble_metrics, _, _ = self.evaluate_ensemble(
            y_true, 'weighted_average', threshold, use_performance_weights=use_performance_weights
        )
        
        # Find best individual model
        best_individual = max(individual_performances.items(), key=lambda x: x[1]['f1'])
        best_model_name, best_model_metrics = best_individual
        
        # Calculate improvement
        f1_improvement = ensemble_metrics['f1_score'] - best_model_metrics['f1']
        accuracy_improvement = ensemble_metrics['accuracy'] - best_model_metrics['accuracy']
        
        # Determine if ensemble is better
        ensemble_better = f1_improvement > 0
        
        # Get performance weights if using them
        weights_info = {}
        if use_performance_weights:
            performance_weights, f1_scores = self.calculate_performance_weights(y_true, threshold)
            weights_info = {
                'weights': performance_weights,
                'f1_scores': f1_scores,
                'models_included': list(performance_weights.keys()),
                'models_excluded': [m for m in self.models.keys() if m not in performance_weights]
            }
        
        explanation = {
            'ensemble_f1': ensemble_metrics['f1_score'],
            'best_individual_f1': best_model_metrics['f1'],
            'best_individual_model': best_model_name,
            'f1_improvement': f1_improvement,
            'accuracy_improvement': accuracy_improvement,
            'ensemble_better': ensemble_better,
            'improvement_percentage': (f1_improvement / best_model_metrics['f1'] * 100) if best_model_metrics['f1'] > 0 else 0.0,
            'individual_performances': individual_performances,
            'weights_info': weights_info,
            'explanation': self._generate_explanation_text(
                ensemble_better, f1_improvement, best_model_name, weights_info
            )
        }
        
        return explanation
    
    def _generate_explanation_text(self, ensemble_better, f1_improvement, best_model, weights_info):
        """Generate human-readable explanation"""
        if ensemble_better:
            explanation = f"Ensemble performs better than best individual model ({best_model}) "
            explanation += f"by {f1_improvement:.4f} F1 score ({abs(f1_improvement)/max(0.01, abs(f1_improvement))*100:.1f}% improvement). "
        else:
            explanation = f"Ensemble performs worse than best individual model ({best_model}) "
            explanation += f"by {abs(f1_improvement):.4f} F1 score. "
        
        if weights_info and 'weights' in weights_info:
            explanation += f"Using performance-weighted ensemble with weights: {weights_info['weights']}. "
            if weights_info.get('models_excluded'):
                explanation += f"Excluded models with F1 < 0.10: {weights_info['models_excluded']}. "
        
        return explanation
    
    def model_contribution_analysis(self, y_true, threshold=0.5, use_performance_weights=True):
        """
        Analyze contribution of each model to ensemble performance
        
        Args:
            y_true: True labels
            threshold: Classification threshold
            use_performance_weights: If True, use F1-based weights
            
        Returns:
            DataFrame with model contribution analysis
        """
        contributions = []
        
        # Get individual model performances
        for model_name, predictions in self.models.items():
            y_pred = (predictions > threshold).astype(int)
            individual_f1 = f1_score(y_true, y_pred, zero_division=0)
            
            # Get weight if using performance weights
            weight = 0.0
            if use_performance_weights:
                performance_weights, _ = self.calculate_performance_weights(y_true, threshold)
                weight = performance_weights.get(model_name, 0.0)
            else:
                weight = self.weights.get(model_name, 0.0)
                # Normalize
                total_weight = sum(self.weights.get(m, 0) for m in self.models.keys())
                if total_weight > 0:
                    weight = weight / total_weight
            
            contributions.append({
                'model': model_name,
                'individual_f1': individual_f1,
                'weight': weight,
                'contribution_score': individual_f1 * weight,  # Weighted contribution
                'included_in_ensemble': weight > 0
            })
        
        df = pd.DataFrame(contributions)
        
        # Calculate ensemble F1 for comparison
        ensemble_metrics, _, _ = self.evaluate_ensemble(
            y_true, 'weighted_average', threshold, use_performance_weights=use_performance_weights
        )
        df['ensemble_f1'] = ensemble_metrics['f1_score']
        
        # Calculate how much each model contributes to ensemble improvement
        best_individual_f1 = df['individual_f1'].max()
        df['improvement_contribution'] = df['contribution_score'] - (df['individual_f1'] * (1.0 / len(self.models)))
        
        return df



