"""
Visualization Module
Creates all visualizations for the project
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import shap
import os
from config import FIGURES_DIR

# Set style
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    try:
        plt.style.use('seaborn-darkgrid')
    except:
        plt.style.use('ggplot')
sns.set_palette("husl")


class VisualizationGenerator:
    """Generates all visualizations for the project"""
    
    def __init__(self, output_dir=FIGURES_DIR):
        """
        Initialize visualization generator
        
        Args:
            output_dir: Directory to save figures
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def save_figure(self, fig, filename, dpi=300, bbox_inches='tight'):
        """Save figure to file"""
        filepath = os.path.join(self.output_dir, filename)
        fig.savefig(filepath, dpi=dpi, bbox_inches=bbox_inches)
        plt.close(fig)
        print(f"Figure saved: {filepath}")
    
    def plot_feature_importance(self, importance_df, model_name, symbol='', top_n=15):
        """Plot feature importance"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        top_features = importance_df.head(top_n)
        ax.barh(range(len(top_features)), top_features['importance'].values)
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features['feature'].values)
        ax.set_xlabel('Importance', fontsize=12)
        ax.set_title(f'Feature Importance - {model_name} ({symbol})', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        plt.tight_layout()
        
        filename = f'feature_importance_{model_name}_{symbol}.png'
        self.save_figure(fig, filename)
        return fig
    
    def plot_shap_summary(self, explainer, X_sample, shap_values, model_name, symbol='', max_display=15):
        """Plot SHAP summary"""
        try:
            # Ensure shap_values is a matrix (n_samples, n_features), not a vector
            shap_values = np.array(shap_values)
            if len(shap_values.shape) == 1:
                raise ValueError(f"SHAP values must be a matrix (n_samples, n_features), got shape {shap_values.shape}")
            
            # Ensure X_sample matches shap_values shape
            if X_sample is not None:
                X_sample = np.array(X_sample)
                # Align shapes
                min_samples = min(len(shap_values), len(X_sample))
                shap_values = shap_values[:min_samples]
                X_sample = X_sample[:min_samples]
                
                # Ensure feature dimensions match
                if shap_values.shape[1] != X_sample.shape[1]:
                    raise ValueError(f"Feature dimension mismatch: SHAP {shap_values.shape[1]} vs X_sample {X_sample.shape[1]}")
            else:
                raise ValueError("X_sample cannot be None for SHAP summary plot")
            
            # Get feature names if available
            feature_names = None
            if hasattr(explainer, 'feature_names'):
                feature_names = explainer.feature_names
            elif hasattr(explainer, 'data') and explainer.data is not None:
                # Try to infer from explainer data
                pass
            
            fig = plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X_sample, feature_names=feature_names, 
                            max_display=max_display, show=False)
            plt.title(f'SHAP Summary Plot - {model_name} ({symbol})', fontsize=14, fontweight='bold', pad=20)
            plt.tight_layout()
            
            filename = f'shap_summary_{model_name}_{symbol}.png'
            self.save_figure(fig, filename)
            return fig
        except Exception as e:
            print(f"Error creating SHAP plot: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
    
    def plot_confidence_distribution(self, confidence_df, model_name, symbol=''):
        """Plot confidence distribution"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Overall confidence distribution
        axes[0, 0].hist(confidence_df['confidence'], bins=30, edgecolor='black', alpha=0.7)
        axes[0, 0].axvline(0.5, color='red', linestyle='--', label='Decision Threshold')
        axes[0, 0].set_xlabel('Prediction Confidence', fontsize=11)
        axes[0, 0].set_ylabel('Frequency', fontsize=11)
        axes[0, 0].set_title('Confidence Distribution', fontsize=12, fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Confidence by correctness
        correct_conf = confidence_df[confidence_df['correct']]['confidence']
        incorrect_conf = confidence_df[~confidence_df['correct']]['confidence']
        axes[0, 1].hist([correct_conf, incorrect_conf], bins=20, label=['Correct', 'Incorrect'], 
                       alpha=0.7, edgecolor='black')
        axes[0, 1].set_xlabel('Prediction Confidence', fontsize=11)
        axes[0, 1].set_ylabel('Frequency', fontsize=11)
        axes[0, 1].set_title('Confidence by Prediction Correctness', fontsize=12, fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Accuracy by confidence level
        if 'confidence_bin' in confidence_df.columns:
            bin_accuracy = confidence_df.groupby('confidence_bin')['correct'].mean()
            bin_counts = confidence_df.groupby('confidence_bin')['correct'].count()
            axes[1, 0].bar(range(len(bin_accuracy)), bin_accuracy.values, alpha=0.7, edgecolor='black')
            axes[1, 0].set_xlabel('Confidence Bin', fontsize=11)
            axes[1, 0].set_ylabel('Accuracy', fontsize=11)
            axes[1, 0].set_title('Accuracy by Confidence Level', fontsize=12, fontweight='bold')
            axes[1, 0].set_ylim([0, 1])
            axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # Confidence boxplot by outcome
        if len(correct_conf) > 0 and len(incorrect_conf) > 0:
            axes[1, 1].boxplot([correct_conf, incorrect_conf], labels=['Correct', 'Incorrect'])
            axes[1, 1].set_ylabel('Confidence', fontsize=11)
            axes[1, 1].set_title('Confidence Distribution by Outcome', fontsize=12, fontweight='bold')
            axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        plt.suptitle(f'Confidence Analysis - {model_name} ({symbol})', fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        filename = f'confidence_analysis_{model_name}_{symbol}.png'
        self.save_figure(fig, filename)
        return fig
    
    def plot_temporal_performance(self, temporal_df, model_name, symbol=''):
        """Plot temporal performance"""
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # Predictions vs Actuals over time
        axes[0].plot(temporal_df.index, temporal_df['prediction'], label='Predicted', alpha=0.7, linewidth=1)
        axes[0].plot(temporal_df.index, temporal_df['actual'], label='Actual', alpha=0.7, linewidth=1)
        axes[0].fill_between(temporal_df.index, 0, 1, where=(temporal_df['prediction'] != temporal_df['actual']), 
                             alpha=0.2, color='red', label='Incorrect Predictions')
        axes[0].set_xlabel('Date', fontsize=11)
        axes[0].set_ylabel('Class', fontsize=11)
        axes[0].set_title('Predictions vs Actuals Over Time', fontsize=12, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Rolling accuracy
        if 'rolling_accuracy_30' in temporal_df.columns:
            axes[1].plot(temporal_df.index, temporal_df['rolling_accuracy_30'], 
                        label='30-day Rolling Accuracy', linewidth=2)
        if 'rolling_accuracy_60' in temporal_df.columns:
            axes[1].plot(temporal_df.index, temporal_df['rolling_accuracy_60'], 
                        label='60-day Rolling Accuracy', linewidth=2)
        axes[1].axhline(0.5, color='red', linestyle='--', label='Random Baseline')
        axes[1].set_xlabel('Date', fontsize=11)
        axes[1].set_ylabel('Accuracy', fontsize=11)
        axes[1].set_title('Temporal Performance Trends', fontsize=12, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].set_ylim([0, 1])
        
        plt.suptitle(f'Temporal Performance - {model_name} ({symbol})', fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        filename = f'temporal_performance_{model_name}_{symbol}.png'
        self.save_figure(fig, filename)
        return fig
    
    def plot_lag_analysis(self, lag_results, model_name, symbol=''):
        """Plot lag detection analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        lag_detection = lag_results['lag_detection']
        
        # Correlation by lag
        axes[0, 0].plot(lag_detection['lags'], lag_detection['correlations'], marker='o', linewidth=2, markersize=8)
        axes[0, 0].axvline(0, color='red', linestyle='--', label='Zero Lag (Ideal)')
        axes[0, 0].axvline(lag_detection['optimal_lag'], color='green', linestyle='--', 
                          label=f"Optimal Lag: {lag_detection['optimal_lag']}")
        axes[0, 0].set_xlabel('Lag (days)', fontsize=11)
        axes[0, 0].set_ylabel('Correlation', fontsize=11)
        axes[0, 0].set_title('Correlation vs Lag', fontsize=12, fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Alignment analysis
        alignment_df = lag_results['alignment_analysis']
        if 'rolling_correlation' in alignment_df.columns:
            axes[0, 1].plot(alignment_df.index, alignment_df['rolling_correlation'], linewidth=2)
            axes[0, 1].axhline(0, color='red', linestyle='--')
            axes[0, 1].set_xlabel('Date', fontsize=11)
            axes[0, 1].set_ylabel('Rolling Correlation', fontsize=11)
            axes[0, 1].set_title('Prediction Alignment Over Time', fontsize=12, fontweight='bold')
            axes[0, 1].grid(True, alpha=0.3)
        
        # False positive analysis
        fp_analysis = lag_results['false_positive_analysis']
        if fp_analysis['fp_by_confidence']:
            fp_df = pd.DataFrame(fp_analysis['fp_by_confidence'])
            axes[1, 0].bar(range(len(fp_df)), fp_df['false_positive_rate'].values, alpha=0.7, edgecolor='black')
            axes[1, 0].set_xlabel('Confidence Range', fontsize=11)
            axes[1, 0].set_ylabel('False Positive Rate', fontsize=11)
            axes[1, 0].set_title('False Positives by Confidence Level', fontsize=12, fontweight='bold')
            axes[1, 0].set_xticks(range(len(fp_df)))
            axes[1, 0].set_xticklabels(fp_df['confidence_range'].values, rotation=45, ha='right')
            axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # Cross-correlation
        cross_corr = lag_results['cross_correlation']
        if len(cross_corr['correlation']) > 0:
            # Show only relevant range around zero lag
            mid_point = len(cross_corr['lags']) // 2
            range_size = min(50, len(cross_corr['lags']) // 2)
            start_idx = max(0, mid_point - range_size)
            end_idx = min(len(cross_corr['lags']), mid_point + range_size)
            
            axes[1, 1].plot(cross_corr['lags'][start_idx:end_idx], 
                           cross_corr['correlation'][start_idx:end_idx], linewidth=2)
            axes[1, 1].axvline(0, color='red', linestyle='--', label='Zero Lag')
            axes[1, 1].axvline(cross_corr['peak_lag'], color='green', linestyle='--', 
                              label=f"Peak Lag: {cross_corr['peak_lag']}")
            axes[1, 1].set_xlabel('Lag', fontsize=11)
            axes[1, 1].set_ylabel('Cross-Correlation', fontsize=11)
            axes[1, 1].set_title('Cross-Correlation Analysis', fontsize=12, fontweight='bold')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        summary = lag_results['summary']
        plt.suptitle(f'Lag Analysis - {model_name} ({symbol})\n'
                    f"Reliability: {summary['overall_reliability'].upper()} | "
                    f"Optimal Lag: {summary['optimal_lag']} days", 
                    fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        filename = f'lag_analysis_{model_name}_{symbol}.png'
        self.save_figure(fig, filename)
        return fig
    
    def plot_model_comparison(self, comparison_df, symbol=''):
        """Plot model comparison metrics"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        for idx, (metric, label) in enumerate(zip(metrics, metric_labels)):
            ax = axes[idx // 2, idx % 2]
            bars = ax.bar(comparison_df['model'], comparison_df[metric], alpha=0.7, edgecolor='black')
            
            # Color code by type
            for i, (bar, model_type) in enumerate(zip(bars, comparison_df['type'])):
                if model_type == 'ensemble':
                    bar.set_color('green')
                else:
                    bar.set_color('steelblue')
            
            ax.set_ylabel(label, fontsize=11)
            ax.set_title(f'{label} Comparison', fontsize=12, fontweight='bold')
            ax.set_ylim([0, 1])
            ax.set_xticklabels(comparison_df['model'], rotation=45, ha='right')
            ax.grid(True, alpha=0.3, axis='y')
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.suptitle(f'Model Performance Comparison ({symbol})', fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        filename = f'model_comparison_{symbol}.png'
        self.save_figure(fig, filename)
        return fig
    
    def plot_confusion_matrices(self, confusion_matrices, model_names, symbol=''):
        """Plot confusion matrices for all models"""
        n_models = len(confusion_matrices)
        fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 5))
        
        if n_models == 1:
            axes = [axes]
        
        for idx, (model_name, cm) in enumerate(zip(model_names, confusion_matrices)):
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                       xticklabels=['Down', 'Up'], yticklabels=['Down', 'Up'])
            axes[idx].set_xlabel('Predicted', fontsize=11)
            axes[idx].set_ylabel('Actual', fontsize=11)
            axes[idx].set_title(f'{model_name}', fontsize=12, fontweight='bold')
        
        plt.suptitle(f'Confusion Matrices ({symbol})', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        filename = f'confusion_matrices_{symbol}.png'
        self.save_figure(fig, filename)
        return fig
    
    # ==================== AGGREGATED VISUALIZATION METHODS ====================
    
    def plot_feature_importance_aggregated(self, all_results, model_name, top_n=15):
        """Plot aggregated feature importance across all stocks"""
        all_importance = []
        
        for symbol, result in all_results.items():
            if model_name in result.get('explainability_results', {}):
                importance_df = result['explainability_results'][model_name].get('feature_importance')
                if importance_df is not None and not importance_df.empty:
                    importance_df = importance_df.copy()
                    importance_df['symbol'] = symbol
                    all_importance.append(importance_df)
        
        if not all_importance:
            print(f"  No feature importance data available for {model_name}")
            return None
        
        # Combine and average importance across stocks
        combined = pd.concat(all_importance, ignore_index=True)
        avg_importance = combined.groupby('feature')['importance'].mean().sort_values(ascending=False)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        top_features = avg_importance.head(top_n)
        ax.barh(range(len(top_features)), top_features.values)
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features.index)
        ax.set_xlabel('Average Importance', fontsize=12)
        ax.set_title(f'Feature Importance - {model_name.upper()} (All Stocks)', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        plt.tight_layout()
        
        filename = f'feature_importance_{model_name}_all_stocks.png'
        self.save_figure(fig, filename)
        return fig
    
    def plot_shap_summary_aggregated(self, all_results, model_name, max_display=15):
        """Plot aggregated SHAP summary across all stocks"""
        all_shap_values = []
        all_X_samples = []
        feature_names = None
        
        for symbol, result in all_results.items():
            if model_name in result.get('explainability_results', {}):
                exp_results = result['explainability_results'][model_name]
                if 'shap_values' in exp_results:
                    shap_vals = np.array(exp_results['shap_values'])
                    
                    # Get X_sample - for LSTM use X_test_features, for others get from result
                    if 'X_test_features' in exp_results:
                        # LSTM case
                        X_sample = np.array(exp_results['X_test_features'])
                    else:
                        # For non-LSTM, get X_test from result
                        if 'X_test' in result:
                            X_test_data = result['X_test']
                            # Align with shap_values
                            min_len = min(len(shap_vals), len(X_test_data))
                            X_sample = np.array(X_test_data[:min_len])
                            shap_vals = shap_vals[:min_len]
                        else:
                            # Fallback: create placeholder matching feature count
                            if len(shap_vals.shape) == 2:
                                n_features = shap_vals.shape[1]
                                X_sample = np.zeros((len(shap_vals), n_features))
                            else:
                                continue
                    
                    # Align shapes
                    min_len = min(len(shap_vals), len(X_sample))
                    if min_len > 0:
                        all_shap_values.append(shap_vals[:min_len])
                        all_X_samples.append(X_sample[:min_len])
        
        if not all_shap_values:
            print(f"  No SHAP data available for {model_name}")
            return None
        
        # Combine all SHAP values
        combined_shap = np.vstack(all_shap_values)
        combined_X = np.vstack(all_X_samples)
        
        # Limit for visualization
        max_samples = min(500, len(combined_shap))
        combined_shap = combined_shap[:max_samples]
        combined_X = combined_X[:max_samples]
        
        try:
            fig = plt.figure(figsize=(12, 8))
            shap.summary_plot(combined_shap, combined_X, feature_names=feature_names,
                            max_display=max_display, show=False)
            plt.title(f'SHAP Summary Plot - {model_name.upper()} (All Stocks)', 
                     fontsize=14, fontweight='bold', pad=20)
            plt.tight_layout()
            
            filename = f'shap_summary_{model_name}_all_stocks.png'
            self.save_figure(fig, filename)
            return fig
        except Exception as e:
            print(f"  Error creating aggregated SHAP plot for {model_name}: {str(e)}")
            return None
    
    def plot_confidence_distribution_aggregated(self, all_results, model_name):
        """Plot aggregated confidence distribution across all stocks"""
        all_confidence = []
        
        for symbol, result in all_results.items():
            if model_name in result.get('explainability_results', {}):
                conf_df = result['explainability_results'][model_name].get('confidence_analysis')
                if conf_df is not None and not conf_df.empty:
                    conf_df = conf_df.copy()
                    conf_df['symbol'] = symbol
                    all_confidence.append(conf_df)
        
        if not all_confidence:
            print(f"  No confidence data available for {model_name}")
            return None
        
        combined = pd.concat(all_confidence, ignore_index=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Overall confidence distribution
        axes[0, 0].hist(combined['confidence'], bins=30, edgecolor='black', alpha=0.7)
        axes[0, 0].axvline(0.5, color='red', linestyle='--', label='Decision Threshold')
        axes[0, 0].set_xlabel('Prediction Confidence', fontsize=11)
        axes[0, 0].set_ylabel('Frequency', fontsize=11)
        axes[0, 0].set_title('Confidence Distribution (All Stocks)', fontsize=12, fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Confidence by correctness
        correct_conf = combined[combined['correct']]['confidence']
        incorrect_conf = combined[~combined['correct']]['confidence']
        axes[0, 1].hist([correct_conf, incorrect_conf], bins=20, label=['Correct', 'Incorrect'],
                       alpha=0.7, edgecolor='black')
        axes[0, 1].set_xlabel('Prediction Confidence', fontsize=11)
        axes[0, 1].set_ylabel('Frequency', fontsize=11)
        axes[0, 1].set_title('Confidence by Prediction Correctness', fontsize=12, fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Accuracy by confidence level
        if 'confidence_bin' in combined.columns:
            bin_accuracy = combined.groupby('confidence_bin')['correct'].mean()
            axes[1, 0].bar(range(len(bin_accuracy)), bin_accuracy.values, alpha=0.7, edgecolor='black')
            axes[1, 0].set_xlabel('Confidence Bin', fontsize=11)
            axes[1, 0].set_ylabel('Accuracy', fontsize=11)
            axes[1, 0].set_title('Accuracy by Confidence Level', fontsize=12, fontweight='bold')
            axes[1, 0].set_ylim([0, 1])
            axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # Confidence by stock
        stock_conf = combined.groupby('symbol')['confidence'].mean().sort_values()
        axes[1, 1].barh(range(len(stock_conf)), stock_conf.values, alpha=0.7, edgecolor='black')
        axes[1, 1].set_yticks(range(len(stock_conf)))
        axes[1, 1].set_yticklabels(stock_conf.index)
        axes[1, 1].set_xlabel('Average Confidence', fontsize=11)
        axes[1, 1].set_title('Average Confidence by Stock', fontsize=12, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3, axis='x')
        
        plt.suptitle(f'Confidence Analysis - {model_name.upper()} (All Stocks)', 
                    fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        filename = f'confidence_analysis_{model_name}_all_stocks.png'
        self.save_figure(fig, filename)
        return fig
    
    def plot_temporal_performance_aggregated(self, all_results, model_name):
        """Plot aggregated temporal performance across all stocks"""
        all_temporal = []
        
        for symbol, result in all_results.items():
            if model_name in result.get('explainability_results', {}):
                temp_df = result['explainability_results'][model_name].get('temporal_performance')
                if temp_df is not None and not temp_df.empty:
                    temp_df = temp_df.copy()
                    temp_df['symbol'] = symbol
                    all_temporal.append(temp_df)
        
        if not all_temporal:
            print(f"  No temporal performance data available for {model_name}")
            return None
        
        combined = pd.concat(all_temporal, ignore_index=False)
        combined = combined.sort_index()
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # Overall accuracy over time
        if 'rolling_accuracy_30' in combined.columns:
            # Group by date index and average
            rolling_acc_30 = combined.groupby(combined.index)['rolling_accuracy_30'].mean()
            axes[0].plot(rolling_acc_30.index, rolling_acc_30.values, label='30-day Rolling Accuracy', linewidth=2)
        if 'rolling_accuracy_60' in combined.columns:
            rolling_acc_60 = combined.groupby(combined.index)['rolling_accuracy_60'].mean()
            axes[0].plot(rolling_acc_60.index, rolling_acc_60.values, label='60-day Rolling Accuracy', linewidth=2)
        axes[0].axhline(0.5, color='red', linestyle='--', label='Random Baseline')
        axes[0].set_xlabel('Date', fontsize=11)
        axes[0].set_ylabel('Accuracy', fontsize=11)
        axes[0].set_title('Average Temporal Performance Trends (All Stocks)', fontsize=12, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[0].set_ylim([0, 1])
        
        # Accuracy by stock
        stock_accuracy = combined.groupby('symbol')['correct'].mean().sort_values(ascending=False)
        axes[1].barh(range(len(stock_accuracy)), stock_accuracy.values, alpha=0.7, edgecolor='black')
        axes[1].set_yticks(range(len(stock_accuracy)))
        axes[1].set_yticklabels(stock_accuracy.index)
        axes[1].set_xlabel('Overall Accuracy', fontsize=11)
        axes[1].set_title('Overall Accuracy by Stock', fontsize=12, fontweight='bold')
        axes[1].axvline(0.5, color='red', linestyle='--', label='Random Baseline')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3, axis='x')
        axes[1].set_xlim([0, 1])
        
        plt.suptitle(f'Temporal Performance - {model_name.upper()} (All Stocks)', 
                    fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        filename = f'temporal_performance_{model_name}_all_stocks.png'
        self.save_figure(fig, filename)
        return fig
    
    def plot_lag_analysis_aggregated(self, all_results, model_name):
        """Plot aggregated lag analysis across all stocks"""
        all_lag_data = []
        
        for symbol, result in all_results.items():
            if model_name in result.get('lag_results', {}):
                lag_res = result['lag_results'][model_name]
                if lag_res.get('summary', {}).get('overall_reliability') != 'not_available':
                    lag_res = lag_res.copy()
                    lag_res['symbol'] = symbol
                    all_lag_data.append(lag_res)
        
        if not all_lag_data:
            print(f"  No lag analysis data available for {model_name}")
            return None
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Average correlation by lag
        all_correlations = []
        all_lags = None
        for lag_data in all_lag_data:
            if 'lag_detection' in lag_data:
                lag_det = lag_data['lag_detection']
                if all_lags is None:
                    all_lags = lag_det['lags']
                all_correlations.append(lag_det['correlations'])
        
        if all_correlations:
            avg_correlations = np.mean(all_correlations, axis=0)
            axes[0, 0].plot(all_lags, avg_correlations, marker='o', linewidth=2, markersize=8)
            axes[0, 0].axvline(0, color='red', linestyle='--', label='Zero Lag (Ideal)')
            optimal_lag = all_lags[np.argmax(avg_correlations)]
            axes[0, 0].axvline(optimal_lag, color='green', linestyle='--',
                             label=f"Average Optimal Lag: {optimal_lag:.1f}")
            axes[0, 0].set_xlabel('Lag (days)', fontsize=11)
            axes[0, 0].set_ylabel('Average Correlation', fontsize=11)
            axes[0, 0].set_title('Average Correlation vs Lag (All Stocks)', fontsize=12, fontweight='bold')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
        
        # Optimal lag by stock
        optimal_lags = []
        stock_names = []
        for lag_data in all_lag_data:
            if 'lag_detection' in lag_data:
                stock_names.append(lag_data['symbol'])
                optimal_lags.append(lag_data['lag_detection']['optimal_lag'])
        
        if optimal_lags:
            axes[0, 1].barh(range(len(stock_names)), optimal_lags, alpha=0.7, edgecolor='black')
            axes[0, 1].set_yticks(range(len(stock_names)))
            axes[0, 1].set_yticklabels(stock_names)
            axes[0, 1].set_xlabel('Optimal Lag (days)', fontsize=11)
            axes[0, 1].set_title('Optimal Lag by Stock', fontsize=12, fontweight='bold')
            axes[0, 1].axvline(0, color='red', linestyle='--', label='Zero Lag (Ideal)')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3, axis='x')
        
        # Reliability summary
        reliability_counts = {}
        for lag_data in all_lag_data:
            rel = lag_data.get('summary', {}).get('overall_reliability', 'unknown')
            reliability_counts[rel] = reliability_counts.get(rel, 0) + 1
        
        if reliability_counts:
            axes[1, 0].bar(range(len(reliability_counts)), list(reliability_counts.values()),
                          alpha=0.7, edgecolor='black')
            axes[1, 0].set_xticks(range(len(reliability_counts)))
            axes[1, 0].set_xticklabels(list(reliability_counts.keys()), rotation=45, ha='right')
            axes[1, 0].set_ylabel('Number of Stocks', fontsize=11)
            axes[1, 0].set_title('Reliability Distribution', fontsize=12, fontweight='bold')
            axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # Average false positive rate
        fp_rates = []
        for lag_data in all_lag_data:
            if 'false_positive_analysis' in lag_data:
                fp_analysis = lag_data['false_positive_analysis']
                if 'overall_fp_rate' in fp_analysis:
                    fp_rates.append(fp_analysis['overall_fp_rate'])
        
        if fp_rates:
            axes[1, 1].bar(range(len(fp_rates)), fp_rates, alpha=0.7, edgecolor='black')
            axes[1, 1].set_xticks(range(len(fp_rates)))
            axes[1, 1].set_xticklabels([lag_data['symbol'] for lag_data in all_lag_data 
                                      if 'false_positive_analysis' in lag_data], rotation=45, ha='right')
            axes[1, 1].set_ylabel('False Positive Rate', fontsize=11)
            axes[1, 1].set_title('False Positive Rate by Stock', fontsize=12, fontweight='bold')
            axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        avg_optimal_lag = np.mean(optimal_lags) if optimal_lags else 0
        plt.suptitle(f'Lag Analysis - {model_name.upper()} (All Stocks)\n'
                    f"Average Optimal Lag: {avg_optimal_lag:.2f} days",
                    fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        filename = f'lag_analysis_{model_name}_all_stocks.png'
        self.save_figure(fig, filename)
        return fig
    
    def plot_model_comparison_aggregated(self, all_results):
        """Plot aggregated model comparison across all stocks"""
        all_metrics = []
        
        for symbol, result in all_results.items():
            if 'ensemble_comparison' in result:
                comp_df = result['ensemble_comparison'].copy()
                comp_df['symbol'] = symbol
                all_metrics.append(comp_df)
        
        if not all_metrics:
            print("  No model comparison data available")
            return None
        
        combined = pd.concat(all_metrics, ignore_index=True)
        
        # Average metrics by model
        avg_metrics = combined.groupby('model').agg({
            'accuracy': 'mean',
            'precision': 'mean',
            'recall': 'mean',
            'f1_score': 'mean'
        }).reset_index()
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        for idx, (metric, label) in enumerate(zip(metrics, metric_labels)):
            ax = axes[idx // 2, idx % 2]
            bars = ax.bar(avg_metrics['model'], avg_metrics[metric], alpha=0.7, edgecolor='black')
            
            # Color code by type
            for i, (bar, model_type) in enumerate(zip(bars, avg_metrics.get('type', [''] * len(avg_metrics)))):
                if 'ensemble' in avg_metrics['model'].iloc[i].lower():
                    bar.set_color('green')
                else:
                    bar.set_color('steelblue')
            
            ax.set_ylabel(label, fontsize=11)
            ax.set_title(f'Average {label} (All Stocks)', fontsize=12, fontweight='bold')
            ax.set_ylim([0, 1])
            ax.set_xticklabels(avg_metrics['model'], rotation=45, ha='right')
            ax.grid(True, alpha=0.3, axis='y')
            
            # Add value labels
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.suptitle('Model Performance Comparison (All Stocks)', fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        filename = 'model_comparison_all_stocks.png'
        self.save_figure(fig, filename)
        return fig
    
    def plot_confusion_matrices_aggregated(self, all_results):
        """Plot aggregated confusion matrices across all stocks"""
        all_cms = {'logistic': [], 'rf': [], 'lstm': []}
        model_names = ['Logistic Regression', 'Random Forest', 'LSTM']
        model_keys = ['logistic', 'rf', 'lstm']
        
        for symbol, result in all_results.items():
            exp_results = result.get('explainability_results', {})
            for model_key, model_name in zip(model_keys, model_names):
                if model_key in exp_results and 'confusion_matrix' in exp_results[model_key]:
                    cm = exp_results[model_key]['confusion_matrix']
                    all_cms[model_key].append(cm)
        
        # Sum confusion matrices across all stocks
        final_cms = []
        final_names = []
        for model_key, model_name in zip(model_keys, model_names):
            if all_cms[model_key]:
                summed_cm = np.sum(all_cms[model_key], axis=0)
                final_cms.append(summed_cm)
                final_names.append(model_name)
        
        if not final_cms:
            print("  No confusion matrix data available")
            return None
        
        n_models = len(final_cms)
        fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 5))
        
        if n_models == 1:
            axes = [axes]
        
        for idx, (model_name, cm) in enumerate(zip(final_names, final_cms)):
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                       xticklabels=['Down', 'Up'], yticklabels=['Down', 'Up'])
            axes[idx].set_xlabel('Predicted', fontsize=11)
            axes[idx].set_ylabel('Actual', fontsize=11)
            axes[idx].set_title(f'{model_name}', fontsize=12, fontweight='bold')
        
        plt.suptitle('Confusion Matrices (All Stocks Combined)', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        filename = 'confusion_matrices_all_stocks.png'
        self.save_figure(fig, filename)
        return fig

