"""
Failure Analysis Module
Analyzes which stocks are easiest/hardest to predict and performance under different market conditions
"""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score


class FailureAnalyzer:
    """Analyzes model failures and performance patterns"""
    
    def __init__(self):
        pass
    
    def analyze_stock_difficulty(self, all_results):
        """
        Analyze which stocks are easiest/hardest to predict
        
        Args:
            all_results: Dictionary with results for all stocks (from pipeline.results)
            
        Returns:
            DataFrame with stock difficulty rankings
        """
        stock_metrics = []
        
        for symbol, result in all_results.items():
            if 'explainability_results' not in result:
                continue
            
            exp_results = result['explainability_results']
            stock_metrics_dict = {'symbol': symbol}
            
            # Get F1 scores for each model
            for model_name in ['logistic', 'rf', 'lstm']:
                if model_name in exp_results and 'classification_report' in exp_results[model_name]:
                    report = exp_results[model_name]['classification_report']
                    if isinstance(report, dict) and '1' in report:
                        stock_metrics_dict[f'{model_name}_f1'] = report['1'].get('f1-score', 0.0)
                        stock_metrics_dict[f'{model_name}_precision'] = report['1'].get('precision', 0.0)
                        stock_metrics_dict[f'{model_name}_recall'] = report['1'].get('recall', 0.0)
                    else:
                        stock_metrics_dict[f'{model_name}_f1'] = 0.0
                        stock_metrics_dict[f'{model_name}_precision'] = 0.0
                        stock_metrics_dict[f'{model_name}_recall'] = 0.0
                else:
                    stock_metrics_dict[f'{model_name}_f1'] = 0.0
                    stock_metrics_dict[f'{model_name}_precision'] = 0.0
                    stock_metrics_dict[f'{model_name}_recall'] = 0.0
            
            # Get ensemble F1 if available
            if 'ensemble_comparison' in result:
                ensemble_df = result['ensemble_comparison']
                if isinstance(ensemble_df, pd.DataFrame):
                    perf_weighted = ensemble_df[ensemble_df['model'] == 'ensemble_performance_weighted']
                    if len(perf_weighted) > 0:
                        stock_metrics_dict['ensemble_f1'] = perf_weighted.iloc[0]['f1_score']
                    else:
                        stock_metrics_dict['ensemble_f1'] = 0.0
                else:
                    stock_metrics_dict['ensemble_f1'] = 0.0
            else:
                stock_metrics_dict['ensemble_f1'] = 0.0
            
            # Calculate average F1 across all models
            f1_scores = [
                stock_metrics_dict.get('logistic_f1', 0),
                stock_metrics_dict.get('rf_f1', 0),
                stock_metrics_dict.get('lstm_f1', 0)
            ]
            f1_scores = [f for f in f1_scores if f > 0]  # Only count models that worked
            stock_metrics_dict['avg_f1'] = np.mean(f1_scores) if f1_scores else 0.0
            stock_metrics_dict['max_f1'] = max(f1_scores) if f1_scores else 0.0
            stock_metrics_dict['min_f1'] = min(f1_scores) if f1_scores else 0.0
            stock_metrics_dict['num_models'] = len(f1_scores)
            
            stock_metrics.append(stock_metrics_dict)
        
        df = pd.DataFrame(stock_metrics)
        
        if len(df) > 0:
            # Rank stocks by difficulty (lower F1 = harder to predict)
            df['difficulty_rank'] = df['avg_f1'].rank(ascending=True)  # Lower F1 = higher rank (harder)
            df['easiest_rank'] = df['avg_f1'].rank(ascending=False)  # Higher F1 = easier
            
            # Categorize difficulty
            df['difficulty_category'] = pd.cut(
                df['avg_f1'],
                bins=[0, 0.3, 0.45, 0.6, 1.0],
                labels=['Very Hard', 'Hard', 'Medium', 'Easy']
            )
        
        return df
    
    def analyze_market_conditions(self, all_results):
        """
        Analyze performance during high/low volatility periods
        
        Args:
            all_results: Dictionary with results for all stocks
            
        Returns:
            Dictionary with market condition analysis
        """
        condition_analysis = {
            'high_volatility': {'f1_scores': [], 'accuracy': []},
            'low_volatility': {'f1_scores': [], 'accuracy': []},
            'bull_market': {'f1_scores': [], 'accuracy': []},
            'bear_market': {'f1_scores': [], 'accuracy': []}
        }
        
        for symbol, result in all_results.items():
            if 'explainability_results' not in result:
                continue
            
            exp_results = result['explainability_results']
            
            # Get temporal performance data
            for model_name in ['logistic', 'rf', 'lstm']:
                if model_name not in exp_results:
                    continue
                
                if 'temporal_performance' in exp_results[model_name]:
                    temp_df = exp_results[model_name]['temporal_performance']
                    if isinstance(temp_df, pd.DataFrame) and len(temp_df) > 0:
                        # Calculate volatility from price changes
                        if 'price_change' in temp_df.columns:
                            volatility = temp_df['price_change'].rolling(window=20).std()
                            
                            # High vs Low volatility
                            high_vol_mask = volatility > volatility.quantile(0.75)
                            low_vol_mask = volatility < volatility.quantile(0.25)
                            
                            if high_vol_mask.sum() > 0:
                                high_vol_acc = temp_df.loc[high_vol_mask, 'correct'].mean()
                                condition_analysis['high_volatility']['accuracy'].append(high_vol_acc)
                            
                            if low_vol_mask.sum() > 0:
                                low_vol_acc = temp_df.loc[low_vol_mask, 'correct'].mean()
                                condition_analysis['low_volatility']['accuracy'].append(low_vol_acc)
                            
                            # Bull vs Bear market (positive vs negative price changes)
                            if 'price_change' in temp_df.columns:
                                bull_mask = temp_df['price_change'] > 0
                                bear_mask = temp_df['price_change'] < 0
                                
                                if bull_mask.sum() > 0:
                                    bull_acc = temp_df.loc[bull_mask, 'correct'].mean()
                                    condition_analysis['bull_market']['accuracy'].append(bull_acc)
                                
                                if bear_mask.sum() > 0:
                                    bear_acc = temp_df.loc[bear_mask, 'correct'].mean()
                                    condition_analysis['bear_market']['accuracy'].append(bear_acc)
            
            # Get overall F1 scores for each model
            for model_name in ['logistic', 'rf', 'lstm']:
                if model_name in exp_results and 'classification_report' in exp_results[model_name]:
                    report = exp_results[model_name]['classification_report']
                    if isinstance(report, dict) and '1' in report:
                        f1 = report['1'].get('f1-score', 0.0)
                        if f1 > 0:
                            condition_analysis['high_volatility']['f1_scores'].append(f1)
                            condition_analysis['low_volatility']['f1_scores'].append(f1)
                            condition_analysis['bull_market']['f1_scores'].append(f1)
                            condition_analysis['bear_market']['f1_scores'].append(f1)
        
        # Calculate summary statistics
        summary = {}
        for condition, metrics in condition_analysis.items():
            summary[condition] = {
                'avg_f1': np.mean(metrics['f1_scores']) if metrics['f1_scores'] else 0.0,
                'avg_accuracy': np.mean(metrics['accuracy']) if metrics['accuracy'] else 0.0,
                'count': len(metrics['accuracy'])
            }
        
        return summary, condition_analysis
    
    def analyze_feature_correlation(self, all_results):
        """
        Analyze which features correlate with prediction success
        
        Args:
            all_results: Dictionary with results for all stocks
            
        Returns:
            DataFrame with feature importance correlation analysis
        """
        feature_importance_data = []
        
        for symbol, result in all_results.items():
            if 'explainability_results' not in result:
                continue
            
            exp_results = result['explainability_results']
            
            # Get model performance
            model_performance = {}
            for model_name in ['logistic', 'rf', 'lstm']:
                if model_name in exp_results and 'classification_report' in exp_results[model_name]:
                    report = exp_results[model_name]['classification_report']
                    if isinstance(report, dict) and '1' in report:
                        model_performance[model_name] = report['1'].get('f1-score', 0.0)
            
            # Get feature importance for each model
            for model_name in ['logistic', 'rf', 'lstm']:
                if model_name not in exp_results:
                    continue
                
                if 'feature_importance' in exp_results[model_name]:
                    importance_df = exp_results[model_name]['feature_importance']
                    if isinstance(importance_df, pd.DataFrame) and len(importance_df) > 0:
                        perf = model_performance.get(model_name, 0.0)
                        
                        for _, row in importance_df.iterrows():
                            feature_name = row.get('feature', row.get('Feature', 'unknown'))
                            importance = row.get('importance', row.get('Importance', 0.0))
                            
                            feature_importance_data.append({
                                'symbol': symbol,
                                'model': model_name,
                                'feature': feature_name,
                                'importance': importance,
                                'model_f1': perf
                            })
        
        if not feature_importance_data:
            return pd.DataFrame()
        
        df = pd.DataFrame(feature_importance_data)
        
        # Calculate correlation between feature importance and model performance
        if len(df) > 0:
            # Group by feature and calculate average importance and correlation with performance
            feature_stats = df.groupby('feature').agg({
                'importance': ['mean', 'std'],
                'model_f1': 'mean'
            }).reset_index()
            
            feature_stats.columns = ['feature', 'avg_importance', 'std_importance', 'avg_model_f1']
            
            # Calculate correlation
            correlations = []
            for feature in df['feature'].unique():
                feature_data = df[df['feature'] == feature]
                if len(feature_data) > 1:
                    corr = feature_data['importance'].corr(feature_data['model_f1'])
                    correlations.append({
                        'feature': feature,
                        'importance_performance_corr': corr if not np.isnan(corr) else 0.0
                    })
            
            if correlations:
                corr_df = pd.DataFrame(correlations)
                feature_stats = feature_stats.merge(corr_df, on='feature', how='left')
                feature_stats['importance_performance_corr'] = feature_stats['importance_performance_corr'].fillna(0.0)
            else:
                feature_stats['importance_performance_corr'] = 0.0
            
            # Sort by average importance
            feature_stats = feature_stats.sort_values('avg_importance', ascending=False)
        
        return feature_stats if len(feature_stats) > 0 else pd.DataFrame()
    
    def generate_failure_report(self, all_results):
        """
        Generate comprehensive failure analysis report
        
        Args:
            all_results: Dictionary with results for all stocks
            
        Returns:
            Dictionary with all failure analysis results
        """
        stock_difficulty = self.analyze_stock_difficulty(all_results)
        market_conditions, condition_details = self.analyze_market_conditions(all_results)
        feature_correlation = self.analyze_feature_correlation(all_results)
        
        return {
            'stock_difficulty': stock_difficulty,
            'market_conditions': market_conditions,
            'condition_details': condition_details,
            'feature_correlation': feature_correlation
        }

