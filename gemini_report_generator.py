import os
import json
import base64
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime
from config import REPORTS_DIR, FIGURES_DIR

# Custom JSON encoder to handle numpy types
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64, np.int32, np.int8)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("Warning: google-generativeai not installed. Install with: pip install google-generativeai")


class GeminiReportGenerator:
    """Generates AI-powered reports using Google Gemini"""
    
    def __init__(self, results, api_key=None, output_dir=REPORTS_DIR, figures_dir=FIGURES_DIR):
        """
        Initialize Gemini report generator
        
        Args:
            results: Dictionary with analysis results
            api_key: Gemini API key (or set GEMINI_API_KEY environment variable)
            output_dir: Directory to save report
            figures_dir: Directory containing visualization images
        """
        if not GEMINI_AVAILABLE:
            raise ImportError("google-generativeai is required. Install with: pip install google-generativeai")
        
        self.results = results
        self.output_dir = output_dir
        self.figures_dir = figures_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Configure Gemini API
        api_key = api_key or os.getenv('GEMINI_API_KEY')
        if not api_key:
            raise ValueError("Gemini API key required. Set GEMINI_API_KEY environment variable or pass api_key parameter")
        
        genai.configure(api_key=api_key)
        # Use gemini-1.5-flash for faster responses, or gemini-1.5-pro for better quality
        try:
            self.model = genai.GenerativeModel('gemini-2.5-flash')
        except:
            # Fallback to flash if pro is not available
            self.model = genai.GenerativeModel('gemini-1.5-flash')
    
    def convert_to_serializable(self, obj):
        """Convert numpy/types to native Python types for JSON serialization"""
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: self.convert_to_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self.convert_to_serializable(item) for item in obj]
        elif isinstance(obj, pd.Series):
            return self.convert_to_serializable(obj.to_dict())
        elif isinstance(obj, pd.DataFrame):
            return self.convert_to_serializable(obj.to_dict('records'))
        else:
            return obj
    
    def prepare_data_summary(self, symbol, stock_results):
        """Prepare structured data summary for Gemini"""
        summary = {
            'symbol': symbol,
            'models': {}
        }
        
        # Model performance metrics
        for model_name in ['logistic', 'rf', 'lstm']:
            if model_name in stock_results.get('explainability_results', {}):
                exp_results = stock_results['explainability_results'][model_name]
                report = exp_results.get('classification_report', {})
                
                model_data = {
                    'name': model_name.upper(),
                    'metrics': {}
                }
                
                if isinstance(report, dict):
                    # Convert to serializable types
                    accuracy = report.get('accuracy', 0)
                    precision = report.get('1', {}).get('precision', 0) if '1' in report else 0
                    recall = report.get('1', {}).get('recall', 0) if '1' in report else 0
                    f1_score = report.get('1', {}).get('f1-score', 0) if '1' in report else 0
                    
                    model_data['metrics'] = {
                        'accuracy': float(accuracy) if accuracy is not None else 0.0,
                        'precision': float(precision) if precision is not None else 0.0,
                        'recall': float(recall) if recall is not None else 0.0,
                        'f1_score': float(f1_score) if f1_score is not None else 0.0
                    }
                
                # Feature importance
                if 'feature_importance' in exp_results:
                    importance = exp_results['feature_importance']
                    if importance is not None and hasattr(importance, 'head'):
                        try:
                            top_features = importance.head(10)
                            model_data['top_features'] = [
                                {
                                    'feature': str(row['feature']), 
                                    'importance': float(row['importance'])
                                } 
                                for idx, row in top_features.iterrows()
                            ]
                        except Exception as e:
                            print(f"    Warning: Error processing feature importance: {e}")
                
                # Confidence analysis
                if 'confidence_analysis' in exp_results:
                    conf_df = exp_results['confidence_analysis']
                    if conf_df is not None:
                        try:
                            avg_conf = conf_df['confidence'].mean()
                            correct_mask = conf_df['correct']
                            incorrect_mask = ~conf_df['correct']
                            
                            correct_avg = conf_df[correct_mask]['confidence'].mean() if len(conf_df[correct_mask]) > 0 else 0.0
                            incorrect_avg = conf_df[incorrect_mask]['confidence'].mean() if len(conf_df[incorrect_mask]) > 0 else 0.0
                            
                            model_data['confidence'] = {
                                'average': float(avg_conf) if not pd.isna(avg_conf) else 0.0,
                                'correct_predictions_avg': float(correct_avg) if not pd.isna(correct_avg) else 0.0,
                                'incorrect_predictions_avg': float(incorrect_avg) if not pd.isna(incorrect_avg) else 0.0
                            }
                        except Exception as e:
                            print(f"    Warning: Error processing confidence analysis: {e}")
                
                summary['models'][model_name] = model_data
        
        # Lag detection results
        summary['lag_analysis'] = {}
        for model_name in ['logistic', 'rf', 'lstm']:
            if model_name in stock_results.get('lag_results', {}):
                lag_results = stock_results['lag_results'][model_name]
                if isinstance(lag_results, dict) and 'summary' in lag_results:
                    lag_summary = lag_results['summary']
                    optimal_lag = lag_summary.get('optimal_lag', 0)
                    has_lag_issue = lag_summary.get('has_lag_issue', False)
                    
                    summary['lag_analysis'][model_name] = {
                        'optimal_lag': int(optimal_lag) if optimal_lag is not None else 0,
                        'has_lag_issue': bool(has_lag_issue) if has_lag_issue is not None else False,
                        'lag_severity': str(lag_summary.get('lag_severity', 'none')),
                        'overall_reliability': str(lag_summary.get('overall_reliability', 'unknown'))
                    }
        
        # Ensemble comparison
        if 'ensemble_comparison' in stock_results:
            ensemble_df = stock_results['ensemble_comparison']
            if isinstance(ensemble_df, pd.DataFrame):
                try:
                    # Convert DataFrame to dict with proper type conversion
                    ensemble_dict = ensemble_df.to_dict('records')
                    summary['ensemble'] = self.convert_to_serializable(ensemble_dict)
                except Exception as e:
                    print(f"    Warning: Error processing ensemble comparison: {e}")
                    summary['ensemble'] = []
        
        # Convert entire summary to ensure all types are serializable
        return self.convert_to_serializable(summary)
    
    def get_visualization_files(self, symbol):
        """Get all visualization files for a stock"""
        viz_files = {}
        patterns = {
            'feature_importance': f'feature_importance_*_{symbol}.png',
            'shap_summary': f'shap_summary_*_{symbol}.png',
            'confidence_analysis': f'confidence_analysis_*_{symbol}.png',
            'temporal_performance': f'temporal_performance_*_{symbol}.png',
            'lag_analysis': f'lag_analysis_*_{symbol}.png',
            'model_comparison': f'model_comparison_{symbol}.png',
            'confusion_matrices': f'confusion_matrices_{symbol}.png'
        }
        
        for viz_type, pattern in patterns.items():
            files = list(Path(self.figures_dir).glob(pattern))
            if files:
                viz_files[viz_type] = [str(f) for f in files]
        
        return viz_files
    
    def generate_stock_insights(self, symbol, stock_results):
        """Generate AI insights for a single stock"""
        print(f"  Generating Gemini insights for {symbol}...")
        
        # Prepare data summary
        data_summary = self.prepare_data_summary(symbol, stock_results)
        
        # Get visualization files
        viz_files = self.get_visualization_files(symbol)
        
        # Prepare prompt
        prompt = f"""You are a financial data scientist analyzing stock market prediction models. 

Analyze the following data and visualizations for stock {symbol}:

**MODEL PERFORMANCE DATA:**
{json.dumps(data_summary, indent=2, cls=NumpyEncoder)}

**AVAILABLE VISUALIZATIONS:**
{', '.join(viz_files.keys()) if viz_files else 'None available'}

Please provide a comprehensive analysis with the following sections:

1. **Executive Summary** (2-3 paragraphs): 
   - Key findings about model performance, reliability, and overall assessment
   - Overall model quality and reliability for this stock

2. **Model Comparison Analysis**: 
   - Which model performs best and why (accuracy, precision, recall, F1-score)
   - Strengths and weaknesses of each model (Logistic Regression, Random Forest, LSTM)
   - When to use each model

3. **Feature Importance Insights**: 
   - What technical indicators are most predictive based on feature importance
   - What this means for trading strategies
   - Which features consistently drive predictions

4. **Lag Detection Assessment**: 
   - Whether models show memorization issues (lagging behavior)
   - Reliability concerns based on lag analysis
   - Whether models are truly predictive or just memorizing patterns

5. **Confidence Analysis**: 
   - When models are most/least reliable based on confidence scores
   - Relationship between confidence and accuracy
   - When to trust model predictions

6. **Risk Assessment**: 
   - Main risks and limitations of using these models for {symbol}
   - Market conditions where models may fail
   - Overfitting or data leakage concerns

7. **Actionable Recommendations**: 
   - Specific, practical recommendations for using these models
   - Suggested trading strategies based on model strengths
   - When to be cautious or avoid using predictions

8. **Market Context**: 
   - How the findings relate to general stock market prediction challenges
   - Comparison to typical model performance in financial markets

Be specific, data-driven, and provide actionable insights. Reference specific metrics and mention what the visualizations show. Use professional financial analysis language.
"""
        
        # Prepare content with images
        content_parts = [prompt]
        
        # Add visualization images (limit to key visualizations to avoid token limits)
        key_viz_types = ['model_comparison', 'lag_analysis_logistic', 'feature_importance_logistic']
        images_added = 0
        max_images = 3  # Limit to avoid token limits
        
        for viz_type in key_viz_types:
            if images_added >= max_images:
                break
                
            # Find matching files
            matching_files = []
            for file_type, files in viz_files.items():
                if viz_type.replace('_logistic', '') in file_type and symbol in str(files):
                    matching_files.extend(files)
            
            if not matching_files and viz_type in viz_files:
                matching_files = viz_files[viz_type]
            
            # Add first matching image
            if matching_files:
                img_path = matching_files[0] if isinstance(matching_files, list) else matching_files
                try:
                    import PIL.Image
                    img = PIL.Image.open(img_path)
                    content_parts.append(img)
                    images_added += 1
                except Exception as e:
                    print(f"    Warning: Could not load image {img_path}: {e}")
        
        try:
            # Generate response
            response = self.model.generate_content(content_parts)
            return response.text
        except Exception as e:
            print(f"    Error generating insights for {symbol}: {e}")
            return f"**Error generating AI insights for {symbol}**: {str(e)}\n\nPlease check your API key and internet connection."
    
    def generate_comprehensive_report(self):
        """Generate comprehensive AI-powered report"""
        print("="*80)
        print("Generating AI-Powered Report with Gemini")
        print("="*80)
        print()
        
        report_lines = []
        
        # Header
        report_lines.append("="*80)
        report_lines.append("ENSEMBLE PREDICTION SYSTEM WITH EXPLAINABILITY")
        report_lines.append("AI-Powered Analysis Report (Generated by Google Gemini)")
        report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("="*80)
        report_lines.append("")
        report_lines.append("This report was generated using Google Gemini AI to provide")
        report_lines.append("comprehensive insights and actionable recommendations based on")
        report_lines.append("model performance, explainability analysis, and visualization data.")
        report_lines.append("")
        
        # Process each stock
        for symbol, stock_results in self.results.items():
            report_lines.append("")
            report_lines.append("="*80)
            report_lines.append(f"STOCK: {symbol}")
            report_lines.append("="*80)
            report_lines.append("")
            
            # Generate AI insights
            insights = self.generate_stock_insights(symbol, stock_results)
            report_lines.append(insights)
            report_lines.append("")
        
        # Overall summary
        report_lines.append("")
        report_lines.append("="*80)
        report_lines.append("OVERALL ANALYSIS & RECOMMENDATIONS")
        report_lines.append("="*80)
        report_lines.append("")
        
        # Generate overall summary
        overall_prompt = f"""Based on comprehensive analysis of {len(self.results)} stocks ({', '.join(self.results.keys())}), provide:

1. **Cross-Stock Patterns**: 
   - Common patterns across all analyzed stocks
   - Which models consistently perform well or poorly
   - Similarities in feature importance across stocks

2. **Model Generalization**: 
   - Which models work best across different stocks and market conditions
   - Model robustness and reliability assessment
   - When each model type is most effective

3. **Key Takeaways**: 
   - Most important findings from the entire analysis
   - Surprising or noteworthy discoveries
   - Critical insights for stock prediction

4. **Best Practices**: 
   - Recommendations for stock prediction model deployment
   - How to use ensemble approaches effectively
   - When to trust model predictions vs. being cautious

5. **Future Improvements**: 
   - Suggestions for enhancing the prediction system
   - Additional features or models to consider
   - Ways to improve model reliability and accuracy

Provide a comprehensive but concise analysis (approximately 4-5 paragraphs total). Be specific and actionable.
"""
        
        try:
            print("  Generating overall cross-stock analysis...")
            overall_insights = self.model.generate_content(overall_prompt)
            report_lines.append(overall_insights.text)
        except Exception as e:
            report_lines.append(f"**Error generating overall insights**: {str(e)}")
            report_lines.append("\nPlease check your API key and internet connection.")
        
        # Write report
        report_text = "\n".join(report_lines)
        report_path = os.path.join(self.output_dir, f"gemini_analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print()
        print(f"✓ AI-powered report generated: {report_path}")
        print(f"  Report contains insights for {len(self.results)} stock(s)")
        return report_path


if __name__ == "__main__":
    import joblib
    
    # Load results
    results_path = os.path.join('outputs', 'results.pkl')
    if os.path.exists(results_path):
        results = joblib.load(results_path)
        
        # Get API key from environment or prompt user
        api_key = os.getenv('GEMINI_API_KEY')
        if not api_key:
            print("="*80)
            print("Gemini API Key Required")
            print("="*80)
            print("Please set GEMINI_API_KEY environment variable or enter it below.")
            print("Get API key from: https://makersuite.google.com/app/apikey")
            print()
            api_key = input("Enter Gemini API key (or press Enter to skip): ").strip()
            
            if not api_key:
                print("No API key provided. Exiting.")
                exit(1)
        
        try:
            generator = GeminiReportGenerator(results, api_key=api_key)
            generator.generate_comprehensive_report()
        except Exception as e:
            print(f"Error: {e}")
            print("\nMake sure you have:")
            print("1. Installed google-generativeai: pip install google-generativeai")
            print("2. Valid Gemini API key from https://makersuite.google.com/app/apikey")
            print("3. Active internet connection")
    else:
        print("No results found. Please run main.py first to generate analysis results.")

