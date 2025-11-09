# Ensemble Prediction System with Explainability

A comprehensive comparative analysis framework that evaluates three machine learning models (Logistic Regression, Random Forest, and LSTM) for stock market prediction, focusing on understanding model behavior through explainability techniques and detecting prediction reliability issues.

## Project Overview

This project emphasizes **understanding why models make certain predictions, which features drive decisions, and when models fail**—providing transparent, interpretable insights into stock prediction systems.

### Core Objectives

1. **Model Comparison**: Evaluate three different ML approaches
2. **Explainability Analysis**: Understand model decision-making
3. **Lag Detection**: Identify memorization vs. true prediction
4. **Ensemble Approach**: Combine models for improved robustness

## Features

### 1. Three Prediction Models

- **Logistic Regression**: Interpretable baseline with coefficient analysis
- **Random Forest**: Tree-based model with built-in feature importance
- **LSTM**: Deep learning approach to test for lag/memorization issues

### 2. Explainability Techniques

- **Feature Importance**: Identifies which market indicators influence predictions
  - Logistic Regression: Coefficient-based importance
  - Random Forest: Built-in feature importance
  - LSTM: Permutation-based importance (measures accuracy drop when features are shuffled)
- **SHAP Values**: Visualizes how each feature contributes to individual predictions
  - Uses TreeExplainer for Random Forest, LinearExplainer for Logistic Regression
  - Uses DeepExplainer for LSTM (with KernelExplainer fallback)
- **Confidence Analysis**: Shows when models are uncertain vs. confident
- **Temporal Performance**: Reveals performance under different market conditions

### 3. Lag Detection (Critical Innovation)

- Mathematically tests whether models are truly predicting or memorizing past patterns
- Identifies "false positive" predictions that appear accurate but aren't actionable
- Validates model reliability through correlation analysis across time lags

### 4. Ensemble Prediction

- Combines predictions from multiple models
- Demonstrates whether ensemble averaging outperforms individual models

## Installation

### Requirements

- Python 3.8+
- Required packages listed in `requirements.txt`

### Setup

1. Clone or download this repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Ensure output directories are created (automatically created on first run)

### Troubleshooting: Yahoo Finance API Issues

If you encounter "Expecting value: line 1 column 1" errors when fetching data:

**Option 1: Wait and Retry**
- Yahoo Finance may be rate limiting requests
- Wait 5-10 minutes and try again
- Check if finance.yahoo.com is accessible in your browser

**Option 2: Update yfinance**
```bash
pip install --upgrade yfinance
```

**Option 3: Use Sample Data (for testing only)**
If Yahoo Finance is completely unavailable, you can generate sample data for testing:
```bash
python create_sample_data.py
```
**Warning**: Sample data is NOT real market data - use only for development/testing!

## Usage

### Quick Start

Run the complete pipeline for all configured stocks:

```bash
python main.py
```

This will:
1. Collect stock data (or load from cache)
2. Engineer features with technical indicators
3. Train all three models
4. Perform explainability analysis
5. Detect lag issues
6. Generate ensemble predictions
7. Create all visualizations
8. Save results

### Configuration

Edit `config.py` to customize:

- **Stocks**: Modify `STOCKS` list (default: AAPL, MSFT, GOOGL, AMZN, TSLA)
- **Date Range**: Adjust `START_DATE` and `END_DATE`
- **Technical Indicators**: Configure in `TECHNICAL_INDICATORS`
- **Model Parameters**: Adjust LSTM, Random Forest, etc.
- **Ensemble Weights**: Modify `ENSEMBLE_WEIGHTS`

### Individual Components

#### Data Collection
```python
from data_collector import DataCollector
collector = DataCollector()
stock_data = collector.collect_all_stocks()
collector.save_data(stock_data)
```

#### Feature Engineering
```python
from feature_engineer import FeatureEngineer
engineer = FeatureEngineer()
df_engineered = engineer.engineer_features(df_raw)
X, y, feature_names = engineer.prepare_model_data(df_engineered)
```

#### Model Training
```python
from models import StockPredictorModels
models = StockPredictorModels()
models.train_logistic_regression(X_train, y_train, X_val, y_val)
models.train_random_forest(X_train, y_train, X_val, y_val)
models.train_lstm(X_train, y_train, X_val, y_val)
```

#### Explainability Analysis
```python
from explainability import ExplainabilityAnalyzer
analyzer = ExplainabilityAnalyzer(models_dict, feature_names)
results = analyzer.generate_explainability_report(...)
```

#### Lag Detection
```python
from lag_detection import LagDetector
detector = LagDetector()
lag_results = detector.comprehensive_lag_analysis(predictions, actuals, dates, model_name)
```

#### Ensemble Prediction
```python
from ensemble import EnsemblePredictor
ensemble = EnsemblePredictor()
ensemble.add_model('logistic', predictions_lr)
ensemble.add_model('rf', predictions_rf)
ensemble.add_model('lstm', predictions_lstm)
metrics = ensemble.evaluate_ensemble(y_true)
```

### Generate Report

After running the pipeline, generate a text report:

```bash
python report_generator.py
```

### Generate AI-Powered Report with Gemini

Generate an enhanced report with AI insights using Google Gemini:

1. **Get Gemini API Key:**
   - Visit: https://makersuite.google.com/app/apikey
   - Sign in with Google account
   - Create a new API key

2. **Set API Key:**
   ```bash
   # Windows
   set GEMINI_API_KEY=your_api_key_here
   
   # Linux/Mac
   export GEMINI_API_KEY=your_api_key_here
   ```

3. **Generate AI Report:**
   ```bash
   python gemini_report_generator.py
   ```

   Or integrate into your code:
   ```python
   from gemini_report_generator import GeminiReportGenerator
   generator = GeminiReportGenerator(results, api_key="your_key")
   generator.generate_comprehensive_report()
   ```

The Gemini report provides:
- **Deep insights** from model analysis
- **Context-aware recommendations** based on market conditions
- **Visualization interpretation** with specific observations
- **Risk assessment** and limitations analysis
- **Actionable trading recommendations**

## Output Structure

```
outputs/
├── data/
│   └── stock_data.pkl          # Collected stock data
├── models/
│   └── {SYMBOL}/
│       ├── logistic_model.pkl
│       ├── random_forest_model.pkl
│       ├── lstm_model.h5
│       └── ...
├── figures/
│   ├── feature_importance_*.png
│   ├── shap_summary_*.png
│   ├── confidence_analysis_*.png
│   ├── temporal_performance_*.png
│   ├── lag_analysis_*.png
│   ├── model_comparison_*.png
│   └── confusion_matrices_*.png
├── reports/
│   └── analysis_report_*.txt
└── results.pkl                  # Complete results dictionary
```

## Key Visualizations

1. **Feature Importance**: Bar charts showing most important features for each model
2. **SHAP Summary Plots**: Visualizing feature impact on predictions
3. **Confidence Distribution**: Histograms showing prediction confidence levels
4. **Temporal Performance**: Time series showing model accuracy over time
5. **Lag Analysis**: Correlation analysis detecting lag issues
6. **Model Comparison**: Side-by-side performance metrics
7. **Confusion Matrices**: Classification performance breakdown

## Technical Indicators

The system uses 8-10 technical indicators:

- **RSI** (Relative Strength Index)
- **SMA** (Simple Moving Averages: 5, 10, 20, 50 days)
- **EMA** (Exponential Moving Averages: 12, 26 days)
- **MACD** (Moving Average Convergence Divergence)
- **Bollinger Bands**
- **ATR** (Average True Range)
- **ADX** (Average Directional Index)
- **Stochastic Oscillator**
- **Volume Indicators** (Volume ratios, OBV)
- **Price Features** (Volatility, price changes, spreads)

## Project Structure

```
.
├── config.py                  # Configuration file
├── data_collector.py          # Data fetching module
├── feature_engineer.py        # Feature engineering module
├── models.py                  # Model implementations
├── explainability.py          # Explainability analysis
├── lag_detection.py           # Lag detection module
├── ensemble.py                # Ensemble prediction
├── visualizations.py          # Visualization generation
├── main.py                    # Main pipeline
├── report_generator.py        # Report generation
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Key Insights

### What Makes This Project Unique

1. **Transparency Over Accuracy**: Focuses on understanding model behavior rather than claiming high accuracy
2. **Lag Detection**: Mathematical testing for memorization vs. true prediction
3. **Comprehensive Explainability**: Multiple techniques (SHAP, feature importance, confidence)
4. **Reliability Testing**: Identifies when and why models fail

### Common Findings

- Models may achieve high accuracy but exhibit lagging behavior (memorizing patterns)
- Feature importance reveals which technical indicators actually matter
- Confidence analysis shows model uncertainty
- Ensemble approaches can improve robustness but not always accuracy

## Limitations

- Binary classification (up/down prediction) - doesn't predict exact prices
- Technical indicators only - no fundamental analysis
- Past performance doesn't guarantee future results
- Market conditions can change, affecting model performance

## Future Enhancements

- Additional models (XGBoost, Transformer networks)
- Fundamental analysis features
- Multi-class prediction (strong up, up, neutral, down, strong down)
- Real-time prediction API
- More sophisticated ensemble methods

## Contributing

This is a research/educational project. Contributions are welcome for:
- Additional models
- New explainability techniques
- Improved visualization
- Documentation improvements

## License

This project is provided as-is for educational and research purposes.

## Citation

If you use this project in your research, please cite:

```
Ensemble Prediction System with Explainability
Stock Market Prediction with Transparent Model Analysis
```

## Contact

For questions or issues, please open an issue in the repository.

---

**Disclaimer**: This project is for educational and research purposes only. Stock market predictions are inherently uncertain, and past performance does not guarantee future results. Do not use this system for actual trading without thorough validation and risk management.



