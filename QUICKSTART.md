# Quick Start Guide

## Installation

1. **Install Python dependencies:**
```bash
pip install -r requirements.txt
```

## Running the Project

### Option 1: Full Pipeline (Recommended)

Run the complete pipeline for all configured stocks:

```bash
python main.py
```

This will:
- Collect stock data for all configured stocks
- Engineer features with technical indicators
- Train three models (Logistic Regression, Random Forest, LSTM)
- Perform explainability analysis
- Detect lag issues
- Generate ensemble predictions
- Create all visualizations
- Save results

**Time:** Approximately 30-60 minutes depending on your system and number of stocks

### Option 2: Single Stock Example

Run the example script for a single stock (AAPL):

```bash
python example_usage.py
```

This demonstrates the workflow with one stock and prints intermediate results.

### Option 3: Generate Report

After running the pipeline, generate a text report:

```bash
python report_generator.py
```

### Option 4: Generate AI-Powered Report with Gemini

Generate enhanced AI insights using Google Gemini:

1. **Install Gemini dependencies:**
   ```bash
   pip install google-generativeai Pillow
   ```

2. **Get API key from:** https://makersuite.google.com/app/apikey

3. **Set API key:**
   ```bash
   # Windows
   set GEMINI_API_KEY=your_api_key_here
   
   # Linux/Mac
   export GEMINI_API_KEY=your_api_key_here
   ```

4. **Generate AI report:**
   ```bash
   python gemini_report_generator.py
   ```

   See `GEMINI_REPORT_GUIDE.md` for detailed instructions.

## Customization

### Change Stocks

Edit `config.py`:

```python
STOCKS = ['AAPL', 'MSFT', 'GOOGL']  # Your stocks here
```

### Change Date Range

Edit `config.py`:

```python
from datetime import datetime, timedelta
START_DATE = (datetime.now() - timedelta(days=730)).strftime('%Y-%m-%d')  # 2 years
END_DATE = datetime.now().strftime('%Y-%m-%d')
```

### Adjust Model Parameters

Edit `config.py`:

```python
LSTM_EPOCHS = 50  # Increase for more training
LSTM_SEQUENCE_LENGTH = 60  # Days to look back
```

### Change Ensemble Weights

Edit `config.py`:

```python
ENSEMBLE_WEIGHTS = {
    'logistic_regression': 0.3,
    'random_forest': 0.4,
    'lstm': 0.3
}
```

## Output Locations

- **Data:** `outputs/data/stock_data.pkl`
- **Models:** `outputs/models/{SYMBOL}/`
- **Figures:** `outputs/figures/`
- **Reports:** `outputs/reports/`
- **Results:** `outputs/results.pkl`

## Troubleshooting

### Issue: "No module named 'yfinance'"

**Solution:** Install requirements:
```bash
pip install -r requirements.txt
```

### Issue: "CUDA/GPU errors with TensorFlow"

**Solution:** TensorFlow will use CPU by default. For GPU support, install TensorFlow-GPU separately.

### Issue: "Out of memory during LSTM training"

**Solution:** Reduce `LSTM_BATCH_SIZE` in `config.py` or reduce number of stocks.

### Issue: "SHAP values taking too long"

**Solution:** SHAP automatically limits sample size to 100. This is expected behavior.

### Issue: "No data retrieved for stock"

**Solution:** Check internet connection and verify stock symbol is valid. Some stocks may not have sufficient historical data.

## Next Steps

1. Review generated visualizations in `outputs/figures/`
2. Read the analysis report in `outputs/reports/`
3. Experiment with different stocks and parameters
4. Explore the code to understand each component

## Project Structure

```
.
├── config.py              # Configuration
├── data_collector.py      # Data fetching
├── feature_engineer.py    # Feature engineering
├── models.py              # Model implementations
├── explainability.py      # Explainability analysis
├── lag_detection.py       # Lag detection
├── ensemble.py            # Ensemble prediction
├── visualizations.py      # Visualizations
├── main.py                # Main pipeline
├── report_generator.py    # Report generation
├── example_usage.py       # Example script
├── requirements.txt       # Dependencies
├── README.md              # Full documentation
└── QUICKSTART.md          # This file
```

## Tips

- **First Run:** Start with 1-2 stocks to test
- **Data Caching:** Data is cached after first download
- **Model Saving:** Trained models are saved automatically
- **Visualization:** All plots are saved as high-resolution PNG files
- **Report:** Generate report after running pipeline for summary

## Support

For issues or questions:
1. Check the README.md for detailed documentation
2. Review error messages for specific issues
3. Check that all dependencies are installed correctly



