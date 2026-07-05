# Rule-Based Trading Bot - Phase 1

Phase 1 of a rule-based trading bot project. This phase focuses on setting up the foundation, tools, data connection, and basic structure.

## Features

- **Configuration Section**: Easy-to-modify parameters for ticker, date range, timeframe, and capital
- **Historical Data Download**: Reliable data fetching from Yahoo Finance using yfinance
- **Data Verification**: Automatic checks for data completeness and quality
- **Data Display**: Comprehensive summary and statistics of downloaded data
- **Visualization**: Automatic price chart generation
- **Data Export**: CSV export of historical data for future use

## Requirements

- Python 3.8 or higher
- Required packages (see `requirements.txt`)

## Installation

1. **Navigate to the project directory**:
   ```bash
   cd "/Users/mac/Desktop/Trading bot"
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On macOS/Linux
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Running the Bot

Execute the main script:
```bash
python trading_bot_phase1.py
```

### Configuration

Edit the configuration section at the top of `trading_bot_phase1.py`:

```python
# Asset Configuration
TICKER = "AAPL"  # Change to "MSFT", "BTC-USD", etc.

# Date Range Configuration
END_DATE = datetime.now().strftime("%Y-%m-%d")  # Today
START_DATE = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")  # 1 year back

# Trading Capital Configuration
INITIAL_CAPITAL = 10000  # Starting capital in USD
```

### Supported Tickers

- **Stocks**: AAPL, MSFT, GOOGL, AMZN, TSLA, etc.
- **Crypto**: BTC-USD, ETH-USD, etc.
- **ETFs**: SPY, QQQ, etc.

## Output Files

When you run the script, it generates:

1. **CSV Data File**: `{TICKER}_historical_data.csv` - Contains OHLCV data
2. **Price Chart**: `{TICKER}_price_chart.png` - Visual representation of price data

## Code Structure

The script is organized into clear sections:

1. **Configuration Section**: All modifiable parameters at the top
2. **Data Download Function**: Fetches historical data from Yahoo Finance
3. **Data Verification Function**: Checks data quality and completeness
4. **Data Display Function**: Shows data summary and statistics
5. **Data Visualization Function**: Creates price charts
6. **Main Execution**: Orchestrates all steps

## What Each Section Does

### Configuration Section
- Central place to change trading parameters
- Includes ticker symbol, date range, timeframe, and capital settings
- Easy to modify without touching the core logic

### download_historical_data()
- Downloads OHLCV (Open, High, Low, Close, Volume) data
- Uses yfinance library to connect to Yahoo Finance
- Handles errors and provides feedback
- Returns standardized DataFrame

### verify_data()
- Checks for missing values in the data
- Verifies date range and data completeness
- Returns verification status and detailed information

### display_data_info()
- Shows first few rows of data
- Displays data types and basic statistics
- Presents verification results
- Helps you understand the data quality

### plot_price_data()
- Creates a line chart of closing prices
- Saves the chart as a PNG file
- Useful for visual inspection of price trends

### main()
- Orchestrates the entire workflow
- Executes steps in order: download → verify → display → visualize → save
- Provides progress feedback
- Confirms successful completion

## Next Steps (Phase 2)

After completing Phase 1, you can proceed to:

- Implement technical indicators (SMA, RSI, MACD)
- Develop trading strategies
- Add backtesting capabilities
- Implement position sizing and risk management

## Troubleshooting

**No data found for ticker**: 
- Check if the ticker symbol is correct
- Ensure you have an internet connection
- Try a different ticker (e.g., "AAPL" instead of "apple")

**Missing dependencies**:
- Make sure you ran `pip install -r requirements.txt`
- Check your Python version (3.8+ required)

**Import errors**:
- Ensure the virtual environment is activated
- Reinstall dependencies if needed

## License

This project is for educational purposes.
