"""
Phase 1: Rule-Based Trading Bot - Foundation Setup

This script sets up the basic structure for a rule-based trading bot including:
- Configuration section for easy parameter changes
- Historical data download from Yahoo Finance
- Data verification and display
- Foundation for future strategy development
"""

import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from datetime import datetime, timedelta


# ==================== CONFIGURATION SECTION ====================
# This section contains all configurable parameters for the trading bot
# Modify these values to test different assets, timeframes, and settings

# Asset Configuration
TICKER = "AAPL"  # Options: "AAPL", "MSFT", "BTC-USD", "GOOGL", etc.
TIMEFRAME = "1d"  # Daily timeframe (1d), can later support 1h, 15m, etc.

# Date Range Configuration
END_DATE = datetime.now().strftime("%Y-%m-%d")  # Today's date
START_DATE = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")  # 1 year back

# Trading Capital Configuration
INITIAL_CAPITAL = 10000  # Starting capital in USD

# Data Configuration
DATA_SOURCE = "yahoo"  # Currently using Yahoo Finance via yfinance


# ==================== DATA DOWNLOAD FUNCTION ====================
def download_historical_data(ticker, start_date, end_date, timeframe="1d"):
    """
    Download historical market data from Yahoo Finance.
    
    Parameters:
    -----------
    ticker : str
        The stock/crypto ticker symbol (e.g., "AAPL", "BTC-USD")
    start_date : str
        Start date in "YYYY-MM-DD" format
    end_date : str
        End date in "YYYY-MM-DD" format
    timeframe : str
        Data timeframe (default: "1d" for daily)
    
    Returns:
    --------
    pd.DataFrame
        Historical OHLCV data with columns: Open, High, Low, Close, Volume
    """
    print(f"Downloading data for {ticker} from {start_date} to {end_date}...")
    
    try:
        # Download data using yfinance
        data = yf.download(ticker, start=start_date, end=end_date, interval=timeframe, progress=False)
        
        if data.empty:
            raise ValueError(f"No data found for ticker {ticker}")
        
        # Reset index to make Date a column instead of index
        data.reset_index(inplace=True)
        
        # Handle MultiIndex columns from newer yfinance versions
        if isinstance(data.columns, pd.MultiIndex):
            # Flatten MultiIndex by taking the first level
            data.columns = data.columns.get_level_values(0)
        
        # Ensure column names are standardized
        data.columns = data.columns.str.capitalize()
        
        print(f"Successfully downloaded {len(data)} rows of data")
        return data
    
    except Exception as e:
        print(f"Error downloading data: {e}")
        return None


# ==================== DATA VERIFICATION FUNCTION ====================
def verify_data(data):
    """
    Verify the downloaded data for completeness and quality.
    
    Parameters:
    -----------
    data : pd.DataFrame
        The historical data to verify
    
    Returns:
    --------
    dict
        Dictionary containing verification results
    """
    if data is None or data.empty:
        return {"status": "failed", "message": "No data to verify"}
    
    verification = {
        "status": "passed",
        "total_rows": len(data),
        "date_range": (data['Date'].min(), data['Date'].max()),
        "missing_values": data.isnull().sum().to_dict(),
        "columns": list(data.columns)
    }
    
    # Check for missing values
    total_missing = sum(verification["missing_values"].values())
    if total_missing > 0:
        verification["status"] = "warning"
        verification["message"] = f"Found {total_missing} missing values"
    
    return verification


# ==================== DATA DISPLAY FUNCTION ====================
def display_data_info(data, ticker):
    """
    Display information about the downloaded data.
    
    Parameters:
    -----------
    data : pd.DataFrame
        The historical data to display
    ticker : str
        The ticker symbol for display purposes
    """
    print("\n" + "="*60)
    print(f"DATA SUMMARY FOR {ticker}")
    print("="*60)
    
    # Display first few rows
    print("\nFirst 5 rows of data:")
    print(data.head())
    
    # Display data info
    print("\nData Information:")
    print(data.info())
    
    # Display basic statistics
    print("\nBasic Statistics:")
    print(data.describe())
    
    # Display verification results
    verification = verify_data(data)
    print("\n" + "="*60)
    print("DATA VERIFICATION")
    print("="*60)
    print(f"Status: {verification['status']}")
    print(f"Total Rows: {verification['total_rows']}")
    print(f"Date Range: {verification['date_range'][0]} to {verification['date_range'][1]}")
    print(f"Columns: {', '.join(verification['columns'])}")
    
    if verification['status'] == 'warning':
        print(f"⚠️  {verification['message']}")
        print("Missing values by column:")
        for col, count in verification['missing_values'].items():
            if count > 0:
                print(f"  - {col}: {count}")


# ==================== DATA VISUALIZATION FUNCTION ====================
def plot_price_data(data, ticker):
    """
    Create a simple price chart to visualize the data.
    
    Parameters:
    -----------
    data : pd.DataFrame
        The historical data to plot
    ticker : str
        The ticker symbol for the chart title
    """
    plt.figure(figsize=(12, 6))
    plt.plot(data['Date'], data['Close'], label='Close Price', linewidth=2)
    plt.title(f"{ticker} Price Chart - {data['Date'].min().strftime('%Y-%m-%d')} to {data['Date'].max().strftime('%Y-%m-%d')}")
    plt.xlabel('Date')
    plt.ylabel('Price (USD)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # Save the plot
    plot_filename = f"{ticker}_price_chart.png"
    plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
    print(f"\nPrice chart saved as: {plot_filename}")
    plt.close()


# ==================== MAIN EXECUTION ====================
def main():
    """
    Main function to execute Phase 1 of the trading bot.
    """
    print("="*60)
    print("PHASE 1: RULE-BASED TRADING BOT - FOUNDATION SETUP")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  Ticker: {TICKER}")
    print(f"  Timeframe: {TIMEFRAME}")
    print(f"  Date Range: {START_DATE} to {END_DATE}")
    print(f"  Initial Capital: ${INITIAL_CAPITAL:,.2f}")
    
    # Step 1: Download historical data
    print("\n" + "-"*60)
    print("STEP 1: Downloading Historical Data")
    print("-"*60)
    data = download_historical_data(TICKER, START_DATE, END_DATE, TIMEFRAME)
    
    if data is None:
        print("Failed to download data. Please check the ticker symbol and try again.")
        return
    
    # Step 2: Verify and display data
    print("\n" + "-"*60)
    print("STEP 2: Verifying and Displaying Data")
    print("-"*60)
    display_data_info(data, TICKER)
    
    # Step 3: Visualize data
    print("\n" + "-"*60)
    print("STEP 3: Creating Price Chart")
    print("-"*60)
    plot_price_data(data, TICKER)
    
    # Step 4: Save data for future use
    print("\n" + "-"*60)
    print("STEP 4: Saving Data")
    print("-"*60)
    data_filename = f"{TICKER}_historical_data.csv"
    data.to_csv(data_filename, index=False)
    print(f"Data saved as: {data_filename}")
    
    print("\n" + "="*60)
    print("PHASE 1 COMPLETED SUCCESSFULLY")
    print("="*60)
    print("\nNext Steps:")
    print("  - Review the downloaded data and charts")
    print("  - Modify configuration in the CONFIGURATION SECTION")
    print("  - Proceed to Phase 2: Strategy Development")


if __name__ == "__main__":
    main()
