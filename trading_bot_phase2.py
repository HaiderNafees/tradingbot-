"""
Phase 2: Rule-Based Trading Bot - Strategy & Backtesting

This script implements a complete trading strategy with backtesting capabilities:
- Golden Cross / Death Cross strategy with RSI filter
- Risk management with stop-loss and take-profit
- Performance metrics and visualization
- Pure Python implementation (no vectorbt, numba, or llvmlite)
"""

import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import ta


# ==================== CONFIGURATION SECTION ====================
# This section contains all configurable parameters for the trading bot
# Modify these values to test different strategies and risk parameters

# Asset Configuration
TICKER = "AAPL"  # Options: "AAPL", "MSFT", "BTC-USD", "GOOGL", etc.
TIMEFRAME = "1d"  # Daily timeframe

# Date Range Configuration
END_DATE = datetime.now().strftime("%Y-%m-%d")  # Today's date
START_DATE = (datetime.now() - timedelta(days=730)).strftime("%Y-%m-%d")  # 2 years back

# Trading Capital Configuration
INITIAL_CAPITAL = 10000  # Starting capital in USD

# Risk Management Configuration
STOP_LOSS_PCT = 0.02  # 2% stop loss
TAKE_PROFIT_PCT = 0.04  # 4% take profit (1:2 risk-reward ratio)
RISK_REWARD_RATIO = 2.0  # Target risk-reward ratio

# Strategy Parameters
SMA_FAST = 50  # Fast SMA period
SMA_SLOW = 200  # Slow SMA period
RSI_PERIOD = 14  # RSI period
RSI_OVERBOUGHT = 75  # RSI overbought level for sell signal
RSI_OVERSOLD = 30  # RSI oversold level for buy signal
RSI_UPPER = 70  # RSI upper filter for buy signal


# ==================== DATA LOADING FUNCTION ====================
def load_historical_data(ticker, start_date, end_date, timeframe="1d"):
    """
    Load and clean historical market data from Yahoo Finance.
    
    Parameters:
    -----------
    ticker : str
        The stock/crypto ticker symbol
    start_date : str
        Start date in "YYYY-MM-DD" format
    end_date : str
        End date in "YYYY-MM-DD" format
    timeframe : str
        Data timeframe (default: "1d" for daily)
    
    Returns:
    --------
    pd.DataFrame
        Clean OHLCV data with Date as index
    """
    print(f"Loading data for {ticker} from {start_date} to {end_date}...")
    
    try:
        # Download data using yfinance
        data = yf.download(ticker, start=start_date, end=end_date, interval=timeframe, progress=False)
        
        if data.empty:
            raise ValueError(f"No data found for ticker {ticker}")
        
        # Handle MultiIndex columns from newer yfinance versions
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        
        # Ensure column names are standardized
        data.columns = data.columns.str.capitalize()
        
        # Remove any rows with missing values
        data.dropna(inplace=True)
        
        print(f"Successfully loaded {len(data)} rows of clean data")
        return data
    
    except Exception as e:
        print(f"Error loading data: {e}")
        return None


# ==================== INDICATOR CALCULATION FUNCTION ====================
def calculate_indicators(data):
    """
    Calculate technical indicators for the trading strategy.
    
    Parameters:
    -----------
    data : pd.DataFrame
        OHLCV data with columns: Open, High, Low, Close, Volume
    
    Returns:
    --------
    pd.DataFrame
        Data with added indicator columns
    """
    print("Calculating technical indicators...")
    
    # Calculate Simple Moving Averages
    data['SMA_Fast'] = ta.trend.sma_indicator(data['Close'], window=SMA_FAST)
    data['SMA_Slow'] = ta.trend.sma_indicator(data['Close'], window=SMA_SLOW)
    
    # Calculate RSI
    data['RSI'] = ta.momentum.rsi(data['Close'], window=RSI_PERIOD)
    
    # Remove rows where indicators are NaN (warmup period)
    data.dropna(inplace=True)
    
    print(f"Indicators calculated. Data after warmup: {len(data)} rows")
    return data


# ==================== SIGNAL GENERATION FUNCTION ====================
def generate_signals(data):
    """
    Generate buy and sell signals based on strategy rules.
    
    Buy Rules:
    - Golden Cross: SMA_Fast crosses above SMA_Slow
    - RSI filter: RSI between RSI_OVERSOLD (30) and RSI_UPPER (70)
    
    Sell Rules:
    - Death Cross: SMA_Fast crosses below SMA_Slow
    - RSI overbought: RSI > RSI_OVERBOUGHT (75)
    - Stop-loss or take-profit hit (handled in backtest)
    
    Parameters:
    -----------
    data : pd.DataFrame
        Data with indicators calculated
    
    Returns:
    --------
    pd.DataFrame
        Data with Signal column (1=buy, -1=sell, 0=hold)
    """
    print("Generating trading signals...")
    
    data['Signal'] = 0  # 0 = hold, 1 = buy, -1 = sell
    
    # Calculate SMA crossovers
    data['SMA_Cross_Up'] = (data['SMA_Fast'] > data['SMA_Slow']) & (data['SMA_Fast'].shift(1) <= data['SMA_Slow'].shift(1))
    data['SMA_Cross_Down'] = (data['SMA_Fast'] < data['SMA_Slow']) & (data['SMA_Fast'].shift(1) >= data['SMA_Slow'].shift(1))
    
    # Generate buy signals: Golden Cross + RSI filter
    buy_condition = (
        data['SMA_Cross_Up'] & 
        (data['RSI'] > RSI_OVERSOLD) & 
        (data['RSI'] < RSI_UPPER)
    )
    data.loc[buy_condition, 'Signal'] = 1
    
    # Generate sell signals: Death Cross OR RSI overbought
    sell_condition = data['SMA_Cross_Down'] | (data['RSI'] > RSI_OVERBOUGHT)
    data.loc[sell_condition, 'Signal'] = -1
    
    buy_signals = (data['Signal'] == 1).sum()
    sell_signals = (data['Signal'] == -1).sum()
    
    print(f"Generated {buy_signals} buy signals and {sell_signals} sell signals")
    return data


# ==================== BACKTEST ENGINE ====================
def run_backtest(data, initial_capital, stop_loss_pct, take_profit_pct):
    """
    Run backtest simulation with position tracking and risk management.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Data with signals
    initial_capital : float
        Starting capital
    stop_loss_pct : float
        Stop loss percentage (e.g., 0.02 for 2%)
    take_profit_pct : float
        Take profit percentage (e.g., 0.04 for 4%)
    
    Returns:
    --------
    tuple
        (trades_df, equity_curve) - trades dataframe and equity curve series
    """
    print("Running backtest simulation...")
    
    capital = initial_capital
    position = None  # None or {'entry_price': float, 'entry_date': date, 'shares': float}
    trades = []
    equity_values = [capital]
    
    for i, (date, row) in enumerate(data.iterrows()):
        current_price = row['Close']
        
        # Check if we have an open position
        if position is not None:
            # Calculate unrealized P&L
            entry_price = position['entry_price']
            shares = position['shares']
            unrealized_pnl_pct = (current_price - entry_price) / entry_price
            
            # Check stop-loss
            if unrealized_pnl_pct <= -stop_loss_pct:
                # Stop-loss hit - close position
                exit_price = current_price
                exit_value = shares * exit_price
                pnl = exit_value - (shares * entry_price)
                capital += pnl
                
                trades.append({
                    'entry_date': position['entry_date'],
                    'exit_date': date,
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'shares': shares,
                    'pnl': pnl,
                    'pnl_pct': unrealized_pnl_pct,
                    'exit_reason': 'stop_loss'
                })
                
                position = None
            
            # Check take-profit
            elif unrealized_pnl_pct >= take_profit_pct:
                # Take-profit hit - close position
                exit_price = current_price
                exit_value = shares * exit_price
                pnl = exit_value - (shares * entry_price)
                capital += pnl
                
                trades.append({
                    'entry_date': position['entry_date'],
                    'exit_date': date,
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'shares': shares,
                    'pnl': pnl,
                    'pnl_pct': unrealized_pnl_pct,
                    'exit_reason': 'take_profit'
                })
                
                position = None
        
        # Check for new buy signal (only if no position)
        if position is None and row['Signal'] == 1:
            # Calculate position size (use all available capital)
            shares = capital / current_price
            position = {
                'entry_price': current_price,
                'entry_date': date,
                'shares': shares
            }
        
        # Check for sell signal (close position if we have one)
        if position is not None and row['Signal'] == -1:
            entry_price = position['entry_price']
            shares = position['shares']
            exit_price = current_price
            exit_value = shares * exit_price
            pnl = exit_value - (shares * entry_price)
            capital += pnl
            
            trades.append({
                'entry_date': position['entry_date'],
                'exit_date': date,
                'entry_price': entry_price,
                'exit_price': exit_price,
                'shares': shares,
                'pnl': pnl,
                'pnl_pct': (exit_price - entry_price) / entry_price,
                'exit_reason': 'signal'
            })
            
            position = None
        
        # Calculate current equity (capital + position value if any)
        if position is not None:
            position_value = position['shares'] * current_price
            current_equity = capital - (position['shares'] * position['entry_price']) + position_value
        else:
            current_equity = capital
        
        equity_values.append(current_equity)
    
    # Close any remaining position at the last price
    if position is not None:
        entry_price = position['entry_price']
        shares = position['shares']
        exit_price = data.iloc[-1]['Close']
        exit_value = shares * exit_price
        pnl = exit_value - (shares * entry_price)
        capital += pnl
        
        trades.append({
            'entry_date': position['entry_date'],
            'exit_date': data.index[-1],
            'entry_price': entry_price,
            'exit_price': exit_price,
            'shares': shares,
            'pnl': pnl,
            'pnl_pct': (exit_price - entry_price) / entry_price,
            'exit_reason': 'end_of_period'
        })
    
    trades_df = pd.DataFrame(trades)
    equity_curve = pd.Series(equity_values, index=[data.index[0]] + list(data.index))
    
    print(f"Backtest completed. Total trades: {len(trades_df)}")
    return trades_df, equity_curve


# ==================== PERFORMANCE METRICS FUNCTION ====================
def calculate_performance_metrics(trades_df, initial_capital, final_capital):
    """
    Calculate key performance metrics for the backtest.
    
    Parameters:
    -----------
    trades_df : pd.DataFrame
        DataFrame with all trades
    initial_capital : float
        Starting capital
    final_capital : float
        Ending capital
    
    Returns:
    --------
    dict
        Dictionary with performance metrics
    """
    if trades_df.empty:
        return {
            'total_trades': 0,
            'win_rate': 0,
            'net_return': 0,
            'profit_factor': 0,
            'avg_win': 0,
            'avg_loss': 0,
            'max_drawdown': 0
        }
    
    total_trades = len(trades_df)
    winning_trades = trades_df[trades_df['pnl'] > 0]
    losing_trades = trades_df[trades_df['pnl'] <= 0]
    
    win_rate = len(winning_trades) / total_trades if total_trades > 0 else 0
    net_return = (final_capital - initial_capital) / initial_capital
    
    gross_profit = winning_trades['pnl'].sum() if not winning_trades.empty else 0
    gross_loss = abs(losing_trades['pnl'].sum()) if not losing_trades.empty else 0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    avg_win = winning_trades['pnl'].mean() if not winning_trades.empty else 0
    avg_loss = losing_trades['pnl'].mean() if not losing_trades.empty else 0
    
    # Calculate max drawdown from equity curve
    max_drawdown = 0  # Will be calculated from equity curve
    
    metrics = {
        'total_trades': total_trades,
        'win_rate': win_rate,
        'net_return': net_return,
        'profit_factor': profit_factor,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'max_drawdown': max_drawdown,
        'gross_profit': gross_profit,
        'gross_loss': gross_loss
    }
    
    return metrics


# ==================== VISUALIZATION FUNCTION ====================
def plot_results(data, equity_curve, trades_df, ticker, metrics):
    """
    Create comprehensive visualization with price chart and equity curve.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Data with indicators and signals
    equity_curve : pd.Series
        Equity curve over time
    trades_df : pd.DataFrame
        All trades from backtest
    ticker : str
        Ticker symbol for title
    metrics : dict
        Performance metrics
    """
    print("Creating visualization...")
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # Plot 1: Price chart with indicators and signals
    ax1.plot(data.index, data['Close'], label='Close Price', linewidth=2, alpha=0.7)
    ax1.plot(data.index, data['SMA_Fast'], label=f'SMA {SMA_FAST}', linewidth=1.5, alpha=0.8)
    ax1.plot(data.index, data['SMA_Slow'], label=f'SMA {SMA_SLOW}', linewidth=1.5, alpha=0.8)
    
    # Plot buy and sell signals
    buy_signals = data[data['Signal'] == 1]
    sell_signals = data[data['Signal'] == -1]
    
    ax1.scatter(buy_signals.index, buy_signals['Close'], color='green', marker='^', s=100, label='Buy Signal', zorder=5)
    ax1.scatter(sell_signals.index, sell_signals['Close'], color='red', marker='v', s=100, label='Sell Signal', zorder=5)
    
    ax1.set_title(f'{ticker} Price Chart with Trading Signals', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Price (USD)')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Equity curve
    ax2.plot(equity_curve.index, equity_curve.values, label='Equity Curve', linewidth=2, color='blue')
    ax2.axhline(y=INITIAL_CAPITAL, color='gray', linestyle='--', alpha=0.5, label='Initial Capital')
    
    ax2.set_title('Equity Curve', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Portfolio Value (USD)')
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    
    # Add performance metrics as text
    metrics_text = f"""
Performance Metrics:
Total Trades: {metrics['total_trades']}
Win Rate: {metrics['win_rate']:.2%}
Net Return: {metrics['net_return']:.2%}
Profit Factor: {metrics['profit_factor']:.2f}
Avg Win: ${metrics['avg_win']:.2f}
Avg Loss: ${metrics['avg_loss']:.2f}
"""
    ax2.text(0.02, 0.98, metrics_text, transform=ax2.transAxes, fontsize=10,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    # Save the plot
    plot_filename = f"{ticker}_backtest_results.png"
    plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
    print(f"Visualization saved as: {plot_filename}")
    plt.close()


# ==================== MAIN EXECUTION ====================
def main():
    """
    Main function to execute Phase 2 of the trading bot.
    """
    print("="*70)
    print("PHASE 2: RULE-BASED TRADING BOT - STRATEGY & BACKTESTING")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  Ticker: {TICKER}")
    print(f"  Timeframe: {TIMEFRAME}")
    print(f"  Date Range: {START_DATE} to {END_DATE}")
    print(f"  Initial Capital: ${INITIAL_CAPITAL:,.2f}")
    print(f"  Stop Loss: {STOP_LOSS_PCT:.2%}")
    print(f"  Take Profit: {TAKE_PROFIT_PCT:.2%}")
    print(f"  Risk-Reward Ratio: {RISK_REWARD_RATIO}:1")
    print(f"  Strategy: SMA {SMA_FAST}/{SMA_SLOW} Golden Cross + RSI {RSI_PERIOD} filter")
    
    # Step 1: Load historical data
    print("\n" + "-"*70)
    print("STEP 1: Loading Historical Data")
    print("-"*70)
    data = load_historical_data(TICKER, START_DATE, END_DATE, TIMEFRAME)
    
    if data is None:
        print("Failed to load data. Please check the ticker symbol and try again.")
        return
    
    # Step 2: Calculate indicators
    print("\n" + "-"*70)
    print("STEP 2: Calculating Technical Indicators")
    print("-"*70)
    data = calculate_indicators(data)
    
    # Step 3: Generate signals
    print("\n" + "-"*70)
    print("STEP 3: Generating Trading Signals")
    print("-"*70)
    data = generate_signals(data)
    
    # Step 4: Run backtest
    print("\n" + "-"*70)
    print("STEP 4: Running Backtest Simulation")
    print("-"*70)
    trades_df, equity_curve = run_backtest(data, INITIAL_CAPITAL, STOP_LOSS_PCT, TAKE_PROFIT_PCT)
    
    # Step 5: Calculate performance metrics
    print("\n" + "-"*70)
    print("STEP 5: Calculating Performance Metrics")
    print("-"*70)
    final_capital = equity_curve.iloc[-1]
    metrics = calculate_performance_metrics(trades_df, INITIAL_CAPITAL, final_capital)
    
    print("\n" + "="*70)
    print("PERFORMANCE SUMMARY")
    print("="*70)
    print(f"Initial Capital: ${INITIAL_CAPITAL:,.2f}")
    print(f"Final Capital: ${final_capital:,.2f}")
    print(f"Total Trades: {metrics['total_trades']}")
    print(f"Win Rate: {metrics['win_rate']:.2%}")
    print(f"Net Return: {metrics['net_return']:.2%}")
    print(f"Profit Factor: {metrics['profit_factor']:.2f}")
    print(f"Average Win: ${metrics['avg_win']:.2f}")
    print(f"Average Loss: ${metrics['avg_loss']:.2f}")
    print(f"Gross Profit: ${metrics['gross_profit']:,.2f}")
    print(f"Gross Loss: ${metrics['gross_loss']:,.2f}")
    
    # Step 6: Visualize results
    print("\n" + "-"*70)
    print("STEP 6: Creating Visualization")
    print("-"*70)
    plot_results(data, equity_curve, trades_df, TICKER, metrics)
    
    # Step 7: Save results
    print("\n" + "-"*70)
    print("STEP 7: Saving Results")
    print("-"*70)
    
    # Save trades
    trades_filename = f"{TICKER}_trades.csv"
    trades_df.to_csv(trades_filename, index=False)
    print(f"Trades saved as: {trades_filename}")
    
    # Save equity curve
    equity_filename = f"{TICKER}_equity_curve.csv"
    equity_curve.to_csv(equity_filename, header=['Equity'])
    print(f"Equity curve saved as: {equity_filename}")
    
    # Save performance metrics
    metrics_df = pd.DataFrame([metrics])
    metrics_filename = f"{TICKER}_metrics.csv"
    metrics_df.to_csv(metrics_filename, index=False)
    print(f"Performance metrics saved as: {metrics_filename}")
    
    print("\n" + "="*70)
    print("PHASE 2 COMPLETED SUCCESSFULLY")
    print("="*70)
    print("\nNext Steps:")
    print("  - Review the backtest results and visualization")
    print("  - Adjust strategy parameters in the CONFIGURATION SECTION")
    print("  - Experiment with different tickers and timeframes")
    print("  - Proceed to Phase 3: Optimization and Advanced Features")


if __name__ == "__main__":
    main()
