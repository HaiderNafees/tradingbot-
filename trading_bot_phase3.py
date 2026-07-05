"""
Phase 3: Rule-Based Trading Bot - Optimization & Rule Tuning

This script builds on Phase 2 with advanced optimization features:
- Multiple strategy variations (Fast, Medium, Original trend)
- Advanced filters (volume, volatility, RSI fine-tuning)
- Automatic parameter testing for SL/TP combinations
- Walk-forward validation to avoid overfitting
- Comparative performance analysis
- Pure Python implementation (no vectorbt, numba, or llvmlite)
"""

import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import ta
from itertools import product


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
RISK_PER_TRADE_PCT = 0.02  # 2% risk per trade

# Strategy Selection
STRATEGY_TYPE = "ALL"  # Options: "FAST", "MEDIUM", "ORIGINAL", "ALL"

# Strategy Parameters
# Fast Trend: SMA20 / SMA50
FAST_SMA_SHORT = 20
FAST_SMA_LONG = 50

# Medium Trend: SMA50 / SMA100
MEDIUM_SMA_SHORT = 50
MEDIUM_SMA_LONG = 100

# Original Trend: SMA50 / SMA200
ORIGINAL_SMA_SHORT = 50
ORIGINAL_SMA_LONG = 200

# RSI Configuration
RSI_PERIOD = 14
RSI_LOWER = 25  # Lower RSI bound for buy filter
RSI_UPPER = 75  # Upper RSI bound for buy filter
RSI_OVERBOUGHT = 75  # RSI level for sell signal
RSI_OVERSOLD = 25  # RSI level for buy signal

# Filter Configuration
USE_VOLUME_FILTER = True  # Enable volume threshold filter
VOLUME_MA_PERIOD = 20  # Period for volume moving average
VOLUME_THRESHOLD_MULT = 0.8  # Volume must be > X times average (lowered to allow more trades)

USE_VOLATILITY_FILTER = True  # Enable ATR volatility filter
ATR_PERIOD = 14  # ATR period
ATR_THRESHOLD = 0.05  # Avoid if ATR > X% of price (increased to allow more trades)

# Parameter Testing Configuration
ENABLE_PARAMETER_TESTING = True  # Test multiple SL/TP combinations
SL_TP_COMBINATIONS = [
    (0.02, 0.04),  # 2% SL, 4% TP (1:2)
    (0.03, 0.06),  # 3% SL, 6% TP (1:2)
    (0.04, 0.08),  # 4% SL, 8% TP (1:2)
    (0.05, 0.10),  # 5% SL, 10% TP (1:2)
]

# Walk-Forward Configuration
ENABLE_WALK_FORWARD = True  # Enable walk-forward validation
TRAINING_PCT = 0.6  # 60% training, 40% testing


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
def calculate_indicators(data, sma_short, sma_long):
    """
    Calculate technical indicators for the trading strategy.
    
    Parameters:
    -----------
    data : pd.DataFrame
        OHLCV data with columns: Open, High, Low, Close, Volume
    sma_short : int
        Short SMA period
    sma_long : int
        Long SMA period
    
    Returns:
    --------
    pd.DataFrame
        Data with added indicator columns
    """
    # Calculate Simple Moving Averages
    data['SMA_Short'] = ta.trend.sma_indicator(data['Close'], window=sma_short)
    data['SMA_Long'] = ta.trend.sma_indicator(data['Close'], window=sma_long)
    
    # Calculate RSI
    data['RSI'] = ta.momentum.rsi(data['Close'], window=RSI_PERIOD)
    
    # Calculate Volume MA for volume filter
    data['Volume_MA'] = ta.trend.sma_indicator(data['Volume'], window=VOLUME_MA_PERIOD)
    
    # Calculate ATR for volatility filter
    data['ATR'] = ta.volatility.average_true_range(data['High'], data['Low'], data['Close'], window=ATR_PERIOD)
    data['ATR_Pct'] = data['ATR'] / data['Close']
    
    # Remove rows where indicators are NaN (warmup period)
    data.dropna(inplace=True)
    
    return data


# ==================== FILTER FUNCTIONS ====================
def apply_volume_filter(data):
    """
    Apply volume threshold filter - only trade if volume > average.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Data with Volume_MA calculated
    
    Returns:
    --------
    pd.Series
        Boolean series indicating if volume filter passes
    """
    if not USE_VOLUME_FILTER:
        return pd.Series([True] * len(data), index=data.index)
    
    volume_pass = data['Volume'] > (data['Volume_MA'] * VOLUME_THRESHOLD_MULT)
    return volume_pass


def apply_volatility_filter(data):
    """
    Apply ATR volatility filter - avoid very choppy markets.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Data with ATR_Pct calculated
    
    Returns:
    --------
    pd.Series
        Boolean series indicating if volatility filter passes
    """
    if not USE_VOLATILITY_FILTER:
        return pd.Series([True] * len(data), index=data.index)
    
    volatility_pass = data['ATR_Pct'] < ATR_THRESHOLD
    return volatility_pass


def apply_rsi_filter(data):
    """
    Apply RSI range filter for buy signals.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Data with RSI calculated
    
    Returns:
    --------
    pd.Series
        Boolean series indicating if RSI filter passes for buy
    """
    rsi_pass = (data['RSI'] > RSI_LOWER) & (data['RSI'] < RSI_UPPER)
    return rsi_pass


# ==================== SIGNAL GENERATION FUNCTION ====================
def generate_signals(data, strategy_name):
    """
    Generate buy and sell signals based on strategy rules.
    
    Buy Rules:
    - SMA_Short crosses above SMA_Long
    - RSI filter: RSI between RSI_LOWER and RSI_UPPER
    - Volume filter: Volume > average (if enabled)
    - Volatility filter: ATR not too high (if enabled)
    
    Sell Rules:
    - SMA_Short crosses below SMA_Long
    - RSI overbought: RSI > RSI_OVERBOUGHT
    - Stop-loss or take-profit hit (handled in backtest)
    
    Parameters:
    -----------
    data : pd.DataFrame
        Data with indicators calculated
    strategy_name : str
        Name of the strategy for logging
    
    Returns:
    --------
    pd.DataFrame
        Data with Signal column (1=buy, -1=sell, 0=hold)
    """
    # Calculate SMA crossovers
    data['SMA_Cross_Up'] = (data['SMA_Short'] > data['SMA_Long']) & (data['SMA_Short'].shift(1) <= data['SMA_Long'].shift(1))
    data['SMA_Cross_Down'] = (data['SMA_Short'] < data['SMA_Long']) & (data['SMA_Short'].shift(1) >= data['SMA_Long'].shift(1))
    
    # Apply filters
    volume_pass = apply_volume_filter(data)
    volatility_pass = apply_volatility_filter(data)
    rsi_pass = apply_rsi_filter(data)
    
    # Initialize signals
    data['Signal'] = 0
    
    # Generate buy signals: Golden Cross + all filters
    buy_condition = (
        data['SMA_Cross_Up'] & 
        rsi_pass & 
        volume_pass & 
        volatility_pass
    )
    data.loc[buy_condition, 'Signal'] = 1
    
    # Generate sell signals: Death Cross OR RSI overbought
    sell_condition = data['SMA_Cross_Down'] | (data['RSI'] > RSI_OVERBOUGHT)
    data.loc[sell_condition, 'Signal'] = -1
    
    buy_signals = (data['Signal'] == 1).sum()
    sell_signals = (data['Signal'] == -1).sum()
    
    print(f"  {strategy_name}: {buy_signals} buy signals, {sell_signals} sell signals")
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
        
        # Calculate current equity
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
            'gross_profit': 0,
            'gross_loss': 0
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
    
    metrics = {
        'total_trades': total_trades,
        'win_rate': win_rate,
        'net_return': net_return,
        'profit_factor': profit_factor,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'gross_profit': gross_profit,
        'gross_loss': gross_loss
    }
    
    return metrics


# ==================== STRATEGY TESTING FUNCTION ====================
def test_strategy(data, sma_short, sma_long, strategy_name, sl_tp_combinations):
    """
    Test a strategy with multiple SL/TP combinations.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Original OHLCV data
    sma_short : int
        Short SMA period
    sma_long : int
        Long SMA period
    strategy_name : str
        Name of the strategy
    sl_tp_combinations : list
        List of (stop_loss, take_profit) tuples
    
    Returns:
    --------
    list
        List of result dictionaries for each SL/TP combination
    """
    print(f"\nTesting {strategy_name} strategy...")
    results = []
    
    # Copy data and calculate indicators
    data_copy = data.copy()
    data_copy = calculate_indicators(data_copy, sma_short, sma_long)
    data_copy = generate_signals(data_copy, strategy_name)
    
    for sl, tp in sl_tp_combinations:
        trades_df, equity_curve = run_backtest(data_copy, INITIAL_CAPITAL, sl, tp)
        final_capital = equity_curve.iloc[-1]
        metrics = calculate_performance_metrics(trades_df, INITIAL_CAPITAL, final_capital)
        
        result = {
            'strategy': strategy_name,
            'sma_short': sma_short,
            'sma_long': sma_long,
            'stop_loss': sl,
            'take_profit': tp,
            **metrics
        }
        results.append(result)
        
        print(f"    SL/TP {sl:.1%}/{tp:.1%}: {metrics['total_trades']} trades, "
              f"Win Rate: {metrics['win_rate']:.1%}, Return: {metrics['net_return']:.1%}, "
              f"Profit Factor: {metrics['profit_factor']:.2f}")
    
    return results


# ==================== WALK-FORWARD VALIDATION ====================
def walk_forward_validation(data, sma_short, sma_long, stop_loss_pct, take_profit_pct):
    """
    Perform walk-forward validation to avoid overfitting.
    
    Parameters:
    -----------
    data : pd.DataFrame
        OHLCV data
    sma_short : int
        Short SMA period
    sma_long : int
        Long SMA period
    stop_loss_pct : float
        Stop loss percentage
    take_profit_pct : float
        Take profit percentage
    
    Returns:
    --------
    dict
        Walk-forward validation results
    """
    if not ENABLE_WALK_FORWARD:
        return None
    
    print(f"\nPerforming walk-forward validation...")
    
    # Split data into training and testing periods
    split_idx = int(len(data) * TRAINING_PCT)
    train_data = data.iloc[:split_idx].copy()
    test_data = data.iloc[split_idx:].copy()
    
    # Calculate indicators and generate signals on training data
    train_data = calculate_indicators(train_data, sma_short, sma_long)
    train_data = generate_signals(train_data, "Training")
    
    # Run backtest on training data
    train_trades, train_equity = run_backtest(train_data, INITIAL_CAPITAL, stop_loss_pct, take_profit_pct)
    train_final = train_equity.iloc[-1]
    train_metrics = calculate_performance_metrics(train_trades, INITIAL_CAPITAL, train_final)
    
    # Apply same indicators to test data
    test_data = calculate_indicators(test_data, sma_short, sma_long)
    test_data = generate_signals(test_data, "Testing")
    
    # Run backtest on test data
    test_trades, test_equity = run_backtest(test_data, INITIAL_CAPITAL, stop_loss_pct, take_profit_pct)
    test_final = test_equity.iloc[-1]
    test_metrics = calculate_performance_metrics(test_trades, INITIAL_CAPITAL, test_final)
    
    print(f"  Training: {train_metrics['total_trades']} trades, Win Rate: {train_metrics['win_rate']:.1%}, "
          f"Return: {train_metrics['net_return']:.1%}")
    print(f"  Testing: {test_metrics['total_trades']} trades, Win Rate: {test_metrics['win_rate']:.1%}, "
          f"Return: {test_metrics['net_return']:.1%}")
    
    return {
        'train_metrics': train_metrics,
        'test_metrics': test_metrics,
        'overfitting_score': abs(train_metrics['win_rate'] - test_metrics['win_rate'])
    }


# ==================== COMPARATIVE REPORT ====================
def generate_comparative_report(all_results):
    """
    Generate a comparative report of all tested strategies.
    
    Parameters:
    -----------
    all_results : list
        List of all result dictionaries
    
    Returns:
    --------
    pd.DataFrame
        Comparative results DataFrame
    """
    results_df = pd.DataFrame(all_results)
    
    # Filter for results meeting criteria
    qualified = results_df[
        (results_df['win_rate'] >= 0.65) & 
        (results_df['profit_factor'] >= 1.5)
    ].sort_values('win_rate', ascending=False)
    
    print("\n" + "="*70)
    print("QUALIFIED STRATEGIES (Win Rate >= 65%, Profit Factor >= 1.5)")
    print("="*70)
    
    if not qualified.empty:
        print(qualified[['strategy', 'stop_loss', 'take_profit', 'total_trades', 
                        'win_rate', 'net_return', 'profit_factor']].to_string(index=False))
        
        best = qualified.iloc[0]
        print(f"\n🏆 BEST STRATEGY: {best['strategy']}")
        print(f"   Parameters: SMA {best['sma_short']}/{best['sma_long']}, "
              f"SL/TP {best['stop_loss']:.1%}/{best['take_profit']:.1%}")
        print(f"   Performance: {best['total_trades']} trades, "
              f"{best['win_rate']:.1%} win rate, {best['net_return']:.1%} return")
    else:
        print("No strategies met the qualification criteria.")
        print("\nTop 3 strategies by win rate:")
        top3 = results_df.nlargest(3, 'win_rate')
        print(top3[['strategy', 'stop_loss', 'take_profit', 'total_trades', 
                   'win_rate', 'net_return', 'profit_factor']].to_string(index=False))
    
    return results_df


# ==================== VISUALIZATION FUNCTION ====================
def plot_comparison(results_df, ticker):
    """
    Create comparison visualization of all strategies.
    
    Parameters:
    -----------
    results_df : pd.DataFrame
        Results from all strategy tests
    ticker : str
        Ticker symbol for title
    """
    print("\nCreating comparison visualization...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Win Rate by Strategy
    for strategy in results_df['strategy'].unique():
        strategy_data = results_df[results_df['strategy'] == strategy]
        axes[0, 0].bar(strategy_data['stop_loss'].astype(str) + '/' + strategy_data['take_profit'].astype(str),
                       strategy_data['win_rate'], label=strategy, alpha=0.7)
    
    axes[0, 0].set_title('Win Rate by Strategy and SL/TP', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('Win Rate')
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axhline(y=0.70, color='red', linestyle='--', alpha=0.5, label='Target (70%)')
    
    # Plot 2: Net Return by Strategy
    for strategy in results_df['strategy'].unique():
        strategy_data = results_df[results_df['strategy'] == strategy]
        axes[0, 1].bar(strategy_data['stop_loss'].astype(str) + '/' + strategy_data['take_profit'].astype(str),
                       strategy_data['net_return'], label=strategy, alpha=0.7)
    
    axes[0, 1].set_title('Net Return by Strategy and SL/TP', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('Net Return')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Total Trades by Strategy
    for strategy in results_df['strategy'].unique():
        strategy_data = results_df[results_df['strategy'] == strategy]
        axes[1, 0].bar(strategy_data['stop_loss'].astype(str) + '/' + strategy_data['take_profit'].astype(str),
                       strategy_data['total_trades'], label=strategy, alpha=0.7)
    
    axes[1, 0].set_title('Total Trades by Strategy and SL/TP', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('Number of Trades')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Profit Factor by Strategy
    for strategy in results_df['strategy'].unique():
        strategy_data = results_df[results_df['strategy'] == strategy]
        axes[1, 1].bar(strategy_data['stop_loss'].astype(str) + '/' + strategy_data['take_profit'].astype(str),
                       strategy_data['profit_factor'], label=strategy, alpha=0.7)
    
    axes[1, 1].set_title('Profit Factor by Strategy and SL/TP', fontsize=12, fontweight='bold')
    axes[1, 1].set_ylabel('Profit Factor')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].axhline(y=1.5, color='red', linestyle='--', alpha=0.5, label='Target (1.5)')
    
    plt.suptitle(f'{ticker} Strategy Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # Save the plot
    plot_filename = f"{ticker}_strategy_comparison.png"
    plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
    print(f"Comparison visualization saved as: {plot_filename}")
    plt.close()


# ==================== MAIN EXECUTION ====================
def main():
    """
    Main function to execute Phase 3 of the trading bot.
    """
    print("="*70)
    print("PHASE 3: RULE-BASED TRADING BOT - OPTIMIZATION & RULE TUNING")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  Ticker: {TICKER}")
    print(f"  Timeframe: {TIMEFRAME}")
    print(f"  Date Range: {START_DATE} to {END_DATE}")
    print(f"  Initial Capital: ${INITIAL_CAPITAL:,.2f}")
    print(f"  Risk Per Trade: {RISK_PER_TRADE_PCT:.2%}")
    print(f"  Strategy Type: {STRATEGY_TYPE}")
    print(f"\nFilters:")
    print(f"  Volume Filter: {USE_VOLUME_FILTER}")
    print(f"  Volatility Filter: {USE_VOLATILITY_FILTER}")
    print(f"  RSI Range: {RSI_LOWER}-{RSI_UPPER}")
    
    # Step 1: Load historical data
    print("\n" + "-"*70)
    print("STEP 1: Loading Historical Data")
    print("-"*70)
    data = load_historical_data(TICKER, START_DATE, END_DATE, TIMEFRAME)
    
    if data is None:
        print("Failed to load data. Please check the ticker symbol and try again.")
        return
    
    # Step 2: Define strategies to test
    print("\n" + "-"*70)
    print("STEP 2: Setting Up Strategy Variations")
    print("-"*70)
    
    strategies = []
    if STRATEGY_TYPE in ["FAST", "ALL"]:
        strategies.append(("Fast Trend", FAST_SMA_SHORT, FAST_SMA_LONG))
    if STRATEGY_TYPE in ["MEDIUM", "ALL"]:
        strategies.append(("Medium Trend", MEDIUM_SMA_SHORT, MEDIUM_SMA_LONG))
    if STRATEGY_TYPE in ["ORIGINAL", "ALL"]:
        strategies.append(("Original", ORIGINAL_SMA_SHORT, ORIGINAL_SMA_LONG))
    
    print(f"Strategies to test: {[s[0] for s in strategies]}")
    
    # Step 3: Test strategies with parameter combinations
    print("\n" + "-"*70)
    print("STEP 3: Testing Strategies with Parameter Combinations")
    print("-"*70)
    
    all_results = []
    for strategy_name, sma_short, sma_long in strategies:
        if ENABLE_PARAMETER_TESTING:
            results = test_strategy(data, sma_short, sma_long, strategy_name, SL_TP_COMBINATIONS)
            all_results.extend(results)
        else:
            # Test with default parameters only
            results = test_strategy(data, sma_short, sma_long, strategy_name, 
                                   [(STOP_LOSS_PCT, TAKE_PROFIT_PCT)])
            all_results.extend(results)
    
    # Step 4: Generate comparative report
    print("\n" + "-"*70)
    print("STEP 4: Generating Comparative Report")
    print("-"*70)
    results_df = generate_comparative_report(all_results)
    
    # Step 5: Walk-forward validation for best strategy
    print("\n" + "-"*70)
    print("STEP 5: Walk-Forward Validation")
    print("-"*70)
    
    if not results_df.empty:
        best = results_df.loc[results_df['win_rate'].idxmax()]
        wf_results = walk_forward_validation(data, best['sma_short'], best['sma_long'], 
                                            best['stop_loss'], best['take_profit'])
    
    # Step 6: Create visualization
    print("\n" + "-"*70)
    print("STEP 6: Creating Comparison Visualization")
    print("-"*70)
    plot_comparison(results_df, TICKER)
    
    # Step 7: Save results
    print("\n" + "-"*70)
    print("STEP 7: Saving Results")
    print("-"*70)
    
    results_filename = f"{TICKER}_optimization_results.csv"
    results_df.to_csv(results_filename, index=False)
    print(f"Optimization results saved as: {results_filename}")
    
    print("\n" + "="*70)
    print("PHASE 3 COMPLETED SUCCESSFULLY")
    print("="*70)
    print("\nRecommendations:")
    print("  - Review the qualified strategies in the report")
    print("  - Use walk-forward validation to check for overfitting")
    print("  - Adjust filter parameters to improve trade quality")
    print("  - Test on different assets to validate robustness")


if __name__ == "__main__":
    main()
