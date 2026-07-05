"""
Phase 4: Rule-Based Trading Bot - Strategy Expansion & Higher Trade Frequency

This script builds on Phase 3 with additional strategy types:
- Mean Reversion: Bollinger Bands + RSI
- Momentum Breakout: Resistance breakout + volume surge
- Existing SMA crossover strategies (Fast, Medium, Original)
- Strategy combination options (single or confirmation mode)
- Enhanced performance tracking with Max Drawdown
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
RISK_PER_TRADE_PCT = 0.02  # 2% risk per trade

# Strategy Selection
STRATEGY_TYPE = "ALL"  # Options: "MEAN_REVERSION", "MOMENTUM", "FAST", "MEDIUM", "ORIGINAL", "ALL"
STRATEGY_MODE = "SINGLE"  # Options: "SINGLE" (run each separately), "COMBINE" (require confirmation)

# SMA Crossover Parameters (for existing strategies)
FAST_SMA_SHORT = 20
FAST_SMA_LONG = 50
MEDIUM_SMA_SHORT = 50
MEDIUM_SMA_LONG = 100
ORIGINAL_SMA_SHORT = 50
ORIGINAL_SMA_LONG = 200

# Mean Reversion Parameters (Bollinger Bands + RSI)
BB_PERIOD = 20  # Bollinger Bands period
BB_STD = 2  # Standard deviations for bands
RSI_PERIOD_MR = 14  # RSI period for mean reversion
RSI_OVERSOLD_MR = 30  # RSI oversold level for buy
RSI_OVERBOUGHT_MR = 70  # RSI overbought level for sell

# Momentum Breakout Parameters
RESISTANCE_PERIOD = 20  # Lookback period for resistance
VOLUME_SURGE_MULT = 1.5  # Volume must be X times average for breakout
RSI_PERIOD_MOM = 14  # RSI period for momentum
RSI_EXIT_MOM = 75  # RSI level to exit momentum trade

# Common RSI Configuration
RSI_PERIOD = 14
RSI_LOWER = 25
RSI_UPPER = 75

# Filter Configuration
USE_VOLUME_FILTER = True
VOLUME_MA_PERIOD = 20
VOLUME_THRESHOLD_MULT = 0.8

USE_VOLATILITY_FILTER = True
ATR_PERIOD = 14
ATR_THRESHOLD_LOW = 0.01  # Avoid if volatility too low (no movement)
ATR_THRESHOLD_HIGH = 0.05  # Avoid if volatility too high (too choppy)

# Parameter Testing Configuration
ENABLE_PARAMETER_TESTING = True
SL_TP_COMBINATIONS = [
    (0.02, 0.04),  # 2% SL, 4% TP (1:2)
    (0.03, 0.06),  # 3% SL, 6% TP (1:2)
    (0.04, 0.08),  # 4% SL, 8% TP (1:2)
    (0.05, 0.10),  # 5% SL, 10% TP (1:2)
]

# Performance Targets
TARGET_WIN_RATE = 0.68  # 68% target win rate
TARGET_PROFIT_FACTOR = 1.5  # 1.5 target profit factor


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
        data = yf.download(ticker, start=start_date, end=end_date, interval=timeframe, progress=False)
        
        if data.empty:
            raise ValueError(f"No data found for ticker {ticker}")
        
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        
        data.columns = data.columns.str.capitalize()
        data.dropna(inplace=True)
        
        print(f"Successfully loaded {len(data)} rows of clean data")
        return data
    
    except Exception as e:
        print(f"Error loading data: {e}")
        return None


# ==================== INDICATOR CALCULATION FUNCTION ====================
def calculate_indicators(data, strategy_type):
    """
    Calculate technical indicators based on strategy type.
    
    Parameters:
    -----------
    data : pd.DataFrame
        OHLCV data
    strategy_type : str
        Type of strategy to calculate indicators for
    
    Returns:
    --------
    pd.DataFrame
        Data with added indicator columns
    """
    # Common indicators
    data['Volume_MA'] = ta.trend.sma_indicator(data['Volume'], window=VOLUME_MA_PERIOD)
    data['ATR'] = ta.volatility.average_true_range(data['High'], data['Low'], data['Close'], window=ATR_PERIOD)
    data['ATR_Pct'] = data['ATR'] / data['Close']
    data['RSI'] = ta.momentum.rsi(data['Close'], window=RSI_PERIOD)
    
    # Strategy-specific indicators
    if strategy_type in ["FAST", "MEDIUM", "ORIGINAL"]:
        # SMA indicators for crossover strategies
        if strategy_type == "FAST":
            data['SMA_Short'] = ta.trend.sma_indicator(data['Close'], window=FAST_SMA_SHORT)
            data['SMA_Long'] = ta.trend.sma_indicator(data['Close'], window=FAST_SMA_LONG)
        elif strategy_type == "MEDIUM":
            data['SMA_Short'] = ta.trend.sma_indicator(data['Close'], window=MEDIUM_SMA_SHORT)
            data['SMA_Long'] = ta.trend.sma_indicator(data['Close'], window=MEDIUM_SMA_LONG)
        else:  # ORIGINAL
            data['SMA_Short'] = ta.trend.sma_indicator(data['Close'], window=ORIGINAL_SMA_SHORT)
            data['SMA_Long'] = ta.trend.sma_indicator(data['Close'], window=ORIGINAL_SMA_LONG)
    
    elif strategy_type == "MEAN_REVERSION":
        # Bollinger Bands for mean reversion
        bb = ta.volatility.BollingerBands(data['Close'], window=BB_PERIOD, window_dev=BB_STD)
        data['BB_Upper'] = bb.bollinger_hband()
        data['BB_Middle'] = bb.bollinger_mavg()
        data['BB_Lower'] = bb.bollinger_lband()
        data['BB_Width'] = (data['BB_Upper'] - data['BB_Lower']) / data['BB_Middle']
    
    elif strategy_type == "MOMENTUM":
        # Resistance and momentum indicators
        data['Resistance'] = data['Close'].rolling(window=RESISTANCE_PERIOD).max()
        data['Support'] = data['Close'].rolling(window=RESISTANCE_PERIOD).min()
        data['RSI_Mom'] = ta.momentum.rsi(data['Close'], window=RSI_PERIOD_MOM)
    
    data.dropna(inplace=True)
    return data


# ==================== FILTER FUNCTIONS ====================
def apply_volume_filter(data):
    """Apply volume threshold filter."""
    if not USE_VOLUME_FILTER:
        return pd.Series([True] * len(data), index=data.index)
    volume_pass = data['Volume'] > (data['Volume_MA'] * VOLUME_THRESHOLD_MULT)
    return volume_pass


def apply_volatility_filter(data):
    """Apply ATR volatility filter - avoid extreme volatility."""
    if not USE_VOLATILITY_FILTER:
        return pd.Series([True] * len(data), index=data.index)
    volatility_pass = (data['ATR_Pct'] >= ATR_THRESHOLD_LOW) & (data['ATR_Pct'] <= ATR_THRESHOLD_HIGH)
    return volatility_pass


def apply_rsi_filter(data):
    """Apply RSI range filter."""
    rsi_pass = (data['RSI'] > RSI_LOWER) & (data['RSI'] < RSI_UPPER)
    return rsi_pass


# ==================== SIGNAL GENERATION FUNCTIONS ====================
def generate_sma_signals(data, strategy_name):
    """
    Generate signals for SMA crossover strategies.
    
    Buy: SMA_Short crosses above SMA_Long + filters
    Sell: SMA_Short crosses below SMA_Long OR RSI > 75
    """
    data['SMA_Cross_Up'] = (data['SMA_Short'] > data['SMA_Long']) & (data['SMA_Short'].shift(1) <= data['SMA_Long'].shift(1))
    data['SMA_Cross_Down'] = (data['SMA_Short'] < data['SMA_Long']) & (data['SMA_Short'].shift(1) >= data['SMA_Long'].shift(1))
    
    volume_pass = apply_volume_filter(data)
    volatility_pass = apply_volatility_filter(data)
    rsi_pass = apply_rsi_filter(data)
    
    data['Signal'] = 0
    
    # Buy signals
    buy_condition = data['SMA_Cross_Up'] & rsi_pass & volume_pass & volatility_pass
    data.loc[buy_condition, 'Signal'] = 1
    
    # Sell signals
    sell_condition = data['SMA_Cross_Down'] | (data['RSI'] > RSI_UPPER)
    data.loc[sell_condition, 'Signal'] = -1
    
    buy_signals = (data['Signal'] == 1).sum()
    sell_signals = (data['Signal'] == -1).sum()
    print(f"  {strategy_name}: {buy_signals} buy signals, {sell_signals} sell signals")
    
    return data


def generate_mean_reversion_signals(data):
    """
    Generate signals for Mean Reversion strategy.
    
    Buy: Price touches lower Bollinger Band + RSI < 30 + filters
    Sell: Price touches upper Bollinger Band OR RSI > 70
    """
    data['Touch_Lower_BB'] = data['Close'] <= data['BB_Lower']
    data['Touch_Upper_BB'] = data['Close'] >= data['BB_Upper']
    
    volume_pass = apply_volume_filter(data)
    volatility_pass = apply_volatility_filter(data)
    
    data['Signal'] = 0
    
    # Buy signals: Touch lower BB + RSI oversold + filters
    buy_condition = (
        data['Touch_Lower_BB'] & 
        (data['RSI'] < RSI_OVERSOLD_MR) & 
        volume_pass & 
        volatility_pass
    )
    data.loc[buy_condition, 'Signal'] = 1
    
    # Sell signals: Touch upper BB OR RSI overbought
    sell_condition = data['Touch_Upper_BB'] | (data['RSI'] > RSI_OVERBOUGHT_MR)
    data.loc[sell_condition, 'Signal'] = -1
    
    buy_signals = (data['Signal'] == 1).sum()
    sell_signals = (data['Signal'] == -1).sum()
    print(f"  Mean Reversion: {buy_signals} buy signals, {sell_signals} sell signals")
    
    return data


def generate_momentum_signals(data):
    """
    Generate signals for Momentum Breakout strategy.
    
    Buy: Price breaks above resistance + volume surge + filters
    Sell: Price breaks below support OR RSI > 75
    """
    data['Breakout_Up'] = (data['Close'] > data['Resistance'].shift(1)) & (data['Close'].shift(1) <= data['Resistance'].shift(2))
    data['Breakout_Down'] = (data['Close'] < data['Support'].shift(1)) & (data['Close'].shift(1) >= data['Support'].shift(2))
    
    data['Volume_Surge'] = data['Volume'] > (data['Volume_MA'] * VOLUME_SURGE_MULT)
    
    volume_pass = apply_volume_filter(data)
    volatility_pass = apply_volatility_filter(data)
    
    data['Signal'] = 0
    
    # Buy signals: Breakout up + volume surge + filters
    buy_condition = data['Breakout_Up'] & data['Volume_Surge'] & volume_pass & volatility_pass
    data.loc[buy_condition, 'Signal'] = 1
    
    # Sell signals: Breakout down OR RSI overbought
    sell_condition = data['Breakout_Down'] | (data['RSI_Mom'] > RSI_EXIT_MOM)
    data.loc[sell_condition, 'Signal'] = -1
    
    buy_signals = (data['Signal'] == 1).sum()
    sell_signals = (data['Signal'] == -1).sum()
    print(f"  Momentum: {buy_signals} buy signals, {sell_signals} sell signals")
    
    return data


def generate_signals(data, strategy_type):
    """
    Generate signals based on strategy type.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Data with indicators calculated
    strategy_type : str
        Type of strategy
    
    Returns:
    --------
    pd.DataFrame
        Data with Signal column
    """
    if strategy_type in ["FAST", "MEDIUM", "ORIGINAL"]:
        return generate_sma_signals(data, strategy_type)
    elif strategy_type == "MEAN_REVERSION":
        return generate_mean_reversion_signals(data)
    elif strategy_type == "MOMENTUM":
        return generate_momentum_signals(data)
    else:
        raise ValueError(f"Unknown strategy type: {strategy_type}")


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
        Stop loss percentage
    take_profit_pct : float
        Take profit percentage
    
    Returns:
    --------
    tuple
        (trades_df, equity_curve, max_drawdown)
    """
    capital = initial_capital
    position = None
    trades = []
    equity_values = [capital]
    peak_equity = initial_capital
    max_drawdown = 0
    
    for i, (date, row) in enumerate(data.iterrows()):
        current_price = row['Close']
        
        if position is not None:
            entry_price = position['entry_price']
            shares = position['shares']
            unrealized_pnl_pct = (current_price - entry_price) / entry_price
            
            # Stop-loss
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
            
            # Take-profit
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
        
        # Buy signal
        if position is None and row['Signal'] == 1:
            shares = capital / current_price
            position = {
                'entry_price': current_price,
                'entry_date': date,
                'shares': shares
            }
        
        # Sell signal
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
        
        # Calculate equity and drawdown
        if position is not None:
            position_value = position['shares'] * current_price
            current_equity = capital - (position['shares'] * position['entry_price']) + position_value
        else:
            current_equity = capital
        
        equity_values.append(current_equity)
        
        # Update peak and drawdown
        if current_equity > peak_equity:
            peak_equity = current_equity
        drawdown = (peak_equity - current_equity) / peak_equity
        if drawdown > max_drawdown:
            max_drawdown = drawdown
    
    # Close remaining position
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
    
    return trades_df, equity_curve, max_drawdown


# ==================== PERFORMANCE METRICS FUNCTION ====================
def calculate_performance_metrics(trades_df, initial_capital, final_capital, max_drawdown):
    """
    Calculate key performance metrics.
    
    Parameters:
    -----------
    trades_df : pd.DataFrame
        DataFrame with all trades
    initial_capital : float
        Starting capital
    final_capital : float
        Ending capital
    max_drawdown : float
        Maximum drawdown
    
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
            'max_drawdown': 0,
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
        'max_drawdown': max_drawdown,
        'gross_profit': gross_profit,
        'gross_loss': gross_loss
    }
    
    return metrics


# ==================== STRATEGY TESTING FUNCTION ====================
def test_strategy(data, strategy_type, strategy_name, sl_tp_combinations):
    """
    Test a strategy with multiple SL/TP combinations.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Original OHLCV data
    strategy_type : str
        Type of strategy
    strategy_name : str
        Name of the strategy
    sl_tp_combinations : list
        List of (stop_loss, take_profit) tuples
    
    Returns:
    --------
    list
        List of result dictionaries
    """
    print(f"\nTesting {strategy_name} strategy...")
    results = []
    
    data_copy = data.copy()
    data_copy = calculate_indicators(data_copy, strategy_type)
    data_copy = generate_signals(data_copy, strategy_type)
    
    for sl, tp in sl_tp_combinations:
        trades_df, equity_curve, max_dd = run_backtest(data_copy, INITIAL_CAPITAL, sl, tp)
        final_capital = equity_curve.iloc[-1]
        metrics = calculate_performance_metrics(trades_df, INITIAL_CAPITAL, final_capital, max_dd)
        
        result = {
            'strategy': strategy_name,
            'strategy_type': strategy_type,
            'stop_loss': sl,
            'take_profit': tp,
            **metrics
        }
        results.append(result)
        
        print(f"    SL/TP {sl:.1%}/{tp:.1%}: {metrics['total_trades']} trades, "
              f"Win Rate: {metrics['win_rate']:.1%}, Return: {metrics['net_return']:.1%}, "
              f"PF: {metrics['profit_factor']:.2f}, Max DD: {metrics['max_drawdown']:.1%}")
    
    return results


# ==================== COMPARATIVE REPORT ====================
def generate_comparative_report(all_results):
    """
    Generate comparative report with qualification highlighting.
    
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
    
    # Filter for results meeting targets
    qualified = results_df[
        (results_df['win_rate'] >= TARGET_WIN_RATE) & 
        (results_df['profit_factor'] >= TARGET_PROFIT_FACTOR)
    ].sort_values('win_rate', ascending=False)
    
    print("\n" + "="*70)
    print(f"QUALIFIED STRATEGIES (Win Rate ≥ {TARGET_WIN_RATE:.0%}, PF ≥ {TARGET_PROFIT_FACTOR})")
    print("="*70)
    
    if not qualified.empty:
        print(qualified[['strategy', 'stop_loss', 'take_profit', 'total_trades', 
                        'win_rate', 'net_return', 'profit_factor', 'max_drawdown']].to_string(index=False))
        
        best = qualified.iloc[0]
        print(f"\n🏆 BEST STRATEGY: {best['strategy']}")
        print(f"   Parameters: SL/TP {best['stop_loss']:.1%}/{best['take_profit']:.1%}")
        print(f"   Performance: {best['total_trades']} trades, "
              f"{best['win_rate']:.1%} win rate, {best['net_return']:.1%} return, "
              f"PF: {best['profit_factor']:.2f}, Max DD: {best['max_drawdown']:.1%}")
    else:
        print("No strategies met qualification criteria.")
        print("\nTop 3 strategies by win rate:")
        top3 = results_df.nlargest(3, 'win_rate')
        print(top3[['strategy', 'stop_loss', 'take_profit', 'total_trades', 
                   'win_rate', 'net_return', 'profit_factor', 'max_drawdown']].to_string(index=False))
    
    return results_df


# ==================== VISUALIZATION FUNCTION ====================
def plot_comparison(results_df, ticker):
    """
    Create enhanced comparison visualization.
    
    Parameters:
    -----------
    results_df : pd.DataFrame
        Results from all strategy tests
    ticker : str
        Ticker symbol
    """
    print("\nCreating enhanced comparison visualization...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    strategies = results_df['strategy'].unique()
    colors = plt.cm.Set3(np.linspace(0, 1, len(strategies)))
    
    # Plot 1: Win Rate by Strategy
    x_positions = np.arange(len(results_df))
    width = 0.8 / len(strategies)
    
    for i, strategy in enumerate(strategies):
        strategy_data = results_df[results_df['strategy'] == strategy]
        axes[0, 0].bar(x_positions[i::len(strategies)] + width * i, 
                       strategy_data['win_rate'], width, label=strategy, alpha=0.8, color=colors[i])
    
    axes[0, 0].set_title('Win Rate by Strategy and SL/TP', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('Win Rate')
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].set_xticks(x_positions + width * (len(strategies) - 1) / 2)
    axes[0, 0].set_xticklabels([f"{sl:.0%}/{tp:.0%}" for sl, tp in 
                               zip(results_df['stop_loss'], results_df['take_profit'])], rotation=45)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axhline(y=TARGET_WIN_RATE, color='red', linestyle='--', alpha=0.7, 
                       label=f'Target ({TARGET_WIN_RATE:.0%})')
    
    # Plot 2: Net Return by Strategy
    for i, strategy in enumerate(strategies):
        strategy_data = results_df[results_df['strategy'] == strategy]
        axes[0, 1].bar(x_positions[i::len(strategies)] + width * i, 
                       strategy_data['net_return'], width, label=strategy, alpha=0.8, color=colors[i])
    
    axes[0, 1].set_title('Net Return by Strategy and SL/TP', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('Net Return')
    axes[0, 1].set_xticks(x_positions + width * (len(strategies) - 1) / 2)
    axes[0, 1].set_xticklabels([f"{sl:.0%}/{tp:.0%}" for sl, tp in 
                               zip(results_df['stop_loss'], results_df['take_profit'])], rotation=45)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].axhline(y=0, color='black', linestyle='-', alpha=0.5)
    
    # Plot 3: Total Trades by Strategy
    for i, strategy in enumerate(strategies):
        strategy_data = results_df[results_df['strategy'] == strategy]
        axes[1, 0].bar(x_positions[i::len(strategies)] + width * i, 
                       strategy_data['total_trades'], width, label=strategy, alpha=0.8, color=colors[i])
    
    axes[1, 0].set_title('Total Trades by Strategy and SL/TP', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('Number of Trades')
    axes[1, 0].set_xticks(x_positions + width * (len(strategies) - 1) / 2)
    axes[1, 0].set_xticklabels([f"{sl:.0%}/{tp:.0%}" for sl, tp in 
                               zip(results_df['stop_loss'], results_df['take_profit'])], rotation=45)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Profit Factor by Strategy
    for i, strategy in enumerate(strategies):
        strategy_data = results_df[results_df['strategy'] == strategy]
        # Handle infinite values for visualization
        pf_values = strategy_data['profit_factor'].replace([np.inf, -np.inf], 10)
        axes[1, 1].bar(x_positions[i::len(strategies)] + width * i, 
                       pf_values, width, label=strategy, alpha=0.8, color=colors[i])
    
    axes[1, 1].set_title('Profit Factor by Strategy and SL/TP', fontsize=12, fontweight='bold')
    axes[1, 1].set_ylabel('Profit Factor')
    axes[1, 1].set_xticks(x_positions + width * (len(strategies) - 1) / 2)
    axes[1, 1].set_xticklabels([f"{sl:.0%}/{tp:.0%}" for sl, tp in 
                               zip(results_df['stop_loss'], results_df['take_profit'])], rotation=45)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].axhline(y=TARGET_PROFIT_FACTOR, color='red', linestyle='--', alpha=0.7, 
                       label=f'Target ({TARGET_PROFIT_FACTOR})')
    
    plt.suptitle(f'{ticker} Strategy Comparison - Phase 4', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    plot_filename = f"{ticker}_phase4_comparison.png"
    plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
    print(f"Comparison visualization saved as: {plot_filename}")
    plt.close()


# ==================== MAIN EXECUTION ====================
def main():
    """
    Main function to execute Phase 4 of the trading bot.
    """
    print("="*70)
    print("PHASE 4: RULE-BASED TRADING BOT - STRATEGY EXPANSION")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  Ticker: {TICKER}")
    print(f"  Timeframe: {TIMEFRAME}")
    print(f"  Date Range: {START_DATE} to {END_DATE}")
    print(f"  Initial Capital: ${INITIAL_CAPITAL:,.2f}")
    print(f"  Risk Per Trade: {RISK_PER_TRADE_PCT:.2%}")
    print(f"  Strategy Type: {STRATEGY_TYPE}")
    print(f"  Strategy Mode: {STRATEGY_MODE}")
    print(f"\nTargets:")
    print(f"  Win Rate: {TARGET_WIN_RATE:.0%}")
    print(f"  Profit Factor: {TARGET_PROFIT_FACTOR}")
    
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
        strategies.append(("FAST", "Fast Trend (SMA 20/50)"))
    if STRATEGY_TYPE in ["MEDIUM", "ALL"]:
        strategies.append(("MEDIUM", "Medium Trend (SMA 50/100)"))
    if STRATEGY_TYPE in ["ORIGINAL", "ALL"]:
        strategies.append(("ORIGINAL", "Original (SMA 50/200)"))
    if STRATEGY_TYPE in ["MEAN_REVERSION", "ALL"]:
        strategies.append(("MEAN_REVERSION", "Mean Reversion (BB + RSI)"))
    if STRATEGY_TYPE in ["MOMENTUM", "ALL"]:
        strategies.append(("MOMENTUM", "Momentum Breakout"))
    
    print(f"Strategies to test: {[s[1] for s in strategies]}")
    
    # Step 3: Test strategies
    print("\n" + "-"*70)
    print("STEP 3: Testing Strategies with Parameter Combinations")
    print("-"*70)
    
    all_results = []
    for strategy_type, strategy_name in strategies:
        if ENABLE_PARAMETER_TESTING:
            results = test_strategy(data, strategy_type, strategy_name, SL_TP_COMBINATIONS)
            all_results.extend(results)
        else:
            results = test_strategy(data, strategy_type, strategy_name, [(0.02, 0.04)])
            all_results.extend(results)
    
    # Step 4: Generate comparative report
    print("\n" + "-"*70)
    print("STEP 4: Generating Comparative Report")
    print("-"*70)
    results_df = generate_comparative_report(all_results)
    
    # Step 5: Create visualization
    print("\n" + "-"*70)
    print("STEP 5: Creating Enhanced Comparison Visualization")
    print("-"*70)
    plot_comparison(results_df, TICKER)
    
    # Step 6: Save results
    print("\n" + "-"*70)
    print("STEP 6: Saving Results")
    print("-"*70)
    
    results_filename = f"{TICKER}_phase4_results.csv"
    results_df.to_csv(results_filename, index=False)
    print(f"Phase 4 results saved as: {results_filename}")
    
    print("\n" + "="*70)
    print("PHASE 4 COMPLETED SUCCESSFULLY")
    print("="*70)
    print("\nSummary:")
    print(f"  - Tested {len(strategies)} strategy types")
    print(f"  - Tested {len(SL_TP_COMBINATIONS)} SL/TP combinations per strategy")
    print(f"  - Total configurations tested: {len(all_results)}")
    print("\nRecommendations:")
    print("  - Review qualified strategies meeting targets")
    print("  - Mean Reversion and Momentum may offer higher trade frequency")
    print("  - Adjust filter parameters to balance quality vs quantity")


if __name__ == "__main__":
    main()
