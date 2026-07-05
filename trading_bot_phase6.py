"""
Phase 6: Rule-Based Trading Bot - Real-Time Execution, Scheduler & Live Readiness

This script builds on Phase 5 with real-time execution capabilities:
- Mode selector: BACKTEST, PAPER, OBSERVE, LIVE
- Automatic scheduler for 1h/4h/1d timeframes
- Alpha Vantage API option for reliable intraday data
- Enhanced COMBINED mode with stricter filtering
- Console alert system with formatted output
- Real-time performance tracking
- Session filters for low-volume hours
- Pure Python implementation (no vectorbt, numba, or llvmlite)
"""

import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import ta
import logging
import json
import os
import time
import schedule
from pathlib import Path
import requests


# ==================== CONFIGURATION SECTION ====================
# This section contains all configurable parameters for the trading bot

# Trading Mode
TRADING_MODE = "OBSERVE"  # Options: "BACKTEST", "PAPER", "OBSERVE", "LIVE"
# BACKTEST: Historical testing only
# PAPER: Real-time data with simulated capital (no real money)
# OBSERVE: Monitor signals without trading (no capital tracking)
# LIVE: Real trading with manual confirmation (requires broker API)

# Asset Configuration
TICKER = "AAPL"  # Options: "AAPL", "MSFT", "BTC-USD", "GOOGL", etc.
TIMEFRAME = "1d"  # Timeframe: "1h" (1-hour), "4h" (4-hour), "1d" (daily)

# Data Source Configuration
DATA_SOURCE = "yfinance"  # Options: "yfinance", "alpha_vantage"
ALPHA_VANTAGE_API_KEY = ""  # Get free key from https://www.alphavantage.co/support/#api-key
# Note: Yahoo Finance 1h data limited to ~60 days. Use Alpha Vantage for longer intraday history.

# Trading Capital Configuration
INITIAL_CAPITAL = 10000  # Starting capital in USD
RISK_PER_TRADE_PCT = 0.02  # 2% risk per trade

# Strategy Mode
STRATEGY_MODE = "COMBINED"  # Options: "MOMENTUM", "SMC", "COMBINED"
# MOMENTUM: Proven Momentum Breakout strategy
# SMC: Smart Money Concept strategy only
# COMBINED: Signal only when both Momentum AND SMC agree (highest win rate)

# Momentum Breakout Strategy Parameters
RESISTANCE_PERIOD = 20  # Lookback period for resistance (daily)
VOLUME_SURGE_MULT = 1.5  # Volume must be X times average for breakout
RSI_PERIOD = 14  # RSI period
RSI_ENTRY_MIN = 50  # Minimum RSI for momentum entry
RSI_ENTRY_MAX = 75  # Maximum RSI for momentum entry
RSI_EXIT = 75  # RSI level to exit momentum trade

# Smart Money Concept (SMC) Parameters
MSS_LOOKBACK = 20  # Market Structure Shift lookback period
ORDER_BLOCK_LOOKBACK = 10  # Order Block detection lookback
LIQUIDITY_SWEEP_LOOKBACK = 10  # Liquidity Sweep detection lookback
FVG_THRESHOLD = 0.001  # Fair Value Gap threshold (0.1% of price)

# Risk Management
STOP_LOSS_PCT = 0.02  # 2% stop loss
TAKE_PROFIT_PCT = 0.04  # 4% take profit (1:2 risk-reward)

# Safety Controls
DAILY_LOSS_LIMIT_PCT = 0.05  # Stop trading if daily loss exceeds 5%
WEEKLY_LOSS_LIMIT_PCT = 0.10  # Stop trading if weekly loss exceeds 10%
MAX_POSITIONS = 1  # Maximum number of open positions

# Filter Configuration
USE_VOLUME_FILTER = True
VOLUME_MA_PERIOD = 20
VOLUME_THRESHOLD_MULT = 0.8

USE_VOLATILITY_FILTER = True
ATR_PERIOD = 14
ATR_THRESHOLD_LOW = 0.01
ATR_THRESHOLD_HIGH = 0.05

# Session Filter (for intraday timeframes)
USE_SESSION_FILTER = False  # Enable session filtering for 1h/4h
TRADING_HOURS_START = 9  # 9 AM (market open)
TRADING_HOURS_END = 16  # 4 PM (market close)

# Scheduler Configuration
ENABLE_SCHEDULER = False  # Set to True to enable automatic scheduled execution
SCHEDULER_INTERVAL_MINUTES = 60  # Run every X minutes (match timeframe: 60 for 1h, 240 for 4h, 1440 for 1d)

# Logging Configuration
LOG_FILE = "trading_bot_log.txt"
PORTFOLIO_FILE = "portfolio_status.json"
TRADES_FILE = "paper_trades.csv"
SIGNALS_FILE = "signals_log.csv"

# TradingView Integration
GENERATE_TV_ALERTS = True  # Generate TradingView alert templates
TV_ALERT_FILE = "tradingview_alerts.txt"


# ==================== LOGGING SETUP ====================
def setup_logging():
    """
    Set up logging system to file and console.
    """
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    log_file = log_dir / LOG_FILE
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)


logger = setup_logging()


# ==================== DATA LOADING FUNCTIONS ====================
def load_historical_data(ticker, start_date, end_date, timeframe="1d"):
    """
    Load historical market data from Yahoo Finance.
    """
    logger.info(f"Loading data for {ticker} from {start_date} to {end_date}...")
    
    try:
        data = yf.download(ticker, period="2y", interval=timeframe, progress=False)
        
        if data is None or data.empty:
            raise ValueError(f"No data found for ticker {ticker}")
        
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        
        data.columns = data.columns.str.capitalize()
        data.dropna(inplace=True)
        
        logger.info(f"Successfully loaded {len(data)} rows of data")
        return data
    
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        logger.info(f"Trying alternative data source...")
        
        try:
            data = yf.Ticker(ticker).history(period="2y", interval=timeframe)
            
            if data is None or data.empty:
                raise ValueError(f"No data found for ticker {ticker}")
            
            data.columns = data.columns.str.capitalize()
            data.dropna(inplace=True)
            
            logger.info(f"Successfully loaded {len(data)} rows of data using alternative method")
            return data
            
        except Exception as e2:
            logger.error(f"Alternative method also failed: {e2}")
            return None


def get_alpha_vantage_data(ticker, timeframe="1d"):
    """
    Fetch data from Alpha Vantage API for more reliable intraday data.
    Requires ALPHA_VANTAGE_API_KEY to be set.
    """
    if not ALPHA_VANTAGE_API_KEY:
        logger.warning("Alpha Vantage API key not set. Falling back to Yahoo Finance.")
        return None
    
    logger.info(f"Fetching data from Alpha Vantage for {ticker}...")
    
    try:
        base_url = "https://www.alphavantage.co/query"
        
        # Map timeframe to Alpha Vantage function
        if timeframe == "1d":
            function = "TIME_SERIES_DAILY"
        elif timeframe == "1h":
            function = "TIME_SERIES_INTRADAY"
            interval = "60min"
        elif timeframe == "4h":
            function = "TIME_SERIES_INTRADAY"
            interval = "60min"  # Alpha Vantage doesn't have 4h, we'll resample
        else:
            function = "TIME_SERIES_DAILY"
        
        params = {
            "function": function,
            "symbol": ticker,
            "apikey": ALPHA_VANTAGE_API_KEY,
            "outputsize": "full"
        }
        
        if timeframe in ["1h", "4h"]:
            params["interval"] = interval
        
        response = requests.get(base_url, params=params)
        data = response.json()
        
        if "Error Message" in data:
            logger.error(f"Alpha Vantage error: {data['Error Message']}")
            return None
        
        # Parse Alpha Vantage response
        if timeframe == "1d":
            time_series = data.get("Time Series (Daily)", {})
        else:
            time_series = data.get(f"Time Series ({interval})", {})
        
        if not time_series:
            logger.error("No data in Alpha Vantage response")
            return None
        
        # Convert to DataFrame
        df = pd.DataFrame.from_dict(time_series, orient='index')
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        
        # Rename columns to match our format
        df.columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        df = df.astype(float)
        
        # Resample for 4h if needed
        if timeframe == "4h":
            df = df.resample('4h').agg({
                'Open': 'first',
                'High': 'max',
                'Low': 'min',
                'Close': 'last',
                'Volume': 'sum'
            }).dropna()
        
        logger.info(f"Successfully loaded {len(df)} rows from Alpha Vantage")
        return df
        
    except Exception as e:
        logger.error(f"Error fetching Alpha Vantage data: {e}")
        return None


def get_latest_data(ticker, timeframe="1d", period="1mo"):
    """
    Get the latest market data for real-time monitoring.
    """
    logger.info(f"Fetching latest data for {ticker}...")
    
    # Try Alpha Vantage first if configured
    if DATA_SOURCE == "alpha_vantage" and ALPHA_VANTAGE_API_KEY:
        data = get_alpha_vantage_data(ticker, timeframe)
        if data is not None:
            return data
    
    # Fallback to Yahoo Finance
    try:
        if timeframe in ["1h", "4h"]:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=30)
            data = yf.download(ticker, start=start_date, end=end_date, interval=timeframe, progress=False)
        else:
            data = yf.download(ticker, period=period, interval=timeframe, progress=False)
        
        if data is None or data.empty:
            raise ValueError(f"No data found for ticker {ticker}")
        
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        
        data.columns = data.columns.str.capitalize()
        data.dropna(inplace=True)
        
        logger.info(f"Successfully fetched {len(data)} rows of latest data")
        return data
    
    except Exception as e:
        logger.error(f"Error fetching latest data: {e}")
        return None


# ==================== INDICATOR CALCULATION ====================
def calculate_indicators(data):
    """
    Calculate technical indicators based on strategy mode.
    """
    # Common indicators
    data['Volume_MA'] = ta.trend.sma_indicator(data['Volume'], window=VOLUME_MA_PERIOD)
    data['ATR'] = ta.volatility.average_true_range(data['High'], data['Low'], data['Close'], window=ATR_PERIOD)
    data['ATR_Pct'] = data['ATR'] / data['Close']
    data['RSI'] = ta.momentum.rsi(data['Close'], window=RSI_PERIOD)
    
    # Momentum Breakout indicators (always calculate)
    data['Resistance'] = data['Close'].rolling(window=RESISTANCE_PERIOD).max()
    data['Support'] = data['Close'].rolling(window=RESISTANCE_PERIOD).min()
    
    # SMC indicators (calculate if SMC or COMBINED mode)
    if STRATEGY_MODE in ["SMC", "COMBINED"]:
        data = detect_market_structure_shift(data)
        data = detect_order_blocks(data)
        data = detect_liquidity_sweeps(data)
        data = detect_fair_value_gaps(data)
    
    data.dropna(inplace=True)
    return data


# ==================== SMC CALCULATION FUNCTIONS ====================
def detect_market_structure_shift(data):
    """
    Detect Market Structure Shift (MSS) - Higher highs/higher lows = bullish, 
    Lower highs/lower lows = bearish.
    """
    data['Swing_High'] = data['High'] == data['High'].rolling(window=5, center=True).max()
    data['Swing_Low'] = data['Low'] == data['Low'].rolling(window=5, center=True).min()
    
    swing_highs = data[data['Swing_High']]['High']
    swing_lows = data[data['Swing_Low']]['Low']
    
    data['Structure'] = 'Neutral'
    
    for i in range(MSS_LOOKBACK, len(data)):
        recent_highs = swing_highs.iloc[i-MSS_LOOKBACK:i]
        recent_lows = swing_lows.iloc[i-MSS_LOOKBACK:i]
        
        if len(recent_highs) >= 2 and len(recent_lows) >= 2:
            if (recent_highs.iloc[-1] > recent_highs.iloc[-2] and 
                recent_lows.iloc[-1] > recent_lows.iloc[-2]):
                data.iloc[i, data.columns.get_loc('Structure')] = 'Bullish'
            
            elif (recent_highs.iloc[-1] < recent_highs.iloc[-2] and 
                  recent_lows.iloc[-1] < recent_lows.iloc[-2]):
                data.iloc[i, data.columns.get_loc('Structure')] = 'Bearish'
    
    return data


def detect_order_blocks(data):
    """
    Detect Order Blocks - recent consolidation zones where large positions were opened.
    """
    data['Order_Block_High'] = np.nan
    data['Order_Block_Low'] = np.nan
    
    for i in range(ORDER_BLOCK_LOOKBACK, len(data)):
        recent_candles = data.iloc[i-ORDER_BLOCK_LOOKBACK:i]
        
        strong_down = recent_candles[
            (recent_candles['Close'] < recent_candles['Open']) &
            (recent_candles['Close'] < recent_candles['Open'].shift(1))
        ]
        
        if not strong_down.empty:
            last_strong_down = strong_down.iloc[-1]
            data.iloc[i, data.columns.get_loc('Order_Block_High')] = last_strong_down['High']
            data.iloc[i, data.columns.get_loc('Order_Block_Low')] = last_strong_down['Low']
    
    return data


def detect_liquidity_sweeps(data):
    """
    Detect Liquidity Sweeps - price swept recent swing high/low before reversing.
    """
    data['Liquidity_Sweep_High'] = False
    data['Liquidity_Sweep_Low'] = False
    
    for i in range(LIQUIDITY_SWEEP_LOOKBACK, len(data)):
        recent_highs = data[data['Swing_High']].iloc[-LIQUIDITY_SWEEP_LOOKBACK:]
        recent_lows = data[data['Swing_Low']].iloc[-LIQUIDITY_SWEEP_LOOKBACK:]
        
        if not recent_highs.empty:
            last_swing_high = recent_highs['High'].iloc[-1]
            if data.iloc[i]['High'] > last_swing_high and data.iloc[i]['Close'] < data.iloc[i]['Open']:
                data.iloc[i, data.columns.get_loc('Liquidity_Sweep_High')] = True
        
        if not recent_lows.empty:
            last_swing_low = recent_lows['Low'].iloc[-1]
            if data.iloc[i]['Low'] < last_swing_low and data.iloc[i]['Close'] > data.iloc[i]['Open']:
                data.iloc[i, data.columns.get_loc('Liquidity_Sweep_Low')] = True
    
    return data


def detect_fair_value_gaps(data):
    """
    Detect Fair Value Gaps (FVG) - imbalances between 3 consecutive candles.
    """
    data['FVG_High'] = np.nan
    data['FVG_Low'] = np.nan
    data['FVG_Type'] = None
    
    for i in range(2, len(data)):
        candle1 = data.iloc[i-2]
        candle2 = data.iloc[i-1]
        candle3 = data.iloc[i]
        
        if candle2['Low'] > candle1['High']:
            fvg_high = candle2['Low']
            fvg_low = candle1['High']
            fvg_size = (fvg_high - fvg_low) / candle3['Close']
            
            if fvg_size > FVG_THRESHOLD:
                data.iloc[i, data.columns.get_loc('FVG_High')] = fvg_high
                data.iloc[i, data.columns.get_loc('FVG_Low')] = fvg_low
                data.iloc[i, data.columns.get_loc('FVG_Type')] = 'Bullish'
        
        elif candle2['High'] < candle1['Low']:
            fvg_high = candle1['Low']
            fvg_low = candle2['High']
            fvg_size = (fvg_high - fvg_low) / candle3['Close']
            
            if fvg_size > FVG_THRESHOLD:
                data.iloc[i, data.columns.get_loc('FVG_High')] = fvg_high
                data.iloc[i, data.columns.get_loc('FVG_Low')] = fvg_low
                data.iloc[i, data.columns.get_loc('FVG_Type')] = 'Bearish'
    
    return data


def generate_smc_signals(data):
    """
    Generate signals based on Smart Money Concept rules.
    """
    data['SMC_Signal'] = 0
    
    bullish_condition = (
        (data['Structure'] == 'Bullish') &
        (data['Liquidity_Sweep_Low']) &
        (~pd.isna(data['Order_Block_Low'])) &
        ((data['FVG_Type'] != 'Bearish') | (pd.isna(data['FVG_Type'])))
    )
    data.loc[bullish_condition, 'SMC_Signal'] = 1
    
    bearish_condition = (
        (data['Structure'] == 'Bearish') &
        (data['Liquidity_Sweep_High']) &
        (~pd.isna(data['Order_Block_High'])) &
        ((data['FVG_Type'] != 'Bullish') | (pd.isna(data['FVG_Type'])))
    )
    data.loc[bearish_condition, 'SMC_Signal'] = -1
    
    smc_buy_signals = (data['SMC_Signal'] == 1).sum()
    smc_sell_signals = (data['SMC_Signal'] == -1).sum()
    
    logger.info(f"SMC: Generated {smc_buy_signals} buy signals and {smc_sell_signals} sell signals")
    
    return data


# ==================== FILTER FUNCTIONS ====================
def apply_volume_filter(data):
    """Apply volume threshold filter."""
    if not USE_VOLUME_FILTER:
        return pd.Series([True] * len(data), index=data.index)
    volume_pass = data['Volume'] > (data['Volume_MA'] * VOLUME_THRESHOLD_MULT)
    return volume_pass


def apply_volatility_filter(data):
    """Apply ATR volatility filter."""
    if not USE_VOLATILITY_FILTER:
        return pd.Series([True] * len(data), index=data.index)
    volatility_pass = (data['ATR_Pct'] >= ATR_THRESHOLD_LOW) & (data['ATR_Pct'] <= ATR_THRESHOLD_HIGH)
    return volatility_pass


def apply_session_filter(data):
    """Apply session filter for intraday timeframes."""
    if not USE_SESSION_FILTER or TIMEFRAME == "1d":
        return pd.Series([True] * len(data), index=data.index)
    
    # Filter for trading hours (9 AM - 4 PM)
    data['Hour'] = data.index.hour
    session_pass = (data['Hour'] >= TRADING_HOURS_START) & (data['Hour'] < TRADING_HOURS_END)
    
    return session_pass


# ==================== SIGNAL GENERATION ====================
def generate_momentum_signals(data):
    """
    Generate signals for Momentum Breakout strategy.
    """
    data['Breakout_Up'] = (data['Close'] > data['Resistance'].shift(1)) & (data['Close'].shift(1) <= data['Resistance'].shift(2))
    data['Breakout_Down'] = (data['Close'] < data['Support'].shift(1)) & (data['Close'].shift(1) >= data['Support'].shift(2))
    
    data['Volume_Surge'] = data['Volume'] > (data['Volume_MA'] * VOLUME_SURGE_MULT)
    
    volume_pass = apply_volume_filter(data)
    volatility_pass = apply_volatility_filter(data)
    session_pass = apply_session_filter(data)
    
    data['Momentum_Signal'] = 0
    
    buy_condition = (
        data['Breakout_Up'] & 
        data['Volume_Surge'] & 
        (data['RSI'] >= RSI_ENTRY_MIN) & 
        (data['RSI'] <= RSI_ENTRY_MAX) & 
        volume_pass & 
        volatility_pass & 
        session_pass
    )
    data.loc[buy_condition, 'Momentum_Signal'] = 1
    
    sell_condition = data['Breakout_Down'] | (data['RSI'] > RSI_EXIT)
    data.loc[sell_condition, 'Momentum_Signal'] = -1
    
    momentum_buy_signals = (data['Momentum_Signal'] == 1).sum()
    momentum_sell_signals = (data['Momentum_Signal'] == -1).sum()
    
    logger.info(f"Momentum: Generated {momentum_buy_signals} buy signals and {momentum_sell_signals} sell signals")
    
    return data


def generate_combined_signals(data):
    """
    Generate combined signals with enhanced filtering.
    """
    data = generate_momentum_signals(data)
    
    if STRATEGY_MODE in ["SMC", "COMBINED"]:
        data = generate_smc_signals(data)
    
    data['Signal'] = 0
    
    if STRATEGY_MODE == "MOMENTUM":
        data['Signal'] = data['Momentum_Signal']
    
    elif STRATEGY_MODE == "SMC":
        data['Signal'] = data['SMC_Signal']
    
    elif STRATEGY_MODE == "COMBINED":
        # Enhanced COMBINED mode: require both signals AND no opposing liquidity sweep
        momentum_buy = data['Momentum_Signal'] == 1
        smc_buy = data['SMC_Signal'] == 1
        no_opposing_sweep = ~data['Liquidity_Sweep_High']  # No bullish sweep against long
        
        momentum_sell = data['Momentum_Signal'] == -1
        smc_sell = data['SMC_Signal'] == -1
        no_opposing_sweep_sell = ~data['Liquidity_Sweep_Low']  # No bearish sweep against short
        
        data.loc[momentum_buy & smc_buy & no_opposing_sweep, 'Signal'] = 1
        data.loc[momentum_sell & smc_sell & no_opposing_sweep_sell, 'Signal'] = -1
    
    buy_signals = (data['Signal'] == 1).sum()
    sell_signals = (data['Signal'] == -1).sum()
    
    logger.info(f"{STRATEGY_MODE}: Generated {buy_signals} buy signals and {sell_signals} sell signals")
    
    return data


# ==================== CONSOLE ALERT SYSTEM ====================
def print_alert(signal_type, details):
    """
    Print formatted alert to console.
    """
    print("\n" + "="*70)
    print(f"🚨 {signal_type} SIGNAL DETECTED 🚨")
    print("="*70)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Ticker: {TICKER}")
    print(f"Timeframe: {TIMEFRAME}")
    print(f"Strategy: {STRATEGY_MODE}")
    print("\nSignal Details:")
    for key, value in details.items():
        print(f"  {key}: {value}")
    print("="*70)


def log_signal(signal_type, details):
    """
    Log signal to CSV file for tracking.
    """
    signal_data = {
        'timestamp': datetime.now().isoformat(),
        'signal_type': signal_type,
        'ticker': TICKER,
        'timeframe': TIMEFRAME,
        'strategy': STRATEGY_MODE,
        **details
    }
    
    signals_df = pd.DataFrame([signal_data])
    
    # Append to existing file or create new
    try:
        existing_df = pd.read_csv(SIGNALS_FILE)
        updated_df = pd.concat([existing_df, signals_df], ignore_index=True)
    except FileNotFoundError:
        updated_df = signals_df
    
    updated_df.to_csv(SIGNALS_FILE, index=False)
    logger.info(f"Signal logged to {SIGNALS_FILE}")


# ==================== PORTFOLIO MANAGEMENT ====================
class Portfolio:
    """
    Manage portfolio state, positions, and risk controls.
    """
    def __init__(self, initial_capital):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.positions = []
        self.trades = []
        self.daily_pnl = 0
        self.weekly_pnl = 0
        self.last_update = datetime.now()
    
    def can_open_position(self):
        """Check if we can open a new position."""
        if len(self.positions) >= MAX_POSITIONS:
            logger.warning("Maximum positions reached")
            return False
        
        daily_loss_pct = abs(self.daily_pnl) / self.initial_capital if self.daily_pnl < 0 else 0
        if daily_loss_pct >= DAILY_LOSS_LIMIT_PCT:
            logger.warning(f"Daily loss limit reached: {daily_loss_pct:.2%}")
            return False
        
        weekly_loss_pct = abs(self.weekly_pnl) / self.initial_capital if self.weekly_pnl < 0 else 0
        if weekly_loss_pct >= WEEKLY_LOSS_LIMIT_PCT:
            logger.warning(f"Weekly loss limit reached: {weekly_loss_pct:.2%}")
            return False
        
        return True
    
    def open_position(self, entry_price, entry_date, shares):
        """Open a new position."""
        position = {
            'entry_price': entry_price,
            'entry_date': entry_date,
            'shares': shares,
            'stop_loss': entry_price * (1 - STOP_LOSS_PCT),
            'take_profit': entry_price * (1 + TAKE_PROFIT_PCT)
        }
        self.positions.append(position)
        logger.info(f"Opened position: {shares:.2f} shares at ${entry_price:.2f}")
    
    def close_position(self, position_index, exit_price, exit_date, exit_reason):
        """Close a position and record the trade."""
        position = self.positions.pop(position_index)
        
        entry_price = position['entry_price']
        shares = position['shares']
        pnl = (exit_price - entry_price) * shares
        pnl_pct = (exit_price - entry_price) / entry_price
        
        self.capital += pnl
        
        trade = {
            'entry_date': position['entry_date'],
            'exit_date': exit_date,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'shares': shares,
            'pnl': pnl,
            'pnl_pct': pnl_pct,
            'exit_reason': exit_reason
        }
        self.trades.append(trade)
        
        self.daily_pnl += pnl
        self.weekly_pnl += pnl
        
        logger.info(f"Closed position: {shares:.2f} shares at ${exit_price:.2f}, "
                   f"P&L: ${pnl:.2f} ({pnl_pct:.2%}), Reason: {exit_reason}")
        
        return trade
    
    def check_positions(self, current_price, current_date):
        """Check all open positions for stop-loss/take-profit."""
        positions_to_close = []
        
        for i, position in enumerate(self.positions):
            entry_price = position['entry_price']
            unrealized_pnl_pct = (current_price - entry_price) / entry_price
            
            if current_price <= position['stop_loss']:
                positions_to_close.append((i, current_price, 'stop_loss'))
                logger.warning(f"Stop-loss triggered at ${current_price:.2f}")
            
            elif current_price >= position['take_profit']:
                positions_to_close.append((i, current_price, 'take_profit'))
                logger.info(f"Take-profit triggered at ${current_price:.2f}")
        
        for index, exit_price, reason in reversed(positions_to_close):
            self.close_position(index, exit_price, current_date, reason)
    
    def get_equity(self, current_price):
        """Calculate current portfolio equity."""
        equity = self.capital
        
        for position in self.positions:
            position_value = position['shares'] * current_price
            equity += position_value - (position['shares'] * position['entry_price'])
        
        return equity
    
    def get_performance_summary(self):
        """Get performance summary."""
        if not self.trades:
            return {
                'total_trades': 0,
                'win_rate': 0,
                'total_pnl': 0,
                'avg_win': 0,
                'avg_loss': 0
            }
        
        winning_trades = [t for t in self.trades if t['pnl'] > 0]
        losing_trades = [t for t in self.trades if t['pnl'] <= 0]
        
        win_rate = len(winning_trades) / len(self.trades)
        total_pnl = sum(t['pnl'] for t in self.trades)
        avg_win = np.mean([t['pnl'] for t in winning_trades]) if winning_trades else 0
        avg_loss = np.mean([t['pnl'] for t in losing_trades]) if losing_trades else 0
        
        return {
            'total_trades': len(self.trades),
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'avg_win': avg_win,
            'avg_loss': avg_loss
        }
    
    def save_status(self, filename):
        """Save portfolio status to JSON file."""
        status = {
            'capital': self.capital,
            'initial_capital': self.initial_capital,
            'positions': self.positions,
            'num_trades': len(self.trades),
            'daily_pnl': self.daily_pnl,
            'weekly_pnl': self.weekly_pnl,
            'last_update': self.last_update.isoformat(),
            'performance': self.get_performance_summary()
        }
        
        with open(filename, 'w') as f:
            json.dump(status, f, indent=2, default=str)
        
        logger.info(f"Portfolio status saved to {filename}")


# ==================== TRADINGVIEW ALERT GENERATOR ====================
def generate_tradingview_alerts():
    """
    Generate TradingView alert templates.
    """
    alerts = f"""
================================================================================
TRADINGVIEW ALERT TEMPLATES - {TICKER} {STRATEGY_MODE} STRATEGY ({TIMEFRAME})
================================================================================

SETUP INSTRUCTIONS:
1. Open TradingView chart for {TICKER}
2. Set timeframe to {TIMEFRAME}
3. Add these indicators:
   - RSI (14)
   - Volume
   - Moving Average (Simple, {VOLUME_MA_PERIOD}) for volume
   - ATR (14) for volatility check

================================================================================
MOMENTUM BREAKOUT BUY SIGNAL ALERT CONDITION:
================================================================================

 Pine Script Condition:
 
 // Momentum Breakout Buy Signal
 close > ta.highest(close, {RESISTANCE_PERIOD})[1] and 
 close <= ta.highest(close, {RESISTANCE_PERIOD})[2] and 
 volume > ta.sma(volume, {VOLUME_MA_PERIOD}) * {VOLUME_SURGE_MULT} and 
 rsi(close, {RSI_PERIOD}) >= {RSI_ENTRY_MIN} and 
 rsi(close, {RSI_PERIOD}) <= {RSI_ENTRY_MAX}

================================================================================
MOMENTUM BREAKOUT SELL SIGNAL ALERT CONDITION:
================================================================================

 Pine Script Condition:
 
 // Momentum Breakout Sell Signal
 close < ta.lowest(close, {RESISTANCE_PERIOD})[1] and 
 close >= ta.lowest(close, {RESISTANCE_PERIOD})[2] or 
 rsi(close, {RSI_PERIOD}) > {RSI_EXIT}

================================================================================
SMART MONEY CONCEPT (SMC) ALERT CONDITIONS:
================================================================================

For SMC analysis, manually check these on your chart:

1. MARKET STRUCTURE:
   - Identify swing highs and lows (use fractals or zigzag)
   - Bullish: Higher highs + Higher lows
   - Bearish: Lower highs + Lower lows

2. ORDER BLOCKS:
   - Look for strong down candles before up moves (bullish OB)
   - Look for strong up candles before down moves (bearish OB)

3. LIQUIDITY SWEEPS:
   - Price breaks above recent swing high then reverses (bullish sweep)
   - Price breaks below recent swing low then reverses (bearish sweep)

4. FAIR VALUE GAPS (FVG):
   - Gap between candle 1 high and candle 3 low (bullish FVG)
   - Gap between candle 1 low and candle 3 high (bearish FVG)

================================================================================
COMBINED STRATEGY (HIGHEST WIN RATE):
================================================================================

For COMBINED mode, require BOTH Momentum AND SMC confirmation:
1. Momentum signal triggers
2. Manually verify SMC conditions align
3. No opposing liquidity sweep
4. Only enter if both agree on direction

================================================================================
RISK MANAGEMENT REMINDERS:
================================================================================

- Risk per trade: {RISK_PER_TRADE_PCT:.1%}
- Stop Loss: {STOP_LOSS_PCT:.1%}
- Take Profit: {TAKE_PROFIT_PCT:.1%}
- Risk-Reward Ratio: 1:{TAKE_PROFIT_PCT/STOP_LOSS_PCT:.0f}
- Daily Loss Limit: {DAILY_LOSS_LIMIT_PCT:.1%}
- Weekly Loss Limit: {WEEKLY_LOSS_LIMIT_PCT:.1%}

================================================================================
"""
    return alerts


def save_tradingview_alerts(alerts, filename):
    """Save TradingView alerts to file."""
    with open(filename, 'w') as f:
        f.write(alerts)
    logger.info(f"TradingView alerts saved to {filename}")


# ==================== MANUAL CONFIRMATION ====================
def request_confirmation(action, details):
    """
    Request manual confirmation for trading actions.
    """
    if TRADING_MODE == "BACKTEST":
        return True
    
    if TRADING_MODE == "OBSERVE":
        print("\n" + "="*70)
        print(f"OBSERVE MODE - {action} Signal Detected")
        print("="*70)
        print(f"Ticker: {TICKER}")
        print(f"Action: {action}")
        print("\nDetails:")
        for key, value in details.items():
            print(f"  {key}: {value}")
        print("="*70)
        return False  # Don't execute in OBSERVE mode
    
    if TRADING_MODE == "PAPER":
        print("\n" + "="*70)
        print(f"PAPER TRADING MODE - Auto-confirming (no real money)")
        print("="*70)
        return True
    
    if TRADING_MODE == "LIVE":
        print("\n" + "="*70)
        print(f"MANUAL CONFIRMATION REQUIRED - {action}")
        print("="*70)
        print(f"Ticker: {TICKER}")
        print(f"Action: {action}")
        print("\nDetails:")
        for key, value in details.items():
            print(f"  {key}: {value}")
        print("\n" + "="*70)
        response = input("\nDo you want to proceed? (yes/no): ").lower()
        return response == 'yes'
    
    return False


# ==================== MAIN TRADING LOOP ====================
def run_trading_cycle():
    """
    Main trading cycle - fetches data, generates signals, executes trades.
    """
    logger.info("="*70)
    logger.info(f"TRADING CYCLE - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("="*70)
    
    # Initialize portfolio if not in OBSERVE mode
    if TRADING_MODE in ["PAPER", "LIVE"]:
        portfolio = Portfolio(INITIAL_CAPITAL)
    else:
        portfolio = None
    
    # Get latest data
    data = get_latest_data(TICKER, TIMEFRAME, period="3mo")
    
    if data is None:
        logger.error("Failed to load data. Skipping cycle.")
        return
    
    # Calculate indicators
    data = calculate_indicators(data)
    
    # Generate signals
    data = generate_combined_signals(data)
    
    # Get latest candle
    latest = data.iloc[-1]
    current_price = latest['Close']
    current_date = data.index[-1]
    
    logger.info(f"Current price: ${current_price:.2f}")
    logger.info(f"Current RSI: {latest['RSI']:.2f}")
    logger.info(f"Current Volume: {latest['Volume']:,.0f}")
    
    # Check for new signals
    if latest['Signal'] == 1:
        # Buy signal
        details = {
            'Price': f"${current_price:.2f}",
            'RSI': f"{latest['RSI']:.2f}",
            'Volume': f"{latest['Volume']:,.0f}",
            'Volume_MA': f"{latest['Volume_MA']:,.0f}",
            'Volume_Surge': f"{latest['Volume'] / latest['Volume_MA']:.2f}x",
            'Structure': latest.get('Structure', 'N/A'),
            'Liquidity_Sweep_Low': latest.get('Liquidity_Sweep_Low', False)
        }
        
        print_alert("BUY", details)
        log_signal("BUY", details)
        
        if portfolio and portfolio.can_open_position():
            if request_confirmation("BUY", details):
                shares = portfolio.capital / current_price
                portfolio.open_position(current_price, current_date, shares)
    
    elif latest['Signal'] == -1:
        # Sell signal
        details = {
            'Price': f"${current_price:.2f}",
            'RSI': f"{latest['RSI']:.2f}",
            'Structure': latest.get('Structure', 'N/A'),
            'Liquidity_Sweep_High': latest.get('Liquidity_Sweep_High', False)
        }
        
        print_alert("SELL", details)
        log_signal("SELL", details)
        
        if portfolio and portfolio.positions:
            for i in range(len(portfolio.positions)):
                if request_confirmation("SELL", details):
                    portfolio.close_position(i, current_price, current_date, 'signal')
    
    # Check existing positions
    if portfolio:
        portfolio.check_positions(current_price, current_date)
        
        # Calculate and display status
        equity = portfolio.get_equity(current_price)
        net_return = (equity - portfolio.initial_capital) / portfolio.initial_capital
        performance = portfolio.get_performance_summary()
        
        logger.info("="*70)
        logger.info("PORTFOLIO STATUS")
        logger.info("="*70)
        logger.info(f"Capital: ${portfolio.capital:.2f}")
        logger.info(f"Equity: ${equity:.2f}")
        logger.info(f"Net Return: {net_return:.2%}")
        logger.info(f"Open Positions: {len(portfolio.positions)}")
        logger.info(f"Total Trades: {performance['total_trades']}")
        logger.info(f"Win Rate: {performance['win_rate']:.2%}")
        logger.info(f"Total P&L: ${performance['total_pnl']:.2f}")
        logger.info(f"Daily P&L: ${portfolio.daily_pnl:.2f}")
        logger.info(f"Weekly P&L: ${portfolio.weekly_pnl:.2f}")
        
        # Save status
        portfolio.save_status(PORTFOLIO_FILE)
        
        # Save trades to CSV
        if portfolio.trades:
            trades_df = pd.DataFrame(portfolio.trades)
            trades_df.to_csv(TRADES_FILE, index=False)
            logger.info(f"Trades saved to {TRADES_FILE}")
    
    logger.info("="*70)
    logger.info("TRADING CYCLE COMPLETE")
    logger.info("="*70)


# ==================== BACKTEST MODE ====================
def run_backtest_mode():
    """
    Run backtest mode using historical data.
    """
    logger.info("="*70)
    logger.info("STARTING BACKTEST MODE")
    logger.info("="*70)
    
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=730)).strftime("%Y-%m-%d")
    
    data = load_historical_data(TICKER, start_date, end_date, TIMEFRAME)
    
    if data is None:
        logger.error("Failed to load data. Exiting.")
        return
    
    data = calculate_indicators(data)
    data = generate_combined_signals(data)
    
    portfolio = Portfolio(INITIAL_CAPITAL)
    
    for date, row in data.iterrows():
        current_price = row['Close']
        
        portfolio.check_positions(current_price, date)
        
        if row['Signal'] == 1 and portfolio.can_open_position():
            shares = portfolio.capital / current_price
            portfolio.open_position(current_price, date, shares)
        
        elif row['Signal'] == -1 and portfolio.positions:
            for i in range(len(portfolio.positions)):
                portfolio.close_position(i, current_price, date, 'signal')
    
    if portfolio.positions:
        final_price = data.iloc[-1]['Close']
        final_date = data.index[-1]
        while portfolio.positions:
            portfolio.close_position(0, final_price, final_date, 'end_of_period')
    
    equity = portfolio.capital
    net_return = (equity - portfolio.initial_capital) / portfolio.initial_capital
    performance = portfolio.get_performance_summary()
    
    logger.info("="*70)
    logger.info("BACKTEST RESULTS")
    logger.info("="*70)
    logger.info(f"Initial Capital: ${portfolio.initial_capital:.2f}")
    logger.info(f"Final Capital: ${equity:.2f}")
    logger.info(f"Net Return: {net_return:.2%}")
    logger.info(f"Total Trades: {performance['total_trades']}")
    logger.info(f"Win Rate: {performance['win_rate']:.2%}")
    logger.info(f"Total P&L: ${performance['total_pnl']:.2f}")
    logger.info(f"Avg Win: ${performance['avg_win']:.2f}")
    logger.info(f"Avg Loss: ${performance['avg_loss']:.2f}")
    
    if portfolio.trades:
        trades_df = pd.DataFrame(portfolio.trades)
        trades_df.to_csv(f"{TICKER}_backtest_trades.csv", index=False)
        logger.info(f"Backtest trades saved to {TICKER}_backtest_trades.csv")


# ==================== SCHEDULER ====================
def run_scheduler():
    """
    Run the trading bot on a schedule.
    """
    logger.info("="*70)
    logger.info("STARTING SCHEDULER MODE")
    logger.info("="*70)
    logger.info(f"Running every {SCHEDULER_INTERVAL_MINUTES} minutes")
    logger.info(f"Timeframe: {TIMEFRAME}")
    logger.info(f"Strategy: {STRATEGY_MODE}")
    logger.info("Press Ctrl+C to stop the scheduler")
    logger.info("="*70)
    
    schedule.every(SCHEDULER_INTERVAL_MINUTES).minutes.do(run_trading_cycle)
    
    # Run immediately on start
    run_trading_cycle()
    
    try:
        while True:
            schedule.run_pending()
            time.sleep(60)  # Check every minute
    except KeyboardInterrupt:
        logger.info("Scheduler stopped by user")


# ==================== MAIN EXECUTION ====================
def main():
    """
    Main function to execute Phase 6 of the trading bot.
    """
    logger.info("="*70)
    logger.info("PHASE 6: RULE-BASED TRADING BOT - REAL-TIME EXECUTION")
    logger.info("="*70)
    logger.info(f"Trading Mode: {TRADING_MODE}")
    logger.info(f"Ticker: {TICKER}")
    logger.info(f"Timeframe: {TIMEFRAME}")
    logger.info(f"Strategy Mode: {STRATEGY_MODE}")
    logger.info(f"Data Source: {DATA_SOURCE}")
    logger.info(f"Initial Capital: ${INITIAL_CAPITAL:,.2f}")
    logger.info(f"Risk Per Trade: {RISK_PER_TRADE_PCT:.2%}")
    logger.info(f"Stop Loss: {STOP_LOSS_PCT:.1%}")
    logger.info(f"Take Profit: {TAKE_PROFIT_PCT:.1%}")
    
    # Generate TradingView alerts if enabled
    if GENERATE_TV_ALERTS:
        logger.info("Generating TradingView alert templates...")
        alerts = generate_tradingview_alerts()
        save_tradingview_alerts(alerts, TV_ALERT_FILE)
        print(alerts)
    
    # Execute based on mode
    if TRADING_MODE == "BACKTEST":
        run_backtest_mode()
    
    elif TRADING_MODE == "OBSERVE":
        logger.info("OBSERVE MODE - Monitoring signals without trading")
        run_trading_cycle()
    
    elif TRADING_MODE == "PAPER":
        logger.info("PAPER TRADING MODE - Simulated capital")
        if ENABLE_SCHEDULER:
            run_scheduler()
        else:
            run_trading_cycle()
    
    elif TRADING_MODE == "LIVE":
        logger.warning("LIVE MODE - Manual confirmation required for all trades")
        if ENABLE_SCHEDULER:
            run_scheduler()
        else:
            run_trading_cycle()
    
    else:
        logger.error(f"Unknown trading mode: {TRADING_MODE}")
    
    logger.info("="*70)
    logger.info("PHASE 6 EXECUTION COMPLETE")
    logger.info("="*70)
    logger.info("\nNext Steps:")
    logger.info("  - Review signals in signals_log.csv")
    logger.info("  - Check portfolio status in portfolio_status.json")
    logger.info("  - Set up scheduler for automated execution")
    logger.info("  - Configure Alpha Vantage API for reliable intraday data")
    logger.info("  - Only switch to LIVE mode after successful paper trading")


if __name__ == "__main__":
    main()
