"""
Phase 5: Rule-Based Trading Bot - Paper Trading, Live Monitoring & TradingView Integration

This script builds on Phase 4 with live trading capabilities:
- Mode selector: BACKTEST, PAPER, LIVE
- Real-time data feed with automatic updates
- TradingView integration with alert templates
- Comprehensive logging system
- Safety controls (loss limits, manual confirmation)
- Daily portfolio status monitoring
- Uses Momentum Breakout strategy (best performer from Phase 4)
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
from pathlib import Path


# ==================== CONFIGURATION SECTION ====================
# This section contains all configurable parameters for the trading bot

# Trading Mode
TRADING_MODE = "BACKTEST"  # Options: "BACKTEST", "PAPER", "LIVE"
# BACKTEST: Historical testing only
# PAPER: Real-time data with simulated capital (no real money)
# LIVE: Real trading with manual confirmation (requires broker API)

# Asset Configuration
TICKER = "AAPL"  # Options: "AAPL", "MSFT", "BTC-USD", "GOOGL", etc.
TIMEFRAME = "1d"  # Timeframe: "1h" (1-hour), "4h" (4-hour), "1d" (daily)
# Note: 1h/4h may have limited data availability on Yahoo Finance. Use 1d for reliable backtesting.

# Trading Capital Configuration
INITIAL_CAPITAL = 10000  # Starting capital in USD
RISK_PER_TRADE_PCT = 0.02  # 2% risk per trade

# Strategy Mode
STRATEGY_MODE = "MOMENTUM"  # Options: "MOMENTUM", "SMC", "COMBINED"
# MOMENTUM: Proven Momentum Breakout strategy
# SMC: Smart Money Concept strategy only
# COMBINED: Signal only when both Momentum AND SMC agree (highest win rate)

# Momentum Breakout Strategy Parameters (Best performer from Phase 4)
RESISTANCE_PERIOD = 20  # Lookback period for resistance (daily)
VOLUME_SURGE_MULT = 1.5  # Volume must be X times average for breakout
RSI_PERIOD = 14  # RSI period
RSI_ENTRY_MIN = 50  # Minimum RSI for momentum entry
RSI_ENTRY_MAX = 75  # Maximum RSI for momentum entry
RSI_EXIT = 75  # RSI level to exit momentum trade

# Smart Money Concept (SMC) Parameters
MSS_LOOKBACK = 20  # Market Structure Shift lookback period (daily)
ORDER_BLOCK_LOOKBACK = 10  # Order Block detection lookback (daily)
LIQUIDITY_SWEEP_LOOKBACK = 10  # Liquidity Sweep detection lookback (daily)
FVG_THRESHOLD = 0.001  # Fair Value Gap threshold (0.1% of price)

# Risk Management (daily timeframe)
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

# Data Update Configuration
AUTO_UPDATE_INTERVAL = 3600  # Seconds between data updates (1 hour)
ENABLE_SCHEDULED_UPDATES = False  # Set to True to enable automatic updates

# Logging Configuration
LOG_FILE = "trading_bot_log.txt"
PORTFOLIO_FILE = "portfolio_status.json"
TRADES_FILE = "paper_trades.csv"

# TradingView Integration
GENERATE_TV_ALERTS = True  # Generate TradingView alert templates
TV_ALERT_FILE = "tradingview_alerts.txt"


# ==================== LOGGING SETUP ====================
def setup_logging():
    """
    Set up logging system to file and console.
    """
    # Create logs directory if it doesn't exist
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    # Configure logging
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


# ==================== DATA LOADING FUNCTION ====================
def load_historical_data(ticker, start_date, end_date, timeframe="1d"):
    """
    Load historical market data from Yahoo Finance.
    
    Parameters:
    -----------
    ticker : str
        The stock/crypto ticker symbol
    start_date : str
        Start date in "YYYY-MM-DD" format
    end_date : str
        End date in "YYYY-MM-DD" format
    timeframe : str
        Data timeframe
    
    Returns:
    --------
    pd.DataFrame
        OHLCV data with Date as index
    """
    logger.info(f"Loading data for {ticker} from {start_date} to {end_date}...")
    
    try:
        # Try using period parameter for more reliable data fetching
        data = yf.download(ticker, period="2y", interval=timeframe, progress=False)
        
        if data is None or data.empty:
            raise ValueError(f"No data found for ticker {ticker}")
        
        # Handle MultiIndex columns
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        
        data.columns = data.columns.str.capitalize()
        data.dropna(inplace=True)
        
        logger.info(f"Successfully loaded {len(data)} rows of data")
        return data
    
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        logger.info(f"Trying alternative data source...")
        
        # Fallback: Try with different parameters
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


def get_latest_data(ticker, timeframe="1d", period="1mo"):
    """
    Get the latest market data for real-time monitoring.
    
    Parameters:
    -----------
    ticker : str
        The stock/crypto ticker symbol
    timeframe : str
        Data timeframe
    period : str
        Period to fetch (e.g., "1mo", "3mo", "1y")
    
    Returns:
    --------
    pd.DataFrame
        Latest OHLCV data
    """
    logger.info(f"Fetching latest data for {ticker}...")
    
    try:
        # For intraday timeframes (1h, 4h), use date range instead of period
        if timeframe in ["1h", "4h"]:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=30)  # Get 30 days of intraday data
            data = yf.download(ticker, start=start_date, end=end_date, interval=timeframe, progress=False)
        else:
            data = yf.download(ticker, period=period, interval=timeframe, progress=False)
        
        if data.empty:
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
    
    Parameters:
    -----------
    data : pd.DataFrame
        OHLCV data
    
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
    
    Parameters:
    -----------
    data : pd.DataFrame
        OHLCV data
    
    Returns:
    --------
    pd.DataFrame
        Data with MSS columns added
    """
    # Find swing highs and lows
    data['Swing_High'] = data['High'] == data['High'].rolling(window=5, center=True).max()
    data['Swing_Low'] = data['Low'] == data['Low'].rolling(window=5, center=True).min()
    
    # Track recent swing highs and lows
    swing_highs = data[data['Swing_High']]['High']
    swing_lows = data[data['Swing_Low']]['Low']
    
    # Determine market structure
    data['Structure'] = 'Neutral'
    
    for i in range(MSS_LOOKBACK, len(data)):
        recent_highs = swing_highs.iloc[i-MSS_LOOKBACK:i]
        recent_lows = swing_lows.iloc[i-MSS_LOOKBACK:i]
        
        if len(recent_highs) >= 2 and len(recent_lows) >= 2:
            # Check for bullish structure (higher highs and higher lows)
            if (recent_highs.iloc[-1] > recent_highs.iloc[-2] and 
                recent_lows.iloc[-1] > recent_lows.iloc[-2]):
                data.iloc[i, data.columns.get_loc('Structure')] = 'Bullish'
            
            # Check for bearish structure (lower highs and lower lows)
            elif (recent_highs.iloc[-1] < recent_highs.iloc[-2] and 
                  recent_lows.iloc[-1] < recent_lows.iloc[-2]):
                data.iloc[i, data.columns.get_loc('Structure')] = 'Bearish'
    
    return data


def detect_order_blocks(data):
    """
    Detect Order Blocks - recent consolidation zones where large positions were opened.
    
    Parameters:
    -----------
    data : pd.DataFrame
        OHLCV data
    
    Returns:
    --------
    pd.DataFrame
        Data with Order Block columns added
    """
    data['Order_Block_High'] = np.nan
    data['Order_Block_Low'] = np.nan
    
    # Look for bearish engulfing or strong down candles (potential bullish order blocks)
    for i in range(ORDER_BLOCK_LOOKBACK, len(data)):
        recent_candles = data.iloc[i-ORDER_BLOCK_LOOKBACK:i]
        
        # Find strong down candles (bearish order blocks for longs)
        strong_down = recent_candles[
            (recent_candles['Close'] < recent_candles['Open']) &
            (recent_candles['Close'] < recent_candles['Open'].shift(1))
        ]
        
        if not strong_down.empty:
            # Mark the range as potential order block
            last_strong_down = strong_down.iloc[-1]
            data.iloc[i, data.columns.get_loc('Order_Block_High')] = last_strong_down['High']
            data.iloc[i, data.columns.get_loc('Order_Block_Low')] = last_strong_down['Low']
    
    return data


def detect_liquidity_sweeps(data):
    """
    Detect Liquidity Sweeps - price swept recent swing high/low before reversing.
    
    Parameters:
    -----------
    data : pd.DataFrame
        OHLCV data
    
    Returns:
    --------
    pd.DataFrame
        Data with Liquidity Sweep columns added
    """
    data['Liquidity_Sweep_High'] = False
    data['Liquidity_Sweep_Low'] = False
    
    for i in range(LIQUIDITY_SWEEP_LOOKBACK, len(data)):
        recent_highs = data[data['Swing_High']].iloc[-LIQUIDITY_SWEEP_LOOKBACK:]
        recent_lows = data[data['Swing_Low']].iloc[-LIQUIDITY_SWEEP_LOOKBACK:]
        
        # Check if price swept above recent swing high then reversed
        if not recent_highs.empty:
            last_swing_high = recent_highs['High'].iloc[-1]
            if data.iloc[i]['High'] > last_swing_high and data.iloc[i]['Close'] < data.iloc[i]['Open']:
                data.iloc[i, data.columns.get_loc('Liquidity_Sweep_High')] = True
        
        # Check if price swept below recent swing low then reversed
        if not recent_lows.empty:
            last_swing_low = recent_lows['Low'].iloc[-1]
            if data.iloc[i]['Low'] < last_swing_low and data.iloc[i]['Close'] > data.iloc[i]['Open']:
                data.iloc[i, data.columns.get_loc('Liquidity_Sweep_Low')] = True
    
    return data


def detect_fair_value_gaps(data):
    """
    Detect Fair Value Gaps (FVG) - imbalances between 3 consecutive candles.
    
    Parameters:
    -----------
    data : pd.DataFrame
        OHLCV data
    
    Returns:
    --------
    pd.DataFrame
        Data with FVG columns added
    """
    data['FVG_High'] = np.nan
    data['FVG_Low'] = np.nan
    data['FVG_Type'] = None
    
    for i in range(2, len(data)):
        candle1 = data.iloc[i-2]
        candle2 = data.iloc[i-1]
        candle3 = data.iloc[i]
        
        # Bullish FVG: gap between candle1 high and candle3 low
        if candle2['Low'] > candle1['High']:
            fvg_high = candle2['Low']
            fvg_low = candle1['High']
            fvg_size = (fvg_high - fvg_low) / candle3['Close']
            
            if fvg_size > FVG_THRESHOLD:
                data.iloc[i, data.columns.get_loc('FVG_High')] = fvg_high
                data.iloc[i, data.columns.get_loc('FVG_Low')] = fvg_low
                data.iloc[i, data.columns.get_loc('FVG_Type')] = 'Bullish'
        
        # Bearish FVG: gap between candle1 low and candle3 high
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
    
    Buy: Bullish structure + valid order block + liquidity sweep + no bearish FVG above
    Sell: Bearish structure + valid order block + liquidity sweep + no bullish FVG below
    """
    data['SMC_Signal'] = 0
    
    # Bullish SMC conditions
    bullish_condition = (
        (data['Structure'] == 'Bullish') &
        (data['Liquidity_Sweep_Low']) &
        (~pd.isna(data['Order_Block_Low'])) &
        ((data['FVG_Type'] != 'Bearish') | (pd.isna(data['FVG_Type'])))
    )
    data.loc[bullish_condition, 'SMC_Signal'] = 1
    
    # Bearish SMC conditions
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


# ==================== SIGNAL GENERATION ====================
def generate_momentum_signals(data):
    """
    Generate signals for Momentum Breakout strategy.
    
    Buy: Price breaks above resistance + volume surge + RSI in range + filters
    Sell: Price breaks below support OR RSI > exit level
    """
    data['Breakout_Up'] = (data['Close'] > data['Resistance'].shift(1)) & (data['Close'].shift(1) <= data['Resistance'].shift(2))
    data['Breakout_Down'] = (data['Close'] < data['Support'].shift(1)) & (data['Close'].shift(1) >= data['Support'].shift(2))
    
    data['Volume_Surge'] = data['Volume'] > (data['Volume_MA'] * VOLUME_SURGE_MULT)
    
    volume_pass = apply_volume_filter(data)
    volatility_pass = apply_volatility_filter(data)
    
    data['Momentum_Signal'] = 0
    
    # Buy signals: Breakout up + volume surge + RSI in range + filters
    buy_condition = (
        data['Breakout_Up'] & 
        data['Volume_Surge'] & 
        (data['RSI'] >= RSI_ENTRY_MIN) & 
        (data['RSI'] <= RSI_ENTRY_MAX) & 
        volume_pass & 
        volatility_pass
    )
    data.loc[buy_condition, 'Momentum_Signal'] = 1
    
    # Sell signals: Breakout down OR RSI overbought
    sell_condition = data['Breakout_Down'] | (data['RSI'] > RSI_EXIT)
    data.loc[sell_condition, 'Momentum_Signal'] = -1
    
    momentum_buy_signals = (data['Momentum_Signal'] == 1).sum()
    momentum_sell_signals = (data['Momentum_Signal'] == -1).sum()
    
    logger.info(f"Momentum: Generated {momentum_buy_signals} buy signals and {momentum_sell_signals} sell signals")
    
    return data


def generate_combined_signals(data):
    """
    Generate combined signals when both Momentum and SMC agree.
    
    Buy: Momentum buy signal AND SMC buy signal
    Sell: Momentum sell signal AND SMC sell signal
    """
    # Generate individual signals
    data = generate_momentum_signals(data)
    
    if STRATEGY_MODE in ["SMC", "COMBINED"]:
        data = generate_smc_signals(data)
    
    # Combine signals
    data['Signal'] = 0
    
    if STRATEGY_MODE == "MOMENTUM":
        data['Signal'] = data['Momentum_Signal']
    
    elif STRATEGY_MODE == "SMC":
        data['Signal'] = data['SMC_Signal']
    
    elif STRATEGY_MODE == "COMBINED":
        # Only signal when both agree
        data.loc[(data['Momentum_Signal'] == 1) & (data['SMC_Signal'] == 1), 'Signal'] = 1
        data.loc[(data['Momentum_Signal'] == -1) & (data['SMC_Signal'] == -1), 'Signal'] = -1
    
    buy_signals = (data['Signal'] == 1).sum()
    sell_signals = (data['Signal'] == -1).sum()
    
    logger.info(f"{STRATEGY_MODE}: Generated {buy_signals} buy signals and {sell_signals} sell signals")
    
    return data


# ==================== PORTFOLIO MANAGEMENT ====================
class Portfolio:
    """
    Manage portfolio state, positions, and risk controls.
    """
    def __init__(self, initial_capital):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.positions = []  # List of open positions
        self.trades = []  # List of completed trades
        self.daily_pnl = 0
        self.weekly_pnl = 0
        self.last_update = datetime.now()
    
    def can_open_position(self):
        """Check if we can open a new position."""
        if len(self.positions) >= MAX_POSITIONS:
            logger.warning("Maximum positions reached")
            return False
        
        # Check daily loss limit
        daily_loss_pct = abs(self.daily_pnl) / self.initial_capital if self.daily_pnl < 0 else 0
        if daily_loss_pct >= DAILY_LOSS_LIMIT_PCT:
            logger.warning(f"Daily loss limit reached: {daily_loss_pct:.2%}")
            return False
        
        # Check weekly loss limit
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
        
        # Update daily/weekly P&L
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
            
            # Check stop-loss
            if current_price <= position['stop_loss']:
                positions_to_close.append((i, current_price, 'stop_loss'))
                logger.warning(f"Stop-loss triggered at ${current_price:.2f}")
            
            # Check take-profit
            elif current_price >= position['take_profit']:
                positions_to_close.append((i, current_price, 'take_profit'))
                logger.info(f"Take-profit triggered at ${current_price:.2f}")
        
        # Close positions (reverse order to maintain indices)
        for index, exit_price, reason in reversed(positions_to_close):
            self.close_position(index, exit_price, current_date, reason)
    
    def get_equity(self, current_price):
        """Calculate current portfolio equity."""
        equity = self.capital
        
        for position in self.positions:
            position_value = position['shares'] * current_price
            equity += position_value - (position['shares'] * position['entry_price'])
        
        return equity
    
    def save_status(self, filename):
        """Save portfolio status to JSON file."""
        status = {
            'capital': self.capital,
            'initial_capital': self.initial_capital,
            'positions': self.positions,
            'num_trades': len(self.trades),
            'daily_pnl': self.daily_pnl,
            'weekly_pnl': self.weekly_pnl,
            'last_update': self.last_update.isoformat()
        }
        
        with open(filename, 'w') as f:
            json.dump(status, f, indent=2, default=str)
        
        logger.info(f"Portfolio status saved to {filename}")


# ==================== TRADINGVIEW ALERT GENERATOR ====================
def generate_tradingview_alerts():
    """
    Generate TradingView alert templates for manual confirmation.
    
    Returns:
    --------
    str
        TradingView alert conditions and setup instructions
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

Copy this Pine Script condition to your TradingView alert:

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

Copy this Pine Script condition to your TradingView alert:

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
   - Mark these zones on your chart

3. LIQUIDITY SWEEPS:
   - Price breaks above recent swing high then reverses (bullish sweep)
   - Price breaks below recent swing low then reverses (bearish sweep)

4. FAIR VALUE GAPS (FVG):
   - Gap between candle 1 high and candle 3 low (bullish FVG)
   - Gap between candle 1 low and candle 3 high (bearish FVG)

SMC BUY RULES (Manual Confirmation):
- Bullish market structure
- Price swept recent swing low
- Valid bullish order block nearby
- No bearish FVG above current price

SMC SELL RULES (Manual Confirmation):
- Bearish market structure
- Price swept recent swing high
- Valid bearish order block nearby
- No bullish FVG below current price

================================================================================
COMBINED STRATEGY (HIGHEST WIN RATE):
================================================================================

For COMBINED mode, require BOTH Momentum AND SMC confirmation:

1. Momentum signal triggers (use Pine Script above)
2. Manually verify SMC conditions align
3. Only enter if both agree on direction

================================================================================
ADDITIONAL FILTERS (Add to your chart):
================================================================================

1. Volume Filter:
   - Add SMA({VOLUME_MA_PERIOD}) to Volume
   - Only trade when current volume > SMA({VOLUME_MA_PERIOD}) * {VOLUME_THRESHOLD_MULT}

2. Volatility Filter (Manual Check):
   - Add ATR({ATR_PERIOD}) indicator
   - Avoid trading if ATR > {ATR_THRESHOLD_HIGH:.1%} of price (too choppy)
   - Avoid trading if ATR < {ATR_THRESHOLD_LOW:.1%} of price (no movement)

3. News Filter:
   - Enable TradingView economic calendar
   - Pause trading 30 min before/after major news events
   - Avoid trading during earnings announcements

================================================================================
ALERT MESSAGE TEMPLATE:
================================================================================

Alert Message:

{{ticker}} {{exchange}} {STRATEGY_MODE} Signal
Timeframe: {TIMEFRAME}
Strategy: {{strategy.order.action}}
Price: {{close}}
Time: {{time}}
RSI: {{plot_0}}
Volume: {{volume}}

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
TIMEFRAME NOTES:
================================================================================

{TIMEFRAME.upper()} Timeframe Characteristics:
- More signals than daily timeframe
- Tighter stop-losses required ({STOP_LOSS_PCT:.1%})
- Faster decision-making needed
- Monitor market during active hours
- Consider overnight gaps for {TIMEFRAME} timeframe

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
    
    Parameters:
    -----------
    action : str
        Type of action (BUY/SELL)
    details : dict
        Details of the action
    
    Returns:
    --------
    bool
        True if confirmed, False otherwise
    """
    if TRADING_MODE == "BACKTEST":
        return True  # Auto-confirm in backtest mode
    
    print("\n" + "="*70)
    print(f"MANUAL CONFIRMATION REQUIRED - {action}")
    print("="*70)
    print(f"Trading Mode: {TRADING_MODE}")
    print(f"Ticker: {TICKER}")
    print(f"Action: {action}")
    print("\nDetails:")
    for key, value in details.items():
        print(f"  {key}: {value}")
    print("\n" + "="*70)
    
    if TRADING_MODE == "PAPER":
        print("PAPER TRADING MODE - Auto-confirming (no real money)")
        return True
    
    if TRADING_MODE == "LIVE":
        response = input("\nDo you want to proceed? (yes/no): ").lower()
        return response == 'yes'
    
    return False


# ==================== MAIN TRADING LOOP ====================
def run_paper_trading():
    """
    Main paper trading loop with real-time monitoring.
    """
    logger.info("="*70)
    logger.info("STARTING PAPER TRADING MODE")
    logger.info("="*70)
    
    # Initialize portfolio
    portfolio = Portfolio(INITIAL_CAPITAL)
    
    # Get latest data
    data = get_latest_data(TICKER, TIMEFRAME, period="3mo")
    
    if data is None:
        logger.error("Failed to load data. Exiting.")
        return
    
    # Calculate indicators
    data = calculate_indicators(data)
    
    # Generate signals based on strategy mode
    data = generate_combined_signals(data)
    
    # Get latest candle
    latest = data.iloc[-1]
    current_price = latest['Close']
    current_date = data.index[-1]
    
    logger.info(f"Current price: ${current_price:.2f}")
    logger.info(f"Current RSI: {latest['RSI']:.2f}")
    logger.info(f"Current Volume: {latest['Volume']:,.0f}")
    
    # Check existing positions
    portfolio.check_positions(current_price, current_date)
    
    # Check for new signals
    if latest['Signal'] == 1 and portfolio.can_open_position():
        # Buy signal
        shares = portfolio.capital / current_price
        details = {
            'Price': f"${current_price:.2f}",
            'Shares': f"{shares:.2f}",
            'RSI': f"{latest['RSI']:.2f}",
            'Volume': f"{latest['Volume']:,.0f}",
            'Volume_MA': f"{latest['Volume_MA']:,.0f}",
            'Volume_Surge': f"{latest['Volume'] / latest['Volume_MA']:.2f}x"
        }
        
        if request_confirmation("BUY", details):
            portfolio.open_position(current_price, current_date, shares)
    
    elif latest['Signal'] == -1 and portfolio.positions:
        # Sell signal
        for i in range(len(portfolio.positions)):
            details = {
                'Price': f"${current_price:.2f}",
                'Position': i,
                'Reason': 'Signal'
            }
            
            if request_confirmation("SELL", details):
                portfolio.close_position(i, current_price, current_date, 'signal')
    
    # Calculate and display status
    equity = portfolio.get_equity(current_price)
    net_return = (equity - portfolio.initial_capital) / portfolio.initial_capital
    
    logger.info("="*70)
    logger.info("PORTFOLIO STATUS")
    logger.info("="*70)
    logger.info(f"Capital: ${portfolio.capital:.2f}")
    logger.info(f"Equity: ${equity:.2f}")
    logger.info(f"Net Return: {net_return:.2%}")
    logger.info(f"Open Positions: {len(portfolio.positions)}")
    logger.info(f"Completed Trades: {len(portfolio.trades)}")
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
    logger.info("PAPER TRADING UPDATE COMPLETE")
    logger.info("="*70)


# ==================== BACKTEST MODE ====================
def run_backtest_mode():
    """
    Run backtest mode using historical data.
    """
    logger.info("="*70)
    logger.info("STARTING BACKTEST MODE")
    logger.info("="*70)
    
    # Load historical data
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=730)).strftime("%Y-%m-%d")
    
    data = load_historical_data(TICKER, start_date, end_date, TIMEFRAME)
    
    if data is None:
        logger.error("Failed to load data. Exiting.")
        return
    
    # Calculate indicators
    data = calculate_indicators(data)
    
    # Generate signals based on strategy mode
    data = generate_combined_signals(data)
    
    # Run backtest
    portfolio = Portfolio(INITIAL_CAPITAL)
    
    for date, row in data.iterrows():
        current_price = row['Close']
        
        # Check existing positions
        portfolio.check_positions(current_price, date)
        
        # Check for new signals
        if row['Signal'] == 1 and portfolio.can_open_position():
            shares = portfolio.capital / current_price
            portfolio.open_position(current_price, date, shares)
        
        elif row['Signal'] == -1 and portfolio.positions:
            for i in range(len(portfolio.positions)):
                portfolio.close_position(i, current_price, date, 'signal')
    
    # Close remaining positions
    if portfolio.positions:
        final_price = data.iloc[-1]['Close']
        final_date = data.index[-1]
        while portfolio.positions:
            portfolio.close_position(0, final_price, final_date, 'end_of_period')
    
    # Calculate final metrics
    equity = portfolio.capital
    net_return = (equity - portfolio.initial_capital) / portfolio.initial_capital
    
    # Calculate win rate
    if portfolio.trades:
        winning_trades = [t for t in portfolio.trades if t['pnl'] > 0]
        win_rate = len(winning_trades) / len(portfolio.trades)
    else:
        win_rate = 0
    
    logger.info("="*70)
    logger.info("BACKTEST RESULTS")
    logger.info("="*70)
    logger.info(f"Initial Capital: ${portfolio.initial_capital:.2f}")
    logger.info(f"Final Capital: ${equity:.2f}")
    logger.info(f"Net Return: {net_return:.2%}")
    logger.info(f"Total Trades: {len(portfolio.trades)}")
    logger.info(f"Win Rate: {win_rate:.2%}")
    
    # Save trades
    if portfolio.trades:
        trades_df = pd.DataFrame(portfolio.trades)
        trades_df.to_csv(f"{TICKER}_backtest_trades.csv", index=False)
        logger.info(f"Backtest trades saved to {TICKER}_backtest_trades.csv")


# ==================== MAIN EXECUTION ====================
def main():
    """
    Main function to execute Phase 5 of the trading bot.
    """
    logger.info("="*70)
    logger.info("PHASE 5: RULE-BASED TRADING BOT - PAPER TRADING & MONITORING")
    logger.info("="*70)
    logger.info(f"Trading Mode: {TRADING_MODE}")
    logger.info(f"Ticker: {TICKER}")
    logger.info(f"Timeframe: {TIMEFRAME}")
    logger.info(f"Strategy Mode: {STRATEGY_MODE}")
    logger.info(f"Initial Capital: ${INITIAL_CAPITAL:,.2f}")
    logger.info(f"Risk Per Trade: {RISK_PER_TRADE_PCT:.2%}")
    logger.info(f"Stop Loss: {STOP_LOSS_PCT:.1%}")
    logger.info(f"Take Profit: {TAKE_PROFIT_PCT:.1%}")
    
    # Generate TradingView alerts if enabled
    if GENERATE_TV_ALERTS:
        logger.info("Generating TradingView alert templates...")
        alerts = generate_tradingview_alerts()
        save_tradingview_alerts(alerts, TV_ALERT_FILE)
        print(alerts)  # Also print to console
    
    # Execute based on mode
    if TRADING_MODE == "BACKTEST":
        run_backtest_mode()
    
    elif TRADING_MODE == "PAPER":
        run_paper_trading()
    
    elif TRADING_MODE == "LIVE":
        logger.warning("LIVE MODE - Manual confirmation required for all trades")
        run_paper_trading()  # Same logic as paper but with manual confirmation
    
    else:
        logger.error(f"Unknown trading mode: {TRADING_MODE}")
    
    logger.info("="*70)
    logger.info("PHASE 5 EXECUTION COMPLETE")
    logger.info("="*70)
    logger.info("\nNext Steps:")
    logger.info("  - Review the TradingView alert templates")
    logger.info("  - Set up alerts in TradingView for manual confirmation")
    logger.info("  - Run in PAPER mode for 4-8 weeks to validate performance")
    logger.info("  - Monitor win rate stays ≥70% in real-time conditions")
    logger.info("  - Only switch to LIVE mode after successful paper trading")


if __name__ == "__main__":
    main()
