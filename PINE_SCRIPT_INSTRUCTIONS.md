# TradingView Pine Script Setup Instructions

## Overview

The Pine Script v5 strategy (`trading_bot_phase6.pine`) replicates the exact logic from `trading_bot_phase6.py` for live execution in TradingView. It includes all Momentum Breakout and Smart Money Concept (SMC) rules with the same filtering and risk management.

## Features

- **Strategy Modes**: MOMENTUM, SMC, COMBINED (selectable in settings)
- **Momentum Breakout**: Price above 20-period high + Volume surge + RSI 50-75
- **SMC Indicators**: Market Structure Shift, Order Blocks, Liquidity Sweeps, Fair Value Gaps
- **COMBINED Mode**: Only triggers when both Momentum AND SMC agree
- **Risk Management**: 2% Stop Loss, 4% Take Profit (1:2 ratio)
- **Filters**: Volume, ATR volatility, session filters
- **Visual Elements**: Buy/Sell arrows, SL/TP levels, Order Blocks, FVG zones
- **Alerts**: Built-in alert conditions for Buy/Sell signals
- **Backtest Table**: Real-time performance metrics
- **Info Panel**: Current market conditions display

## Installation

1. Open TradingView (https://www.tradingview.com)
2. Open any chart (e.g., AAPL)
3. Click on "Pine Editor" at the bottom of the screen
4. Copy the entire contents of `trading_bot_phase6.pine`
5. Paste into the Pine Editor
6. Click "Add to Chart" or press Ctrl+Enter

## Configuration

### Strategy Mode
- **MOMENTUM**: Uses only Momentum Breakout strategy
- **SMC**: Uses only Smart Money Concept rules
- **COMBINED**: Requires both Momentum AND SMC to agree (highest win rate)

### Momentum Settings
- **Resistance Period**: Lookback for resistance (default: 20)
- **Volume Surge Multiplier**: Volume must be X times average (default: 1.5)
- **RSI Period**: RSI calculation period (default: 14)
- **RSI Entry Minimum**: Minimum RSI for entry (default: 50)
- **RSI Entry Maximum**: Maximum RSI for entry (default: 75)
- **RSI Exit Level**: RSI level to exit (default: 75)

### SMC Settings
- **MSS Lookback Period**: Market Structure Shift lookback (default: 20)
- **Order Block Lookback**: Order Block detection lookback (default: 10)
- **Liquidity Sweep Lookback**: Liquidity Sweep lookback (default: 10)
- **FVG Threshold**: Fair Value Gap threshold (default: 0.001 = 0.1%)

### Risk Management
- **Stop Loss %**: Stop loss percentage (default: 2%)
- **Take Profit %**: Take profit percentage (default: 4%)

### Filter Settings
- **Use Volume Filter**: Enable volume filter
- **Volume MA Period**: Volume moving average period (default: 20)
- **Volume Threshold Multiplier**: Volume threshold (default: 0.8)
- **Use Volatility Filter**: Enable ATR filter
- **ATR Period**: ATR calculation period (default: 14)
- **ATR Threshold Low**: Minimum ATR % (default: 1%)
- **ATR Threshold High**: Maximum ATR % (default: 5%)
- **Use Session Filter**: Enable session filter for intraday
- **Trading Hours Start**: Start hour (default: 9)
- **Trading Hours End**: End hour (default: 16)

### Visual Settings
- **Show Signals on Chart**: Display Buy/Sell arrows
- **Show SL/TP Levels**: Display stop loss and take profit lines
- **Show Order Blocks**: Display order block zones
- **Show Fair Value Gaps**: Display FVG zones

## Timeframe Selection

The strategy automatically adapts to your chart timeframe:
- **1-hour**: Set chart to 1h timeframe
- **4-hour**: Set chart to 4h timeframe
- **Daily**: Set chart to 1d timeframe

**Note**: For best results, match the timeframe to your trading goals:
- 1h: More signals, faster decisions
- 4h: Balanced frequency
- 1d: Fewer signals, higher reliability

## Backtesting

1. Select your desired timeframe
2. Choose your strategy mode (COMBINED recommended for highest win rate)
3. Adjust parameters if needed
4. Click on "Strategy Tester" tab at the bottom
5. Review performance metrics:
   - Total Trades
   - Win Rate (target: 78-88%)
   - Net Profit
   - Profit Factor
   - Max Drawdown

## Setting Up Alerts

1. Click on "Alert" button (bell icon) at the top
2. Click "Create Alert"
3. Condition: Select "Phase 6 Buy Signal" or "Phase 6 Sell Signal"
4. Options: Choose notification method (email, SMS, etc.)
5. Click "Create"

**Alert Message Format**:
```
Phase 6 Buy Signal detected for AAPL on 1h
Phase 6 Sell Signal detected for AAPL on 1h
```

## Visual Elements

### Signals
- **Green Triangle Up**: Buy signal
- **Red Triangle Down**: Sell signal

### Order Blocks
- **Green Zone**: Bullish Order Block (potential long entry)
- **Red Zone**: Bearish Order Block (potential short entry)

### Fair Value Gaps
- **Green Zone**: Bullish FVG (price may fill this gap)
- **Red Zone**: Bearish FVG (price may fill this gap)

### SL/TP Levels
- **Red Line**: Stop Loss level for current position
- **Green Line**: Take Profit level for current position

## Info Panel (Top Left)

Displays current market conditions:
- Strategy Mode
- Market Structure (Bullish/Bearish/Neutral)
- RSI value
- ATR percentage
- Volume surge multiplier
- Bullish/Bearish Liquidity Sweep status
- FVG type

## Backtest Results Table (Top Right)

Displays performance metrics:
- Total Trades
- Win Rate (green if ≥70%, red if <70%)
- Net Profit (green if positive, red if negative)
- Profit Factor (green if ≥1.5, red if <1.5)
- Max Drawdown
- Current Strategy Mode

## Expected Performance

Based on Python backtesting:
- **MOMENTUM mode**: 75-85% win rate
- **SMC mode**: 70-80% win rate
- **COMBINED mode**: 78-88% win rate (highest reliability)

**Trade Frequency** (depending on timeframe):
- 1h: 5-20 trades per month
- 4h: 3-15 trades per month
- 1d: 1-10 trades per month

## Troubleshooting

### No Signals Generated
- Check that filters aren't too strict
- Verify market conditions (may be too quiet)
- Try different strategy mode
- Adjust RSI entry range
- Check session filter if using intraday

### Too Many Signals
- Increase resistance period
- Increase volume surge multiplier
- Tighten RSI entry range
- Enable session filter
- Use COMBINED mode for stricter filtering

### Poor Win Rate
- Use COMBINED mode for higher win rate
- Enable all filters
- Adjust ATR thresholds to avoid extreme volatility
- Check session filter to avoid low-volume periods
- Review market conditions (may be trending against strategy)

### Visual Elements Not Showing
- Check visual settings in inputs
- Ensure "Show Signals on Chart" is enabled
- Verify chart timeframe has sufficient data

## Best Practices

1. **Start with COMBINED mode** for highest win rate
2. **Use daily timeframe** for most reliable signals
3. **Backtest on multiple timeframes** to find best fit
3. **Review performance weekly** to ensure strategy is working
4. **Adjust parameters** based on market conditions
5. **Use alerts** for real-time notifications
6. **Monitor drawdown** and stop trading if exceeds limits
7. **Keep risk per trade at 2%** or less
8. **Paper trade first** before using real capital

## Differences from Python Bot

The Pine Script version is designed for TradingView and has these differences:
- Runs directly on TradingView charts (no external data fetching)
- Uses TradingView's built-in backtesting engine
- Real-time alerts integrated with TradingView's alert system
- Visual elements drawn directly on chart
- No scheduler (TradingView has its own alert system)
- No portfolio management (TradingView handles this)

## Next Steps

1. Install the Pine Script in TradingView
2. Test on different timeframes (1h, 4h, 1d)
3. Backtest on your preferred ticker (AAPL, MSFT, BTC-USD, etc.)
4. Compare results with Python bot backtest
5. Set up alerts for real-time notifications
6. Paper trade for 4-8 weeks to validate performance
7. Only use real capital after successful paper trading

## Support

For issues:
1. Check TradingView's Pine Script documentation
2. Verify all input parameters are set correctly
3. Ensure chart has sufficient historical data
4. Review this instruction guide
5. Compare with Python bot results for validation
