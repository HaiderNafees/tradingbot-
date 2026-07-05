# Phase 5: Paper Trading, Live Monitoring & TradingView Integration

## Overview

Phase 5 adds live trading capabilities to your rule-based trading bot with three modes:
- **BACKTEST**: Historical testing (same as Phase 4)
- **PAPER**: Real-time data with simulated capital (no real money)
- **LIVE**: Real trading with manual confirmation (requires broker API)

## Features

### Mode Selection
- Easy mode switch in configuration section
- Paper trading for safe testing with real market conditions
- Live mode with manual confirmation for safety

### Real-Time Data Feed
- Automatic data fetching from Yahoo Finance
- Configurable update intervals
- Support for daily, 4-hour, and 1-hour timeframes

### TradingView Integration
- Auto-generated Pine Script alert conditions
- Copy-paste setup for TradingView alerts
- Visual confirmation on charts
- News and earnings filter recommendations

### Logging System
- Comprehensive activity logging to file
- Console output for real-time monitoring
- Trade history tracking
- Portfolio status snapshots

### Safety Controls
- Daily loss limit (default: 5%)
- Weekly loss limit (default: 10%)
- Maximum position limits
- Manual confirmation for live trades
- Stop-loss and take-profit enforcement

### Portfolio Management
- Real-time equity tracking
- Position monitoring
- Daily P&L calculation
- JSON status export
- CSV trade export

## Configuration

Edit the configuration section at the top of `trading_bot_phase5.py`:

```python
# Trading Mode
TRADING_MODE = "PAPER"  # Options: "BACKTEST", "PAPER", "LIVE"

# Asset Configuration
TICKER = "AAPL"
TIMEFRAME = "1d"

# Trading Capital
INITIAL_CAPITAL = 10000
RISK_PER_TRADE_PCT = 0.02  # 2% risk per trade

# Strategy Parameters (Momentum Breakout)
RESISTANCE_PERIOD = 20
VOLUME_SURGE_MULT = 1.5
RSI_PERIOD = 14
RSI_ENTRY_MIN = 50
RSI_ENTRY_MAX = 75
RSI_EXIT = 75

# Risk Management
STOP_LOSS_PCT = 0.02  # 2%
TAKE_PROFIT_PCT = 0.04  # 4%

# Safety Controls
DAILY_LOSS_LIMIT_PCT = 0.05  # 5%
WEEKLY_LOSS_LIMIT_PCT = 0.10  # 10%
MAX_POSITIONS = 1
```

## Usage

### 1. Run in Backtest Mode

```bash
python3 trading_bot_phase5.py
```

Set `TRADING_MODE = "BACKTEST"` in configuration. This tests the strategy on 2 years of historical data.

### 2. Run in Paper Trading Mode

```bash
python3 trading_bot_phase5.py
```

Set `TRADING_MODE = "PAPER"` in configuration. This uses real-time data with simulated capital.

### 3. Set Up TradingView Alerts

The bot automatically generates TradingView alert templates in `tradingview_alerts.txt`.

**Steps:**
1. Open TradingView chart for your ticker
2. Add indicators: RSI(14), Volume, SMA(20) for volume
3. Copy the Pine Script conditions from `tradingview_alerts.txt`
4. Create alerts in TradingView with these conditions
5. Set up notifications (email, SMS, or push)

**TradingView Setup:**
```
// Buy Signal Alert
close > ta.highest(close, 20)[1] and 
close <= ta.highest(close, 20)[2] and 
volume > ta.sma(volume, 20) * 1.5 and 
rsi(close, 14) >= 50 and 
rsi(close, 14) <= 75

// Sell Signal Alert
close < ta.lowest(close, 20)[1] and 
close >= ta.lowest(close, 20)[2] or 
rsi(close, 14) > 75
```

### 4. Monitor Logs

All activity is logged to `logs/trading_bot_log.txt`:
```bash
tail -f logs/trading_bot_log.txt
```

### 5. Check Portfolio Status

Portfolio status is saved to `portfolio_status.json`:
```bash
cat portfolio_status.json
```

## Output Files

- `logs/trading_bot_log.txt` - Complete activity log
- `portfolio_status.json` - Current portfolio state
- `paper_trades.csv` - Paper trading trade history
- `tradingview_alerts.txt` - TradingView alert templates
- `{TICKER}_backtest_trades.csv` - Backtest trade history

## Safety Features

### Loss Limits
- Trading automatically stops if daily loss exceeds 5%
- Trading automatically stops if weekly loss exceeds 10%
- Protects capital during losing streaks

### Manual Confirmation
- LIVE mode requires manual confirmation for every trade
- Prevents accidental executions
- Allows final review before placing orders

### Position Limits
- Maximum 1 open position at a time
- Prevents overexposure
- Ensures focused risk management

## Paper Trading Guidelines

### Duration
- Run paper trading for **4-8 weeks** minimum
- Longer is better for statistical significance
- Monitor performance across different market conditions

### Success Criteria
- Win rate stays **≥70%** (matches backtest)
- Profit factor **≥1.5**
- Maximum drawdown **≤10%**
- Consistent signal generation

### What to Monitor
1. **Signal Quality**: Do signals match TradingView alerts exactly?
2. **Execution Speed**: How quickly can you confirm trades?
3. **Market Conditions**: Performance in trending vs ranging markets
4. **Slippage**: Difference between signal price and execution price
5. **Psychology**: Are you comfortable with the drawdowns?

### Weekly Review Checklist
- [ ] Win rate for the week
- [ ] Total P&L for the week
- [ ] Number of trades taken
- [ ] Any missed signals (why?)
- [ ] Any false signals (why?)
- [ ] Market conditions this week
- [ ] Any adjustments needed?

## Transition to Live Trading

Only switch to LIVE mode after:
- ✅ 4-8 weeks of successful paper trading
- ✅ Win rate ≥70% in paper trading
- ✅ Profit factor ≥1.5 in paper trading
- ✅ Maximum drawdown ≤10%
- ✅ All signals match TradingView alerts
- ✅ Comfortable with the strategy's risk profile
- ✅ Broker API account set up and tested

## Troubleshooting

### No Signals Generated
- Check if data is loading correctly
- Verify filter parameters aren't too strict
- Review market conditions (may be too quiet)
- Check TradingView for comparison

### TradingView Alerts Not Matching
- Ensure same timeframe on both platforms
- Verify indicator parameters match exactly
- Check for data source differences
- Review timezone settings

### Loss Limits Triggered Frequently
- Market may be unsuitable for this strategy
- Consider adjusting loss limits
- Review stop-loss/take-profit settings
- Check if filters are working correctly

## Next Steps

1. **Week 1-2**: Run paper trading, monitor daily
2. **Week 3-4**: Analyze performance, adjust if needed
3. **Week 5-8**: Continue paper trading, build confidence
4. **Post-Paper Trading**: Review all results, decide on live trading
5. **Live Trading**: Start with small position sizes

## Important Notes

- This is a **rule-based system**, not AI or machine learning
- Past performance does not guarantee future results
- Always use proper risk management
- Never risk more than you can afford to lose
- Paper trading does not account for slippage or emotional factors
- Live trading may differ from paper trading results

## Support

For issues or questions:
1. Check the log file for error messages
2. Verify configuration parameters
3. Compare with TradingView alerts
4. Review market conditions

## License

Educational purposes only. Trade at your own risk.
