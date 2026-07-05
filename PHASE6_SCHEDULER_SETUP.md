# Phase 6 Scheduler Setup Instructions

## Overview

Phase 6 includes an automatic scheduler that runs the trading bot at regular intervals based on your selected timeframe. This enables real-time monitoring and signal detection without manual intervention.

## Prerequisites

1. Install the required dependencies:
```bash
pip3 install -r requirements.txt
```

2. Ensure you have a stable internet connection for data fetching.

## Configuration

Edit the scheduler settings in `trading_bot_phase6.py`:

```python
# Scheduler Configuration
ENABLE_SCHEDULER = True  # Set to True to enable automatic scheduled execution
SCHEDULER_INTERVAL_MINUTES = 60  # Run every X minutes
```

**Recommended intervals by timeframe:**
- **1h timeframe**: 60 minutes
- **4h timeframe**: 240 minutes (4 hours)
- **1d timeframe**: 1440 minutes (24 hours)

## Running the Scheduler

### Option 1: Direct Execution

Run the script with scheduler enabled:
```bash
python3 trading_bot_phase6.py
```

The bot will:
1. Run immediately on start
2. Continue running at the specified interval
3. Log all activity to `logs/trading_bot_log.txt`
4. Save signals to `signals_log.csv`
5. Update portfolio status to `portfolio_status.json`

Press `Ctrl+C` to stop the scheduler.

### Option 2: Background Execution (macOS/Linux)

Run the scheduler in the background:
```bash
nohup python3 trading_bot_phase6.py > scheduler_output.log 2>&1 &
```

To stop the background process:
```bash
# Find the process ID
ps aux | grep trading_bot_phase6.py

# Kill the process
kill <PID>
```

### Option 3: Using Cron (Linux/macOS)

For more robust scheduling, use cron:

1. Open crontab:
```bash
crontab -e
```

2. Add a cron job (example for hourly execution):
```bash
0 * * * * cd /Users/mac/Desktop/Trading\ bot && /usr/bin/python3 trading_bot_phase6.py >> logs/cron_output.log 2>&1
```

3. Save and exit

**Cron schedule examples:**
- Every hour: `0 * * * *`
- Every 4 hours: `0 */4 * * *`
- Every day at 9 AM: `0 9 * * *`

## Alpha Vantage API Setup

For more reliable intraday data (1h/4h timeframes), use Alpha Vantage:

1. Get a free API key from: https://www.alphavantage.co/support/#api-key
2. Add your API key to the configuration:
```python
ALPHA_VANTAGE_API_KEY = "YOUR_API_KEY_HERE"
DATA_SOURCE = "alpha_vantage"
```

**Alpha Vantage Free Tier Limits:**
- 25 requests per day
- 5 requests per minute
- Suitable for 1h/4h timeframes with limited frequency

## Trading Modes

### OBSERVE Mode (Recommended for Testing)
- Monitors signals without trading
- No capital tracking
- Logs all signals to `signals_log.csv`
- Perfect for validating strategy performance

```python
TRADING_MODE = "OBSERVE"
```

### PAPER Mode
- Simulated capital
- Tracks positions and P&L
- No real money at risk
- Validates strategy with capital tracking

```python
TRADING_MODE = "PAPER"
```

### LIVE Mode
- Real trading with manual confirmation
- Requires broker API integration
- Manual confirmation for every trade
- Not fully automated for safety

```python
TRADING_MODE = "LIVE"
```

## Monitoring

### Check Logs
```bash
tail -f logs/trading_bot_log.txt
```

### Check Signals
```bash
cat signals_log.csv
```

### Check Portfolio Status
```bash
cat portfolio_status.json
```

### Check Scheduler Output (if using background mode)
```bash
tail -f scheduler_output.log
```

## Session Filter

For intraday timeframes (1h/4h), you can filter trading hours:

```python
USE_SESSION_FILTER = True
TRADING_HOURS_START = 9  # 9 AM
TRADING_HOURS_END = 16  # 4 PM
```

This avoids trading during low-volume overnight hours.

## Performance Tracking

The bot automatically tracks:
- Total trades
- Win rate
- Total P&L
- Average win/loss
- Daily and weekly P&L
- Current equity

Performance is updated in `portfolio_status.json` after every cycle.

## Troubleshooting

### Scheduler Not Running
- Check that `ENABLE_SCHEDULER = True`
- Verify the interval is set correctly
- Check logs for error messages

### Data Fetching Errors
- Verify internet connection
- Try switching data source (yfinance/alpha_vantage)
- Check API key if using Alpha Vantage

### No Signals Generated
- Verify timeframe has sufficient data
- Check filter parameters aren't too strict
- Review market conditions (may be too quiet)
- Try different strategy mode (MOMENTUM/SMC/COMBINED)

### High CPU Usage
- Increase scheduler interval
- Reduce data frequency
- Use OBSERVE mode to skip portfolio calculations

## Safety Features

The bot includes multiple safety features:

1. **Loss Limits**: Stops trading if daily/weekly loss limits exceeded
2. **Position Limits**: Maximum 1 open position at a time
3. **Manual Confirmation**: LIVE mode requires confirmation for all trades
4. **Session Filters**: Avoids low-volume trading hours
5. **Volatility Filters**: Avoids trading in extreme volatility

## Best Practices

1. **Start with OBSERVE mode** for 1-2 weeks to validate signals
2. **Switch to PAPER mode** for 4-8 weeks to test with capital tracking
3. **Review performance regularly** using the logs and CSV files
4. **Adjust parameters** based on market conditions
5. **Use Alpha Vantage** for reliable intraday data
6. **Monitor daily** to ensure the scheduler is running correctly
7. **Keep backups** of your configuration and log files

## Next Steps

1. Set up the scheduler with your preferred timeframe
2. Run in OBSERVE mode for initial testing
3. Review signals in `signals_log.csv`
4. Adjust parameters as needed
5. Switch to PAPER mode for capital tracking
6. Monitor performance for 4-8 weeks
7. Only switch to LIVE mode after successful paper trading

## Support

For issues or questions:
1. Check the log file: `logs/trading_bot_log.txt`
2. Verify configuration parameters
3. Review this setup guide
4. Check Alpha Vantage API status if using that data source
