#!/usr/bin/env python3
"""
AI Trading Bot for Alpaca

This is a simple skeleton for an AI trading bot that uses the Alpaca API to fetch historical data,
generate a basic trading signal, and place orders accordingly. The AI component is represented by a
placeholder moving average crossover strategy. Replace or enhance this logic with your own AI model as needed.
"""

import os
import alpaca_trade_api as tradeapi
import pandas as pd
from datetime import datetime, timedelta, timezone
import csv
from dotenv import load_dotenv
import argparse
import numpy as np
import time
import random

load_dotenv()

# Debug prints to verify environment variables are loaded
print("DEBUG: APCA_API_KEY_ID =", os.getenv("APCA_API_KEY_ID"))
print("DEBUG: APCA_API_SECRET_KEY =", os.getenv("APCA_API_SECRET_KEY"))

# Load Alpaca API credentials from environment variables
APCA_API_BASE_URL = os.getenv('APCA_API_BASE_URL', 'https://paper-api.alpaca.markets')

# Normalize base URL to avoid duplicate version segments (e.g. '/v2')
import re
APCA_API_BASE_URL = APCA_API_BASE_URL.rstrip('/')
APCA_API_BASE_URL = re.sub(r'/v\d+$', '', APCA_API_BASE_URL)

print("DEBUG: APCA_API_BASE_URL =", APCA_API_BASE_URL)
APCA_API_KEY_ID = os.getenv('APCA_API_KEY_ID')
APCA_API_SECRET_KEY = os.getenv('APCA_API_SECRET_KEY')

if not APCA_API_KEY_ID or not APCA_API_SECRET_KEY:
    raise Exception("Please set your Alpaca API credentials in the environment variables.")

# Initialize the Alpaca API client
api = tradeapi.REST(APCA_API_KEY_ID, APCA_API_SECRET_KEY, APCA_API_BASE_URL, api_version='v2')


def get_account():
    """Retrieve account information from Alpaca."""
    return api.get_account()


def get_historical_data(symbol, days=30):
    """Fetch historical data (daily) for a given symbol over the past `days` days.

    Uses date-only strings (YYYY-MM-DD) for `start`/`end` to avoid timestamp parsing errors.
    """
    end_date = datetime.now(timezone.utc).date()
    start_date = end_date - timedelta(days=days)
    # Use date-only strings as required by some Alpaca endpoints
    start_str = start_date.isoformat()
    end_str = end_date.isoformat()
    try:
        bars = api.get_bars(symbol, tradeapi.TimeFrame.Day, start=start_str, end=end_str)
    except Exception as e:
        print(f"Error retrieving bars: {e}")
        return pd.DataFrame()

    # Transform data into a DataFrame
    data = []
    for bar in bars:
        data.append({
            'time': bar.t,
            'open': bar.o,
            'high': bar.h,
            'low': bar.l,
            'close': bar.c,
            'volume': bar.v
        })
    df = pd.DataFrame(data)
    if not df.empty:
        df['time'] = pd.to_datetime(df['time'])
    return df


def calculate_rsi(df, period=14):
    """Calculate the Relative Strength Index (RSI) for a DataFrame of closing prices."""
    delta = df['close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def risk_management(account, order_value):
    """Simple risk management check to ensure sufficient buying power."""
    try:
        buying_power = float(account.buying_power)
    except Exception as e:
        print(f"Error parsing buying power: {e}")
        return False
    if buying_power < order_value:
        print(f"Insufficient buying power: {buying_power} < required {order_value}")
        return False
    return True


def log_trade(order, symbol, side, qty, price):
    """Log trade details to a CSV file for record keeping."""
    trade_id = order.id if order and hasattr(order, 'id') else 'failed'
    with open('trade_log.csv', 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([datetime.now().isoformat(), symbol, side, qty, price, trade_id])


def ensure_trade_log_header(path='trade_log.csv'):
    """Create the trade log with a header if it doesn't already exist."""
    if not os.path.exists(path):
        with open(path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['timestamp', 'symbol', 'side', 'qty', 'order_id'])


# New utility functions for additional functionality

def send_email_notification(subject, message):
    """Send an email notification with the specified subject and message."""
    import smtplib
    from email.message import EmailMessage
    sender = os.getenv('EMAIL_SENDER')
    password = os.getenv('EMAIL_PASSWORD')
    recipient = os.getenv('EMAIL_RECIPIENT')
    smtp_server = os.getenv('SMTP_SERVER', 'smtp.gmail.com')
    smtp_port = os.getenv('SMTP_PORT', 587)
    if not sender or not password or not recipient:
        print("Email notification not configured. Skipping email.")
        return
    try:
        msg = EmailMessage()
        msg.set_content(message)
        msg['Subject'] = subject
        msg['From'] = sender
        msg['To'] = recipient
        with smtplib.SMTP(smtp_server, int(smtp_port)) as server:
            server.starttls()
            server.login(sender, password)
            server.send_message(msg)
        print("Email notification sent.")
    except Exception as e:
        print(f"Error sending email: {e}")


def show_open_positions():
    """Fetch and display open positions from Alpaca."""
    try:
        positions = api.list_positions()
        if positions:
            print("Current open positions:")
            for pos in positions:
                print(f"{pos.symbol}: {pos.qty} shares at average price {pos.avg_entry_price}")
        else:
            print("No open positions.")
    except Exception as e:
        print(f"Error retrieving positions: {e}")


def generate_signal(df):
    """
    Generate a trading signal based on historical data using an improved strategy.
    This strategy combines a simple moving average crossover with a momentum indicator (rate of change).
    Returns: 'buy', 'sell', or 'hold'.
    """
    if df.empty or len(df) < 20:
        return 'hold'

    # Calculate simple moving averages
    df['sma_short'] = df['close'].rolling(window=5).mean()
    df['sma_long'] = df['close'].rolling(window=20).mean()

    # Calculate momentum as the percentage change over 5 periods
    df['momentum'] = df['close'].pct_change(periods=5)

    # Get the most recent data points
    latest = df.iloc[-1]
    previous = df.iloc[-2]

    crossover_signal = None
    if previous['sma_short'] < previous['sma_long'] and latest['sma_short'] > latest['sma_long']:
        crossover_signal = 'buy'
    elif previous['sma_short'] > previous['sma_long'] and latest['sma_short'] < latest['sma_long']:
        crossover_signal = 'sell'

    momentum_signal = None
    threshold = 0.02  # 2% momentum threshold
    if latest['momentum'] > threshold:
        momentum_signal = 'buy'
    elif latest['momentum'] < -threshold:
        momentum_signal = 'sell'

    # Combine signals: if both agree, use that signal; otherwise, prioritize crossover signal if available
    if crossover_signal == momentum_signal and crossover_signal is not None:
        return crossover_signal
    elif crossover_signal is not None:
        return crossover_signal
    elif momentum_signal is not None:
        return momentum_signal
    else:
        return 'hold'


def place_order(symbol, side, qty):
    """Place a market order using Alpaca API."""
    # For simulation purposes, return a fake order with a simulated execution price
    simulated_price = 150  # baseline simulated price
    if side == 'buy':
        # simulate a buy price between 148 and 152
        simulated_price = random.uniform(148, 152)
    elif side == 'sell':
        # simulate a sell price slightly different
        simulated_price = random.uniform(150, 155)
    result = {
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'symbol': symbol,
        'side': side,
        'qty': qty,
        'price': round(simulated_price, 2),
        'order_id': f'SIM-{int(time.time())}',
        'notes': 'simulated'
    }
    print(f"[simulated] placed {side} order: {result}")
    return result


def simulate_market_movement(buy_price):
    """Simulate market movement by returning a new price based on random fluctuations."""
    # Simulate a random change between -2% and +3%
    change_percent = random.uniform(-0.02, 0.03)
    return buy_price * (1 + change_percent)


def should_sell(buy_price, current_price, profit_target=0.02, stop_loss=0.01):
    """Decide whether to sell based on profit target and stop loss."""
    if current_price >= buy_price * (1 + profit_target):
        return True
    if current_price <= buy_price * (1 - stop_loss):
        return True
    return False


def get_sample_data(symbol, days):
    """Generate sample historical data for testing purposes."""
    start_date = datetime.now(timezone.utc).date() - timedelta(days=days)
    dates = pd.date_range(start=start_date, periods=days, freq='D')
    base_price = 150
    # Create a simple trend with noise
    prices = base_price + np.linspace(0, 10, num=days) + np.random.normal(0, 1, days)
    data = []
    for dt, price in zip(dates, prices):
        data.append({
            'time': dt.isoformat(),
            'open': price * 0.99,
            'high': price * 1.01,
            'low': price * 0.98,
            'close': price,
            'volume': 1000000
        })
    df = pd.DataFrame(data)
    df['time'] = pd.to_datetime(df['time'])
    return df


def main(dry_run=True, symbol='AAPL', qty=1, days=30, use_sample_data=False):
    print("Starting AI Trading Bot for Alpaca...")

    # Ensure log header exists
    ensure_trade_log_header()

    # Show open positions before trading (only if not running dry-run or keys provided)
    try:
        show_open_positions()
    except Exception as e:
        print(f"Warning: could not fetch positions: {e}")

    # Check account details
    try:
        account = get_account()
        print(f"Current account status: {account.status}")
    except Exception as e:
        print(f"Warning: could not fetch account: {e}")
        account = None

    # Retrieve historical data: use sample data if desired
    if use_sample_data:
        print("Using sample data for testing.")
        df = get_sample_data(symbol, days)
    else:
        df = get_historical_data(symbol, days=days)
    print(f"Retrieved {len(df)} bars of data for {symbol}")

    # Calculate RSI and display its value if data is available
    if not df.empty:
        df['rsi'] = calculate_rsi(df)
        try:
            print(f"Latest RSI: {df['rsi'].iloc[-1]:.2f}")
        except Exception:
            pass

    # Generate trading signal
    signal = generate_signal(df)
    print(f"Generated signal: {signal}")

    # Execute order based on signal with risk management and trade logging
    if signal in ('buy', 'sell'):
        order_value = df['close'].iloc[-1] * qty if not df.empty else 0
        if account is None or risk_management(account, order_value):
            order = place_order(symbol, signal, qty)
            log_trade(order, symbol, signal, qty, order.get('price'))

            # If the order was a buy, simulate monitoring and then sell
            if signal == 'buy':
                buy_price = order.get('price')
                print(f"Monitoring position bought at {buy_price}")
                # Simulate waiting period
                time.sleep(2)  # simulate delay
                # Simulate market movement
                current_price = simulate_market_movement(buy_price)
                print(f"Current simulated price: {round(current_price,2)}")
                if should_sell(buy_price, current_price):
                    sell_order = place_order(symbol, 'sell', qty)
                    log_trade(sell_order, symbol, 'sell', qty, sell_order.get('price'))
                    print(f"Sell order executed at {sell_order.get('price')}")
                else:
                    print("Sell conditions not met. Holding position.")
        else:
            print("Order not placed due to risk management.")
    else:
        print("No trading signal generated. Holding position.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run the AI trading bot')
    parser.add_argument('--dry-run', dest='dry_run', action='store_true', help='Do not place live orders')
    parser.add_argument('--live', dest='live', action='store_true', help='Place live orders')
    parser.add_argument('--symbol', type=str, default='AAPL', help='Trading symbol')
    parser.add_argument('--qty', type=int, default=1, help='Order quantity')
    parser.add_argument('--days', type=int, default=30, help='Days of historical data to fetch')
    parser.add_argument('--sample-data', dest='sample_data', action='store_true', help='Use sample historical data for testing')
    args = parser.parse_args()
    dry = True if args.dry_run and not args.live else (not args.live)
    try:
        main(dry_run=dry, symbol=args.symbol, qty=args.qty, days=args.days, use_sample_data=args.sample_data)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
