"""Run three long-only SPY benchmarks over the options sample."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def signals(prices, dip):
    spread = prices["SMA_75"] - prices["SMA_200"]
    golden = (spread > 0) & (spread.shift() <= 0)
    death = (spread < 0) & (spread.shift() >= 0)
    return pd.DataFrame({
        "dip": prices["Adj Close"] <= prices["Adj Close"].shift() * (1 - dip),
        "buy": golden & (prices["RSI_7"] < 30),
        "sell": death & (prices["RSI_7"] > 70),
    })


def simulate(prices, triggers, strategy, capital, installments, fee, cash_returns=None):
    cash = previous = capital
    units = 0.0
    purchases = 0
    daily, trades = [], []
    for i, day in enumerate(prices.index):
        interest = cash * cash_returns.at[day] if cash_returns is not None else 0.0
        cash += interest
        opening = prices.at[day, "Adj Open"]
        closing = prices.at[day, "Adj Close"]
        signal_date = prices.index[i - 1] if i else None
        budget = 0.0
        sell = False
        if strategy == "buy_hold":
            signal_date = None
            if i == 0:
                budget = cash
            sell = i == len(prices) - 1
        elif i:
            trigger = triggers.loc[signal_date]
            if strategy == "dip_dca":
                if trigger["dip"] and purchases < installments:
                    budget = min(cash, capital / installments)
            elif strategy == "rsi_sma":
                if trigger["buy"] and units == 0:
                    budget = cash
                sell = trigger["sell"] and units > 0

        if budget > 0 or sell:
            at_close = sell and strategy == "buy_hold"
            price = closing if at_close else opening
            if sell:
                quantity = units
                cash += quantity * price * (1 - fee)
                units = 0.0
            else:
                # Each purchase budget includes its transaction cost.
                quantity = budget / (price * (1 + fee))
                cash -= budget
                units += quantity
                purchases += 1
            trades.append({
                "strategy": strategy, "signal_date": signal_date, "date": day,
                "execution": "close" if at_close else "open", "side": "sell" if sell else "buy",
                "adjusted_price": price, "adjusted_units": quantity,
                "fee": quantity * price * fee, "cash_after": cash,
            })
        value = cash + units * closing
        daily.append({
            "date": day, "strategy": strategy, "cash": cash, "position_value": units * closing,
            "interest": interest,
            "portfolio_value": value, "daily_change": value - previous,
            "daily_return": value / previous - 1, "cumulative_return": value / capital - 1,
        })
        previous = value
    return daily, trades


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capital", type=float, default=1_000_000)
    parser.add_argument("--dip-pct", type=float, default=1.0)
    parser.add_argument("--installments", type=int, default=20)
    parser.add_argument("--cost-bps", type=float, default=5)
    parser.add_argument("--output", type=Path, default=Path("data/spy/benchmarks"))
    args = parser.parse_args()
    if not (np.isfinite(args.capital) and args.capital > 0 and args.installments > 0
            and 0 < args.dip_pct < 100 and 0 <= args.cost_bps < 10000):
        parser.error("Check capital, installment count, dip percentage and transaction cost")

    prices = pd.read_parquet("data/spy/spy_options_sessions.parquet").set_index("quote_date").sort_index()
    fields = ["Adj Open", "Adj Close", "SMA_75", "SMA_200", "RSI_7"]
    if (len(prices) < 2 or not prices.index.is_unique or not np.isfinite(prices[fields]).all().all()
            or (prices[["Adj Open", "Adj Close"]] <= 0).any().any()):
        raise ValueError("Expected unique sessions with complete indicators and positive SPY prices")
    triggers = signals(prices, args.dip_pct / 100)
    daily, trades = [], []
    for strategy in ("dip_dca", "rsi_sma", "buy_hold"):
        history, orders = simulate(
            prices, triggers, strategy, args.capital, args.installments, args.cost_bps / 10_000
        )
        daily.extend(history)
        trades.extend(orders)
        end = history[-1]
        print(f"{strategy}: {len(orders)} trades, ending value ${end['portfolio_value']:,.2f}, "
              f"cash ${end['cash']:,.2f}, return {end['cumulative_return']:+.2%}")

    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(daily).to_parquet(args.output / "daily.parquet", index=False)
    pd.DataFrame(trades).to_parquet(args.output / "trades.parquet", index=False)


if __name__ == "__main__":
    main()
