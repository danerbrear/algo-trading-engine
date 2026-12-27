#!/usr/bin/env python3
"""
Example: Dynamic universe strategy backtest

This example shows how to run a strategy whose symbols come from a
UniverseStore on each bar instead of a fixed universe_set.
"""

import os
from datetime import datetime
import sys
import traceback
from dotenv import load_dotenv
from pathlib import Path
import importlib.util

from pandera.errors import SchemaError, SchemaErrors

from algo_trading_engine import BacktestEngine, BacktestConfig
from algo_trading_engine.enums import BarTimeInterval
from algo_trading_engine.plotting import PlotConfig

strategy_path = Path(__file__).parent.parent / "strategies" / "dynamic_universe_strategy.py"
spec = importlib.util.spec_from_file_location("dynamic_universe_strategy", strategy_path)
if spec is None or spec.loader is None:
    raise ImportError(f"Could not load dynamic universe strategy from {strategy_path}")
dynamic_universe_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dynamic_universe_module)
DynamicUniverseStrategy = dynamic_universe_module.DynamicUniverseStrategy

load_dotenv()


def main():
    """Run backtest using a dynamic-universe strategy instance."""
    polygon_api_key = os.getenv("POLYGON_API_KEY")

    strategy = DynamicUniverseStrategy()

    config = BacktestConfig(
        initial_capital=25000,
        start_date=datetime(2026, 6, 1),
        end_date=datetime(2026, 6, 12),
        max_position_size=0.20,
        strategy_type=strategy,
        api_key=polygon_api_key,
        bar_interval=BarTimeInterval.DAY,
        benchmark_ticker="SPY",
        plot_config=PlotConfig(enabled=False),
        quiet_mode=False,
    )

    try:
        engine = BacktestEngine.from_config(config)
        success = engine.run()

        if success:
            metrics = engine.get_performance_metrics()

            print("\n=== Backtest Results ===")
            print(f"Total Return: ${metrics.total_return:,.2f} ({metrics.total_return_pct:.2f}%)")
            print(f"Sharpe Ratio: {metrics.sharpe_ratio:.3f}")
            print(f"Max Drawdown: {metrics.max_drawdown:.2f}%")
            print(f"Win Rate: {metrics.win_rate:.1f}%")
            print(f"Total Positions: {metrics.total_positions}")
        else:
            print("Backtest failed!")
            sys.exit(1)
    except KeyboardInterrupt:
        print("Backtest interrupted by user.")
        sys.exit(1)
    except (SchemaError, SchemaErrors) as e:
        print(f"Data not valid: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error during backtest: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
