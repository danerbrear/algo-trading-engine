#!/usr/bin/env python3
"""
Example: Paper trade dynamic universe strategy

This example shows how to paper trade a strategy whose symbols come from a
UniverseStore on each bar instead of a fixed universe_set.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
import importlib.util

from algo_trading_engine import PaperTradingEngine, PaperTradingConfig

strategy_path = Path(__file__).parent.parent / "strategies" / "dynamic_universe_strategy.py"
spec = importlib.util.spec_from_file_location("dynamic_universe_strategy", strategy_path)
if spec is None or spec.loader is None:
    raise ImportError(f"Could not load dynamic universe strategy from {strategy_path}")
dynamic_universe_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dynamic_universe_module)
DynamicUniverseStrategy = dynamic_universe_module.DynamicUniverseStrategy

load_dotenv()


def main():
    """Run paper trading using the dynamic-universe strategy."""
    polygon_api_key = os.getenv("POLYGON_API_KEY")

    config = PaperTradingConfig(
        strategy_type=DynamicUniverseStrategy(),
        api_key=polygon_api_key,
    )

    engine = PaperTradingEngine.from_config(config)
    success = engine.run()

    if success:
        print("\n✅ Paper trading completed successfully!")
        print("   Check predictions/decisions/ for decision records")


if __name__ == "__main__":
    main()
