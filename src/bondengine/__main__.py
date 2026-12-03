"""CLI entrypoint: load bond (and optional demand) CSV, price portfolio, and print tables."""

import argparse
from pathlib import Path

from bondengine.batch import format_pricing_table, load_portfolio_csv, price_batch
from bondengine.elasticity import analyze_portfolio_demand, format_elasticity_table, load_demand_csv


def main() -> int:
    parser = argparse.ArgumentParser(prog="bondengine")
    parser.add_argument("--input", required=True, help="CSV of bonds")
    parser.add_argument("--demand", default=None, help="Optional CSV of demand observations")
    args = parser.parse_args()

    bonds, settlements = load_portfolio_csv(args.input)
    result = price_batch(bonds, settlements)
    print(format_pricing_table(bonds, result))

    demand_path = Path(args.demand) if args.demand else Path(args.input).with_name("demand.csv")
    if demand_path.is_file():
        demand_by_id = load_demand_csv(str(demand_path))
        rows = analyze_portfolio_demand(bonds, result.clean_price, demand_by_id)
        if rows:
            print()
            print(format_elasticity_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
