"""Seeded generator for synthetic bond demand observations (data/sample/demand.csv)."""

import csv
from pathlib import Path
import numpy as np

# Seeded deterministically per AGENTS.md rule 5.
SEED = 20261203

# Synthetic demand parameters per sample bond: (center_price, base_qty, b1, b2)
# Model: ln(Q) = ln(base_qty) + b1 * ln(P / center) + b2 * (ln(P / center))^2
_BOND_PARAMS = {
    "B001": (98.0, 1200.0, -1.10, -3.5),
    "B002": (99.5, 950.0, -1.05, -3.0),
    "B003": (92.0, 800.0, -0.95, -2.8),
    "B004": (99.6, 1500.0, -1.15, -3.2),
}


def main() -> None:
    rng = np.random.default_rng(SEED)
    out_path = Path(__file__).with_name("demand.csv")
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bond_id", "price", "quantity"])
        for bond_id, (center, base_q, b1, b2) in _BOND_PARAMS.items():
            prices = np.round(np.linspace(center * 0.85, center * 1.15, 15), 2)
            u = np.log(prices / center)
            noise = rng.normal(0.0, 0.008, size=prices.shape[0])
            quantities = np.round(base_q * np.exp(b1 * u + b2 * u * u + noise), 2)
            for p, q in zip(prices, quantities):
                writer.writerow([bond_id, f"{p:.2f}", f"{q:.2f}"])


if __name__ == "__main__":
    main()

