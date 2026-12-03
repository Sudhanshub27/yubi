"""CLI integration tests for python -m bondengine (yield-quoted, price-quoted, errors)."""

import subprocess
import sys
from pathlib import Path

import pytest

from bondengine.__main__ import main


def test_cli_sample_portfolio_subprocess():
    proc = subprocess.run(
        [sys.executable, "-m", "bondengine", "--input", "data/sample/bonds.csv"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "B001" in proc.stdout
    assert "B004" in proc.stdout
    assert "clean_price" in proc.stdout
    assert "elasticity" in proc.stdout
    assert "rev_max_price" in proc.stdout


def test_cli_price_quoted_csv_solves_yield(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    # Price-only row (empty market_yield, clean_price=100.0 on coupon date => ytm == coupon_rate = 0.08)
    csv_path = tmp_path / "price_only.csv"
    csv_path.write_text(
        "bond_id,face,coupon_rate,frequency,day_count,issue_date,maturity_date,settlement_date,market_yield,clean_price\n"
        "P001,100,0.0800,2,30/360,2022-06-15,2028-06-15,2025-06-15,,100.000000\n"
        "Y001,100,0.0800,2,30/360,2022-06-15,2028-06-15,2025-06-15,0.0800,\n"
    )
    monkeypatch.setattr(sys, "argv", ["bondengine", "--input", str(csv_path)])
    rc = main()
    out = capsys.readouterr().out
    assert rc == 0
    assert "P001" in out
    assert "Y001" in out
    assert "100.000000" in out
    assert "0.080000" in out


def test_cli_explicit_demand_and_invalid_csv_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    bonds_csv = tmp_path / "b.csv"
    bonds_csv.write_text(
        "bond_id,face,coupon_rate,frequency,day_count,issue_date,maturity_date,settlement_date,market_yield\n"
        "X001,100,0.05,2,ACT/365F,2022-01-01,2026-01-01,2027-01-01,0.05\n"
    )
    monkeypatch.setattr(sys, "argv", ["bondengine", "--input", str(bonds_csv)])
    rc = main()
    err = capsys.readouterr().err
    assert rc == 1
    assert "Error" in err

