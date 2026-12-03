import csv
import bondengine


def test_package_imports():
    assert bondengine.__version__


def test_sample_data_parses():
    with open("data/sample/bonds.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 4
