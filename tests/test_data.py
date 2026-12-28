from pathlib import Path

import pandas as pd
import pytest

from src.data import (
    DATA_FILES,
    DataValidationError,
    build_quality_report,
    load_csv_data,
    validate_inputs,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def test_supplied_csvs_load_and_validate():
    data = load_csv_data(DATA_DIR)

    assert set(data) == set(DATA_FILES)
    assert len(data["customers"]) == 24
    assert len(data["invoices"]) == 427
    assert len(data["invoice_receipts"]) == 522
    assert len(data["vendors"]) == 12
    assert len(data["bills"]) == 260
    assert len(data["bill_payments"]) == 246
    assert len(data["cash_movements"]) == 151
    assert len(data["opening_balance"]) == 1


def test_supplied_data_quality_report_is_clean():
    data = load_csv_data(DATA_DIR)
    report = build_quality_report(data)

    assert report["as_of_date"] == "2026-10-31"
    assert report["files"]["customers"]["rows"] == 24
    assert report["null_counts"] == {
        name: 0 for name in DATA_FILES
    }
    assert report["duplicate_ids"] == {}
    assert report["orphan_keys"] == {}
    assert report["overpayments"] == 0
    assert report["payments_before_issue"] == 0
    assert report["cash_movements_matching_bill_payments"] == 0


def test_broken_csv_has_readable_error(tmp_path):
    broken = tmp_path / "customers.csv"
    broken.write_text(
        "customer_id,customer_name\nC001,Test Customer\n",
        encoding="utf-8",
    )

    with pytest.raises(DataValidationError, match=r"customers\.csv.*Missing required columns"):
        load_csv_data(tmp_path)


def test_duplicate_invoice_ids_are_rejected(tmp_path):
    for name in DATA_FILES:
        source = DATA_DIR / DATA_FILES[name]
        target = tmp_path / DATA_FILES[name]
        pd.read_csv(source).to_csv(target, index=False)

    invoices = pd.read_csv(tmp_path / "invoices.csv")
    invoices = pd.concat([invoices, invoices.iloc[[0]]], ignore_index=True)
    invoices.to_csv(tmp_path / "invoices.csv", index=False)

    with pytest.raises(DataValidationError, match=r"Duplicate IDs.*invoice_id"):
        load_csv_data(tmp_path)


def test_validate_inputs_rejects_unknown_names():
    data = {"unexpected": pd.DataFrame()}

    with pytest.raises(DataValidationError, match="Unsupported data set"):
        validate_inputs(data)
