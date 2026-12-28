"""CSV loading, typing and validation for the CashPilot data sets."""

from pathlib import Path
from io import BytesIO
from typing import Iterable, Mapping

import pandas as pd


AS_OF_DATE = pd.Timestamp("2026-10-31")

DATA_FILES = {
    "customers": "customers.csv",
    "invoices": "invoices.csv",
    "invoice_receipts": "invoice_receipts.csv",
    "vendors": "vendors.csv",
    "bills": "bills.csv",
    "bill_payments": "bill_payments.csv",
    "cash_movements": "cash_movements.csv",
    "opening_balance": "opening_balance.csv",
}

PRIMARY_KEYS = {
    "customers": "customer_id",
    "invoices": "invoice_id",
    "invoice_receipts": "receipt_id",
    "vendors": "vendor_id",
    "bills": "bill_id",
    "bill_payments": "payment_id",
    "cash_movements": "movement_id",
}

SCHEMAS = {
    "customers": {
        "customer_id": "text",
        "customer_name": "text",
        "industry": "text",
        "region": "text",
        "payment_terms_days": "integer",
        "risk_band": "text",
    },
    "invoices": {
        "invoice_id": "text",
        "customer_id": "text",
        "invoice_date": "date",
        "due_date": "date",
        "service_line": "text",
        "project_code": "text",
        "amount_inr": "amount",
    },
    "invoice_receipts": {
        "receipt_id": "text",
        "invoice_id": "text",
        "receipt_date": "date",
        "amount_inr": "amount",
        "channel": "text",
    },
    "vendors": {
        "vendor_id": "text",
        "vendor_name": "text",
        "category": "text",
        "cost_type": "text",
        "payment_terms_days": "integer",
    },
    "bills": {
        "bill_id": "text",
        "vendor_id": "text",
        "bill_date": "date",
        "due_date": "date",
        "cost_category": "text",
        "cost_type": "text",
        "amount_inr": "amount",
    },
    "bill_payments": {
        "payment_id": "text",
        "bill_id": "text",
        "payment_date": "date",
        "amount_inr": "amount",
    },
    "cash_movements": {
        "movement_id": "text",
        "movement_date": "date",
        "category": "text",
        "description": "text",
        "direction": "text",
        "profit_treatment": "text",
        "amount_inr": "amount",
    },
    "opening_balance": {
        "as_of_date": "date",
        "opening_cash_inr": "amount",
    },
}


class DataValidationError(ValueError):
    """Raised when an input CSV is missing, malformed or inconsistent."""


def _read_csv_bytes(content: bytes, file_name: str, name: str) -> pd.DataFrame:
    try:
        frame = pd.read_csv(BytesIO(content))
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise DataValidationError(
            f"{file_name}: Could not read CSV: {exc}"
        ) from exc

    required = list(SCHEMAS[name])
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise DataValidationError(
            f"{file_name}: Missing required columns: {', '.join(missing)}."
        )
    return frame


def _read_csv(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        raise DataValidationError(
            f"{path.name}: Missing required file for {name}."
        )
    try:
        return _read_csv_bytes(path.read_bytes(), path.name, name)
    except OSError as exc:
        raise DataValidationError(
            f"{path.name}: Could not read CSV: {exc}"
        ) from exc


def _type_column(
    frame: pd.DataFrame,
    column: str,
    type_name: str,
    file_name: str,
) -> None:
    if frame[column].isna().any():
        raise DataValidationError(
            f"{file_name}: Null values found in required column '{column}'."
        )

    if type_name == "date":
        parsed = pd.to_datetime(frame[column], errors="coerce")
        invalid = parsed.isna()
        if invalid.any():
            rows = ", ".join(str(i + 2) for i in frame.index[invalid][:5])
            raise DataValidationError(
                f"{file_name}: Invalid date in '{column}' at CSV row(s) {rows}."
            )
        frame[column] = parsed
    elif type_name == "amount":
        parsed = pd.to_numeric(frame[column], errors="coerce")
        invalid = parsed.isna() | (parsed < 0)
        if invalid.any():
            rows = ", ".join(str(i + 2) for i in frame.index[invalid][:5])
            raise DataValidationError(
                f"{file_name}: Invalid non-negative amount in '{column}' "
                f"at CSV row(s) {rows}."
            )
        frame[column] = parsed.astype("float64")
    elif type_name == "integer":
        parsed = pd.to_numeric(frame[column], errors="coerce")
        invalid = parsed.isna() | (parsed % 1 != 0)
        if invalid.any():
            rows = ", ".join(str(i + 2) for i in frame.index[invalid][:5])
            raise DataValidationError(
                f"{file_name}: Invalid integer in '{column}' "
                f"at CSV row(s) {rows}."
            )
        frame[column] = parsed.astype("int64")
    else:
        frame[column] = frame[column].astype("string")


def validate_inputs(data: Mapping[str, pd.DataFrame]) -> Mapping[str, pd.DataFrame]:
    """Validate loaded datasets, IDs and cross-file references."""
    unsupported = set(data) - set(DATA_FILES)
    if unsupported:
        raise DataValidationError(
            "Unsupported data set(s): " + ", ".join(sorted(unsupported)) + "."
        )

    missing = set(DATA_FILES) - set(data)
    if missing:
        raise DataValidationError(
            "Missing loaded data set(s): " + ", ".join(sorted(missing)) + "."
        )

    for name, frame in data.items():
        primary_key = PRIMARY_KEYS.get(name)
        if primary_key:
            duplicates = frame.loc[
                frame[primary_key].duplicated(keep=False), primary_key
            ].drop_duplicates()
            if not duplicates.empty:
                values = ", ".join(map(str, duplicates.tolist()[:5]))
                raise DataValidationError(
                    f"Duplicate IDs found in '{name}.{primary_key}': {values}"
                )

    references = (
        ("invoices", "customer_id", "customers", "customer_id"),
        ("invoice_receipts", "invoice_id", "invoices", "invoice_id"),
        ("bills", "vendor_id", "vendors", "vendor_id"),
        ("bill_payments", "bill_id", "bills", "bill_id"),
    )
    for source_name, source_key, target_name, target_key in references:
        source_ids = set(data[source_name][source_key].dropna())
        target_ids = set(data[target_name][target_key].dropna())
        orphans = sorted(source_ids - target_ids)
        if orphans:
            raise DataValidationError(
                f"Orphan keys in '{source_name}.{source_key}': "
                f"{', '.join(map(str, orphans[:5]))}"
            )

    received = (
        data["invoice_receipts"]
        .groupby("invoice_id", as_index=False)["amount_inr"]
        .sum()
    )
    overpayments = received.merge(
        data["invoices"][["invoice_id", "amount_inr"]],
        on="invoice_id",
        how="left",
        suffixes=("_received", "_invoiced"),
    )
    overpayment_count = int(
        (
            overpayments["amount_inr_received"]
            - overpayments["amount_inr_invoiced"]
        > 0.01
        ).sum()
    )
    if overpayment_count:
        raise DataValidationError(
            f"Overpayments found for {overpayment_count} invoice(s)."
        )

    paid_bills = data["bill_payments"].merge(
        data["bills"][["bill_id", "bill_date"]],
        on="bill_id",
        how="left",
        validate="many_to_one",
    )
    paid_before_issue = int(
        (paid_bills["payment_date"] < paid_bills["bill_date"]).sum()
    )
    if paid_before_issue:
        raise DataValidationError(
            f"Supplier payments dated before issue found: {paid_before_issue}"
        )

    movements = data["cash_movements"][["movement_date", "amount_inr"]]
    payments = data["bill_payments"][["payment_date", "amount_inr"]].rename(
        columns={"payment_date": "movement_date"}
    )
    matches = movements.merge(
        payments,
        on=["movement_date", "amount_inr"],
        how="inner",
    )
    if not matches.empty:
        raise DataValidationError(
            "Cash movements must not match supplier bill payments "
            "on both date and amount."
        )

    opening = data["opening_balance"]
    if len(opening) != 1:
        raise DataValidationError(
            "opening_balance.csv must contain exactly one opening cash row."
        )
    if opening.iloc[0]["as_of_date"] != pd.Timestamp("2024-10-31"):
        raise DataValidationError(
            "opening_balance.csv as_of_date must be 2024-10-31."
        )

    return data


def load_csv_data(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load and type all eight supplied source CSV files."""
    directory = Path(data_dir)
    data: dict[str, pd.DataFrame] = {}

    for name, file_name in DATA_FILES.items():
        path = directory / file_name
        frame = _read_csv(path, name)
        for column, type_name in SCHEMAS[name].items():
            _type_column(frame, column, type_name, file_name)
        data[name] = frame

    validate_inputs(data)
    return data


def load_csv_data_from_uploads(
    uploads: Mapping[str, bytes],
) -> dict[str, pd.DataFrame]:
    """Load a complete uploaded source set through the same typing and validation."""
    by_name: dict[str, bytes] = {}
    for uploaded_name, content in uploads.items():
        file_name = Path(uploaded_name.replace("\\", "/")).name
        if file_name not in DATA_FILES.values():
            raise DataValidationError(f"{file_name}: Unsupported upload.")
        if file_name in by_name:
            raise DataValidationError(f"{file_name}: Duplicate upload.")
        by_name[file_name] = content

    missing = sorted(set(DATA_FILES.values()) - set(by_name))
    if missing:
        raise DataValidationError(
            "Upload all required CSV files: " + ", ".join(missing) + "."
        )

    data: dict[str, pd.DataFrame] = {}
    names_by_file = {file_name: name for name, file_name in DATA_FILES.items()}
    for file_name in DATA_FILES.values():
        name = names_by_file[file_name]
        frame = _read_csv_bytes(by_name[file_name], file_name, name)
        for column, type_name in SCHEMAS[name].items():
            _type_column(frame, column, type_name, file_name)
        data[name] = frame

    validate_inputs(data)
    return data


def load_uploads_or_keep(
    current: dict[str, pd.DataFrame],
    uploads: Mapping[str, bytes],
) -> tuple[dict[str, pd.DataFrame], str | None]:
    """Return a fully validated replacement or retain current data on error."""
    try:
        return load_csv_data_from_uploads(uploads), None
    except DataValidationError as exc:
        return current, str(exc)


def build_quality_report(
    data: Mapping[str, pd.DataFrame],
) -> dict[str, object]:
    """Return row counts and consistency checks without altering source data."""
    validate_inputs(data)

    null_counts = {
        name: int(data[name].isna().sum().sum())
        for name in DATA_FILES
    }

    duplicate_ids: dict[str, list[str]] = {}
    for name, primary_key in PRIMARY_KEYS.items():
        duplicates = (
            data[name]
            .loc[data[name][primary_key].duplicated(keep=False), primary_key]
            .drop_duplicates()
            .tolist()
        )
        if duplicates:
            duplicate_ids[f"{name}.{primary_key}"] = list(map(str, duplicates))

    orphan_keys: dict[str, list[str]] = {}
    references = (
        ("invoices", "customer_id", "customers", "customer_id"),
        ("invoice_receipts", "invoice_id", "invoices", "invoice_id"),
        ("bills", "vendor_id", "vendors", "vendor_id"),
        ("bill_payments", "bill_id", "bills", "bill_id"),
    )
    for source_name, source_key, target_name, target_key in references:
        source_ids = set(data[source_name][source_key].dropna())
        target_ids = set(data[target_name][target_key].dropna())
        orphans = sorted(source_ids - target_ids)
        if orphans:
            orphan_keys[f"{source_name}.{source_key}"] = list(map(str, orphans))

    received = (
        data["invoice_receipts"]
        .groupby("invoice_id", as_index=False)["amount_inr"]
        .sum()
    )
    overpayments = received.merge(
        data["invoices"][["invoice_id", "amount_inr"]],
        on="invoice_id",
        how="left",
        suffixes=("_received", "_invoiced"),
    )
    overpayment_count = int(
        (
            overpayments["amount_inr_received"]
            - overpayments["amount_inr_invoiced"]
        > 0.01
        ).sum()
    )

    paid_bills = data["bill_payments"].merge(
        data["bills"][["bill_id", "bill_date"]],
        on="bill_id",
        how="left",
        validate="many_to_one",
    )
    payments_before_issue = int(
        (paid_bills["payment_date"] < paid_bills["bill_date"]).sum()
    )

    movements = data["cash_movements"][["movement_date", "amount_inr"]]
    payments = data["bill_payments"][["payment_date", "amount_inr"]].rename(
        columns={"payment_date": "movement_date"}
    )
    matches = movements.merge(
        payments,
        on=["movement_date", "amount_inr"],
        how="inner",
    )

    return {
        "as_of_date": AS_OF_DATE.strftime("%Y-%m-%d"),
        "files": {
            name: {
                "rows": int(len(data[name])),
                "columns": list(data[name].columns),
            }
            for name in DATA_FILES
        },
        "null_counts": null_counts,
        "duplicate_ids": duplicate_ids,
        "orphan_keys": orphan_keys,
        "overpayments": overpayment_count,
        "payments_before_issue": payments_before_issue,
        "cash_movements_matching_bill_payments": int(len(matches)),
    }


# Short aliases for use by later stages and applications.
load_data = load_csv_data
quality_report = build_quality_report
