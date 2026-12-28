"""Presentation formatting shared by the dashboard and report."""

import pandas as pd


def format_inr(value: float) -> str:
    return f"INR {float(value):,.2f}"


def format_month(period: str) -> str:
    return pd.Period(period, freq="M").strftime("%B %Y")


def format_date(value: str) -> str:
    date = pd.Timestamp(value)
    return f"{date.strftime('%B')} {date.day}, {date.year}"
