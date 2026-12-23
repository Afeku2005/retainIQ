"""Build customer inactivity examples from the real UCI Online Retail II orders.

Data: Chen, D. (2019). Online Retail II. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D (CC BY 4.0). Real orders from a UK online gift shop.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


TARGET_COLUMN = "no_purchase_next_90d"
HORIZON_DAYS = 90
ACTIVE_DAYS = 180
COLUMN_NAMES = {
    "InvoiceNo": "Invoice",
    "UnitPrice": "Price",
    "Customer ID": "CustomerID",
}
REQUIRED_COLUMNS = {
    "Invoice",
    "StockCode",
    "Quantity",
    "InvoiceDate",
    "Price",
    "CustomerID",
    "Country",
}


def read_orders(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Orders file not found: {path}")
    if path.suffix.lower() == ".xlsx":
        # The official workbook has one sheet per year.
        sheets = pd.read_excel(path, sheet_name=None, engine="openpyxl")
        orders = pd.concat(sheets.values(), ignore_index=True)
    else:
        orders = pd.read_csv(path, dtype={"Invoice": str, "StockCode": str})
    orders = orders.rename(columns=COLUMN_NAMES)
    missing = sorted(REQUIRED_COLUMNS - set(orders.columns))
    if missing:
        raise ValueError(f"Orders file is missing required columns: {missing}.")

    orders = orders.dropna(subset=["CustomerID"])
    # The yearly sheets overlap in December 2010, which repeats rows.
    orders = orders.drop_duplicates(subset=sorted(REQUIRED_COLUMNS)).copy()
    orders["CustomerID"] = orders["CustomerID"].astype("int64")
    orders["Invoice"] = orders["Invoice"].astype(str)
    orders["StockCode"] = orders["StockCode"].astype(str)
    orders["date"] = pd.to_datetime(orders["InvoiceDate"]).dt.normalize()
    orders["amount"] = orders["Quantity"] * orders["Price"]
    if orders.empty:
        raise ValueError("Orders file has no rows with a customer ID.")
    return orders


def _snapshot_examples(
    purchases: pd.DataFrame, returns: pd.DataFrame, snapshot: pd.Timestamp
) -> pd.DataFrame:
    """Describe recently active customers using only orders up to the snapshot."""
    past = purchases.loc[purchases["date"] <= snapshot]
    last_purchase = past.groupby("CustomerID")["date"].max()
    ids = last_purchase[
        last_purchase > snapshot - pd.Timedelta(days=ACTIVE_DAYS)
    ].index
    past = past.loc[past["CustomerID"].isin(ids)]
    past_returns = returns.loc[returns["date"] <= snapshot]

    def between(start_days: int, end_days: int = 0) -> Any:
        window = past.loc[
            (past["date"] > snapshot - pd.Timedelta(days=start_days))
            & (past["date"] <= snapshot - pd.Timedelta(days=end_days))
        ]
        return window.groupby("CustomerID")

    def fill(values: pd.Series) -> pd.Series:
        return values.reindex(ids, fill_value=0)

    by_customer = past.groupby("CustomerID")
    first_purchase = by_customer["date"].min()
    purchase_days = by_customer["date"].nunique()

    frame = pd.DataFrame(index=ids)
    frame["snapshot_date"] = snapshot
    frame["days_since_last_purchase"] = (snapshot - last_purchase.reindex(ids)).dt.days
    frame["days_since_first_purchase"] = (snapshot - first_purchase).dt.days
    frame["orders_total"] = by_customer["Invoice"].nunique()
    frame["spend_total"] = by_customer["amount"].sum()
    frame["average_order_value"] = frame["spend_total"] / frame["orders_total"]
    # Blank for one-time buyers, who have no gap between purchases yet.
    average_gap = (last_purchase.reindex(ids) - first_purchase).dt.days / (
        purchase_days - 1
    ).where(purchase_days > 1)
    frame["average_days_between_purchases"] = average_gap
    frame["overdue_ratio"] = frame["days_since_last_purchase"] / average_gap
    frame["orders_last_90d"] = fill(between(90)["Invoice"].nunique())
    frame["orders_previous_90d"] = fill(between(180, 90)["Invoice"].nunique())
    frame["order_change"] = frame["orders_last_90d"] - frame["orders_previous_90d"]
    frame["spend_last_90d"] = fill(between(90)["amount"].sum())
    frame["products_last_90d"] = fill(between(90)["StockCode"].nunique())
    frame["returns_total"] = fill(
        past_returns.groupby("CustomerID")["Invoice"].nunique()
    )
    frame["is_uk"] = (by_customer["Country"].last() == "United Kingdom").astype("int8")

    future = purchases.loc[
        (purchases["date"] > snapshot)
        & (purchases["date"] <= snapshot + pd.Timedelta(days=HORIZON_DAYS)),
        "CustomerID",
    ]
    frame[TARGET_COLUMN] = (~frame.index.isin(future)).astype("int8")
    return frame.rename_axis("customer_id").reset_index()


def build_dataset(orders_path: Path, output_path: Path) -> dict[str, Any]:
    orders = read_orders(orders_path)
    is_return = orders["Invoice"].str.upper().str.startswith("C")
    purchases = orders.loc[
        ~is_return & (orders["Quantity"] > 0) & (orders["Price"] > 0)
    ]
    returns = orders.loc[is_return]

    # Leave enough history before the first snapshot and a full window after the last.
    snapshots = pd.date_range(
        purchases["date"].min() + pd.Timedelta(days=ACTIVE_DAYS),
        purchases["date"].max() - pd.Timedelta(days=HORIZON_DAYS),
        freq="MS",
    )
    if len(snapshots) == 0:
        raise ValueError(
            f"Orders must cover at least {ACTIVE_DAYS + HORIZON_DAYS} days "
            "plus one month."
        )
    result = pd.concat(
        [_snapshot_examples(purchases, returns, snapshot) for snapshot in snapshots],
        ignore_index=True,
    ).replace([np.inf, -np.inf], np.nan)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return {
        "rows": len(result),
        "customers": int(result["customer_id"].nunique()),
        "snapshots": len(snapshots),
        "snapshot_start": snapshots[0].date().isoformat(),
        "snapshot_end": snapshots[-1].date().isoformat(),
        "positive_rate": float(result[TARGET_COLUMN].mean()),
        "target": TARGET_COLUMN,
        "output": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--orders", type=Path, default=Path("data/raw/online_retail_II.xlsx")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/processed/online-retail.csv")
    )
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.orders, args.output), indent=2))


if __name__ == "__main__":
    main()
