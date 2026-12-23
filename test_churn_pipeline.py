import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from churn_pipeline import (
    build_model,
    chronological_folds,
    flag_highest_risk,
    generate_demo,
    normalize_target,
    score,
    train,
)
from dashboard import run_demo, run_real_demo
from prepare_online_retail import build_dataset as build_online_retail_dataset
from prepare_order_inactivity import build_dataset
from prepare_subscription_churn import build_dataset as build_subscription_churn_dataset


class ChurnPipelineTests(unittest.TestCase):
    def test_dashboard_demo_returns_metrics_and_synthetic_scores(self) -> None:
        result = run_demo()
        self.assertIn("roc_auc", result["metrics"])
        self.assertEqual(len(result["sample"]), 12)
        self.assertTrue(
            all(0 <= row["churn_probability"] <= 1 for row in result["sample"])
        )

    def test_real_data_demo_explains_how_to_prepare_missing_data(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(ValueError, "README"):
                run_real_demo(Path(temporary_directory) / "missing.csv")

    def test_subscription_builder_uses_point_in_time_status_and_30_day_label(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            snapshots_path = root / "snapshot_dates.csv"
            subscriptions_path = root / "subscriptions.csv"
            history_path = root / "status_history.csv"
            output_path = root / "training.csv"

            pd.DataFrame(
                {
                    "snapshot_date": ["2025-01-01", "2025-02-01"],
                    "label_window_end": ["2025-01-31", "2025-03-03"],
                    "label_complete": [True, False],
                }
            ).to_csv(snapshots_path, index=False)
            pd.DataFrame(
                {
                    "customer_id": ["C1", "C2", "C3", "C4"],
                    "subscription_start_date": [
                        "2024-12-01",
                        "2024-12-01",
                        "2024-11-01",
                        "2024-10-01",
                    ],
                }
            ).to_csv(subscriptions_path, index=False)
            pd.DataFrame(
                {
                    "customer_id": [
                        "C1",
                        "C1",
                        "C2",
                        "C2",
                        "C3",
                        "C3",
                        "C4",
                        "C4",
                        "C4",
                    ],
                    "event_date": [
                        "2024-12-01",
                        "2025-01-15",
                        "2024-12-01",
                        "2025-02-10",
                        "2024-11-01",
                        "2024-12-15",
                        "2024-10-01",
                        "2024-12-20",
                        "2025-01-31",
                    ],
                    "event_type": [
                        "started",
                        "cancelled",
                        "started",
                        "cancelled",
                        "started",
                        "cancelled",
                        "started",
                        "paused",
                        "cancelled",
                    ],
                    "status_after": [
                        "active",
                        "cancelled",
                        "active",
                        "cancelled",
                        "active",
                        "cancelled",
                        "active",
                        "paused",
                        "cancelled",
                    ],
                }
            ).to_csv(history_path, index=False)

            summary = build_subscription_churn_dataset(
                snapshots_path,
                subscriptions_path,
                history_path,
                output_path,
            )
            training = pd.read_csv(output_path).set_index("customer_id")
            self.assertEqual(summary["excluded_incomplete_snapshots"], 1)
            self.assertEqual(summary["rows"], 3)
            self.assertEqual(training["churn_next_30d"].to_dict(), {
                "C1": 1,
                "C2": 0,
                "C4": 1,
            })
            self.assertEqual(training.loc["C4", "status_at_snapshot"], "paused")
            self.assertEqual(training.loc["C4", "paused_events_before"], 1)
            self.assertNotIn("current_status", training.columns)
            self.assertEqual(training.loc["C4", "days_since_last_pause"], 12)
            self.assertTrue(pd.isna(training.loc["C1", "days_since_last_pause"]))
            self.assertEqual(training.loc["C4", "days_in_current_status"], 12)
            self.assertEqual(training.loc["C1", "days_in_current_status"], 31)

    def test_order_builder_creates_privacy_minimized_future_proxy_label(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            customers_path = root / "customers.csv"
            orders_path = root / "orders.csv"
            output_path = root / "proxy.csv"
            customer_ids = [f"C{index}" for index in range(1, 11)]
            pd.DataFrame(
                {
                    "customer_id": customer_ids,
                    "name": [f"Private Name {index}" for index in range(10)],
                    "email": [f"person{index}@example.test" for index in range(10)],
                    "phone": [f"555{index:07}" for index in range(10)],
                    "signup_date": ["2025-01-01"] * 10,
                    "segment": ["A", "B"] * 5,
                    "city": ["City1", "City2"] * 5,
                    "country": ["X", "Y"] * 5,
                }
            ).to_csv(customers_path, index=False)
            order_customer_ids = [
                "C1",
                "C2",
                "C3",
                "C4",
                "C5",
                "C1",
                "C2",
                "C3",
                "C4",
                "C5",
            ]
            pd.DataFrame(
                {
                    "customer_id": order_customer_ids,
                    "date": [
                        "2026-06-10",
                        "2026-06-10",
                        "2026-06-10",
                        "2026-06-10",
                        "2026-06-10",
                        "2026-07-30",
                        "2026-07-30",
                        "2026-07-30",
                        "2026-07-30",
                        "2026-07-30",
                    ],
                    "product": ["P1"] * 5 + ["P2"] * 5,
                    "quantity": [1] * 10,
                    "total": [10] * 5 + [20] * 5,
                }
            ).to_csv(orders_path, index=False)

            summary = build_dataset(
                customers_path, orders_path, output_path, "2026-06-30", 30
            )
            proxy = pd.read_csv(output_path)
            self.assertEqual(summary["customers_with_no_order_record"], 5)
            self.assertEqual(
                proxy["no_order_record_next_30d_proxy"].tolist(), [0] * 5 + [1] * 5
            )
            self.assertEqual(proxy.loc[0, "orders_prior_30d"], 1)
            self.assertEqual(proxy.loc[0, "orders_prior_90d"], 1)
            self.assertNotIn("name", proxy.columns)
            self.assertNotIn("email", proxy.columns)
            self.assertNotIn("phone", proxy.columns)

            model_path = root / "proxy_model.joblib"
            customers_to_score = root / "customers_to_score.csv"
            scores_path = root / "scores.csv"
            train(
                output_path,
                "no_order_record_next_30d_proxy",
                model_path,
                "customer_id",
            )
            proxy.drop(columns="no_order_record_next_30d_proxy").to_csv(
                customers_to_score, index=False
            )
            score(customers_to_score, model_path, scores_path)
            scores = pd.read_csv(scores_path)
            self.assertIn(
                "no_order_record_next_30d_proxy_probability", scores.columns
            )
            self.assertNotIn("churn_probability", scores.columns)

    def test_normalize_target_maps_common_labels_and_rejects_unknown(self) -> None:
        result = normalize_target(pd.Series(["No", "YES", "retained", "cancelled"]))
        self.assertEqual(result.tolist(), [0, 1, 0, 1])
        with self.assertRaisesRegex(ValueError, "unrecognized values"):
            normalize_target(pd.Series(["maybe"]))

    def test_demo_train_and_score_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            training_data = root / "customers.csv"
            model_path = root / "model.joblib"
            scoring_data = root / "new_customers.csv"
            output_path = root / "scores.csv"

            generate_demo(training_data, rows=300, random_state=12)
            metrics = train(training_data, "churn", model_path, "customer_id")
            self.assertTrue(model_path.is_file())
            self.assertGreaterEqual(metrics["roc_auc"], 0)
            self.assertLessEqual(metrics["roc_auc"], 1)
            self.assertIn("positive_rate", metrics)
            self.assertIn("average_precision_baseline", metrics)
            self.assertIn("positive", metrics["classification_report"])

            customers = pd.read_csv(training_data).drop(columns="churn").head(15)
            customers.to_csv(scoring_data, index=False)
            self.assertEqual(score(scoring_data, model_path, output_path), 15)

            scores = pd.read_csv(output_path)
            self.assertEqual(len(scores), 15)
            self.assertIn("churn_probability", scores.columns)
            self.assertEqual(sorted(scores["risk_rank"]), list(range(1, 16)))
            self.assertEqual(scores["high_risk"].sum(), 2)
            self.assertEqual(
                scores.loc[scores["high_risk"], "risk_rank"].max(), 2
            )
            self.assertTrue(scores["churn_probability"].between(0, 1).all())

    def test_score_reports_feature_schema_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            training_data = root / "customers.csv"
            model_path = root / "model.joblib"
            bad_data = root / "bad.csv"
            generate_demo(training_data, rows=200, random_state=5)
            train(training_data, "churn", model_path, "customer_id")
            pd.DataFrame({"customer_id": ["C1"], "tenure_months": [12]}).to_csv(
                bad_data, index=False
            )
            with self.assertRaisesRegex(ValueError, "do not match training"):
                score(bad_data, model_path, root / "scores.csv")

    def test_date_column_uses_chronological_holdout_and_is_not_a_feature(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            training_data = root / "customers.csv"
            model_path = root / "model.joblib"
            scoring_data = root / "new_customers.csv"
            output_path = root / "scores.csv"

            generate_demo(training_data, rows=300, random_state=12)
            data = pd.read_csv(training_data)
            data["snapshot_date"] = pd.date_range(
                "2025-01-01", periods=30, freq="D"
            ).repeat(10)
            data["churn"] = [index % 2 for index in range(len(data))]
            data.to_csv(training_data, index=False)

            metrics = train(
                training_data,
                "churn",
                model_path,
                "customer_id",
                date_column="snapshot_date",
            )
            self.assertEqual(metrics["validation_strategy"], "chronological")
            self.assertEqual(metrics["test_period_start"], "2025-01-25T00:00:00+00:00")
            self.assertEqual(metrics["test_rows"], 60)

            customers = data.drop(columns="churn").tail(10)
            customers.to_csv(scoring_data, index=False)
            self.assertEqual(score(scoring_data, model_path, output_path), 10)
            self.assertTrue(
                pd.read_csv(output_path)["churn_probability"].between(0, 1).all()
            )

    def test_flag_highest_risk_limits_group_size_even_with_ties(self) -> None:
        flags = flag_highest_risk(np.array([0.1, 0.9, 0.5, 0.2, 0.3]), 0.4)
        self.assertEqual(flags.tolist(), [False, True, True, False, False])
        self.assertEqual(flag_highest_risk(np.full(100, 0.5), 0.1).sum(), 10)

    def test_missing_values_are_not_treated_as_typical_values(self) -> None:
        # Customers with no value churn; customers with any value stay.
        values = pd.DataFrame({"days_since": [np.nan] * 50 + list(range(50))})
        target = pd.Series([1] * 50 + [0] * 50)
        for name in ("logistic_regression", "gradient_boosting"):
            with self.subTest(model=name):
                model = build_model(values, name).fit(values, target)
                blank, median = model.predict_proba(
                    pd.DataFrame({"days_since": [np.nan, 24.5]})
                )[:, 1]
                self.assertGreater(blank, 0.8)
                self.assertLess(median, 0.2)

    def test_probabilities_match_the_actual_churn_rate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            generate_demo(root / "customers.csv", rows=4000, random_state=3)
            metrics = train(
                root / "customers.csv", "churn", root / "model.joblib", "customer_id"
            )
            self.assertAlmostEqual(
                metrics["mean_predicted_probability"],
                metrics["test_positive_rate"],
                delta=0.04,
            )
            self.assertAlmostEqual(metrics["predicted_positive_rate"], 0.1, delta=0.01)
            self.assertGreater(metrics["lift"], 1)
            self.assertEqual(
                set(metrics["model_comparison"]),
                {"logistic_regression", "gradient_boosting"},
            )
            self.assertIn(metrics["selected_model"], metrics["model_comparison"])

    def test_chronological_folds_always_validate_on_later_dates(self) -> None:
        dates = pd.Series(pd.date_range("2025-01-01", periods=8, freq="MS").repeat(4))
        target = pd.Series([0, 1] * 16)
        folds = chronological_folds(dates, target)
        self.assertEqual(len(folds), 3)
        for train_rows, validation_rows in folds:
            self.assertLess(
                dates.iloc[train_rows].max(), dates.iloc[validation_rows].min()
            )

    def test_score_rejects_models_saved_by_the_old_version(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            generate_demo(root / "customers.csv", rows=200)
            train(root / "customers.csv", "churn", root / "model.joblib", "customer_id")
            artifact = joblib.load(root / "model.joblib")
            del artifact["flag_rate"]
            joblib.dump(artifact, root / "model.joblib")
            with self.assertRaisesRegex(ValueError, "[Rr]etrain"):
                score(root / "customers.csv", root / "model.joblib", root / "out.csv")

    def test_flag_rate_must_be_a_valid_share(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            generate_demo(root / "customers.csv", rows=200)
            with self.assertRaisesRegex(ValueError, "flag_rate"):
                train(
                    root / "customers.csv",
                    "churn",
                    root / "model.joblib",
                    "customer_id",
                    flag_rate=0,
                )

    def test_gap_keeps_overlapping_outcomes_out_of_training(self) -> None:
        dates = pd.Series(pd.date_range("2025-01-01", periods=12, freq="MS").repeat(4))
        target = pd.Series([0, 1] * 24)
        folds = chronological_folds(dates, target, gap_days=90)
        self.assertTrue(folds)
        for train_rows, validation_rows in folds:
            gap = dates.iloc[validation_rows].min() - dates.iloc[train_rows].max()
            self.assertGreaterEqual(gap.days, 90)

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "data.csv"
            pd.DataFrame({"date": dates, "x": range(48), "churn": target}).to_csv(
                path, index=False
            )
            metrics = train(
                path, "churn", path.with_suffix(".joblib"), date_column="date", gap_days=90
            )
            # Holdout starts 2025-10-01, so training stops at 2025-07-01 (92 days).
            self.assertEqual(metrics["train_rows"], 28)

    def test_online_retail_features_ignore_orders_after_the_snapshot(self) -> None:
        orders = [
            # invoice, product, quantity, date, price, customer
            ("1", "A", 2, "2010-01-01", 5.0, 1),
            ("2", "B", 1, "2010-06-21", 10.0, 1),
            ("2", "B", 1, "2010-06-21", 10.0, 1),  # repeated row
            ("C3", "B", -1, "2010-06-25", 10.0, 1),  # return, not a purchase
            ("4", "A", 1, "2010-09-29", 99.0, 1),  # day 90: inside the window
            ("5", "A", 1, "2010-06-01", 3.0, 2),
            ("6", "A", 1, "2010-09-30", 3.0, 2),  # day 91: too late
            ("7", "A", 1, "2010-06-01", 3.0, None),
            ("8", "A", 1, "2010-01-01", 3.0, 3),  # inactive for over 180 days
        ]
        data = pd.DataFrame(
            orders,
            columns=["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "Customer ID"],
        ).assign(Country="United Kingdom")
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"])
            with pd.ExcelWriter(root / "orders.xlsx") as workbook:
                data.iloc[:4].to_excel(workbook, sheet_name="Year 1", index=False)
                data.iloc[4:].to_excel(workbook, sheet_name="Year 2", index=False)
            summary = build_online_retail_dataset(root / "orders.xlsx", root / "out.csv")
            result = pd.read_csv(root / "out.csv").set_index("customer_id")
        self.assertEqual(summary["snapshots"], 1)
        self.assertEqual(result["snapshot_date"].unique().tolist(), ["2010-07-01"])
        self.assertEqual(sorted(result.index), [1, 2])
        self.assertEqual(result["no_purchase_next_90d"].to_dict(), {1: 0, 2: 1})
        self.assertEqual(result.loc[1, "days_since_last_purchase"], 10)
        self.assertEqual(result.loc[1, "orders_total"], 2)
        self.assertEqual(result.loc[1, "spend_total"], 20)
        self.assertEqual(result.loc[1, "returns_total"], 1)
        self.assertTrue(pd.isna(result.loc[2, "average_days_between_purchases"]))


if __name__ == "__main__":
    unittest.main()
