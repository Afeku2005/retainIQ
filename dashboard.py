"""Run a local browser demo of the RetainIQ churn pipeline."""

from __future__ import annotations

import argparse
import json
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import roc_auc_score

from churn_pipeline import generate_demo, score, train
from prepare_online_retail import HORIZON_DAYS, TARGET_COLUMN


REAL_DATA_PATH = Path("data/processed/online-retail.csv")


PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>RetainIQ | Churn demo</title>
  <style>
    :root { color-scheme: light; font-family: "Segoe UI", system-ui, sans-serif; color: #172033; background: #f4f7fb; }
    * { box-sizing: border-box; }
    body { margin: 0; }
    header { background: #101b35; color: white; padding: 22px max(24px, calc((100% - 1100px) / 2)); }
    header strong { font-size: 20px; letter-spacing: .3px; }
    main { max-width: 1100px; margin: 36px auto; padding: 0 24px 48px; }
    h1 { margin: 0 0 10px; font-size: clamp(28px, 4vw, 40px); }
    p { line-height: 1.55; color: #536078; }
    .intro { margin-bottom: 24px; }
    .warning { border: 1px solid #f0ce74; border-left: 5px solid #e6a700; background: #fff9e7; border-radius: 8px; padding: 14px 16px; color: #664b00; }
    button { border: 0; border-radius: 8px; background: #315ee7; color: white; font-size: 16px; font-weight: 650; padding: 13px 18px; cursor: pointer; }
    button.secondary { background: #5b6780; }
    button:hover { background: #234bc7; }
    button:disabled { opacity: .65; cursor: wait; }
    #status { min-height: 26px; margin: 14px 0; color: #536078; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); gap: 14px; margin: 20px 0; }
    .card, section { background: white; border: 1px solid #e1e7f0; border-radius: 12px; box-shadow: 0 3px 12px #1828480b; }
    .card { padding: 17px; }
    .card span { display: block; color: #65718a; font-size: 13px; }
    .card strong { display: block; margin-top: 7px; font-size: 25px; }
    section { margin-top: 20px; padding: 20px; }
    h2 { font-size: 19px; margin: 0 0 12px; }
    ol { margin: 0; padding-left: 22px; color: #536078; line-height: 1.8; }
    .table-wrap { overflow-x: auto; }
    table { border-collapse: collapse; width: 100%; min-width: 580px; }
    th, td { padding: 11px 12px; text-align: left; border-bottom: 1px solid #e8edf4; }
    th { color: #5e6b82; font-size: 12px; text-transform: uppercase; letter-spacing: .05em; }
    td { font-variant-numeric: tabular-nums; }
    .pill { display: inline-block; border-radius: 99px; padding: 4px 9px; font-size: 12px; font-weight: 650; background: #edf1f8; }
    .pill.yes { color: #a12a27; background: #ffeded; }
    .hidden { display: none; }
    footer { color: #778197; font-size: 13px; margin-top: 28px; }
  </style>
</head>
<body>
  <header><strong>RetainIQ</strong> <span style="color:#b9c6e4"> / local churn pipeline demo</span></header>
  <main>
    <div class="intro">
      <h1>See the churn pipeline in action</h1>
      <p>Run the same generate → train → evaluate → score flow from the Python pipeline.</p>
    </div>
    <div class="warning"><strong>Demo only.</strong> The real-data demo uses public orders from a UK online gift shop
      (2009–2011); the synthetic demo makes up customers. Neither uses your customer files, so do not base
      decisions about your customers on them.</div>
    <p><button id="run-real" data-endpoint="/api/run-real-demo">Run real-data demo</button>
      <button id="run" class="secondary" data-endpoint="/api/run-demo">Run synthetic demo</button></p>
    <div id="status" role="status" aria-live="polite">Ready. Choose a demo to run.</div>
    <div id="results" class="hidden">
      <div class="grid">
        <div class="card"><span>Holdout ROC-AUC</span><strong id="auc">—</strong></div>
        <div class="card"><span>Average precision</span><strong id="ap">—</strong></div>
        <div class="card"><span>Share of leavers caught</span><strong id="recall">—</strong></div>
        <div class="card"><span>Flagged customers who left</span><strong id="precision">—</strong></div>
        <div class="card"><span>Better than random by</span><strong id="lift">—</strong></div>
        <div class="card"><span>Holdout rows</span><strong id="rows">—</strong></div>
      </div>
      <section>
        <h2>What happened</h2>
        <ol id="steps"></ol>
        <p id="interpretation"></p>
      </section>
      <section>
        <h2 id="sample-title"></h2>
        <p id="sample-note"></p>
        <div class="table-wrap">
          <table>
            <thead><tr id="columns"></tr></thead>
            <tbody id="sample"></tbody>
          </table>
        </div>
      </section>
    </div>
    <footer>Runs on this computer at 127.0.0.1. No customer data is uploaded or transmitted.</footer>
  </main>
  <script>
    const buttons = document.querySelectorAll("button");
    const status = document.querySelector("#status");
    const results = document.querySelector("#results");
    const percent = value => `${(value * 100).toFixed(1)}%`;
    const run = async endpoint => {
      buttons.forEach(button => button.disabled = true);
      results.classList.add("hidden");
      status.textContent = "Training, evaluating, and scoring….";
      try {
        const response = await fetch(endpoint, { method: "POST" });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "The demo could not complete.");
        const m = result.metrics;
        document.querySelector("#auc").textContent = m.roc_auc.toFixed(3);
        document.querySelector("#ap").textContent = m.average_precision.toFixed(3);
        document.querySelector("#recall").textContent = percent(m.recall);
        document.querySelector("#precision").textContent = percent(m.precision);
        document.querySelector("#lift").textContent = `${m.lift.toFixed(1)}×`;
        document.querySelector("#rows").textContent = m.test_rows.toLocaleString();
        document.querySelector("#interpretation").textContent = result.interpretation;
        document.querySelector("#sample-title").textContent = result.sample_title;
        document.querySelector("#sample-note").textContent = result.sample_note;
        document.querySelector("#steps").replaceChildren(...result.steps.map(step => {
          const item = document.createElement("li");
          item.textContent = step;
          return item;
        }));
        document.querySelector("#columns").replaceChildren(...result.columns.map(name => {
          const cell = document.createElement("th");
          cell.textContent = name;
          return cell;
        }));
        document.querySelector("#sample").replaceChildren(...result.sample.map(customer => {
          const pill = document.createElement("span");
          pill.className = `pill${customer.high_risk ? " yes" : ""}`;
          pill.textContent = customer.high_risk ? "Yes" : "No";
          const row = document.createElement("tr");
          const values = [
            customer.customer_id,
            ...(customer.details || []),
            percent(customer.churn_probability),
            pill,
            customer.outcome
          ];
          for (const value of values) {
            const cell = document.createElement("td");
            cell.append(value);
            row.append(cell);
          }
          return row;
        }));
        results.classList.remove("hidden");
        status.textContent = "Demo complete. Temporary files were removed.";
      } catch (error) {
        status.textContent = `Error: ${error.message}`;
      } finally {
        buttons.forEach(button => button.disabled = false);
      }
    };
    buttons.forEach(button => button.addEventListener("click", () => run(button.dataset.endpoint)));
  </script>
</body>
</html>
"""


def run_demo() -> dict[str, Any]:
    """Run the existing pipeline entirely in a temporary directory."""
    with tempfile.TemporaryDirectory(prefix="retiniq-demo-") as directory:
        root = Path(directory)
        data_path = root / "demo_customers.csv"
        model_path = root / "demo_model.joblib"
        scoring_path = root / "customers_to_score.csv"
        output_path = root / "scores.csv"

        generate_demo(data_path)
        metrics = train(data_path, "churn", model_path, id_column="customer_id")
        demo_data = pd.read_csv(data_path)
        to_score = demo_data.drop(columns="churn").head(12)
        to_score.to_csv(scoring_path, index=False)
        score(scoring_path, model_path, output_path)
        predictions = pd.read_csv(output_path)
        sample = [
            {
                "customer_id": str(customer_id),
                "churn_probability": float(probability),
                "high_risk": bool(high_risk),
                "outcome": "Canceled" if actual else "Stayed",
            }
            for customer_id, probability, high_risk, actual in zip(
                to_score["customer_id"],
                predictions["churn_probability"],
                predictions["high_risk"],
                demo_data.loc[to_score.index, "churn"],
                strict=True,
            )
        ]
        return {
            "metrics": metrics,
            "sample": sample,
            "columns": [
                "Demo customer",
                "Churn probability",
                "High risk (top 10%)",
                "Synthetic outcome",
            ],
            "sample_title": "Example scored customers",
            "sample_note": "These rows illustrate the output format. Some were used in training, "
            "so judge the model by the holdout metrics instead.",
            "steps": [
                "Generated synthetic customer history.",
                "Split it into training and holdout sets.",
                "Compared two model types on the training data, then evaluated the better "
                "one on the holdout.",
                "Scored a small sample to demonstrate the output format.",
            ],
            "interpretation": (
                f"Selected model: {metrics['selected_model'].replace('_', ' ')}. "
                f"In the holdout, {metrics['test_positive_rate']:.1%} of customers cancelled. "
                "This is a software demonstration, not a usable model."
            ),
        }


def run_real_demo(data_path: Path = REAL_DATA_PATH, sample_size: int = 12) -> dict[str, Any]:
    """Train on real past orders and score customers from the latest unseen month."""
    if not data_path.is_file():
        raise ValueError(
            "The real dataset is not prepared yet. Follow 'Real-data demo' in README.md."
        )
    with tempfile.TemporaryDirectory(prefix="retainiq-real-demo-") as directory:
        root = Path(directory)
        metrics = train(
            data_path,
            TARGET_COLUMN,
            root / "model.joblib",
            id_column="customer_id",
            date_column="snapshot_date",
            gap_days=HORIZON_DAYS,
        )
        data = pd.read_csv(data_path)
        holdout = data.loc[
            pd.to_datetime(data["snapshot_date"], utc=True)
            >= pd.Timestamp(metrics["test_period_start"])
        ]
        latest_date = data["snapshot_date"].max()
        latest = data.loc[data["snapshot_date"] == latest_date].reset_index(drop=True)
        latest.drop(columns=TARGET_COLUMN).to_csv(root / "latest.csv", index=False)
        score(root / "latest.csv", root / "model.joblib", root / "scores.csv")
        scores = pd.read_csv(root / "scores.csv")

    recency_auc = roc_auc_score(
        holdout[TARGET_COLUMN], holdout["days_since_last_purchase"]
    )
    # Evenly spaced ranks, so the table shows low-risk customers as well.
    ranked = scores.sort_values("risk_rank").index
    step = max(1, len(ranked) // sample_size)
    sample = [
        {
            "customer_id": str(latest.loc[row, "customer_id"]),
            "details": [
                f"{scores.loc[row, 'risk_rank']} of {len(scores)}",
                str(latest.loc[row, "orders_total"]),
                f"{latest.loc[row, 'days_since_last_purchase']} days ago",
            ],
            "churn_probability": float(scores.loc[row, f"{TARGET_COLUMN}_probability"]),
            "high_risk": bool(scores.loc[row, "high_risk"]),
            "outcome": "Did not return"
            if latest.loc[row, TARGET_COLUMN]
            else "Bought again",
        }
        for row in ranked[::step][:sample_size]
    ]
    return {
        "metrics": metrics,
        "recency_rule_roc_auc": float(recency_auc),
        "sample": sample,
        "columns": [
            "Customer",
            "Risk rank",
            "Orders",
            "Last purchase",
            "Chance of not returning",
            "High risk (top 10%)",
            "What really happened",
        ],
        "sample_title": f"Real customers scored as of {latest_date}",
        "sample_note": "A spread from highest to lowest risk. These rows were not used "
        f"in training, and the last column shows the {HORIZON_DAYS} days that followed.",
        "steps": [
            f"Loaded {len(data):,} monthly records for {data['customer_id'].nunique():,} "
            "real customers of a UK online gift shop.",
            f"Trained on earlier months, leaving a {HORIZON_DAYS}-day gap before the test months.",
            "Compared two model types on the training months and kept the better one.",
            f"Tested it on later months: who buys nothing in the next {HORIZON_DAYS} days?",
        ],
        "interpretation": (
            f"Selected model: {metrics['selected_model'].replace('_', ' ')}. "
            f"In the test months, {metrics['test_positive_rate']:.1%} of customers did not "
            f"return within {HORIZON_DAYS} days. ROC-AUC is {metrics['roc_auc']:.3f}, versus "
            f"{recency_auc:.3f} for simply ranking by time since last purchase and 0.5 for "
            "guessing. Data: Chen (2019), Online Retail II, UCI, CC BY 4.0."
        ),
    }


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/api/health":
            self._send_json(200, {"status": "ok"})
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        demos = {"/api/run-demo": run_demo, "/api/run-real-demo": run_real_demo}
        if self.path not in demos:
            self._send_json(404, {"error": "Not found"})
            return
        try:
            result = demos[self.path]()
        except (OSError, ValueError, RuntimeError) as error:
            self._send_json(500, {"error": str(error)})
            return
        self._send_json(200, result)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[dashboard] {self.address_string()} - {format % args}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch the local RetainIQ churn demo dashboard."
    )
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 0 < args.port < 65536:
        parser.error("--port must be between 1 and 65535.")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), DashboardHandler)
    print(f"RetainIQ demo running at http://127.0.0.1:{args.port}")
    print("Localhost only. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping RetainIQ demo.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
