# TwinLens — Digital Twin Predictive Maintenance Platform

> A hackathon-ready enterprise demo built on NASA CMAPSS FD001 turbofan engine data.
> Deployable as a Databricks App with zero ML dependencies at runtime.

---

## Overview

TwinLens transforms raw sensor data from industrial turbofan engines into an executive-grade
predictive maintenance dashboard. It features:

- **Executive View** — Fleet health heatmap, risk exposure KPIs, projected loss
- **Engineer View** — Per-engine sensor drill-down, health trend, failure probability gauge
- **Scenario Planner** — Live cost/threshold sliders with expected-loss recomputation

---

## Expected Folder Structure

```
twinlens/
├── app.py                     # Streamlit application (runtime — no ML imports)
├── prepare_data.py            # One-time preprocessing script (uses scikit-learn)
├── requirements.txt
├── app.yaml                   # Databricks Apps run config
├── README.md
├── .streamlit/
│   └── config.toml            # Dark theme + server settings
└── data/
    ├── raw/
    │   ├── train_FD001.txt    # Raw training data (not committed — add manually)
    │   ├── test_FD001.txt     # Raw test data
    │   └── RUL_FD001.txt     # Ground-truth RUL for test engines
    └── scored_dataset.csv     # Precomputed output (committed to repo)
```

> **Note:** The raw NASA CMAPSS files are not included due to size. Download from:
> https://data.nasa.gov/dataset/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6
> Place them in `data/raw/` before running `prepare_data.py`.

---

## Local Setup & Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare the scored dataset (run once)

Place the three raw files into `data/raw/`, then:

```bash
python prepare_data.py
```

This will generate `data/scored_dataset.csv` — the only file the app reads at runtime.
Commit this file so teammates do not need to rerun preprocessing.

### 3. Launch the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Databricks Apps Deployment

### Package and upload the repo

1. Zip the repository (excluding `data/raw/` if desired):

   ```bash
   zip -r twinlens.zip . --exclude "data/raw/*" --exclude ".git/*" --exclude "__pycache__/*"
   ```

2. In your Databricks workspace, navigate to **Workspace → your target folder**.

3. Click **Import** and upload `twinlens.zip`, or use the Databricks CLI:

   ```bash
   databricks workspace import twinlens.zip /Workspace/Users/<you>/twinlens --format ZIP
   ```

4. Ensure `data/scored_dataset.csv` is present in the uploaded folder
   (either committed in the repo zip or uploaded separately).

### Deploy via app.yaml

The `app.yaml` file instructs Databricks Apps how to start TwinLens:

```yaml
command: ["streamlit", "run", "app.py", "--server.port", "8501", "--server.address", "0.0.0.0"]
```

In the Databricks Apps UI:
1. Go to **Apps** in your workspace sidebar.
2. Click **Create App**.
3. Point it to the workspace folder containing this repo.
4. Databricks Apps will detect `app.yaml` and use the specified command automatically.
5. Click **Deploy**.

The app will be served at the URL provided by Databricks Apps with no additional configuration.

---

## Architecture Notes

| File | ML imports? | Purpose |
|---|---|---|
| `prepare_data.py` | Yes (scikit-learn) | One-time data pipeline |
| `app.py` | No | Runtime dashboard |
| `data/scored_dataset.csv` | — | Only data artifact at runtime |

All file paths use `pathlib.Path(__file__).parent` for relative resolution —
no hardcoded absolute paths, safe for any machine or workspace.

---

## Column Reference — scored_dataset.csv

| Column | Description |
|---|---|
| `engine_id` | Turbofan unit identifier |
| `cycle` | Operating cycle number |
| `RUL` | Remaining useful life (cycles) |
| `health_score` | 0–100 normalised health (100 = new) |
| `failure_probability` | 0–1 sigmoid-scaled failure likelihood |
| `risk_band` | Healthy / Warning / Critical |
| `top_driver_1/2` | Sensor name with highest anomaly z-score |
| `top_driver_1/2_score` | Absolute z-score vs. rolling 10-cycle window |
| `estimated_downtime_hours` | Default estimated downtime on failure |
| `cost_per_failure` | Reference cost per failure event |
| `recommended_action` | Human-readable maintenance recommendation |
| `maintenance_due_cycle` | Projected maintenance cycle |
| `fleet_utilization_pct` | Remaining cycles / expected total life × 100 |
