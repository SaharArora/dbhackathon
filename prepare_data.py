"""
TwinLens — prepare_data.py
Precomputes scored_dataset.csv from NASA CMAPSS FD001 raw files.
Run once before launching the app:
    python prepare_data.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUT_FILE = BASE_DIR / "data" / "scored_dataset.csv"

COLUMNS = [
    "engine_id", "cycle",
    "op_setting_1", "op_setting_2", "op_setting_3",
    "sensor_1", "sensor_2", "sensor_3", "sensor_4", "sensor_5",
    "sensor_6", "sensor_7", "sensor_8", "sensor_9", "sensor_10",
    "sensor_11", "sensor_12", "sensor_13", "sensor_14", "sensor_15",
    "sensor_16", "sensor_17", "sensor_18", "sensor_19", "sensor_20",
    "sensor_21",
]

SENSOR_COLS = [c for c in COLUMNS if c.startswith("sensor_")]
FEATURE_COLS = [c for c in COLUMNS if c not in ("engine_id", "cycle")]

# Risk thresholds
HEALTHY_MAX = 0.33
WARNING_MAX = 0.66

# Default cost / downtime per engine (for reference column only)
COST_PER_FAILURE_DEFAULT = 250_000
DOWNTIME_HOURS_DEFAULT = 72.0

ROLLING_WINDOW = 10


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_txt(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    return df


def add_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Attach true RUL to training data."""
    max_cycles = df.groupby("engine_id")["cycle"].max().rename("max_cycle")
    df = df.join(max_cycles, on="engine_id")
    df["RUL"] = df["max_cycle"] - df["cycle"]
    return df.drop(columns=["max_cycle"])


def clip_rul(rul: pd.Series, max_rul: int = 125) -> pd.Series:
    """Piece-wise linear RUL clipping (standard for CMAPSS)."""
    return rul.clip(upper=max_rul)


def compute_top_drivers(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each engine-cycle row compute the two sensor features with the
    largest absolute z-score relative to a rolling window of the previous
    ROLLING_WINDOW cycles (or all prior cycles if fewer available).
    """
    driver1_name, driver2_name = [], []
    driver1_score, driver2_score = [], []

    for eng_id, grp in df.groupby("engine_id", sort=False):
        grp = grp.sort_values("cycle").reset_index(drop=True)
        sensors = grp[SENSOR_COLS].values
        n = len(grp)

        for i in range(n):
            start = max(0, i - ROLLING_WINDOW)
            window = sensors[start:i] if i > 0 else sensors[0:1]
            mu = window.mean(axis=0)
            sigma = window.std(axis=0, ddof=0)
            sigma = np.where(sigma == 0, 1e-9, sigma)
            z = np.abs((sensors[i] - mu) / sigma)

            top2 = np.argsort(z)[::-1][:2]
            driver1_name.append(SENSOR_COLS[top2[0]])
            driver2_name.append(SENSOR_COLS[top2[1]])
            driver1_score.append(float(z[top2[0]]))
            driver2_score.append(float(z[top2[1]]))

    df = df.copy()
    df["top_driver_1"] = driver1_name
    df["top_driver_2"] = driver2_name
    df["top_driver_1_score"] = driver1_score
    df["top_driver_2_score"] = driver2_score
    return df


def assign_risk_band(fp: pd.Series) -> pd.Series:
    conditions = [
        fp < HEALTHY_MAX,
        (fp >= HEALTHY_MAX) & (fp < WARNING_MAX),
        fp >= WARNING_MAX,
    ]
    choices = ["Healthy", "Warning", "Critical"]
    return np.select(conditions, choices, default="Healthy")


def recommended_action(row: pd.Series) -> str:
    if row["risk_band"] == "Critical":
        return f"Immediate inspection required — failure within ~{max(1, int(row['RUL']))} cycles"
    elif row["risk_band"] == "Warning":
        return f"Schedule inspection within {max(5, int(row['RUL'] * 0.5))} cycles"
    else:
        return "Continue normal operations; next scheduled check on time"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading raw files …")
    train_df = load_txt(RAW_DIR / "train_FD001.txt")
    test_df = load_txt(RAW_DIR / "test_FD001.txt")
    rul_test = pd.read_csv(
        RAW_DIR / "RUL_FD001.txt", sep=r"\s+", header=None, names=["RUL"]
    )

    # ------- Training set: compute true RUL -------
    train_df = add_rul(train_df)
    train_df["RUL"] = clip_rul(train_df["RUL"])

    # ------- Test set: attach ground-truth RUL -------
    rul_test = rul_test.reset_index()
    rul_test.columns = ["engine_id_idx", "true_rul"]
    # engine ids in test are 1-indexed
    test_max = test_df.groupby("engine_id")["cycle"].max().reset_index()
    test_max.columns = ["engine_id", "max_cycle"]
    test_df = test_df.merge(test_max, on="engine_id")
    # Assign RUL per row
    rul_lookup = {
        i + 1: v for i, v in enumerate(rul_test["true_rul"].values)
    }
    test_df["RUL"] = (
        test_df.apply(
            lambda r: rul_lookup.get(int(r["engine_id"]), 0)
                      + (r["max_cycle"] - r["cycle"]),
            axis=1,
        )
    )
    test_df["RUL"] = clip_rul(test_df["RUL"])
    test_df = test_df.drop(columns=["max_cycle"])

    # ------- Train Random Forest on training data -------
    print("Training Random Forest …")
    X_train = train_df[FEATURE_COLS]
    y_train = train_df["RUL"]

    scaler = MinMaxScaler()
    X_train_sc = scaler.fit_transform(X_train)

    rf = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train_sc, y_train)
    print("  Training R²: {:.3f}".format(rf.score(X_train_sc, y_train)))

    # ------- Score the TEST set (this is what the app displays) -------
    print("Scoring test set …")
    X_test = test_df[FEATURE_COLS]
    X_test_sc = scaler.transform(X_test)
    pred_rul = rf.predict(X_test_sc).clip(0)

    scored = test_df[["engine_id", "cycle", "RUL"] + SENSOR_COLS].copy()
    scored["pred_rul"] = pred_rul

    # Health score: 0 = worst, 100 = best
    # Use true RUL normalised per engine's max observed cycle
    max_life = test_df.groupby("engine_id")["cycle"].max()
    scored["max_cycle"] = scored["engine_id"].map(max_life)
    # Expected total life = max observed cycle + ground-truth RUL at that point
    rul_at_end = {eid: rul_lookup.get(eid, 0) for eid in scored["engine_id"].unique()}
    scored["expected_life"] = scored["engine_id"].map(
        lambda e: max_life[e] + rul_at_end.get(e, 0)
    )
    scored["health_score"] = (scored["RUL"] / scored["expected_life"].clip(lower=1) * 100).clip(0, 100)

    # Failure probability: sigmoid of normalised (1 - health)
    raw_fp = 1.0 - scored["health_score"] / 100.0
    # Stretch with a soft sigmoid to get more spread
    k = 8.0
    midpoint = 0.5
    scored["failure_probability"] = (
        1 / (1 + np.exp(-k * (raw_fp - midpoint)))
    ).clip(0, 1)

    scored["risk_band"] = assign_risk_band(scored["failure_probability"])

    # Fleet utilisation: cycles remaining / expected life
    scored["fleet_utilization_pct"] = (
        scored["RUL"] / scored["expected_life"].clip(lower=1) * 100
    ).clip(0, 100)

    # Maintenance due cycle: current cycle + predicted RUL
    scored["maintenance_due_cycle"] = (
        scored["cycle"] + scored["pred_rul"].clip(lower=0)
    ).round(0).astype(int)

    # Downtime & cost (static reference values)
    scored["estimated_downtime_hours"] = DOWNTIME_HOURS_DEFAULT
    scored["cost_per_failure"] = COST_PER_FAILURE_DEFAULT

    # Recommended action
    print("Computing recommended actions …")
    scored["recommended_action"] = scored.apply(recommended_action, axis=1)

    # Top drivers
    print("Computing top drivers (rolling window) — this may take a moment …")
    scored = compute_top_drivers(scored)

    # Final column order
    final_cols = [
        "engine_id", "cycle", "RUL", "health_score", "failure_probability",
        "risk_band",
        "top_driver_1", "top_driver_2", "top_driver_1_score", "top_driver_2_score",
        "estimated_downtime_hours", "cost_per_failure",
        "recommended_action", "maintenance_due_cycle", "fleet_utilization_pct",
    ]
    scored = scored[final_cols]

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(OUT_FILE, index=False)
    print(f"\nSaved {len(scored):,} rows → {OUT_FILE}")
    print("Engines in output:", scored["engine_id"].nunique())
    print("Risk band distribution:\n", scored.groupby("engine_id")["risk_band"].last().value_counts())


if __name__ == "__main__":
    main()
