import json
import sys
from pathlib import Path

import httpx
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.lag_features import create_lag_features
from src.features.scenarios import resolve_scenario
from src.models.experiments import build_experiment_matrix
from src.utils.config import ARTIFACTS_DIR, DATA_DIR, load_yaml_config
from src.utils.identifiers import slugify_component
from src.utils.metrics import calculate_regression_metrics

# Fetch starts one day earlier to provide lag-feature history for the first OOT hour.
FETCH_START = "2026-10-26"
EVAL_START = "2026-10-27"
EVAL_END = "2026-11-30"
TIMEZONE = "Asia/Jakarta"

OOT_DATA_PATH = DATA_DIR / "oot" / "jabodetabek_oot_20261027_20261130.csv"
OOT_ARTIFACTS_DIR = ARTIFACTS_DIR / "oot"
FINAL_MODELS_DIR = ARTIFACTS_DIR / "final"


def load_oot_data(refresh=False):
    """Load cached OOT observations or fetch them from Open-Meteo for all locations."""
    if OOT_DATA_PATH.is_file() and not refresh:
        df = pd.read_csv(OOT_DATA_PATH)
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(TIMEZONE)
        return df

    locations = load_yaml_config("locations.yaml").get("locations", [])
    frames = []

    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        for loc in locations:
            lat, lon = float(loc["latitude"]), float(loc["longitude"])
            weather_resp = client.get(
                "https://archive-api.open-meteo.com/v1/archive",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": FETCH_START,
                    "end_date": EVAL_END,
                    "hourly": "temperature_2m,relative_humidity_2m,rain,wind_speed_100m",
                    "timezone": TIMEZONE,
                },
            )
            weather_resp.raise_for_status()

            air_resp = client.get(
                "https://air-quality-api.open-meteo.com/v1/air-quality",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": FETCH_START,
                    "end_date": EVAL_END,
                    "hourly": "carbon_monoxide,carbon_dioxide",
                    "domains": "cams_global",
                    "timezone": TIMEZONE,
                },
            )
            air_resp.raise_for_status()

            merged = pd.merge(
                pd.DataFrame(weather_resp.json()["hourly"]),
                pd.DataFrame(air_resp.json()["hourly"]),
                on="time",
            )
            merged["datetime"] = pd.to_datetime(merged["time"]).dt.tz_localize(TIMEZONE)
            merged["location"] = slugify_component(loc["id"])
            merged["latitude"] = lat
            merged["longitude"] = lon
            frames.append(merged.drop(columns=["time"]))

    full_df = pd.concat(frames, ignore_index=True).sort_values(["location", "datetime"])
    OOT_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(OOT_DATA_PATH, index=False)
    return full_df


def get_oot_features(cache, oot_df, location, pollutant, scenario):
    """Build lag features once per location-pollutant-scenario and slice to the OOT window."""
    key = (location, pollutant, scenario)
    if key not in cache:
        loc_df = oot_df[oot_df["location"] == location].sort_values("datetime")
        lagged = create_lag_features(loc_df, pollutant=pollutant, scenario=scenario, drop_incomplete_rows=True)
        start_ts = pd.Timestamp(f"{EVAL_START} 00:00:00", tz=TIMEZONE)
        end_ts = pd.Timestamp(f"{EVAL_END} 23:00:00", tz=TIMEZONE)
        windowed = lagged[(lagged["datetime"] >= start_ts) & (lagged["datetime"] <= end_ts)]

        scenario_def = resolve_scenario(pollutant, scenario)
        X_oot = windowed[list(scenario_def.feature_names)]
        y_oot = windowed[scenario_def.pollutant_column].to_numpy(dtype=float)
        cache[key] = (X_oot, y_oot)
    return cache[key]


def get_retrain_status(base, oot):
    """Require unanimous degradation across all four metrics to trigger retraining."""
    all_worse = (
        oot["mae"] > base["mae"]
        and oot["rmse"] > base["rmse"]
        and oot["mape"] > base["mape"]
        and oot["r2"] < base["r2"]
    )
    return "RETRAIN_REQUIRED" if all_worse else "NON_RETRAIN_REQUIRED"


def evaluate_experiment_models(oot_df, feature_cache):
    """Compare all 120 frozen experiment models against their baseline test metrics."""
    baseline_df = pd.read_csv(ARTIFACTS_DIR / "summary_metrics.csv")
    baseline_lookup = {
        (r["location"], r["pollutant"].lower(), r["scenario"], r["algorithm"]): r
        for _, r in baseline_df.iterrows()
    }

    rows = []
    for spec in build_experiment_matrix():
        model_path = spec["artifact_dir"] / "model.joblib"
        if not model_path.is_file():
            continue

        loc, pol, scen, algo = spec["location"], spec["pollutant"], spec["scenario"], spec["algorithm"]
        X_oot, y_oot = get_oot_features(feature_cache, oot_df, loc, pol, scen)
        oot = calculate_regression_metrics(y_oot, joblib.load(model_path).predict(X_oot))
        base = baseline_lookup[(loc, pol, scen, algo)]

        rows.append({
            "location": loc,
            "pollutant": pol.upper(),
            "scenario": scen,
            "algorithm": algo,
            "baseline_mae": round(float(base["mae"]), 4),
            "oot_mae": round(oot["mae"], 4),
            "baseline_rmse": round(float(base["rmse"]), 4),
            "oot_rmse": round(oot["rmse"], 4),
            "baseline_mape": round(float(base["mape"]), 4),
            "oot_mape": round(oot["mape"], 4),
            "baseline_r2": round(float(base["r2"]), 4),
            "oot_r2": round(oot["r2"], 4),
            "retrain_status": get_retrain_status(base, oot),
        })

    return pd.DataFrame(rows)


def evaluate_final_models(oot_df, exp_df, feature_cache):
    """Compare all 60 final production models against their 80%-trained experiment counterparts on OOT."""
    exp_lookup = {
        (r["location"], r["pollutant"].lower(), r["scenario"], r["algorithm"]): r
        for _, r in exp_df.iterrows()
    }

    rows = []
    for loc in load_yaml_config("locations.yaml").get("locations", []):
        loc_slug = slugify_component(loc["id"])
        for pol in ("co", "co2"):
            for scen in ("scenario_1", "scenario_2"):
                final_dir = FINAL_MODELS_DIR / loc_slug / pol / scen
                model_path = final_dir / "model.joblib"
                if not model_path.is_file():
                    continue

                meta_path = final_dir / "final_metadata.json"
                algo = json.loads(meta_path.read_text(encoding="utf-8")).get("best_algorithm", "lightgbm") if meta_path.is_file() else "lightgbm"

                X_oot, y_oot = get_oot_features(feature_cache, oot_df, loc_slug, pol, scen)
                oot = calculate_regression_metrics(y_oot, joblib.load(model_path).predict(X_oot))
                exp = exp_lookup[(loc_slug, pol, scen, algo)]

                rows.append({
                    "location": loc_slug,
                    "pollutant": pol.upper(),
                    "scenario": scen,
                    "algorithm": algo,
                    "exp_oot_mae": exp["oot_mae"],
                    "final_oot_mae": round(oot["mae"], 4),
                    "exp_oot_rmse": exp["oot_rmse"],
                    "final_oot_rmse": round(oot["rmse"], 4),
                    "exp_oot_mape": exp["oot_mape"],
                    "final_oot_mape": round(oot["mape"], 4),
                    "exp_oot_r2": exp["oot_r2"],
                    "final_oot_r2": round(oot["r2"], 4),
                    "final_beats_exp_mae": bool(oot["mae"] < exp["oot_mae"]),
                })

    return pd.DataFrame(rows)


def run_oot_evaluation():
    """Run full OOT evaluation, save CSV/JSON outputs, and print summary tables."""
    oot_df = load_oot_data()
    feature_cache = {}

    exp_df = evaluate_experiment_models(oot_df, feature_cache)
    final_df = evaluate_final_models(oot_df, exp_df, feature_cache)

    OOT_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    exp_df.to_csv(OOT_ARTIFACTS_DIR / "oot_experiments_comparison.csv", index=False)
    final_df.to_csv(OOT_ARTIFACTS_DIR / "oot_final_models_evaluation.csv", index=False)

    exp_summary = (
        exp_df.groupby(["pollutant", "scenario", "algorithm"])[
            ["baseline_mae", "oot_mae", "baseline_rmse", "oot_rmse", "baseline_mape", "oot_mape", "baseline_r2", "oot_r2"]
        ]
        .mean()
        .round(4)
        .reset_index()
    )
    final_summary = (
        final_df.groupby(["pollutant", "scenario", "algorithm"])[
            ["exp_oot_mae", "final_oot_mae", "exp_oot_rmse", "final_oot_rmse", "exp_oot_mape", "final_oot_mape", "exp_oot_r2", "final_oot_r2"]
        ]
        .mean()
        .round(4)
        .reset_index()
    )

    summary = {
        "eval_window": {"start": EVAL_START, "end": EVAL_END},
        "experiment_retrain_counts": exp_df["retrain_status"].value_counts().to_dict(),
        "final_beats_exp_mae_count": int(final_df["final_beats_exp_mae"].sum()),
        "experiment_summary": exp_summary.to_dict(orient="records"),
        "final_summary": final_summary.to_dict(orient="records"),
    }
    (OOT_ARTIFACTS_DIR / "oot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== 120 EXPERIMENT MODELS: BASELINE TEST VS OOT ===")
    print(exp_summary.to_string(index=False))
    print("\nRetrain Status:", summary["experiment_retrain_counts"])

    print("\n=== 60 FINAL MODELS (100%) VS EXPERIMENT LIGHTGBM (80%) ON OOT ===")
    print(final_summary.to_string(index=False))
    print(f"\nFinal 100% beats Experiment 80% on OOT MAE: {summary['final_beats_exp_mae_count']} / {len(final_df)}")


if __name__ == "__main__":
    run_oot_evaluation()
