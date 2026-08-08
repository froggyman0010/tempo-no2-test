#!/usr/bin/env python
"""Train the paper's paired XGBoost models on the station table:
  TEMPO model    : rows with valid vertical_column_troposphere_good
  no-TEMPO model : all rows, TEMPO features excluded (nighttime imputation)

Outputs: model JSONs, metrics.json, gain/cover importances, SHAP sample CSV,
train/val/test predictions parquet.
Queue: maap-dps-cuny-worker-512gb comfortably holds the full ~40M-row table,
one-hot-free feature matrix, and SHAP background.

Args:
  --table                model_table.parquet (file input or S3 path)
  --log-target           log1p-transform target (paper default: on)
  --test-size/--val-size random split fractions (default .15/.15)
  --shap-sample          rows for SHAP (default 200000; 0 = skip)
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from common import pipeline_config as cfg

STATIC = ["road_density", "imperv_footprint", "Latitude", "Longitude"]
TEMPORAL = ["dow", "day", "hour", "month", "is_holiday"]
TEMPO_COLS = ["vertical_column_troposphere_good",
              "vertical_column_troposphere_uncertainty_good",
              "vertical_column_stratosphere", "vertical_column_total",
              "tempo_signal_to_noise", "weight",
              "solar_zenith_angle", "viewing_zenith_angle",
              "relative_azimuth_angle", "amf_troposphere", "amf_total",
              "eff_cloud_fraction", "amf_cloud_fraction", "amf_cloud_pressure",
              "albedo", "terrain_height", "snow_ice_fraction",
              "tropopause_pressure"]


def metrics(y, yh):
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    return dict(r2=float(r2_score(y, yh)),
                rmse=float(np.sqrt(mean_squared_error(y, yh))),
                mae=float(mean_absolute_error(y, yh)), n=int(len(y)))


def train_one(df, feats, tag, a, outdir):
    import xgboost as xgb
    from sklearn.model_selection import train_test_split
    X = df[feats].astype("float32")
    y = np.log1p(df["no2"].clip(lower=0)) if a.log_target else df["no2"]
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=a.test_size, random_state=42)
    tr, va = train_test_split(tr, test_size=a.val_size / (1 - a.test_size),
                              random_state=42)
    model = xgb.XGBRegressor(
        n_estimators=a.n_estimators, learning_rate=a.learning_rate,
        max_depth=a.max_depth, subsample=0.8, colsample_bytree=0.8,
        tree_method="hist", n_jobs=-1, early_stopping_rounds=50,
        eval_metric="rmse")
    model.fit(X.iloc[tr], y.iloc[tr], eval_set=[(X.iloc[va], y.iloc[va])],
              verbose=100)

    def back(v): return np.expm1(v) if a.log_target else v
    out = {}
    preds = []
    for name, ids in [("train", tr), ("val", va), ("test", te)]:
        yh = back(model.predict(X.iloc[ids]))
        yt = df["no2"].values[ids]
        out[name] = metrics(yt, yh)
        pr = df.iloc[ids][["siteID", "DateTime"]].copy()
        pr["actual"], pr["predicted"], pr["split"] = yt, yh, name
        preds.append(pr)
    pd.concat(preds).to_parquet(f"{outdir}/predictions_{tag}.parquet", index=False)

    booster = model.get_booster()
    imp = pd.DataFrame({
        "feature": feats,
        "gain": [booster.get_score(importance_type="gain").get(f, 0) for f in feats],
        "cover": [booster.get_score(importance_type="cover").get(f, 0) for f in feats],
    }).sort_values("gain", ascending=False)
    imp.to_csv(f"{outdir}/importance_{tag}.csv", index=False)
    model.save_model(f"{outdir}/xgb_{tag}.json")

    if a.shap_sample:
        import shap
        samp = X.iloc[te].sample(min(a.shap_sample, len(te)), random_state=42)
        sv = shap.TreeExplainer(model).shap_values(samp)
        pd.DataFrame(sv, columns=feats).abs().mean().sort_values(
            ascending=False).to_csv(f"{outdir}/shap_mean_abs_{tag}.csv")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--table", required=True)
    p.add_argument("--log-target", action="store_true", default=True)
    p.add_argument("--no-log-target", dest="log_target", action="store_false")
    p.add_argument("--test-size", type=float, default=0.15)
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--n-estimators", type=int, default=2000)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--max-depth", type=int, default=10)
    p.add_argument("--shap-sample", type=int, default=200000)
    a = p.parse_args()
    os.makedirs("output", exist_ok=True)

    df = pd.read_parquet(a.table)
    df = df.dropna(subset=["no2"])
    hrrr_cols = [c for c in df.columns if c.startswith("hrrr_")]
    base = [c for c in STATIC + TEMPORAL + hrrr_cols if c in df.columns]

    results = {}
    # TEMPO model
    tcols = [c for c in TEMPO_COLS if c in df.columns]
    d_t = df.dropna(subset=["vertical_column_troposphere_good"])
    results["tempo"] = train_one(d_t, base + tcols, "tempo", a, "output")
    # no-TEMPO model
    results["no_tempo"] = train_one(df, base, "no_tempo", a, "output")

    with open("output/metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
