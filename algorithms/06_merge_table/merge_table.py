#!/usr/bin/env python
"""Assemble the model-ready STATION TABLE (paper-style point dataset).

Steps (mirrors total_workflow, ERA5 -> HRRR swap, all-groups TEMPO features):
  1. AQS clean parquet (from 01)
  2. Sample each weekly TEMPO zarr at stations: floor scan times to the hour,
     hourly mean, nearest-neighbor at station lat/lon; keep the curated
     all-groups feature subset (config.TEMPO_FEATURES).
  3. Left-join monthly HRRR point parquets (from 03, mode=points).
  4. Join static features: road density + NLCD ISP (year-matched footprint).
  5. Temporal features: dow/day/hour(local)/month, is_holiday.
  6. TEMPO QC features: *_good columns (flag != 2 & tropo < p98 cap),
     tempo_signal_to_noise.

Inputs are S3/https/local paths to prior DPS outputs (pass the
my-private-bucket dps_output prefixes from the control notebook).
Queue: maap-dps-worker-64gb (weekly TEMPO stores opened one at a time).
"""
import argparse, glob, os, sys
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from common import pipeline_config as cfg


def list_paths(spec, suffix):
    if spec.startswith("s3://"):
        import s3fs
        fs = s3fs.S3FileSystem()
        return sorted("s3://" + p for p in fs.glob(spec.rstrip("/") + "/**")
                      if p.endswith(suffix))
    return sorted(glob.glob(os.path.join(spec, f"**/*{suffix}"), recursive=True))


def open_zarr_any(path):
    if path.startswith("s3://"):
        import s3fs
        return xr.open_zarr(s3fs.S3FileSystem().get_mapper(path))
    return xr.open_zarr(path)


def sample_tempo_week(path, stations):
    ds = open_zarr_any(path)
    keep = [v for v in cfg.TEMPO_FEATURES if v in ds.data_vars]
    ds = ds[keep]
    hourly = ds.groupby(ds["time"].dt.floor("h")).mean()
    hourly = hourly.rename({"floor": "time"})
    for c in ("latitude", "longitude", "time"):
        _, i = np.unique(hourly[c].values, return_index=True)
        hourly = hourly.isel({c: np.sort(i)})
    hourly = hourly.sortby("latitude").sortby("longitude").sortby("time")
    samp = hourly.sel(
        latitude=xr.DataArray(stations["Latitude"].values, dims="s"),
        longitude=xr.DataArray(stations["Longitude"].values, dims="s"),
        method="nearest")
    frames = []
    for t in samp.time.values:
        one = samp.sel(time=t)
        df = stations[["siteID"]].copy()
        df["DateTime"] = pd.Timestamp(t)
        for v in keep:
            df[v] = np.asarray(one[v].values)
        frames.append(df)
    ds.close()
    return pd.concat(frames, ignore_index=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aqs", required=True, help="aqs_no2_clean.parquet")
    p.add_argument("--tempo-dir", required=True, help="dir/prefix of weekly *.zarr")
    p.add_argument("--hrrr-dir", required=True, help="dir/prefix of hrrr_points_*.parquet")
    p.add_argument("--roads", required=True, help="road_density_stations.parquet")
    p.add_argument("--nlcd", required=True, help="nlcd_isp_stations.parquet")
    a = p.parse_args()
    os.makedirs("output", exist_ok=True)

    no2 = pd.read_parquet(a.aqs)
    stations = no2.groupby("siteID")[["Latitude", "Longitude"]].first().reset_index()
    print(f"AQS rows {len(no2):,}, stations {len(stations)}")

    # ---- TEMPO ----
    zarrs = list_paths(a.tempo_dir, ".zarr") or sorted(
        glob.glob(os.path.join(a.tempo_dir, "*.zarr")))
    # s3 globbing of zarr dirs: fall back to .zmetadata detection
    if not zarrs and a.tempo_dir.startswith("s3://"):
        import s3fs
        fs = s3fs.S3FileSystem()
        zarrs = sorted({"s3://" + p.rsplit("/.zmetadata", 1)[0]
                        for p in fs.glob(a.tempo_dir.rstrip("/") + "/**/.zmetadata")})
    tempo_frames = []
    for z in zarrs:
        print("sampling", z, flush=True)
        try:
            tempo_frames.append(sample_tempo_week(z, stations))
        except Exception as e:
            print("  ! failed:", e)
    tempo = (pd.concat(tempo_frames, ignore_index=True)
               .drop_duplicates(subset=["siteID", "DateTime"], keep="first"))
    df = no2.merge(tempo, on=["siteID", "DateTime"], how="left")
    del tempo_frames, tempo

    # ---- HRRR ----
    hrrr_files = list_paths(a.hrrr_dir, ".parquet") or sorted(
        glob.glob(os.path.join(a.hrrr_dir, "hrrr_points_*.parquet")))
    hrrr = pd.concat((pd.read_parquet(f) for f in hrrr_files), ignore_index=True)
    hrrr = hrrr.drop_duplicates(subset=["siteID", "DateTime"], keep="first")
    df = df.merge(hrrr, on=["siteID", "DateTime"], how="left")
    del hrrr

    # derived wind speed/direction from u/v (helps trees + matches lit)
    if {"hrrr_10m_above_ground_ugrd", "hrrr_10m_above_ground_vgrd"} <= set(df.columns):
        u, v = df["hrrr_10m_above_ground_ugrd"], df["hrrr_10m_above_ground_vgrd"]
        df["hrrr_wspd10"] = np.hypot(u, v)
        df["hrrr_wdir10"] = (np.degrees(np.arctan2(-u, -v))) % 360

    # ---- static ----
    df = df.merge(pd.read_parquet(a.roads)[["siteID", "road_density"]],
                  on="siteID", how="left")
    nl = pd.read_parquet(a.nlcd)
    cols = ["siteID"] + [c for c in nl.columns if c.startswith("imperv_")]
    df = df.merge(nl[cols], on="siteID", how="left")
    if {"imperv_2023_footprint", "imperv_2024_footprint"} <= set(df.columns):
        df["imperv_footprint"] = np.where(df["DateTime"].dt.year == 2023,
                                          df["imperv_2023_footprint"],
                                          df["imperv_2024_footprint"])

    # ---- temporal ----
    from pandas.tseries.holiday import USFederalHolidayCalendar
    df["local_datetime"] = pd.to_datetime(df["local_datetime"])
    df["dow"] = df["local_datetime"].dt.day_of_week
    df["day"] = df["local_datetime"].dt.day
    df["hour"] = df["local_datetime"].dt.hour
    df["month"] = df["local_datetime"].dt.month
    hol = USFederalHolidayCalendar().holidays(start=cfg.STUDY_START, end="2025-12-31")
    df["is_holiday"] = df["local_datetime"].dt.date.isin(hol.date).astype(int)

    # ---- TEMPO QC features ----
    good = ((df["main_data_quality_flag"] != cfg.TEMPO_BAD_FLAG)
            & (df["vertical_column_troposphere"] < cfg.TEMPO_TROPO_P98))
    df["vertical_column_troposphere_good"] = df["vertical_column_troposphere"].where(good)
    df["vertical_column_troposphere_uncertainty_good"] = \
        df["vertical_column_troposphere_uncertainty"].where(good)
    df["tempo_signal_to_noise"] = (df["vertical_column_troposphere_good"]
                                   / df["vertical_column_troposphere_uncertainty_good"])

    df.to_parquet("output/model_table.parquet", index=False)
    print(f"wrote output/model_table.parquet  rows={len(df):,}  cols={len(df.columns)}")


if __name__ == "__main__":
    main()
