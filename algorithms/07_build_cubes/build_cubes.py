#!/usr/bin/env python
"""Build MONTHLY GRIDDED FEATURE CUBES on the TEMPO 0.02-deg grid for DL.

Per month, one Zarr with dims (time, latitude, longitude):
  - curated TEMPO features (hour-floored means from the weekly stores)
  - HRRR fields already on the grid (from 03, mode=grid)
  - static layers broadcast: road_density, imperv_{year}
  - target layer: aqs_no2 rasterized at station pixels (NaN elsewhere)
    + station_mask (uint8), so DL losses can be masked to observed pixels.
  - temporal encodings: hour_sin/cos (UTC), doy_sin/cos.

Queue: maap-dps-worker-64gb (or cuny-512gb if you widen chunks).
Args: --year --month --aqs --tempo-dir --hrrr-grid --roads-nc --nlcd-nc
"""
import argparse, glob, os, sys
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from common import pipeline_config as cfg
from common.maap_utils import tempo_grid, month_hours


def open_any(path):
    if path.startswith("s3://"):
        import s3fs
        return xr.open_zarr(s3fs.S3FileSystem().get_mapper(path))
    return xr.open_zarr(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--month", type=int, required=True)
    p.add_argument("--aqs", required=True)
    p.add_argument("--tempo-dir", required=True)
    p.add_argument("--hrrr-grid", required=True, help="hrrr_grid_YYYYMM.zarr for this month")
    p.add_argument("--roads-nc", required=True)
    p.add_argument("--nlcd-nc", required=True)
    a = p.parse_args()
    os.makedirs("output", exist_ok=True)

    lat_c, lon_c = tempo_grid(**cfg.CONUS, res=cfg.TEMPO_RES)
    hours = month_hours(a.year, a.month)
    target = xr.Dataset(coords=dict(time=hours, latitude=lat_c, longitude=lon_c))

    # ---- TEMPO: open weekly stores overlapping this month, hourly-mean, regrid NN
    t0, t1 = hours[0], hours[-1]
    zs = sorted(glob.glob(os.path.join(a.tempo_dir, "*.zarr")))
    if not zs and a.tempo_dir.startswith("s3://"):
        import s3fs
        fs = s3fs.S3FileSystem()
        zs = sorted({"s3://" + q.rsplit("/.zmetadata", 1)[0]
                     for q in fs.glob(a.tempo_dir.rstrip("/") + "/**/.zmetadata")})
    tempo_parts = []
    for z in zs:
        try:
            d0, d1 = os.path.basename(z).replace(".zarr", "").split("_to_")[0].split("tempo_")[-1], \
                     os.path.basename(z).replace(".zarr", "").split("_to_")[-1]
            if pd.Timestamp(d1) < t0 or pd.Timestamp(d0) > t1:
                continue
        except Exception:
            pass
        ds = open_any(z)
        keep = [v for v in cfg.TEMPO_FEATURES if v in ds.data_vars]
        ds = ds[keep].sel(time=slice(t0, t1 + pd.Timedelta(hours=1)))
        if ds.time.size == 0:
            ds.close(); continue
        h = ds.groupby(ds["time"].dt.floor("h")).mean().rename({"floor": "time"})
        h = h.sortby("latitude").sortby("longitude")
        h = h.reindex(latitude=lat_c, longitude=lon_c, method="nearest")
        tempo_parts.append(h.compute())
        ds.close()
        print("tempo part", z, flush=True)
    if tempo_parts:
        tempo = xr.concat(tempo_parts, dim="time")
        _, i = np.unique(tempo.time.values, return_index=True)
        tempo = tempo.isel(time=np.sort(i)).reindex(time=hours)
        target = xr.merge([target, tempo])

    # ---- HRRR grid (already on the common grid) ----
    hr = open_any(a.hrrr_grid).reindex(time=hours,
                                       latitude=lat_c, longitude=lon_c,
                                       method="nearest")
    target = xr.merge([target, hr.compute()])
    if {"hrrr_10m_above_ground_ugrd", "hrrr_10m_above_ground_vgrd"} <= set(target.data_vars):
        u, v = target["hrrr_10m_above_ground_ugrd"], target["hrrr_10m_above_ground_vgrd"]
        target["hrrr_wspd10"] = np.hypot(u, v)

    # ---- static ----
    roads = xr.open_dataset(a.roads_nc).reindex(latitude=lat_c, longitude=lon_c,
                                                method="nearest")
    nlcd = xr.open_dataset(a.nlcd_nc).reindex(latitude=lat_c, longitude=lon_c,
                                              method="nearest")
    target["road_density"] = roads["road_density"]
    yr = 2023 if a.year == 2023 else 2024
    key = f"imperv_{yr}" if f"imperv_{yr}" in nlcd else list(nlcd.data_vars)[0]
    target["imperv"] = nlcd[key]

    # ---- temporal encodings ----
    hh = xr.DataArray(hours.hour, dims="time", coords={"time": hours})
    doy = xr.DataArray(hours.dayofyear, dims="time", coords={"time": hours})
    target["hour_sin"] = np.sin(2 * np.pi * hh / 24)
    target["hour_cos"] = np.cos(2 * np.pi * hh / 24)
    target["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    target["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # ---- AQS target rasterized at station pixels ----
    no2 = pd.read_parquet(a.aqs)
    no2 = no2[(no2["DateTime"] >= t0) & (no2["DateTime"] <= t1)]
    ti = pd.Index(hours)
    it = ti.get_indexer(no2["DateTime"])
    ii = np.abs(lat_c[:, None] - no2["Latitude"].values[None]).argmin(0)
    jj = np.abs(lon_c[:, None] - no2["Longitude"].values[None]).argmin(0)
    ok = it >= 0
    y = np.full((len(hours), lat_c.size, lon_c.size), np.nan, "float32")
    y[it[ok], ii[ok], jj[ok]] = no2["no2"].values[ok]
    target["aqs_no2"] = (("time", "latitude", "longitude"), y)
    mask = np.zeros((lat_c.size, lon_c.size), "uint8")
    mask[ii, jj] = 1
    target["station_mask"] = (("latitude", "longitude"), mask)

    enc = {v: {"chunks": (24, 325, 731)} for v in target.data_vars
           if target[v].dims == ("time", "latitude", "longitude")}
    out = f"output/cube_{a.year}{a.month:02d}.zarr"
    target.to_zarr(out, encoding=enc)
    print("wrote", out, "vars:", list(target.data_vars))


if __name__ == "__main__":
    main()
