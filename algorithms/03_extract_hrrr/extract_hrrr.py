#!/usr/bin/env python
"""Extract HRRR *analysis* fields (NOT forecast files) from the Utah
Zarr archive s3://hrrrzarr/sfc/YYYYMMDD/YYYYMMDD_HHz_anl.zarr.

Two modes, both driven by precomputed nearest-neighbor index maps built from
s3://hrrrzarr/grid/HRRR_chunk_index.zarr (the archive's lat/lon arrays):

  --mode points : sample each variable at AQS stations -> monthly parquet
                  (long table: DateTime x siteID x variables)
  --mode grid   : remap each hourly 2-D field onto the TEMPO 0.02-deg grid
                  (nearest neighbor; 3 km -> 2 km is a slight oversample,
                  appropriate for NN) -> monthly Zarr cube

One job = one calendar month (all variables, all hours). Reads are ~7.6 MB
per field-hour so RAM stays low; wall time is network-bound.
Queue: maap-dps-worker-16gb.

Args:
  --year --month
  --mode points|grid
  --stations   (file input) station_lat_lon.parquet   [points mode]
  --variables  comma list "level/VAR,..." (default: config set)
"""
import argparse, os, sys, json
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from common import pipeline_config as cfg
from common.maap_utils import hrrr_fs, tempo_grid, month_hours


def load_hrrr_latlon(fs):
    import zarr as z
    store = z.open_group(fs.get_mapper(f"{cfg.HRRR_BUCKET}/grid/HRRR_chunk_index.zarr"),
                         mode="r")
    return np.asarray(store["latitude"]), np.asarray(store["longitude"])


def build_nn_index(hlat, hlon, tlat, tlon):
    """KDTree in Lambert-projected meters: exact nearest HRRR cell for each target."""
    from pyproj import CRS, Transformer
    from scipy.spatial import cKDTree
    lcc = CRS.from_dict(dict(proj="lcc", lat_1=38.5, lat_2=38.5, lat_0=38.5,
                             lon_0=262.5, a=6371229, b=6371229))
    tr = Transformer.from_crs("EPSG:4326", lcc, always_xy=True)
    hx, hy = tr.transform(hlon.ravel(), hlat.ravel())
    tree = cKDTree(np.column_stack([hx, hy]))
    tx, ty = tr.transform(tlon.ravel(), tlat.ravel())
    _, idx = tree.query(np.column_stack([tx, ty]), workers=-1)
    return idx  # flat indices into HRRR grid


def read_field(fs, day, hh, level, var):
    path = (f"{cfg.HRRR_BUCKET}/sfc/{day}/{day}_{hh:02d}z_anl.zarr/"
            f"{level}/{var}/{level}/{var}")
    import zarr as z
    try:
        arr = z.open_array(fs.get_mapper(path), mode="r")
        return np.asarray(arr, dtype="float32")
    except Exception:
        return None  # archive gap


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--month", type=int, required=True)
    p.add_argument("--mode", choices=["points", "grid"], default="points")
    p.add_argument("--stations", default="input/station_lat_lon.parquet")
    p.add_argument("--variables", default=",".join(f"{l}/{v}" for l, v in cfg.HRRR_VARIABLES))
    a = p.parse_args()
    os.makedirs("output", exist_ok=True)

    pairs = [tuple(v.split("/")) for v in a.variables.split(",")]
    fs = hrrr_fs()
    hlat, hlon = load_hrrr_latlon(fs)

    if a.mode == "points":
        st = pd.read_parquet(a.stations)
        idx = build_nn_index(hlat, hlon, st["Latitude"].values, st["Longitude"].values)
    else:
        tlat, tlon = tempo_grid(**cfg.CONUS, res=cfg.TEMPO_RES)
        glon, glat = np.meshgrid(tlon, tlat)
        idx = build_nn_index(hlat, hlon, glat, glon)

    hours = month_hours(a.year, a.month)
    tag = f"{a.year}{a.month:02d}"
    missing = []

    if a.mode == "points":
        recs = {f"{l}_{v}".lower(): [] for l, v in pairs}
        times = []
        for ts in hours:
            day, hh = ts.strftime("%Y%m%d"), ts.hour
            row = {}
            for level, var in pairs:
                f2d = read_field(fs, day, hh, level, var)
                row[f"{level}_{var}".lower()] = (np.full(len(idx), np.nan, "float32")
                                                 if f2d is None else f2d.ravel()[idx])
                if f2d is None:
                    missing.append(f"{day}_{hh:02d} {level}/{var}")
            times.append(ts)
            for k, v in row.items():
                recs[k].append(v)
        st = pd.read_parquet(a.stations)
        out = []
        for i, ts in enumerate(times):
            df = st[["siteID"]].copy()
            df["DateTime"] = ts
            for k in recs:
                df[f"hrrr_{k}"] = recs[k][i]
            out.append(df)
        pd.concat(out, ignore_index=True).to_parquet(
            f"output/hrrr_points_{tag}.parquet", index=False)
    else:
        tlat, tlon = tempo_grid(**cfg.CONUS, res=cfg.TEMPO_RES)
        shape = (len(hours), len(tlat), len(tlon))
        data = {f"hrrr_{l}_{v}".lower(): np.full(shape, np.nan, "float32")
                for l, v in pairs}
        for i, ts in enumerate(hours):
            day, hh = ts.strftime("%Y%m%d"), ts.hour
            for level, var in pairs:
                f2d = read_field(fs, day, hh, level, var)
                if f2d is None:
                    missing.append(f"{day}_{hh:02d} {level}/{var}"); continue
                data[f"hrrr_{level}_{var}".lower()][i] = (
                    f2d.ravel()[idx].reshape(len(tlat), len(tlon)))
        ds = xr.Dataset({k: (("time", "latitude", "longitude"), v)
                         for k, v in data.items()},
                        coords=dict(time=hours, latitude=tlat, longitude=tlon))
        enc = {k: {"chunks": (24, 325, 731)} for k in ds.data_vars}
        ds.to_zarr(f"output/hrrr_grid_{tag}.zarr", encoding=enc)

    with open(f"output/hrrr_missing_{tag}.json", "w") as f:
        json.dump(missing, f, indent=1)
    print(f"done {tag}: {len(missing)} missing field-hours")


if __name__ == "__main__":
    main()
