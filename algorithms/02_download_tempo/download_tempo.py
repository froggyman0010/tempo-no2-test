#!/usr/bin/env python
"""Download TEMPO_NO2_L3 for a date range, merging ALL FOUR GROUPS
(root/index, product, geolocation, support_data), clip to CONUS, and write
one Zarr store per week to ./output.

This is the DPS port of `select_all_groups_download_tempo`. One job covers
[--start, --end); submit one job per week (or month) from the control
notebook for embarrassingly-parallel scaling.

Args:
  --start / --end        ISO dates
  --version              TEMPO L3 collection version (default V03)
  --keep-profiles        also keep 3-D profile vars (default: dropped to
                         keep weekly stores small; root granules retain them)
Memory: weekly all-groups CONUS merge peaks ~20 GB -> maap-dps-worker-32gb.
"""
import argparse, gc, os, sys
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from common import pipeline_config as cfg
from common.maap_utils import edl_login


def weekly_ranges(start, end):
    starts = pd.date_range(start, end, freq="7D")
    return [(s, min(s + pd.Timedelta(days=7) - pd.Timedelta(seconds=1),
                    pd.Timestamp(end))) for s in starts]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--version", default=cfg.TEMPO_VERSION)
    p.add_argument("--keep-profiles", action="store_true")
    a = p.parse_args()
    os.makedirs("output", exist_ok=True)

    import earthaccess
    edl_login()

    for s, e in weekly_ranges(a.start, a.end):
        fname = f"output/tempo_{s.date()}_to_{e.date()}.zarr"
        if os.path.exists(fname):
            print("skip", fname); continue
        try:
            results = earthaccess.search_data(
                short_name=cfg.TEMPO_SHORT_NAME, version=a.version,
                temporal=(str(s), str(e)))
            if not results:
                print("no granules", s.date()); continue
            files = earthaccess.open(results)
            kw = dict(engine="h5netcdf", chunks="auto", combine="nested",
                      concat_dim="time", parallel=True, data_vars="all")
            parts = [xr.open_mfdataset(files, **kw)]
            for grp in ["product", "geolocation", "support_data"]:
                parts.append(xr.open_mfdataset(files, group=grp, **kw))
            ds = xr.merge(parts)

            if not a.keep_profiles:
                ds = ds.drop_vars([v for v in cfg.TEMPO_PROFILE_VARS
                                   if v in ds.data_vars], errors="ignore")

            c = cfg.CONUS
            lat, lon = ds.latitude, ds.longitude
            lat_sl = (slice(c["lat_min"], c["lat_max"]) if float(lat[0]) < float(lat[-1])
                      else slice(c["lat_max"], c["lat_min"]))
            lon_sl = (slice(c["lon_min"], c["lon_max"]) if float(lon[0]) < float(lon[-1])
                      else slice(c["lon_max"], c["lon_min"]))
            ds.sel(latitude=lat_sl, longitude=lon_sl).to_zarr(fname)

            for d in parts: d.close()
            ds.close(); del parts, ds, files, results
            gc.collect()
            print("wrote", fname, flush=True)
        except Exception as exc:
            print(f"ERROR week {s.date()}: {exc}", flush=True)


if __name__ == "__main__":
    main()
