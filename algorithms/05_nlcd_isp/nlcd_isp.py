#!/usr/bin/env python
"""NLCD fractional impervious surface (%): station L3-footprint means and a
full 0.02-deg grid aggregate, for each NLCD year (2023, 2024).

Station mode reproduces the notebook exactly: the 0.02-deg L3 pixel footprint
around each station is projected to the NLCD CRS and the windowed mean of
valid (0-100) 30-m cells is taken.
Grid mode aggregates the whole raster block-wise to the TEMPO grid mean.

Downloads Annual NLCD FctImp CONUS GeoTIFF per year (windowed reads keep RAM
small). Queue: maap-dps-worker-16gb.
Args: --years 2023,2024  --stations <parquet>  --grid (flag)
"""
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from common import pipeline_config as cfg
from common.maap_utils import tempo_grid, centers_to_edges


def download(url, dest):
    import requests
    if os.path.exists(dest):
        return dest
    print("downloading", url, flush=True)
    with requests.get(url, stream=True, timeout=(30, 600)) as r:
        r.raise_for_status()
        with open(dest + ".part", "wb") as f:
            for chunk in r.iter_content(1 << 22):
                f.write(chunk)
    os.replace(dest + ".part", dest)
    return dest


def station_footprints(src, stations, dlat, dlon):
    import rasterio
    from rasterio.windows import from_bounds, Window, transform as wtransform
    from rasterio.features import geometry_mask
    from pyproj import Transformer
    from shapely.geometry import box
    tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
    vals = []
    for _, r in stations.iterrows():
        lat, lon = r["Latitude"], r["Longitude"]
        cx = [lon - dlon/2, lon + dlon/2, lon + dlon/2, lon - dlon/2]
        cy = [lat - dlat/2, lat - dlat/2, lat + dlat/2, lat + dlat/2]
        xs, ys = tr.transform(cx, cy)
        poly = box(min(xs), min(ys), max(xs), max(ys))
        w = from_bounds(*poly.bounds, src.transform).intersection(
            Window(0, 0, src.width, src.height))
        if w.width < 1 or w.height < 1:
            vals.append(np.nan); continue
        chip = src.read(1, window=w)
        mask = geometry_mask([poly], chip.shape, wtransform(w, src.transform),
                             invert=True)
        v = chip[mask]
        v = v[(v >= 0) & (v <= 100)]
        vals.append(float(np.nanmean(v)) if v.size else np.nan)
    return np.array(vals, "float32")


def grid_aggregate(src, lat_c, lon_c):
    """Mean impervious % per 0.02-deg cell via projected block scan."""
    import rasterio
    from pyproj import Transformer
    lat_e, lon_e = centers_to_edges(lat_c), centers_to_edges(lon_c)
    ssum = np.zeros((lat_c.size, lon_c.size)); cnt = np.zeros_like(ssum)
    tr = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
    for _, w in src.block_windows(1):
        chip = src.read(1, window=w).astype("float32")
        ok = (chip >= 0) & (chip <= 100)
        if not ok.any():
            continue
        rows, cols = np.where(ok)
        xs, ys = rasterio.transform.xy(rasterio.windows.transform(w, src.transform),
                                       rows, cols)
        lons, lats = tr.transform(np.asarray(xs), np.asarray(ys))
        i = np.searchsorted(lat_e, lats) - 1
        j = np.searchsorted(lon_e, lons) - 1
        m = (i >= 0) & (i < lat_c.size) & (j >= 0) & (j < lon_c.size)
        np.add.at(ssum, (i[m], j[m]), chip[ok][m])
        np.add.at(cnt, (i[m], j[m]), 1)
    with np.errstate(invalid="ignore"):
        return (ssum / cnt).astype("float32")


def main():
    import rasterio, xarray as xr
    p = argparse.ArgumentParser()
    p.add_argument("--years", default=",".join(map(str, cfg.NLCD_YEARS)))
    p.add_argument("--stations", default="input/station_lat_lon.parquet")
    p.add_argument("--grid", action="store_true")
    a = p.parse_args()
    os.makedirs("output", exist_ok=True)

    st = pd.read_parquet(a.stations)
    lat_c, lon_c = tempo_grid(**cfg.CONUS, res=cfg.TEMPO_RES)
    dlat = dlon = cfg.TEMPO_RES

    grids = {}
    for year in [int(y) for y in a.years.split(",")]:
        tif = download(cfg.NLCD_URL.format(year=year), f"nlcd_{year}.tif")
        with rasterio.open(tif) as src:
            st[f"imperv_{year}_footprint"] = station_footprints(src, st, dlat, dlon)
            print(f"{year}: {st[f'imperv_{year}_footprint'].notna().sum()} stations matched")
            if a.grid:
                grids[year] = grid_aggregate(src, lat_c, lon_c)
    st.to_parquet("output/nlcd_isp_stations.parquet", index=False)
    if grids:
        ds = xr.Dataset({f"imperv_{y}": (("latitude", "longitude"), g)
                         for y, g in grids.items()},
                        coords=dict(latitude=lat_c, longitude=lon_c),
                        attrs=dict(units="percent", source="Annual NLCD FctImp"))
        ds.to_netcdf("output/nlcd_isp_tempo_grid.nc")
    print("done")


if __name__ == "__main__":
    main()
