#!/usr/bin/env python
"""TIGER/Line road-length density (km/km^2) on the TEMPO 0.02-deg grid.

DPS port of the Colab road-density cell: robust downloader (retry, atomic
write, zip validation), lengths in EPSG:5070, tiled intersection, outputs
NetCDF on the common grid + per-station samples.

Args: --source PRISEC|ALL  --tiger-year  --mtfcc S1100,S1200[,S1400]
      --stations (file input, optional -> station samples parquet)
Queue: PRISEC fits 16 GB; ALL (3,100 county files) -> maap-dps-worker-64gb.
"""
import argparse, os, sys, time, zipfile
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from common import pipeline_config as cfg
from common.maap_utils import tempo_grid, centers_to_edges

CONUS_FIPS = ["01","04","05","06","08","09","10","11","12","13","16","17","18",
              "19","20","21","22","23","24","25","26","27","28","29","30","31",
              "32","33","34","35","36","37","38","39","40","41","42","44","45",
              "46","47","48","49","50","51","53","54","55","56"]


def fetch_zip(session, url, dest, attempts=4):
    if os.path.exists(dest) and zipfile.is_zipfile(dest):
        return dest
    if os.path.exists(dest):
        os.remove(dest)
    tmp = dest + ".part"
    for i in range(attempts):
        try:
            with session.get(url, stream=True, timeout=(30, 300)) as r:
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        if chunk: f.write(chunk)
            if not zipfile.is_zipfile(tmp):
                raise IOError("not a zip")
            os.replace(tmp, dest)
            return dest
        except Exception as e:
            if os.path.exists(tmp): os.remove(tmp)
            if i == attempts - 1:
                print(f"  ! {os.path.basename(dest)}: {e}")
                return None
            time.sleep(1.5 * (i + 1))


def main():
    import geopandas as gpd
    import requests, xarray as xr
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    from shapely.geometry import box

    p = argparse.ArgumentParser()
    p.add_argument("--source", default=cfg.TIGER_ROAD_SOURCE, choices=["PRISEC", "ALL"])
    p.add_argument("--tiger-year", type=int, default=cfg.TIGER_YEAR)
    p.add_argument("--mtfcc", default=",".join(cfg.TIGER_MTFCC_KEEP))
    p.add_argument("--stations", default="")
    a = p.parse_args()
    os.makedirs("output", exist_ok=True)
    work = "work"; os.makedirs(work, exist_ok=True)

    sess = requests.Session()
    sess.mount("https://", HTTPAdapter(max_retries=Retry(
        total=4, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])))
    base = f"https://www2.census.gov/geo/tiger/TIGER{a.tiger_year}"

    if a.source == "PRISEC":
        targets = [(s, f"{base}/PRISECROADS/tl_{a.tiger_year}_{s}_prisecroads.zip",
                    f"{work}/prisec_{s}.zip") for s in CONUS_FIPS]
    else:
        cz = fetch_zip(sess, f"{base}/COUNTY/tl_{a.tiger_year}_us_county.zip",
                       f"{work}/counties.zip")
        cdf = gpd.read_file(f"zip://{cz}", engine="pyogrio")
        fips = sorted(cdf[cdf["STATEFP"].isin(CONUS_FIPS)]["GEOID"])
        targets = [(g, f"{base}/ROADS/tl_{a.tiger_year}_{g}_roads.zip",
                    f"{work}/roads_{g}.zip") for g in fips]

    mtfcc = a.mtfcc.split(",")
    parts, missing = [], []
    for key, url, dest in targets:
        z = fetch_zip(sess, url, dest)
        if z is None:
            missing.append(key); continue
        g = gpd.read_file(f"zip://{z}", engine="pyogrio")
        if "MTFCC" in g.columns:
            g = g[g["MTFCC"].isin(mtfcc)]
        parts.append(g[["geometry"]])
        print("loaded", key, len(g), flush=True)
    if missing:
        print("MISSING (re-run to retry):", missing)
    roads = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs)
    roads = roads.to_crs(cfg.EQUAL_AREA_CRS)

    lat_c, lon_c = tempo_grid(**cfg.CONUS, res=cfg.TEMPO_RES)
    lon_e, lat_e = centers_to_edges(lon_c), centers_to_edges(lat_c)
    dens = np.zeros((lat_c.size, lon_c.size), "float64")

    # tiled length-in-cell: iterate 2-deg tiles to bound memory
    tile = 2.0
    for lo0 in np.arange(cfg.CONUS["lon_min"], cfg.CONUS["lon_max"], tile):
        for la0 in np.arange(cfg.CONUS["lat_min"], cfg.CONUS["lat_max"], tile):
            tile_wgs = gpd.GeoSeries([box(lo0, la0, lo0 + tile, la0 + tile)],
                                     crs="EPSG:4326").to_crs(cfg.EQUAL_AREA_CRS)
            sub = roads[roads.intersects(tile_wgs.iloc[0])]
            if sub.empty:
                continue
            ii = np.where((lat_c >= la0 - 0.02) & (lat_c <= la0 + tile + 0.02))[0]
            jj = np.where((lon_c >= lo0 - 0.02) & (lon_c <= lo0 + tile + 0.02))[0]
            cells, index = [], []
            for i in ii:
                for j in jj:
                    cells.append(box(lon_e[j], lat_e[i], lon_e[j+1], lat_e[i+1]))
                    index.append((i, j))
            grid = gpd.GeoDataFrame(dict(i=[x[0] for x in index],
                                         j=[x[1] for x in index]),
                                    geometry=cells, crs="EPSG:4326").to_crs(cfg.EQUAL_AREA_CRS)
            joined = gpd.sjoin(grid, sub, how="inner", predicate="intersects")
            for (i, j), rows in joined.groupby(["i", "j"]):
                cell = grid[(grid.i == i) & (grid.j == j)].geometry.iloc[0]
                seg = sub.loc[rows.index_right.unique()].intersection(cell)
                length_km = seg.length.sum() / 1000.0
                area_km2 = cell.area / 1e6
                dens[i, j] = length_km / area_km2
            print(f"tile {lo0},{la0} done", flush=True)

    ds = __import__("xarray").Dataset(
        {"road_density": (("latitude", "longitude"), dens.astype("float32"))},
        coords=dict(latitude=lat_c, longitude=lon_c),
        attrs=dict(units="km/km2", source=f"TIGER{a.tiger_year} {a.source}",
                   mtfcc=",".join(mtfcc)))
    ds.to_netcdf("output/road_density_tempo_grid.nc")

    if a.stations:
        st = pd.read_parquet(a.stations)
        i = np.abs(lat_c[:, None] - st["Latitude"].values[None]).argmin(0)
        j = np.abs(lon_c[:, None] - st["Longitude"].values[None]).argmin(0)
        st["road_density"] = dens[i, j].astype("float32")
        st.to_parquet("output/road_density_stations.parquet", index=False)
    print("done")


if __name__ == "__main__":
    main()
