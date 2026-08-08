"""Shared helpers: Earthdata login inside DPS workers, S3 filesystems, grids."""
import os
import numpy as np


def edl_login():
    """Authenticate earthaccess inside a DPS worker.

    Order of attempts:
      1. Existing ~/.netrc (works interactively in MAAP workspaces)
      2. EDL_USERNAME / EDL_PASSWORD environment variables
      3. MAAP secrets named EDL_USERNAME / EDL_PASSWORD (set once via
         maap.secrets.add_secret in your workspace; DPS jobs can read them)
    """
    import earthaccess
    try:
        auth = earthaccess.login(strategy="netrc")
        if auth.authenticated:
            return auth
    except Exception:
        pass
    user, pw = os.environ.get("EDL_USERNAME"), os.environ.get("EDL_PASSWORD")
    if not (user and pw):
        try:
            from maap.maap import MAAP
            m = MAAP()
            user = m.secrets.get_secret("EDL_USERNAME")
            pw = m.secrets.get_secret("EDL_PASSWORD")
        except Exception:
            user = pw = None
    if user and pw:
        os.environ["EARTHDATA_USERNAME"] = user
        os.environ["EARTHDATA_PASSWORD"] = pw
        return earthaccess.login(strategy="environment")
    raise RuntimeError(
        "No Earthdata credentials. Add MAAP secrets EDL_USERNAME/EDL_PASSWORD "
        "or pass env vars, or provide ~/.netrc."
    )


def hrrr_fs():
    """Anonymous S3 filesystem for the Utah hrrrzarr bucket."""
    import s3fs
    return s3fs.S3FileSystem(anon=True, client_kwargs={"region_name": "us-west-1"})


def tempo_grid(lat_min=24.0, lat_max=50.0, lon_min=-125.0, lon_max=-66.5,
               res=0.02, snap_file=None):
    """Return (lat_centers, lon_centers) of the common 0.02-deg grid.

    If snap_file (a weekly TEMPO zarr) is given, read the true L3 coordinate
    vectors from it instead of synthesizing them -- preferred, exactly matching
    the road-density approach in the original workflow.
    """
    if snap_file:
        import xarray as xr
        t = xr.open_zarr(snap_file)
        lat = np.asarray(t["latitude"].values, dtype="float64")
        lon = np.asarray(t["longitude"].values, dtype="float64")
        lat = lat[(lat >= lat_min) & (lat <= lat_max)]
        lon = lon[(lon >= lon_min) & (lon <= lon_max)]
        return lat, lon
    lon = np.round(np.arange(lon_min + res / 2, lon_max, res), 6)
    lat = np.round(np.arange(lat_min + res / 2, lat_max, res), 6)
    return lat, lon


def centers_to_edges(c):
    d = np.diff(c).mean()
    return np.concatenate([[c[0] - d / 2], (c[:-1] + c[1:]) / 2, [c[-1] + d / 2]])


def month_hours(year, month):
    """All UTC hourly timestamps within a calendar month."""
    import pandas as pd
    start = pd.Timestamp(year=year, month=month, day=1)
    end = start + pd.offsets.MonthBegin(1)
    return pd.date_range(start, end, freq="h", inclusive="left")
