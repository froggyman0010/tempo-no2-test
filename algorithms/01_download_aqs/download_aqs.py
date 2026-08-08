#!/usr/bin/env python
"""Download + clean EPA AQS hourly NO2 (param 42602) -> parquet.

Reproduces the notebook's cleaning: unique siteID, GMT + local datetimes,
CAPS-priority de-duplication, Hawaii removal, study-window clip.

Outputs (./output):
  aqs_no2_clean.parquet          one row per (siteID, DateTime)
  station_lat_lon.parquet        unique stations (for TEMPO/HRRR sampling)
Memory: < 8 GB.  Queue: maap-dps-worker-8gb.
"""
import argparse, sys, os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from common import pipeline_config as cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", default=cfg.STUDY_START)
    p.add_argument("--end", default=cfg.STUDY_END)
    p.add_argument("--years", default=",".join(map(str, cfg.AQS_YEARS)))
    a = p.parse_args()
    os.makedirs("output", exist_ok=True)

    frames = []
    for year in [int(y) for y in a.years.split(",")]:
        url = cfg.AQS_URL.format(year=year)
        print("reading", url, flush=True)
        frames.append(pd.read_csv(url, parse_dates=["Date GMT"]))
    no2 = pd.concat(frames, ignore_index=True)

    no2["DateTime"] = pd.to_datetime(no2["Date GMT"].astype(str) + " " + no2["Time GMT"])
    no2["local_datetime"] = pd.to_datetime(no2["Date Local"].astype(str) + " " + no2["Time Local"])
    no2 = no2.rename(columns={"State Code": "state", "County Code": "county",
                              "Sample Measurement": "no2"})
    no2["siteID"] = (no2["state"].astype(str) + no2["county"].astype(str)
                     + no2["Site Num"].astype(str))
    no2 = no2[["state", "county", "siteID", "Latitude", "Longitude", "DateTime",
               "local_datetime", "no2", "MDL", "Method Name"]]

    # study window + drop Hawaii
    no2 = no2[(no2["DateTime"] >= a.start) & (no2["DateTime"] <= f"{a.end} 23:59:59")]
    no2 = no2[~pd.to_numeric(no2["state"], errors="coerce").isin(cfg.EXCLUDE_STATES)]

    # CAPS-priority de-duplication (multiple sensors at one site-hour)
    no2["method_type"] = np.where(
        no2["Method Name"].str.contains(cfg.CAPS_PATTERN, case=False, na=False),
        "CAPS", "Non-CAPS")
    caps = no2[no2["method_type"] == "CAPS"]
    non = no2[no2["method_type"] != "CAPS"]
    clean = pd.concat([caps, non]).drop_duplicates(subset=["siteID", "DateTime"],
                                                   keep="first")
    print(f"rows: raw={len(no2):,}  deduped={len(clean):,}")

    clean.to_parquet("output/aqs_no2_clean.parquet", index=False)
    (clean.groupby("siteID")[["Latitude", "Longitude"]].first().reset_index()
          .to_parquet("output/station_lat_lon.parquet", index=False))
    print("wrote output/aqs_no2_clean.parquet + station_lat_lon.parquet")


if __name__ == "__main__":
    main()
