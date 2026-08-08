# %% [markdown]
# # Control notebook — TEMPO surface-NO2 MAAP pipeline
# Submits/monitors all DPS jobs. Input kwarg names MATCH the registered YAML
# input names exactly (no dashes): e.g. year, month, tempo_dir, aqs, roads_nc.
# File inputs must be URLs/S3 paths DPS can download; positional inputs are
# plain strings passed to run.sh in registered order.

# %%
import time
import pandas as pd
from maap.maap import MAAP
maap = MAAP()

USERNAME = "YOUR_MAAP_USERNAME"          # e.g. s0010aaa
PRIV = f"s3://maap-ops-workspace/{USERNAME}/dps_output"
STUDY_START, STUDY_END = "2023-08-02", "2025-06-30"
VER = "main"

# %% [markdown]
# ## 0. One-time: Earthdata credentials as MAAP secrets (for TEMPO jobs)

# %%
# maap.secrets.add_secret("EDL_USERNAME", "your_edl_user")
# maap.secrets.add_secret("EDL_PASSWORD", "your_edl_password")

# %% [markdown]
# ## 1. Register all algorithms (repo already pushed; YAMLs in registration/)

# %%
import glob
for yml in sorted(glob.glob("../registration/*.yml")):
    print("Registering", yml)
    r = maap.register_algorithm_from_yaml_file(yml)
    print(r.text[:200]); time.sleep(2)

# %% [markdown]
# ## 2. AQS (single job) — positional: start, end

# %%
aqs_job = maap.submitJob(identifier="aqs",
                         algo_id="no2_download_aqs", version=VER,
                         queue="maap-dps-worker-8gb",
                         start=STUDY_START, end=STUDY_END)
print(aqs_job)

# %%
def wait(jobs, poll=60):
    jobs = jobs if isinstance(jobs, list) else [jobs]
    while True:
        st = [maap.getJobStatus(j.id if hasattr(j, "id") else j) for j in jobs]
        print(st)
        if all(s in ("Succeeded", "Success", "job-completed",
                     "Failed", "job-failed") for s in st):
            return st
        time.sleep(poll)

wait(aqs_job)
print(maap.getJobResult(aqs_job.id))   # copy the product dir it prints

# %%
# Fill these in from the AQS job's Products path:
AQS_PARQUET = f"{PRIV}/no2_download_aqs/main/.../aqs_no2_clean.parquet"
STATIONS    = f"{PRIV}/no2_download_aqs/main/.../station_lat_lon.parquet"

# %% [markdown]
# ## 3. Static features
# roads: positional source, mtfcc; file stations (optional)
# nlcd : positional years, grid_flag; file stations (required)

# %%
roads_job = maap.submitJob(identifier="roads",
                           algo_id="no2_road_density", version=VER,
                           queue="maap-dps-worker-64gb",
                           source="PRISEC", mtfcc="S1100,S1200",
                           stations=STATIONS)
nlcd_job = maap.submitJob(identifier="nlcd",
                          algo_id="no2_nlcd_isp", version=VER,
                          queue="maap-dps-worker-16gb",
                          years="2023,2024", grid_flag="true",
                          stations=STATIONS)

# %% [markdown]
# ## 4. TEMPO — one job per month (positional: start, end, version)

# %%
months = pd.period_range(STUDY_START, STUDY_END, freq="M")
tempo_jobs = []
for m in months:
    s = max(pd.Timestamp(STUDY_START), m.start_time).date()
    e = min(pd.Timestamp(STUDY_END), m.end_time).date()
    j = maap.submitJob(identifier=f"tempo_{m}",
                       algo_id="no2_download_tempo", version=VER,
                       queue="maap-dps-worker-32gb",
                       start=str(s), end=str(e), tempo_version="V03")
    tempo_jobs.append(j)
print(len(tempo_jobs), "TEMPO jobs submitted")

# %% [markdown]
# ## 5. HRRR — one job per month per mode (positional: year, month, mode)

# %%
hrrr_jobs = []
for m in months:
    for mode in ("points", "grid"):
        j = maap.submitJob(identifier=f"hrrr_{mode}_{m}",
                           algo_id="no2_extract_hrrr", version=VER,
                           queue="maap-dps-worker-16gb",
                           year=str(m.year), month=str(m.month), mode=mode,
                           stations=STATIONS if mode == "points" else "")
        hrrr_jobs.append(j)
print(len(hrrr_jobs), "HRRR jobs submitted")

# %% [markdown]
# ## 6. Merge station table (after 2-5 finish)
# positional: tempo_dir, hrrr_dir; files: aqs, roads, nlcd

# %%
TEMPO_DIR = f"{PRIV}/no2_download_tempo"
HRRR_DIR  = f"{PRIV}/no2_extract_hrrr"
ROADS_ST  = f"{PRIV}/no2_road_density/main/.../road_density_stations.parquet"
NLCD_ST   = f"{PRIV}/no2_nlcd_isp/main/.../nlcd_isp_stations.parquet"

merge_job = maap.submitJob(identifier="merge",
                           algo_id="no2_merge_table", version=VER,
                           queue="maap-dps-worker-64gb",
                           tempo_dir=TEMPO_DIR, hrrr_dir=HRRR_DIR,
                           aqs=AQS_PARQUET, roads=ROADS_ST, nlcd=NLCD_ST)

# %% [markdown]
# ## 7. Monthly cubes for DL
# positional: year, month, tempo_dir, hrrr_grid; files: aqs, roads_nc, nlcd_nc

# %%
ROADS_NC = f"{PRIV}/no2_road_density/main/.../road_density_tempo_grid.nc"
NLCD_NC  = f"{PRIV}/no2_nlcd_isp/main/.../nlcd_isp_tempo_grid.nc"
cube_jobs = []
for m in months:
    tag = f"{m.year}{m.month:02d}"
    j = maap.submitJob(identifier=f"cube_{m}",
                       algo_id="no2_build_cubes", version=VER,
                       queue="maap-dps-worker-64gb",
                       year=str(m.year), month=str(m.month),
                       tempo_dir=TEMPO_DIR,
                       hrrr_grid=f"{HRRR_DIR}/main/.../hrrr_grid_{tag}.zarr",
                       aqs=AQS_PARQUET, roads_nc=ROADS_NC, nlcd_nc=NLCD_NC)
    cube_jobs.append(j)

# %% [markdown]
# ## 8. Training

# %%
TABLE = f"{PRIV}/no2_merge_table/main/.../model_table.parquet"
xgb_job = maap.submitJob(identifier="xgb",
                         algo_id="no2_train_xgb", version=VER,
                         queue="maap-dps-cuny-worker-512gb",
                         table=TABLE, shap_sample="200000")

# %%
CUBES = f"{PRIV}/no2_build_cubes"
train_m = ",".join(str(m).replace("-", "") for m in months[:-3])
val_m   = ",".join(str(m).replace("-", "") for m in months[-3:])
dl_job = maap.submitJob(identifier="dl",
                        algo_id="no2_train_dl", version=VER,
                        queue="maap-dps-worker-32vcpu-64gb",
                        cubes_dir=CUBES, months=train_m,
                        val_months=val_m, epochs="20")

# %% [markdown]
# ## 9. Monitoring

# %%
r = maap.listJobs(algo_id="no2_download_tempo", version=VER,
                  get_job_details=False)
print(r.text[:2000])
