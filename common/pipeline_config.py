"""Central configuration shared by every algorithm in the pipeline.

Everything here can be overridden by CLI args in the individual algorithms;
these are the project defaults matching the paper (Aug 2, 2023 - Jun 30, 2025)
plus the MAAP/HRRR upgrade decisions.
"""

# ----------------------------- Study window ------------------------------
STUDY_START = "2023-08-02"
STUDY_END   = "2025-06-30"

# ----------------------------- Spatial domain ----------------------------
# TEMPO L3 0.02-deg grid is the COMMON GRID for the whole project
# (road density, NLCD ISP, HRRR regrids, and DL cubes all live on it).
CONUS = dict(lat_min=24.0, lat_max=50.0, lon_min=-125.0, lon_max=-66.5)
TEMPO_RES = 0.02

# ----------------------------- TEMPO -------------------------------------
TEMPO_SHORT_NAME = "TEMPO_NO2_L3"
TEMPO_VERSION = "V03"
TEMPO_GROUPS = ["", "product", "geolocation", "support_data"]  # "" = root/index

# 3-D (vertical-profile) variables are DOWNLOADED (kept in the weekly zarrs
# so nothing is lost) but EXCLUDED from the model feature set by default.
TEMPO_PROFILE_VARS = ["scattering_weights", "gas_profile", "temperature_profile"]

# Curated 2-D feature subset carried into the model table / cubes.
# Filtered by presence at runtime, so harmless if a name is absent in V03.
TEMPO_FEATURES = [
    # product group
    "vertical_column_troposphere", "vertical_column_troposphere_uncertainty",
    "vertical_column_stratosphere", "vertical_column_total",
    "vertical_column_total_uncertainty", "main_data_quality_flag",
    # root
    "weight",
    # geolocation group
    "solar_zenith_angle", "viewing_zenith_angle", "relative_azimuth_angle",
    # support_data group
    "amf_troposphere", "amf_total", "amf_stratosphere",
    "eff_cloud_fraction", "amf_cloud_fraction", "amf_cloud_pressure",
    "albedo", "terrain_height", "snow_ice_fraction",
    "ground_pixel_quality_flag", "fitted_slant_column",
    "fitted_slant_column_uncertainty", "tropopause_pressure",
]

# QC used when building model features (mirrors the paper):
TEMPO_BAD_FLAG = 2            # main_data_quality_flag == 2 -> exclude
TEMPO_TROPO_P98 = 2.600429376902321e16   # 98th-pct cap from original training set

# ----------------------------- HRRR --------------------------------------
HRRR_BUCKET = "hrrrzarr"                 # s3://hrrrzarr (anonymous, us-west-1)
HRRR_S3_REGION = "us-west-1"
# Analysis files ONLY (no forecast files): .../sfc/YYYYMMDD/YYYYMMDD_HHz_anl.zarr
# (level, variable) pairs from the Utah archive:
HRRR_VARIABLES = [
    ("surface",           "HPBL"),    # boundary-layer height  (ERA5 blh analog)
    ("2m_above_ground",   "TMP"),     # 2-m temperature
    ("2m_above_ground",   "RH"),      # 2-m relative humidity
    ("10m_above_ground",  "UGRD"),    # 10-m u wind
    ("10m_above_ground",  "VGRD"),    # 10-m v wind
    ("surface",           "DSWRF"),   # downward shortwave     (ERA5 ssrd analog)
    ("surface",           "PRES"),    # surface pressure
    ("surface",           "FRICV"),   # friction velocity      (ERA5 zust analog)
    ("surface",           "GUST"),    # wind gust speed
]

# ----------------------------- AQS ----------------------------------------
AQS_URL = "https://aqs.epa.gov/aqsweb/airdata/hourly_42602_{year}.zip"
AQS_YEARS = [2023, 2024, 2025]
CAPS_PATTERN = "CAPS|Cavity.Attenuated|T500U|N500"
EXCLUDE_STATES = [15]  # Hawaii

# ----------------------------- TIGER / NLCD -------------------------------
TIGER_YEAR = 2025
TIGER_ROAD_SOURCE = "PRISEC"           # or "ALL"
TIGER_MTFCC_KEEP = ["S1100", "S1200"]
EQUAL_AREA_CRS = "EPSG:5070"

# Annual NLCD fractional impervious surface (MRLC). {year} in {2023, 2024}.
NLCD_URL = ("https://s3-us-west-2.amazonaws.com/mrlc/"
            "Annual_NLCD_FctImp_{year}_CU_C1V1.tif")
NLCD_YEARS = [2023, 2024]
