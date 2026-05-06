# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Download input data
#
# Downloads all data needed for the analysis notebooks into `data/` (gitignored).
# Run once after cloning.
#
# **Downloads**
# 1. AR6 Scenarios Database — R10 regions v1.1 (IIASA, ~1.1 GB unzipped)
# 2. AR6 historical emissions — EDGAR/RCMIP, World only (IIASA, ~6 KB)
# 3. PRIMAP-hist v2.5.1 — observed GHG by country 1750–2022 (Gütschow et al. 2024,
#    Zenodo 10.5281/zenodo.10705513, ~73 MB)
#
# The R10 country mapping (`data/r10_country_mapping.csv`) is tracked in git.

# %%
import urllib.request
import zipfile
from pathlib import Path

from local import DATA_DIR

DATA_DIR.mkdir(exist_ok=True)

# ── helpers ──────────────────────────────────────────────────────────────────

# IIASA server requires a browser-style User-Agent header
_IIASA_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; research-download)"}


def _download(url: str, dest: Path, label: str, headers: dict | None = None) -> None:
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req) as resp, open(dest, "wb") as fh:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        while chunk := resp.read(1 << 16):
            fh.write(chunk)
            downloaded += len(chunk)
            if total:
                print(
                    f"\r  {label}: {downloaded / total * 100:.1f}%"
                    f"  ({downloaded / 1e6:.0f} / {total / 1e6:.0f} MB)",
                    end="",
                    flush=True,
                )
    print()


# %% [markdown]
# ## 1 — AR6 Scenarios Database (R10 regions v1.1)

# %%
SCENARIOS_URL = (
    "https://db1.ene.iiasa.ac.at/ar6-public-api/rest/v2.1/files/direct"
    "/803eaf88888f18ed23a1113d1e71e555"
    "/1668008174375-AR6_Scenarios_Database_R10_regions_v1.1.csv.zip"
)
SCENARIOS_ZIP = DATA_DIR / "AR6_Scenarios_Database_R10_regions_v1.1.csv.zip"
SCENARIOS_CSV = (
    DATA_DIR
    / "1668008174375-AR6_Scenarios_Database_R10_regions_v1"
    / "AR6_Scenarios_Database_R10_regions_v1.1.csv"
)

if SCENARIOS_CSV.exists():
    print(
        f"Scenario database already present ({SCENARIOS_CSV.stat().st_size / 1e9:.2f} GB)"
    )
else:
    print("Downloading AR6 Scenarios Database (~200 MB zip, ~1.1 GB unzipped)…")
    _download(SCENARIOS_URL, SCENARIOS_ZIP, "scenarios", headers=_IIASA_HEADERS)
    print("Extracting…")
    with zipfile.ZipFile(SCENARIOS_ZIP) as zf:
        zf.extractall(DATA_DIR)
    SCENARIOS_ZIP.unlink()
    print(f"Done → {SCENARIOS_CSV}")

# %% [markdown]
# ## 2 — AR6 historical emissions (EDGAR/RCMIP, World region)

# %%
HIST_URL = (
    "https://db1.ene.iiasa.ac.at/ar6-public-api/rest/v2.1/files/direct"
    "/de4ad8c6af0c325af310bb2dafd52b78"
    "/1668004958772-AR6_historical_emissions.zip"
)
HIST_ZIP = DATA_DIR / "AR6_historical_emissions.zip"
HIST_CSV = DATA_DIR / "AR6_historical_emissions.csv"

if HIST_CSV.exists():
    print(
        f"AR6 historical emissions already present ({HIST_CSV.stat().st_size / 1e3:.0f} KB)"
    )
else:
    print("Downloading AR6 historical emissions (~6 KB)…")
    _download(HIST_URL, HIST_ZIP, "historical", headers=_IIASA_HEADERS)
    with zipfile.ZipFile(HIST_ZIP) as zf:
        zf.extractall(DATA_DIR)
    HIST_ZIP.unlink()
    print(f"Done → {HIST_CSV}")

# %% [markdown]
# ## 3 — PRIMAP-hist v2.5.1 (observed GHG by country, 1750–2022)
#
# Gütschow, J. et al. (2024). The PRIMAP-hist national historical emissions
# time series (1750-2022) v2.5.1. Zenodo. https://doi.org/10.5281/zenodo.10705513
#
# Used to construct observed historical R10-regional emissions via
# `data/r10_country_mapping.csv`.

# %%
PRIMAP_URL = (
    "https://zenodo.org/api/records/10705513/files"
    "/Guetschow_et_al_2024-PRIMAP-hist_v2.5.1_final_27-Feb-2024.csv/content"
)
PRIMAP_CSV = DATA_DIR / "primap-hist_v2.5.1.csv"

if PRIMAP_CSV.exists():
    print(f"PRIMAP-hist already present ({PRIMAP_CSV.stat().st_size / 1e6:.0f} MB)")
else:
    print("Downloading PRIMAP-hist v2.5.1 (~73 MB)…")
    _download(PRIMAP_URL, PRIMAP_CSV, "PRIMAP-hist")
    print(f"Done → {PRIMAP_CSV}")

# %% [markdown]
# ## Quick sanity check

# %%
import pandas as pd

mapping = pd.read_csv(DATA_DIR / "r10_country_mapping.csv", comment="#").dropna(
    subset=["iso3"]
)

df_primap = pd.read_csv(PRIMAP_CSV, low_memory=False)
sub = df_primap[
    (df_primap["scenario (PRIMAP-hist)"] == "HISTCR")
    & (df_primap["entity"] == "KYOTOGHG (AR6GWP100)")
    & (df_primap["category (IPCC2006_PRIMAP)"] == "M.0.EL")
].merge(mapping, left_on="area (ISO3)", right_on="iso3")

r10_2010 = sub.groupby("r10_region")["2010"].sum() / 1e6
print("PRIMAP-hist Kyoto Gases (excl. LULUCF) by R10 region, 2010 [GtCO₂eq yr⁻¹]:")
print(r10_2010.sort_values(ascending=False).round(2).to_string())
print(f"\nGlobal total: {r10_2010.sum():.2f} GtCO₂eq yr⁻¹")
