---
name: AR6 Scenarios Database setup
description: Data management decisions and structure for AR6 R10 scenario database
type: project
---

Using AR6 Scenarios Database R10 regions v1.1 (IIASA).
Data lives in `data/` (gitignored, 1.2 GB). Notebooks download via `000_download_data.py`.
Download URL: https://db1.ene.iiasa.ac.at/ar6-public-api/rest/v2.1/files/direct/803eaf88888f18ed23a1113d1e71e555/1668008174375-AR6_Scenarios_Database_R10_regions_v1.1.csv.zip

**Why:** 1.2 GB too large for GitLab; download notebook pattern preferred for reproducibility.
**How to apply:** Always use `from local import DATA_DIR` for data paths in notebooks; never hardcode paths.

CurPol scenarios with Kyoto Gases (Emissions|Kyoto Gases, Mt CO2-equiv/yr):
- COFFEE 1.1 / CO_CurPol — 10 R10 regions, starts 2010
- GCAM-USA 5.3 / EN_NP_CurPol — R10NORTH_AM only (USA-focused model)
- IMAGE 3.0 / CO_CurPol — 5 of 10 R10 regions, starts 2005
- REMIND-MAgPIE 1.7-3.0 / CO_CurPol — 11 regions (incl. R10ROWO), starts 2005
- WITCH 5.0 / CO_CurPol — 10 R10 regions, starts 2005

PR_CurPol_EI (GEMINI-E3, ICES-XPS) has no Kyoto Gases variable in R10 data.

Historical data in the database: only calibration anchor years (2005, 2010) for CurPol models.
No dedicated historical scenario. For pre-2005 history, needs external source (PRIMAP-hist or EDGAR v6.0).
