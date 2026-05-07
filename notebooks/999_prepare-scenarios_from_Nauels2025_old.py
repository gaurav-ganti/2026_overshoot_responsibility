# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -pycharm
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.14.0
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Prepare scenarios

# %%
# %load_ext nb_black

# %%
import logging

# Increase the level to reduce the number of log messages
LOGGING_LEVEL = logging.INFO

LOGGER = logging.getLogger("pipeline")
LOGGER.setLevel(LOGGING_LEVEL)
# have to set root logger too to get messages to come through
logging.getLogger().setLevel(LOGGING_LEVEL)

logFormatter = logging.Formatter(
    "%(asctime)s %(name)s %(threadName)s - %(levelname)s:  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
stdoutHandler = logging.StreamHandler()
stdoutHandler.setFormatter(logFormatter)

logging.getLogger().addHandler(stdoutHandler)

# %%
import os
import datetime
from glob import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pooch
import pymagicc

import scmdata
import tqdm.autonotebook as tqdman
from climate_assessment.cli import _setup_logging
from climate_assessment.harmonization_and_infilling import harmonization_and_infilling
import climate_assessment.harmonization_and_infilling
import climate_assessment.infilling
import utils

# %%
out_dir = os.path.join(utils.PROCESSED_DATA_DIR, "emissions")
os.makedirs(out_dir, exist_ok=True)
out_dir

# %% [markdown]
# ## SSP scenarios

# %%
rcmip_fname = pooch.retrieve(
    "https://rcmip-protocols-au.s3-ap-southeast-2.amazonaws.com/v5.1.0/rcmip-emissions-annual-means-v5-1-0.csv",
    known_hash="2af9f90c42f9baa813199a902cdd83513fff157a0f96e1d1e6c48b58ffb8b0c1",
)

# %%
rcmip_emms = scmdata.ScmRun(rcmip_fname, lowercase_cols=True)
rcmip_emms

# %%
ssp_scenarios = (
    (
        rcmip_emms.filter(
            scenario=["ssp119", "ssp126", "ssp245", "ssp370", "ssp585"],
            region="World",
            variable=[
                "Emissions|CO2|MAGICC Fossil and Industrial",
                "Emissions|CO2|MAGICC AFOLU",
                "Emissions|VOC",
                "Emissions|Sulfur",
                "Emissions|OC",
                "Emissions|NOx",
                "Emissions|NH3",
                "Emissions|N2O",
                "Emissions|CO",
                "Emissions|CH4",
                "Emissions|BC",
                "Emissions|Montreal Gases|*",
                "Emissions|F-Gases|*",
            ],
            year=range(2015, 2301),
        ).drop_meta(["activity_id", "mip_era"])
    )
    .convert_unit(
        "Gt C/yr",
        variable="Emissions|CO2*",
    )
    .convert_unit("Mt N2ON/yr", variable="Emissions|N2O", context="N2O_conversions")
    .convert_unit("Mt S/yr", variable="Emissions|Sulfur", context="N2O_conversions")
    .drop_meta("unit_context")
)

ssp_scenarios.timeseries()

# %%
ssp_scenarios.filter(variable="Emissions|CO2*").lineplot(style="variable")


# %%
def rename_variable(invar):
    if "F-Gases" in invar or "Montreal" in invar:
        bits = invar.split("|")
        out = "|".join([bits[0], bits[-1]]).replace("HFC4310mee", "HFC4310")
    else:
        out = invar

    return out.replace("NMVOC", "VOC").replace("SOx", "Sulfur")


def update_unit(inunit):
    return inunit.replace("mee", "")


def _rcmip_to_openscm_runner(inrun):
    out = inrun.copy()
    out["variable"] = out["variable"].apply(rename_variable)
    out["unit"] = out["unit"].apply(update_unit)

    return out


# %%
montreal_emissions = set(
    ssp_scenarios.filter(variable="*Montreal*")["variable"]
    .apply(rename_variable)
    .unique()
)
display(montreal_emissions)

aerosol_emissions = {
    "Emissions|Sulfur",
    "Emissions|BC",
    "Emissions|CO",
    "Emissions|NH3",
    "Emissions|NOx",
    "Emissions|OC",
    "Emissions|VOC",
}
display(aerosol_emissions)

other_ghgs = (
    set([rename_variable(v) for v in ssp_scenarios["variable"].unique()])
    - montreal_emissions
    - aerosol_emissions
)
other_ghgs

# %%
ssp_scenarios = _rcmip_to_openscm_runner(ssp_scenarios)
display(len(ssp_scenarios.get_unique_meta("variable")))
ssp_scenarios.get_unique_meta("variable")


# %% [markdown]
# ## Create phase out versions of SSPs

# %%
def set_to_zero_from_year(inp, year):
    ts = inp.timeseries(time_axis="year")
    ts.loc[:, year:] = 0

    return scmdata.ScmRun(ts)


def calc_sf(y, drop_year, phase_out_years, floor):
    if y < drop_year:
        return 1

    if y >= drop_year + 5 * phase_out_years:
        return floor

    return floor + (1 - floor) * np.exp(-(y - drop_year) / phase_out_years)


def exponential_phase_out(inp, drop_year, phase_out_years=45, phase_out_level=0):
    ts = inp.timeseries(time_axis="year")
    assert ts.shape[0] == 1, "Not implemented"
    constant_val = float(ts.loc[:, drop_year].values)
    # make constant to start with
    ts.loc[:, drop_year:] = np.broadcast_to(
        constant_val, ts.loc[:, drop_year:].T.shape
    ).T

    sf_min = phase_out_level / constant_val

    sfs = pd.Series(
        [calc_sf(t, drop_year, phase_out_years, sf_min) for t in ts.columns],
        index=ts.columns,
    )

    # then apply exponential scaling factors
    out = ts * sfs
    return scmdata.ScmRun(out)


# %%
zero_years = [2020, 2050]
zero_years = range(2020, 2100 + 1, 10)

# How many years to take to phase out aerosols
PHASE_OUT_YEARS = 15

ssp_scenarios = ssp_scenarios.resample("AS")
ssp_scenarios["zero_year"] = "not_applicable"
scenarios_to_run = [ssp_scenarios]

for scen in tqdman.tqdm(ssp_scenarios.groupby("scenario"), desc="scenario"):
    scenario = scen.get_unique_meta("scenario", True)

    for zero_year in tqdman.tqdm(zero_years, desc="zero years", leave=False):
        kyoto_ghgs = set_to_zero_from_year(scen.filter(variable=other_ghgs), zero_year)
        montreal_emms = set_to_zero_from_year(
            scen.filter(variable=montreal_emissions), zero_year
        )
        aerosol_emms_in = scen.filter(variable=aerosol_emissions)
        aerosol_emms = []
        for avdf in aerosol_emms_in.groupby("variable"):
            variable = avdf.get_unique_meta("variable", True)
            unit = avdf.get_unique_meta("unit", True)

            pre_industrial_emms = float(
                rcmip_emms.filter(
                    variable=variable, scenario="ssp245", year=1750, region="World"
                )
                .convert_unit(unit)
                .values
            )
            tmp = exponential_phase_out(
                avdf,
                zero_year,
                phase_out_years=PHASE_OUT_YEARS,
                phase_out_level=pre_industrial_emms,
            )
            aerosol_emms.append(tmp)

        aerosol_emms = scmdata.run_append(aerosol_emms)

        scen_adjusted = scmdata.run_append([kyoto_ghgs, montreal_emms, aerosol_emms])
        scen_adjusted["zero_year"] = zero_year

        scenarios_to_run.append(scen_adjusted)

scenarios_to_run = scmdata.run_append(scenarios_to_run)

# %%
for v in sorted(aerosol_emissions):
    ax = rcmip_emms.filter(
        variable=v,
        scenario=["ssp119", "ssp126", "ssp370"],
        region="World",
    ).lineplot()

    ax = scenarios_to_run.filter(
        variable=v,
        zero_year=[2030, 2050, 2070],
        scenario=["ssp119", "ssp126", "ssp370"],
    ).lineplot(style="zero_year", ax=ax)
    ax.set_ylim(0)
    ax.set_title(v)
    ax.grid()
    plt.show()
#     break

# %%
scenarios_to_run.filter(variable="Emissions|CH4").lineplot(style="zero_year")

# %%
for v in scenarios_to_run.groupby("variable"):
    ax = v.lineplot(style="zero_year")
    ax.set_title(v.get_unique_meta("variable", True))
    plt.show()
    break


# %%
def get_zero_year_suffix(y):
    if y == "not_applicable":
        return ""

    return f"_{y}"


scenarios_to_run["scenario"] = scenarios_to_run["scenario"] + scenarios_to_run[
    "zero_year"
].apply(get_zero_year_suffix)
scenarios_to_run = scenarios_to_run.drop_meta("zero_year")
scenarios_to_run.get_unique_meta("scenario")

# %%
scenarios_to_run.to_csv(os.path.join(out_dir, "slr_ssp-abrupt-drops.csv"))
