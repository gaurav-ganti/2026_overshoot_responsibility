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
# # CurPol: GHG emissions by region — annual and cumulative (1990–2100)
#
# **Plot 1** — Annual Kyoto-gas emissions per R10 region (GtCO₂eq yr⁻¹):
# observed 1990–2022 from PRIMAP-hist, projected 2005/2010–2100 from CurPol
# scenario runs in the AR6 Scenarios Database.
#
# **Plot 2** — Cumulative emissions from the model base year, same stacked
# aesthetics (GtCO₂eq).
#
# One subplot per model/scenario combination. Stacked fills = R10 regions;
# black line = model global total; grey background = observed historical period.
#
# **Prerequisite**: run `notebooks/000_download_data.py` first.
#
# **Data sources**
# - Scenario projections: AR6 Scenarios Database R10 regions v1.1 (IIASA)
# - Historical: Gütschow et al. (2024) PRIMAP-hist v2.5.1,
#   https://doi.org/10.5281/zenodo.10705513 — HISTCR, KYOTOGHG (AR6GWP100),
#   category M.0.EL (national total excl. LULUCF)

# %%
import warnings

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from local import DATA_DIR

# %% [markdown]
# ## Paths and guards

# %%
SCENARIOS_CSV = (
    DATA_DIR
    / "1668008174375-AR6_Scenarios_Database_R10_regions_v1"
    / "AR6_Scenarios_Database_R10_regions_v1.1.csv"
)
PRIMAP_CSV = DATA_DIR / "primap-hist_v2.5.1.csv"
MAPPING_CSV = DATA_DIR / "r10_country_mapping.csv"

for p in (SCENARIOS_CSV, PRIMAP_CSV, MAPPING_CSV):
    if not p.exists():
        raise FileNotFoundError(
            f"Missing: {p}\nRun notebooks/000_download_data.py first."
        )

# %% [markdown]
# ## Load historical R10 data (PRIMAP-hist)

# %%
mapping = pd.read_csv(MAPPING_CSV, comment="#").dropna(subset=["iso3"])
mapping["iso3"] = mapping["iso3"].str.strip()

df_primap = pd.read_csv(PRIMAP_CSV, low_memory=False)

sub_primap = df_primap[
    (df_primap["scenario (PRIMAP-hist)"] == "HISTCR")
    & (df_primap["entity"] == "KYOTOGHG (AR6GWP100)")
    & (df_primap["category (IPCC2006_PRIMAP)"] == "M.0.EL")
].merge(mapping, left_on="area (ISO3)", right_on="iso3")

HIST_YEAR_COLS = [str(y) for y in range(1990, 2023)]

# Aggregate to R10; GgCO2eq → GtCO2eq
hist_r10 = sub_primap.groupby("r10_region")[HIST_YEAR_COLS].sum().T / 1e6
hist_r10.index = hist_r10.index.astype(int)

print("PRIMAP-hist global 2010:", hist_r10.loc[2010].sum().round(2), "GtCO₂eq yr⁻¹")
print("PRIMAP-hist global 2019:", hist_r10.loc[2019].sum().round(2), "GtCO₂eq yr⁻¹")

# %% [markdown]
# ## Load and filter CurPol scenario data

# %%
df_raw = pd.read_csv(SCENARIOS_CSV, low_memory=False)
print(f"Full AR6 database: {len(df_raw):,} rows")

mask = (
    df_raw["Scenario"].str.contains("CurPol", case=False, na=False)
    & (df_raw["Variable"] == "Emissions|Kyoto Gases")
    & df_raw["Region"].str.startswith("R10")
)
df = df_raw[mask].copy()

overview = (
    df.groupby(["Model", "Scenario"])["Region"]
    .apply(lambda x: sorted(x.unique().tolist()))
    .reset_index()
    .rename(columns={"Region": "Regions"})
)
overview["n_regions"] = overview["Regions"].str.len()
print(overview[["Model", "Scenario", "n_regions"]].to_string(index=False))

# %% [markdown]
# ## Prepare CurPol time series

# %%
YEAR_COLS = [c for c in df.columns if c.isdigit()]
PLOT_YEARS = np.arange(1990, 2101)


def prepare_scenario(model: str, scenario: str) -> tuple[pd.DataFrame, int]:
    """Return (annual DataFrame indexed by year in GtCO₂eq, base_year)."""
    sub = df[(df["Model"] == model) & (df["Scenario"] == scenario)].copy()
    sub = sub.set_index("Region")[YEAR_COLS]
    sub = sub.dropna(how="all", axis=0).dropna(how="all", axis=1)
    base_year = min(int(c) for c in sub.columns)

    sub_t = sub.T.copy()
    sub_t.index = sub_t.index.astype(int)
    sub_t = sub_t.reindex(sorted(set(PLOT_YEARS) | set(sub_t.index)))
    sub_t = sub_t.interpolate(method="index", limit_area="inside")
    sub_t = sub_t.reindex(PLOT_YEARS)
    return sub_t / 1000.0, base_year  # Mt → Gt


# %% [markdown]
# ## Region colours and labels

# %%
REGION_ORDER = [
    "R10AFRICA",
    "R10CHINA+",
    "R10EUROPE",
    "R10INDIA+",
    "R10LATIN_AM",
    "R10MIDDLE_EAST",
    "R10NORTH_AM",
    "R10PAC_OECD",
    "R10REF_ECON",
    "R10REST_ASIA",
    "R10ROWO",
]
REGION_LABELS = {
    "R10AFRICA": "Africa",
    "R10CHINA+": "China+",
    "R10EUROPE": "Europe",
    "R10INDIA+": "India+",
    "R10LATIN_AM": "Latin America",
    "R10MIDDLE_EAST": "Middle East",
    "R10NORTH_AM": "North America",
    "R10PAC_OECD": "Pacific OECD",
    "R10REF_ECON": "Reforming Economies",
    "R10REST_ASIA": "Rest of Asia",
    "R10ROWO": "Rest of World",
}
REGION_COLORS = {
    "R10AFRICA": "#e6194b",
    "R10CHINA+": "#f58231",
    "R10EUROPE": "#3cb44b",
    "R10INDIA+": "#4363d8",
    "R10LATIN_AM": "#f032e6",
    "R10MIDDLE_EAST": "#ffe119",
    "R10NORTH_AM": "#42d4f4",
    "R10PAC_OECD": "#9A6324",
    "R10REF_ECON": "#aaffc3",
    "R10REST_ASIA": "#911eb4",
    "R10ROWO": "#a9a9a9",
}

# %% [markdown]
# ## Shared helpers


# %%
def _stackplot(ax, years, data, regions, alpha):
    colors = [REGION_COLORS[r] for r in regions]
    pos = data[regions].clip(lower=0)
    neg = data[regions].clip(upper=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if pos.values.any():
            ax.stackplot(years, pos.T.values, colors=colors, alpha=alpha)
        if neg.values.any():
            ax.stackplot(years, neg.T.values, colors=colors, alpha=alpha)


def _style_ax(ax, title, ylabel):
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel(ylabel)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(20))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(10))
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    ax.grid(axis="x", linewidth=0.4, alpha=0.3)
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--", alpha=0.4)


def _legend(fig, regions, extra):
    handles = [
        Patch(fc=REGION_COLORS[r], alpha=0.85, label=REGION_LABELS[r]) for r in regions
    ] + extra
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.04),
        frameon=True,
        fontsize=9,
        title="Region",
        title_fontsize=9,
    )


# %% [markdown]
# ## Plot 1 — Annual emissions

# %%
scenario_combos = overview[["Model", "Scenario"]].values.tolist()
n = len(scenario_combos)
ncols, nrows = 2, (n + 1) // 2

fig1, axes1 = plt.subplots(
    nrows, ncols, figsize=(7 * ncols, 5 * nrows), constrained_layout=True
)
axes1_flat = np.array(axes1).flatten()

all_regions_used = set()

for idx, (model, scenario) in enumerate(scenario_combos):
    ax = axes1_flat[idx]
    proj, base_year = prepare_scenario(model, scenario)
    regions = [r for r in REGION_ORDER if r in proj.columns]
    hist_regions = [r for r in REGION_ORDER if r in hist_r10.columns]
    all_regions_used.update(regions)

    # Grey shading for historical period
    ax.axvspan(1990, base_year, color="lightgrey", alpha=0.35, zorder=0, linewidth=0)

    # Historical stacked fill (PRIMAP-hist, semi-transparent)
    hist_plot = hist_r10.reindex(PLOT_YEARS)
    _stackplot(ax, PLOT_YEARS, hist_plot, hist_regions, alpha=0.55)

    # CurPol projection stacked fill
    _stackplot(ax, PLOT_YEARS, proj.fillna(0), regions, alpha=0.85)

    # Model global total line
    ax.plot(
        PLOT_YEARS,
        proj.fillna(0)[regions].sum(axis=1),
        color="black",
        linewidth=1.8,
        zorder=5,
    )

    # Base-year marker
    ax.axvline(
        base_year, color="black", linewidth=0.9, linestyle=":", alpha=0.7, zorder=6
    )

    ax.set_xlim(1990, 2100)
    _style_ax(ax, f"{model}\n{scenario}", "GtCO₂eq yr⁻¹")

for ax in axes1_flat[n:]:
    ax.set_visible(False)

_legend(
    fig1,
    sorted(all_regions_used, key=REGION_ORDER.index),
    [
        Line2D([0], [0], color="black", linewidth=1.8, label="Model global total"),
        Patch(
            fc="lightgrey",
            alpha=0.5,
            label="Observed period (PRIMAP-hist excl. LULUCF)",
        ),
    ],
)
fig1.suptitle(
    "CurPol — annual GHG emissions by R10 region\n"
    "historical: PRIMAP-hist v2.5.1 (excl. LULUCF) · projection: AR6 CurPol scenarios",
    fontsize=11,
    fontweight="bold",
    y=1.01,
)

OUT_DIR = DATA_DIR.parent / "output"
OUT_DIR.mkdir(exist_ok=True)
fig1.savefig(OUT_DIR / "curpol_annual_emissions.png", dpi=150, bbox_inches="tight")
print(f"Saved → {OUT_DIR / 'curpol_annual_emissions.png'}")

# %% [markdown]
# ## Plot 2 — Cumulative emissions (from model base year)

# %%
fig2, axes2 = plt.subplots(
    nrows, ncols, figsize=(7 * ncols, 5 * nrows), constrained_layout=True
)
axes2_flat = np.array(axes2).flatten()

for idx, (model, scenario) in enumerate(scenario_combos):
    ax = axes2_flat[idx]
    proj, base_year = prepare_scenario(model, scenario)
    regions = [r for r in REGION_ORDER if r in proj.columns]

    # Integrate from base year (annual steps = 1 yr each)
    proj_from_base = proj[proj.index >= base_year].fillna(0)
    cumul = proj_from_base[regions].cumsum()
    years = cumul.index.values

    _stackplot(ax, years, cumul, regions, alpha=0.85)
    ax.plot(years, cumul[regions].sum(axis=1), color="black", linewidth=1.8, zorder=5)

    ax.set_xlim(base_year, 2100)
    _style_ax(ax, f"{model}\n{scenario}", f"GtCO₂eq (cumul. from {base_year})")

for ax in axes2_flat[n:]:
    ax.set_visible(False)

_legend(
    fig2,
    sorted(all_regions_used, key=REGION_ORDER.index),
    [
        Line2D([0], [0], color="black", linewidth=1.8, label="Global cumulative total"),
    ],
)
fig2.suptitle(
    "CurPol — cumulative GHG emissions by R10 region (from model base year)",
    fontsize=11,
    fontweight="bold",
    y=1.01,
)

fig2.savefig(OUT_DIR / "curpol_cumulative_emissions.png", dpi=150, bbox_inches="tight")
print(f"Saved → {OUT_DIR / 'curpol_cumulative_emissions.png'}")
plt.show()

# %% [markdown]
# ## Plot 3 — WITCH 5.0 CO_CurPol: cumulative lines + Europe net-zero scenarios
#
# All regional cumulative lines (faded) plus Europe and global total at full
# opacity as the CurPol reference.
#
# **Net-zero scenarios**: Europe's annual emissions are set to zero from each
# decade (2030, 2040, …, 2090) — the cumulative for Europe flatlines from that
# year onward. One color per decade, used for both the Europe line (solid) and
# the corresponding adapted global total (dashed). Earlier action = lighter color.
#
# A small inset (upper-left) shows the stacked-area view from Plot 2 for context.

# %%
WITCH_MODEL = "WITCH 5.0"
WITCH_SCENARIO = "CO_CurPol"
ZERO_YEARS = [2030, 2040, 2050, 2060, 2070, 2080, 2090]

proj_w, base_yr_w = prepare_scenario(WITCH_MODEL, WITCH_SCENARIO)
regions_w = [r for r in REGION_ORDER if r in proj_w.columns]

proj_base = proj_w[proj_w.index >= base_yr_w].fillna(0)
cumul_w = proj_base[regions_w].cumsum()
years_w = cumul_w.index.values
total_w = cumul_w[regions_w].sum(axis=1)
europe_orig = cumul_w["R10EUROPE"].copy()

# Color palette: one color per zero-year, earlier = lighter
_cmap = plt.cm.plasma
_n = len(ZERO_YEARS)
scenario_colors = [_cmap(0.1 + 0.75 * i / (_n - 1)) for i in range(_n)]

# ── Main figure ──────────────────────────────────────────────────────────────
fig3, ax3 = plt.subplots(figsize=(11, 6.5), constrained_layout=True)

# Faded regional lines (all except Europe)
for r in regions_w:
    if r == "R10EUROPE":
        continue
    ax3.plot(
        years_w, cumul_w[r], color=REGION_COLORS[r], linewidth=1.1, alpha=0.20, zorder=2
    )

# CurPol reference: Europe (solid green) and global total (solid black)
ax3.plot(
    years_w,
    europe_orig,
    color=REGION_COLORS["R10EUROPE"],
    linewidth=2.4,
    alpha=1.0,
    zorder=6,
    label="Europe — CurPol",
)
ax3.plot(
    years_w,
    total_w,
    color="black",
    linewidth=2.4,
    alpha=1.0,
    zorder=6,
    label="Global total — CurPol",
)

# Net-zero scenarios: one per decade
for zero_yr, color in zip(ZERO_YEARS, scenario_colors):
    # Cumulative flatlines at the value reached at zero_yr
    europe_flat = europe_orig.copy()
    europe_flat.loc[europe_flat.index >= zero_yr] = float(europe_orig.loc[zero_yr])

    # Adapted global total replaces Europe contribution with the flat scenario
    alt_total = total_w - europe_orig + europe_flat

    mask = years_w >= zero_yr

    # Europe flatline (solid, from zero_yr)
    ax3.plot(
        years_w[mask],
        europe_flat.loc[years_w[mask]],
        color=color,
        linewidth=1.6,
        alpha=0.95,
        zorder=4,
    )

    # Adapted global total (dashed, from zero_yr)
    ax3.plot(
        years_w[mask],
        alt_total.loc[years_w[mask]],
        color=color,
        linewidth=1.6,
        linestyle="--",
        alpha=0.95,
        zorder=4,
    )

    # Vertical tick at the zero year
    ax3.axvline(zero_yr, color=color, linewidth=0.6, linestyle=":", alpha=0.5, zorder=3)

ax3.set_xlim(base_yr_w, 2100)
ax3.set_xlabel("Year")
ax3.set_ylabel(f"GtCO₂eq (cumul. from {base_yr_w})")
ax3.xaxis.set_major_locator(mticker.MultipleLocator(20))
ax3.xaxis.set_minor_locator(mticker.MultipleLocator(10))
ax3.grid(axis="y", linewidth=0.4, alpha=0.5)
ax3.grid(axis="x", linewidth=0.4, alpha=0.3)

# ── Legend ───────────────────────────────────────────────────────────────────
ref_handles = [
    Line2D(
        [0],
        [0],
        color=REGION_COLORS["R10EUROPE"],
        linewidth=2.4,
        label="Europe — CurPol (reference)",
    ),
    Line2D(
        [0],
        [0],
        color="black",
        linewidth=2.4,
        label="Global total — CurPol (reference)",
    ),
]
scenario_handles = []
for zero_yr, color in zip(ZERO_YEARS, scenario_colors):
    scenario_handles.append(
        Line2D(
            [0],
            [0],
            color=color,
            linewidth=1.6,
            label=f"Europe zero from {zero_yr}  /  adapted global (dashed)",
        )
    )
faded_handles = [
    Line2D(
        [0],
        [0],
        color=REGION_COLORS[r],
        linewidth=1.3,
        alpha=0.45,
        label=REGION_LABELS[r],
    )
    for r in regions_w
    if r != "R10EUROPE"
]
ax3.legend(
    handles=ref_handles + scenario_handles + faded_handles,
    loc="upper left",
    bbox_to_anchor=(0.33, 1.0),
    fontsize=8,
    frameon=True,
    ncol=2,
    title="— solid: Europe cumulative  |  dashed: adapted global total —",
    title_fontsize=7.5,
)

ax3.set_title(
    f"{WITCH_MODEL}  {WITCH_SCENARIO} — cumulative GHG by region\n"
    "net-zero scenarios: Europe annual emissions set to zero from each decade; "
    "adapted global total (dashed) reflects the change",
    fontsize=10,
    fontweight="bold",
)

# ── Inset: stacked-area (upper-left) ─────────────────────────────────────────
ax_ins = ax3.inset_axes([0.015, 0.50, 0.28, 0.46])
_stackplot(ax_ins, years_w, cumul_w, regions_w, alpha=0.85)
ax_ins.plot(years_w, total_w, color="black", linewidth=1.0)
ax_ins.set_xlim(base_yr_w, 2100)
ax_ins.set_xlabel("Year", fontsize=6.5)
ax_ins.set_ylabel("GtCO₂eq", fontsize=6.5)
ax_ins.tick_params(labelsize=6)
ax_ins.xaxis.set_major_locator(mticker.MultipleLocator(40))
ax_ins.set_title("Stacked cumul. (Plot 2)", fontsize=6.5, pad=2)
ax_ins.grid(axis="y", linewidth=0.3, alpha=0.4)

fig3.savefig(
    OUT_DIR / "curpol_witch_europe_netzero_scenarios.png", dpi=150, bbox_inches="tight"
)
print(f"Saved → {OUT_DIR / 'curpol_witch_europe_netzero_scenarios.png'}")
plt.show()

# %% [markdown]
# ## Plot 4 — WITCH 5.0 CO_CurPol: Global North net-zero scenarios
#
# Same structure as Plot 3 but the highlighted group is **Global North**
# (R10EUROPE + R10NORTH_AM combined). Europe and North America are individually
# shown at moderate opacity; the GN aggregate is the full-opacity reference line.
# Net-zero scenarios flatten GN cumulative from each decade onward.

# %%
GN_REGIONS = ["R10EUROPE", "R10NORTH_AM"]
GN_COLOR = "#1565C0"  # deep blue for Global North aggregate

gn_orig = cumul_w[GN_REGIONS].sum(axis=1)  # Global North cumulative

fig4, ax4 = plt.subplots(figsize=(11, 6.5), constrained_layout=True)

# Faded regional lines — GN members slightly less faded for context
for r in regions_w:
    alpha = 0.45 if r in GN_REGIONS else 0.18
    lw = 1.4 if r in GN_REGIONS else 1.1
    ax4.plot(
        years_w, cumul_w[r], color=REGION_COLORS[r], linewidth=lw, alpha=alpha, zorder=2
    )

# Global North aggregate reference — thick deep-blue solid
ax4.plot(
    years_w,
    gn_orig,
    color=GN_COLOR,
    linewidth=2.4,
    alpha=1.0,
    zorder=6,
    label="Global North (Europe + N. America) — CurPol",
)

# Global total reference — thick black solid
ax4.plot(
    years_w,
    total_w,
    color="black",
    linewidth=2.4,
    alpha=1.0,
    zorder=6,
    label="Global total — CurPol",
)

# Net-zero scenarios
for zero_yr, color in zip(ZERO_YEARS, scenario_colors):
    gn_flat = gn_orig.copy()
    gn_flat.loc[gn_flat.index >= zero_yr] = float(gn_orig.loc[zero_yr])
    alt_total = total_w - gn_orig + gn_flat
    mask = years_w >= zero_yr

    ax4.plot(
        years_w[mask],
        gn_flat.loc[years_w[mask]],
        color=color,
        linewidth=1.6,
        alpha=0.95,
        zorder=4,
    )
    ax4.plot(
        years_w[mask],
        alt_total.loc[years_w[mask]],
        color=color,
        linewidth=1.6,
        linestyle="--",
        alpha=0.95,
        zorder=4,
    )
    ax4.axvline(zero_yr, color=color, linewidth=0.6, linestyle=":", alpha=0.5, zorder=3)

ax4.set_xlim(base_yr_w, 2100)
ax4.set_xlabel("Year")
ax4.set_ylabel(f"GtCO₂eq (cumul. from {base_yr_w})")
ax4.xaxis.set_major_locator(mticker.MultipleLocator(20))
ax4.xaxis.set_minor_locator(mticker.MultipleLocator(10))
ax4.grid(axis="y", linewidth=0.4, alpha=0.5)
ax4.grid(axis="x", linewidth=0.4, alpha=0.3)

ref_handles4 = [
    Line2D(
        [0],
        [0],
        color=GN_COLOR,
        linewidth=2.4,
        label="Global North (Europe + North America)",
    ),
    Line2D(
        [0],
        [0],
        color="black",
        linewidth=2.4,
        label="Global total — CurPol (reference)",
    ),
]
scen_handles4 = [
    Line2D([0], [0], color=c, linewidth=1.6, label=f"GN zero in {yr}")
    for yr, c in zip(ZERO_YEARS, scenario_colors)
]
faded_handles4 = [
    Line2D(
        [0],
        [0],
        color=REGION_COLORS[r],
        linewidth=1.3,
        alpha=0.45 if r in GN_REGIONS else 0.30,
        label=REGION_LABELS[r] + (" ★" if r in GN_REGIONS else ""),
    )
    for r in regions_w
]

empty_handle = [Line2D([], [], linestyle="None", label="")]

ax4.legend(
    handles=ref_handles4 + scen_handles4 + empty_handle + faded_handles4,
    loc="upper left",
    bbox_to_anchor=(0.30, 1.0),
    fontsize=8,
    frameon=True,
    ncol=2,
    title="— solid: Global North cumul.  |  dashed: adapted global total —",
    title_fontsize=7.5,
)
ax4.set_title(
    f"{WITCH_MODEL}  {WITCH_SCENARIO} — cumulative GHG by region\n"
    "Global North (Europe + N. America) net-zero scenarios; "
    "adapted global total (dashed)",
    fontsize=10,
    fontweight="bold",
)

# Inset
ax_ins4 = ax4.inset_axes([0.015, 0.50, 0.25, 0.46])
_stackplot(ax_ins4, years_w, cumul_w, regions_w, alpha=0.85)
ax_ins4.plot(years_w, total_w, color="black", linewidth=1.0)
ax_ins4.set_xlim(base_yr_w, 2100)
ax_ins4.set_xlabel("Year", fontsize=6.5)
ax_ins4.set_ylabel("GtCO₂eq", fontsize=6.5)
ax_ins4.tick_params(labelsize=6)
ax_ins4.xaxis.set_major_locator(mticker.MultipleLocator(40))
ax_ins4.set_title("Cumulative total emissions)", fontsize=6.5, pad=2)
ax_ins4.grid(axis="y", linewidth=0.3, alpha=0.4)

fig4.savefig(
    OUT_DIR / "curpol_witch_globalnorth_netzero_scenarios.png",
    dpi=150,
    bbox_inches="tight",
)
print(f"Saved → {OUT_DIR / 'curpol_witch_globalnorth_netzero_scenarios.png'}")
plt.show()

# %% [markdown]
# ## Plot 5 — WITCH 5.0 CO_CurPol: 3-panel Global North analysis
#
# **Panel 1** — Stacked cumulative (all R10 regions, reference view).
# **Panel 2** — Global North cumulative: CurPol reference + net-zero flatlines
#              from each decade (one colored line per decade).
# **Panel 3** — Global total: CurPol reference + adapted totals for each decade
#              (same color scale, dashed).
#
# Panels share the same decade color palette so Panel 2 and 3 can be read together.

# %%
fig5, (ax5a, ax5b, ax5c) = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)

# ── Panel 1: stacked cumulative ───────────────────────────────────────────────
_stackplot(ax5a, years_w, cumul_w, regions_w, alpha=0.85)
ax5a.plot(years_w, total_w, color="black", linewidth=1.8, zorder=5)
ax5a.set_xlim(base_yr_w, 2100)
_style_ax(
    ax5a,
    "Global Kyotot GHG emissions under CurPol",
    f"GtCO₂eq (cumul. from {base_yr_w})",
)
# mini legend for regions
ax5a.legend(
    handles=[
        Patch(fc=REGION_COLORS[r], alpha=0.85, label=REGION_LABELS[r])
        for r in regions_w
    ]
    + [Line2D([0], [0], color="black", linewidth=1.8, label="Global total")],
    fontsize=7,
    loc="upper left",
    frameon=True,
)

# ── Panel 2: Global North cumulative + net-zero flatlines ────────────────────
ax5b.plot(
    years_w,
    gn_orig,
    color=GN_COLOR,
    linewidth=2.2,
    zorder=5,
    label="Global North — CurPol",
)

for zero_yr, color in zip(ZERO_YEARS, scenario_colors):
    gn_flat = gn_orig.copy()
    gn_flat.loc[gn_flat.index >= zero_yr] = float(gn_orig.loc[zero_yr])
    mask = years_w >= zero_yr
    ax5b.plot(
        years_w[mask],
        gn_flat.loc[years_w[mask]],
        color=color,
        linewidth=1.6,
        alpha=0.95,
        zorder=4,
        label=f"GN zero from {zero_yr}",
    )
    ax5b.axvline(zero_yr, color=color, linewidth=0.6, linestyle=":", alpha=0.5)

ax5b.set_xlim(base_yr_w, 2100)
_style_ax(
    ax5b,
    "Global North cumulative\n(net-zero from each decade)",
    f"GtCO₂eq (cumul. from {base_yr_w})",
)
ax5b.legend(
    handles=[
        Line2D(
            [0],
            [0],
            color=GN_COLOR,
            linewidth=2.2,
            label="Cumulative emissions of the Global North (Europe + North America)",
        )
    ]
    + [
        Line2D([0], [0], color=c, linewidth=1.6, label=f"GN zero from {yr}")
        for yr, c in zip(ZERO_YEARS, scenario_colors)
    ],
    fontsize=8,
    loc="upper left",
    frameon=True,
)

# ── Panel 3: global total + adapted totals ───────────────────────────────────
ax5c.plot(
    years_w,
    total_w,
    color="black",
    linewidth=2.2,
    zorder=5,
    label="Global total — CurPol",
)

for zero_yr, color in zip(ZERO_YEARS, scenario_colors):
    gn_flat = gn_orig.copy()
    gn_flat.loc[gn_flat.index >= zero_yr] = float(gn_orig.loc[zero_yr])
    alt_total = total_w - gn_orig + gn_flat
    mask = years_w >= zero_yr
    ax5c.plot(
        years_w[mask],
        alt_total.loc[years_w[mask]],
        color=color,
        linewidth=1.6,
        alpha=0.95,
        zorder=4,
        label=f"GN zero from {zero_yr}",
    )
    ax5c.axvline(zero_yr, color=color, linewidth=0.6, linestyle=":", alpha=0.5)

ax5c.set_xlim(base_yr_w, 2100)
_style_ax(
    ax5c,
    "Global total cumulative\n(adapted for GN net-zero emission scenarios)",
    f"GtCO₂eq (cumul. from {base_yr_w})",
)
ax5c.legend(
    handles=[
        Line2D([0], [0], color="black", linewidth=2.2, label="Global total — CurPol")
    ]
    + [
        Line2D([0], [0], color=c, linewidth=1.6, label=f"GN zero from {yr}")
        for yr, c in zip(ZERO_YEARS, scenario_colors)
    ],
    fontsize=8,
    loc="upper left",
    frameon=True,
)

# fig5.suptitle(
#    f"{WITCH_MODEL}  {WITCH_SCENARIO}  —  Global North (Europe + N. America) net-zero scenarios",
#    fontsize=12, fontweight="bold",
# )

fig5.savefig(
    OUT_DIR / "curpol_witch_globalnorth_3panel.png", dpi=150, bbox_inches="tight"
)
print(f"Saved → {OUT_DIR / 'curpol_witch_globalnorth_3panel.png'}")
plt.show()

# %%
