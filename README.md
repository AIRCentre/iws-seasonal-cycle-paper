# iws-seasonal-cycle-paper

Analysis code for the article "Internal solitary waves peak in local summer across the extratropical open ocean". It starts from the vignette table and the literature
table deposited on Zenodo, in two records, and rebuilds the article's numbers and its figures, except the few listed
at the end that rest on records the deposit does not hold. The last step sets every number the
article reports beside the recomputed one.

The stages are the ones that produced the article. A loader writes the deposited tables back out as
the files those stages read, so they run without change.

## Data

**The deposit.** Two Zenodo records; `reproduce.sh` reads one file from each.

- The open record, https://doi.org/10.5281/zenodo.24471126, holds `literature_study_regions.csv` and `tables.zip`, and nothing
  that identifies a Sentinel-1 image. Download `literature_study_regions.csv` into `deposit/` at the
  top of this repository. `tables.zip` holds the tables the article's figures and numbers were read
  from. No script here reads it; a rerun can be compared with it table by table.
- The restricted record, https://doi.org/10.5281/zenodo.24494655, holds the vignette table, `vignettes.csv.gz`, one row
  per analyzed vignette keyed by its Sentinel-1 product identifier. Its files are opened on request,
  to verify or reproduce the article's results, under the conditions of access stated on the record
  and in both records' READMEs. Request access with the record's access-request form; once it is
  granted, download `vignettes.csv.gz` into `deposit/` beside the literature table.

**Public inputs.** None of these is redistributed here. Put each where its line says.

- *World Seas, IHO Sea Areas version 3.* Flanders Marine Institute (2018), doi:10.14284/323, from
  https://www.marineregions.org/ (Downloads, IHO Sea Areas, version 3, shapefile). Unzip it so that
  `data/external/World_Seas_IHO_v3/World_Seas_IHO_v3.shp` exists, with its `.dbf`, `.shx` and `.prj`.
- *ARMOR3D mixed-layer depth.* Copernicus Marine product MULTIOBS_GLO_PHY_TSUV_3D_MYNRT_015_012,
  doi:10.48670/moi-00052. It needs a free Copernicus Marine account and the `copernicusmarine`
  toolbox (`pip install copernicusmarine`, then `copernicusmarine login`). Monthly `mlotst`, dataset
  version 202511, on the full grid, one file per stream:

      copernicusmarine subset --dataset-id cmems_obs-mob_glo_phy_my_0.125deg_P1M-m \
          --dataset-version 202511 --variable mlotst \
          --start-datetime 2017-07-01 --end-datetime 2025-05-01 \
          --output-directory data/mld --output-filename armor3d_mld_rep_201707_202505.nc
      copernicusmarine subset --dataset-id cmems_obs-mob_glo_phy_nrt_0.125deg_P1M-m \
          --dataset-version 202511 --variable mlotst \
          --start-datetime 2024-08-01 --end-datetime 2026-09-01 \
          --output-directory data/mld --output-filename armor3d_mld_nrt_202408_202609.nc

  The near-real-time stream is a rolling window. Once August 2024 has left it, the second file can
  no longer be had as it was, and only the near-real-time side of the comparison changes.
- *de Boyer Montégut mixed-layer-depth climatology, version 2023.* SEANOE, doi:10.17882/91774.
  Unpack `mld_dr003_ref10m_v2023.nc` from the archive into `data/mld/dbm2023/`.
- *Natural Earth*, 1:50m: physical land, ocean and coastline, cultural boundary lines. Cartopy
  downloads them into its data directory the first time they are read.

The MLD sampler reads its three files only against a checksum list, so that a replaced file cannot
be read by accident. Write the list once the files are in place:

    shasum -a 256 data/mld/armor3d_mld_rep_201707_202505.nc data/mld/armor3d_mld_nrt_202408_202609.nc \
        data/mld/dbm2023/mld_dr003_ref10m_v2023.nc > data/mld/SHA256SUMS

Before anything else, `reproduce.sh` checks that each public input holds the data the article used.
It hashes what the analysis reads: for the netCDF files, every variable and coordinate
with the attributes that give its values their meaning; for the shapefiles, the geometry, the
attribute records and the projection. `analysis/release/input_data.tsv` holds those hashes, beside
the SHA-256 of each file the article used. A fresh download can differ in its bytes and still pass:
both ARMOR3D files, downloaded again with the commands above, differ from the article's in a few
hundred bytes of their HDF5 structure and hold the same arrays and attributes. The check alone:

    ~/.venvs/cmems/bin/python analysis/release/check_inputs.py mld
    ~/.venvs/isw-figures/bin/python analysis/release/check_inputs.py maps

## Environments

Two Python environments and Julia. `paths.sh` expects the Python ones at `~/.venvs/isw-figures`
and `~/.venvs/cmems`; set `ISW_VENV` and `ISW_MLD_VENV` to use others.

    python3.14 -m venv ~/.venvs/isw-figures
    ~/.venvs/isw-figures/bin/pip install -r figures/python/requirements.lock.txt

    python3.11 -m venv ~/.venvs/cmems
    ~/.venvs/cmems/bin/pip install -r analysis/mld/requirements.txt

    julia --project=analysis/seasonal/julia -e 'using Pkg; Pkg.instantiate()'
    julia --project=analysis/literature_coverage/julia -e 'using Pkg; Pkg.instantiate()'

The second Python environment exists for the MLD sampler alone: ARMOR3D is netCDF-4, and the analysis
environment has no reader for it. The analysis reads only the table the sampler writes. Julia 1.12;
the registry builder uses its standard library only.

The scripts run on macOS. Each step is timed with the BSD `/usr/bin/time -l`; on
Linux, GNU time takes `-v` and reports memory in kilobytes, so `step` in `reproduce.sh` needs that
change.

## Running

    bash reproduce.sh            # or: bash reproduce.sh /path/to/the/deposit

It checks that every input and environment is in place and that the public inputs hold the article's
data, then runs, in order: the loader and a self-test of it; the literature summary; observational reach, acquisition geometry and the WV envelope; the maps
of Fig. 1 and Supplementary Figs. 1, 2 and 7; the MLD sampler; the seasonal stages, from the panel
to the figures, each after its self-test; the classifier review; and the registry builder, which
recomputes every value from these outputs. Right after the panel is built it is checked, vignette by
vignette, against the deposit's `in_seasonal_panel`, and the run stops on any difference.

Everything a run writes goes under `data/`, the stages' `output/` folders, `figures/python/` and a new
folder `runs/<UTC time>_reproduce/`. That folder holds the seasonal tables and figures, a log per
step, `steps.tsv` with each step's seconds and peak memory, `reproduced_values.csv` and
`comparison.csv`, the published and recomputed value of every claim side by side. The table is
also printed at the end.

On a MacBook Pro with an Apple M3 Pro (11 cores, 36 GB of memory, macOS 26.5.1), a full run took 2.2 hours, and the largest step peaked at 14.6 GB of
memory.

## The synthetic suite

Six numbers in the Methods (Testing on synthetic data) come from a synthetic suite: the analysis
panel as it is, with the expert verdicts replaced by positives drawn from known rates, and the
stages' own estimator and tests run on each draw. It runs apart from `reproduce.sh`, on the panel
and the band cycles of a finished run of it:

    bash synthetic.sh runs/<stamp>_reproduce

The six: the archive's own excess of positive pairs within a pass (`pair_excess_within_pass`); in
how many of 200 replicates with no cycle the robust test calls one (`synthetic_null_robust`,
`synthetic_null_replicates`); the share of 100 replicates carrying the archive's own band cycles in
which it does (`synthetic_power_p90`); and the lowest and highest minimum detectable amplitude over
the eight bands (`synthetic_mda_min`, `synthetic_mda_max`). Positives are drawn clustered by
datatake pass and cell-month, as the archive's are, with the effects in
`analysis/seasonal/synthetic/clustering.json`, calibrated on an earlier panel of the same archive
and held fixed since. The article's values come from the suite run on the article's panel, which
`reproduce.sh` rebuilds. Every case has a fixed seed, so a rerun repeats its draws: run from this
copy on the deposit's panel, in the same environment, the suite gave the six published values
exactly, and every case's tables byte for byte as the article's runs wrote them.

The run ends like `reproduce.sh`'s: the registry's values, these six included, set against the
published ones in the run's own `comparison.csv`. On the same machine its nine cases, three at a time,
took 6.5 hours (18.2 hours of steps in all), and the largest step
peaked at 11.7 GB of memory. `SYNTH_JOBS` sets how many cases run at once.

## What the deposit does not reproduce

18 of the 117 numbers the article reports cannot be recomputed from the
deposit. `comparison.csv` lists them as not reproduced; their published tables are in the open
record's `tables.zip`.
The comparison `reproduce.sh` writes also lists the six numbers of the synthetic suite as not
reproduced; `synthetic.sh` reproduces them.

- The span of the harvested archive (first and last sensing day, and the Abstract's years) and the
  delay from acquisition to storage come from the archive's operational records: every harvested
  vignette, including those dropped for a centroid on land, with its storage time.
- The harvested share of the Copernicus Data Space Ecosystem's wave-mode catalogue, over the
  record's span, over the seasonal panel's span and over its kept months, comes from a census of
  that catalogue taken up to the data cutoff, which the deposit does not hold.
- The coverage of the wind join (the share of vignettes matched to a Level-2 product, the median
  offset between positions, and the missing wind speeds by cause) comes from the Level-2 match
  itself and its download records.
- The bias of d estimated in sequence (`synthetic_seq_d_min`, `synthetic_seq_d_max`) comes from a
  case of the synthetic suite run on an earlier panel, of 4,311,275 vignettes, built from a smaller
  state of the wind join before the panel was fixed. The deposit flags only the article's panel, so
  that one cannot be rebuilt from it. The case measured a choice the analysis rejected: d estimated
  in one pass, before the occurrence. The analysis estimates d jointly with the occurrence.
- Fig. 2 is not drawn here. Its panels b to e are images of four vignettes, which the deposit does
  not carry; its map and profile are the reproduced `centers/cells.csv` and `robust/band_annual_mean.csv`.
- The description of occurrence by ENSO state and by Indian Ocean Dipole (IOD) phase at each hotspot
  (Supplementary Tables 4 and 5, and the month counts by state) reads two monthly indices as
  retrieved on 13 November 2026: the Relative Oceanic Niño Index (RONI) and the Dipole Mode Index
  (DMI), both from NOAA PSL. The index files are in neither this repository nor the deposit;
  `seasonal/climate/labels_by_ym.csv` in `tables.zip` gives each month's RONI value, its ENSO state
  and its IOD phase. The DMI values are left out. NOAA adds months and revises the latest ones, so a
  later download labels the last months of the cycle differently. The DMI is derived by NOAA PSL
  from the Met Office Hadley Centre's HadISST1.1 sea surface temperatures. It is not NOAA
  public-domain data. The stage that labels the months is not part of this repository; its tables are
  in `tables.zip` under `seasonal/climate/`.

## License

MIT; see `LICENSE`. The open record's data are CC BY 4.0, and the restricted record's are provided
under its conditions of access; the notices are in each record's README.
