# OOI CGSN QARTOD

Workflows for generating QARTOD test lookup tables (gross range, climatology,
flatline) for OOI CGSN instruments. The resulting tables go into the
[`qc-lookup`](https://github.com/oceanobservatories/qc-lookup) repository.

## Layout

```
qartod/
├── environment.yaml        # conda environment (linux-64, fully pinned)
├── notebooks/              # cross-instrument notebooks
│   ├── Flatline.ipynb          (+ CGSN_Flatline_Intervals.xlsx)
│   └── MOAS_Gross_Range.ipynb  (gliders / AUVs)
├── scripts/                # cross-instrument utilities
│   ├── ooi_blowdown_flag.py    apply CTDMO blowdown windows to any instrument
│   └── bco_dmo_merge_csvs.py   merge per-file CSVs for BCO-DMO submission
└── <instrument>/
    ├── notebooks/          # exploratory / development notebooks
    └── scripts/            # batch pipeline (where one exists)
```

Notebooks read inputs from `../data/` and write to `../results/`, relative to
their own folder (i.e. `<instrument>/data/`, `<instrument>/results/`). Those
folders are git-ignored.

## Instruments

| Instrument | Batch scripts | Notebooks |
|------------|---------------|-----------|
| ADCP  | – | `ADCP`, `ADCP_QC`, `Sidelobe_example` |
| CTDBP | `ctdbp_download.py`, `ctdbp_qartod.py`, `ctdbp_statistics.py` | `CTDBP`, `CTDBP_cleaned`, `Flatline_test` |
| CTDMO | `ctdmo_download.py`, `ctdmo_qartod.py`, `ctdmo_statistics.py`, `blowdown_detection.py` | – |
| DOSTA | `dosta_download.py`, `dosta_qartod.py`, `blowdown.py`, `sampling_lookup.py` | `DOSTA` |
| FDCHP | – | `FDCHP` |
| MAB (Pioneer) | – | `MAB` |
| METBK | – | `METBK` |
| MOPAK | – | `MOPAK` |
| NUTNR | – | `NUTNR` |
| OPTAA | – | `OPTAA` |
| PAR   | – | `PAR` |
| PLIMS (IFCB) | – | `IFCB_files` |
| TURBD | – | `TURBD` |
| VEL3D | – | `VEL3D` |
| VELPT | – | `VELPT` |

## Batch pipeline (CTDMO, CTDBP, DOSTA)

Each instrument with a `scripts/` folder follows the same pattern, driven by a
`refdes_list.txt` batch file (one reference designator per line, `#` comments):

```bash
python <inst>_download.py --batch refdes_list.txt    # fetch + merge streams to NetCDF
python <inst>_qartod.py   --batch refdes_list.txt    # compute tables, upsert lookup CSVs
python <inst>_statistics.py --batch refdes_list.txt  # validate flag rates
```

**Run CTDMO first.** `ctdmo_qartod.py` detects mooring blowdown events and
always writes `{refdes}.blowdowns.csv`, even when there are no events (the
file is then empty). DOSTA (via `blowdown.py`) and `scripts/ooi_blowdown_flag.py`
reuse these files to mask the same windows on other instruments. If an
instrument has a co-located CTDMO but that CTDMO has no blowdown file, the run
fails for that refdes rather than silently skipping the masking. Pass
`--skip-blowdown` to DOSTA to run without masking.

**Lookup table naming.** In both lookup CSVs, `parameters["inp"]` is the
stream-native OOINet variable name (e.g. `ctdmo_seawater_temperature`,
`practical_salinity`). Climatology table files are named after the dataset
parameter instead: `climatology_tables/{refdes}-{dataset parameter}.csv`
(e.g. `...-sea_water_practical_salinity.csv`), and `climatologyTable` must
point at that exact file.

**Re-runs.** A refdes is skipped only if `{RESULTS_ROOT}/completed/{refdes}.done`
exists, which is written after its lookup CSVs are saved. A run that fails
partway is retried on the next run. `--force` reprocesses regardless.

**Statistics** are computed on full-resolution, per-stream data on purpose,
even where thresholds come from resampled data (CTDBP: 3-hour medians).

The scripts were developed on the OOI JupyterHub and use hard-coded paths
under `~`:

- downloads / results: `~/QARTOD/<INST>/{downloads,results}`
- lookup tables: `~/code/qc-lookup/qartod/<inst>/`

### Known gaps

- `ctdbp_download.py` was lost during the move into this repo and has been
  rebuilt from `ctdbp/notebooks/CTDBP_cleaned.ipynb` and `ctdmo_download.py`.
  It hasn't been run against live data yet.
- There is no `dosta_statistics.py` yet.
- `dosta/scripts/refdes_list.txt` is an empty template.
- `dosta_download.py` reads `../data/CGSN_Sampling_Lookup.xlsx`, which is not
  in the repo.
