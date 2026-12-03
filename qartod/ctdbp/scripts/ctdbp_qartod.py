#!/usr/bin/env python3
"""
ctdbp_qartod.py
---------------
Batch-processes QARTOD gross range and climatology tables for CGSN CTDBP
instruments. For each reference designator, loads the downloaded NetCDF,
applies annotation QC, computes thresholds, upserts the master lookup CSVs,
and saves figures locally.

Run ctdbp_download.py first to download the data.
Run ctdbp_statistics.py afterwards to validate the computed thresholds.

Usage
-----
    # Process all refdes in the batch file:
    python ctdbp_qartod.py --batch refdes_list.txt

    # Process a single refdes:
    python ctdbp_qartod.py CP01CNSM-MFD37-03-CTDBPD000

    # Re-process even if results already exist:
    python ctdbp_qartod.py --batch refdes_list.txt --force

Output
------
    {RESULTS_ROOT}/gross_range/figures/{refdes}.{parameter}.png
    {RESULTS_ROOT}/climatology/figures/{refdes}.{parameter}.png
    {CLM_TABLE_DIR}/{refdes}-sea_water_temperature.csv
    {CLM_TABLE_DIR}/{refdes}-sea_water_practical_salinity.csv
    {GR_CSV}   (upserted in place)
    {CLM_CSV}  (upserted in place)
"""

import argparse
import ast
import datetime
import io
import os
import sys
import traceback
import warnings

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from ooinet import M2M
from ooi_data_explorations.common import get_annotations, add_annotation_qc_flags
from ooi_data_explorations.qartod.qc_processing import (
    process_gross_range, process_climatology,
    ANNO_HEADER, CLM_HEADER, GR_HEADER,
)
from ioos_qc.qartod import climatology_test, ClimatologyConfig

# ── Configuration ─────────────────────────────────────────────────────────────
BATCH_FILE   = "refdes_list.txt"
DOWNLOAD_DIR = os.path.join(os.path.expanduser("~"), "QARTOD", "CTDBP", "downloads")
RESULTS_ROOT = os.path.join(os.path.expanduser("~"), "QARTOD", "CTDBP", "results")
DATE_START   = "2014-01-01T00:00:00"
DATE_END     = "2024-01-01T00:00:00"

_QARTOD_REPO  = os.path.join(os.path.expanduser("~"), "code", "qc-lookup", "qartod", "ctdbp")
GR_CSV        = os.path.join(_QARTOD_REPO, "ctdbp_qartod_gross_range_test_values.csv")
CLM_CSV       = os.path.join(_QARTOD_REPO, "ctdbp_qartod_climatology_test_values.csv")
CLM_TABLE_DIR = os.path.join(_QARTOD_REPO, "climatology_tables")

PRESSURE_LIMITS = {
    "CTDBPC": [0, 110],
    "CTDBPD": [0, 350],
    "CTDBPE": [0, 600],
    "CTDBPF": [0, 110],
    "CTDBPP": [0, 600],
}
DEFAULT_PRESSURE_LIMIT = [0, 5000]

REFDES_OVERRIDES = {
    "CP04OSSM-MFD37-03-CTDBPE000": {"cond": 'data.deployment != 1'},
    "GI01SUMO-RII11-02-CTDBPP031": {"cond": '(data["sea_water_pressure"] > 0) & (data["sea_water_practical_salinity"] > 34.2)'},
    "GI01SUMO-RII11-02-CTDBPP032": {"cond": '(data["sea_water_pressure"] < 100) & (data["sea_water_practical_salinity"] > 34.5) & (data["sea_water_pressure"] > 0)'},
    "GI01SUMO-RII11-02-CTDBPP033": {"cond": '(data["sea_water_pressure"] < 150) & (data["sea_water_practical_salinity"] > 34.79)'},
}

# CF names used in the combined dataset — passed to process_gross_range/climatology
# and used for figure generation.
TEST_PARAMETERS = [
    "sea_water_electrical_conductivity",
    "sea_water_temperature",
    "sea_water_pressure",
    "sea_water_practical_salinity",
]

# Stream-native alternate_parameter_name values written into the lookup tables.
# Order matches TEST_PARAMETERS: conductivity, temperature, pressure, salinity.
STREAM_VARIABLES = {
    "cdef": [
        ["conductivity",              "temp",                      "pressure",               "practical_salinity"],  # telemetered / recovered_host
        ["conductivity",              "temp",                      "pressure",               "practical_salinity"],
        ["ctdbp_seawater_conductivity", "ctdbp_seawater_temperature", "ctdbp_seawater_pressure", "practical_salinity"],  # recovered_inst
    ],
    "ctdbpp": [
        ["conductivity",              "temp",                      "pressure",               "practical_salinity"],
        ["conductivity",              "temp",                      "pressure",               "practical_salinity"],
        ["ctdbp_seawater_conductivity", "ctdbp_seawater_temperature", "ctdbp_seawater_pressure", "practical_salinity"],
    ],
}

# Climatology table files are named {refdes}-{dataset parameter name}.csv, and
# the climatologyTable column must point at that file. These are the dataset
# (CF) names, NOT the stream-native "inp" names, and are kept in the same order
# as the parameters passed to process_climatology (temperature, salinity).
CLM_LONG_PARAM_NAMES = TEST_PARAMETERS[1:4:2]
GR_KEY_COLS  = ["subsite", "node", "sensor", "stream", "parameters"]
CLM_KEY_COLS = ["subsite", "node", "sensor", "stream", "parameters"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_dirs(*parts):
    path = os.path.abspath(os.path.join(*parts))
    os.makedirs(path, exist_ok=True)
    return path


def read_batch_file(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]


def get_pressure_limits(refdes):
    for key, limits in PRESSURE_LIMITS.items():
        if key in refdes:
            return limits
    return DEFAULT_PRESSURE_LIMIT


def get_streams(refdes):
    """Return (streams, variables) for a given refdes.

    streams   : list of three stream name strings
    variables : list of three lists, each containing the four stream-native
                alternate_parameter_name values for that stream
                [conductivity, temperature, pressure, salinity]
    """
    if "CTDBPP" in refdes:
        streams   = [
            "ctdbp_p_dcl_instrument",
            "ctdbp_p_dcl_instrument_recovered",
            "ctdbp_cdef_instrument_recovered",
        ]
        variables = STREAM_VARIABLES["ctdbpp"]
    else:
        streams   = [
            "ctdbp_cdef_dcl_instrument",
            "ctdbp_cdef_dcl_instrument_recovered",
            "ctdbp_cdef_instrument_recovered",
        ]
        variables = STREAM_VARIABLES["cdef"]
    return streams, variables


def get_source_string(refdes):
    base = ("Sensor min/max based on the vendor sensor specifications. "
            "The user min/max is the historical mean of all data collected")
    if refdes.startswith(("CP01", "CP02", "CP03")):
        return base + " +/- 3 standard deviations."
    return base + f" up to {DATE_END[:10]} +/- 3 standard deviations."


def _plain_number(v, n=4):
    """
    Return v as a plain Python int/float rounded to n places. NumPy 2 scalars
    stringify as "np.float64(1.0)", which would end up in the qcConfig text and
    break ast.literal_eval for everything that reads the lookup tables back.
    Whole numbers stay ints so existing rows (e.g. fail_span [0, 9]) don't change.
    """
    v = v.item() if hasattr(v, "item") else v
    return v if isinstance(v, int) else round(float(v), n)


def round_gr_qcconfig(qcconfig, n=4):
    qc = qcconfig.copy()
    gr = qc["qartod"]["gross_range_test"]
    gr["suspect_span"] = [_plain_number(v, n) for v in gr["suspect_span"]]
    gr["fail_span"]    = [_plain_number(v, n) for v in gr["fail_span"]]
    return qc


def round_clm_table(csv_str, n=4):
    df = pd.read_csv(io.StringIO(csv_str), index_col=0)
    _applymap = df.applymap if hasattr(df, "applymap") else df.map
    df = _applymap(lambda v: "[" + ", ".join(f"{x:.{n}f}" for x in ast.literal_eval(v)) + "]"
                   if isinstance(v, str) else str(v))
    return df.to_csv()


def _row_identity_key(df, key_cols):
    """
    Build a stable per-row identity key for upsert matching.

    For the 'parameters' column only 'inp' is used, not the full stringified
    dict: 'tinp'/'zinp' are test configuration that can legitimately change
    between runs, and quoting/ordering differences in the stringified dict
    would otherwise turn an update into a duplicate row.
    """
    def extract_inp(v):
        d = v if isinstance(v, dict) else None
        if d is None:
            try:
                parsed = ast.literal_eval(v)
                d = parsed if isinstance(parsed, dict) else None
            except (ValueError, SyntaxError, TypeError):
                d = None
        return str(d["inp"]) if d and "inp" in d else str(v)

    parts = []
    for col in key_cols:
        parts.append(df[col].apply(extract_inp) if col == "parameters" else df[col].astype(str))
    return pd.concat(parts, axis=1).agg("|".join, axis=1)


def upsert_csv(csv_path, new_rows_df, key_cols):
    """Overwrite matched rows in place; append unmatched rows at the end."""
    new_rows_reset = new_rows_df.reset_index(drop=True)
    new_keys       = _row_identity_key(new_rows_reset, key_cols)

    if os.path.exists(csv_path):
        existing      = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        existing_keys = _row_identity_key(existing, key_cols).reset_index(drop=True)
        updated       = existing.copy()
        n_replaced = n_appended = 0
        for i, nkey in enumerate(new_keys):
            match_idx = existing_keys[existing_keys == nkey].index
            if len(match_idx):
                # Overwrite the LAST match: the de-dup pass below keeps the last
                # occurrence of each key, so this run's row must be the one kept.
                updated.iloc[match_idx[-1]] = new_rows_reset.iloc[i]
                n_replaced += 1
            else:
                updated    = pd.concat([updated, new_rows_reset.iloc[[i]]], ignore_index=True)
                n_appended += 1
        print(f"  {os.path.basename(csv_path)}: updated {n_replaced} row(s) in place, "
              f"appended {n_appended} new row(s).")

        # Collapse any rows that already share an identity key (left over from
        # the old full-dict key), keeping the last -- this run's -- occurrence.
        updated_keys = _row_identity_key(updated, key_cols)
        dupe_mask = updated_keys.duplicated(keep="last")
        if dupe_mask.any():
            print(f"  {os.path.basename(csv_path)}: dropping {int(dupe_mask.sum())} stale "
                  f"duplicate row(s) sharing an identity key with a newer row.")
            updated = updated[~dupe_mask].reset_index(drop=True)
    else:
        updated = new_rows_df.copy()
        print(f"  {os.path.basename(csv_path)}: created new file with {len(new_rows_df)} row(s).")

    updated.to_csv(csv_path, index=False)


def completion_marker(refdes):
    """Path of the marker written only after a refdes's lookup CSVs are saved."""
    return os.path.join(make_dirs(RESULTS_ROOT, "completed"), f"{refdes}.done")


def mark_complete(refdes):
    with open(completion_marker(refdes), "w") as f:
        f.write(pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds") + "\n")


def save_figure(fig, path):
    fig.savefig(path, facecolor="white", transparent=False, edgecolor="black")
    plt.close(fig)


def plot_gross_range(data, var, suspect_span, fail_span):
    fig, ax = plt.subplots(figsize=(15, 10))
    ymed = float(data[var].mean())
    ystd = float(data[var].std())
    qf3, = np.where((data[var] < suspect_span[0]) | (data[var] > suspect_span[1]))
    ax.plot(data["time"], data[var], marker=".", linestyle="", label="Data")
    ax.plot(data["time"][qf3], data[var][qf3], marker=".", linestyle="", color="yellow", label="Suspect")
    ax.fill_between(data["time"], suspect_span[0], suspect_span[1],
                    color="tab:red", alpha=0.3, label="Suspect Span")
    ax.set_ylim((ymed - 5 * ystd, ymed + 5 * ystd))
    ax.set_ylabel(data[var].attrs.get("standard_name", var))
    ax.grid()
    ax.legend()
    if "pressure" in var:
        ax.invert_yaxis()
    fig.autofmt_xdate()
    return fig, ax


def plot_climatology(data, var, clm_table_str, fail_span):
    clm = pd.read_csv(io.StringIO(clm_table_str), index_col=0)
    clm = clm.applymap(ast.literal_eval) if hasattr(clm, "applymap") else clm.map(ast.literal_eval)
    for col in clm.columns:
        clm.rename(columns={col: int(np.mean(ast.literal_eval(col)))}, inplace=True)

    dstart = data["time"].resample(time="1M", label="left").count()["time"].values
    dend   = data["time"].resample(time="1M", label="right").count()["time"].values
    monthly_avg = np.array([np.mean(clm[pd.to_datetime(d).month].values[0]) for d in dend])
    monthly_min = np.array([clm[pd.to_datetime(d).month].values[0][0] for d in dend])
    monthly_max = np.array([clm[pd.to_datetime(d).month].values[0][1] for d in dend])

    c = ClimatologyConfig()
    for p_range in clm.index:
        pmin, pmax = ast.literal_eval(p_range)
        if pmax == 0:
            pmax = 5000
        for tspan, (vmin, vmax) in clm.loc[p_range].to_dict().items():
            c.add(tspan=[tspan, tspan], vspan=[vmin, vmax],
                  fspan=fail_span, zspan=[pmin, pmax], period="month")

    clm_results = climatology_test(c, inp=data[var], tinp=data["time"], zinp=data["sea_water_pressure"])

    fig, ax = plt.subplots(figsize=(15, 10))
    ax.hlines(monthly_avg, dstart, dend, color="black")
    for n in range(len(dend)):
        ax.fill_between([dstart[n], dend[n]], monthly_min[n], monthly_max[n],
                        color="tab:red", alpha=0.3)
    ax.plot(data.time, data[var], marker=".", linestyle="", color="tab:blue", label="Observations")
    mask = (clm_results == 3)
    ax.plot(data["time"][mask], data[var][mask], marker=".", linestyle="", color="yellow", label="QC Flag 3")
    yavg, ystd = float(np.mean(data[var])), float(np.std(data[var]))
    ax.set_ylim((yavg - 5 * ystd, yavg + 5 * ystd))
    ax.set_ylabel(var)
    ax.grid()
    ax.legend()
    fig.autofmt_xdate()
    return fig, ax


# ── Per-refdes processing ─────────────────────────────────────────────────────

def process_refdes(refdes, force=False, expanded=False):
    """Run the full QARTOD pipeline for one reference designator."""
    site, node, sensor = refdes.split("-", 2)
    streams, variables = get_streams(refdes)

    gr_fig_dir  = make_dirs(RESULTS_ROOT, "gross_range", "figures")
    clm_fig_dir = make_dirs(RESULTS_ROOT, "climatology", "figures")

    # Skip check — a refdes counts as done only once its lookup CSVs were saved
    # (figures are written earlier, so they don't prove the run finished).
    marker = completion_marker(refdes)
    if os.path.exists(marker) and not force:
        print(f"  Skipping {refdes} — already completed. Use --force to reprocess.")
        return "skipped"
    if os.path.exists(marker):
        os.remove(marker)

    # ── Load ──────────────────────────────────────────────────────────────────
    nc_path = os.path.join(DOWNLOAD_DIR, f"{refdes}.nc")
    if not os.path.exists(nc_path):
        raise FileNotFoundError(f"No downloaded data at {nc_path}. Run ctdbp_download.py first.")

    data = xr.open_dataset(nc_path)

    # ── Annotations & filtering ───────────────────────────────────────────────
    annotations = get_annotations(site, node, sensor)
    annotations = pd.DataFrame(annotations)
    if not annotations.empty:
        annotations = annotations.drop(columns=["@class"], errors="ignore")
        annotations["beginDate"] = pd.to_datetime(annotations.beginDT, unit="ms").dt.strftime("%Y-%m-%dT%H:%M:%S")
        annotations["endDate"]   = pd.to_datetime(annotations.endDT,   unit="ms").dt.strftime("%Y-%m-%dT%H:%M:%S")

    data = add_annotation_qc_flags(data, annotations)
    data = data.where(data.rollup_annotations_qc_results != 4)

    _, unique_idx = np.unique(data["time"], return_index=True)
    data = data.isel(time=unique_idx).sel(time=slice(DATE_START, DATE_END))

    if refdes in REFDES_OVERRIDES:
        cond_str = REFDES_OVERRIDES[refdes]["cond"]
        print(f"  Applying override: {cond_str}")
        data = data.where(eval(cond_str), drop=True)

    print(f"  Dataset: {data.dims}")

    # ── Gross range ───────────────────────────────────────────────────────────
    plimit = get_pressure_limits(refdes)
    limits = [[0, 9], [-5, 35], plimit, [0, 42]]

    # process_gross_range uses CF names from TEST_PARAMETERS to compute thresholds
    # against the combined dataset. The returned gr_lookup has CF names as inp.
    gr_lookup = process_gross_range(data, TEST_PARAMETERS, limits,
                                    site=site, node=node, sensor=sensor,
                                    expanded=expanded)
    # ooi_data_explorations' process_gross_range names this column "parameter"
    # (singular, per its GR_HEADER), while process_climatology and the qc-lookup
    # CSVs use "parameters". Normalize once so the code below can rely on
    # "parameters" whichever library version is installed.
    gr_lookup = gr_lookup.rename(columns={"parameter": "parameters"})
    gr_lookup["qcConfig"] = gr_lookup["qcConfig"].apply(round_gr_qcconfig)

    # Override the pressure suspect_span with deployment-derived range
    try:
        deployments = M2M.get_deployments(refdes)
        if deployments is not None and len(deployments) > 0:
            min_depth = float(deployments["depth"].min())   # plain float, not np.float64
            max_depth = float(deployments["depth"].max())
            factor    = 0.1 if max_depth > 100 else 0.2
            pressure_suspect = [round(min_depth * (1 - factor), 4),
                                round(max_depth * (1 + factor), 4)]
            # Find the pressure parameter row (index 2 in TEST_PARAMETERS)
            for index in gr_lookup.index:
                if gr_lookup.loc[index, "parameters"]["inp"] == "sea_water_pressure":
                    gr_lookup.loc[index, "qcConfig"]["qartod"]["gross_range_test"]["suspect_span"] = pressure_suspect
                    break
            print(f"  Pressure suspect span set to {pressure_suspect}")
    except Exception as e:
        print(f"  WARNING: could not get deployment depths, using default pressure suspect span: {e}")

    # Generate figures now, while inp names still match the dataset CF names
    for index in gr_lookup.index:
        parameter = gr_lookup.loc[index, "parameters"]["inp"]
        qcCfg     = gr_lookup.loc[index, "qcConfig"]["qartod"]["gross_range_test"]
        fig, ax   = plot_gross_range(data, parameter, qcCfg["suspect_span"], qcCfg["fail_span"])
        ax.set_title(f"{refdes} — {parameter}")
        save_figure(fig, os.path.join(gr_fig_dir, f"{refdes}.{parameter}.png"))

    # Build lookup rows explicitly with stream-native alternate_parameter_names.
    # Each row is derived from the computed template (carries qcConfig, subsite,
    # node, sensor, notes) but gets a stream-specific inp and stream name.
    gr_template = gr_lookup.set_index(
        gr_lookup["parameters"].apply(lambda p: p["inp"])
    )
    gr_rows_list = []
    for num, stream in enumerate(streams):
        for j, cf_name in enumerate(TEST_PARAMETERS):
            row               = gr_template.loc[cf_name].copy()
            row["parameters"]  = {"inp": variables[num][j]}
            row["stream"]     = stream
            gr_rows_list.append(row)
    gr_lookup = pd.DataFrame(gr_rows_list).reset_index(drop=True)
    gr_lookup["source"] = get_source_string(refdes)

    # ── Climatology ───────────────────────────────────────────────────────────
    clm_lookup, clm_table = process_climatology(
        data, TEST_PARAMETERS[1:4:2], limits[1:4:2],
        site=site, node=node, sensor=sensor)

    clm_table = [round_clm_table(t) for t in clm_table]

    # Generate figures now, while inp names still match the dataset CF names
    clm_fail_spans = dict(zip(TEST_PARAMETERS[1:4:2], limits[1:4:2]))
    for index in clm_lookup.index:
        parameter = clm_lookup.loc[index, "parameters"]["inp"]
        fig, ax   = plot_climatology(data, parameter, clm_table[index % len(clm_table)],
                                     fail_span=clm_fail_spans[parameter])
        ax.set_title(f"{refdes} — {parameter}")
        save_figure(fig, os.path.join(clm_fig_dir, f"{refdes}.{parameter}.png"))

    # Build lookup rows explicitly with stream-native alternate_parameter_names.
    # Temperature is index 1, salinity is index 3 in TEST_PARAMETERS / variables.
    clm_template = clm_lookup.set_index(
        clm_lookup["parameters"].apply(lambda p: p["inp"])
    )
    clm_rows_list = []
    for num, stream in enumerate(streams):
        for j, cf_name in zip([1, 3], TEST_PARAMETERS[1:4:2]):
            row                = clm_template.loc[cf_name].copy()
            row["parameters"]  = {"inp": variables[num][j], "tinp": "time", "zinp": "None"}
            row["stream"]      = stream
            row["dataset_parameter"] = cf_name   # selects the climatology table
            clm_rows_list.append(row)
    clm_lookup = pd.DataFrame(clm_rows_list).reset_index(drop=True)

    # ── Upsert lookup CSVs ────────────────────────────────────────────────────
    os.makedirs(CLM_TABLE_DIR, exist_ok=True)

    gr_rows = gr_lookup.rename(columns={"parameter": "parameters"})[
        ["subsite", "node", "sensor", "stream", "parameters", "qcConfig", "source", "notes"]
    ].copy()
    for col in ("parameters", "qcConfig"):
        gr_rows[col] = gr_rows[col].astype(str)
    upsert_csv(GR_CSV, gr_rows, GR_KEY_COLS)

    clm_table_rel_paths = {}
    for i, long_name in enumerate(CLM_LONG_PARAM_NAMES):
        tbl_filename = f"{refdes}-{long_name}.csv"
        tbl_path     = os.path.join(CLM_TABLE_DIR, tbl_filename)
        with open(tbl_path, "w") as f:
            f.write(clm_table[i])
        clm_table_rel_paths[long_name] = f"climatology_tables/{tbl_filename}"  # "/" regardless of OS

    clm_rows = clm_lookup.copy()
    clm_rows["climatologyTable"] = clm_rows["dataset_parameter"].map(clm_table_rel_paths)
    clm_rows = clm_rows[
        ["subsite", "node", "sensor", "stream", "parameters", "climatologyTable", "source", "notes"]
    ].copy()
    clm_rows["parameters"] = clm_rows["parameters"].astype(str)
    upsert_csv(CLM_CSV, clm_rows, CLM_KEY_COLS)

    data.close()
    mark_complete(refdes)
    return "done"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("refdes", nargs="?", default=None,
                      help="Single reference designator to process")
    mode.add_argument("--batch", metavar="FILE",
                      help="Batch file with one reference designator per line")
    parser.add_argument("--force", action="store_true",
                        help="Reprocess even if results already exist")
    parser.add_argument("--expanded", action="store_true",
                        help="Use expanded (5 sigma) gross range limits instead of standard (3 sigma)")
    args = parser.parse_args()

    if args.batch:
        targets = read_batch_file(args.batch)
        print(f"Batch file: {args.batch} ({len(targets)} reference designators)\n")
    elif args.refdes:
        targets = [args.refdes]
    else:
        if not os.path.exists(BATCH_FILE):
            sys.exit(f"ERROR: No refdes given and default batch file not found ({BATCH_FILE}).\n"
                     f"Usage: python ctdbp_qartod.py --batch <file>  OR  python ctdbp_qartod.py <refdes>")
        targets = read_batch_file(BATCH_FILE)
        print(f"Using default batch file: {BATCH_FILE} ({len(targets)} reference designators)\n")

    results = {"done": [], "skipped": [], "failed": []}
    total   = len(targets)

    for n, refdes in enumerate(targets, 1):
        print(f"\n[{n}/{total}] {refdes}")
        try:
            status = process_refdes(refdes, force=args.force, expanded=args.expanded)
        except Exception:
            print(f"  ERROR:")
            traceback.print_exc()
            status = "failed"
        results[status].append(refdes)

    print(f"\n{'─' * 60}")
    print(f"Complete:  {len(results['done'])} processed, "
          f"{len(results['skipped'])} skipped, "
          f"{len(results['failed'])} failed.")
    if results["failed"]:
        print("\nFailed reference designators:")
        for rd in results["failed"]:
            print(f"  {rd}")


if __name__ == "__main__":
    main()
