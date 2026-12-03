#!/usr/bin/env python3
"""
ctdmo_qartod.py
---------------
Batch-processes QARTOD gross range and climatology tables for CGSN CTDMO
instruments. For each reference designator, loads the downloaded NetCDF,
applies annotation QC, computes thresholds, upserts the master lookup CSVs,
and saves figures locally.

Run ctdmo_download.py first to download the data.
Run ctdmo_statistics.py afterwards to validate the computed thresholds.

Usage
-----
    python ctdmo_qartod.py --batch refdes_list.txt
    python ctdmo_qartod.py GA01SUMO-RII11-02-CTDMOQ011
    python ctdmo_qartod.py --batch refdes_list.txt --force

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
import io
import os
import sys
import traceback
import warnings

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from ooinet import M2M
from blowdown_detection import detect_blowdowns
from ooi_data_explorations.common import get_annotations, add_annotation_qc_flags
from ooi_data_explorations.qartod.qc_processing import (
    process_gross_range, process_climatology,
    CLM_HEADER, GR_HEADER,
)
from ioos_qc.qartod import climatology_test, ClimatologyConfig

# Patch format_climatology to handle scalar or missing variance_explained
import ooi_data_explorations.qartod.qc_processing as _qc_proc
_orig_format_climatology = _qc_proc.format_climatology

def _patched_format_climatology(parameter, clm, *args, **kwargs):
    if hasattr(clm, "regression") and isinstance(clm.regression, dict):
        ve = clm.regression.get("variance_explained", 0)
        if not hasattr(ve, "__len__"):
            clm.regression["variance_explained"] = [ve]
    elif not hasattr(clm, "regression"):
        clm.regression = {"variance_explained": [0]}
    return _orig_format_climatology(parameter, clm, *args, **kwargs)

_qc_proc.format_climatology = _patched_format_climatology
import ooi_data_explorations.qartod.qc_processing
ooi_data_explorations.qartod.qc_processing.format_climatology = _patched_format_climatology

# ── Configuration ─────────────────────────────────────────────────────────────
BATCH_FILE   = "refdes_list.txt"
DOWNLOAD_DIR = os.path.join(os.path.expanduser("~"), "QARTOD", "CTDMO", "downloads")
RESULTS_ROOT = os.path.join(os.path.expanduser("~"), "QARTOD", "CTDMO", "results")
DATE_START   = "2014-01-01T00:00:00"
DATE_END     = "2024-01-01T00:00:00"

_QARTOD_REPO  = os.path.join(os.path.expanduser("~"), "code", "qc-lookup", "qartod", "ctdmo")
GR_CSV        = os.path.join(_QARTOD_REPO, "ctdmo_qartod_gross_range_test_values.csv")
CLM_CSV       = os.path.join(_QARTOD_REPO, "ctdmo_qartod_climatology_test_values.csv")
CLM_TABLE_DIR = os.path.join(_QARTOD_REPO, "climatology_tables")

# Fail span pressure limits by sensor class
PRESSURE_LIMITS = {
    "CTDMOG": [0, 1000],
    "CTDMOQ": [0, 1000],
    "CTDMOH": [0, 3500],
    "CTDMOR": [0, 3500],
}
DEFAULT_PRESSURE_LIMIT = [0, 5000]

TEST_PARAMETERS = [
    "sea_water_electrical_conductivity",
    "sea_water_temperature",
    "sea_water_pressure",
    "sea_water_practical_salinity",
]

# Stream-native alternate_parameter_names — same for all streams and sensor types
STREAM_VARIABLES = [
    ["ctdmo_seawater_conductivity", "ctdmo_seawater_temperature", "ctdmo_seawater_pressure", "practical_salinity"],
    ["ctdmo_seawater_conductivity", "ctdmo_seawater_temperature", "ctdmo_seawater_pressure", "practical_salinity"],
    ["ctdmo_seawater_conductivity", "ctdmo_seawater_temperature", "ctdmo_seawater_pressure", "practical_salinity"],
]

# Climatology table files are named {refdes}-{dataset parameter name}.csv, and
# the climatologyTable column must point at that file. These are the dataset
# (CF) names, NOT the stream-native "inp" names, and are kept in the same order
# as the parameters passed to process_climatology (temperature, salinity).
CLM_LONG_PARAM_NAMES = TEST_PARAMETERS[1:4:2]
GR_KEY_COLS  = ["subsite", "node", "sensor", "stream", "parameters"]
CLM_KEY_COLS = ["subsite", "node", "sensor", "stream", "parameters"]

# Per-refdes data cleaning filters applied after annotation QC and trimming.
# Values are lists of filter operations, each either:
#   {"type": "where",  "cond": "<eval string>"}   — xr.Dataset.where(drop=True)
#   {"type": "nan",    "var": "<var>", "cond": "<eval string>"}  — set matching indices to NaN
REFDES_OVERRIDES = {
    "GA01SUMO-RII11-02-CTDMOQ011": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "data['sea_water_practical_salinity'] < 33.9"}],
    "GA01SUMO-RII11-02-CTDMOQ014": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "data['sea_water_practical_salinity'] < 33.9"}],
    "GA01SUMO-RII11-02-CTDMOQ015": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "data['sea_water_practical_salinity'] < 33.9"}],
    "GA03FLMA-RIM01-02-CTDMOG045": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "data['sea_water_practical_salinity'] < 33.9"}],
    "GA03FLMA-RIM01-02-CTDMOG046": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "data['sea_water_practical_salinity'] < 33.9"}],
    "GA03FLMA-RIM01-02-CTDMOG047": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "data['sea_water_practical_salinity'] < 34.0"}],
    "GA03FLMA-RIM01-02-CTDMOG048": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "data['sea_water_practical_salinity'] < 34.0"}],
    "GA03FLMB-RIM01-02-CTDMOG060": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "data['sea_water_practical_salinity'] < 34.0"}],
    "GA03FLMB-RIM01-02-CTDMOG063": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "data['sea_water_practical_salinity'] < 34.0"}],
    "GA03FLMB-RIM01-02-CTDMOG064": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "data['sea_water_practical_salinity'] < 34.0"}],
    "GA03FLMB-RIM01-02-CTDMOG065": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "data['sea_water_practical_salinity'] < 34.0"}],
    "GA03FLMB-RIM01-02-CTDMOG066": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "data['sea_water_practical_salinity'] < 34.0"}],
    "GA03FLMB-RIM01-02-CTDMOG067": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "data['sea_water_practical_salinity'] < 34.0"}],
    "GA03FLMB-RIM01-02-CTDMOG068": [{"type": "where", "cond": "(data.time < pd.to_datetime('2015-05-01')) | (data.time > pd.to_datetime('2015-09-01'))"}],
    "GA01SUMO-RII11-02-CTDMOR018": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "data['sea_water_practical_salinity'] < 34.0"}],
    "GA02HYPM-RIM01-02-CTDMOG039": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "data['sea_water_practical_salinity'] < 33.7"}],
    "GA03FLMA-RIM01-02-CTDMOG044": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "data['sea_water_practical_salinity'] < 33.9"}],
    "GI01SUMO-RII11-02-CTDMOQ011": [
        {"type": "nan", "var": "sea_water_practical_salinity", "cond": "(data['sea_water_practical_salinity'] < 34.3) | (data['sea_water_practical_salinity'] > 36)"},
        {"type": "nan", "var": "sea_water_temperature",        "cond": "(data['sea_water_temperature'] < 0) | (data['sea_water_temperature'] > 20)"},
    ],
    "GI01SUMO-RII11-02-CTDMOQ012": [
        {"type": "nan", "var": "sea_water_practical_salinity", "cond": "(data['sea_water_practical_salinity'] < 34.3) | (data['sea_water_practical_salinity'] > 36)"},
        {"type": "nan", "var": "sea_water_temperature",        "cond": "(data['sea_water_temperature'] < 0) | (data['sea_water_temperature'] > 10)"},
    ],
    "GI01SUMO-RII11-02-CTDMOQ013": [
        {"type": "where", "cond": "data.deployment != 3"},
        {"type": "nan",   "var": "sea_water_practical_salinity", "cond": "(data['sea_water_practical_salinity'] < 34.5) | (data['sea_water_practical_salinity'] > 36)"},
        {"type": "nan",   "var": "sea_water_temperature",        "cond": "(data['sea_water_temperature'] < 0) | (data['sea_water_temperature'] > 20)"},
    ],
    "GI01SUMO-RII11-02-CTDMOQ014": [{"type": "where", "cond": "data.deployment != 2"}],
    "GI01SUMO-RII11-02-CTDMOQ016": [{"type": "where", "cond": "data.deployment != 2"}],
    "GI03FLMA-RI000-00-CTDMOH700": [{"type": "where", "cond": "data.deployment != 2"}],
    "GP02HYPM-RIM01-02-CTDMOG039": [{"type": "where", "cond": "data.deployment != 1"}],
    "GP03FLMA-RIM01-02-CTDMOG048": [{"type": "where", "cond": "(data.time <= pd.to_datetime('2015-05')) | (data.time >= pd.to_datetime('2015-07'))"}],
    "GP03FLMA-RIM01-02-CTDMOH049": [{"type": "where", "cond": "data.deployment != 4"}],
    "GP03FLMB-RIM01-02-CTDMOG061": [{"type": "where", "cond": "(data.time <= pd.to_datetime('2016-08')) | (data.time >= pd.to_datetime('2016-12'))"}],
    "GS01SUMO-RII11-02-CTDMOQ012": [{"type": "where", "cond": "data.time <= pd.to_datetime('2018-11')"}],
    "GS01SUMO-RII11-02-CTDMOQ013": [{"type": "where", "cond": "data.time <= pd.to_datetime('2018-11')"}],
    "GS01SUMO-RII11-02-CTDMOQ014": [{"type": "where", "cond": "(data.practical_salinity <= 42) & (data.practical_salinity >= 32)"}],
    "GS01SUMO-RII11-02-CTDMOQ015": [{"type": "where", "cond": "(data.ctdmo_seawater_pressure <= 300) & (data.ctdmo_seawater_pressure >= 200)"}],
    "GS01SUMO-RII11-02-CTDMOR020": [
        {"type": "where", "cond": "data.ctdmo_seawater_pressure >= 1350"},
        {"type": "where", "cond": "data.practical_salinity <= 42"},
        {"type": "where", "cond": "(data.time <= pd.to_datetime('2015-07')) | (data.time >= pd.to_datetime('2015-11'))"},
    ],
    "GS03FLMB-RIM01-02-CTDMOG060": [{"type": "where", "cond": "(data.practical_salinity <= 34.5) & (data.practical_salinity >= 33.9)"}],
    "GS03FLMB-RIM01-02-CTDMOG066": [
        {"type": "where", "cond": "data.practical_salinity >= 34.1"},
        {"type": "where", "cond": "(data.time <= pd.to_datetime('2015-08')) | (data.time >= pd.to_datetime('2016-01'))"},
    ],
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_dirs(*parts):
    path = os.path.abspath(os.path.join(*parts))
    os.makedirs(path, exist_ok=True)
    return path


def read_batch_file(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]


def get_pressure_limits(refdes):
    """Return fail-span pressure limits for the instrument class."""
    for key, limits in PRESSURE_LIMITS.items():
        if key in refdes:
            return limits
    return DEFAULT_PRESSURE_LIMIT


def get_streams(refdes):
    """Return (streams, variables) for a given refdes."""
    if "CTDMOQ" in refdes or "CTDMOR" in refdes:
        streams = [
            "ctdmo_ghqr_imodem_instrument",
            "ctdmo_ghqr_imodem_instrument_recovered",
            "ctdmo_ghqr_instrument_recovered",
        ]
    else:
        streams = [
            "ctdmo_ghqr_sio_mule_instrument",
            "ctdmo_ghqr_sio_mule_instrument_recovered",
            "ctdmo_ghqr_instrument_recovered",
        ]
    return streams, STREAM_VARIABLES


def get_source_string(refdes):
    base = ("Sensor min/max based on the vendor sensor specifications. "
            "The user min/max is the historical mean of all data collected")
    if refdes.startswith(("GA", "GS")):
        return base + " +/- 3 standard deviations."
    return base + f" up to {DATE_END[:10]} +/- 3 standard deviations."


def apply_overrides(data, refdes):
    """Apply per-refdes data cleaning filters."""
    if refdes not in REFDES_OVERRIDES:
        return data
    for op in REFDES_OVERRIDES[refdes]:
        if op["type"] == "where":
            data = data.where(eval(op["cond"]), drop=True)
        elif op["type"] == "nan":
            mask, = np.where(eval(op["cond"]))
            data[op["var"]][mask] = np.nan
    return data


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

    # Build month->column map from original string headers
    month_to_col = {ast.literal_eval(col)[0]: col for col in clm.columns}

    dstart = data["time"].resample(time="1M", label="left").count()["time"].values
    dend   = data["time"].resample(time="1M", label="right").count()["time"].values
    monthly_avg = np.array([np.mean(clm[month_to_col[pd.to_datetime(d).month]].values[0])
                            if pd.to_datetime(d).month in month_to_col else np.nan for d in dend])
    monthly_min = np.array([clm[month_to_col[pd.to_datetime(d).month]].values[0][0]
                            if pd.to_datetime(d).month in month_to_col else np.nan for d in dend])
    monthly_max = np.array([clm[month_to_col[pd.to_datetime(d).month]].values[0][1]
                            if pd.to_datetime(d).month in month_to_col else np.nan for d in dend])

    c = ClimatologyConfig()
    for p_range in clm.index:
        pmin, pmax = ast.literal_eval(p_range)
        if pmax == 0:
            pmax = 5000
        for col, (vmin, vmax) in clm.loc[p_range].to_dict().items():
            month = ast.literal_eval(col)[0]  # "[1, 1]" -> 1
            c.add(tspan=[month, month], vspan=[vmin, vmax],
                  fspan=fail_span, zspan=[pmin, pmax], period="month")

    clm_results = climatology_test(c, inp=data[var], tinp=data["time"],
                                   zinp=data["sea_water_pressure"])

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
    blowdown_dir  = make_dirs(RESULTS_ROOT, "blowdowns")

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
        raise FileNotFoundError(f"No downloaded data at {nc_path}. Run ctdmo_download.py first.")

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

    data = apply_overrides(data, refdes)
    print(f"  Dataset: {data.dims}")

    # ── Fetch deployment metadata (used for both blowdowns and pressure span) ─
    deployments = None
    deployment_depths = None
    try:
        deployments = M2M.get_deployments(refdes)
        if deployments is not None and len(deployments) > 0:
            deployment_depths = dict(zip(
                deployments["deploymentNumber"].astype(int),
                deployments["depth"].astype(float)
            ))
            print(f"  Deployment depths: {deployment_depths}")
    except Exception as e:
        print(f"  WARNING: could not fetch deployment metadata: {e}")

    # ── Blowdown detection ────────────────────────────────────────────────────
    blowdown_flag = np.zeros(data.dims["time"], dtype=bool)
    blowdown_events = pd.DataFrame()

    pressure_var = next(
        (v for v in ["sea_water_pressure", "ctdmo_seawater_pressure"] if v in data.variables),
        None
    )

    if pressure_var is not None:
        if deployment_depths:
            # Use metadata depths as nominal depth per deployment
            blowdown_events, blowdown_flag = detect_blowdowns(
                pressure=data[pressure_var].values,
                times=pd.DatetimeIndex(data["time"].values),
                deployment_ids=data["deployment"].values,
                deployment_depths=deployment_depths,
            )
        else:
            # Fall back to adaptive estimation from pressure distribution
            print("  WARNING: no deployment metadata — estimating nominal depth from pressure data.")
            dep_ids = data["deployment"].values
            fallback_depths = {}
            for dep_id in np.unique(dep_ids):
                p_dep = data[pressure_var].values[dep_ids == dep_id]
                p_v   = p_dep[~np.isnan(p_dep)]
                if len(p_v) >= 20:
                    fallback_depths[int(dep_id)] = float(np.percentile(p_v, 10))
            blowdown_events, blowdown_flag = detect_blowdowns(
                pressure=data[pressure_var].values,
                times=pd.DatetimeIndex(data["time"].values),
                deployment_ids=data["deployment"].values,
                deployment_depths=fallback_depths,
            )

        n_blowdown = int(blowdown_flag.sum())
        print(f"  Blowdowns: {len(blowdown_events)} events, {n_blowdown:,} samples "
              f"({100 * n_blowdown / data.dims['time']:.1f}%) flagged and excluded")

        # Save blowdown event table -- always, even with zero events, so
        # downstream instruments (blowdown.py, ooi_blowdown_flag.py) can tell
        # "CTDMO checked, no blowdowns" apart from "CTDMO never processed".
        bd_path = os.path.join(blowdown_dir, f"{refdes}.blowdowns.csv")
        blowdown_events.to_csv(bd_path, index=False)
        print(f"  Blowdown events ({len(blowdown_events)}) saved to: {bd_path}")
    else:
        print("  WARNING: no pressure variable found — skipping blowdown detection.")

    # ── Exclude blowdown samples from QARTOD threshold calculations ───────────
    # Use .where() to NaN out all variables at blowdown times, preserving
    # the dataset structure (isel with drop=True would shift indices).
    if blowdown_flag.any():
        data = data.where(~xr.DataArray(blowdown_flag, dims=["time"]))
        print(f"  Dataset after blowdown exclusion: {data.dims} "
              f"({(~blowdown_flag).sum():,} samples retained)")

    # ── Gross range ───────────────────────────────────────────────────────────
    plimit = get_pressure_limits(refdes)
    limits = [[0, 9], [-5, 35], plimit, [0, 42]]

    gr_lookup = process_gross_range(data, TEST_PARAMETERS, limits,
                                    site=site, node=node, sensor=sensor,
                                    expanded=expanded)
    # ooi_data_explorations' process_gross_range names this column "parameter"
    # (singular, per its GR_HEADER), while process_climatology and the qc-lookup
    # CSVs use "parameters". Normalize once so the code below can rely on
    # "parameters" whichever library version is installed.
    gr_lookup = gr_lookup.rename(columns={"parameter": "parameters"})
    gr_lookup["qcConfig"] = gr_lookup["qcConfig"].apply(round_gr_qcconfig)

    # Override pressure suspect span from deployment depths
    if deployment_depths is not None and len(deployment_depths) > 0:
        try:
            min_depth = min(deployment_depths.values())
            max_depth = max(deployment_depths.values())
            factor    = 0.1 if max_depth > 100 else 0.2
            pressure_suspect = [round(min_depth * (1 - factor), 4),
                                 round(max_depth * (1 + factor), 4)]
            for index in gr_lookup.index:
                if gr_lookup.loc[index, "parameters"]["inp"] == "sea_water_pressure":
                    gr_lookup.loc[index, "qcConfig"]["qartod"]["gross_range_test"]["suspect_span"] = pressure_suspect
                    break
            print(f"  Pressure suspect span: {pressure_suspect}")
        except Exception as e:
            print(f"  WARNING: could not set pressure suspect span: {e}")

    # Generate figures before stream replication (CF names still match dataset)
    for index in gr_lookup.index:
        parameter = gr_lookup.loc[index, "parameters"]["inp"]
        qcCfg     = gr_lookup.loc[index, "qcConfig"]["qartod"]["gross_range_test"]
        fig, ax   = plot_gross_range(data, parameter, qcCfg["suspect_span"], qcCfg["fail_span"])
        ax.set_title(f"{refdes} — {parameter}")
        save_figure(fig, os.path.join(gr_fig_dir, f"{refdes}.{parameter}.png"))

    # Build lookup rows explicitly with stream-native variable names
    gr_template = gr_lookup.set_index(gr_lookup["parameters"].apply(lambda p: p["inp"]))
    gr_rows_list = []
    for num, stream in enumerate(streams):
        for j, cf_name in enumerate(TEST_PARAMETERS):
            row              = gr_template.loc[cf_name].copy()
            row["parameters"] = {"inp": variables[num][j]}
            row["stream"]     = stream
            gr_rows_list.append(row)
    gr_lookup = pd.DataFrame(gr_rows_list).reset_index(drop=True)
    gr_lookup["source"] = get_source_string(refdes)

    # ── Climatology ───────────────────────────────────────────────────────────
    clm_lookup, clm_table = process_climatology(
        data, TEST_PARAMETERS[1:4:2], limits[1:4:2],
        site=site, node=node, sensor=sensor)

    clm_table = [round_clm_table(t) for t in clm_table]

    # Generate figures before stream replication
    clm_fail_spans = dict(zip(TEST_PARAMETERS[1:4:2], limits[1:4:2]))
    for index in clm_lookup.index:
        parameter = clm_lookup.loc[index, "parameters"]["inp"]
        fig, ax   = plot_climatology(data, parameter, clm_table[index % len(clm_table)],
                                     fail_span=clm_fail_spans[parameter])
        ax.set_title(f"{refdes} — {parameter}")
        save_figure(fig, os.path.join(clm_fig_dir, f"{refdes}.{parameter}.png"))

    # Build lookup rows explicitly with stream-native variable names
    clm_template = clm_lookup.set_index(clm_lookup["parameters"].apply(lambda p: p["inp"]))
    clm_rows_list = []
    for num, stream in enumerate(streams):
        for j, cf_name in zip([1, 3], TEST_PARAMETERS[1:4:2]):
            row               = clm_template.loc[cf_name].copy()
            row["parameters"] = {"inp": variables[num][j], "tinp": "time", "zinp": "None"}
            row["stream"]     = stream
            row["dataset_parameter"] = cf_name   # selects the climatology table
            clm_rows_list.append(row)
    clm_lookup = pd.DataFrame(clm_rows_list).reset_index(drop=True)

    # ── Upsert lookup CSVs ────────────────────────────────────────────────────
    os.makedirs(CLM_TABLE_DIR, exist_ok=True)

    gr_rows = gr_lookup[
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
    mode.add_argument("refdes", nargs="?", default=None)
    mode.add_argument("--batch", metavar="FILE")
    parser.add_argument("--force", action="store_true")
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
            sys.exit(f"ERROR: No refdes given and default batch file not found ({BATCH_FILE}).")
        targets = read_batch_file(BATCH_FILE)
        print(f"Using default batch file: {BATCH_FILE} ({len(targets)} reference designators)\n")

    results = {"done": [], "skipped": [], "failed": []}
    for n, refdes in enumerate(targets, 1):
        print(f"\n[{n}/{len(targets)}] {refdes}")
        try:
            status = process_refdes(refdes, force=args.force, expanded=args.expanded)
        except Exception:
            print("  ERROR:")
            traceback.print_exc()
            status = "failed"
        results[status].append(refdes)

    print(f"\n{'─' * 60}")
    print(f"Complete:  {len(results['done'])} processed, "
          f"{len(results['skipped'])} skipped, "
          f"{len(results['failed'])} failed.")
    if results["failed"]:
        print("\nFailed:")
        for rd in results["failed"]:
            print(f"  {rd}")


if __name__ == "__main__":
    main()
