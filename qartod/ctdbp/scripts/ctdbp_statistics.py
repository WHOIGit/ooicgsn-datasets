#!/usr/bin/env python3
"""
ctdbp_statistics.py
-------------------
Tests QARTOD gross range and climatology thresholds against the downloaded
data and reports what fraction of points fall outside the computed ranges.
Statistics are computed per data stream (telemetered, recovered_host,
recovered_inst) using each stream's native variable names, matching how
the lookup table entries are keyed.

Expected behavior: ~0.3% of points should be flagged suspect (3 standard
deviations). Results are flagged if the suspect rate is:
  - Too high : > 0.6% (2x the 0.3% target)
  - Too low  : < 0.05% (near-zero flags suggest thresholds are too wide)

For climatology, only suspect flags are checked (QC-4 is collapsed to QC-3).
For gross range, suspect and fail counts are reported separately; the combined
rate (suspect + fail) is used for the threshold check.

Usage
-----
    # Run against all refdes in the batch file:
    python ctdbp_statistics.py --batch refdes_list.txt

    # Run against a single refdes:
    python ctdbp_statistics.py CP01CNSM-MFD37-03-CTDBPD000

Output (per run)
----------------
    {RESULTS_ROOT}/statistics/{refdes}.statistics.json   — per-refdes detail
    {RESULTS_ROOT}/statistics/report_{timestamp}.txt     — full summary report
"""

import argparse
import ast
import datetime
import io
import json
import os
import sys
import traceback
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import xarray as xr

from ooinet import M2M
from ooi_data_explorations.common import (
    get_annotations, add_annotation_qc_flags, load_kdata,
)
from ooi_data_explorations.uncabled.process_ctdbp import ctdbp_datalogger, ctdbp_instrument
from ioos_qc.qartod import gross_range_test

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

REFDES_OVERRIDES = {
    "CP04OSSM-MFD37-03-CTDBPE000": {"cond": 'ds.deployment != 1'},
    "GI01SUMO-RII11-02-CTDBPP031": {"cond": '(ds["sea_water_pressure"] > 0) & (ds["sea_water_practical_salinity"] > 34.2)'},
    "GI01SUMO-RII11-02-CTDBPP032": {"cond": '(ds["sea_water_pressure"] < 100) & (ds["sea_water_practical_salinity"] > 34.5) & (ds["sea_water_pressure"] > 0)'},
    "GI01SUMO-RII11-02-CTDBPP033": {"cond": '(ds["sea_water_pressure"] < 150) & (ds["sea_water_practical_salinity"] > 34.79)'},
}

# # Flagging thresholds (as fractions, not percent)
# TARGET_RATE = 0.003   # 0.3% — expected suspect rate
# HIGH_THRESH = 0.006   # 0.6% — 2x target; flag as too high
# LOW_THRESH  = 0.0005  # 0.05% — near-zero; flag as suspiciously low

METHOD_MAP = {
    "tele": ("tele", ctdbp_datalogger),
    "host": ("host", ctdbp_datalogger),
    "inst": ("inst", ctdbp_instrument),
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def read_batch_file(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]


def make_dirs(*parts):
    path = os.path.abspath(os.path.join(*parts))
    os.makedirs(path, exist_ok=True)
    return path


# def flag_rate(rate):
#     if rate > HIGH_THRESH:
#         return "HIGH"
#     if rate < LOW_THRESH:
#         return "LOW"
#     return "OK"


def load_streams(refdes):
    """
    Load and process each available data stream individually.

    Returns
    -------
    dict  keyed by stream name → processed xr.Dataset (annotations applied,
          QC-4 removed, trimmed to DATE_START–DATE_END, overrides applied).
          Streams with no data are omitted.
    """
    site, node, sensor = refdes.split("-", 2)

    datastreams = M2M.get_datastreams(refdes)
    keep        = datastreams["stream"].apply(
        lambda x: not any(kw in x for kw in ("metadata", "blank", "power"))
    )
    datastreams = datastreams[keep]

    # Load annotations once — same for all streams
    annotations = get_annotations(site, node, sensor)
    annotations = pd.DataFrame(annotations)
    if not annotations.empty:
        annotations = annotations.drop(columns=["@class"], errors="ignore")
        annotations["beginDate"] = pd.to_datetime(annotations.beginDT, unit="ms").dt.strftime("%Y-%m-%dT%H:%M:%S")
        annotations["endDate"]   = pd.to_datetime(annotations.endDT,   unit="ms").dt.strftime("%Y-%m-%dT%H:%M:%S")

    stream_datasets = {}

    for method in datastreams["method"].unique():
        stream = datastreams[datastreams["method"] == method]["stream"].iloc[0]

        for key, (tag, processor) in METHOD_MAP.items():
            if key not in method:
                continue

            print(f"    Loading {method} / {stream} ...")
            try:
                ds = load_kdata(site, node, sensor, method, stream,
                                tag=f"*{refdes}*.nc")
                ds = processor(ds)
            except Exception as e:
                print(f"    WARNING: could not load {method}/{stream}: {e}")
                break

            if ds is None or ds.dims.get("time", 0) == 0:
                print(f"    WARNING: no data for {method}/{stream}, skipping.")
                break

            # Annotations
            if not annotations.empty:
                ds = add_annotation_qc_flags(ds, annotations)
                ds = ds.where(ds.rollup_annotations_qc_results != 4)

            # Deduplicate and trim
            _, unique_idx = np.unique(ds["time"], return_index=True)
            ds = ds.isel(time=unique_idx).sel(time=slice(DATE_START, DATE_END))

            # Per-refdes overrides (variable 'ds' intentional for eval)
            if refdes in REFDES_OVERRIDES:
                cond_str = REFDES_OVERRIDES[refdes]["cond"]
                ds = ds.where(eval(cond_str), drop=True)

            stream_datasets[stream] = ds
            break

    return stream_datasets


def run_gross_range(stream_datasets, refdes):
    """
    Apply the gross range lookup table to each stream dataset.

    Returns
    -------
    dict  keyed by stream → parameter → {total, suspect, fail, suspect_rate,
                                          fail_rate, combined_rate, flag,
                                          suspect_span, fail_span}
    """
    gr_table = pd.read_csv(GR_CSV)
    site, node, sensor = refdes.split("-", 2)
    rows = gr_table[
        (gr_table["subsite"] == site)   &
        (gr_table["node"]    == node)   &
        (gr_table["sensor"]  == sensor)
    ]

    if rows.empty:
        raise ValueError(f"No gross range entries found in {GR_CSV} for {refdes}")

    statistics = {}

    for _, row in rows.iterrows():
        stream = row["stream"]
        ds     = stream_datasets.get(stream)

        if ds is None:
            continue  # stream not available for this refdes

        params       = ast.literal_eval(row["parameters"])
        inp          = params["inp"]
        qcConfig     = ast.literal_eval(row["qcConfig"])
        fail_span    = qcConfig["qartod"]["gross_range_test"]["fail_span"]
        suspect_span = qcConfig["qartod"]["gross_range_test"]["suspect_span"]

        # Resolve variable name: try inp directly, then check alternate_parameter_name
        if inp in ds.variables:
            var = inp
        else:
            var = next(
                (v for v in ds.variables
                 if ds[v].attrs.get("alternate_parameter_name") == inp),
                None
            )

        if var is None:
            print(f"    WARNING: {inp} not found in {stream}, skipping.")
            continue

        values  = ds[var].values
        total   = int((~np.isnan(values)).sum())
        if total == 0:
            continue

        results = gross_range_test(
            inp=np.where(np.isnan(values), 999999, values),
            fail_span=fail_span,
            suspect_span=suspect_span)

        suspect       = int((results.data == 3).sum())
        fail          = int((results.data == 4).sum())
        combined_rate = (suspect + fail) / total

        statistics.setdefault(stream, {})[inp] = {
            "total":         total,
            "suspect":       suspect,
            "fail":          fail,
            "suspect_rate":  round(suspect / total, 6),
            "fail_rate":     round(fail    / total, 6),
            "combined_rate": round(combined_rate,   6),
            # "flag":          flag_rate(combined_rate),
            "suspect_span":  suspect_span,
            "fail_span":     fail_span,
        }

    return statistics


def run_climatology(stream_datasets, refdes):
    """
    Apply the climatology lookup table to each stream dataset.

    For each data point, finds the matching month and pressure bin in the
    climatology table and checks whether the value falls within [vmin, vmax].
    Points outside the range are counted as suspect.

    Returns
    -------
    dict  keyed by stream -> parameter -> {total, suspect, suspect_rate, flag}
    """
    clm_table = pd.read_csv(CLM_CSV)
    site, node, sensor = refdes.split("-", 2)
    rows = clm_table[
        (clm_table["subsite"] == site)   &
        (clm_table["node"]    == node)   &
        (clm_table["sensor"]  == sensor)
    ]

    if rows.empty:
        raise ValueError(f"No climatology entries found in {CLM_CSV} for {refdes}")

    statistics = {}

    for _, row in rows.iterrows():
        stream   = row["stream"]
        ds       = stream_datasets.get(stream)

        if ds is None:
            continue

        params   = ast.literal_eval(row["parameters"])
        inp      = params["inp"]
        tbl_path = os.path.join(os.path.dirname(CLM_CSV), row["climatologyTable"])

        if not os.path.exists(tbl_path):
            print(f"    WARNING: climatology table not found: {tbl_path}")
            continue

        # Resolve variable name
        if inp in ds.variables:
            var = inp
        else:
            var = next(
                (v for v in ds.variables
                 if ds[v].attrs.get("alternate_parameter_name") == inp),
                None
            )
        if var is None:
            print(f"    WARNING: {inp} not found in {stream}, skipping.")
            continue

        # Resolve pressure variable
        pressure_var = next(
            (v for v in ["sea_water_pressure", "ctdbp_seawater_pressure", "pressure"]
             if v in ds.variables),
            None
        )
        if pressure_var is None:
            print(f"    WARNING: no pressure variable found in {stream}, skipping.")
            continue

        # Load and parse the climatology table
        # Rows = pressure bins as "[pmin, pmax]"
        # Columns = month spans as "[month, month]"
        # Values = [vmin, vmax]
        with open(tbl_path) as f:
            tbl_str = f.read()

        clm = pd.read_csv(io.StringIO(tbl_str), index_col=0)
        clm = clm.applymap(ast.literal_eval) if hasattr(clm, "applymap") else clm.map(ast.literal_eval)

        # Build lookup structures:
        #   month_ranges: {month_int: (vmin, vmax)} per pressure bin
        #   pressure_bins: list of (pmin, pmax) in order
        pressure_bins = [tuple(ast.literal_eval(idx)) for idx in clm.index]        # columns are "[month, month]" strings; extract the month integer
        month_cols    = {ast.literal_eval(col)[0]: col for col in clm.columns}

        # Pull data arrays
        values   = ds[var].values
        pressure = ds[pressure_var].values
        times    = pd.DatetimeIndex(ds["time"].values)
        months   = times.month  # integer 1–12

        total   = int((~np.isnan(values)).sum())
        if total == 0:
            continue

        suspect = 0

        for i in range(len(values)):
            v = values[i]
            if np.isnan(v):
                continue

            month = months[i]
            p     = pressure[i]

            # Find the matching pressure bin (first bin where pmin <= p <= pmax)
            # [0, 0] is the convention for "no depth binning" — matches everything
            pbin_col = None
            for (pmin, pmax) in pressure_bins:
                if pmin == 0 and pmax == 0:
                    pbin_col = clm.index[pressure_bins.index((pmin, pmax))]
                    break
                if not np.isnan(p) and pmin <= p <= pmax:
                    pbin_col = clm.index[pressure_bins.index((pmin, pmax))]
                    break

            if pbin_col is None:
                continue  # point outside all pressure bins

            # Get the [vmin, vmax] for this month
            if month not in month_cols:
                continue
            vmin, vmax = clm.loc[pbin_col, month_cols[month]]

            if v < vmin or v > vmax:
                suspect += 1

        rate = suspect / total if total > 0 else 0.0
        statistics.setdefault(stream, {})[inp] = {
            "total":        total,
            "suspect":      suspect,
            "suspect_rate": round(rate, 6),
            # "flag":         flag_rate(rate),
        }

    return statistics


# ── Per-refdes entry point ────────────────────────────────────────────────────

def run_statistics(refdes):
    """Run gross range and climatology statistics for one refdes. Return result dict."""
    print(f"  Loading streams...")
    stream_datasets = load_streams(refdes)

    if not stream_datasets:
        raise RuntimeError(f"No stream data could be loaded for {refdes}")

    print(f"  Loaded streams: {list(stream_datasets.keys())}")

    print(f"  Running gross range statistics...")
    gr_stats = run_gross_range(stream_datasets, refdes)

    print(f"  Running climatology statistics...")
    clm_stats = run_climatology(stream_datasets, refdes)

    for ds in stream_datasets.values():
        ds.close()

    return {
        "refdes":      refdes,
        "generated":   datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "gross_range": gr_stats,
        "climatology": clm_stats,
    }


# ── Reporting ─────────────────────────────────────────────────────────────────

# def _pct(rate):
#     return f"{rate * 100:.4f}%"


# def _flag_label(flag):
#     return {"OK": "    ", "HIGH": "HIGH", "LOW": "LOW "}[flag]


# def format_report(all_results, timestamp):
#     """
#     Format a human-readable text report from a list of per-refdes result dicts.
#     Flagged entries are collected into a summary at the top.
#     """
#     lines = []
#     sep   = "─" * 80

#     lines += [
#         sep,
#         f"  CTDBP QARTOD Statistics Report",
#         f"  Generated : {timestamp}",
#         f"  Thresholds: target {_pct(TARGET_RATE)}  |  "
#         f"flag HIGH > {_pct(HIGH_THRESH)}  |  flag LOW < {_pct(LOW_THRESH)}",
#         sep,
#         "",
#     ]

#     # Collect all flagged entries for the summary section
#     flagged = []
#     for result in all_results:
#         if "error" in result:
#             continue
#         refdes = result["refdes"]
#         for test_key, label in [("gross_range", "GR"), ("climatology", "CLM")]:
#             for stream, params in result[test_key].items():
#                 for param, stats in params.items():
#                     if stats["flag"] != "OK":
#                         flagged.append((refdes, label, stream, param, stats))

#     # Summary
#     if flagged:
#         lines.append(f"  ⚠  {len(flagged)} FLAGGED RESULT(S) REQUIRING REVIEW")
#         lines.append("")
#         lines.append(f"  {'REFDES':<45} {'TEST':<4} {'STREAM':<40} {'PARAM':<35} {'FLAG':<5} {'RATE'}")
#         lines.append(f"  {'-'*45} {'-'*4} {'-'*40} {'-'*35} {'-'*5} {'-'*8}")
#         for refdes, label, stream, param, stats in flagged:
#             rate = stats.get("combined_rate", stats.get("suspect_rate", 0))
#             lines.append(
#                 f"  {refdes:<45} {label:<4} {stream:<40} {param:<35} {stats['flag']:<5} {_pct(rate)}"
#             )
#         lines.append("")
#     else:
#         lines.append("  ✓  All results within expected range.")
#         lines.append("")

#     lines.append(sep)
#     lines.append("")

#     # Detail section — one block per refdes
#     for result in all_results:
#         refdes = result["refdes"]
#         lines.append(f"  {refdes}")
#         lines.append(f"  {'─' * len(refdes)}")

#         if "error" in result:
#             lines.append(f"  ERROR: {result['error']}")
#             lines.append("")
#             continue

#         for test_key, label in [("gross_range", "Gross Range"), ("climatology", "Climatology")]:
#             lines.append(f"  {label}")
#             for stream, params in result[test_key].items():
#                 lines.append(f"    Stream: {stream}")
#                 for param, stats in params.items():
#                     flag  = _flag_label(stats["flag"])
#                     total = stats["total"]
#                     if test_key == "gross_range":
#                         rate = stats["combined_rate"]
#                         lines.append(
#                             f"    [{flag}]  {param:<40}  "
#                             f"n={total:>7,}  "
#                             f"suspect={stats['suspect']:>6,} ({_pct(stats['suspect_rate'])})  "
#                             f"fail={stats['fail']:>6,} ({_pct(stats['fail_rate'])})  "
#                             f"combined={_pct(rate)}"
#                         )
#                     else:
#                         rate = stats["suspect_rate"]
#                         lines.append(
#                             f"    [{flag}]  {param:<40}  "
#                             f"n={total:>7,}  "
#                             f"suspect={stats['suspect']:>6,} ({_pct(rate)})"
#                         )
#             lines.append("")

#     lines.append(sep)
#     return "\n".join(lines)


def format_report(all_results, timestamp):
    lines = []
    sep   = "─" * 80

    lines += [
        sep,
        f"  CTDBP QARTOD Statistics Report",
        f"  Generated : {timestamp}",
        sep,
        "",
    ]

    for result in all_results:
        refdes = result["refdes"]
        lines.append(f"  {refdes}")
        lines.append(f"  {'─' * len(refdes)}")

        if "error" in result:
            lines.append(f"  ERROR: {result['error']}")
            lines.append("")
            continue

        for test_key, label in [("gross_range", "Gross Range"), ("climatology", "Climatology")]:
            lines.append(f"  {label}")
            for stream, params in result[test_key].items():
                lines.append(f"    Stream: {stream}")
                for param, stats in params.items():
                    total = stats["total"]
                    if test_key == "gross_range":
                        lines.append(
                            f"      {param:<40}  "
                            f"n={total:>7,}  "
                            f"suspect={stats['suspect']:>6,} ({stats['suspect_rate']*100:.4f}%)  "
                            f"fail={stats['fail']:>6,} ({stats['fail_rate']*100:.4f}%)  "
                            f"combined={stats['combined_rate']*100:.4f}%"
                        )
                    else:
                        lines.append(
                            f"      {param:<40}  "
                            f"n={total:>7,}  "
                            f"suspect={stats['suspect']:>6,} ({stats['suspect_rate']*100:.4f}%)"
                        )
            lines.append("")

    lines.append(sep)
    return "\n".join(lines)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("refdes", nargs="?", default=None,
                      help="Single reference designator to test")
    mode.add_argument("--batch", metavar="FILE",
                      help="Batch file with one reference designator per line")
    args = parser.parse_args()

    if args.batch:
        targets = read_batch_file(args.batch)
        print(f"Batch file: {args.batch} ({len(targets)} reference designators)\n")
    elif args.refdes:
        targets = [args.refdes]
    else:
        if not os.path.exists(BATCH_FILE):
            sys.exit(f"ERROR: No refdes given and default batch file not found ({BATCH_FILE}).\n"
                     f"Usage: python ctdbp_statistics.py --batch <file>  OR  "
                     f"python ctdbp_statistics.py <refdes>")
        targets = read_batch_file(BATCH_FILE)
        print(f"Using default batch file: {BATCH_FILE} ({len(targets)} reference designators)\n")

    stat_dir  = make_dirs(RESULTS_ROOT, "statistics")
    timestamp = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    file_ts   = datetime.datetime.utcnow().strftime("%y-%m-%d_%H%M%S")
    total     = len(targets)
    all_results = []

    for n, refdes in enumerate(targets, 1):
        print(f"\n[{n}/{total}] {refdes}")
        try:
            result = run_statistics(refdes)
        except Exception as e:
            print(f"  ERROR: {e}")
            traceback.print_exc()
            result = {"refdes": refdes, "error": str(e)}

        all_results.append(result)

        if "error" not in result:
            json_path = os.path.join(stat_dir, f"{refdes}.statistics.json")
            with open(json_path, "w") as f:
                json.dump(result, f, indent=2)
            print(f"  Saved: {json_path}")

    # Summary report
    report_path = os.path.join(stat_dir, f"report_{file_ts}.txt")
    report_text = format_report(all_results, timestamp)
    with open(report_path, "w") as f:
        f.write(report_text)

    print(f"\n{'─' * 60}")
    print(report_text)
    print(f"Report saved: {report_path}")


if __name__ == "__main__":
    main()
