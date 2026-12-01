#!/usr/bin/env python3
"""
ctdmo_statistics.py
-------------------
Tests QARTOD gross range and climatology thresholds against the downloaded
CTDMO data and reports the fraction of points outside the computed ranges.
Statistics are computed per data stream (telemetered, recovered_host,
recovered_inst) using each stream's native variable names.

Usage
-----
    python ctdmo_statistics.py --batch refdes_list.txt
    python ctdmo_statistics.py GA01SUMO-RII11-02-CTDMOQ011

Output
------
    {RESULTS_ROOT}/statistics/{refdes}.statistics.json
    {RESULTS_ROOT}/statistics/report_{timestamp}.txt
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
DOWNLOAD_DIR = os.path.join(os.path.expanduser("~"), "QARTOD", "CTDMO", "downloads")
RESULTS_ROOT = os.path.join(os.path.expanduser("~"), "QARTOD", "CTDMO", "results")
DATE_START   = "2014-01-01T00:00:00"
DATE_END     = "2024-01-01T00:00:00"

_QARTOD_REPO  = os.path.join(os.path.expanduser("~"), "code", "qc-lookup", "qartod", "ctdmo")
GR_CSV        = os.path.join(_QARTOD_REPO, "ctdmo_qartod_gross_range_test_values.csv")
CLM_CSV       = os.path.join(_QARTOD_REPO, "ctdmo_qartod_climatology_test_values.csv")
CLM_TABLE_DIR = os.path.join(_QARTOD_REPO, "climatology_tables")

METHOD_MAP = {
    "tele": ("tele", ctdbp_datalogger),
    "host": ("host", ctdbp_datalogger),
    "inst": ("inst", ctdbp_instrument),
}

# Per-refdes overrides — same as ctdmo_qartod.py
REFDES_OVERRIDES = {
    "GA01SUMO-RII11-02-CTDMOQ011": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "ds['sea_water_practical_salinity'] < 33.9"}],
    "GA01SUMO-RII11-02-CTDMOQ014": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "ds['sea_water_practical_salinity'] < 33.9"}],
    "GA01SUMO-RII11-02-CTDMOQ015": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "ds['sea_water_practical_salinity'] < 33.9"}],
    "GA03FLMA-RIM01-02-CTDMOG045": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "ds['sea_water_practical_salinity'] < 33.9"}],
    "GA03FLMA-RIM01-02-CTDMOG046": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "ds['sea_water_practical_salinity'] < 33.9"}],
    "GA03FLMA-RIM01-02-CTDMOG047": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "ds['sea_water_practical_salinity'] < 34.0"}],
    "GA03FLMA-RIM01-02-CTDMOG048": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "ds['sea_water_practical_salinity'] < 34.0"}],
    "GA03FLMB-RIM01-02-CTDMOG060": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "ds['sea_water_practical_salinity'] < 34.0"}],
    "GA03FLMB-RIM01-02-CTDMOG063": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "ds['sea_water_practical_salinity'] < 34.0"}],
    "GA03FLMB-RIM01-02-CTDMOG064": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "ds['sea_water_practical_salinity'] < 34.0"}],
    "GA03FLMB-RIM01-02-CTDMOG065": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "ds['sea_water_practical_salinity'] < 34.0"}],
    "GA03FLMB-RIM01-02-CTDMOG066": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "ds['sea_water_practical_salinity'] < 34.0"}],
    "GA03FLMB-RIM01-02-CTDMOG067": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "ds['sea_water_practical_salinity'] < 34.0"}],
    "GA03FLMB-RIM01-02-CTDMOG068": [{"type": "where", "cond": "(ds.time < pd.to_datetime('2015-05-01')) | (ds.time > pd.to_datetime('2015-09-01'))"}],
    "GA01SUMO-RII11-02-CTDMOR018": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "ds['sea_water_practical_salinity'] < 34.0"}],
    "GA02HYPM-RIM01-02-CTDMOG039": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "ds['sea_water_practical_salinity'] < 33.7"}],
    "GA03FLMA-RIM01-02-CTDMOG044": [{"type": "nan", "var": "sea_water_practical_salinity", "cond": "ds['sea_water_practical_salinity'] < 33.9"}],
    "GI01SUMO-RII11-02-CTDMOQ011": [
        {"type": "nan", "var": "sea_water_practical_salinity", "cond": "(ds['sea_water_practical_salinity'] < 34.3) | (ds['sea_water_practical_salinity'] > 36)"},
        {"type": "nan", "var": "sea_water_temperature",        "cond": "(ds['sea_water_temperature'] < 0) | (ds['sea_water_temperature'] > 20)"},
    ],
    "GI01SUMO-RII11-02-CTDMOQ012": [
        {"type": "nan", "var": "sea_water_practical_salinity", "cond": "(ds['sea_water_practical_salinity'] < 34.3) | (ds['sea_water_practical_salinity'] > 36)"},
        {"type": "nan", "var": "sea_water_temperature",        "cond": "(ds['sea_water_temperature'] < 0) | (ds['sea_water_temperature'] > 10)"},
    ],
    "GI01SUMO-RII11-02-CTDMOQ013": [
        {"type": "where", "cond": "ds.deployment != 3"},
        {"type": "nan",   "var": "sea_water_practical_salinity", "cond": "(ds['sea_water_practical_salinity'] < 34.5) | (ds['sea_water_practical_salinity'] > 36)"},
        {"type": "nan",   "var": "sea_water_temperature",        "cond": "(ds['sea_water_temperature'] < 0) | (ds['sea_water_temperature'] > 20)"},
    ],
    "GI01SUMO-RII11-02-CTDMOQ014": [{"type": "where", "cond": "ds.deployment != 2"}],
    "GI01SUMO-RII11-02-CTDMOQ016": [{"type": "where", "cond": "ds.deployment != 2"}],
    "GI03FLMA-RI000-00-CTDMOH700": [{"type": "where", "cond": "ds.deployment != 2"}],
    "GP02HYPM-RIM01-02-CTDMOG039": [{"type": "where", "cond": "ds.deployment != 1"}],
    "GP03FLMA-RIM01-02-CTDMOG048": [{"type": "where", "cond": "(ds.time <= pd.to_datetime('2015-05')) | (ds.time >= pd.to_datetime('2015-07'))"}],
    "GP03FLMA-RIM01-02-CTDMOH049": [{"type": "where", "cond": "ds.deployment != 4"}],
    "GP03FLMB-RIM01-02-CTDMOG061": [{"type": "where", "cond": "(ds.time <= pd.to_datetime('2016-08')) | (ds.time >= pd.to_datetime('2016-12'))"}],
    "GS01SUMO-RII11-02-CTDMOQ012": [{"type": "where", "cond": "ds.time <= pd.to_datetime('2018-11')"}],
    "GS01SUMO-RII11-02-CTDMOQ013": [{"type": "where", "cond": "ds.time <= pd.to_datetime('2018-11')"}],
    "GS01SUMO-RII11-02-CTDMOQ014": [{"type": "where", "cond": "(ds.practical_salinity <= 42) & (ds.practical_salinity >= 32)"}],
    "GS01SUMO-RII11-02-CTDMOQ015": [{"type": "where", "cond": "(ds.ctdmo_seawater_pressure <= 300) & (ds.ctdmo_seawater_pressure >= 200)"}],
    "GS01SUMO-RII11-02-CTDMOR020": [
        {"type": "where", "cond": "ds.ctdmo_seawater_pressure >= 1350"},
        {"type": "where", "cond": "ds.practical_salinity <= 42"},
        {"type": "where", "cond": "(ds.time <= pd.to_datetime('2015-07')) | (ds.time >= pd.to_datetime('2015-11'))"},
    ],
    "GS03FLMB-RIM01-02-CTDMOG060": [{"type": "where", "cond": "(ds.practical_salinity <= 34.5) & (ds.practical_salinity >= 33.9)"}],
    "GS03FLMB-RIM01-02-CTDMOG066": [
        {"type": "where", "cond": "ds.practical_salinity >= 34.1"},
        {"type": "where", "cond": "(ds.time <= pd.to_datetime('2015-08')) | (ds.time >= pd.to_datetime('2016-01'))"},
    ],
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def read_batch_file(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]


def make_dirs(*parts):
    path = os.path.abspath(os.path.join(*parts))
    os.makedirs(path, exist_ok=True)
    return path


def apply_overrides(ds, refdes):
    """Apply per-refdes data cleaning filters. Uses 'ds' as the eval variable."""
    if refdes not in REFDES_OVERRIDES:
        return ds
    for op in REFDES_OVERRIDES[refdes]:
        if op["type"] == "where":
            ds = ds.where(eval(op["cond"]), drop=True)
        elif op["type"] == "nan":
            mask, = np.where(eval(op["cond"]))
            ds[op["var"]][mask] = np.nan
    return ds


def load_streams(refdes):
    """
    Load and process each available data stream individually.

    Returns
    -------
    dict  keyed by stream name → processed xr.Dataset
    """
    site, node, sensor = refdes.split("-", 2)

    datastreams = M2M.get_datastreams(refdes)
    keep        = datastreams["stream"].apply(
        lambda x: not any(kw in x for kw in ("metadata", "blank", "power", "offset"))
    )
    datastreams = datastreams[keep]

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
                ds = load_kdata(site, node, sensor, method, stream, tag=f"*{refdes}*.nc")
                ds = processor(ds)
            except Exception as e:
                print(f"    WARNING: could not load {method}/{stream}: {e}")
                break

            if ds is None or ds.dims.get("time", 0) == 0:
                print(f"    WARNING: no data for {stream}, skipping.")
                break

            if not annotations.empty:
                ds = add_annotation_qc_flags(ds, annotations)
                ds = ds.where(ds.rollup_annotations_qc_results != 4)

            _, unique_idx = np.unique(ds["time"], return_index=True)
            ds = ds.isel(time=unique_idx).sel(time=slice(DATE_START, DATE_END))
            ds = apply_overrides(ds, refdes)

            stream_datasets[stream] = ds
            break

    return stream_datasets


def resolve_var(ds, inp):
    """Return the dataset variable name matching inp, checking alternate_parameter_name."""
    if inp in ds.variables:
        return inp
    return next(
        (v for v in ds.variables
         if ds[v].attrs.get("alternate_parameter_name") == inp),
        None
    )


def resolve_pressure_var(ds):
    """Return the first available pressure variable name."""
    return next(
        (v for v in ["sea_water_pressure", "ctdmo_seawater_pressure", "pressure"]
         if v in ds.variables),
        None
    )


def run_gross_range(stream_datasets, refdes):
    """
    Apply gross range lookup table to each stream dataset.

    Returns
    -------
    dict  keyed by stream -> parameter -> {total, suspect, fail,
                                            suspect_rate, fail_rate, combined_rate}
    """
    gr_table = pd.read_csv(GR_CSV)
    site, node, sensor = refdes.split("-", 2)
    rows = gr_table[
        (gr_table["subsite"] == site)   &
        (gr_table["node"]    == node)   &
        (gr_table["sensor"]  == sensor)
    ]
    if rows.empty:
        raise ValueError(f"No gross range entries in {GR_CSV} for {refdes}")

    statistics = {}
    for _, row in rows.iterrows():
        stream = row["stream"]
        ds     = stream_datasets.get(stream)
        if ds is None:
            continue

        params       = ast.literal_eval(row["parameters"])
        inp          = params["inp"]
        qcConfig     = ast.literal_eval(row["qcConfig"])
        fail_span    = qcConfig["qartod"]["gross_range_test"]["fail_span"]
        suspect_span = qcConfig["qartod"]["gross_range_test"]["suspect_span"]

        var = resolve_var(ds, inp)
        if var is None:
            print(f"    WARNING: {inp} not found in {stream}, skipping.")
            continue

        values  = ds[var].values
        total   = int((~np.isnan(values)).sum())
        if total == 0:
            continue

        results  = gross_range_test(
            inp=np.where(np.isnan(values), 999999, values),
            fail_span=fail_span, suspect_span=suspect_span)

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
            "suspect_span":  suspect_span,
            "fail_span":     fail_span,
        }
    return statistics


def run_climatology(stream_datasets, refdes):
    """
    Apply climatology lookup table to each stream dataset using a direct
    monthly range check (no ioos_qc dependency).

    Returns
    -------
    dict  keyed by stream -> parameter -> {total, suspect, suspect_rate}
    """
    clm_table = pd.read_csv(CLM_CSV)
    site, node, sensor = refdes.split("-", 2)
    rows = clm_table[
        (clm_table["subsite"] == site)   &
        (clm_table["node"]    == node)   &
        (clm_table["sensor"]  == sensor)
    ]
    if rows.empty:
        raise ValueError(f"No climatology entries in {CLM_CSV} for {refdes}")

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

        var = resolve_var(ds, inp)
        if var is None:
            print(f"    WARNING: {inp} not found in {stream}, skipping.")
            continue

        pressure_var = resolve_pressure_var(ds)
        if pressure_var is None:
            print(f"    WARNING: no pressure variable in {stream}, skipping.")
            continue

        with open(tbl_path) as f:
            tbl_str = f.read()

        clm = pd.read_csv(io.StringIO(tbl_str), index_col=0)
        clm = clm.applymap(ast.literal_eval) if hasattr(clm, "applymap") else clm.map(ast.literal_eval)

        # pressure_bins: list of tuples (pmin, pmax)
        pressure_bins = [tuple(ast.literal_eval(idx)) for idx in clm.index]
        # month_cols: {month_int: original_col_string}
        month_cols    = {ast.literal_eval(col)[0]: col for col in clm.columns}

        values   = ds[var].values
        pressure = ds[pressure_var].values
        months   = pd.DatetimeIndex(ds["time"].values).month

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

            # Find matching pressure bin
            pbin_col = None
            for (pmin, pmax) in pressure_bins:
                if pmin == 0 and pmax == 0:
                    pbin_col = clm.index[pressure_bins.index((pmin, pmax))]
                    break
                if not np.isnan(p) and pmin <= p <= pmax:
                    pbin_col = clm.index[pressure_bins.index((pmin, pmax))]
                    break

            if pbin_col is None or month not in month_cols:
                continue

            vmin, vmax = clm.loc[pbin_col, month_cols[month]]
            if v < vmin or v > vmax:
                suspect += 1

        rate = suspect / total if total > 0 else 0.0
        statistics.setdefault(stream, {})[inp] = {
            "total":        total,
            "suspect":      suspect,
            "suspect_rate": round(rate, 6),
        }
    return statistics


# ── Per-refdes entry point ────────────────────────────────────────────────────

def run_statistics(refdes):
    print(f"  Loading streams...")
    stream_datasets = load_streams(refdes)

    if not stream_datasets:
        raise RuntimeError(f"No stream data could be loaded for {refdes}")
    print(f"  Loaded: {list(stream_datasets.keys())}")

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

def format_report(all_results, timestamp):
    lines = []
    sep   = "─" * 80

    lines += [sep, "  CTDMO QARTOD Statistics Report", f"  Generated : {timestamp}", sep, ""]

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
                            f"      {param:<40}  n={total:>7,}  "
                            f"suspect={stats['suspect']:>6,} ({stats['suspect_rate']*100:.4f}%)  "
                            f"fail={stats['fail']:>6,} ({stats['fail_rate']*100:.4f}%)  "
                            f"combined={stats['combined_rate']*100:.4f}%"
                        )
                    else:
                        lines.append(
                            f"      {param:<40}  n={total:>7,}  "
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
    mode.add_argument("refdes", nargs="?", default=None)
    mode.add_argument("--batch", metavar="FILE")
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

    report_path = os.path.join(stat_dir, f"report_{file_ts}.txt")
    report_text = format_report(all_results, timestamp)
    with open(report_path, "w") as f:
        f.write(report_text)

    print(f"\n{'─' * 60}")
    print(report_text)
    print(f"Report saved: {report_path}")


if __name__ == "__main__":
    main()
