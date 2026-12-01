#!/usr/bin/env python3
"""
dosta_qartod.py
----------------
Batch-processes QARTOD gross range and climatology tables for CGSN DOSTA
instruments. For each reference designator, loads the downloaded NetCDF,
applies annotation QC, computes thresholds, upserts the master lookup CSVs,
and saves figures locally.

Run dosta_download.py first to download the data.
Run dosta_statistics.py afterwards to validate the computed thresholds.

Differences from the ctdbp_qartod.py / ctdmo_qartod.py pattern
----------------------------------------------------------------
- DOSTA has three test parameters (oxygen_concentration_corrected,
  oxygen_concentration, svu_oxygen_concentration), all sharing the same
  [0, 500] sensor range, and -- unlike CTDBP -- ALL three get both gross
  range and climatology (there's no conductivity/pressure-style split).
- There's no pressure gross-range test for DOSTA itself, so there's no
  deployment-depth pressure-span override step here.
- Which streams apply to a given refdes can't be predicted from the refdes
  string alone (the same sensor code can be solo, CTDBP-hosted, or
  WFP-hosted depending on the mooring), and even within CTDBP-hosted DOSTA
  the underlying OOINet variable name varies by hardware revision (analog
  vs. LN optode interface; ctd_tc_oxygen vs dosta_tc_oxygen). `get_streams()`
  discovers the real stream names via M2M, and `get_stream_native_map()`
  resolves the actual particleKey per (stream, parameter) from M2M metadata
  rather than guessing a single hard-coded name.
- Climatology is computed without depth-binning (zinp="None") even for
  WFP-hosted DOSTA, matching the simplified, non-depth-binned convention
  used for CTDBP/CTDMO. If you need real depth-binned climatology for the
  profiler-mounted DOSTAs, that would need to be added separately.
- Blowdown events aren't detected from DOSTA's own data (it doesn't carry
  the pressure-spike signature) -- they're detected once on the co-located
  CTDMO (by ctdmo_qartod.py) and the same time windows are masked here via
  find_colocated_ctdmo()/find_blowdowns()/add_blowdowns(). Disable with
  --skip-blowdown if BLOWDOWN_DIR isn't populated yet in your environment.

Usage
-----
    # Process all refdes in the batch file:
    python dosta_qartod.py --batch refdes_list.txt

    # Process a single refdes:
    python dosta_qartod.py CE01ISSM-RID16-03-DOSTAD000

    # Re-process even if results already exist:
    python dosta_qartod.py --batch refdes_list.txt --force

Output
------
    {RESULTS_ROOT}/gross_range/figures/{refdes}.{parameter}.png
    {RESULTS_ROOT}/climatology/figures/{refdes}.{parameter}.png
    {CLM_TABLE_DIR}/{refdes}-oxygen_concentration_corrected.csv
    {CLM_TABLE_DIR}/{refdes}-oxygen_concentration.csv
    {CLM_TABLE_DIR}/{refdes}-svu_oxygen_concentration.csv
    {GR_CSV}   (upserted in place)
    {CLM_CSV}  (upserted in place)
"""

from __future__ import annotations

import argparse
import ast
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
DOWNLOAD_DIR = os.path.join(os.path.expanduser("~"), "QARTOD", "DOSTA", "downloads")
RESULTS_ROOT = os.path.join(os.path.expanduser("~"), "QARTOD", "DOSTA", "results")
DATE_START   = "2014-01-01T00:00:00"
DATE_END     = "2024-01-01T00:00:00"

_QARTOD_REPO  = os.path.join(os.path.expanduser("~"), "code", "qc-lookup", "qartod", "dosta")
GR_CSV        = os.path.join(_QARTOD_REPO, "dosta_qartod_gross_range_test_values.csv")
CLM_CSV       = os.path.join(_QARTOD_REPO, "dosta_qartod_climatology_test_values.csv")
CLM_TABLE_DIR = os.path.join(_QARTOD_REPO, "climatology_tables")

# Directory containing the pre-computed {ctdmo_refdes}.blowdowns.csv files
# written by ctdmo_qartod.py. ADJUST THIS to wherever that actually lands --
# guessed here as the CTDMO results tree, mirroring DOSTA's own RESULTS_ROOT
# convention, since I haven't seen ctdmo_qartod.py's blowdown-writing step.
BLOWDOWN_DIR = os.path.join(os.path.expanduser("~"), "QARTOD", "CTDMO", "results", "blowdowns")

# CF-ish names used in the combined dataset — passed to process_gross_range /
# process_climatology and used for figure generation. All three share the
# same vendor-spec sensor range.
TEST_PARAMETERS = [
    "oxygen_concentration_corrected",
    "oxygen_concentration",
    "svu_oxygen_concentration",
]
SENSOR_RANGES = [[0, 500], [0, 500], [0, 500]]

GR_KEY_COLS  = ["subsite", "node", "sensor", "stream", "parameters"]
CLM_KEY_COLS = ["subsite", "node", "sensor", "stream", "parameters"]

# Per-refdes data cleaning overrides. Empty for now -- add entries here the
# same way ctdbp_qartod.py / ctdmo_qartod.py do, e.g.:
#   "GA01SUMO-RII11-02-DOSTAD031": {"cond": 'data["oxygen_concentration_corrected"] > 0'},
REFDES_OVERRIDES = {}


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_dirs(*parts):
    path = os.path.abspath(os.path.join(*parts))
    os.makedirs(path, exist_ok=True)
    return path


def read_batch_file(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]


def get_streams(refdes):
    """
    Return the sorted, de-duplicated list of relevant stream names for this
    refdes via a lightweight M2M metadata call (no data download). DOSTA's
    host type (solo / CTDBP / WFP) can't be predicted from the refdes alone,
    so this is determined live rather than from a static table.
    """
    datastreams = M2M.get_datastreams(refdes)
    keep = datastreams["stream"].apply(
        lambda x: not any(kw in x for kw in ("metadata", "blank", "power"))
    )
    return sorted(datastreams[keep]["stream"].unique())


# Candidate OOINet (stream-native) particleKey names that rename to each CF
# parameter, per process_dosta.py's rename dictionaries. Several of these are
# mutually-exclusive hardware variants (e.g. analog vs. LN optode interface
# for CTDBP-hosted DOSTA, or ctd_tc_oxygen vs dosta_tc_oxygen on the
# recovered_inst stream) -- which one actually exists for a given refdes
# can't be guessed reliably from the stream name alone, so it's resolved
# against the real M2M metadata in get_stream_native_map() below.
CANDIDATE_RAW_NAMES = {
    "oxygen_concentration_corrected": ["dissolved_oxygen"],
    "oxygen_concentration": [
        "estimated_oxygen_concentration",                     # solo dcl/sio, or WFP
        "dosta_analog_tc_oxygen", "dosta_ln_optode_oxygen",    # CTDBP-hosted, telemetered/recovered_host
        "ctd_tc_oxygen", "dosta_tc_oxygen",                    # CTDBP-hosted, recovered_inst
    ],
    "svu_oxygen_concentration": ["dosta_abcdjm_cspp_tc_oxygen"],
}


def get_stream_native_map(refdes):
    """
    Query M2M metadata once for this refdes and build a
    {(stream, cf_param): raw_particle_key} map using whichever candidate
    raw name actually exists for each stream, rather than guessing. Mirrors
    the metadata-driven approach in the original DOSTA notebook (filtering
    metadata by particleKey to find the stream(s) it belongs to).
    """
    metadata = M2M.get_metadata(refdes)
    mapping = {}
    for cf_param, candidates in CANDIDATE_RAW_NAMES.items():
        sub = metadata[metadata["particleKey"].isin(candidates)]
        for _, row in sub.iterrows():
            mapping[(row["stream"], cf_param)] = row["particleKey"]
    return mapping


def get_pressure_for_zinp(ds):
    """
    Return a pressure-like DataArray to use as the zinp argument for
    climatology_test. DOSTA's co-located pressure variable is named
    "sea_water_pressure" on solo/CTDBP-hosted streams but "seawater_pressure"
    (no underscore) on WFP-hosted streams; some solo streams may have
    neither. Since climatology here is computed without depth-binning
    (zspan always covers [0, 5000]), any value works as a placeholder when
    no real pressure variable is available.
    """
    for cand in ("sea_water_pressure", "seawater_pressure"):
        if cand in ds.variables:
            return ds[cand]
    return xr.DataArray(np.zeros(ds.dims["time"]), dims=["time"], coords={"time": ds["time"]})


# ── Blowdown helpers ──────────────────────────────────────────────────────────
# DOSTA itself doesn't carry the pressure-spike signature a blowdown event
# leaves behind, but a blowdown affects every instrument on the same wire --
# so blowdown windows are detected once, on the co-located CTDMO (by
# ctdmo_qartod.py), and reused here to flag/mask the same time windows in
# the DOSTA record.

_depth_cache: dict = {}  # refdes -> nominal depth (m), cached across a batch run


def _lookup_depth(refdes):
    """
    Single-refdes nominal depth, via the midpoint of OOI vocab's mindepth/
    maxdepth (falling back to whichever of the two is available if only one
    is). Returns None -- never raises -- if vocab can't be retrieved or
    carries no depth info, so one bad lookup can't take down a whole match.
    Cached per refdes since the same CTDMO is looked up repeatedly across a
    batch of DOSTA refdes at the same site.
    """
    if refdes in _depth_cache:
        return _depth_cache[refdes]

    depth = None
    try:
        vocab = M2M.get_vocab(refdes)
        if vocab is not None:
            vals = [float(v) for v in (vocab.get("mindepth"), vocab.get("maxdepth")) if v is not None]
            if vals:
                depth = sum(vals) / len(vals)
    except Exception as e:
        print(f"  [blowdowns] Couldn't get vocab/depth for {refdes}: {e}")

    _depth_cache[refdes] = depth
    return depth


def _get_depth(refdes):
    """
    Return the nominal deployment depth (m) for one refdes, or a list of
    (refdes, depth) tuples for a list of refdes.

    List form: entries with no usable depth are omitted (with a printed
    warning) rather than breaking the whole batch.
    Single-refdes form: raises ValueError if depth can't be determined,
    since callers need an explicit signal to fall back on.
    """
    if isinstance(refdes, (list, tuple, set, pd.Index)):
        depths = []
        for rd in refdes:
            d = _lookup_depth(rd)
            if d is None:
                print(f"  [blowdowns] No depth available for {rd}; skipping.")
                continue
            depths.append((rd, d))
        return depths

    depth = _lookup_depth(refdes)
    if depth is None:
        raise ValueError(f"No depth available for {refdes} via M2M.get_vocab.")
    return depth


def find_colocated_ctdmo(refdes: str) -> str | None:
    """
    Return the reference designator of the CTDMO at the same site as
    ``refdes`` whose nominal depth is closest to ``refdes``'s own depth, or
    ``None`` if no CTDMO is found at the site.

    The search is intentionally site-wide rather than node-scoped: on
    profiler moorings the CTDMO sits on the surface mooring riser (e.g.
    ``RIS27``) while the CTDPF is on the profiler node, so the two
    instruments are never on the same node. Some moorings carry several
    CTDMOs at different riser depths (e.g. GA01SUMO), so when there's more
    than one candidate, the closest by depth wins rather than just the
    first one M2M happens to return.
    """
    site = refdes.split("-", 1)[0]
    datasets = M2M.search_datasets(site, instrument="CTDMO")
    if datasets is None or datasets.empty:
        return None

    candidates = list(datasets["refdes"].unique())
    if len(candidates) == 1:
        return candidates[0]

    try:
        target_depth = _get_depth(refdes)
    except ValueError as e:
        print(f"  [blowdowns] {e}; using the first of {len(candidates)} "
              f"co-located CTDMOs without depth matching.")
        return candidates[0]

    candidate_depths = _get_depth(candidates)
    if not candidate_depths:
        print(f"  [blowdowns] No depth available for any of {len(candidates)} "
              f"co-located CTDMOs at {site}; using the first one without depth matching.")
        return candidates[0]

    best_refdes, best_depth = min(candidate_depths, key=lambda rd_d: abs(rd_d[1] - target_depth))
    print(f"  [blowdowns] {len(candidates)} CTDMOs at {site}; picked {best_refdes} "
          f"(depth {best_depth:.0f} m) closest to {refdes} (depth {target_depth:.0f} m).")
    return best_refdes


def find_blowdowns(refdes: str, blowdown_dir: str) -> pd.DataFrame | None:
    """
    Load the pre-computed blowdown event table for the CTDMO co-located
    with ``refdes``.

    Timestamps in the CSV are assumed to be UTC-naive ISO strings (as written
    by ``ctdmo_qartod.py``) and are localised to UTC on load.

    Parameters
    ----------
    refdes       : str  Target instrument reference designator.
    blowdown_dir : str  Directory containing ``{ctdmo_refdes}.blowdowns.csv``.

    Returns
    -------
    DataFrame with columns including ``start``, ``end``, ``deployment``,
    or ``None`` if no co-located CTDMO or blowdown file is found.
    """
    ctdmo_refdes = find_colocated_ctdmo(refdes)
    if ctdmo_refdes is None:
        print(f"  [blowdowns] No co-located CTDMO found for {refdes}.")
        return None

    path = os.path.join(blowdown_dir, f"{ctdmo_refdes}.blowdowns.csv")
    if not os.path.exists(path):
        print(f"  [blowdowns] No blowdown file for {ctdmo_refdes}: {path}")
        return None

    blowdowns = pd.read_csv(path, parse_dates=["start", "end"])
    for col in ("start", "end"):
        if blowdowns[col].dt.tz is None:
            blowdowns[col] = blowdowns[col].dt.tz_localize("UTC")
    return blowdowns


def add_blowdowns(data: xr.Dataset, refdes: str, blowdown_dir: str) -> np.ndarray:
    """
    Build a boolean flag array marking samples that fall within a mooring
    blowdown event detected by the co-located CTDMO.

    Uses vectorised nanosecond integer comparison rather than iterating over
    samples. Events are matched per deployment so that blowdown windows from
    one deployment do not contaminate adjacent deployments.

    Parameters
    ----------
    data         : xr.Dataset
        Must contain ``time`` (datetime64) and ``deployment`` (int) coordinates.
    refdes       : str
        Reference designator of the target instrument.
    blowdown_dir : str
        Directory containing pre-computed ``{ctdmo_refdes}.blowdowns.csv`` files.

    Returns
    -------
    np.ndarray of dtype int8, shape (n_times,).
    ``1`` where the sample falls inside a blowdown window, ``0`` otherwise.
    """
    flags = np.zeros(data["time"].shape, dtype=np.int8)

    blowdowns = find_blowdowns(refdes, blowdown_dir)
    if blowdowns is None or blowdowns.empty:
        return flags

    times = pd.DatetimeIndex(data["time"].values)
    if times.tz is None:
        times = times.tz_localize("UTC")
    t_ns        = times.view("int64")
    deployments = data["deployment"].values

    for _, row in blowdowns.iterrows():
        mask = (
            (t_ns >= row["start"].value)
            & (t_ns <= row["end"].value)
            & (deployments == row["deployment"])
        )
        flags[mask] = 1

    return flags


def get_source_string(refdes):
    base = ("Sensor min/max based on the vendor sensor specifications. "
            "The user min/max is the historical mean of all data collected")
    if refdes.startswith(("CP01", "CP02", "CP03")):
        return base + " +/- 3 standard deviations."
    return base + f" up to {DATE_END[:10]} +/- 3 standard deviations."


def round_gr_qcconfig(qcconfig, n=4):
    qc = qcconfig.copy()
    gr = qc["qartod"]["gross_range_test"]
    gr["suspect_span"] = [round(v, n) for v in gr["suspect_span"]]
    gr["fail_span"]    = [round(v, n) for v in gr["fail_span"]]
    return qc


def round_clm_table(csv_str, n=4):
    df = pd.read_csv(io.StringIO(csv_str), index_col=0)
    _applymap = df.applymap if hasattr(df, "applymap") else df.map
    df = _applymap(lambda v: "[" + ", ".join(f"{x:.{n}f}" for x in ast.literal_eval(v)) + "]"
                   if isinstance(v, str) else str(v))
    return df.to_csv()


def upsert_csv(csv_path, new_rows_df, key_cols):
    """Overwrite matched rows in place; append unmatched rows at the end."""
    def make_key(df):
        return df[key_cols].astype(str).agg("|".join, axis=1)

    new_rows_reset = new_rows_df.reset_index(drop=True)
    new_keys       = make_key(new_rows_reset)

    if os.path.exists(csv_path):
        existing      = pd.read_csv(csv_path)
        existing_keys = make_key(existing).reset_index(drop=True)
        updated       = existing.copy()
        n_replaced = n_appended = 0
        for i, nkey in enumerate(new_keys):
            match_idx = existing_keys[existing_keys == nkey].index
            if len(match_idx):
                updated.iloc[match_idx[0]] = new_rows_reset.iloc[i]
                n_replaced += 1
            else:
                updated    = pd.concat([updated, new_rows_reset.iloc[[i]]], ignore_index=True)
                n_appended += 1
        print(f"  {os.path.basename(csv_path)}: updated {n_replaced} row(s) in place, "
              f"appended {n_appended} new row(s).")
    else:
        updated = new_rows_df.copy()
        print(f"  {os.path.basename(csv_path)}: created new file with {len(new_rows_df)} row(s).")

    updated.to_csv(csv_path, index=False)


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

    clm_results = climatology_test(c, inp=data[var], tinp=data["time"], zinp=get_pressure_for_zinp(data))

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

def process_refdes(refdes, force=False, expanded=False, skip_blowdown=False):
    """Run the full QARTOD pipeline for one reference designator."""
    site, node, sensor = refdes.split("-", 2)
    streams = get_streams(refdes)
    if not streams:
        raise ValueError(f"No streams found for {refdes} via M2M.get_datastreams.")
    print(f"  Streams: {streams}")

    # Resolve which stream-native particleKey actually corresponds to each
    # CF parameter, per stream, from real M2M metadata (not a guess).
    native_map = get_stream_native_map(refdes)

    # Skip check — based on figures already existing for this refdes
    gr_fig_dir  = make_dirs(RESULTS_ROOT, "gross_range", "figures")
    clm_fig_dir = make_dirs(RESULTS_ROOT, "climatology", "figures")
    already_done = (
        any(f.startswith(refdes) for f in os.listdir(gr_fig_dir)) and
        any(f.startswith(refdes) for f in os.listdir(clm_fig_dir))
    )
    if already_done and not force:
        print(f"  Skipping {refdes} — figures already exist. Use --force to reprocess.")
        return "skipped"

    # ── Load ──────────────────────────────────────────────────────────────────
    nc_path = os.path.join(DOWNLOAD_DIR, f"{refdes}.nc")
    if not os.path.exists(nc_path):
        raise FileNotFoundError(f"No downloaded data at {nc_path}. Run dosta_download.py first.")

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

    # ── Blowdown filtering (via co-located CTDMO) ─────────────────────────────
    if skip_blowdown:
        print("  Skipping blowdown filtering (--skip-blowdown).")
    else:
        blowdown_flag = add_blowdowns(data, refdes, BLOWDOWN_DIR)
        n_blowdown = int(blowdown_flag.sum())
        if n_blowdown:
            print(f"  Flagging {n_blowdown} sample(s) inside CTDMO-detected blowdown event(s).")
        data["blowdown_flag"] = (("time",), blowdown_flag)
        data = data.where(data["blowdown_flag"] != 1)

    if refdes in REFDES_OVERRIDES:
        cond_str = REFDES_OVERRIDES[refdes]["cond"]
        print(f"  Applying override: {cond_str}")
        data = data.where(eval(cond_str), drop=True)

    print(f"  Dataset: {data.dims}")

    # process_gross_range/process_climatology raise (rather than return
    # empty) if given a parameter list with nothing in the dataset, so
    # filter down to what's actually present before calling them.
    present_params = [p for p in TEST_PARAMETERS if p in data.variables]
    present_ranges = [SENSOR_RANGES[TEST_PARAMETERS.index(p)] for p in present_params]
    if not present_params:
        raise ValueError(f"None of {TEST_PARAMETERS} found in dataset for {refdes}.")
    print(f"  Parameters present: {present_params}")

    # ── Gross range ───────────────────────────────────────────────────────────
    gr_lookup = process_gross_range(data, present_params, present_ranges,
                                    site=site, node=node, sensor=sensor,
                                    expanded=expanded)

    if gr_lookup.empty:
        gr_rows = pd.DataFrame()
    else:
        gr_lookup["qcConfig"] = gr_lookup["qcConfig"].apply(round_gr_qcconfig)

        # Generate figures now, while inp names still match the dataset CF names
        for index in gr_lookup.index:
            parameter = gr_lookup.loc[index, "parameters"]["inp"]
            qcCfg     = gr_lookup.loc[index, "qcConfig"]["qartod"]["gross_range_test"]
            fig, ax   = plot_gross_range(data, parameter, qcCfg["suspect_span"], qcCfg["fail_span"])
            ax.set_title(f"{refdes} — {parameter}")
            save_figure(fig, os.path.join(gr_fig_dir, f"{refdes}.{parameter}.png"))

        # Build lookup rows explicitly with stream-native variable names, one
        # set of rows per actual (stream, parameter) pair confirmed present
        # in this refdes's M2M metadata -- not every stream necessarily
        # carries every parameter (e.g. svu_oxygen_concentration is CSPP-only
        # and essentially never appears for CGSN refdes).
        gr_template = gr_lookup.set_index(gr_lookup["parameters"].apply(lambda p: p["inp"]))
        gr_rows_list = []
        for stream in streams:
            for cf_name in TEST_PARAMETERS:
                if cf_name not in gr_template.index:
                    continue
                native_name = native_map.get((stream, cf_name))
                if native_name is None:
                    continue
                row              = gr_template.loc[cf_name].copy()
                row["parameters"] = {"inp": native_name}
                row["stream"]    = stream
                gr_rows_list.append(row)
        gr_lookup = pd.DataFrame(gr_rows_list).reset_index(drop=True)
        gr_lookup["source"] = get_source_string(refdes)

        gr_rows = gr_lookup[
            ["subsite", "node", "sensor", "stream", "parameters", "qcConfig", "source", "notes"]
        ].copy()
        for col in ("parameters", "qcConfig"):
            gr_rows[col] = gr_rows[col].astype(str)

    # ── Climatology ───────────────────────────────────────────────────────────
    clm_lookup, clm_table = process_climatology(
        data, present_params, present_ranges,
        site=site, node=node, sensor=sensor)

    if clm_lookup.empty:
        clm_rows = pd.DataFrame()
    else:
        clm_table = [round_clm_table(t) for t in clm_table]

        # Generate figures now, while inp names still match the dataset CF names
        for index in clm_lookup.index:
            parameter = clm_lookup.loc[index, "parameters"]["inp"]
            fig, ax   = plot_climatology(data, parameter, clm_table[index % len(clm_table)], fail_span=[0, 500])
            ax.set_title(f"{refdes} — {parameter}")
            save_figure(fig, os.path.join(clm_fig_dir, f"{refdes}.{parameter}.png"))

        # Build lookup rows explicitly with stream-native variable names,
        # using the same confirmed (stream, parameter) pairs as gross range.
        clm_template = clm_lookup.set_index(clm_lookup["parameters"].apply(lambda p: p["inp"]))
        clm_rows_list = []
        for stream in streams:
            for cf_name in TEST_PARAMETERS:
                if cf_name not in clm_template.index:
                    continue
                native_name = native_map.get((stream, cf_name))
                if native_name is None:
                    continue
                row               = clm_template.loc[cf_name].copy()
                row["parameters"] = {"inp": native_name, "tinp": "time", "zinp": "None"}
                row["stream"]     = stream
                clm_rows_list.append(row)
        clm_lookup = pd.DataFrame(clm_rows_list).reset_index(drop=True)

        # ── Save the climatology tables (one file per CF parameter, shared by
        #    all streams' lookup rows for that parameter) ────────────────────
        os.makedirs(CLM_TABLE_DIR, exist_ok=True)
        clm_table_rel_paths = {}
        present_clm_params = [p for p in TEST_PARAMETERS if p in clm_template.index]
        for i, long_name in enumerate(present_clm_params):
            tbl_filename = f"{refdes}-{long_name}.csv"
            tbl_path     = os.path.join(CLM_TABLE_DIR, tbl_filename)
            with open(tbl_path, "w") as f:
                f.write(clm_table[i])
            clm_table_rel_paths[long_name] = os.path.join("climatology_tables", tbl_filename)

        def resolve_clm_table_path(stream, params_dict):
            inp = params_dict.get("inp", "")
            for cf_name in present_clm_params:
                if native_map.get((stream, cf_name)) == inp:
                    return clm_table_rel_paths[cf_name]
            return None

        clm_rows = clm_lookup.copy()
        clm_rows["climatologyTable"] = [
            resolve_clm_table_path(s, p) for s, p in zip(clm_rows["stream"], clm_rows["parameters"])
        ]
        clm_rows = clm_rows[
            ["subsite", "node", "sensor", "stream", "parameters", "climatologyTable", "source", "notes"]
        ].copy()
        clm_rows["parameters"] = clm_rows["parameters"].astype(str)

    # ── Upsert lookup CSVs ────────────────────────────────────────────────────
    if not gr_rows.empty:
        upsert_csv(GR_CSV, gr_rows, GR_KEY_COLS)
    if not clm_rows.empty:
        upsert_csv(CLM_CSV, clm_rows, CLM_KEY_COLS)

    data.close()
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
    parser.add_argument("--skip-blowdown", action="store_true",
                        help="Don't mask CTDMO-detected blowdown windows (e.g. if BLOWDOWN_DIR "
                             "isn't set up yet for your environment)")
    args = parser.parse_args()

    if args.batch:
        targets = read_batch_file(args.batch)
        print(f"Batch file: {args.batch} ({len(targets)} reference designators)\n")
    elif args.refdes:
        targets = [args.refdes]
    else:
        if not os.path.exists(BATCH_FILE):
            sys.exit(f"ERROR: No refdes given and default batch file not found ({BATCH_FILE}).\n"
                     f"Usage: python dosta_qartod.py --batch <file>  OR  python dosta_qartod.py <refdes>")
        targets = read_batch_file(BATCH_FILE)
        print(f"Using default batch file: {BATCH_FILE} ({len(targets)} reference designators)\n")

    results = {"done": [], "skipped": [], "failed": []}
    total   = len(targets)

    for n, refdes in enumerate(targets, 1):
        print(f"\n[{n}/{total}] {refdes}")
        try:
            status = process_refdes(refdes, force=args.force, expanded=args.expanded,
                                    skip_blowdown=args.skip_blowdown)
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
