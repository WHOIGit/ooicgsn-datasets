#!/usr/bin/env python3
"""
dosta_download.py
------------------
Downloads, processes, and combines all available data streams for one or more
CGSN DOSTA reference designators, then saves each result to a NetCDF file.

Run this first to let the data download in the background, then run
dosta_qartod.py to generate QARTOD tables.

DOSTA is more heterogeneous than CTDBP/CTDMO: depending on the mooring, a
DOSTA can be (a) a standalone "solo" sensor with its own datalogger, (b)
hosted on a CTDBP (sharing the CTD's datalogger/instrument streams), or
(c) hosted on a Wire-Following Profiler (WFP). The same sensor class code
(e.g. "03-DOSTAD000") can be any of the three depending on the node, so the
host type can't be inferred from the refdes alone -- it's determined here
from the actual stream names returned for that refdes.

Usage
-----
    python dosta_download.py --batch refdes_list.txt
    python dosta_download.py CE01ISSM-RID16-03-DOSTAD000
    python dosta_download.py --list
    python dosta_download.py --export refdes_list.txt
    python dosta_download.py --batch refdes_list.txt --force
    python dosta_download.py --batch refdes_list.txt --workers 8

Batch file format
------------------
    # Lines starting with # are ignored. Blank lines are ignored.
    GA01SUMO-RII11-02-DOSTAD031
    GA02HYPM-WFP02-03-DOSTAL000

Output
------
    {DOWNLOAD_DIR}/{refdes}.nc

Resampling
----------
    Solo and CTDBP-hosted DOSTA are median-resampled at the as-deployed
    Burst Interval (BI) looked up per-refdes from CGSN_Sampling_Lookup.xlsx
    (falls back to DEFAULT_RESAMPLE_MINUTES with a printed warning if a
    refdes isn't found there). WFP-hosted DOSTA is always combined at full
    resolution, with no resampling -- a naive time-bin resample would mix
    together samples from different depths as the profiler moves through
    the water column.

Performance
-----------
    Two independent things now run concurrently instead of sequentially:
      1. Within one refdes, each delivery method's stream is an independent
         network request -- they're now loaded in parallel instead of one
         after another.
      2. Across a batch, multiple refdes download concurrently (--workers,
         default 4) instead of one at a time.
    The default of 4 workers (≤12 concurrent connections, since DOSTA has
    at most 3 streams per refdes) is a reasonably conservative starting
    point -- raise it if OOINet is keeping up, lower it if you start seeing
    request failures/timeouts.
"""

import argparse
import os
import re
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

import pandas as pd
import numpy as np
import xarray as xr

from ooinet import M2M
from ooi_data_explorations.common import load_kdata
from ooi_data_explorations.combine_data import combine_datasets
from ooi_data_explorations.uncabled.process_dosta import (
    dosta_datalogger, dosta_ctdbp_datalogger, dosta_ctdbp_instrument, dosta_wfp,
)
from sampling_lookup import load_lookup_table, get_sampling_value, SamplingLookupError

# ── Configuration ─────────────────────────────────────────────────────────────
DATASETS_CSV = "../data/DOSTA_datasets.csv"
DOWNLOAD_DIR = os.path.join(os.path.expanduser("~"), "QARTOD", "DOSTA", "downloads")
LOOKUP_PATH  = "../data/CGSN_Sampling_Lookup.xlsx"

# Used only if a refdes can't be resolved against the sampling lookup table.
DEFAULT_RESAMPLE_MINUTES = 180

_lookup_table = None  # lazily loaded once, shared across all refdes in this run


def get_lookup_table():
    global _lookup_table
    if _lookup_table is None:
        _lookup_table = load_lookup_table(LOOKUP_PATH)
    return _lookup_table


def resample_minutes_for(refdes):
    """
    Look up the as-deployed Burst Interval (BI) for refdes and convert it to
    whole minutes for combine_datasets()'s resample_time argument -- BI is
    the spacing between burst starts, i.e. the natural "one burst per bin"
    resample width. Falls back to DEFAULT_RESAMPLE_MINUTES (with a printed
    warning) if the lookup fails for any reason.
    """
    try:
        bi_seconds = get_sampling_value(refdes, "BI", get_lookup_table())
    except SamplingLookupError as e:
        print(f"  WARNING: sampling lookup failed for {refdes} ({e}); "
              f"falling back to {DEFAULT_RESAMPLE_MINUTES}-minute resample.")
        return DEFAULT_RESAMPLE_MINUTES
    minutes = max(1, round(bi_seconds / 60))
    print(f"  Resample interval from lookup table: BI={bi_seconds:g}s -> {minutes} min")
    return minutes


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_reference_designators():
    """Return sorted list of CGSN DOSTA reference designators (cached)."""
    try:
        datasets = pd.read_csv(DATASETS_CSV)
        print(f"Loaded dataset list from {DATASETS_CSV}")
    except FileNotFoundError:
        print("Querying OOINet for DOSTA datasets (will be cached for next time)...")
        datasets = M2M.search_datasets(instrument="DOSTA", English_names=True)

    cgsn_mask = datasets["array"].str.startswith(("CP", "GA", "GI", "GP", "GS"))
    moas_mask  = datasets["array"].str.contains("MOAS")
    datasets   = datasets[cgsn_mask & ~moas_mask].reset_index(drop=True)

    os.makedirs(os.path.dirname(os.path.abspath(DATASETS_CSV)), exist_ok=True)
    datasets.to_csv(DATASETS_CSV, index=False)

    return sorted(datasets["refdes"].unique())


# A reference designator is exactly SITE-NODE-XX-SENSOR (e.g.
# "GS01SUMO-RII11-02-DOSTAD033"). Anything else -- most commonly a full row
# from a *_datasets.csv export pasted in whole instead of just its `refdes`
# column -- gets caught here with a clear message instead of propagating
# three calls deep into a confusing M2M failure.
_REFDES_RE = re.compile(r"^[A-Z0-9]+-[A-Z0-9]+-\d{2}-[A-Z0-9]+$")


def validate_refdes(refdes, context=""):
    if not _REFDES_RE.match(refdes):
        where = f" ({context})" if context else ""
        sys.exit(
            f"ERROR: '{refdes}'{where} doesn't look like a SITE-NODE-XX-SENSOR reference "
            f"designator (e.g. 'GS01SUMO-RII11-02-DOSTAD033').\n"
            f"This usually means the input has something other than a bare refdes on that "
            f"line -- e.g. a full row from DOSTA_datasets.csv pasted in whole instead of just "
            f"its 'refdes' column. Check how this list/argument was generated."
        )


def read_batch_file(path):
    if not os.path.exists(path):
        sys.exit(f"ERROR: Batch file not found: {path}")
    refdes_list = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            validate_refdes(line, context=f"{path}, line {lineno}")
            refdes_list.append(line)
    if not refdes_list:
        sys.exit(f"ERROR: No reference designators found in {path}")
    return refdes_list


def write_batch_file(reference_designators, path):
    with open(path, "w") as f:
        f.write("# DOSTA reference designator batch file\n")
        f.write("# Comment out or delete lines you don't want to download.\n")
        f.write("# Lines starting with # and blank lines are ignored.\n\n")
        for rd in reference_designators:
            f.write(f"{rd}\n")
    print(f"Wrote {len(reference_designators)} reference designators to {path}")


def get_processor(method, stream):
    """
    Return the correct ooi_data_explorations.uncabled.process_dosta function
    for a given method/stream pair.

    Dispatch is on the STREAM name (not the method), since that's what
    actually encodes which hardware is hosting the DOSTA:
      - "...ctdbp..." in the stream  -> hosted on a CTDBP (covers both the
        plain "cdef" CTDBP and the "ctdbp_p" variant used on some GA/GI
        SUMO moorings)
      - "...wfp..." in the stream    -> hosted on a Wire-Following Profiler
      - anything else                -> standalone "solo" DOSTA (dcl- or
        sio-hosted datalogger)
    """
    if "ctdbp" in stream:
        if "instrument_recovered" in stream and "dcl" not in stream:
            return dosta_ctdbp_instrument   # recovered_inst
        return dosta_ctdbp_datalogger       # telemetered / recovered_host
    if "wfp" in stream:
        return dosta_wfp
    return dosta_datalogger


def get_method_slot(method):
    """
    Map an OOI delivery method to the combine_datasets() argument slot it
    belongs in: telemetered, recovered_host (recovered_wfp is treated the
    same way as recovered_host -- it's the second-tier delivery method for
    profiler data, just like recovered_host is for moored data), or
    recovered_inst.
    """
    if "tele" in method:
        return "tele"
    if "host" in method or "wfp" in method:
        return "host"
    if "inst" in method:
        return "inst"
    return None


def _dedup_and_squeeze(ds):
    """Drop 1-dim leftovers and duplicate exact timestamps within a single
    stream. Same as what combine_datasets() used to do per-source before
    merging -- still needed here for the same reason (duplicate raw
    samples would otherwise be double-counted by the per-bin median)."""
    ds = ds.squeeze()
    _, index = np.unique(ds['time'].values, return_index=True)
    return ds.isel(time=index)


def _resample_stream(ds, resample_time):
    """
    Median-resample a single stream's dataset onto resample_time-minute
    bins. This is the burst resampling, happening per-stream right after
    loading -- BEFORE any cross-stream merging -- instead of after merging
    all streams' full-resolution data together. The expensive merge step
    downstream then operates on the much smaller, already-binned data
    instead of the full-resolution raw data from all streams combined.

    Goes through pandas rather than xarray's native .resample().median():
    benchmarked on a 1M-point/8-variable dataset, xarray's median took
    ~20-26s while mean on the identical binning took ~0.1s -- the binning
    itself isn't the bottleneck, xarray's reduction machinery just has no
    streaming/incremental algorithm for median (unlike mean/sum) and falls
    back to a much slower generic path. pandas' resample/groupby median is
    a highly optimized Cython implementation: ~45x faster in the same
    benchmark, with output verified bit-identical (values, NaN positions,
    bin edges, dtype promotion) against the xarray result it replaces.

    Only valid for purely time-indexed (1-D) data, which DOSTA (and CTD-
    family instruments generally) are -- a variable with an extra
    dimension beyond time wouldn't round-trip through to_dataframe()/
    from_dataframe() correctly.
    """
    itime = '{:d}min'.format(resample_time)
    btime = int(resample_time / 2)

    # Scalar/non-time coordinates (e.g. lat/lon) need to be re-promoted to
    # coordinates after the pandas round-trip -- to_dataframe() flattens
    # them into ordinary columns.
    extra_coords = [c for c in ds.coords if c != 'time']

    df = ds.to_dataframe()
    df.index = df.index + pd.Timedelta(minutes=btime)
    resampled = df.resample(itime).median()

    avg = xr.Dataset.from_dataframe(resampled)
    avg = avg.rename({resampled.index.name: 'time'})
    if extra_coords:
        avg = avg.set_coords([c for c in extra_coords if c in avg.variables])

    avg.attrs = ds.attrs
    for v in avg.variables:
        if v == 'time':
            continue
        if avg[v].dtype != ds[v].dtype:
            avg[v] = avg[v].astype(ds[v].dtype)
        avg[v].attrs = ds[v].attrs
    return avg


def _merge_resampled(sources, resample_time):
    """
    Merge already per-stream-resampled datasets (tele/host/inst, in that
    priority order). Highest-priority source wins wherever it has a value
    for a given bin; lower-priority sources fill in only where every
    higher-priority source is missing/NaN there -- combine_first does
    exactly this (an outer-joining coalesce, not a per-sample blend), and
    handles sources with different variable sets on its own (a variable
    missing from one source just doesn't get filled from it, no error and
    no need to pre-harmonize variable sets first).

    Note this is a real semantic difference from resampling AFTER merging
    full-resolution data: a bin can no longer be a median blend of raw
    samples drawn from multiple sources whose sub-bin timestamps don't
    exactly coincide (the common case) -- it comes entirely from one
    source. For tdata/rhdata, expected to report near-identical values
    for the same instrument and time, this should rarely matter. It's
    most likely to matter right at a deployment-transition seam.
    """
    ds = sources[0]
    for nxt in sources[1:]:
        ds = ds.combine_first(nxt)
    ds = ds.sortby('time')  # combine_first's outer join doesn't guarantee order

    gtime = '{:d}Min'.format(resample_time * 3)
    avg = ds.interpolate_na(dim='time', max_gap=gtime)
    avg = avg.where(~np.isnan(avg.deployment), drop=True)

    avg.attrs = ds.attrs
    for v in avg.variables:
        if v == 'time':
            continue
        if avg[v].dtype != ds[v].dtype:
            avg[v] = avg[v].astype(ds[v].dtype)
        avg[v].attrs = ds[v].attrs

    avg['time'].attrs = dict({'long_name': 'Time', 'standard_name': 'time', 'axis': 'T'})
    avg['time'].encoding = dict({
        '_FillValue': None, 'units': 'seconds since 1900-01-01T00:00:00.000Z',
        'calendar': 'standard', 'dtype': 'float64'
    })
    return avg


def _load_one_stream(site, node, sensor, refdes, method, stream, processor, resample_time):
    """Single (method, stream) load+process+resample step -- runs in a
    worker thread. Resampling (when resample_time is set) happens here,
    per-stream, in parallel with the other streams' loads. Returns None
    if no data was available for this method/stream."""
    print(f"  Loading {method} / {stream} (-> {processor.__name__}) ...")
    ds = load_kdata(site, node, sensor, method, stream, tag=f"*{refdes}*.nc")
    if ds is None or ds.dims.get("time", 0) == 0:
        print(f"    WARNING: no data for {method}/{stream}, skipping.")
        return None
    ds = processor(ds)
    ds = _dedup_and_squeeze(ds)
    if resample_time:
        ds = _resample_stream(ds, resample_time)
    return ds


def download_and_combine(refdes):
    """Load all streams (in parallel), apply processing, combine, and return dataset.

    Resampling: WFP-hosted DOSTA is combined at full resolution (no
    resampling) since a naive time-bin resample would mix together samples
    from different depths as the profiler moves through the water column.
    Solo and CTDBP-hosted DOSTA are median-resampled at the as-deployed
    Burst Interval (BI) looked up per-refdes from CGSN_Sampling_Lookup.xlsx
    -- per-stream, before merging (see _resample_stream/_merge_resampled),
    so the merge step works on small, already-binned data instead of the
    full-resolution raw data from every stream combined.
    """
    site, node, sensor = refdes.split("-", 2)

    datastreams = M2M.get_datastreams(refdes)
    keep        = datastreams["stream"].apply(
        lambda x: not any(kw in x for kw in ("metadata", "blank", "power"))
    )
    datastreams = datastreams[keep]

    if datastreams.empty:
        raise ValueError(f"No valid datastreams found for {refdes} - skipping.")

    # Resolve (slot, method, stream, processor) for each delivery method
    # present for this refdes -- at most 3 (tele/host-or-wfp/inst).
    jobs = []
    for _, row in datastreams.drop_duplicates(subset=["method", "stream"]).iterrows():
        method, stream = row["method"], row["stream"]
        slot = get_method_slot(method)
        if slot is None:
            print(f"  Skipping unrecognized method '{method}' for stream {stream}")
            continue
        jobs.append((slot, method, stream, get_processor(method, stream)))

    is_wfp = any(processor is dosta_wfp for _, _, _, processor in jobs)
    resample_time = None if is_wfp else resample_minutes_for(refdes)

    results = {"tele": None, "host": None, "inst": None}
    if jobs:
        with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as pool:
            futures = {
                pool.submit(_load_one_stream, site, node, sensor, refdes, method, stream,
                           processor, resample_time): slot
                for slot, method, stream, processor in jobs
            }
            for future in as_completed(futures):
                slot = futures[future]
                ds = future.result()
                if ds is not None:
                    results[slot] = ds

    sources = [results[slot] for slot in ("tele", "host", "inst") if results[slot] is not None]
    if not sources:
        raise ValueError(f"No data could be loaded for {refdes}.")

    if resample_time:
        print(f"  Merging {len(sources)} already-resampled stream(s) "
              f"({resample_time}-minute bins) ...")
        data = _merge_resampled(sources, resample_time)
    else:
        print("  Combining streams (no resampling -- WFP-hosted, preserving depth profile) ...")
        data = combine_datasets(results["tele"], results["host"], results["inst"], None)

    print(f"  Combined dataset: {data.dims}")
    return data


def save(data, refdes):
    """Save the combined dataset to NetCDF and return the output path."""
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    out_path = os.path.join(DOWNLOAD_DIR, f"{refdes}.nc")
    print(f"  Saving to {out_path} ...")

    # Sanitize attributes so to_netcdf doesn't choke on non-serializable types
    # picked up along the way (mirrors the ctdmo_download.py convention).
    valid_types = (str, int, float, np.ndarray, np.integer, np.floating)
    for var in list(data.data_vars) + list(data.coords):
        for attr, value in list(data[var].attrs.items()):
            if attr == "_FillValue":
                del data[var].attrs[attr]
            elif isinstance(value, bytes):
                data[var].attrs[attr] = value.decode("utf-8", errors="replace")
            elif not isinstance(value, valid_types):
                data[var].attrs[attr] = str(value)
    for attr, value in list(data.attrs.items()):
        if isinstance(value, bytes):
            data.attrs[attr] = value.decode("utf-8", errors="replace")
        elif not isinstance(value, valid_types):
            data.attrs[attr] = str(value)

    data.to_netcdf(out_path)
    return out_path


def process_one(refdes, force=False):
    """Download and save a single refdes. Returns 'done' / 'skipped' / 'failed'."""
    out_path = os.path.join(DOWNLOAD_DIR, f"{refdes}.nc")
    if os.path.exists(out_path) and not force:
        print(f"  Skipping {refdes} — already exists. Use --force to re-download.")
        return "skipped"
    try:
        data = download_and_combine(refdes)
        save(data, refdes)
        return "done"
    except Exception:
        print(f"\n  ERROR processing {refdes}:")
        traceback.print_exc()
        return "failed"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("refdes", nargs="?", default=None,
                      help="Single reference designator to download")
    mode.add_argument("--batch", metavar="FILE",
                      help="Batch file with one reference designator per line")
    mode.add_argument("--list", action="store_true",
                      help="Print all available reference designators and exit")
    mode.add_argument("--export", metavar="FILE",
                      help="Write all available reference designators to a batch file and exit")
    parser.add_argument("--force", action="store_true",
                        help="Re-download even if the output .nc file already exists")
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of refdes to download concurrently in batch mode (default: 4)")
    args = parser.parse_args()

    if args.list or args.export or (args.refdes is None and args.batch is None):
        reference_designators = load_reference_designators()

    if args.list:
        for i, rd in enumerate(reference_designators):
            print(f"[{i:>3}]  {rd}")
        return

    if args.export:
        write_batch_file(reference_designators, args.export)
        return

    if args.batch:
        targets = read_batch_file(args.batch)
        print(f"Batch file: {args.batch} ({len(targets)} reference designators)")
    elif args.refdes:
        validate_refdes(args.refdes, context="command line")
        targets = [args.refdes]
    else:
        for i, rd in enumerate(reference_designators):
            print(f"[{i:>3}]  {rd}")
        idx = int(input("\nEnter index: "))
        targets = [reference_designators[idx]]

    # Process -- concurrently across refdes, capped at --workers at a time.
    # Progress prints in completion order, not submission order, since refdes
    # finish at different times once running concurrently.
    results = {"done": [], "skipped": [], "failed": []}
    total = len(targets)
    print_lock = Lock()
    completed = 0

    def run(refdes):
        nonlocal completed
        status = process_one(refdes, force=args.force)
        with print_lock:
            completed += 1
            print(f"[{completed}/{total}] {refdes} -> {status}")
        return refdes, status

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(run, refdes) for refdes in targets]
        for future in as_completed(futures):
            refdes, status = future.result()
            results[status].append(refdes)

    print(f"\n{'─' * 60}")
    print(f"Complete:  {len(results['done'])} downloaded, "
          f"{len(results['skipped'])} skipped, "
          f"{len(results['failed'])} failed.")
    if results["failed"]:
        print("\nFailed:")
        for rd in results["failed"]:
            print(f"  {rd}")


if __name__ == "__main__":
    main()
