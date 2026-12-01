#!/usr/bin/env python3
"""
ctdmo_download.py
-----------------
Downloads, processes, and combines all available data streams for one or more
CGSN CTDMO reference designators, then saves each result to a NetCDF file.

Run this first to let the data download in the background, then run
ctdmo_qartod.py to generate QARTOD tables.

Usage
-----
    python ctdmo_download.py --batch refdes_list.txt
    python ctdmo_download.py GA01SUMO-RII11-02-CTDMOQ011
    python ctdmo_download.py --list
    python ctdmo_download.py --export refdes_list.txt
    python ctdmo_download.py --batch refdes_list.txt --force

Batch file format
-----------------
    # Lines starting with # are ignored. Blank lines are ignored.
    GA01SUMO-RII11-02-CTDMOQ011
    GA01SUMO-RII11-02-CTDMOQ014

Output
------
    {DOWNLOAD_DIR}/{refdes}.nc
"""

import argparse
import os
import sys
import traceback

import pandas as pd
import numpy as np

from ooinet import M2M
from ooi_data_explorations.common import load_kdata
from ooi_data_explorations.combine_data import combine_datasets
from ooi_data_explorations.uncabled.process_ctdbp import ctdbp_datalogger, ctdbp_instrument

# ── Configuration ─────────────────────────────────────────────────────────────
DATASETS_CSV = "../data/CTDMO_datasets.csv"
DOWNLOAD_DIR = os.path.join(os.path.expanduser("~"), "QARTOD", "CTDMO", "downloads")

METHOD_MAP = {
    "tele": ("tele", ctdbp_datalogger),
    "host": ("host", ctdbp_datalogger),
    "inst": ("inst", ctdbp_instrument),
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_reference_designators():
    """Return sorted list of CGSN CTDMO reference designators (cached)."""
    try:
        datasets = pd.read_csv(DATASETS_CSV)
        print(f"Loaded dataset list from {DATASETS_CSV}")
    except FileNotFoundError:
        print("Querying OOINet for CTDMO datasets (will be cached for next time)...")
        datasets = M2M.search_datasets(instrument="CTDMO", English_names=True)

    cgsn_mask = datasets["array"].str.startswith(("CP", "GA", "GI", "GP", "GS"))
    moas_mask  = datasets["array"].str.contains("MOAS")
    datasets   = datasets[cgsn_mask & ~moas_mask].reset_index(drop=True)

    os.makedirs(os.path.dirname(os.path.abspath(DATASETS_CSV)), exist_ok=True)
    datasets.to_csv(DATASETS_CSV, index=False)

    return sorted(datasets["refdes"].unique())


def read_batch_file(path):
    if not os.path.exists(path):
        sys.exit(f"ERROR: Batch file not found: {path}")
    refdes_list = [l.strip() for l in open(path) if l.strip() and not l.strip().startswith("#")]
    if not refdes_list:
        sys.exit(f"ERROR: No reference designators found in {path}")
    return refdes_list


def write_batch_file(reference_designators, path):
    with open(path, "w") as f:
        f.write("# CTDMO reference designator batch file\n")
        f.write("# Comment out or delete lines you don't want to download.\n")
        f.write("# Lines starting with # and blank lines are ignored.\n\n")
        for rd in reference_designators:
            f.write(f"{rd}\n")
    print(f"Wrote {len(reference_designators)} reference designators to {path}")


def download_and_combine(refdes):
    """Load all streams, apply processing, combine without resampling, return dataset."""
    site, node, sensor = refdes.split("-", 2)

    datastreams = M2M.get_datastreams(refdes)
    keep        = datastreams["stream"].apply(
        lambda x: not any(kw in x for kw in ("metadata", "blank", "power", "offset"))
    )
    datastreams = datastreams[keep]

    if datastreams.empty:
        raise ValueError(f"No valid datastreams found for {refdes} - skipping.")

    tele_data = host_data = inst_data = None

    for method in datastreams["method"].unique():
        stream = datastreams[datastreams["method"] == method]["stream"].iloc[0]
        for key, (tag, processor) in METHOD_MAP.items():
            if key in method:
                print(f"  Loading {method} / {stream} ...")
                ds = load_kdata(site, node, sensor, method, stream, tag=f"*{refdes}*.nc")
                ds = processor(ds)
                if key == "tele":
                    tele_data = ds
                elif key == "host":
                    host_data = ds
                else:
                    inst_data = ds
                break

    # CTDMO: combine with no resampling interval (None)
    print("  Combining streams (no resampling)...")
    data = combine_datasets(tele_data, host_data, inst_data, None)
    print(f"  Combined dataset: {data.dims}")
    return data


def save(data, refdes):
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    out_path = os.path.join(DOWNLOAD_DIR, f"{refdes}.nc")
    print(f"  Saving to {out_path} ...")

    valid_types = (str, int, float, np.ndarray, np.integer, np.floating)

    for var in list(data.data_vars) + list(data.coords):
        for attr, value in list(data[var].attrs.items()):
            if attr == "_FillValue":
                # Let xarray/NetCDF handle _FillValue via encoding, not attrs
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
    out_path = os.path.join(DOWNLOAD_DIR, f"{refdes}.nc")
    if os.path.exists(out_path) and not force:
        print(f"  Skipping — already exists. Use --force to re-download.")
        return "skipped"
    try:
        data = download_and_combine(refdes)
        save(data, refdes)
        return "done"
    except Exception:
        print(f"  ERROR:")
        traceback.print_exc()
        return "failed"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("refdes", nargs="?", default=None)
    mode.add_argument("--batch",  metavar="FILE")
    mode.add_argument("--list",   action="store_true")
    mode.add_argument("--export", metavar="FILE")
    parser.add_argument("--force", action="store_true")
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
        targets = [args.refdes]
    else:
        for i, rd in enumerate(reference_designators):
            print(f"[{i:>3}]  {rd}")
        idx = int(input("\nEnter index: "))
        targets = [reference_designators[idx]]

    results = {"done": [], "skipped": [], "failed": []}
    for n, refdes in enumerate(targets, 1):
        print(f"\n[{n}/{len(targets)}] {refdes}")
        results[process_one(refdes, force=args.force)].append(refdes)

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
