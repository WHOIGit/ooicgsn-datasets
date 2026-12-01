#!/usr/bin/env python3
"""
ooi_blowdown_flag.py
--------------------
Given a target instrument reference designator and a downloaded NetCDF file,
this script:

  1. Queries the OOINet M2M API to find co-located instruments on the same node.
  2. Identifies the co-located CTD (by ref des prefix).
  3. Loads the corresponding {ctd_refdes}.blowdowns.csv from a directory of
     pre-computed blowdown event tables (output of ctdmo_qartod.py).
  4. Applies the CTD blowdown windows to the target instrument's time axis,
     producing a boolean blowdown_flag array.
  5. Reports a summary and optionally saves the flag as a CSV or NetCDF variable.

Usage
-----
    python ooi_blowdown_flag.py <refdes> <netcdf> --blowdown-dir <dir> [options]

    # Basic usage
    python ooi_blowdown_flag.py CE01ISSM-MFD35-04-ADCPTM000 adcp_data.nc \\
        --blowdown-dir /data/blowdowns/

    # Save flag as CSV alongside the NetCDF
    python ooi_blowdown_flag.py CE01ISSM-MFD35-04-ADCPTM000 adcp_data.nc \\
        --blowdown-dir /data/blowdowns/ --save-csv

    # Save flag back into the NetCDF as a new variable
    python ooi_blowdown_flag.py CE01ISSM-MFD35-04-ADCPTM000 adcp_data.nc \\
        --blowdown-dir /data/blowdowns/ --save-nc

Credentials
-----------
    export OOIAPI_USER=OOIAPI-XXXXXXXXXX
    export OOIAPI_TOKEN=XXXXXXXXXX

Dependencies
------------
    pip install requests numpy pandas xarray netCDF4
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import requests
import xarray as xr

# ── OOINet constants ──────────────────────────────────────────────────────────
INV_URL     = "https://ooinet.oceanobservatories.org/api/m2m/12576/sensor/inv"
CTD_PREFIXES = ("CTDBP", "CTDMO", "CTDPF", "CTDGV", "CTDAV")


# ── M2M helpers ───────────────────────────────────────────────────────────────

def make_session(user: str, token: str) -> requests.Session:
    s = requests.Session()
    s.auth = (user, token)
    s.headers.update({"Accept": "application/json"})
    return s


def m2m_get(session: requests.Session, url: str) -> any:
    r = session.get(url, timeout=30)
    r.raise_for_status()
    return r.json()


def parse_refdes(refdes: str) -> tuple[str, str, str]:
    parts = refdes.strip().split("-")
    if len(parts) < 4:
        raise ValueError(f"Cannot parse reference designator: {refdes!r}")
    return parts[0], parts[1], "-".join(parts[2:])


def get_colocated_instruments(session, site: str, node: str) -> list[str]:
    instrs = m2m_get(session, f"{INV_URL}/{site}/{node}")
    return [f"{site}-{node}-{i}" for i in instrs]


def find_ctd(colocated: list[str], exclude: str) -> str | None:
    for rd in colocated:
        if rd == exclude:
            continue
        code = rd.split("-", 2)[-1].upper()
        if any(code.startswith(pfx) for pfx in CTD_PREFIXES):
            return rd
    return None


# ── Blowdown CSV loader ───────────────────────────────────────────────────────

def load_blowdown_events(blowdown_dir: str, ctd_refdes: str) -> pd.DataFrame:
    """
    Load {ctd_refdes}.blowdowns.csv from blowdown_dir.
    Returns a DataFrame with at minimum columns: start, end.
    Timestamps are parsed as UTC-aware datetimes.
    """
    path = os.path.join(blowdown_dir, f"{ctd_refdes}.blowdowns.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No blowdown file found for {ctd_refdes!r}.\n"
            f"  Expected: {path}\n"
            f"  Files in dir: {sorted(f for f in os.listdir(blowdown_dir) if f.endswith('.blowdowns.csv'))}"
        )
    df = pd.read_csv(path, parse_dates=["start", "end", "peak_time"])

    # Ensure UTC-aware — ctdmo_qartod.py writes naive ISO strings; make them UTC
    for col in ["start", "end", "peak_time"]:
        if col in df.columns:
            if df[col].dt.tz is None:
                df[col] = df[col].dt.tz_localize("UTC")
            else:
                df[col] = df[col].dt.tz_convert("UTC")
    return df


# ── Flag application ──────────────────────────────────────────────────────────

def apply_blowdown_flag(times: pd.DatetimeIndex,
                        events: pd.DataFrame) -> np.ndarray:
    """
    Given a target instrument's time axis and a blowdown events table,
    return a boolean array (same length as times) that is True for every
    sample that falls within any blowdown window [start, end].

    Uses a vectorised interval-overlap approach — no Python loop over samples.
    """
    if times.tz is None:
        times = times.tz_localize("UTC")

    flag = np.zeros(len(times), dtype=bool)

    if events.empty:
        return flag

    # Convert times once to int64 (ns) for fast comparison
    t_ns     = times.view("int64")
    start_ns = events["start"].view("int64").values
    end_ns   = events["end"].view("int64").values

    # For each event window, mark all samples in [start, end]
    for s, e in zip(start_ns, end_ns):
        flag |= (t_ns >= s) & (t_ns <= e)

    return flag


# ── Reporting ─────────────────────────────────────────────────────────────────

def print_section(title: str):
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")


def print_event_table(events: pd.DataFrame):
    cols = ["deployment", "start", "end", "duration_hours",
            "nominal_depth_dbar", "peak_pressure_dbar", "max_exceedance_dbar"]
    present = [c for c in cols if c in events.columns]
    print(events[present].to_string(index=True))


def print_flag_summary(flag: np.ndarray, times: pd.DatetimeIndex,
                       events: pd.DataFrame, target_refdes: str,
                       ctd_refdes: str):
    n_total   = len(flag)
    n_flagged = int(flag.sum())
    pct       = 100.0 * n_flagged / n_total if n_total else 0.0

    print(f"\n  Target instrument : {target_refdes}")
    print(f"  CTD source        : {ctd_refdes}")
    print(f"  Time axis range   : {times.min()}  →  {times.max()}")
    print(f"  Total samples     : {n_total:,}")
    print(f"  Blowdown events   : {len(events)}")
    print(f"  Flagged samples   : {n_flagged:,}  ({pct:.2f}%)")

    if events.empty:
        print("\n  No blowdown events overlap with this instrument's time axis.")
        return

    # How many events actually overlap the target time range
    if times.tz is None:
        t_min = times.min().tz_localize("UTC")
        t_max = times.max().tz_localize("UTC")
    else:
        t_min, t_max = times.min(), times.max()

    overlapping = events[
        (events["end"]   >= t_min) &
        (events["start"] <= t_max)
    ]
    outside = len(events) - len(overlapping)

    print(f"  Events overlapping target time range : {len(overlapping)}")
    if outside:
        print(f"  Events outside target time range     : {outside}  (not applied)")

    if not overlapping.empty:
        print()
        print_event_table(overlapping)


# ── NetCDF I/O ────────────────────────────────────────────────────────────────

def load_netcdf_times(nc_path: str) -> tuple[xr.Dataset, pd.DatetimeIndex]:
    ds = xr.open_dataset(nc_path, mask_and_scale=True)
    if "time" not in ds:
        raise ValueError("No 'time' variable found in NetCDF.")
    times = pd.DatetimeIndex(ds["time"].values)
    if times.tz is None:
        times = times.tz_localize("UTC")
    return ds, times


def save_flag_csv(flag: np.ndarray, times: pd.DatetimeIndex,
                  nc_path: str, refdes: str):
    out_path = os.path.splitext(nc_path)[0] + ".blowdown_flag.csv"
    pd.DataFrame({"time": times, "blowdown_flag": flag.astype(int)}) \
      .to_csv(out_path, index=False)
    print(f"\n  Flag CSV saved → {out_path}")


def save_flag_nc(flag: np.ndarray, ds: xr.Dataset,
                 nc_path: str, ctd_refdes: str):
    """Append blowdown_flag as a new variable to the NetCDF."""
    out_path = os.path.splitext(nc_path)[0] + ".blowdown_flagged.nc"
    ds = ds.assign(blowdown_flag=xr.DataArray(
        flag.astype(np.int8),
        dims=["time"],
        attrs={
            "long_name":    "Mooring blowdown flag",
            "flag_values":  "0, 1",
            "flag_meanings": "not_blowdown blowdown",
            "source":        ctd_refdes,
            "comment": (
                "1 = sample falls within a blowdown event window detected "
                f"from co-located CTD {ctd_refdes}. "
                "Derived from pre-computed blowdown event table."
            ),
        }
    ))
    ds.to_netcdf(out_path)
    print(f"\n  Flagged NetCDF saved → {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("refdes",
        help="Target instrument reference designator")
    parser.add_argument("netcdf",
        help="Path to the downloaded NetCDF file for the target instrument")
    parser.add_argument("--blowdown-dir", required=True,
        help="Directory containing {refdes}.blowdowns.csv files")
    parser.add_argument("--user",
        default=os.environ.get("OOIAPI_USER", ""),
        help="OOINet API username (or set OOIAPI_USER)")
    parser.add_argument("--token",
        default=os.environ.get("OOIAPI_TOKEN", ""),
        help="OOINet API token (or set OOIAPI_TOKEN)")
    parser.add_argument("--save-csv", action="store_true",
        help="Save flag as a CSV alongside the NetCDF")
    parser.add_argument("--save-nc", action="store_true",
        help="Save flag as a new variable in a copy of the NetCDF")
    args = parser.parse_args()

    if not args.user or not args.token:
        sys.exit(
            "ERROR: OOINet credentials required.\n"
            "  Set OOIAPI_USER / OOIAPI_TOKEN or pass --user / --token."
        )

    # ── Parse ref des ─────────────────────────────────────────────────────────
    try:
        site, node, instr = parse_refdes(args.refdes)
    except ValueError as e:
        sys.exit(f"ERROR: {e}")

    print_section(f"Target: {args.refdes}")
    print(f"  Site  : {site}")
    print(f"  Node  : {node}")
    print(f"  Instr : {instr}")

    # ── Co-located instruments ────────────────────────────────────────────────
    print_section("Co-located instruments")
    session = make_session(args.user, args.token)
    try:
        colocated = get_colocated_instruments(session, site, node)
    except Exception as e:
        sys.exit(f"ERROR fetching inventory: {e}")

    for rd in colocated:
        marker = " ◀ (this instrument)" if rd == args.refdes else ""
        print(f"  {rd}{marker}")

    # ── CTD lookup ────────────────────────────────────────────────────────────
    print_section("CTD co-location check")
    instr_upper = instr.upper()
    is_ctd = any(instr_upper.startswith(pfx) for pfx in CTD_PREFIXES)

    if is_ctd:
        ctd_refdes = args.refdes
        print(f"  ✓ Input instrument is a CTD — using its own blowdown file.")
    else:
        ctd_refdes = find_ctd(colocated, exclude=args.refdes)
        if ctd_refdes:
            print(f"  ✓ Co-located CTD found: {ctd_refdes}")
        else:
            sys.exit(
                "  ✗ No co-located CTD found on this node.\n"
                "    Cannot apply blowdown flag without a CTD pressure source."
            )

    # ── Load blowdown events ──────────────────────────────────────────────────
    print_section(f"Loading blowdown events: {ctd_refdes}")
    try:
        events = load_blowdown_events(args.blowdown_dir, ctd_refdes)
    except FileNotFoundError as e:
        sys.exit(f"ERROR: {e}")

    if events.empty:
        print("  No events in blowdown file — flag will be all zeros.")
    else:
        print(f"  Loaded {len(events)} events from {ctd_refdes}.blowdowns.csv")

    # ── Load target NetCDF ────────────────────────────────────────────────────
    print_section(f"Loading NetCDF: {os.path.basename(args.netcdf)}")
    try:
        ds, times = load_netcdf_times(args.netcdf)
    except Exception as e:
        sys.exit(f"ERROR reading NetCDF: {e}")
    print(f"  Samples : {len(times):,}")
    print(f"  Range   : {times.min()}  →  {times.max()}")

    # ── Apply flag ────────────────────────────────────────────────────────────
    print_section("Applying blowdown flag")
    flag = apply_blowdown_flag(times, events)

    # ── Summary ───────────────────────────────────────────────────────────────
    print_flag_summary(flag, times, events, args.refdes, ctd_refdes)

    # ── Save outputs ──────────────────────────────────────────────────────────
    if args.save_csv:
        save_flag_csv(flag, times, args.netcdf, args.refdes)

    if args.save_nc:
        save_flag_nc(flag, ds, args.netcdf, ctd_refdes)

    print(f"\n{'─' * 60}\n  Done.\n{'─' * 60}\n")

    # Return flag for programmatic use when imported as a module
    return flag, events


# ── Importable API ────────────────────────────────────────────────────────────
# When used as a library rather than a CLI tool:
#
#   from ooi_blowdown_flag import (
#       make_session, get_colocated_instruments, find_ctd,
#       load_blowdown_events, apply_blowdown_flag
#   )
#
#   session  = make_session(user, token)
#   coloc    = get_colocated_instruments(session, site, node)
#   ctd_rd   = find_ctd(coloc, exclude=refdes)
#   events   = load_blowdown_events("/data/blowdowns", ctd_rd)
#   flag     = apply_blowdown_flag(pd.DatetimeIndex(ds["time"].values), events)


if __name__ == "__main__":
    main()
