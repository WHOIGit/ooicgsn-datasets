#!/usr/bin/env python3
"""
blowdown.py
------------
Identifies the nearest co-located CTDMO on a mooring to the given sensor
of interest.

A "blowdown" is a mooring-wide event; however, not every sensor has seawater
pressure integrated into its dataset. Rather than re-deriving
the event windows per instrument, they're detected once -- during the analysis
of the CTDMO, by ctdmo_qartod.py -- and written to a per-CTDMO-refdes CSV. Every other
instrument on the same mooring reuses that table via the functions here.

Usage
-----
    from blowdown import add_blowdowns

    blowdown_flag = add_blowdowns(data, refdes, BLOWDOWN_DIR)
    data["blowdown_flag"] = (("time",), blowdown_flag)
    data = data.where(data["blowdown_flag"] != 1)

Public functions
----------------
    find_colocated_ctdmo(refdes)             -> str | None
    find_blowdowns(refdes, blowdown_dir)     -> pd.DataFrame | None
    add_blowdowns(data, refdes, blowdown_dir) -> np.ndarray
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import xarray as xr

from ooinet import M2M

_depth_cache: dict = {}  # refdes -> nominal depth (m), cached across a batch run


def _lookup_depth(refdes):
    """
    Single-refdes nominal depth, via the midpoint of OOI vocab's mindepth/
    maxdepth (falling back to whichever of the two is available if only one
    is). Returns None -- never raises -- if vocab can't be retrieved or
    carries no depth info, so one bad lookup can't take down a whole match.
    Cached per refdes since the same CTDMO is looked up repeatedly across a
    batch of refdes at the same site.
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
    DataFrame with columns including ``start``, ``end``, ``deployment``
    (empty if the CTDMO had no blowdowns), or ``None`` if there is no
    co-located CTDMO.

    Raises
    ------
    FileNotFoundError
        If there is a co-located CTDMO but no blowdown file for it. Since
        ctdmo_qartod.py always writes the file (empty when there are no
        events), a missing file means that CTDMO hasn't been processed, and
        silently skipping the masking would hide that.
    """
    ctdmo_refdes = find_colocated_ctdmo(refdes)
    if ctdmo_refdes is None:
        print(f"  [blowdowns] No co-located CTDMO found for {refdes}.")
        return None

    path = os.path.join(blowdown_dir, f"{ctdmo_refdes}.blowdowns.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No blowdown file for co-located CTDMO {ctdmo_refdes}: {path}. "
            f"Run ctdmo_qartod.py for {ctdmo_refdes} first, or pass --skip-blowdown."
        )

    blowdowns = pd.read_csv(path, parse_dates=["start", "end"])
    if blowdowns.empty:
        return blowdowns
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
