"""
blowdown_detection.py
---------------------
Adaptive algorithm for detecting mooring blowdown events in OOI CTD pressure
time series. Automatically calibrates its threshold to each deployment without
requiring manual tuning, making it suitable for batch processing 150+ sensors.

Background
----------
A blowdown occurs when currents or internal waves depress the mooring buoyancy
sphere, causing all instruments to descend below their nominal design depths.
In the pressure record this appears as a positive excursion (deeper = higher
pressure) above the instrument's typical operating depth.

Adaptive threshold method
-------------------------
For each deployment independently:

  1. Estimate the nominal (undisturbed) depth as the 10th percentile of valid
     pressure values. Using a low percentile rather than the minimum guards
     against sensor noise while still representing the quiet-mooring state.

  2. Compute the pressure anomaly: anom = pressure - nominal_depth.

  3. Estimate background noise scale using the LOWER HALF of the anomaly
     distribution only. Because blowdowns always push the instrument deeper
     (positive anomaly), the left half of the distribution is uncontaminated
     by blowdowns regardless of how frequently they occur. The scale is
     estimated as MAD / 0.6745 (the robust sigma equivalent).

  4. Compute the adaptive threshold as:

         threshold = max(
             mode + K_SIGMA * sigma_background,   # noise-relative floor
             nominal_depth * DEPTH_FACTOR          # depth-relative floor
         )

     The noise-relative floor prevents flagging tiny fluctuations on very
     stable deployments. The depth-relative floor scales naturally with
     deployment depth (e.g. a 20% depth excursion means the same thing
     physically whether the instrument is at 100m or 2000m) and handles
     the case where background noise is extremely small.

  5. Flag samples exceeding the threshold, merge runs separated by short
     gaps (GAP_FILL_SAMPLES), and discard very short spikes
     (MIN_DURATION_SAMPLES).

Conservative bias
-----------------
Parameters are set to prefer false negatives (missing minor blowdowns) over
false positives (flagging good data). K_SIGMA=5 and DEPTH_FACTOR=0.25 means
only clear, unambiguous excursions are flagged. Adjust downward to flag more
aggressively.

Usage
-----
    # As a module:
    from blowdown_detection import detect_blowdowns
    events, flag = detect_blowdowns(ds["sea_water_pressure"].values,
                                    pd.DatetimeIndex(ds["time"].values),
                                    ds["deployment"].values)

    # As a script:
    python blowdown_detection.py GA03FLMA-RIM01-02-CTDMOG043.nc
    python blowdown_detection.py myfile.nc --depth-factor 0.20 --output events.csv
"""

import argparse
import warnings

import numpy as np
import pandas as pd
from scipy.ndimage import label
from scipy.stats import norm as sp_norm

# ── Default algorithm parameters ─────────────────────────────────────────────
BASELINE_PERCENTILE  = 10    # percentile of pressure used to define nominal depth
K_SIGMA              = 5     # noise-relative threshold multiplier (conservative)
DEPTH_FACTOR         = 0.25  # depth-relative threshold: fraction of nominal depth
MIN_DURATION_SAMPLES = 2     # minimum contiguous flagged samples per event
GAP_FILL_SAMPLES     = 4     # merge events separated by ≤ this many samples


def _estimate_background(anom):
    """
    Estimate background noise scale from the lower half of the anomaly
    distribution, which is uncontaminated by blowdowns.

    Returns (mode_estimate, sigma_equivalent).
    """
    lower    = anom[anom <= np.median(anom)]
    if len(lower) < 10:
        # Fallback: IQR-based scale
        iqr   = np.percentile(anom, 75) - np.percentile(anom, 25)
        return np.median(anom), iqr / 1.35
    mode_est = np.median(lower)
    mad      = np.median(np.abs(lower - mode_est))
    sigma    = mad / 0.6745   # MAD -> sigma equivalent for a normal distribution
    return mode_est, sigma


def adaptive_blowdown_threshold(p_dep, nominal_depth,
                                 k_sigma=K_SIGMA,
                                 depth_factor=DEPTH_FACTOR):
    """
    Compute an adaptive blowdown threshold for a single deployment.

    Parameters
    ----------
    p_dep         : array-like  Pressure values for one deployment (dbar).
    nominal_depth : float       Designed deployment depth from metadata (dbar).
    k_sigma       : float       Noise-relative multiplier above background mode.
    depth_factor  : float       Depth-relative floor as fraction of nominal depth.
    """
    p_v = np.asarray(p_dep, dtype=float)
    p_v = p_v[~np.isnan(p_v)]

    if len(p_v) < 20:
        return None, {}

    anom = p_v - nominal_depth

    mode_est, sigma_bg = _estimate_background(anom)

    thresh_noise = mode_est + k_sigma * sigma_bg
    thresh_depth = nominal_depth * depth_factor
    threshold    = max(thresh_noise, thresh_depth)

    diagnostics = {
        "nominal_dbar":   round(float(nominal_depth), 2),
        "mode_dbar":      round(float(mode_est), 2),
        "sigma_bg_dbar":  round(float(sigma_bg), 2),
        "thresh_noise":   round(float(thresh_noise), 2),
        "thresh_depth":   round(float(thresh_depth), 2),
        "threshold":      round(float(threshold), 2),
        "active_floor":   "noise" if thresh_noise >= thresh_depth else "depth",
    }
    return threshold, diagnostics


def detect_blowdowns(pressure, times, deployment_ids,
                     deployment_depths,           # NEW: {dep_id: depth_dbar}
                     k_sigma=K_SIGMA,
                     depth_factor=DEPTH_FACTOR,
                     min_duration=MIN_DURATION_SAMPLES,
                     gap_fill=GAP_FILL_SAMPLES):
    """
    Detect blowdown events in a mooring pressure time series.

    The threshold is determined adaptively per deployment — no manual tuning
    required. See module docstring for full algorithm description.

    Parameters
    ----------
    pressure        : array-like        Pressure values (dbar).
    times           : pd.DatetimeIndex  Timestamps.
    deployment_ids  : array-like        Integer deployment number per sample.
    dep_id          : float             Nominal deployed depth.
    k_sigma         : float             Noise-relative threshold multiplier (default 5).
    depth_factor    : float             Depth-relative floor fraction (default 0.25).
    min_duration    : int               Minimum event duration in samples (default 2).
    gap_fill        : int               Gap fill tolerance in samples (default 4).

    Returns
    -------
    events : pd.DataFrame
        One row per blowdown event:
            deployment, start, end, duration_hours, n_samples,
            nominal_depth_dbar, threshold_dbar,
            peak_pressure_dbar, peak_time, max_exceedance_dbar,
            active_floor (which threshold floor was binding: 'noise' or 'depth')

    blowdown_flag : np.ndarray (bool)
        Per-sample flag; True where the sample belongs to a detected event.
    """
    pressure       = np.asarray(pressure, dtype=float)
    deployment_ids = np.asarray(deployment_ids)

    if len(pressure) != len(times) or len(pressure) != len(deployment_ids):
        raise ValueError("pressure, times, and deployment_ids must have the same length.")

    blowdown_flag = np.zeros(len(pressure), dtype=bool)
    events = []

    for dep_id in np.unique(deployment_ids):
        dep_mask = deployment_ids == dep_id
        dep_idx  = np.where(dep_mask)[0]
        p_dep    = pressure[dep_mask]

        nominal_depth = deployment_depths.get(dep_id)
        if nominal_depth is None:
            warnings.warn(f"Deployment {dep_id}: no metadata depth, skipping.")
            continue
        threshold, diag = adaptive_blowdown_threshold(
            p_dep, nominal_depth, k_sigma, depth_factor)

        if threshold is None:
            warnings.warn(f"Deployment {dep_id}: insufficient data, skipping.")
            continue

        anom = p_dep - nominal_depth
        valid   = ~np.isnan(p_dep)
        flagged = valid & (anom > threshold)

        # Fill short gaps between flagged runs
        if gap_fill > 0:
            i = 0
            while i < len(flagged):
                if flagged[i]:
                    j = i
                    while j < len(flagged) and flagged[j]:
                        j += 1
                    gap_end = j
                    while (gap_end < len(flagged) and
                           not flagged[gap_end] and
                           (gap_end - j) <= gap_fill):
                        gap_end += 1
                    if gap_end < len(flagged) and flagged[gap_end]:
                        flagged[j:gap_end] = True
                    i = j
                else:
                    i += 1

        # Label and filter by minimum duration
        labeled, n_raw = label(flagged)
        for ev in range(1, n_raw + 1):
            ev_mask = labeled == ev
            if ev_mask.sum() < min_duration:
                continue

            global_idx = dep_idx[ev_mask]
            blowdown_flag[global_idx] = True

            p_ev   = p_dep[ev_mask]
            t_ev   = times[global_idx]
            peak_i = np.nanargmax(p_ev)

            events.append({
                "deployment":          int(dep_id),
                "start":               t_ev[0],
                "end":                 t_ev[-1],
                "duration_hours":      round((t_ev[-1] - t_ev[0]).total_seconds() / 3600, 2),
                "n_samples":           int(ev_mask.sum()),
                "nominal_depth_dbar":  diag["nominal_dbar"],
                "threshold_dbar":      diag["threshold"],
                "active_floor":        diag["active_floor"],
                "peak_pressure_dbar":  round(float(p_ev[peak_i]), 2),
                "peak_time":           t_ev[peak_i],
                "max_exceedance_dbar": round(float(p_ev[peak_i] - nominal_depth), 2),
            })

    events_df = (pd.DataFrame(events)
                 .sort_values("start")
                 .reset_index(drop=True)) if events else pd.DataFrame(
                    columns=["deployment", "start", "end", "duration_hours",
                             "n_samples", "nominal_depth_dbar", "threshold_dbar",
                             "active_floor", "peak_pressure_dbar", "peak_time",
                             "max_exceedance_dbar"])

    return events_df, blowdown_flag


# ── CLI entry point ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("netcdf",
                        help="Path to the NetCDF file")
    parser.add_argument("--pressure-var", default="sea_water_pressure",
                        help="Pressure variable name (default: sea_water_pressure)")
    parser.add_argument("--deployment-var", default="deployment",
                        help="Deployment variable name (default: deployment)")
    parser.add_argument("--deployments-csv", default=None,
                        help="CSV with 'deploymentNumber' and 'depth' columns. "
                             "If not provided, nominal depth is estimated from "
                             "the pressure data using --baseline-pct.")
    parser.add_argument("--baseline-pct", type=float, default=BASELINE_PERCENTILE,
                        help=f"Percentile for nominal depth estimation when "
                             f"--deployments-csv is not provided (default: {BASELINE_PERCENTILE})")
    parser.add_argument("--k-sigma", type=float, default=K_SIGMA,
                        help=f"Noise-relative threshold multiplier (default: {K_SIGMA})")
    parser.add_argument("--depth-factor", type=float, default=DEPTH_FACTOR,
                        help=f"Depth-relative floor as fraction of nominal depth "
                             f"(default: {DEPTH_FACTOR})")
    parser.add_argument("--min-duration", type=int, default=MIN_DURATION_SAMPLES,
                        help=f"Minimum event duration in samples (default: {MIN_DURATION_SAMPLES})")
    parser.add_argument("--gap-fill", type=int, default=GAP_FILL_SAMPLES,
                        help=f"Gap fill tolerance in samples (default: {GAP_FILL_SAMPLES})")
    parser.add_argument("--output", default=None,
                        help="Save event table to this CSV path (optional)")
    args = parser.parse_args()

    try:
        import xarray as xr
    except ImportError:
        raise ImportError("xarray required: pip install xarray netcdf4")

    ds  = xr.open_dataset(args.netcdf)
    p   = ds[args.pressure_var].values
    t   = pd.DatetimeIndex(ds["time"].values)
    dep = ds[args.deployment_var].values

    # Build deployment_depths from CSV if provided, else estimate from data
    if args.deployments_csv:
        dep_meta = pd.read_csv(args.deployments_csv)
        if not {"deploymentNumber", "depth"}.issubset(dep_meta.columns):
            raise ValueError("Deployments CSV must contain 'deploymentNumber' and 'depth' columns.")
        deployment_depths = dict(zip(dep_meta["deploymentNumber"], dep_meta["depth"]))
        print(f"Deployment depths loaded from {args.deployments_csv}: {deployment_depths}")
    else:
        # Fall back to estimating nominal depth per deployment from pressure data
        deployment_depths = {}
        for dep_id in np.unique(dep):
            p_dep = p[dep == dep_id]
            p_v   = p_dep[~np.isnan(p_dep)]
            if len(p_v) >= 20:
                deployment_depths[dep_id] = float(np.percentile(p_v, args.baseline_pct))
        print(f"Nominal depths estimated from pressure data (p{args.baseline_pct}): {deployment_depths}")

    events, flag = detect_blowdowns(
        p, t, dep,
        deployment_depths=deployment_depths,
        k_sigma=args.k_sigma,
        depth_factor=args.depth_factor,
        min_duration=args.min_duration,
        gap_fill=args.gap_fill,
    )

    print(f"\nAdaptive Blowdown Detection Results")
    print(f"{'─' * 70}")
    print(f"File         : {args.netcdf}")
    print(f"K_SIGMA      : {args.k_sigma}  (noise-relative multiplier)")
    print(f"DEPTH_FACTOR : {args.depth_factor}  (depth-relative floor fraction)")
    print(f"{'─' * 70}")
    print(f"Total events   : {len(events)}")
    print(f"Flagged samples: {flag.sum():,} of {len(flag):,} ({100*flag.mean():.1f}%)")
    print()

    if not events.empty:
        print("Per-deployment summary:")
        for dep_id in sorted(events["deployment"].unique()):
            ev  = events[events["deployment"] == dep_id]
            nom = ev["nominal_depth_dbar"].iloc[0]
            thr = ev["threshold_dbar"].iloc[0]
            flr = ev["active_floor"].iloc[0]
            print(f"  Dep {dep_id:>2}  |  nominal: {nom:6.1f} dbar  "
                  f"|  threshold: {thr:6.1f} dbar ({flr} floor)  "
                  f"|  {len(ev):3d} events  "
                  f"|  max exceedance: {ev['max_exceedance_dbar'].max():6.0f} dbar  "
                  f"|  longest: {ev['duration_hours'].max():5.0f} h")

        print()
        print("Top 15 events by exceedance:")
        cols = ["deployment", "start", "end", "duration_hours",
                "nominal_depth_dbar", "threshold_dbar",
                "peak_pressure_dbar", "max_exceedance_dbar"]
        print(events.nlargest(15, "max_exceedance_dbar")[cols].to_string(index=False))

        if args.output:
            events.to_csv(args.output, index=False)
            print(f"\nEvent table saved to: {args.output}")


if __name__ == "__main__":
    main()
