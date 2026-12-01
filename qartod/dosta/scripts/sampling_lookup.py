#!/usr/bin/env python3
"""
sampling_lookup.py
-------------------
Look up the as-deployed Burst Interval (BI), Burst Duration (BD), or
Sampling Interval (SI) -- in seconds -- for a given OOI reference designator,
using the CGSN_Sampling_Lookup.xlsx table (Lookup sheet) built from
CGSN_Baseline_Sampling_Intervals.xlsx.

Matching strategy
------------------
A reference designator (e.g. "GA03FLMA-RIM01-02-CTDMOG045") is parsed into
site / node / sensor. From that:

  - Node_Code is derived from the NODE field by stripping trailing digits
    (e.g. "RIM01" -> "RIM", "MFD37" -> "MFD", "GL469" -> "GL").
  - Instrument is derived from the SENSOR field by matching it against the
    known Instrument codes in the lookup table, picking the longest prefix
    match (e.g. "CTDMOG045" -> "CTDMO", "FLORTO000" -> "FLORTO").

Rows are then filtered on (Node_Code, Instrument). Because the same
Node_Code + Instrument combination can appear in more than one section
(e.g. a Flanking Mooring's CTDMO exists for both the Irminger-only and the
Southern Ocean/Argentine Basin/Station Papa groupings), candidates are
further narrowed using the refdes's site against each row's Site_Hint.
If more than one row still matches, but they all agree on the requested
value, that value is returned. Genuine conflicts raise a ValueError listing
the conflicting candidates so they can be resolved by hand (e.g. by also
checking Depth).

Usage
-----
    from sampling_lookup import get_sampling_value, load_lookup_table

    lookup = load_lookup_table("CGSN_Sampling_Lookup.xlsx")
    bi = get_sampling_value("GA03FLMA-RIM01-02-CTDMOG045", "BI", lookup)
    bd, si = get_sampling_value("CP03ISSM-NSIF11-03-DOSTAD000", ("BD", "SI"), lookup)

Or from the command line:
    python sampling_lookup.py CGSN_Sampling_Lookup.xlsx GA03FLMA-RIM01-02-CTDMOG045 BI
"""

import re
import sys

import pandas as pd

KINDS = {"BI": "BI_asdeployed_s", "BD": "BD_asdeployed_s", "SI": "SI_asdeployed_s"}

_REFDES_RE = re.compile(r"^([A-Z0-9]+)-([A-Z0-9]+)-(\d{2})-([A-Z0-9]+)$")


class SamplingLookupError(ValueError):
    """Raised when a refdes can't be confidently resolved to a single row."""


def load_lookup_table(path, sheet_name="Lookup"):
    """Load the lookup table once. Pass the returned DataFrame into
    get_sampling_value() to avoid re-reading the file on every call."""
    df = pd.read_excel(path, sheet_name=sheet_name)
    df["Instrument"] = df["Instrument"].astype(str)
    df["Node_Code"] = df["Node_Code"].astype(str)
    df["Site_Hint"] = df["Site_Hint"].fillna("").astype(str)
    return df


def parse_refdes(refdes):
    """Split a reference designator into (site, node, sensor_full)."""
    m = _REFDES_RE.match(refdes.strip().upper())
    if not m:
        raise SamplingLookupError(
            f"'{refdes}' doesn't look like a SITE-NODE-XX-SENSOR reference designator."
        )
    site, node, _, sensor = m.groups()
    return site, node, sensor


def _node_prefix(node):
    """Strip trailing digits off a node code: 'RIM01' -> 'RIM', 'GL469' -> 'GL'."""
    m = re.match(r"^([A-Z]+)", node)
    if not m:
        raise SamplingLookupError(f"Couldn't extract a node-code prefix from '{node}'.")
    return m.group(1)


def _instrument_candidates(lookup):
    """
    Known Instrument codes from the table, longest first, excluding any
    that contain a space (e.g. 'OSNAP CTDMO') -- those can't be derived from
    a sensor code prefix and have to be matched some other way if ever needed.
    """
    codes = sorted(
        {c for c in lookup["Instrument"].unique() if " " not in c},
        key=len, reverse=True,
    )
    return codes


def _match_instrument(sensor, lookup):
    """Find the longest known Instrument code that prefixes the sensor field."""
    sensor_u = sensor.upper()
    for code in _instrument_candidates(lookup):
        if sensor_u.startswith(code):
            return code
    raise SamplingLookupError(
        f"Couldn't match sensor code '{sensor}' to any known Instrument in the lookup table."
    )


def _site_matches(site, row_site_hint):
    """True if this refdes's site plausibly belongs to the row's Site_Hint.
    Substring containment handles both Global's 2-letter array codes
    (e.g. 'GA' in 'GS, GA, GP') and Coastal's site/MOAS codes
    (e.g. 'CP03ISSM' in 'CP03ISSM', or 'CP05MOAS' in 'CP05MOAS-GL')."""
    if not row_site_hint:
        return False
    return site in row_site_hint or site[:2] in row_site_hint


def find_rows(refdes, lookup):
    """Return the DataFrame rows matching this refdes, narrowed as far as
    possible. Raises SamplingLookupError if nothing matches."""
    site, node, sensor = parse_refdes(refdes)
    node_code = _node_prefix(node)
    instrument = _match_instrument(sensor, lookup)

    candidates = lookup[(lookup["Node_Code"] == node_code) & (lookup["Instrument"] == instrument)]
    if candidates.empty:
        raise SamplingLookupError(
            f"No lookup rows for Node_Code='{node_code}', Instrument='{instrument}' "
            f"(parsed from refdes '{refdes}')."
        )

    if len(candidates) > 1:
        narrowed = candidates[candidates["Site_Hint"].apply(lambda h: _site_matches(site, h))]
        if narrowed.empty:
            hints = sorted(candidates["Site_Hint"].unique())
            raise SamplingLookupError(
                f"Site '{site}' doesn't match any candidate row for Node_Code='{node_code}', "
                f"Instrument='{instrument}' (candidates cover: {hints}). This combination may "
                f"not be represented in the lookup table for this site/array."
            )
        candidates = narrowed

    return candidates


def get_sampling_value(refdes, kind, lookup):
    """
    Return the as-deployed value, in seconds, for one or more of BI/BD/SI.

    :param refdes: reference designator, e.g. "GA03FLMA-RIM01-02-CTDMOG045"
    :param kind: "BI", "BD", "SI", or an iterable of those (case-insensitive)
    :param lookup: DataFrame from load_lookup_table()
    :return: a single float, or a tuple of floats if `kind` was an iterable
    """
    single = isinstance(kind, str)
    kinds = [kind] if single else list(kind)

    bad = [k for k in kinds if k.upper() not in KINDS]
    if bad:
        raise SamplingLookupError(f"Unknown kind(s) {bad}; expected one of {list(KINDS)}.")

    rows = find_rows(refdes, lookup)

    results = []
    for k in kinds:
        col = KINDS[k.upper()]
        values = rows[col].dropna().unique()
        if len(values) == 0:
            raise SamplingLookupError(
                f"No {k} value available for '{refdes}' "
                f"(matched {len(rows)} row(s), all blank for {col})."
            )
        if len(values) > 1:
            detail = rows[["Section", "Platform", col]].to_string(index=False)
            raise SamplingLookupError(
                f"Ambiguous {k} for '{refdes}': {len(values)} conflicting candidate values.\n{detail}"
            )
        results.append(float(values[0]))

    return results[0] if single else tuple(results)


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) < 3:
        print(__doc__)
        sys.exit(1)
    path, refdes, kind = argv[0], argv[1], argv[2:]
    lookup = load_lookup_table(path)
    kind_arg = kind[0] if len(kind) == 1 else kind
    value = get_sampling_value(refdes, kind_arg, lookup)
    print(value)


if __name__ == "__main__":
    main()
