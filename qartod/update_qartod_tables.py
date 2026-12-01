import ast
import os
import pandas as pd

# ── Set these paths ───────────────────────────────────────────────────────────
WRONG_GR_CSV  = "/home/jovyan/qartod_tables/ctdmo_qartod_gross_range_test_values.csv"
WRONG_CLM_CSV = "/home/jovyan/qartod_tables/ctdmo_qartod_climatology_test_values.csv"
CORRECT_GR_CSV  = "/home/jovyan/code/qc-lookup/qartod/ctdmo/ctdmo_qartod_gross_range_test_values.csv"
CORRECT_CLM_CSV = "/home/jovyan/code/qc-lookup/qartod/ctdmo/ctdmo_qartod_climatology_test_values.csv"

KEY_COLS = ["subsite", "node", "sensor", "stream", "parameters"]

def upsert_csv(csv_path, new_rows_df, key_cols):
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
        print(f"  {os.path.basename(csv_path)}: updated {n_replaced} row(s) in place, appended {n_appended} new row(s).")
    else:
        updated = new_rows_df.copy()
        print(f"  {os.path.basename(csv_path)}: created new file with {len(new_rows_df)} row(s).")
    updated.to_csv(csv_path, index=False)

# Read the misplaced tables and upsert into the correct ones
wrong_gr  = pd.read_csv(WRONG_GR_CSV)
wrong_clm = pd.read_csv(WRONG_CLM_CSV)

print("Upserting gross range entries...")
upsert_csv(CORRECT_GR_CSV, wrong_gr, KEY_COLS)

print("Upserting climatology entries...")
upsert_csv(CORRECT_CLM_CSV, wrong_clm, KEY_COLS)

print("Done.")