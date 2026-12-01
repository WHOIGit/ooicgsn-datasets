import ast
import pandas as pd

GR_CSV  = "/home/jovyan/qartod_tables/ctdmo_qartod_gross_range_test_values.csv"
CLM_CSV = "/home/jovyan/qartod_tables/ctdmo_qartod_climatology_test_values.csv"

# Mapping from wrong CF names -> correct CTDMO stream-native names
GR_INP_MAP = {
    "sea_water_electrical_conductivity": "ctdmo_seawater_conductivity",
    "sea_water_temperature":             "ctdmo_seawater_temperature",
    "sea_water_pressure":                "ctdmo_seawater_pressure",
    "sea_water_practical_salinity":      "practical_salinity",
}

CLM_INP_MAP = {
    "sea_water_temperature":        "ctdmo_seawater_temperature",
    "sea_water_practical_salinity": "practical_salinity",
}

def fix_inp(csv_path, inp_map):
    df = pd.read_csv(csv_path)
    n_fixed = 0
    for i, row in df.iterrows():
        params = ast.literal_eval(row["parameters"])
        inp    = params.get("inp", "")
        if inp in inp_map:
            params["inp"]        = inp_map[inp]
            df.at[i, "parameters"] = str(params)
            n_fixed += 1
    df.to_csv(csv_path, index=False)
    print(f"  {csv_path}: fixed {n_fixed} row(s).")

print("Fixing gross range inp values...")
fix_inp(GR_CSV, GR_INP_MAP)

print("Fixing climatology inp values...")
fix_inp(CLM_CSV, CLM_INP_MAP)

print("Done.")