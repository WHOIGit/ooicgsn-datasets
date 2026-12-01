import pandas as pd

GR_CSV  = "/home/jovyan/qartod_tables/ctdmo_qartod_gross_range_test_values.csv"
df = pd.read_csv(GR_CSV)

# Check what the CTDMO rows actually look like
ctdmo = df[df["sensor"].str.contains("CTDMO", na=False)]
print(ctdmo["parameters"].head(10).tolist())