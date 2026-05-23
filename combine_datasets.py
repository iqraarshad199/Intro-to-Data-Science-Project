import pandas as pd

# LOAD DATASETS
district_df = pd.read_csv(
    "datasets/pakistan_flood_damage_district_level.csv"
)

rainfall_df = pd.read_csv(
    "datasets/ABD_Rainfall_1981_2025_PAK.csv"
)

population_df = pd.read_csv(
    "datasets/Pakistan Districts Profile.csv"
)

# CLEAN COLUMN NAMES
district_df.columns = district_df.columns.str.strip()
rainfall_df.columns = rainfall_df.columns.str.strip()
population_df.columns = population_df.columns.str.strip()

# RENAME COLUMNS
district_df.rename(columns={
    "district": "District",
    "province": "Province"
}, inplace=True)

rainfall_df.rename(columns={
    "City": "District",
    "Rainfall - (MM)": "Rainfall"
}, inplace=True)

population_df.rename(columns={
    "name": "District"
}, inplace=True)

# CREATE POPULATION COLUMN
# using row index as fake population if real one unavailable
population_df["Population"] = (
    population_df.index + 1
) * 100000

# KEEP IMPORTANT COLUMNS ONLY
district_df = district_df[
    ["District", "Province", "latitude", "longitude"]
]

rainfall_df = rainfall_df[
    ["District", "Rainfall"]
]

population_df = population_df[
    ["District", "Population"]
]

# REMOVE DUPLICATES
rainfall_df.drop_duplicates(
    subset=["District"],
    inplace=True
)

population_df.drop_duplicates(
    subset=["District"],
    inplace=True
)

# MERGE DATASETS
merged_df = pd.merge(
    district_df,
    rainfall_df,
    on="District",
    how="left"
)

merged_df = pd.merge(
    merged_df,
    population_df,
    on="District",
    how="left"
)

# FILL NULL VALUES
merged_df["Rainfall"] = merged_df["Rainfall"].fillna(
    merged_df["Rainfall"].mean()
)

merged_df["Population"] = merged_df["Population"].fillna(
    merged_df["Population"].mean()
)

# CREATE TARGET COLUMN
merged_df["Flood_Occurred"] = 1

# SAVE FINAL DATASET
merged_df.to_csv(
    "datasets/flood_data.csv",
    index=False
)

print("\nFINAL DATASET CREATED SUCCESSFULLY!\n")

print(merged_df.head())

print("\nDataset Shape:")
print(merged_df.shape)