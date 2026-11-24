import numpy as np
import pandas as pd
import geopandas as gpd

"""
Person attributes of the PT subscription model (not a stage), with the same
classes for the EDGT74 respondents the model is fitted on, the Lemanic Panel
respondents it is corrected with and the synthetic persons it is applied to.

Each source provides the same raw columns:
- age, sex ("male" / "female")
- status: "employed", "student" or "other"
- in_switzerland: usual place of work or study in Switzerland
- commute_km: crow-fly distance to it (NaN when unknown or not active)
- works_at_home: works (or studies) at home
- license, cars (household cars), household_size
- pcs: socioprofessional class of the employed (1 to 6), NaN otherwise
and the spatial ones are derived from the home in add_home_attributes.
"""

AGE_BINS = [0, 11, 15, 18, 25, 35, 50, 65, 75, np.inf]
AGE_CLASSES = ["05-10", "11-14", "15-17", "18-24", "25-34", "35-49", "50-64", "65-74", "75+"]

COMMUTE_BINS = [0, 2, 5, 10, 20, np.inf]
COMMUTE_CLASSES = ["<2 km", "2-5 km", "5-10 km", "10-20 km", "20+ km"]

BORDER_BINS = [-np.inf, 5, 10, 20, 40, np.inf]
BORDER_CLASSES = ["<5 km", "5-10 km", "10-20 km", "20-40 km", "40+ km"]

FEATURES = [
    "age_class", "sex", "status", "in_switzerland", "commute_class", "license",
    "cars_class", "household_size_class", "pcs_class", "border_class", "municipality_type", "area",
]

# Persons younger than 5 are not surveyed by the EDGT (and travel for free)
MINIMUM_AGE = 5


def count_class(values, maximum):
    values = pd.Series(values).clip(upper = maximum)
    classes = values.astype("Int64").astype(str).replace({ str(maximum): "%d+" % maximum })
    return classes.where(values.notna(), "unknown")


def classify(df):
    """Adds the classes of FEATURES (except the spatial ones) from the raw
    columns."""
    df = df.copy()

    df["age_class"] = pd.cut(df["age"], AGE_BINS, right = False, labels = AGE_CLASSES).astype(str)

    active = df["status"].isin(["employed", "student"])
    # Places outside the modelled area have an infinite distance
    commute = pd.cut(df["commute_km"].clip(upper = 1e6), COMMUTE_BINS, right = False, labels = COMMUTE_CLASSES).astype(str)
    commute = commute.where(df["commute_km"].notna(), "unknown")
    commute = commute.where(~df["works_at_home"].fillna(False).astype(bool), "home")
    df["commute_class"] = commute.where(active, "none")

    df["in_switzerland"] = active & df["in_switzerland"].fillna(False).astype(bool)
    df["license"] = df["license"].fillna(False).astype(bool)
    df["cars_class"] = count_class(df["cars"], 2)
    df["household_size_class"] = count_class(df["household_size"], 4)

    pcs = pd.to_numeric(df["pcs"], errors = "coerce")
    df["pcs_class"] = pcs.where(pcs.between(1, 6) & (df["status"] == "employed")).astype("Int64").astype(str).replace({ "<NA>": "none" })

    return df


def swiss_territory(df_cantons, crs):
    """Cantons of the study (Geneva, Vaud), simplified for fast distances."""
    return df_cantons.to_crs(crs).geometry.make_valid().union_all().simplify(50.0)


def locate(home, df_polygons, columns):
    """Columns of the polygon each point is in (of the nearest one within
    1 km otherwise), as a DataFrame aligned with home."""
    df_points = gpd.GeoDataFrame({ "index": np.arange(len(home)) }, geometry = home.values, crs = home.crs)
    df_points = df_points[df_points.geometry.notna() & ~df_points.geometry.is_empty]

    df_within = gpd.sjoin(df_points, df_polygons, how = "inner", predicate = "within").drop_duplicates("index")
    df_rest = df_points[~df_points["index"].isin(df_within["index"])]
    df_near = gpd.sjoin_nearest(df_rest, df_polygons, how = "inner", max_distance = 1000.0).drop_duplicates("index")

    df_found = pd.concat([df_within, df_near]).set_index("index")[columns]
    return df_found.reindex(np.arange(len(home)))


def add_home_attributes(df, home, df_zones, df_cantons, df_municipality_types):
    """Distance to the Swiss border, municipality type, and EDGT survey area
    and D30 sector of the homes in `home` (GeoSeries aligned with df)."""
    df = df.copy()
    home = home.to_crs(df_zones.crs)

    switzerland = swiss_territory(df_cantons, df_zones.crs)
    distance = home.distance(switzerland).values / 1000.0
    df["border_class"] = pd.cut(distance, BORDER_BINS, right = False, labels = BORDER_CLASSES).astype(str)

    # By location: the EDGT zones refer to communes merged since
    df_communes = df_municipality_types[df_municipality_types["commune_id"].str.startswith("FR")][["municipality_type", "geometry"]].to_crs(df_zones.crs)
    df["municipality_type"] = locate(home, df_communes, ["municipality_type"])["municipality_type"].fillna("unknown").values

    df_internal = df_zones[df_zones["source"].isin(["annemasse_zf", "annecy_zf"])][["source", "d30_name", "geometry"]].copy()
    df_internal["geometry"] = df_internal.geometry.make_valid()

    df_found = locate(home, df_internal, ["source", "d30_name"])
    df["area"] = df_found["source"].map({ "annemasse_zf": "annemasse", "annecy_zf": "annecy" }).values
    df["d30_name"] = df_found["d30_name"].values

    return df


def feature_frame(df):
    """FEATURES as strings, the input of the fitted models."""
    return df[FEATURES].astype(str)
