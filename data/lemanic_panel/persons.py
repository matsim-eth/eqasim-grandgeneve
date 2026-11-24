import os

import numpy as np
import pandas as pd
import geopandas as gpd
import pyreadstat

"""
French residents of the Lemanic Panel (EPFL, wave 1, October 2022 to January
2023) who answered the PT subscription question (Q10), with harmonised
attributes (see synthesis.population.pt_subscriptions.attributes) and their
subscriptions.

Q10 ("disposez-vous d'un ou plusieurs abonnements de transports publics")
allows several answers. The half-fare card (CFF) and the SNCF discount cards
are not counted as subscriptions in has_subscription.

The home is the given address (Q14), or the centroid of the commune
otherwise; the place of work the company address (Q48) or another address
(Q50, Q51); the place of study Q43.
"""

COLUMNS = [
    "IDNO", "Pays", "FlagChgmtPays", "Weight", "StartDate", "Numéro_INSEE",
    "Q10_1_R", "Q10_2_R", "Q10_3_R", "Q10_4_R", "Q10_5_R", "Q10_6_R", "Q10_7_R", "Q10_8_R", "Q10_9_R",
    "Q3_France_1", "Q3_Suisse_1", "Q4a_1", "Q4_1_1_R", "Q4_1_2_R", "Q75",
    "latitude_Q14", "longitude_Q14", "latitude_Q43", "longitude_Q43",
    "latitude_Q48", "longitude_Q48", "latitude_Q50", "longitude_Q50", "latitude_Q51", "longitude_Q51",
    "GP_Age", "Q107", "Q40", "Q108", "Q109", "Q110", "Q116", "Q120", "Q121",
]

# Q10: abonnements de transports publics
SUBSCRIPTIONS = {
    "Q10_1_R": "cff_general", "Q10_3_R": "sncf_ter", "Q10_5_R": "cff_route",
    "Q10_6_R": "leman_pass", "Q10_7_R": "community", "Q10_8_R": "other",
}
DISCOUNT_CARDS = { "Q10_2_R": "cff_half_fare", "Q10_4_R": "sncf_discount_card" }

# GP_Age classes: code, and an age within the class
AGE_GROUPS = { 1: 21, 2: 27, 3: 32, 4: 37, 5: 42, 6: 47, 7: 52, 8: 57, 9: 62, 10: 67, 11: 72, 12: 77, 13: 85 }

# Q40, statut sur le marché du travail: (status, labour status, detailed)
STATUS = {
    1: ("employed", "employed", "full_time"), 2: ("employed", "employed", "part_time"), 3: ("employed", "employed", "part_time"),
    4: ("student", "student", "university"), 5: ("student", "student", "apprentice"),
    6: ("other", "unemployed", "unemployed"), 7: ("other", "other", "at_home"), 8: ("other", "retired", "retired"),
}

# Q110 (France) and Q109 (Switzerland), to the EDGT education classes
EDUCATION_FR = { 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 2, 9: 2, 10: 3 }
EDUCATION_CH = { 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 3, 7: 3 }
EDUCATION = { 0: "0_none_primary", 1: "1_secondary", 2: "2_bac+2", 3: "3_bac+3_and_more" }

# Q121 (EUR) and Q120 (CHF), monthly gross household income
INCOME_EUR = { 1: "<2000", 2: "<2000", 3: "2000-4000", 4: "2000-4000", 5: "4000-6000", 6: "4000-6000",
    7: "6000-8000", 8: "6000-8000", 9: "8000+", 10: "8000+", 11: "8000+", 12: "unknown" }
INCOME_CHF = { 1: "<2000", 2: "2000-4000", 3: "4000-6000", 4: "6000-8000", 5: "8000+", 6: "8000+",
    7: "8000+", 8: "8000+", 9: "8000+", 10: "unknown" }


def configure(context):
    context.config("data_path")
    context.config("lemanic_panel_path", "LemanicPanel/Data/EPFL_cleandata_complet_07032023_v5.sav")

    context.stage("data.spatial.municipality_types")
    context.stage("data.spatial.ch.cantons")


def get_path(context):
    return "%s/%s" % (context.config("data_path"), context.config("lemanic_panel_path"))


def points(df, latitude, longitude):
    """Points of the coordinate columns (strings), in Lambert-93, None
    where not given."""
    x = pd.to_numeric(df[longitude], errors = "coerce")
    y = pd.to_numeric(df[latitude], errors = "coerce")

    geometry = gpd.GeoSeries(gpd.points_from_xy(x.fillna(0), y.fillna(0)), crs = "EPSG:4326").to_crs("EPSG:2154")
    return geometry.where(x.notna() & y.notna(), None)


def first_valid(*series):
    result = series[0].copy()
    for other in series[1:]:
        missing = result.isna()
        result[missing] = other[missing]
    return result


def execute(context):
    df_panel, _ = pyreadstat.read_sav(get_path(context), usecols = COLUMNS)

    df_panel = df_panel[(df_panel["Pays"] == 2) & df_panel["Q10_9_R"].notna() & (df_panel["FlagChgmtPays"] == 0)].reset_index(drop = True)
    print("Lemanic Panel: %d French residents answered Q10, interviews from %s to %s" % (
        len(df_panel), df_panel["StartDate"].min().date(), df_panel["StartDate"].max().date()))

    df = pd.DataFrame({ "person_id": df_panel["IDNO"].values, "weight": df_panel["Weight"].values })

    df["age_group"] = df_panel["GP_Age"]
    df["age"] = df_panel["GP_Age"].map(AGE_GROUPS)
    df["sex"] = df_panel["Q107"].map({ 1: "male", 2: "female" })

    status = df_panel["Q40"].map(STATUS)
    df["status"] = status.str[0]
    df["labour_status"] = status.str[1]
    df["status_detailed"] = status.str[2]
    df["active"] = df["status"].isin(["employed", "student"])

    df["license"] = (df_panel["Q3_France_1"].fillna(df_panel["Q3_Suisse_1"]) == 1).where(
        df_panel["Q3_France_1"].notna() | df_panel["Q3_Suisse_1"].notna())

    cars = df_panel["Q4_1_1_R"].fillna(0) + df_panel["Q4_1_2_R"].fillna(0)
    df["cars"] = cars.where(df_panel["Q4a_1"] == 1, 0).where(df_panel["Q4a_1"].notna())
    df["household_size"] = df_panel["Q116"]
    df["pcs"] = np.nan

    education = df_panel["Q110"].map(EDUCATION_FR).fillna(df_panel["Q109"].map(EDUCATION_CH))
    df["education"] = education.map(EDUCATION)
    df["income_class"] = df_panel["Q121"].map(INCOME_EUR).fillna(df_panel["Q120"].map(INCOME_CHF)).fillna("unknown")

    # Home: given address, or centroid of the commune
    df_communes = context.stage("data.spatial.municipality_types")
    df_communes = df_communes[df_communes["commune_id"].str.startswith("FR")].to_crs("EPSG:2154")
    centroids = df_communes.set_index("commune_id").geometry.centroid

    df["commune_id"] = "FR" + df_panel["Numéro_INSEE"].astype(str)
    commune_points = gpd.GeoSeries(df["commune_id"].map(centroids).values, crs = "EPSG:2154")
    home = first_valid(points(df_panel, "latitude_Q14", "longitude_Q14"), commune_points)
    df["home_given"] = df_panel["latitude_Q14"].notna()

    # Place of work or study
    work = first_valid(
        points(df_panel, "latitude_Q48", "longitude_Q48"),
        points(df_panel, "latitude_Q50", "longitude_Q50"),
        points(df_panel, "latitude_Q51", "longitude_Q51"))
    study = points(df_panel, "latitude_Q43", "longitude_Q43")
    place = work.where(df["status"] == "employed", study)

    switzerland = context.stage("data.spatial.ch.cantons").to_crs("EPSG:2154").geometry.make_valid().union_all()
    works_in_switzerland = (df["status"] == "employed") & (df_panel["Q108"] == 2)
    studies_in_switzerland = (df["status"] == "student") & place.within(switzerland)

    df["in_switzerland"] = df["active"] & (works_in_switzerland | studies_in_switzerland)
    df["commute_km"] = (home.distance(place) / 1000.0).where(df["active"] & place.notna())
    df["works_at_home"] = False

    # Subscriptions
    for column, name in list(SUBSCRIPTIONS.items()) + list(DISCOUNT_CARDS.items()):
        df["panel_" + name] = df_panel[column] == 1

    df["has_subscription"] = df[["panel_" + name for name in SUBSCRIPTIONS.values()]].any(axis = 1)

    # Q75: employer contribution to (at least one of) the subscription(s)
    df["funding_employer"] = df_panel["Q75"].isin([1, 2, 3, 4])
    df["employer_answered"] = df_panel["Q75"].notna()

    return gpd.GeoDataFrame(df, geometry = home.values, crs = "EPSG:2154")


def validate(context):
    path = get_path(context)

    if not os.path.exists(path):
        raise RuntimeError("Lemanic Panel not available: %s" % path)

    return os.path.getsize(path)
