import numpy as np
import pandas as pd
import geopandas as gpd

import analysis.pt_subscriptions.common as common
from data.hts.edgt_74.adisp_merge.merge import EDUCATION_ORDINAL_MAP

"""
Determinants of the ownership of a PT subscription in the EDGT74 (Annemasse
2016 and Annecy 2017 surveys, fichiers originaux): weighted shares of
subscription holders, by network (P12A) and funding (P12), by person,
household and home attributes, and weighted logit models of ownership in
general and network by network.

Outputs, in {output_path}/analysis_pt_subscriptions/:
- {prefix}edgt_shares.csv: shares by attribute class
- {prefix}edgt_logit_coefficients.csv: odds ratios of the models
- {prefix}edgt_logit_wald.csv: joint Wald test of each covariate, the
  ranking of the determinants

Returns the person table with the harmonised attributes, reused by
analysis.pt_subscriptions.synthetic and analysis.pt_subscriptions.lemanic_panel.
"""

STATUS_DETAILED = {
    "1": "full_time", "2": "part_time", "3": "apprentice", "4": "university", "5": "school",
    "6": "unemployed", "7": "retired", "8": "at_home", "9": "other",
}

STATUS = {
    "full_time": "employed", "part_time": "employed",
    "apprentice": "student", "university": "student", "school": "student",
    "unemployed": "unemployed", "retired": "retired", "at_home": "other", "other": "other",
}

# PCSC of the EDGT; retired persons keep the class of their former job
PCS = {
    0: "unknown", 1: "farmers", 2: "craftsmen_shopkeepers", 3: "managers", 4: "intermediate",
    5: "employees", 6: "workers", 7: "pupils_students", 8: "never_worked", 9: "other_inactive",
}

EDUCATION = { 0: "0_none_primary", 1: "1_secondary", 2: "2_bac+2", 3: "3_bac+3_and_more" }

REFERENCES = {
    "age_class": "35-49", "sex": "male", "status": "employed", "status_detailed": "full_time",
    "cars_class": "1", "household_size_class": "2", "border_class": "10-20 km",
    "municipality_type": "suburban", "area": "annemasse", "commute_class": "5-10 km", "pcs": "employees",
}

COVARIATES_ALL = [
    "age_class", "sex", "status_detailed", "in_switzerland", "license", "cars_class",
    "household_size_class", "border_class", "municipality_type", "area",
]


def configure(context):
    context.config("output_path")
    context.config("output_prefix", "ile_de_france_")

    context.stage("data.hts.edgt_74.adisp_merge.merge")
    context.stage("data.hts.edgt_74.adisp_merge.zones")
    context.stage("data.spatial.ch.cantons")
    context.stage("data.spatial.municipality_types")


def add_outcomes(df):
    """has_subscription, network_<network> and funding_<funding> columns
    from has_pt_subscription and the pt_subscription_network/funding
    categories."""
    df["has_subscription"] = df["has_pt_subscription"].astype(bool)

    for network in common.NETWORKS:
        df["network_" + network] = df["pt_subscription_network"].astype(str) == network

    for funding in common.FUNDINGS:
        df["funding_" + funding] = df["pt_subscription_funding"].astype(str) == funding

    return df


def outcome_columns():
    return ["has_subscription"] + ["network_" + n for n in common.NETWORKS] + ["funding_" + f for f in common.FUNDINGS]


def prepare_persons(df_households, df_persons, df_zones, df_cantons, df_municipality_types):
    df = df_persons.merge(df_households[["household_id", "household_size", "number_of_vehicles"]], on = "household_id", how = "left")
    df["weight"] = df["person_weight"]

    df["age_class"] = common.age_class(df["age"])
    df["sex"] = df["sex"].astype(str)

    df["status_detailed"] = df["P9"].astype(str).map(STATUS_DETAILED).fillna("other")
    df["status"] = df["status_detailed"].map(STATUS)
    df["active"] = df["status"].isin(["employed", "student"])

    # Usual place of work or study abroad (GP5 = 99xxx, almost only
    # Switzerland) and its crow-fly distance (DP15), known whether or not
    # the person went there on the survey day
    df["in_switzerland"] = df["active"] & (df["usual_work_abroad"] | df["usual_study_abroad"])
    df["place"] = common.place_of_activity(df["active"], df["in_switzerland"])
    df["commute_km"] = pd.to_numeric(df["DP15"], errors = "coerce").where(df["active"]) / 1000.0
    df["commute_class"] = common.commute_class(df["commute_km"], df["active"])

    df["pcs"] = df["socioprofessional_class"].map(PCS).fillna("unknown")
    df["license"] = df["has_license"].astype(bool)
    df["cars_class"] = common.count_class(df["number_of_vehicles"], 2)
    df["household_size_class"] = common.count_class(df["household_size"], 4)

    education = pd.to_numeric(df["P8"], errors = "coerce").map(EDUCATION_ORDINAL_MAP).map(EDUCATION)
    df["education"] = education.where(df["age"] >= 18)

    # Home: centroid of the residence zone
    df_zones_valid = df_zones.set_index("zone_id")
    centroids = df_zones_valid.geometry.make_valid().centroid
    geometry = gpd.GeoSeries(df["residence_zone_id"].map(centroids).values, crs = df_zones.crs)
    df = common.add_spatial_attributes(df, geometry, df_zones, df_municipality_types, df_cantons)

    # The survey area of the respondent, rather than the zoning the centroid falls in
    df["area"] = df["edgt_area"]

    return add_outcomes(df)


def model_specifications(df):
    actives = df[df["active"]]
    workers = df[df["status"] == "employed"]
    holders_workers = workers[workers["has_subscription"]]
    holders = df[df["has_subscription"]]

    specifications = [
        ("any subscription, all persons", df, "has_subscription", COVARIATES_ALL, REFERENCES),
        ("any subscription, workers and students", actives, "has_subscription", COVARIATES_ALL + ["commute_class"], REFERENCES),
        ("any subscription, workers", workers, "has_subscription", COVARIATES_ALL + ["commute_class", "pcs"], REFERENCES),
    ]

    # Each network against no subscription
    for network in common.NETWORKS:
        f = ~df["has_subscription"] | df["network_" + network]
        specifications.append(("network %s vs none, all persons" % network, df[f], "network_" + network, COVARIATES_ALL, REFERENCES))

    specifications += [
        ("employer funding, workers with a subscription", holders_workers, "funding_employer",
            ["age_class", "sex", "status_detailed", "pcs", "in_switzerland", "area"], REFERENCES),
        ("free subscription, holders", holders, "funding_free",
            ["age_class", "status", "municipality_type", "area"], REFERENCES),
    ]

    return specifications


def print_shares(df_shares, title):
    print("\n%s: share with a PT subscription, and by network (%%)" % title)
    columns = ["has_subscription"] + ["network_" + n for n in common.NETWORKS]

    df = df_shares[["variable", "category", "n"] + columns].copy()
    df[columns] = (100 * df[columns]).round(1)
    df.columns = ["variable", "category", "n", "any"] + common.NETWORKS

    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(df.to_string(index = False))


def execute(context):
    df_households, df_persons, _ = context.stage("data.hts.edgt_74.adisp_merge.merge")
    df_zones, _, _ = context.stage("data.hts.edgt_74.adisp_merge.zones")

    df = prepare_persons(
        df_households, df_persons, df_zones,
        context.stage("data.spatial.ch.cantons"), context.stage("data.spatial.municipality_types")
    )

    df_shares = common.weighted_shares(df, outcome_columns())
    df_shares.to_csv(common.output_path(context, "edgt_shares.csv"), index = False)
    print_shares(df_shares, "EDGT74")

    df_coefficients, df_wald = common.fit_logits(model_specifications(df))
    df_coefficients.to_csv(common.output_path(context, "edgt_logit_coefficients.csv"), index = False)
    df_wald.to_csv(common.output_path(context, "edgt_logit_wald.csv"), index = False)
    common.print_wald(df_wald, "EDGT74")

    return df
