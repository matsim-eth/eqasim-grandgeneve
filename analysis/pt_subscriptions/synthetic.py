import numpy as np
import pandas as pd
import geopandas as gpd

import analysis.pt_subscriptions.common as common
import analysis.pt_subscriptions.edgt as edgt

"""
PT subscriptions of the synthetic population (network and funding of the
EDGT74 fichiers originaux, passed on by the statistical matching):

- {prefix}synthetic_subscriptions_by_area.csv: persons and shares by network
  and by funding, for the residents of the Annemasse survey area, the
  cross-border commuters among them (usual place of work or study in
  Switzerland), the residents of the Annecy survey area and everybody
- {prefix}synthetic_vs_edgt_shares.csv: shares by attribute class in the
  synthetic population and in the EDGT, to check that the matching keeps
  the determinants found by analysis.pt_subscriptions.edgt

The survey area of a person is the one of the EDGT zoning its home is in.
"""

def configure(context):
    context.config("output_path")
    context.config("output_prefix", "ile_de_france_")

    context.stage("synthesis.population.enriched")
    context.stage("synthesis.population.spatial.home.locations")
    context.stage("synthesis.population.spatial.primary.locations")
    context.stage("data.hts.edgt_74.adisp_merge.zones")
    context.stage("data.spatial.ch.cantons")
    context.stage("data.spatial.municipality_types")
    context.stage("analysis.pt_subscriptions.edgt")


def prepare_persons(df_persons, df_homes, df_work, df_education, df_edgt, df_zones, df_cantons, df_municipality_types):
    df = df_persons.merge(df_homes[["household_id", "geometry"]], on = "household_id", how = "inner")
    print("Persons with a home: %d / %d" % (len(df), len(df_persons)))

    df["weight"] = 1.0
    df["age_class"] = common.age_class(df["age"])
    df["sex"] = df["sex"].astype(str)

    # Activity status of the matched EDGT respondent (the census only says
    # employed or studying)
    edgt_persons = df_edgt.set_index("person_id")
    for column in ["status", "status_detailed"]:
        df[column] = df["hts_id"].map(edgt_persons[column])

    df["active"] = df["employed"] | df["studies"]

    # Usual place of work or study, from the primary location assignment
    df_primary = pd.concat([df_work[["person_id", "commune_id"]], df_education[["person_id", "commune_id"]]])
    swiss_persons = df_primary.loc[df_primary["commune_id"].astype(str).str.startswith("CH"), "person_id"].unique()

    df["in_switzerland"] = df["person_id"].isin(swiss_persons)
    df["place"] = np.where(df["in_switzerland"], "switzerland", np.where(df["person_id"].isin(df_primary["person_id"]), "france", "none"))

    df["pcs"] = df["socioprofessional_class"].map(edgt.PCS).fillna("unknown")
    df["license"] = df["has_license"].astype(bool)
    df["cars_class"] = common.count_class(df["number_of_cars"], 2)
    df["household_size_class"] = common.count_class(df["household_size"], 4)

    geometry = gpd.GeoSeries(df["geometry"].values, crs = df_homes.crs)
    df = pd.DataFrame(df.drop(columns = ["geometry"]))
    df = common.add_spatial_attributes(df, geometry, df_zones, df_municipality_types, df_cantons, nearest = True)

    return edgt.add_outcomes(df)


def by_area(df):
    groups = {
        "annemasse": df["area"] == "annemasse",
        "annemasse_cross_border": (df["area"] == "annemasse") & df["in_switzerland"],
        "annecy": df["area"] == "annecy",
        "all": np.ones(len(df), dtype = bool),
    }

    codes = [("network", network, label) for network, label in common.NETWORK_LABELS.items()]
    codes += [("funding", funding, label) for funding, label in common.FUNDING_LABELS.items()]
    codes += [("network", "none", "Pas d'abonnement"), ("network", "any", "Total avec abonnement")]

    rows = []
    for group, f in groups.items():
        df_group = df[f]

        for kind, code, label in codes:
            if code == "any":
                selected = df_group["has_subscription"]
            elif code == "none":
                selected = ~df_group["has_subscription"]
            else:
                selected = df_group["%s_%s" % (kind, code)]

            rows.append({
                "group": group, "kind": kind, "code": code, "label": label,
                "persons": int(selected.sum()), "share": selected.mean(), "group_persons": len(df_group),
            })

    return pd.DataFrame(rows)


def execute(context):
    df_work, df_education, _ = context.stage("synthesis.population.spatial.primary.locations")
    df_zones, _, _ = context.stage("data.hts.edgt_74.adisp_merge.zones")
    df_edgt = context.stage("analysis.pt_subscriptions.edgt")

    df = prepare_persons(
        context.stage("synthesis.population.enriched"),
        context.stage("synthesis.population.spatial.home.locations"),
        df_work, df_education, df_edgt, df_zones,
        context.stage("data.spatial.ch.cantons"), context.stage("data.spatial.municipality_types")
    )

    df_area = by_area(df)
    df_area.to_csv(common.output_path(context, "synthetic_subscriptions_by_area.csv"), index = False)

    df_table = df_area.pivot_table(index = ["kind", "label"], columns = "group", values = "share", sort = False)
    print("\nSynthetic population: share of the population (%)")
    with pd.option_context("display.width", 250):
        print((100 * df_table[["annemasse", "annemasse_cross_border", "annecy", "all"]]).round(2).to_string())

    # Comparison with the EDGT, class by class
    outcomes = edgt.outcome_columns()
    df_synthetic = common.weighted_shares(df, outcomes)
    df_survey = common.weighted_shares(df_edgt, outcomes)

    df_comparison = df_survey.merge(df_synthetic, on = ["variable", "category"], how = "outer", suffixes = ("_edgt", "_synthetic"))
    df_comparison.to_csv(common.output_path(context, "synthetic_vs_edgt_shares.csv"), index = False)

    print("\nShare with a PT subscription (%), EDGT vs synthetic")
    columns = ["has_subscription_edgt", "has_subscription_synthetic", "network_unireso_edgt", "network_unireso_synthetic"]
    df_print = df_comparison[~df_comparison["variable"].isin(["d30_name"])][["variable", "category", "n_edgt"] + columns].copy()
    df_print[columns] = (100 * df_print[columns]).round(1)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(df_print.to_string(index = False))

    return df_comparison
