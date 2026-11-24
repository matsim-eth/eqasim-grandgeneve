import numpy as np
import pandas as pd
import geopandas as gpd

import data.lemanic_panel.persons as panel_persons
import analysis.pt_subscriptions.common as common
import analysis.pt_subscriptions.edgt as edgt

"""
PT subscriptions of the French residents of the Lemanic Panel (EPFL, wave 1,
2022-2023), compared with the adults of the EDGT74 (2016-2017) in the
Annemasse survey area, where almost all of them live.

The two surveys do not ask the same question:
- EDGT: "possession d'un abonnement TC valide hier", one network (P12A),
  all persons aged 5 and more
- Lemanic Panel: "disposez-vous d'un ou plusieurs abonnements" (Q10), several
  answers, adults only. The half-fare card (CFF) and the SNCF discount cards
  are not counted as subscriptions here.

Their networks are grouped into classes comparable in both:
- local: EDGT urban network or Unireso / panel "abonnement communautaire (TAC,
  BUT, Mobilis, TPG, Unireso, Frimobil)"
- combined: EDGT "au moins 2 réseaux" / panel Léman Pass
- train: EDGT TER / panel "abonnement forfaitaire SNCF/TER"
- other: EDGT departmental coaches and other / panel AG, abonnement de
  parcours CFF and other

The panel is stratified geographically only and its French respondents work
much more often in Switzerland than the population: its design weights are
also raked to the EDGT adults' margins by age, sex, activity status and
place of work or study (France, Switzerland, none).

Outputs, in {output_path}/analysis_pt_subscriptions/:
- {prefix}lemanic_vs_edgt_shares.csv: shares by attribute class, EDGT, panel
  with design weights and raked panel
- {prefix}lemanic_vs_edgt_employer.csv: share of the workers' subscriptions
  with an employer contribution
- {prefix}lemanic_vs_edgt_logit_coefficients.csv, _wald.csv: the same logit
  models on both, and a panel-only model with the household income
"""

PANEL_SUBSCRIPTIONS = panel_persons.SUBSCRIPTIONS
PANEL_DISCOUNT_CARDS = panel_persons.DISCOUNT_CARDS

GROUPS = ["local", "combined", "train", "other"]

EDGT_GROUPS = {
    "local": ["urban", "unireso"], "combined": ["combined"], "train": ["ter"],
    "other": ["departmental_coach", "other"],
}

PANEL_GROUPS = {
    "local": ["community"], "combined": ["leman_pass"], "train": ["sncf_ter"],
    "other": ["cff_general", "cff_route", "other"],
}

# GP_Age classes
PANEL_AGE = { 1: "18-24", 2: "25-34", 3: "25-34", 4: "35-49", 5: "35-49", 6: "35-49", 7: "50-64", 8: "50-64", 9: "50-64" }

HARMONISED_COVARIATES = [
    "age_class", "sex", "status", "in_switzerland", "license", "cars_class",
    "household_size_class", "border_class", "municipality_type",
]

RAKING_VARIABLES = ["age_class", "sex", "status", "place"]

# 2,484 of the 2,523 adults of the panel in the two survey areas live in the
# Annemasse one
COMPARISON_AREA = "annemasse"


def configure(context):
    context.config("output_path")
    context.config("output_prefix", "ile_de_france_")

    context.stage("data.lemanic_panel.persons")
    context.stage("data.hts.edgt_74.adisp_merge.zones")
    context.stage("data.spatial.ch.cantons")
    context.stage("data.spatial.municipality_types")
    context.stage("analysis.pt_subscriptions.edgt")


def prepare_persons(df_panel, df_zones, df_cantons, df_municipality_types):
    """Classes of analysis.pt_subscriptions.common for the respondents of
    data.lemanic_panel.persons."""
    df = pd.DataFrame(df_panel.drop(columns = ["geometry"]))

    df["age_class"] = df["age_group"].map(PANEL_AGE).fillna("65+").where(df["age_group"].notna())
    df["status"] = df["labour_status"]
    df["cars_class"] = common.count_class(df["cars"], 2).replace({ "unknown": np.nan })
    df["household_size_class"] = common.count_class(df["household_size"], 4).replace({ "unknown": np.nan })
    df["place"] = common.place_of_activity(df["active"], df["in_switzerland"])
    df["commute_class"] = common.commute_class(df["commute_km"], df["active"])

    df = common.add_spatial_attributes(df, df_panel.geometry, df_zones, df_municipality_types, df_cantons)

    for group, names in PANEL_GROUPS.items():
        df["group_" + group] = df[["panel_" + name for name in names]].any(axis = 1)

    return df


def prepare_edgt(df_edgt):
    df = df_edgt[df_edgt["age"] >= 18].copy()

    for group, networks in EDGT_GROUPS.items():
        df["group_" + group] = df[["network_" + network for network in networks]].any(axis = 1)

    return df


def compare_shares(df_edgt, df_panel):
    outcomes = ["has_subscription"] + ["group_" + group for group in GROUPS]
    panel_outcomes = outcomes + ["panel_" + name for name in list(PANEL_SUBSCRIPTIONS.values()) + list(PANEL_DISCOUNT_CARDS.values())]

    df_survey = common.weighted_shares(df_edgt, outcomes)
    df_design = common.weighted_shares(df_panel, panel_outcomes)
    df_raked = common.weighted_shares(df_panel, panel_outcomes, weight = "raked_weight")

    df_survey = df_survey.rename(columns = lambda c: c if c in ("variable", "category") else c + "_edgt")
    df_design = df_design.rename(columns = lambda c: c if c in ("variable", "category") else c + "_panel")
    df_raked = df_raked[["variable", "category"] + panel_outcomes].rename(columns = lambda c: c if c in ("variable", "category") else c + "_panel_raked")

    return df_survey.merge(df_design, on = ["variable", "category"], how = "outer").merge(df_raked, on = ["variable", "category"], how = "outer")


def compare_employer(df_edgt, df_panel):
    rows = []

    for source, df, weights in (("edgt", df_edgt, ["weight"]), ("panel", df_panel, ["weight", "raked_weight"])):
        f = (df["status"] == "employed") & df["has_subscription"]
        if source == "panel":
            f &= df["employer_answered"]

        for place in ["all", "france", "switzerland"]:
            df_group = df[f] if place == "all" else df[f & (df["place"] == place)]

            for weight in weights:
                rows.append({
                    "source": source if weight == "weight" else source + "_raked", "place": place, "n": len(df_group),
                    "share_employer": np.average(df_group["funding_employer"], weights = df_group[weight]) if len(df_group) > 0 else np.nan,
                })

    return pd.DataFrame(rows)


def model_specifications(df, source):
    references = edgt.REFERENCES
    actives = df[df["active"]]

    specifications = [
        ("%s: any subscription, adults" % source, df, "has_subscription", HARMONISED_COVARIATES, references),
        ("%s: any subscription, adult workers and students" % source, actives, "has_subscription", HARMONISED_COVARIATES + ["commute_class"], references),
    ]

    for group in ["local", "combined"]:
        f = ~df["has_subscription"] | df["group_" + group]
        specifications.append(("%s: %s vs none, adults" % (source, group), df[f], "group_" + group, HARMONISED_COVARIATES, references))

    if source == "panel":
        specifications.append(("panel: any subscription, adults, with income", df, "has_subscription",
            HARMONISED_COVARIATES + ["income_class"], dict(references, income_class = "4000-6000")))

    return specifications


def print_comparison(df_comparison):
    columns = ["has_subscription_edgt", "has_subscription_panel", "has_subscription_panel_raked"]
    df = df_comparison[~df_comparison["variable"].isin(["d30_name", "pcs"])][["variable", "category", "n_edgt", "n_panel"] + columns].copy()
    df[columns] = (100 * df[columns]).round(1)
    df.columns = ["variable", "category", "n EDGT", "n panel", "EDGT", "panel", "panel raked"]

    print("\nShare of adults with a PT subscription (%), EDGT 2016-2017 vs Lemanic Panel 2022-2023")
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(df.to_string(index = False))

    columns = [c for group in GROUPS for c in ("group_%s_edgt" % group, "group_%s_panel_raked" % group)]
    df = df_comparison[df_comparison["variable"].isin(["all", "area", "place"])][["variable", "category"] + columns].copy()
    df[columns] = (100 * df[columns]).round(1)

    print("\nShare of adults by network group (%), EDGT vs raked panel")
    with pd.option_context("display.width", 250):
        print(df.to_string(index = False))


def execute(context):
    df_zones, _, _ = context.stage("data.hts.edgt_74.adisp_merge.zones")
    df_edgt = prepare_edgt(context.stage("analysis.pt_subscriptions.edgt"))

    df_panel = prepare_persons(
        context.stage("data.lemanic_panel.persons"), df_zones,
        context.stage("data.spatial.ch.cantons"), context.stage("data.spatial.municipality_types")
    )

    print("Panel respondents: %s by EDGT survey area (%d with their address)" % (
        df_panel["area"].value_counts(dropna = False).to_dict(), df_panel["home_given"].sum()))

    # The French sample of the panel is the Genevois français: compared with
    # the Annemasse survey area only
    df_panel = df_panel[df_panel["area"] == COMPARISON_AREA].copy()
    df_edgt = df_edgt[df_edgt["area"] == COMPARISON_AREA].copy()

    # Raking to the EDGT adults (persons with all raking variables only)
    df_panel = df_panel.dropna(subset = RAKING_VARIABLES).copy()
    targets = {
        variable: df_edgt.groupby(variable)["weight"].sum().pipe(lambda s: s / s.sum()).to_dict()
        for variable in RAKING_VARIABLES
    }
    df_panel["raked_weight"] = common.rake(df_panel, "weight", targets)

    print("Panel: %d adults, effective size %.0f with the design weights, %.0f raked" % (
        len(df_panel), common.effective_size(df_panel["weight"]), common.effective_size(df_panel["raked_weight"])))
    for variable in RAKING_VARIABLES:
        print("  %s: EDGT %s, raked panel %s" % (variable,
            { k: round(v, 3) for k, v in targets[variable].items() },
            df_panel.groupby(variable)["raked_weight"].sum().pipe(lambda s: (s / s.sum()).round(3)).to_dict()))

    df_comparison = compare_shares(df_edgt, df_panel)
    df_comparison.to_csv(common.output_path(context, "lemanic_vs_edgt_shares.csv"), index = False)
    print_comparison(df_comparison)

    df_employer = compare_employer(df_edgt, df_panel)
    df_employer.to_csv(common.output_path(context, "lemanic_vs_edgt_employer.csv"), index = False)
    print("\nWorkers' subscriptions with an employer contribution")
    print(df_employer.round(3).to_string(index = False))

    # Same models on both; the panel with the design weights (the models
    # control for the raking variables)
    specifications_edgt = model_specifications(df_edgt, "edgt")
    specifications_panel = model_specifications(df_panel, "panel")
    df_coefficients, df_wald = common.fit_logits(specifications_edgt + specifications_panel)
    df_coefficients.to_csv(common.output_path(context, "lemanic_vs_edgt_logit_coefficients.csv"), index = False)
    df_wald.to_csv(common.output_path(context, "lemanic_vs_edgt_logit_wald.csv"), index = False)
    common.print_wald(df_wald, "EDGT adults and Lemanic Panel")

    # Are the effects the same? Odds ratios side by side with the test of
    # their difference, and joint test by covariate in a pooled model with
    # survey interactions
    differences, heterogeneity = [], []

    for specification_edgt, specification_panel in zip(specifications_edgt, specifications_panel):
        label = specification_edgt[0].replace("edgt: ", "")
        _, df_model_edgt, outcome, covariates, references = specification_edgt
        df_model_panel = specification_panel[1]

        df_difference = common.compare_coefficients(df_coefficients, specification_edgt[0], specification_panel[0])
        df_difference.insert(0, "model", label)
        differences.append(df_difference)

        df_heterogeneity = common.test_heterogeneity(df_model_edgt, df_model_panel, outcome, covariates, references)
        df_heterogeneity.insert(0, "model", label)
        heterogeneity.append(df_heterogeneity)

    df_differences = pd.concat(differences, ignore_index = True).rename(columns = lambda c: c.replace("_a", "_edgt").replace("_b", "_panel").replace("ratio_panel_to_edgt", "ratio_panel_to_edgt"))
    df_heterogeneity = pd.concat(heterogeneity, ignore_index = True)
    df_differences.to_csv(common.output_path(context, "lemanic_vs_edgt_logit_differences.csv"), index = False)
    df_heterogeneity.to_csv(common.output_path(context, "lemanic_vs_edgt_logit_heterogeneity.csv"), index = False)

    print("\nSame effect in the EDGT and the panel? Joint Wald test of the survey interactions (chi2, df, p)")
    for model, df_model in df_heterogeneity.groupby("model", sort = False):
        print("  %s: %s" % (model, ", ".join("%s %.1f/%d p=%.3f" % (r.variable, r.chi2, r.df, r.p_value) for r in df_model.itertuples())))

    return df_comparison

