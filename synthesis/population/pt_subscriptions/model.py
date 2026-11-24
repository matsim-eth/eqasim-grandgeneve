import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression

import synthesis.population.pt_subscriptions.attributes as attributes

"""
Model of the PT subscriptions (network and funding of the EDGT74 fichiers
originaux), used by synthesis.population.enriched with
pt_subscription_method = "model" instead of the matched respondent's
subscription:

1. Multinomial logit of the network (none, urban, departmental coach, TER,
   Unireso, combined, other) fitted on the EDGT74 respondents aged 5 and more
   (Annemasse 2016 and Annecy 2017), with the attributes of
   synthesis.population.pt_subscriptions.attributes; multinomial logit of
   the funding (free, employer, self) of the holders, with the network too.
   Both are slightly regularised (C = REGULARISATION), as some combinations
   of network and attributes are rare.

2. Correction to 2023 with the Lemanic Panel (wave 1, 2022-2023), for the
   adults living in the D30 sectors of the Annemasse survey area where the
   panel has at least MINIMUM_PANEL_RESPONDENTS respondents: the panel's
   respondents there are raked to these synthetic adults (RAKING_VARIABLES),
   which gives the 2023 share of subscription holders by place of work or
   study and by municipality type (CALIBRATION_VARIABLES, the differences
   with the EDGT found by analysis.pt_subscriptions.lemanic_panel). The
   log-odds of having a subscription of the synthetic adults are then
   shifted, by place and by municipality type, until these shares are met;
   the networks of the holders keep the proportions of the EDGT model,
   except for the holders working or studying in Switzerland: Unireso
   holders among them are reassigned to "combined" (abonnement pour au moins
   2 réseaux) until combined subscriptions have the share of the Léman Pass
   among the panel's holders working or studying in Switzerland (respondents
   ticking both the Léman Pass and another subscription count as Léman Pass).

Persons younger than 5 (not in the EDGT) have no subscription.
"""

REGULARISATION = 1.0

PANEL_AREA = "annemasse"
PANEL_MINIMUM_AGE = 18
MINIMUM_PANEL_RESPONDENTS = 50

# The panel is raked on both calibration variables too, so that their targets
# imply the same overall share
RAKING_VARIABLES = ["age_class", "sex", "status", "place", "municipality_type"]
CALIBRATION_VARIABLES = ["place", "municipality_type"]

# Bounds of the ratio of the raked to the design weights of the panel
RAKING_BOUNDS = (0.2, 5.0)


def configure(context):
    context.stage("data.hts.edgt_74.adisp_merge.merge")
    context.stage("data.hts.edgt_74.adisp_merge.zones")
    context.stage("data.spatial.ch.cantons")
    context.stage("data.spatial.municipality_types")
    context.stage("data.lemanic_panel.persons")


def add_place(df):
    """Usual place of work or study: switzerland, france or none."""
    active = df["status"].isin(["employed", "student"])
    df["place"] = np.where(~active, "none", np.where(df["in_switzerland"].astype(bool), "switzerland", "france"))
    return df


def edgt_persons(df_households, df_persons, df_zones, df_cantons, df_municipality_types):
    df = df_persons.merge(df_households[["household_id", "household_size", "M6"]], on = "household_id", how = "left")

    df["sex"] = df["sex"].astype(str)
    df["status"] = np.where(df["P9"].isin(["1", "2"]), "employed", np.where(df["P9"].isin(["3", "4", "5"]), "student", "other"))
    df["in_switzerland"] = df["usual_work_abroad"] | df["usual_study_abroad"]

    distance = pd.to_numeric(df["DP15"], errors = "coerce")
    df["commute_km"] = distance / 1000.0
    df["works_at_home"] = distance == 0
    df["license"] = df["has_license"]
    df["cars"] = pd.to_numeric(df["M6"], errors = "coerce")
    df["pcs"] = df["socioprofessional_class"]

    df = attributes.classify(df)

    # Home: centroid of the residence zone
    df_residence = df_zones.set_index("zone_id")
    home = gpd.GeoSeries(df["residence_zone_id"].map(df_residence.geometry.make_valid().centroid).values, crs = df_zones.crs)
    df = attributes.add_home_attributes(df, home, df_zones, df_cantons, df_municipality_types)
    df["area"] = df["edgt_area"]

    df["network"] = df["pt_subscription_network"].astype(str)
    df["funding"] = df["pt_subscription_funding"].astype(str)
    df["has_subscription"] = df["network"] != "none"
    df["weight"] = df["person_weight"]

    return add_place(df)


def panel_persons(df_panel, df_zones, df_cantons, df_municipality_types):
    df = pd.DataFrame(df_panel.drop(columns = ["geometry"]))
    df = attributes.classify(df)
    df = attributes.add_home_attributes(df, df_panel.geometry, df_zones, df_cantons, df_municipality_types)
    return add_place(df)


def fit_multinomial(X, y, weights):
    model = make_pipeline(
        OneHotEncoder(handle_unknown = "ignore"),
        LogisticRegression(C = REGULARISATION, max_iter = 5000)
    )
    model.fit(X, y, logisticregression__sample_weight = weights / weights.mean())
    return model


def print_fit(df, probabilities, classes, title):
    """Observed and predicted weighted shares (%), overall and by some
    attributes."""
    df_predicted = pd.DataFrame(probabilities, columns = classes, index = df.index)
    df_observed = pd.get_dummies(df["network"]).reindex(columns = classes, fill_value = 0).astype(float)

    rows = []
    for variable in ["all", "area", "age_class", "status", "place", "municipality_type"]:
        for category, df_group in df.assign(all = "all").groupby(variable):
            w = df_group["weight"]
            row = { "variable": variable, "category": category, "n": len(df_group) }
            for c in classes:
                row[c] = "%.1f / %.1f" % (
                    100 * np.average(df_observed.loc[df_group.index, c], weights = w),
                    100 * np.average(df_predicted.loc[df_group.index, c], weights = w))
            rows.append(row)

    print("\n%s: observed / predicted share (%%)" % title)
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(pd.DataFrame(rows).to_string(index = False))


def execute(context):
    df_households, df_persons, _ = context.stage("data.hts.edgt_74.adisp_merge.merge")
    df_zones, _, _ = context.stage("data.hts.edgt_74.adisp_merge.zones")
    df_cantons = context.stage("data.spatial.ch.cantons")
    df_municipality_types = context.stage("data.spatial.municipality_types")

    df_edgt = edgt_persons(df_households, df_persons, df_zones, df_cantons, df_municipality_types)

    # 1. Network and funding models
    X = attributes.feature_frame(df_edgt)
    network_model = fit_multinomial(X, df_edgt["network"], df_edgt["weight"])
    print_fit(df_edgt, network_model.predict_proba(X), network_model.classes_, "EDGT network model")

    df_holders = df_edgt[df_edgt["has_subscription"]]
    X_holders = attributes.feature_frame(df_holders).assign(network = df_holders["network"].values)
    funding_model = fit_multinomial(X_holders, df_holders["funding"], df_holders["weight"])

    # 2. Lemanic Panel respondents of the corrected sectors
    df_panel = panel_persons(context.stage("data.lemanic_panel.persons"), df_zones, df_cantons, df_municipality_types)
    df_panel = df_panel[df_panel["area"] == PANEL_AREA]

    df_coverage = df_panel.groupby("d30_name").size()
    covered_sectors = sorted(df_coverage[df_coverage >= MINIMUM_PANEL_RESPONDENTS].index)
    print("\nLemanic Panel correction in %d D30 sectors (at least %d respondents), not in: %s" % (
        len(covered_sectors), MINIMUM_PANEL_RESPONDENTS,
        ", ".join("%s (%d)" % (s, n) for s, n in df_coverage[df_coverage < MINIMUM_PANEL_RESPONDENTS].items())))

    df_panel = df_panel[df_panel["d30_name"].isin(covered_sectors) & (df_panel["age"] >= PANEL_MINIMUM_AGE)]
    df_panel = df_panel[df_panel["sex"].notna() & df_panel["status"].notna()]
    print("  %d panel respondents, %d with a subscription" % (len(df_panel), df_panel["has_subscription"].sum()))

    return {
        "network_model": network_model,
        "funding_model": funding_model,
        "covered_sectors": covered_sectors,
        "panel": df_panel[RAKING_VARIABLES + ["has_subscription", "panel_leman_pass", "weight"]].reset_index(drop = True),
    }


def synthetic_persons(df_population, df_homes, df_work, df_education, df_zones, df_cantons, df_municipality_types):
    """Raw attributes of the synthetic persons (enriched population, with
    the work_first and education_first places), classified."""
    df = df_population[["person_id", "household_id", "age", "sex", "employed", "studies", "has_license",
        "number_of_cars", "household_size", "socioprofessional_class", "edgt_area"]].copy()

    df["sex"] = df["sex"].astype(str)
    df["status"] = np.where(df["studies"], "student", np.where(df["employed"], "employed", "other"))

    work = df_work.set_index("person_id")
    education = df_education.set_index("person_id")

    # Places outside the modelled area: infinite distance (longest class)
    work_km = df["person_id"].map(work["work_distance"]) / 1000.0
    work_km = work_km.where(~df["person_id"].map(work["work_outside"]).fillna(False).astype(bool), np.inf)
    education_km = df["person_id"].map(education["education_distance"]) / 1000.0
    education_km = education_km.where(~df["person_id"].map(education["education_outside"]).fillna(False).astype(bool), np.inf)

    student = df["status"] == "student"
    df["commute_km"] = np.where(student, education_km, work_km)
    df["works_at_home"] = ~student & (df["person_id"].map(work["work_distance_class"]) == -2)

    work_in_switzerland = df["person_id"].map(work["work_cross_border"]).fillna(False).astype(bool)
    study_in_switzerland = df["person_id"].map(education["education_commune_id"]).fillna("").astype(str).str.startswith("CH")
    df["in_switzerland"] = np.where(student, study_in_switzerland, work_in_switzerland)

    df["license"] = df["has_license"]
    df["cars"] = df["number_of_cars"]
    df["pcs"] = df["socioprofessional_class"]

    df = attributes.classify(df)

    # Home attributes, by household
    df_households = df_homes[["household_id", "geometry"]].drop_duplicates("household_id").reset_index(drop = True)
    df_households = attributes.add_home_attributes(
        pd.DataFrame({ "household_id": df_households["household_id"] }),
        gpd.GeoSeries(df_households.geometry.values, crs = df_homes.crs),
        df_zones, df_cantons, df_municipality_types)

    df = df.merge(df_households[["household_id", "border_class", "municipality_type", "d30_name"]], on = "household_id", how = "left")
    df["area"] = df["edgt_area"]

    return add_place(df)


def rake(df, weight, targets, iterations = 200, tolerance = 1e-6):
    """Iterative proportional fitting of df[weight] to the target shares
    ({ variable: { class: share } }), the ratio to the initial weights kept
    within RAKING_BOUNDS."""
    initial = df[weight].astype(float) / df[weight].mean()
    w = initial.copy()

    for _ in range(iterations):
        previous = w.copy()

        for variable, shares in targets.items():
            totals = w.groupby(df[variable]).sum()
            factors = pd.Series(shares) * w.sum() / totals.reindex(list(shares)).replace(0, np.nan)
            w = w * df[variable].map(factors.fillna(1.0)).fillna(1.0).astype(float)

        w = w / w.mean()
        w = initial * (w / initial).clip(*RAKING_BOUNDS)

        if (w - previous).abs().max() < tolerance:
            break

    return w


def calibration_targets(df_panel, df_synthetic):
    """Shares of subscription holders by CALIBRATION_VARIABLES class in the
    panel raked to the synthetic adults."""
    targets = {
        variable: df_synthetic[variable].value_counts(normalize = True).to_dict()
        for variable in RAKING_VARIABLES
    }
    weights = rake(df_panel, "weight", targets)

    shares = {
        variable: {
            category: np.average(df_panel.loc[f, "has_subscription"], weights = weights[f])
            for category in df_panel[variable].unique()
            for f in [df_panel[variable] == category]
        }
        for variable in CALIBRATION_VARIABLES
    }

    # Share of the Léman Pass among the holders working or studying in Switzerland
    f = (df_panel["place"] == "switzerland") & df_panel["has_subscription"]
    leman_pass = np.average(df_panel.loc[f, "panel_leman_pass"], weights = weights[f])

    return shares, leman_pass


def calibrate(probability, df, targets, iterations = 100, tolerance = 1e-6):
    """Shifts of the log-odds of `probability` (one per class of each
    CALIBRATION_VARIABLES, added up) so that the mean probability of each
    class meets its target."""
    base = logit(np.clip(probability, 1e-9, 1 - 1e-9))
    shift = np.zeros(len(df))

    for _ in range(iterations):
        change = 0.0

        for variable, shares in targets.items():
            for category, target in shares.items():
                f = (df[variable] == category).values
                if f.sum() == 0:
                    continue

                s = brentq(lambda s: expit(base[f] + shift[f] + s).mean() - target, -20, 20)
                shift[f] += s
                change = max(change, abs(s))

        if change < tolerance:
            break

    return shift


def draw(random, probabilities, classes):
    cumulative = probabilities.cumsum(axis = 1)
    u = random.random(len(probabilities))[:, np.newaxis]
    index = np.minimum((u > cumulative).sum(axis = 1), len(classes) - 1)
    return np.asarray(classes)[index]


def reassign_leman_pass(random, network, selection, target):
    """Unireso holders of the selection reassigned to combined, at random,
    until combined subscriptions are `target` of the selection's holders."""
    network = network.copy()
    holders = selection & (network != "none")

    combined = (holders & (network == "combined")).sum()
    missing = int(round(target * holders.sum())) - combined
    candidates = np.flatnonzero(holders & (network == "unireso"))

    moved = random.choice(candidates, size = min(max(missing, 0), len(candidates)), replace = False)
    network[moved] = "combined"

    print("Léman Pass: %d of %d holders working or studying in Switzerland had a combined subscription (%.1f%%), "
        "%d Unireso holders reassigned to reach %.1f%%" % (combined, holders.sum(), 100 * combined / max(holders.sum(), 1), len(moved), 100 * target))

    return network


def predict(model, df, random):
    """Network and funding of the persons of df (synthetic_persons), drawn
    from the EDGT models with the Lemanic Panel correction. Returns network,
    funding, the probability of having a subscription and the selection of
    the corrected persons."""
    network_model = model["network_model"]
    classes = list(network_model.classes_)
    none = classes.index("none")

    probabilities = network_model.predict_proba(attributes.feature_frame(df))
    probabilities[df["age"].values < attributes.MINIMUM_AGE] = np.eye(len(classes))[none]

    corrected = ((df["age"] >= PANEL_MINIMUM_AGE) & (df["area"] == PANEL_AREA) & df["d30_name"].isin(model["covered_sectors"])).values

    if corrected.any():
        df_corrected = df[corrected]
        targets, leman_pass = calibration_targets(model["panel"], df_corrected)

        probability = 1.0 - probabilities[corrected, none]
        shift = calibrate(probability, df_corrected, targets)

        # Odds of having a subscription times exp(shift), networks alike
        factor = np.ones(len(df))
        factor[corrected] = np.exp(shift)

        probabilities = probabilities * factor[:, np.newaxis]
        probabilities[:, none] /= factor
        probabilities /= probabilities.sum(axis = 1, keepdims = True)

        print("Lemanic Panel correction of %d adults: share with a PT subscription (%%), EDGT model / target / corrected" % corrected.sum())
        for variable, shares in targets.items():
            for category, target in sorted(shares.items()):
                f = (df_corrected[variable] == category).values
                print("  %s %s: %.1f / %.1f / %.1f" % (variable, category,
                    100 * probability[f].mean(), 100 * target, 100 * (1.0 - probabilities[corrected, none][f]).mean()))

    network = draw(random, probabilities, classes)

    funding = np.full(len(df), "none", dtype = object)
    holders = network != "none"

    if holders.any():
        funding_model = model["funding_model"]
        X = attributes.feature_frame(df[holders]).assign(network = network[holders])
        funding[holders] = draw(random, funding_model.predict_proba(X), funding_model.classes_)

    # After the funding: the reassigned holders keep the funding of their
    # Unireso subscription (the funding model has no network and place
    # interaction, and combined subscriptions of the EDGT are often free
    # school passes)
    if corrected.any():
        network = reassign_leman_pass(random, network, corrected & df["in_switzerland"].values.astype(bool), leman_pass)

    return network, funding, 1.0 - probabilities[:, none], corrected
