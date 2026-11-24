import os

import numpy as np
import pandas as pd
import geopandas as gpd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

"""
Shared helpers of the analysis.pt_subscriptions stages (not a stage): person
attributes with the same classes in the EDGT, the synthetic population and
the Lemanic Panel, weighted shares by class, weighted logit models and
raking.
"""

ANALYSIS_FOLDER = "analysis_pt_subscriptions"

# EDGT P12A (fichiers originaux) and P12, French labels of the EDGT dictionary
NETWORK_LABELS = {
    "urban": "Un des réseaux du périmètre",
    "departmental_coach": "Cars départementaux Ain ou Haute-Savoie",
    "ter": "TER",
    "unireso": "TPG ou TPN (Unireso)",
    "combined": "Un abonnement pour au moins 2 réseaux",
    "other": "Autre",
}

FUNDING_LABELS = {
    "free": "Oui, gratuit",
    "employer": "Oui, avec prise en charge partielle par l'employeur",
    "self": "Oui, payant entièrement à votre charge",
}

NETWORKS = list(NETWORK_LABELS)
FUNDINGS = list(FUNDING_LABELS)

AGE_BINS = [0, 18, 25, 35, 50, 65, np.inf]
AGE_CLASSES = ["05-17", "18-24", "25-34", "35-49", "50-64", "65+"]

# Crow-fly distance from home to the Swiss border (cantons of Geneva and
# Vaud, the only ones loaded; it overestimates the distance for the Chamonix
# valley, next to the Valais)
BORDER_BINS = [-np.inf, 5, 10, 20, 40, np.inf]
BORDER_CLASSES = ["<5 km", "5-10 km", "10-20 km", "20-40 km", "40+ km"]

# Crow-fly distance from home to the usual place of work or study
COMMUTE_BINS = [0, 2, 5, 10, 20, np.inf]
COMMUTE_CLASSES = ["<2 km", "2-5 km", "5-10 km", "10-20 km", "20+ km"]

# Coarse activity status, available in the three sources
STATUSES = ["employed", "student", "unemployed", "retired", "other"]

# Variables of the descriptive tables, in order
SHARE_VARIABLES = [
    "area", "age_class", "sex", "status", "status_detailed", "place", "commute_class",
    "pcs", "license", "cars_class", "household_size_class", "education",
    "border_class", "municipality_type", "d30_name", "income_class",
]


def output_path(context, name):
    folder = "%s/%s" % (context.config("output_path"), ANALYSIS_FOLDER)
    os.makedirs(folder, exist_ok = True)
    return "%s/%s%s" % (folder, context.config("output_prefix"), name)


def age_class(age):
    return pd.cut(age, AGE_BINS, right = False, labels = AGE_CLASSES).astype(str)


def border_class(distance_km):
    return pd.cut(distance_km, BORDER_BINS, right = False, labels = BORDER_CLASSES).astype(str)


def commute_class(distance_km, active):
    """Commute distance class of the persons who work or study, "home" when
    they work at home (distance 0), "unknown" when not given."""
    classes = pd.cut(distance_km, COMMUTE_BINS, right = False, labels = COMMUTE_CLASSES).astype(str)
    classes = classes.where(distance_km.notna(), "unknown")
    classes = classes.where(distance_km != 0, "home")
    return classes.where(active, "none")


def count_class(values, maximum):
    """0, 1, ..., "maximum+" """
    values = values.clip(upper = maximum).astype("Int64").astype(str)
    return values.replace({ str(maximum): "%d+" % maximum, "<NA>": "unknown" })


def place_of_activity(active, in_switzerland):
    return np.where(~active, "none", np.where(in_switzerland, "switzerland", "france"))


def swiss_territory(df_cantons, crs):
    return df_cantons.to_crs(crs).geometry.make_valid().union_all()


def add_spatial_attributes(df, geometry, df_zones, df_municipality_types, df_cantons, nearest = False):
    """Survey area (zoning of the Annemasse or Annecy EDGT), D30 sector,
    municipality type and distance to the Swiss border of the points in
    `geometry` (a GeoSeries aligned with df). Points outside the two surveys'
    zonings get no area, or the nearest zone's with `nearest`."""
    df = df.copy()
    geometry = geometry.to_crs(df_zones.crs)

    df_internal = df_zones[df_zones["source"].isin(["annemasse_zf", "annecy_zf"])][["source", "d30_name", "geometry"]]
    df_points = gpd.GeoDataFrame({ "index": np.arange(len(df)) }, geometry = geometry.values, crs = df_zones.crs)

    if nearest:
        df_area = gpd.sjoin_nearest(df_points, df_internal, how = "left")
    else:
        df_area = gpd.sjoin(df_points, df_internal, how = "left", predicate = "within")

    df_area = df_area.drop_duplicates("index").set_index("index")
    df["area"] = df_area["source"].map({ "annemasse_zf": "annemasse", "annecy_zf": "annecy" }).values
    df["d30_name"] = df_area["d30_name"].values

    df_types = df_municipality_types[df_municipality_types["commune_id"].str.startswith("FR")][["municipality_type", "geometry"]]
    df_types = df_types.to_crs(df_zones.crs)
    df_type = gpd.sjoin(df_points, df_types, how = "left", predicate = "within").drop_duplicates("index").set_index("index")
    df["municipality_type"] = df_type["municipality_type"].values

    switzerland = swiss_territory(df_cantons, df_zones.crs)
    df["border_distance_km"] = geometry.distance(switzerland).values / 1000.0
    df["border_class"] = border_class(df["border_distance_km"])

    return df


def weighted_shares(df, outcomes, weight = "weight", variables = SHARE_VARIABLES):
    """Long table: for each variable and class, unweighted count, sum of
    weights and weighted share of each boolean outcome column."""
    rows = []

    for variable in ["all"] + [v for v in variables if v in df]:
        groups = df.assign(all = "all").groupby(variable, observed = True)

        for category, df_group in groups:
            w = df_group[weight]
            row = { "variable": variable, "category": category, "n": len(df_group), "weight": w.sum() }

            for outcome in outcomes:
                row[outcome] = np.average(df_group[outcome], weights = w) if w.sum() > 0 else np.nan
                row["n_" + outcome] = int(df_group[outcome].sum())

            rows.append(row)

    return pd.DataFrame(rows)


def fit_logit(df, outcome, covariates, references, weight = "weight", label = None):
    """Weighted logit of `outcome` with categorical covariates (dict of
    reference classes) and boolean ones. Weights are scaled to a mean of 1,
    standard errors are robust (HC1). Returns the odds ratios and the joint
    Wald test of each covariate, or None if the model does not fit."""
    df = df[[outcome, weight] + covariates].dropna().copy()
    df[outcome] = df[outcome].astype(float)

    # Classes in which nobody (or everybody) has the outcome have an infinite
    # odds ratio and make the model degenerate: their persons are left out
    # of the model and the classes reported apart
    df, covariates, excluded = exclude_degenerate_classes(df, outcome, covariates)
    df["_w"] = df[weight] / df[weight].mean()

    terms = []
    for covariate in covariates:
        if covariate in references:
            df[covariate] = df[covariate].astype(str)
            # Keep classes with at least one observation; the reference must exist
            reference = references[covariate]
            if reference not in set(df[covariate]):
                reference = df[covariate].value_counts().index[0]
            terms.append("C(%s, Treatment(reference = %r))" % (covariate, reference))
        else:
            df[covariate] = df[covariate].astype(float)
            terms.append(covariate)

    formula = "%s ~ %s" % (outcome, " + ".join(terms))

    try:
        model = smf.glm(formula, data = df, family = sm.families.Binomial(), var_weights = df["_w"])
        result = model.fit(cov_type = "HC1")
    except Exception as e:
        print("  Model %s does not fit: %s" % (label or outcome, e))
        return None

    confidence = result.conf_int()
    df_coefficients = pd.DataFrame({
        "term": result.params.index,
        "odds_ratio": np.exp(result.params.values),
        "ci_low": np.exp(confidence[0].values),
        "ci_high": np.exp(confidence[1].values),
        "p_value": result.pvalues.values,
        "std_error": result.bse.values, # of the log odds ratio
    })

    # Readable names: variable and class
    extracted = df_coefficients["term"].str.extract(r"C\((\w+), Treatment\(reference\s*=\s*'(.*)'\)\)\[T\.(.*)\]")
    df_coefficients["variable"] = extracted[0].fillna(df_coefficients["term"])
    # Boolean covariates: odds ratio of True against False
    df_coefficients["category"] = extracted[2].fillna("yes")
    df_coefficients["reference"] = extracted[1].fillna("no")
    df_coefficients = df_coefficients[df_coefficients["term"] != "Intercept"]

    df_wald = result.wald_test_terms(skip_single = False, scalar = True).table
    df_wald = df_wald.reset_index().rename(columns = { "index": "term", "statistic": "chi2", "pvalue": "p_value", "df_constraint": "df" })
    df_wald["variable"] = df_wald["term"].str.extract(r"C\((\w+),")[0].fillna(df_wald["term"])
    df_wald = df_wald[df_wald["term"] != "Intercept"][["variable", "chi2", "df", "p_value"]]

    df_coefficients["note"] = ""
    df_coefficients = pd.concat([df_coefficients, pd.DataFrame(excluded)], ignore_index = True)

    information = {
        "model": label or outcome, "n": int(result.nobs), "events": int(df[outcome].sum()),
        "pseudo_r2": 1 - result.llf / result.llnull,
    }

    for d in (df_coefficients, df_wald):
        for key, value in information.items():
            d[key] = value

    return {
        "coefficients": df_coefficients[["model", "n", "events", "pseudo_r2", "variable", "category", "reference", "odds_ratio", "ci_low", "ci_high", "p_value", "std_error", "note"]],
        "wald": df_wald[["model", "n", "events", "pseudo_r2", "variable", "chi2", "df", "p_value"]],
    }


def exclude_degenerate_classes(df, outcome, covariates):
    """Removes, until none is left, the classes of the covariates without
    any event or non-event, and the covariates left with a single class."""
    excluded = []

    while True:
        removed = False

        for covariate in list(covariates):
            counts = df.groupby(df[covariate].astype(str))[outcome].agg(["sum", "count"])
            degenerate = counts[(counts["sum"] == 0) | (counts["sum"] == counts["count"])]

            if len(degenerate) > 0 and len(degenerate) < len(counts):
                for category, row in degenerate.iterrows():
                    excluded.append({
                        "variable": covariate, "category": category,
                        "note": "left out: %d persons, %d with the outcome" % (row["count"], row["sum"]),
                    })

                df = df[~df[covariate].astype(str).isin(degenerate.index)]
                removed = True

            if df[covariate].astype(str).nunique() < 2:
                covariates = [c for c in covariates if c != covariate]
                removed = True

        if not removed:
            return df, covariates, excluded


def compare_coefficients(df_coefficients, model_a, model_b):
    """Odds ratios of the same covariates in two separately fitted models,
    with the z-test of their difference (independent samples)."""
    columns = ["variable", "category", "reference", "odds_ratio", "ci_low", "ci_high", "p_value", "std_error"]
    df_a = df_coefficients[(df_coefficients["model"] == model_a) & df_coefficients["odds_ratio"].notna()][columns]
    df_b = df_coefficients[(df_coefficients["model"] == model_b) & df_coefficients["odds_ratio"].notna()][columns]

    df = df_a.merge(df_b, on = ["variable", "category", "reference"], how = "outer", suffixes = ("_a", "_b"))
    difference = np.log(df["odds_ratio_b"]) - np.log(df["odds_ratio_a"])
    df["ratio_b_to_a"] = np.exp(difference)
    df["z"] = difference / np.sqrt(df["std_error_a"] ** 2 + df["std_error_b"] ** 2)
    df["p_difference"] = 2 * stats.norm.sf(np.abs(df["z"]))

    return df


def test_heterogeneity(df_a, df_b, outcome, covariates, references, weight = "weight"):
    """Pooled weighted logit of the two samples (weights scaled to a mean of
    1 in each) with all covariates interacted with the sample: joint Wald
    test, covariate by covariate, that its effect is the same in both.
    Classes degenerate in one of the samples are left out of both."""
    frames = []
    for source, df in (("a", df_a), ("b", df_b)):
        df = df[[outcome, weight] + covariates].dropna().copy()
        df[outcome] = df[outcome].astype(float)
        df["_w"] = df[weight] / df[weight].mean()
        df["sample"] = source
        frames.append(df)

    df = pd.concat(frames, ignore_index = True)

    while True:
        removed = False

        for covariate in list(covariates):
            values = df[covariate].astype(str)
            counts = df.groupby([values, df["sample"]])[outcome].agg(["sum", "count"]).unstack("sample")
            degenerate = counts.index[((counts["sum"] == 0) | (counts["sum"] == counts["count"]) | counts["count"].isna()).any(axis = 1)]

            if len(degenerate) > 0:
                df = df[~values.isin(degenerate)]
                removed = True

            if df[covariate].astype(str).nunique() < 2:
                covariates = [c for c in covariates if c != covariate]
                removed = True

        if not removed:
            break

    terms = []
    for covariate in covariates:
        if covariate in references:
            df[covariate] = df[covariate].astype(str)
            reference = references[covariate] if references[covariate] in set(df[covariate]) else df[covariate].value_counts().index[0]
            terms.append("C(%s, Treatment(reference = %r))" % (covariate, reference))
        else:
            df[covariate] = df[covariate].astype(float)
            terms.append(covariate)

    formula = "%s ~ C(sample) * (%s)" % (outcome, " + ".join(terms))
    result = smf.glm(formula, data = df, family = sm.families.Binomial(), var_weights = df["_w"]).fit(cov_type = "HC1")

    df_wald = result.wald_test_terms(skip_single = False, scalar = True).table.reset_index()
    df_wald = df_wald[df_wald["index"].str.startswith("C(sample)")]
    df_wald["variable"] = df_wald["index"].str.extract(r":C\((\w+),")[0].fillna(df_wald["index"].str.extract(r":(\w+)$")[0])
    df_wald["variable"] = df_wald["variable"].fillna("intercept")

    return df_wald.rename(columns = { "statistic": "chi2", "pvalue": "p_value", "df_constraint": "df" })[["variable", "chi2", "df", "p_value"]]


def fit_logits(specifications, weight = "weight"):
    """Fits several models: list of (label, data, outcome, covariates,
    references). Concatenated coefficient and Wald tables."""
    coefficients, wald = [], []

    for label, df_model, outcome, covariates, references in specifications:
        result = fit_logit(df_model, outcome, covariates, references, weight = weight, label = label)

        if result is not None:
            coefficients.append(result["coefficients"])
            wald.append(result["wald"])

    return pd.concat(coefficients, ignore_index = True), pd.concat(wald, ignore_index = True)


def rake(df, weight, targets, bounds = (0.2, 5.0), iterations = 200, tolerance = 1e-6):
    """Iterative proportional fitting of df[weight] to the target shares
    ({ variable: { class: share } }); classes absent from the targets keep
    their weight. The ratio of the new to the initial weights (relative to
    their means) is kept within `bounds`, so that the margins are only
    approximately met when the sample is too far from the targets. Returns
    the new weights."""
    initial = df[weight].astype(float) / df[weight].mean()
    w = initial.copy()

    for _ in range(iterations):
        previous = w.copy()

        for variable, shares in targets.items():
            totals = w.groupby(df[variable]).sum()
            factors = pd.Series(shares) * w.sum() / totals.reindex(list(shares)).replace(0, np.nan)
            w = w * df[variable].map(factors.fillna(1.0)).fillna(1.0).astype(float)

        w = w / w.mean()
        w = initial * (w / initial).clip(*bounds)

        if (w - previous).abs().max() < tolerance:
            break

    return w


def effective_size(weights):
    """Kish's effective sample size."""
    return weights.sum() ** 2 / (weights ** 2).sum()


def print_wald(df_wald, title):
    """Covariates by model, most significant first."""
    print("\n%s: joint Wald test of each covariate (chi2, p-value)" % title)

    for model, df_model in df_wald.groupby("model", sort = False):
        df_model = df_model.sort_values("chi2", ascending = False)
        print("  %s (n = %d, events = %d, pseudo R2 = %.3f)" % (
            model, df_model["n"].iloc[0], df_model["events"].iloc[0], df_model["pseudo_r2"].iloc[0]))
        print("    " + ", ".join(
            "%s %.0f%s" % (row.variable, row.chi2, "***" if row.p_value < 0.001 else "**" if row.p_value < 0.01 else "*" if row.p_value < 0.05 else "")
            for row in df_model.itertuples()))
