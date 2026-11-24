import numpy as np
import pandas as pd

import data.hts.edgt_74.adisp_merge.merge as edgt74_merge
import synthesis.population.pt_subscriptions.model as pt_subscription_model

"""
This stage fuses census data with HTS data.
"""

def configure(context):
    context.config("with_motorcycles", False)

    context.stage("synthesis.population.matched")
    context.stage("synthesis.population.sampled")
    context.stage("synthesis.population.income.selected")
    context.config("extra_enriched_attributes", [])

    context.stage("data.hts.selected", alias = "hts")

    if context.config("hts") == "edgt_74":
        context.config("edgt74_version", default = "adisp")

        if context.config("edgt74_version") == "adisp":
            # Inputs needed to compute synthesis.population.cross_perimeter's
            # features from the real synthesized population (home location,
            # census area) rather than by reusing the HTS respondent's own
            # values.
            context.stage("data.hts.edgt_74.adisp_merge.zones")
            context.stage("data.spatial.ch.cantons")
            context.stage("synthesis.population.spatial.home.locations")
            context.stage("synthesis.population.cross_perimeter")

            context.config("random_seed")

            context.config("work_location_method", "after_matching")
            if context.config("work_location_method") == "before_matching":
                context.stage("synthesis.population.spatial.primary.work_first")

            context.config("education_location_method", "after_matching")
            if context.config("education_location_method") == "before_matching":
                context.stage("synthesis.population.spatial.primary.education_first")

            # PT subscription: of the matched respondent ("matching"), or
            # drawn from the EDGT model corrected with the Lemanic Panel
            # ("model", see synthesis.population.pt_subscriptions.model),
            # which needs the places of work and study
            context.config("pt_subscription_method", "matching")
            if context.config("pt_subscription_method") == "model":
                if context.config("work_location_method") != "before_matching" or context.config("education_location_method") != "before_matching":
                    raise RuntimeError("pt_subscription_method = model needs work_location_method and education_location_method = before_matching")

                context.stage("synthesis.population.pt_subscriptions.model")
                context.stage("data.spatial.municipality_types")


def execute(context):
    is_edgt74_adisp = context.config("hts") == "edgt_74" and context.config("edgt74_version") == "adisp"

    # Select population columns
    population_columns = [
        "person_id", "household_id",
        "census_person_id", "census_household_id",
        "age", "sex", "employed", "studies",
        "number_of_cars", "number_of_motorcycles", "number_of_vehicles", "use_motorcycle",
        "household_size", "consumption_units",
        "socioprofessional_class"
    ]

    if is_edgt74_adisp:
        # edgt_area is assigned spatially (data.spatial.iris) from the real
        # home IRIS, not learnt from the HTS
        population_columns += ["edgt_area"]

    df_population = context.stage("synthesis.population.sampled")[population_columns]

    # Attach matching information
    df_matching   = context.stage("synthesis.population.matched")
    df_population = pd.merge(df_population, df_matching, on = "person_id")

    initial_size          = len(df_population)
    initial_person_ids    = len(df_population["person_id"].unique())
    initial_household_ids = len(df_population["household_id"].unique())

    # Attach person and household attributes from HTS
    df_hts_households, df_hts_persons, _ = context.stage("hts")
    df_hts_persons    = df_hts_persons.rename(columns = { "person_id": "hts_id", "household_id": "hts_household_id" })
    df_hts_households = df_hts_households.rename(columns = { "household_id": "hts_household_id" })

    columns    = ["hts_id", "hts_household_id", "has_license", "has_pt_subscription", "is_passenger"]

    if is_edgt74_adisp:
        # Highest education attained (P8): no census equivalent, so unlike
        # is_annemasse/log_dist_perimeter below it can only come from the
        # matched HTS respondent.
        columns += ["P8"]

        # Funding (free / employer / self) and network (urban, departmental
        # coach, TER, Unireso, combined, other) of the PT subscription, "none"
        # without one
        columns += ["pt_subscription_funding", "pt_subscription_network"]

    extra_cols = context.config("extra_enriched_attributes")

    assert isinstance(extra_cols, list), "`extra_enriched_attributes` parameter must be a list"
    columns += extra_cols

    df_population = pd.merge(df_population, df_hts_persons[columns], on="hts_id")
    df_population = pd.merge(df_population, df_hts_households[["hts_household_id", "number_of_bikes"]], on = "hts_household_id")

    # Statistical matching is not guaranteed to respect age when pairing a
    # synthetic person with an HTS respondent (age_class buckets are coarse,
    # and sparse combinations can fall back to unconstrained matching), so a
    # minor can inherit an adult donor's license. Enforce it directly.
    underage_selector = df_population["age"] < 18
    n_underage_licensed = int((underage_selector & df_population["has_license"]).sum())
    print(f"Identified {n_underage_licensed} agents under 18 years but having a driving license.")
    print("This is due to statistical matching - those agents were not matched using the age variable.")
    print("Fixing this to ensure consistency of the results.")
    df_population.loc[underage_selector, "has_license"] = False

    # Attach income
    df_income     = context.stage("synthesis.population.income.selected")
    df_population = pd.merge(df_population, df_income[["household_id", "household_income"]], on = "household_id")

    if is_edgt74_adisp:
        # Distance from the real (synthesized) home location to the survey
        # perimeter border, instead of reusing the HTS respondent's own value
        df_zones, _, _ = context.stage("data.hts.edgt_74.adisp_merge.zones")
        df_cantons     = context.stage("data.spatial.ch.cantons")
        df_homes       = context.stage("synthesis.population.spatial.home.locations")

        perimeter = edgt74_merge.build_perimeter_geometry(df_zones, df_cantons)
        df_homes  = df_homes.to_crs(df_zones.crs)

        df_distance = pd.DataFrame({
            "household_id": df_homes["household_id"].values,
            "distance_to_perimeter_border": df_homes.geometry.distance(perimeter.boundary).values
        })

        df_population = pd.merge(df_population, df_distance, on = "household_id")

    # Check consistency
    final_size          = len(df_population)
    final_person_ids    = len(df_population["person_id"].unique())
    final_household_ids = len(df_population["household_id"].unique())

    print(initial_size, final_size)

    assert initial_size == final_size
    assert initial_person_ids == final_person_ids
    assert initial_household_ids == final_household_ids

    # Add car availability
    df_number_of_cars = df_population[["household_id", "number_of_cars"]].drop_duplicates("household_id")
    df_number_of_licenses = df_population[["household_id", "has_license"]].groupby("household_id").sum().reset_index().rename(columns = { "has_license": "number_of_licenses" })
    df_car_availability = pd.merge(df_number_of_cars, df_number_of_licenses)

    df_car_availability["car_availability"] = "all"
    df_car_availability.loc[df_car_availability["number_of_cars"] < df_car_availability["number_of_licenses"], "car_availability"] = "some"
    df_car_availability.loc[df_car_availability["number_of_cars"] == 0, "car_availability"] = "none"
    df_car_availability["car_availability"] = df_car_availability["car_availability"].astype("category")

    df_population = pd.merge(df_population, df_car_availability[["household_id", "car_availability"]])

    # Handle motorcycle use if needed (remove use_motorcycle)
    if not context.config("with_motorcycles"):
        df_population.drop(columns=["use_motorcycle"])

    # Add bike availability
    df_population["bike_availability"] = "all"
    df_population.loc[df_population["number_of_bikes"] < df_population["household_size"], "bike_availability"] = "some"
    df_population.loc[df_population["number_of_bikes"] == 0, "bike_availability"] = "none"
    df_population["bike_availability"] = df_population["bike_availability"].astype("category")
    
    # Add age range for education
    df_population["age_range"] = "higher_education"
    df_population.loc[df_population["age"]<=10,"age_range"] = "primary_school"
    df_population.loc[df_population["age"].between(11,14),"age_range"] = "middle_school"
    df_population.loc[df_population["age"].between(15,17),"age_range"] = "high_school"
    df_population["age_range"] = df_population["age_range"].astype("category")

    if is_edgt74_adisp:
        # synthesis.population.cross_perimeter features: is_annemasse and
        # log_dist_perimeter come from the real synthesized population above,
        # has_driving_license and educ_ord have no census equivalent and are
        # carried over from the matched HTS respondent.
        df_population["is_annemasse"]        = (df_population["edgt_area"] == "annemasse").astype(int)
        df_population["log_dist_perimeter"]  = np.log1p(df_population["distance_to_perimeter_border"])
        df_population["has_driving_license"] = df_population["has_license"].astype(int)
        df_population["educ_ord"]            = pd.to_numeric(df_population["P8"], errors = "coerce").map(edgt74_merge.EDUCATION_ORDINAL_MAP)

        # Score each synthesized person with the fitted cross-perimeter logit
        # (synthesis.population.cross_perimeter) and draw is_crossperim_person
        # from the resulting probability, rather than carrying over the HTS
        # respondent's own observed value.
        _, _, params = context.stage("synthesis.population.cross_perimeter")
        features = [feature for feature in params.index if feature != "const"]

        logit       = params["const"] + df_population[features].values.astype(float) @ params[features].values
        probability = 1.0 / (1.0 + np.exp(-logit))

        random = np.random.default_rng(context.config("random_seed"))
        df_population["is_crossperim_person"] = random.random(len(df_population)) < probability

        if context.config("education_location_method") == "before_matching":
            # Census students are cross-perimeter exactly when their MOBSCO
            # place of study is outside the modelled area (for employed
            # students, the workplace prevails below)
            df_education_first = context.stage("synthesis.population.spatial.primary.education_first")
            education_outside = df_population["person_id"].map(df_education_first.set_index("person_id")["education_outside"])
            f_students = education_outside.notna()
            df_population.loc[f_students, "is_crossperim_person"] = education_outside[f_students].astype(bool)

        if context.config("work_location_method") == "before_matching":
            # Census-employed agents are cross-perimeter exactly when their
            # MOBPRO workplace is outside the modelled area (the survey
            # perimeters behind the logit are much smaller than this area)
            df_work_first = context.stage("synthesis.population.spatial.primary.work_first")
            work_outside = df_population["person_id"].map(df_work_first.set_index("person_id")["work_outside"])
            f_employed = work_outside.notna()
            df_population.loc[f_employed, "is_crossperim_person"] = work_outside[f_employed].astype(bool)

        if context.config("pt_subscription_method") == "model":
            df_population = draw_pt_subscriptions(context, df_population, df_zones, df_cantons, df_homes)

    return df_population


def draw_pt_subscriptions(context, df_population, df_zones, df_cantons, df_homes):
    """Replaces the matched respondent's PT subscription with one drawn
    from the model of synthesis.population.pt_subscriptions.model; the
    matched values are kept as *_matched."""
    model = context.stage("synthesis.population.pt_subscriptions.model")

    df_persons = pt_subscription_model.synthetic_persons(
        df_population, df_homes,
        context.stage("synthesis.population.spatial.primary.work_first"),
        context.stage("synthesis.population.spatial.primary.education_first"),
        df_zones, df_cantons, context.stage("data.spatial.municipality_types"))
    assert (df_persons["person_id"].values == df_population["person_id"].values).all()

    random = np.random.default_rng([context.config("random_seed"), 1])
    network, funding, probability, corrected = pt_subscription_model.predict(model, df_persons, random)

    for column in ["has_pt_subscription", "pt_subscription_network", "pt_subscription_funding"]:
        df_population[column + "_matched"] = df_population[column]

    df_population["has_pt_subscription"] = network != "none"
    df_population["pt_subscription_network"] = pd.Categorical(network)
    df_population["pt_subscription_funding"] = pd.Categorical(funding)
    df_population["pt_subscription_probability"] = probability

    print("PT subscriptions drawn from the model: %.2f%% of the persons (%.2f%% with the matched respondent's), "
        "Lemanic Panel correction for %d persons" % (
        100 * df_population["has_pt_subscription"].mean(), 100 * df_population["has_pt_subscription_matched"].mean(), corrected.sum()))

    return df_population
