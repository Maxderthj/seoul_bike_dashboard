# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "altair==6.3.0",
#     "marimo>=0.26.1",
#     "numpy==2.5.5",
#     "pandas==3.1.2",
#     "pingouin==0.7.0",
#     "statsmodels==0.15.0",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Seoul Shared Bikes · Group 4")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import altair as alt
    import numpy as np
    import pingouin as pg
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    return alt, mo, np, pd, sm


@app.cell
def _(mo, pd):
    ## Partially written by AI
    # Deployed copy only: in the browser the UCI server blocks this download (CORS),
    # so the app reads the same file from its own public folder.
    # GitHub Pages sends the file gzip-compressed. The browser already unpacks it, but pandas
    # would unpack it a second time, so online the bytes are fetched first and handed to pandas.
    import io as _io
    import urllib.request as _request

    url = "https://archive.ics.uci.edu/static/public/560/data.csv"

    _data_file = mo.notebook_location() / "public" / "data.csv"
    if str(_data_file).startswith(("http://", "https://")):
        with _request.urlopen(str(_data_file)) as _response:
            df = pd.read_csv(_io.BytesIO(_response.read()))
    else:
        df = pd.read_csv(_data_file)
    return (df,)


@app.cell
def _():
    return


@app.cell
def _(bike_features, mo):
    ## Partially written by AI
    # Title, contributors, objective and the three questions from Gulnaz's overview.
    # The period and the number of hours come from the cleaned data
    _members = ["Max Mausolf", "Erla Hoxha", "Gulnaz Majidova", "Ruchit Santosh Sanap"]
    _start, _end = bike_features["Date"].min(), bike_features["Date"].max()
    mo.md(f"""
    # Seoul Shared Bikes: Understanding Hourly Rentals

    **Group 4** · Contributors: {", ".join(_members)}

    We analyse Seoul's bike-sharing data to understand what drives hourly rentals, when predictions are least
    reliable, and which statistical model is more useful for planning bike availability. The data cover
    {len(bike_features):,} hours from {_start:%B %Y} to {_end:%B %Y}.

    1. **Drivers:** Which weather, seasonal and calendar conditions are associated with changes in rentals?
    2. **Prediction errors:** When do our models struggle most to predict rentals?
    3. **Model comparison:** Does the Negative Binomial model provide a more useful picture of uncertainty than the Poisson model?
    """)
    return


@app.cell
def _(mo, nb_effects, nb_predictions, range_df):
    ## Partially written by AI
    # One key number per question of the brief, computed from the models further down
    _rain = nb_effects.loc["is_raining", "change_pct"]
    _outside = nb_predictions["pearson_residual"].abs() > 2
    _by_hour = _outside.groupby(nb_predictions["Hour"]).mean()
    _worst = _by_hour.idxmax()
    _range = range_df.set_index("model")

    def _span(model):
        return f"{_range.loc[model, '5 %']:,.0f}–{_range.loc[model, '95 %']:,.0f}"

    mo.vstack([
        mo.md("### At a glance"),
        mo.hstack([
            mo.stat(
                value=f"{_rain:+.1f} %".replace("-", "−"),  # one decimal, like the bar label in tab 1
                label="1. A rainy hour",
                caption="rentals vs a dry hour, all else equal",
                bordered=True,
            ),
            mo.stat(
                value=f"{_worst}:00",
                label="2. Hardest hour to predict",
                # mo.stat never wraps its caption, so captions stay short enough for three tiles in a row
                caption=f"{_by_hour[_worst] * 100:.0f} % outside the normal range, 5 % expected",
                bordered=True,
            ),
            mo.stat(
                value=_span("Actual Hours"),
                label="3. Real rentals at 8:00, spring weekday",
                caption=f"Neg. binomial: {_span('Negative Binomial')} · Poisson: {_span('Poisson')}",
                bordered=True,
            ),
        ], widths="equal", gap=1, wrap=True),
        mo.callout(
            mo.md(
                # Gulnaz's recommendation, completed with where the largest buffer is needed
                "**Our recommendation:** We recommend the Negative Binomial model for planning because it "
                "accounts for greater uncertainty in rental counts. However, both models struggle to capture "
                f"the morning demand peak, so keep the largest buffer of spare bikes around {_worst}:00. "
                "The Verdict tab explains why."
            ),
            kind="info",
        ),
    ], gap=0.75)
    return


@app.cell
def _(
    mo,
    section_choice,
    section_details,
    section_drivers,
    section_hardest,
    section_verdict,
):
    ## Partially written by AI
    # Gulnaz's tabs: one per question, then the verdict, plus a Details tab
    mo.ui.tabs({
        "1. Drivers": section_drivers,
        "2. Prediction errors": section_hardest,
        "3. Model comparison": section_choice,
        "Verdict": section_verdict,
        "Details": section_details,
    })
    return


@app.cell
def _(
    create_effect_plot,
    create_hour_plot,
    mo,
    nb_effects,
    nb_predictions,
    poisson_effects,
    poisson_predictions,
):
    ## Partially written by AI
    # Tab 1: the figures of both models, each model in its own tab
    def _model_view(effects, predictions):
        return mo.vstack([
            mo.md("### Weather, season and type of day"),
            create_effect_plot(effects),
            mo.md("### Time of day"),
            create_hour_plot(predictions),
        ], gap=1)

    section_drivers = mo.vstack([
        mo.md("""
        ## What drives hourly demand?

        Each bar shows how much one condition changes the expected number of rentals in an hour,
        with everything else held the same: **+10 %** means 10 % more rentals, **−10 %** means 10 % fewer.
        Switch between the two models with the tabs. Tab 3 compares them directly.
        """),
        mo.ui.tabs({
            "Negative binomial": _model_view(nb_effects, nb_predictions),
            "Poisson": _model_view(poisson_effects, poisson_predictions),
        }),
    ], gap=1)
    return (section_drivers,)


@app.cell
def _(create_miss_plot, mo, nb_predictions):
    ## Partially written by AI
    # Tab 2: where the negative binomial misses most often
    section_hardest = mo.vstack([
        mo.md("""
        ## When is demand hardest to predict?

        Where does the model miss most often? The chart shows in which hours and conditions the real count
        fell outside the range the model expects.
        """),
        create_miss_plot(nb_predictions),
    ], gap=1)
    return (section_hardest,)


@app.cell
def _(
    create_effects_comparison_plot,
    create_performance_plot,
    create_range_plot,
    mo,
    nb_effects,
    nb_model,
    nb_predictions,
    poisson_effects,
    poisson_model,
    poisson_predictions,
    range_df,
):
    ## Partially written by AI
    # Tab 3: effects, ranges and fit of both models
    section_choice = mo.vstack([
        mo.md("""
        ## Does the choice of model matter for planning?

        Both models use the same predictors. They can agree on the effects and still disagree on how much
        the number of rentals varies from hour to hour. That spread decides how many spare bikes are needed.
        """),
        create_effects_comparison_plot(poisson_effects, nb_effects),
        create_range_plot(range_df),
        mo.md("### How well does each model fit?"),
        mo.ui.tabs({
            "Negative binomial": create_performance_plot(nb_model, nb_predictions, "Negative Binomial"),
            "Poisson": create_performance_plot(poisson_model, poisson_predictions, "Poisson"),
        }),
    ], gap=1.5)
    return (section_choice,)


@app.cell
def _(
    bike_features,
    mo,
    nb_effects,
    nb_model,
    nb_predictions,
    poisson_effects,
    poisson_model,
    poisson_predictions,
    range_df,
    target_variable,
):
    ## Partially written by AI
    # Verdict tab: only numbers that the charts and figures in tabs 1 to 3 show, rounded the same way
    def _effect(effects, name):
        # one decimal, like the bar labels of the effect chart in tab 1
        return f"{abs(effects.loc[name, 'change_pct']):.1f} %"

    def _pct(share):
        return f"{share * 100:.0f} %"

    # 1 · Rush hours: the two peaks of the observed line in the time-of-day chart (tab 1)
    _average = bike_features.groupby("Hour")["Rented Bike Count"].mean()
    _morning, _evening = _average.loc[:11].idxmax(), _average.loc[12:].idxmax()

    # 2 · The two labelled bars of the miss chart (tab 2): the worst hour, and rain as the worst condition
    _outside = nb_predictions["pearson_residual"].abs() > 2
    _by_hour = _outside.groupby(nb_predictions["Hour"]).mean()
    _worst = _by_hour.idxmax()
    _rain = bike_features.loc[nb_predictions.index, "is_raining"] == 1

    # 3 · The labels of the range chart and the tiles above the residual charts (tab 3)
    _range = range_df.set_index("model")

    def _span(model):
        return f"{_range.loc[model, '5 %']:,.0f} to {_range.loc[model, '95 %']:,.0f}"

    def _dispersion(model):
        _value = model.pearson_chi2 / model.df_resid
        return f"{_value:,.1f}" if _value < 10 else f"{_value:,.0f}"

    def _mae(predictions):
        return f"{(predictions[target_variable] - predictions['predicted']).abs().mean():,.0f}"

    section_verdict = mo.vstack([
        mo.md("## Final verdict"),
        mo.md(f"""
    **1. Drivers:** Rain, season, temperature and the type of day drive the number of rentals. In the
    negative binomial model, a rainy hour has **{_effect(nb_effects, "is_raining")} fewer** rentals than a dry one, winter
    **{_effect(nb_effects, "Seasons_Winter")} fewer** than autumn, each extra degree brings
    **{_effect(nb_effects, "Temperature")} more**, and a normal weekend day has
    {_effect(nb_effects, "DayType_weekend")} fewer than a normal weekday. Over the day, rentals peak at
    {_morning}:00 and {_evening}:00.

    **2. Prediction errors:** The negative binomial struggles most in the morning rush hour and in rainy
    hours. At {_worst}:00,
    **{_pct(_by_hour[_worst])} of hours** fall outside the model's normal range, where about 5 % would be
    expected if the model fit: the model draws one smooth wave per day and misses the morning peak. Among
    the conditions, rain is the hardest: {_pct(_outside[_rain].mean())} of rainy hours fall outside the
    range. The department should keep its largest buffer of spare bikes for the morning rush hour.

    **3. Model comparison:** The choice of model matters little for the effects: in the comparison chart,
    the two models lie close together for most conditions. For rain, for example, the negative binomial gives
    {_effect(nb_effects, "is_raining")} fewer rentals and Poisson {_effect(poisson_effects, "is_raining")}
    fewer. They differ most for holidays and weekends. On average, both miss the real count by a similar
    amount ({_mae(nb_predictions)} bikes per hour with the negative binomial, {_mae(poisson_predictions)}
    with Poisson). But the choice matters a lot for the uncertainty. At 8:00 on a spring weekday, 9 of 10
    real hours have {_span("Actual Hours")} rentals. The Poisson model expects only {_span("Poisson")}.
    The negative binomial, with {_span("Negative Binomial")}, comes much closer. **Plan spare bikes with
    the negative binomial:** the Poisson model assumes far too little spread and would leave too few
    spare bikes. Its dispersion is {_dispersion(poisson_model)}, where about 1 would fit, while the
    negative binomial reaches {_dispersion(nb_model)}.

    **Limitations**

    - Even the negative binomial is too low in the morning rush hour: for 8:00 on a spring weekday, its
      range ends at {_range.loc["Negative Binomial", "95 %"]:,.0f} rentals, while real hours reach
      {_range.loc["Actual Hours", "95 %"]:,.0f}.
    - Rentals are not demand. When a station is empty, nobody can rent a bike there, so in busy hours the
      real demand may be higher than the counts.
    - One year, one city, no stations: the data cannot tell which stations need more bikes, or whether
      the patterns repeat in other years.
    """),
    ], gap=0.5)
    return (section_verdict,)


@app.cell
def _(bike_features, df, mo, nb_model, poisson_model):
    ## Partially written by AI
    # Details tab: background for statisticians
    _about = mo.md(f"""
    - **Data:** [Seoul Bike Sharing Demand](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand)
      from the UCI Machine Learning Repository: rentals per hour for the whole city.
    - **Hours used:** {len(bike_features):,} of {len(df):,}. Hours in which the system was switched off
      are left out, because nobody could rent a bike then.
    - **Models:** Poisson and negative binomial GLMs with the same predictors. The hour of the day enters
      as one smooth daily wave (sine and cosine). Dew point is not used, because it carries almost the
      same information as temperature.
    - **α** of the negative binomial is estimated by maximum likelihood first: α = {nb_model.model.family.alpha:.2f}.
    """)
    section_details = mo.vstack([
        mo.md("## About the data and the models"),
        _about,
        mo.accordion({
            "Full statsmodels output": mo.ui.tabs({
                "Negative binomial": mo.plain_text(nb_model.summary().as_text()),
                "Poisson": mo.plain_text(poisson_model.summary().as_text()),
            }),
        }),
    ], gap=0.75)
    return (section_details,)


@app.cell
def _():
    ## Partially written by AI
    # ---- From here on: data preparation, models and chart functions. They show nothing in the app. ----
    return


@app.cell
def _(df):
    # Create a copy of the original dataset
    bike_clean = df.copy()

    # Check the number of rows before cleaning
    rows_before = len(bike_clean)

    # Remove rows where the bike system was not functioning
    bike_clean = bike_clean[
        bike_clean["Functioning Day"] == "Yes"
    ].copy()

    # Check the number of rows after cleaning
    rows_after = len(bike_clean)

    # 295 rows removed
    return (bike_clean,)


@app.cell
def _(bike_clean, np, pd):
    # Create a separate dataset for feature engineering
    bike_features = bike_clean.copy()

    # Convert Date from string to datetime
    bike_features["Date"] = pd.to_datetime(
        bike_features["Date"],
        format="%d/%m/%Y"
    )

    # Extract weekday
    bike_features["DayOfWeek"] = bike_features["Date"].dt.day_name()
    bike_features["weekday"] = bike_features["Date"].dt.day_of_week + 1


    # Create weekday/weekend + holiday or no holiday like in drill
    _is_weekday = bike_features["weekday"].between(1, 5)
    _is_holiday = bike_features["Holiday"] == "Holiday"

    bike_features["DayType"] = np.select(
        [_is_weekday & _is_holiday,
        _is_weekday & ~_is_holiday,
        ~_is_weekday & _is_holiday,
        ~_is_weekday & ~_is_holiday],
        ["weekday_holiday" , "weekday", "weekend_holiday", "weekend"], default="other"
    )

    # Extract month
    bike_features["Month"] = bike_features["Date"].dt.month

    # Create cyclical hour features
    bike_features["Hour_sin"] = np.sin(
        2 * np.pi * bike_features["Hour"] / 24
    )

    bike_features["Hour_cos"] = np.cos(
        2 * np.pi * bike_features["Hour"] / 24
    )

    bike_features["is_raining"] = np.where(
        bike_features["Rainfall"] > 0,
        1, 0
    )
    return (bike_features,)


@app.cell
def _(bike_features, pd):
    # Define categorical variables and their reference categories
    _data = bike_features.copy()
    _data["Seasons"] = pd.Categorical(
        _data["Seasons"],
        categories=["Autumn", "Spring", "Summer", "Winter"]
    )

    _data["DayType"] = pd.Categorical(
        _data["DayType"],
        categories=["weekday", "weekend_holiday", "weekend", "weekday_holiday"]
    )

    # Create dummy variables
    bike_model_data = pd.get_dummies(
        _data,
        columns=["Seasons", "DayType"],
        drop_first=True,
        dtype=int
    )
    return (bike_model_data,)


@app.cell
def _(bike_model_data):
    # Define target variable
    target_variable = "Rented Bike Count"

    # Define predictors
    predictors = [
        "Hour_sin",
        "Hour_cos",
        "Temperature",
        "Humidity",
        "Wind speed",
        "Visibility",
        "Solar Radiation",
        "Rainfall",
        "Snowfall",
        "Seasons_Spring",
        "Seasons_Summer",
        "Seasons_Winter",
        "DayType_weekend_holiday",
        "DayType_weekend",
        "DayType_weekday_holiday",
        "is_raining"
    ]

    # Create final modelling dataset
    modelling_data = bike_model_data[
        [target_variable] + predictors + ["Hour"]
    ].copy()
    return modelling_data, predictors, target_variable


@app.cell
def _():

    model_colors = {
        "more": "#257de0",
        "fewer": "#f47230",
        "ink": "#191919",
        "muted": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
    }

    model_labels = {
        "Temperature": "Temperature (+1 °C)",
        "Humidity": "Humidity (+1 %)",
        "Wind speed": "Wind speed (+1 m/s)",
        "Visibility": "Visibility (+10 m)",
        "Solar Radiation": "Solar radiation (+1 MJ/m²)",
        "Rainfall": "Rainfall (+1 mm)",
        "Snowfall": "Snowfall (+1 cm)",
        "Seasons_Spring": "Spring (vs Autumn)",
        "Seasons_Summer": "Summer (vs Autumn)",
        "Seasons_Winter": "Winter (vs Autumn)",
        "DayType_weekend_holiday" : "Weekend Holiday (vs normal Weekday)",
        "DayType_weekend" : "Weekend (vs normal Weekday)",
        "DayType_weekday_holiday" : "Weekday Holiday (vs normal Weekday)",
        "is_raining" : "Raining (Yes or No)"

    }

    def model_style(chart):
        return (
            chart.configure(background="#ffffff", font="Helvetica, Arial, sans-serif")
            .configure_view(stroke=None)
            .configure_axis(
                gridColor=model_colors["grid"],
                domainColor=model_colors["axis"],
                tickColor=model_colors["axis"],
                labelColor=model_colors["muted"],
                titleColor=model_colors["muted"],
                labelFontSize=12,
                titleFontSize=12,
                titleFontWeight="normal",
            )
            .configure_title(
                color=model_colors["ink"],
                fontSize=15,
                subtitleColor=model_colors["muted"],
                subtitleFontSize=12,
                anchor="start",
                offset=12,
            )
            .configure_legend(
                labelColor=model_colors["muted"],
                labelFontSize=12,
                titleColor=model_colors["muted"],
                orient="top",
                symbolStrokeWidth=2,
            )
        )

    return model_colors, model_labels, model_style


@app.cell
def _(np, pd, sm):
    # GLM on the predictors (Poisson unless another family is given)
    def glm_model(data, predictor_columns, target_variable, family="poisson"): # or nb
        X = sm.add_constant(data[predictor_columns])
        y = data[target_variable]

        if family == "poisson":
            family = sm.families.Poisson()

        elif family == "nb":
            pois_model = sm.GLM(y, X, family=sm.families.Poisson()).fit()

            _start = np.append(pois_model.params.values, 0.5)   # Poisson-Koeffizienten + Startwert für α

            alpha_fit = sm.NegativeBinomial(y, X).fit(
                start_params=_start, method="nm", maxiter=5000)

            alpha_hat = alpha_fit.params["alpha"]

            family = sm.families.NegativeBinomial(alpha=alpha_hat)

        return sm.GLM(y, X, family=family).fit()



    #Coefficient / multiplier table
    def create_effect_table(model):
        effects = pd.DataFrame({
            "coefficient": model.params,
            "multiplier": np.exp(model.params),
            "change_pct": (np.exp(model.params) - 1) * 100,
        }).drop(index="const")

        effects["effect"] = np.where(
            effects["change_pct"] > 0, "increases", "decreases"
        )
        return effects.sort_values("change_pct")

    return create_effect_table, glm_model


@app.cell
def _(
    create_effect_table,
    glm_model,
    modelling_data,
    predictors,
    target_variable,
):
    ## Partially written by AI
    # Poisson GLM on the predictors
    poisson_model = glm_model(modelling_data, predictors, target_variable, family="poisson")
    poisson_effects = create_effect_table(poisson_model)

    return poisson_effects, poisson_model


@app.cell
def _(
    create_effect_table,
    glm_model,
    modelling_data,
    predictors,
    target_variable,
):
    ## Partially written by AI
    # Negative binomial GLM on the same predictors (glm_model estimates alpha first)
    nb_model = glm_model(modelling_data, predictors, target_variable, family="nb")
    nb_effects = create_effect_table(nb_model)

    return nb_effects, nb_model


@app.cell
def _(
    alt,
    bike_model_data,
    mo,
    model_colors,
    model_style,
    modelling_data,
    target_variable,
):
    def create_predictions(model):
        ##Predicted rental counts next to the observed counts
        predictions = modelling_data[[target_variable]].copy()
        predictions["predicted"] = model.fittedvalues.round(0)
        predictions["pearson_residual"] = model.resid_pearson
        predictions.insert(0, "Hour", bike_model_data.loc[predictions.index, "Hour"])
        predictions.insert(0, "Date", bike_model_data.loc[predictions.index, "Date"].dt.strftime("%Y-%m-%d"))
        return predictions

    def create_hour_plot(predictions):
        ##Average observed vs predicted rentals for each hour of the day
        by_hour = (
            predictions
            .groupby("Hour", as_index=False)
            .agg(Observed=(target_variable, "mean"), Predicted=("predicted", "mean"))
        )
        _long = by_hour.melt("Hour", var_name="series", value_name="rentals")

        _lines = alt.Chart(_long).mark_line(strokeWidth=2.5).encode(
            x=alt.X("Hour:O", title="Hour of the day", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("rentals:Q", title="Average rentals per hour"),
            color=alt.Color(
                "series:N",
                title=None,
                scale=alt.Scale(
                    domain=["Observed", "Predicted"],
                    range=[model_colors["more"], model_colors["fewer"]],
                ),
            ),
            strokeDash=alt.StrokeDash(
                "series:N",
                title=None,
                scale=alt.Scale(domain=["Observed", "Predicted"], range=[[1, 0], [6, 4]]),
            ),
        )
        _points = _lines.mark_point(filled=True, size=45, opacity=1).encode(
            tooltip=[
                alt.Tooltip("Hour:O", title="Hour"),
                alt.Tooltip("series:N", title="Series"),
                alt.Tooltip("rentals:Q", title="Average rentals", format=",.0f"),
            ],
        )
        hour_chart = (_lines + _points).properties(
            width=620,
            height=300,
            title=alt.Title(
                "Predicted vs observed rentals through the day",
                ## Partially written by AI
                subtitle="Average over all days. The model can only draw one smooth wave per day.",
            ),
        )

        ## Partially written by AI
        # Hours where the model misses the daily pattern the most, in plain words
        _hour = by_hour.set_index("Hour")
        _ratio = _hour["Observed"] / _hour["Predicted"]
        _under, _over = _ratio.idxmax(), _ratio.idxmin()
        _hour_text = mo.md(f"""
        The city has two rush hours, but the model can only draw one smooth wave per day.
        At **{_under}:00** people rent **{_hour.loc[_under, "Observed"]:,.0f}** bikes on average,
        while the model expects only **{_hour.loc[_under, "Predicted"]:,.0f}**.
        At **{_over}:00** it expects **{_hour.loc[_over, "Predicted"]:,.0f}** instead of
        **{_hour.loc[_over, "Observed"]:,.0f}**.
        """)

        return mo.vstack([
            model_style(hour_chart),
            _hour_text,
        ], gap=1.5)

    return create_hour_plot, create_predictions


@app.cell
def _(create_predictions, poisson_model):
    ## Partially written by AI
    poisson_predictions = create_predictions(poisson_model)
    return (poisson_predictions,)


@app.cell
def _(create_predictions, nb_model):
    ## Partially written by AI
    nb_predictions = create_predictions(nb_model)
    return (nb_predictions,)


@app.cell
def _(alt, bike_model_data, mo, model_colors, model_labels, model_style, np):
    ## Partially written by AI
    # Plain-language summary for the planners; the numbers come from the model above
    def _pct(value):
        return f"{abs(value):.0f} % {'more' if value > 0 else 'fewer'}"

    def create_effect_plot(effects):
        ##Chart: one bar per condition (Hour_sin / Hour_cos only make sense together, see the hour chart)
        _plot = (
            effects
            .drop(index=["Hour_sin", "Hour_cos"], errors="ignore")
            .reset_index(names="predictor")
        )
        _plot["label"] = _plot["predictor"].map(lambda p: model_labels.get(p, p))
        _plot["direction"] = np.where(_plot["change_pct"] > 0, "More rentals", "Fewer rentals")
        _plot["value_text"] = _plot["change_pct"].map(lambda v: f"{v:+.1f} %")

        _low = min(-10, _plot["change_pct"].min() - 18)
        _high = max(10, _plot["change_pct"].max() + 18)

        _base = alt.Chart(_plot).encode(
            y=alt.Y(
                "label:N",
                sort=_plot.sort_values("change_pct", ascending=False)["label"].tolist(),
                title=None,
                axis=alt.Axis(labelLimit=260, labelColor=model_colors["ink"], ticks=False, domain=False),
            ),
            x=alt.X(
                "change_pct:Q",
                title="Change in hourly rentals (%)",
                scale=alt.Scale(domain=[_low, _high], nice=False),
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Condition"),
                alt.Tooltip("change_pct:Q", title="Change (%)", format="+.1f"),
                alt.Tooltip("multiplier:Q", title="Multiplier", format=".3f"),
            ],
        )
        _color = alt.Color(
            "direction:N",
            title=None,
            scale=alt.Scale(
                domain=["More rentals", "Fewer rentals"],
                range=[model_colors["more"], model_colors["fewer"]],
            ),
        )
        _positive = alt.datum.change_pct > 0
        _bars_up = _base.transform_filter(_positive).mark_bar(
            height=16, cornerRadiusTopRight=4, cornerRadiusBottomRight=4
        ).encode(color=_color)
        _bars_down = _base.transform_filter(~_positive).mark_bar(
            height=16, cornerRadiusTopLeft=4, cornerRadiusBottomLeft=4
        ).encode(color=_color)
        _text_up = _base.transform_filter(_positive).mark_text(
            align="left", dx=5, color=model_colors["ink"], fontSize=12
        ).encode(text="value_text:N")
        _text_down = _base.transform_filter(~_positive).mark_text(
            align="right", dx=-5, color=model_colors["ink"], fontSize=12
        ).encode(text="value_text:N")
        _zero = alt.Chart().mark_rule(color=model_colors["muted"]).encode(x=alt.datum(0))

        effects_chart = (
            _bars_up + _bars_down + _text_up + _text_down + _zero
        ).properties(
            width=560,
            height=alt.Step(26),
            title=alt.Title(
                "Which conditions raise or lower bike rentals?",
                subtitle="Change in expected rentals per one unit, or compared with the reference group",
            ),
        )

        _change = effects["change_pct"]
        _weekend_holiday_days = bike_model_data.loc[
            bike_model_data["DayType_weekend_holiday"] == 1, "Date"
        ].nunique()
        _summary = mo.md(f"""
        **In plain words**, for an hour that is otherwise the same:

        - **Rain:** when it rains, the model expects **{_pct(_change["is_raining"])}** rentals than in a dry hour, and each extra mm of rain **{_pct(_change["Rainfall"])}** on top.
        - **Temperature:** each extra degree brings **{_pct(_change["Temperature"])}** rentals.
        - **Season:** winter has **{_pct(_change["Seasons_Winter"])}** rentals than autumn, at the same temperature and weather.
        - **Type of day:** a normal weekend day has **{_pct(_change["DayType_weekend"])}** rentals than a normal weekday, a holiday on a weekday **{_pct(_change["DayType_weekday_holiday"])}**.
        - The effect of a **holiday on a weekend** ({_pct(_change["DayType_weekend_holiday"])}) rests on only {_weekend_holiday_days} days, so it is uncertain.
        """)

        ## Partially written by AI
        # Exact numbers in a collapsed table, without Hour_sin / Hour_cos (see the hour chart)
        _table = (
            _plot.sort_values("change_pct", ascending=False)
            [["label", "change_pct", "multiplier"]]
            .rename(columns={
                "label": "Condition",
                "change_pct": "Change in rentals (%)",
                "multiplier": "Multiplier",
            })
            .round({"Change in rentals (%)": 1, "Multiplier": 3})
            .reset_index(drop=True)
        )

        return (mo.vstack([
            model_style(effects_chart),
            _summary,
            mo.accordion({
                "Exact numbers for each condition": mo.ui.table(
                    _table,
                    selection=None,
                    pagination=False,
                    show_column_summaries=False,
                )
            }),
        ], gap=1.5))

    return (create_effect_plot,)


@app.cell
def _(alt, mo, model_colors, model_style, np, target_variable):
    ## Partially written by AI
    def create_performance_plot(model, predictions, model_name):
        #model performance and residuals
        deviance_explained = 1 - model.deviance / model.null_deviance
        dispersion = model.pearson_chi2 / model.df_resid
        mae = np.mean(np.abs(
            predictions[target_variable] - predictions["predicted"]
        ))
        share_outside = np.mean(np.abs(predictions["pearson_residual"]) > 2)


        ##a few hours have huge residuals, so the y-axis is cut at -50 and 50
        _outside = int((predictions["pearson_residual"].abs() > 50).sum())
        _sample = predictions.sample(3000, random_state=42)
        _points = alt.Chart(_sample).mark_circle(
            size=14, opacity=0.35, clip=True, color=model_colors["more"]
        ).encode(
            x=alt.X("predicted:Q", title="Predicted rentals"),
            y=alt.Y(
                "pearson_residual:Q",
                title="Pearson residual",
                scale=alt.Scale(domain=[-50, 50]),
            ),
            tooltip=[
                alt.Tooltip("Date:T", title="Date"),
                alt.Tooltip("Hour:O", title="Hour"),
                alt.Tooltip(f"{target_variable}:Q", title="Observed", format=",.0f"),
                alt.Tooltip("predicted:Q", title="Predicted", format=",.0f"),
                alt.Tooltip("pearson_residual:Q", title="Pearson residual", format=".1f"),
            ],
        )
        _band = alt.Chart().mark_rule(color=model_colors["muted"], strokeDash=[4, 4]).encode(
            y=alt.datum(2)
        ) + alt.Chart().mark_rule(color=model_colors["muted"], strokeDash=[4, 4]).encode(
            y=alt.datum(-2)
        )
        _zero = alt.Chart().mark_rule(color=model_colors["ink"]).encode(y=alt.datum(0))
        residual_chart = (_points + _band + _zero).properties(
            width=620,
            height=300,
            title=alt.Title(
                "Pearson residuals vs predicted rentals",
                subtitle=(
                    f"Sample of 3,000 hours. Dashed lines: ±2, where most points should be "
                    f"if {model_name} fits. {_outside} hours lie beyond ±50 and are cut off."
                ),
            ),
        )

        return mo.vstack([
            mo.hstack([
                mo.stat(
                    value=f"{deviance_explained * 100:.0f} %",
                    label="Deviance explained",
                    caption="share of the variation the model accounts for",
                    bordered=True,
                ),
                mo.stat(
                    value=f"{mae:,.0f} bikes",
                    label="Average error (MAE)",
                    caption="per hour, observed vs predicted",
                    bordered=True,
                ),
                mo.stat(
                    value=f"{dispersion:,.1f}" if dispersion < 10 else f"{dispersion:,.0f}",
                    label="Dispersion",
                    caption=f"Pearson χ² / df, {model_name} assumes about 1",
                    bordered=True,
                ),
                mo.stat(
                    value=f"{share_outside * 100:.0f} %",
                    label="Hours outside ±2",
                    caption="Pearson residuals, about 5 % expected",
                    bordered=True,
                ),
            ], widths="equal", gap=1, wrap=True),
            model_style(residual_chart),
        ], gap=1.5)

    return (create_performance_plot,)


@app.cell
def _(alt, mo, model_colors, model_labels, model_style, pd):
    ## Partially written by AI

    def create_effects_comparison_plot(pois_effects, nb_effects):
        effects = (
            pd.concat([
                pois_effects.assign(model="Poisson"),
                nb_effects.assign(model="Negative Binomial"),
            ])
            .drop(index=["Hour_sin", "Hour_cos"], errors="ignore")
            .rename(model_labels)
            .reset_index(names="Category")
        )

        order = (
            effects[effects["model"] == "Negative Binomial"]
            .sort_values("change_pct", ascending=False)["Category"]
            .tolist()
        )

        models = ["Poisson", "Negative Binomial"]

        base = alt.Chart(effects).encode(
            x=alt.X("change_pct:Q", title="Change in hourly rentals (%)"),
            y=alt.Y(
                "Category:N",
                sort=order,
                title=None,
                axis=alt.Axis(labelLimit=260, labelColor=model_colors["ink"], ticks=False, domain=False),
            ),
        )
        zero = alt.Chart().mark_rule(color=model_colors["muted"]).encode(x=alt.datum(0))

        line = base.mark_line(color=model_colors["axis"], strokeWidth=2).encode(detail="Category:N")

        points = base.mark_point(size=110, filled=True, opacity=1, stroke="#ffffff", strokeWidth=2).encode(
            color=alt.Color("model:N", title=None, scale=alt.Scale(domain=models, range=["#008a17", "#6a4ce2"])),
            shape=alt.Shape("model:N", title=None, scale=alt.Scale(domain=models, range=["circle", "square"])),
            tooltip=[
                alt.Tooltip("Category:N", title="Condition"),
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip("change_pct:Q", title="Change (%)", format="+.1f"),
            ],
        )
        comparison_chart = (zero + line + points).properties(
            width=560,
            height=alt.Step(26),
            title=alt.Title(
                "Do both models agree on the effects?",
                subtitle="Change in expected rentals per one unit, or compared with the reference group",
            ),
        )

        wide = effects.pivot(index="Category", columns="model", values="change_pct").rename_axis(columns=None)[models]
        diff = wide["Negative Binomial"] - wide["Poisson"]
        close = int((diff.abs() < 5).sum())
        biggest = "\n".join(
            f"- **{c}:** {wide.loc[c, 'Poisson']:+.0f} % with Poisson, "
            f"{wide.loc[c, 'Negative Binomial']:+.0f} % with the negative binomial"
            for c in diff.abs().nlargest(3).index
        )
        summary = mo.md(
            f"**In plain words:** for {close} of {len(diff)} conditions the two models are less than "
            f"5 percentage points apart. They differ most here:\n\n{biggest}"
        )

        # Exact numbers in a collapsed table
        table = (
            wide.assign(difference=diff)
            .reindex(order)
            .reset_index()
            .rename(columns={
                "Category": "Condition",
                "Poisson": "Poisson (%)",
                "Negative Binomial": "Negative binomial (%)",
                "difference": "Difference (percentage points)",
            })
            .round(1)
        )

        return mo.vstack([
            mo.md("### Do the effects change?"),
            model_style(comparison_chart),
            summary,
            mo.accordion({
                "Exact numbers for both models": mo.ui.table(
                    table, selection=None, pagination=False, show_column_summaries=False
                )
            }),
        ], gap=1.5)

    return (create_effects_comparison_plot,)


@app.cell
def _(modelling_data, nb_model, np, pd, poisson_model, sm):
    def create_range_nums(predictor_cols):

        _X = modelling_data.copy()
        _X = _X[(_X["Seasons_Spring"]==1) & (_X["Hour"]==8) & (_X["DayType_weekend"]==0) & (_X["DayType_weekend_holiday"]==0) &(_X["DayType_weekday_holiday"]==0)]
        _X_pred = _X[predictor_cols]
        _X_pred = sm.add_constant(_X_pred, has_constant="add")


        lam_pois = poisson_model.predict(_X_pred).median()
        lam_nb = nb_model.predict(_X_pred).median()
        alpha = nb_model.model.family.alpha

        rng = np.random.default_rng(1)
        poisson_draws = rng.poisson(lam_pois, size=10_000)
        nb_draws = rng.negative_binomial(n=1 / alpha, p=1 / (1 + alpha * lam_nb), size=10_000)



        actual_range = pd.DataFrame(np.percentile(_X["Rented Bike Count"], [5, 50, 95]).reshape(1, 3), columns=["5 %", "50 %", "95 %"])
        actual_range["model"] = "Actual Hours"

        poisson_range = pd.DataFrame(np.percentile(poisson_draws, [5, 50, 95]).reshape(1, 3), columns=["5 %", "50 %", "95 %"])
        poisson_range["model"] = "Poisson"

        nb_range = pd.DataFrame(np.percentile(nb_draws, [5, 50, 95]).reshape(1, 3), columns=["5 %", "50 %", "95 %"])
        nb_range["model"] = "Negative Binomial"

        return pd.concat([actual_range, nb_range, poisson_range]).reset_index(drop=True)

    return (create_range_nums,)


@app.cell
def _(create_range_nums, predictors):
    ## Partially written by AI
    range_df = create_range_nums(predictors)
    return (range_df,)


@app.cell
def _(alt, mo, model_colors, model_style):
    ## Partially written by AI
    def create_range_plot(df):
        # Same colors as the comparison chart; the actual hours are the gray yardstick
        models = ["Actual Hours", "Poisson", "Negative Binomial"]
        color = alt.Color(
            "model:N",
            legend=None,
            scale=alt.Scale(domain=models, range=["#8c8c8c", "#008a17", "#6a4ce2"]),
        )
        tooltip = [
            alt.Tooltip("model:N", title="Source"),
            alt.Tooltip("50 %:Q", title="Median", format=",.0f"),
            alt.Tooltip("5 %:Q", title="5th percentile", format=",.0f"),
            alt.Tooltip("95 %:Q", title="95th percentile", format=",.0f"),
        ]
        x_title = "Rentals per hour"

        base = alt.Chart(df).encode(
            y=alt.Y(
                "model:N",
                sort=models,
                title=None,
                axis=alt.Axis(labelLimit=260, labelColor=model_colors["ink"], labelPadding=12, ticks=False, domain=False),
            ),
        )

        # Light band from the 5th to the 95th percentile: where 9 of 10 hours fall
        band = base.mark_bar(height=12, cornerRadius=4, opacity=0.3).encode(
            x=alt.X(
                "5 %:Q",
                title=x_title,
                scale=alt.Scale(zero=True),
                axis=alt.Axis(format=",.0f", tickCount=5),
            ),
            x2="95 %:Q",
            color=color,
            tooltip=tooltip,
        )

        # Median as a solid dot on top of the light band, with a white ring
        dot = base.mark_point(filled=True, size=150, opacity=1, stroke="#ffffff", strokeWidth=2).encode(
            x=alt.X("50 %:Q", title=x_title),
            color=color,
            tooltip=tooltip,
        )

        # Both ends as numbers, in text color
        low = base.mark_text(align="right", dx=-8, fontSize=12, color=model_colors["ink"]).encode(
            x=alt.X("5 %:Q", title=x_title),
            text=alt.Text("5 %:Q", format=",.0f"),
        )
        high = base.mark_text(align="left", dx=8, fontSize=12, color=model_colors["ink"]).encode(
            x=alt.X("95 %:Q", title=x_title),
            text=alt.Text("95 %:Q", format=",.0f"),
        )

        range_chart = (band + dot + low + high).properties(
            width=560,
            height=alt.Step(44),
            title=alt.Title(
                "How many rentals at 8:00 on a spring weekday?",
                subtitle="Bar: where 9 of 10 hours fall (5th to 95th percentile) · Dot: median",
            ),
        )

        _text = mo.md(f"""
    - **Actual spread**: At 8:00 on a spring weekday, the number of rentals varies a lot, from **{df.loc[df["model"] == "Actual Hours", "5 %"].iloc[0]:,.0f}** to **{df.loc[df["model"] == "Actual Hours", "95 %"].iloc[0]:,.0f}**.

    - **Poisson**: expects almost the same number every time. **{df.loc[df["model"] == "Poisson", "5 %"].iloc[0]:,.0f} to {df.loc[df["model"] == "Poisson", "95 %"].iloc[0]:,.0f}**. That is far too narrow and planning with it would leave too few spare bikes.
    - **Negative binomial**: allows much more spread. **{df.loc[df["model"] == "Negative Binomial", "5 %"].iloc[0]:,.0f} to {df.loc[df["model"] == "Negative Binomial", "95 %"].iloc[0]:,.0f}**. It describes the uncertainty much better.
    But even the negative binomial model cannot capture the entire spread.

    Real hours also differ in weather, which makes their range a bit wider than a model's.
    """)

        return mo.vstack([
            mo.md("### How wide is the range of plausible counts?"),
            model_style(range_chart),
            _text,
        ], gap=1.5)

    return (create_range_plot,)


@app.cell
def _(alt, bike_features, mo, model_colors, model_style, pd):
    ## Partially written by AI

    def create_miss_plot(predictions):
        outside = predictions["pearson_residual"].abs() > 2
        expected = 0.05 
        conditions = bike_features.loc[predictions.index, ["is_raining", "DayType"]]

        def pct(share):
            return f"{share * 100:.0f} %"

        # Share per hour of the day
        by_hour = (
            outside.groupby(predictions["Hour"])
            .agg(share="mean", hours="size")
            .reset_index()
            .assign(share_pct=lambda d: d["share"] * 100, is_top=lambda d: d["share"] == d["share"].max())
        )

        # Share per condition: rain and type of day (both holiday types together)
        rain = conditions["is_raining"].map({0: "Dry", 1: "Rain"})
        day_type = (
            conditions["DayType"]
            .replace({"weekday_holiday": "Holiday", "weekend_holiday": "Holiday"})
            .str.capitalize()
        )
        by_condition = (
            pd.concat([
                outside.groupby(rain).agg(share="mean", hours="size"),
                outside.groupby(day_type).agg(share="mean", hours="size"),
            ])
            .rename_axis("Condition")
            .reset_index()
            .assign(share_pct=lambda d: d["share"] * 100, is_top=lambda d: d["share"] == d["share"].max())
        )

        # Both panels share one y scale, with a little room for the labels on top
        y_scale = alt.Scale(domain=[0, max(by_hour["share"].max(), by_condition["share"].max()) * 1.15])
        tooltip = [
            alt.Tooltip("share_pct:Q", title="Outside normal range (%)", format=".1f"),
            alt.Tooltip("hours:Q", title="Hours", format=","),
        ]
        bar_style = dict(color="#6a4ce2", cornerRadiusTopLeft=4, cornerRadiusTopRight=4)  # negative binomial violet
        label_style = dict(baseline="bottom", dy=-4, fontSize=12, color=model_colors["ink"])
        label_text = "replace(format(datum.share, '.0%'), '%', ' %')"  # 53 % with a space, like the other charts
        hour_width, condition_width = 390, 280  # together about as wide as the dashboard column
        expected_df = pd.DataFrame({"share": [expected]})
        expected_line = alt.Chart(expected_df).mark_rule(color=model_colors["muted"], strokeDash=[4, 3]).encode(
            y=alt.datum(expected)
        )

        # Left: by hour of the day
        hour_base = alt.Chart(by_hour).encode(
            x=alt.X("Hour:O", title="Hour of the day", axis=alt.Axis(labelAngle=0), scale=alt.Scale(paddingInner=0.2)),
            y=alt.Y(
                "share:Q",
                title="Hours outside the model's normal range",
                scale=y_scale,
                axis=alt.Axis(format="%", tickCount=5, labelExpr="replace(datum.label, '%', ' %')"),
            ),
        )
        hour_chart = (
            hour_base.mark_bar(**bar_style).encode(tooltip=[alt.Tooltip("Hour:O", title="Hour")] + tooltip)
            + hour_base.mark_text(**label_style)  # only the highest bar gets a number, so labels never collide
            .encode(text="label:N")
            .transform_filter(alt.datum.is_top)
            .transform_calculate(label=label_text)
            + expected_line
            + alt.Chart(expected_df)
            .mark_text(align="right", baseline="bottom", dy=-4, fontSize=11, color=model_colors["muted"])
            .encode(x=alt.value(hour_width), y=alt.datum(expected), text=alt.value("about 5 % expected if the model fits"))
        ).properties(width=hour_width, height=220)

        # Right: by condition, same scale, y labels hidden
        condition_base = alt.Chart(by_condition).encode(
            x=alt.X(
                "Condition:N",
                sort=["Dry", "Rain", "Weekday", "Weekend", "Holiday"],
                title="Condition",
                axis=alt.Axis(labelAngle=0),
                scale=alt.Scale(paddingInner=0.35),
            ),
            y=alt.Y("share:Q", scale=y_scale, axis=alt.Axis(labels=False, ticks=False, domain=False, title=None)),
        )
        condition_chart = (
            condition_base.mark_bar(**bar_style).encode(tooltip=[alt.Tooltip("Condition:N")] + tooltip)
            + condition_base.mark_text(**label_style)
            .encode(text="label:N")
            .transform_filter(alt.datum.is_top)
            .transform_calculate(label=label_text)
            + expected_line
        ).properties(width=condition_width, height=220)

        miss_chart = (
            alt.hconcat(hour_chart, condition_chart, spacing=28)
            .resolve_scale(y="shared")
            .properties(
                title=alt.Title(
                    "When does the model miss most?",
                    subtitle=[
                        "Share of hours in which the real count fell outside the model's normal range",
                        "(negative binomial, Pearson residual beyond ±2)",
                    ],
                )
            )
        )

        # Plain-language summary, computed from the numbers above
        worst = by_hour.loc[by_hour["share"].idxmax()]
        at_worst = predictions["Hour"] == worst["Hour"]
        share = by_condition.set_index("Condition")["share"]

        summary = mo.md(
            f"If the model fit everywhere, about {pct(expected)} of hours would fall outside its "
            f"normal range. At **{worst['Hour']:.0f}:00** it is **{pct(worst['share'])}**. "
            f"Rainy hours: **{pct(share['Rain'])}**, dry hours: {pct(share['Dry'])}. "
            "In absolute numbers, busy hours are always the most uncertain, because the negative binomial's "
            "spread grows with the expected count."
        )

        return mo.vstack([
            model_style(miss_chart),
            summary,
        ], gap=1.5)

    return (create_miss_plot,)


if __name__ == "__main__":
    app.run()
