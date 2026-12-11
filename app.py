"""Rossmann Sales Forecaster - Streamlit app.

Run locally:   streamlit run app.py
"""
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

from src.features import FEATURES, build_features, rmspe

ROOT = Path(__file__).parent
MOD, RES, FIG = ROOT / "models", ROOT / "results", ROOT / "figures"
PROMO_REF_MONDAY = pd.Timestamp("2015-07-27")  # last promo week in the data; promos alternate weekly
Z = {"90%": 1.28, "95%": 1.65, "99%": 2.33}
TYPE_NAME = {0: "a", 1: "b", 2: "c", 3: "d"}
ASSORT_NAME = {0: "basic", 1: "extra", 2: "extended"}

st.set_page_config(page_title="Rossmann Sales Forecaster", page_icon="📈", layout="wide")


# ------------------------------------------------------------------ loading
@st.cache_resource
def load_model():
    b = xgb.Booster()
    b.load_model(MOD / "xgboost.ubj")
    return b


@st.cache_data
def load_tables():
    store_c = pd.read_csv(MOD / "store_clean.csv")
    store_c["PromoInterval"] = store_c["PromoInterval"].fillna("")
    stats = pd.read_csv(MOD / "store_stats.csv")
    dow = pd.read_csv(MOD / "store_dow_stats.csv")
    recent = pd.read_csv(MOD / "recent_sales.csv", parse_dates=["Date"], dtype={"StateHoliday": str})
    new = pd.read_csv(MOD / "sample_new_data.csv", parse_dates=["Date"], dtype={"StateHoliday": str})
    recent = recent[recent.Date < new.Date.min()]
    history = pd.concat([recent, new[recent.columns]]).sort_values(["Store", "Date"]).reset_index(drop=True)
    meta = json.load(open(MOD / "meta.json"))
    return store_c, stats, dow, history, meta


def model():
    return st.session_state.get("model", load_model())


store_c, stats, dow_stats, history, meta = load_tables()
sunday_stores = set(history[(history.Date.dt.dayofweek == 6) & (history.Open == 1)].Store)
ERR = meta["xgb_test_rmspe"]


def correction(stores):
    """Per-store level correction (log scale) learned in the 'Update model' tab, 0 if none."""
    corr = st.session_state.get("corr")
    if corr is None:
        return np.zeros(len(stores))
    return pd.Series(stores).map(corr).fillna(0.0).values


def predict(rows):
    """rows: Store, Date, Promo, StateHoliday, SchoolHoliday, Open -> sales forecast."""
    df = build_features(rows, store_c, stats, dow_stats)
    pred = np.expm1(model().predict(xgb.DMatrix(df[FEATURES]))) * np.exp(correction(rows["Store"].values))
    return np.where(rows["Open"].values == 1, pred, 0.0), df


def is_updated():
    return "model" in st.session_state or "corr" in st.session_state


def is_promo_week(d):
    monday = d - pd.Timedelta(days=d.dayofweek)
    return ((monday - PROMO_REF_MONDAY).days // 7) % 2 == 0


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("📈 Rossmann Sales Forecaster")
    st.caption("ML Course Project - Retail Sales Forecasting for Smarter Inventory Planning")
    st.markdown(
        f"""
**Model in use:** XGBoost{" (updated in this session)" if is_updated() else ""}

**Test error (last 6 weeks, unseen):** RMSPE = {ERR:.3f}

**Trained on:** 1,115 stores, Jan 2013 - {meta['train_end']}
"""
    )
    st.info("Use the tabs to forecast a store, score a CSV, compare the 5 models, or update the model with new data.")

tab_f, tab_b, tab_c, tab_u, tab_e = st.tabs(
    ["🔮 Forecast a store", "📄 Batch forecast (CSV)", "📊 Model comparison", "🔁 Update model with new data", "🔎 Data insights"]
)

# ------------------------------------------------------------------ tab 1
with tab_f:
    c1, c2, c3 = st.columns([1, 1, 1])
    store_id = c1.number_input("Store number (1 - 1115)", 1, 1115, 262)
    start = c2.date_input("Forecast start date", pd.Timestamp("2015-08-01"))
    n_days = c3.slider("Number of days", 7, 42, 28)

    info = store_c[store_c.Store == store_id].iloc[0]
    s_stats = stats[stats.Store == store_id].iloc[0]
    st.caption(
        f"Store {store_id}: type **{TYPE_NAME[info.StoreType]}**, **{ASSORT_NAME[info.Assortment]}** assortment, "
        f"nearest competitor **{info.CompetitionDistance:,.0f} m**, average sales **{s_stats.StoreAvgSales:,.0f} EUR/day**, "
        f"{'opens' if store_id in sunday_stores else 'closed'} on Sundays."
    )

    c4, c5, c6 = st.columns([1.3, 1, 1])
    promo_mode = c4.radio("Promotion plan", ["Usual Rossmann plan (every other week)", "Promo every weekday", "No promo"])
    school = c5.checkbox("School holidays during this period")
    level = c6.select_slider("Stock service level", options=list(Z), value="95%")

    dates = pd.date_range(pd.Timestamp(start), periods=n_days, freq="D")
    closed_days = st.multiselect("Days the store will be closed (public holidays)", list(dates.date))

    def make_rows(mode):
        rows = pd.DataFrame({"Store": store_id, "Date": dates})
        wd = rows.Date.dt.dayofweek < 5
        if mode.startswith("Usual"):
            rows["Promo"] = (wd & rows.Date.map(is_promo_week)).astype(int)
        elif mode.startswith("Promo every"):
            rows["Promo"] = wd.astype(int)
        else:
            rows["Promo"] = 0
        rows["SchoolHoliday"] = int(school)
        rows["StateHoliday"] = np.where(rows.Date.dt.date.isin(closed_days), "a", "0")
        sunday_closed = (rows.Date.dt.dayofweek == 6) & (store_id not in sunday_stores)
        rows["Open"] = (~(sunday_closed | rows.Date.dt.date.isin(closed_days))).astype(int)
        return rows

    rows = make_rows(promo_mode)
    pred, feats = predict(rows)
    rows["Forecast"] = pred
    no_promo_total = predict(make_rows("No promo"))[0].sum()

    total = pred.sum()
    sigma = np.sqrt(np.sum((ERR * pred) ** 2))
    stock = total + Z[level] * sigma

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Forecast sales", f"{total:,.0f} EUR")
    m2.metric("Avg per open day", f"{pred[pred > 0].mean():,.0f} EUR")
    m3.metric("Effect of promotions", f"{total - no_promo_total:+,.0f} EUR",
              f"{(total / no_promo_total - 1) * 100:+.1f}% vs no promo" if no_promo_total else None)
    m4.metric(f"Suggested stock ({level} service)", f"{stock:,.0f} EUR", f"+{stock - total:,.0f} safety buffer", delta_color="off")

    hist = history[(history.Store == store_id) & (history.Date >= pd.Timestamp(start) - pd.Timedelta(days=56))]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.Date, y=hist.Sales, name="Actual sales (history)", mode="lines+markers",
                             line=dict(color="#4c78a8"), marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=list(rows.Date) + list(rows.Date[::-1]),
                             y=list(pred * (1 + ERR)) + list((pred * (1 - ERR))[::-1]),
                             fill="toself", fillcolor="rgba(245,133,24,0.18)", line=dict(width=0),
                             name="Typical error range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=rows.Date, y=pred, name="Forecast", mode="lines+markers",
                             line=dict(color="#f58518", dash="dash"), marker=dict(size=5)))
    promo_days = rows[rows.Promo == 1]
    fig.add_trace(go.Scatter(x=promo_days.Date, y=[0] * len(promo_days), mode="markers", name="Promo day",
                             marker=dict(symbol="triangle-up", size=8, color="#54a24b")))
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Sales (EUR)",
                      legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")

    with st.expander("How is the suggested stock calculated?"):
        st.markdown(
            f"""
Suggested stock = forecast total + z × σ

- σ is the expected forecast error for the whole period: √Σ(RMSPE × daily forecast)², with RMSPE = {ERR:.3f}
  from the unseen test period.
- z depends on the service level: 1.28 for 90%, 1.65 for 95% and 2.33 for 99%.
- Here: {total:,.0f} + {Z[level]} × {sigma:,.0f} = **{stock:,.0f} EUR** of goods (at selling price), enough to cover
  demand in about {level} of cases.
"""
        )

    with st.expander("Why does the model predict this? (SHAP explanation for one day)"):
        open_dates = rows[rows.Open == 1].Date.dt.date.tolist()
        if open_dates:
            d = st.selectbox("Pick a day", open_dates)
            i = int(np.where(rows.Date.dt.date == d)[0][0])
            contrib = model().predict(xgb.DMatrix(feats[FEATURES].iloc[[i]]), pred_contribs=True)[0]
            s = pd.Series(contrib[:-1], index=FEATURES)
            top = s.reindex(s.abs().sort_values(ascending=False).index).head(8)
            pct = (np.exp(top) - 1) * 100
            figx = go.Figure(go.Bar(x=pct.values[::-1], y=top.index[::-1], orientation="h",
                                    marker_color=["#54a24b" if v > 0 else "#e45756" for v in pct.values[::-1]]))
            figx.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="effect on sales (%)")
            st.plotly_chart(figx, width="stretch")
            st.caption("Green pushes the forecast up, red pushes it down (compared with an average store-day).")

    out = rows[["Store", "Date", "Open", "Promo", "SchoolHoliday", "StateHoliday", "Forecast"]].copy()
    out["Forecast"] = out.Forecast.round(0)
    out["Date"] = out.Date.dt.date
    st.dataframe(out, width="stretch", hide_index=True, height=230)
    st.download_button("Download forecast (CSV)", out.to_csv(index=False), f"forecast_store_{store_id}.csv", "text/csv")

# ------------------------------------------------------------------ tab 2
with tab_b:
    st.subheader("Forecast many stores at once")
    st.markdown("Upload a CSV with the columns **Store, Date, Open, Promo, StateHoliday, SchoolHoliday** "
                "(the same format as Kaggle's `test.csv`). The app adds a `Forecast` column.")
    tmpl = pd.DataFrame({"Store": [1, 1, 2], "Date": ["2015-08-01", "2015-08-03", "2015-08-03"], "Open": [1, 1, 1],
                         "Promo": [0, 1, 1], "StateHoliday": ["0", "0", "0"], "SchoolHoliday": [1, 1, 0]})
    st.download_button("Download a template", tmpl.to_csv(index=False), "template.csv", "text/csv")
    up = st.file_uploader("CSV file", type="csv", key="batch")
    if up is not None:
        try:
            df = pd.read_csv(up, parse_dates=["Date"], dtype={"StateHoliday": str})
            need = {"Store", "Date", "Open", "Promo", "StateHoliday", "SchoolHoliday"}
            missing = need - set(df.columns)
            if missing:
                st.error(f"Missing columns: {', '.join(sorted(missing))}")
            else:
                df["Open"] = df["Open"].fillna(1).astype(int)
                t0 = time.time()
                df["Forecast"] = predict(df)[0].round(0)
                df["Date"] = df["Date"].dt.date
                st.success(f"Scored {len(df):,} rows in {time.time() - t0:.2f} s")
                st.dataframe(df.head(200), width="stretch", hide_index=True)
                st.download_button("Download results", df.to_csv(index=False), "forecast_results.csv", "text/csv")
        except Exception as e:
            st.error(f"Could not read this file: {e}")

# ------------------------------------------------------------------ tab 3
with tab_c:
    st.subheader("5 models compared on the same unseen test period (20 Jun - 31 Jul 2015)")
    res = pd.read_csv(RES / "model_comparison.csv", index_col=0)
    show = res[["RMSPE", "MAE", "R2", "Train_MdAPE", "Test_MdAPE", "Train_time_s", "Predict_ms_per_1k", "Size_MB"]].rename(columns={
        "RMSPE": "Test RMSPE", "MAE": "MAE (EUR)", "R2": "R²", "Train_MdAPE": "Train median % err", "Test_MdAPE": "Test median % err",
        "Train_time_s": "Training time (s)", "Predict_ms_per_1k": "Predict (ms / 1k rows)", "Size_MB": "Size (MB)"})
    st.dataframe(show.style.format({"Test RMSPE": "{:.4f}", "Train median % err": "{:.2%}", "Test median % err": "{:.2%}", "MAE (EUR)": "{:,.0f}", "R²": "{:.3f}",
                                    "Training time (s)": "{:,.1f}", "Predict (ms / 1k rows)": "{:.2f}", "Size (MB)": "{:.1f}"})
                 .highlight_min(subset=["Test RMSPE"], color="#c7e9c0"), width="stretch")
    st.image(str(FIG / "21_model_comparison.png"), width="stretch")
    a, b = st.columns(2)
    a.image(str(FIG / "22_train_vs_test.png"), caption="Overfitting check", width="stretch")
    b.image(str(FIG / "26_retraining.png"), caption="Retraining on new data", width="stretch")
    a.markdown("**Backtest on 3 different 6-week periods (RMSPE)**")
    a.dataframe(pd.read_csv(RES / "backtest.csv", index_col=0).style.format("{:.4f}"), width="stretch")
    b.image(str(FIG / "25_feature_importance.png"), caption="What XGBoost relies on (SHAP)", width="stretch")

    st.markdown("**Check the model on the test weeks for any store**")
    tp = pd.read_csv(RES / "test_predictions_best_model.csv", parse_dates=["Date"])
    sid = st.number_input("Store", 1, 1115, 1, key="tp_store")
    d = tp[tp.Store == sid].sort_values("Date")
    if len(d):
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=d.Date, y=d.Sales, name="Actual", mode="lines+markers"))
        f2.add_trace(go.Scatter(x=d.Date, y=d.Pred, name=f"Predicted ({meta['best_model']})", mode="lines+markers", line=dict(dash="dash")))
        f2.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(f2, width="stretch")
        st.caption(f"RMSPE for store {sid} over these 6 weeks: {rmspe(d.Sales, d.Pred):.3f}")
    else:
        st.warning("This store has no open days in the test period.")

# ------------------------------------------------------------------ tab 4
with tab_u:
    st.subheader("Update the model when new sales data arrives")
    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))
    st.markdown(
        """
Upload new daily sales in the same format as `train.csv` (**Store, Date, Sales, Open, Promo, StateHoliday,
SchoolHoliday**). The app keeps the **last 30% of the new dates aside**, learns from the first 70%, and compares the
error on the held-back days before and after the update. Two ways to update:

- **Recalibrate store levels** (best for a few weeks of new data): for each store, measure how far real sales were
  above or below the forecast, and shift that store's future forecasts by that amount. Stores with only a few new
  days get a smaller shift. Takes under a second.
- **Add trees** (best for several months of new data): keep the XGBoost model and train extra trees on the new
  data only (incremental training). In our notebook test, 5.5 months of new data improved RMSPE from 0.127 to
  0.119 this way, in 8 seconds instead of a 58-second full retrain. With only a few weeks, the extra trees tend
  to overfit those weeks.
"""
    )
    use_sample = st.checkbox("Use the sample file (the 6 weeks after the training data: 20 Jun - 31 Jul 2015)")
    up2 = None if use_sample else st.file_uploader("New sales CSV", type="csv", key="new")
    method = st.radio("Update method", ["Recalibrate store levels", "Add trees"], horizontal=True)
    extra = st.slider("Extra trees to add", 50, 400, 150, step=50) if method == "Add trees" else 0

    new = None
    if use_sample:
        new = history[history.Date >= pd.Timestamp(meta["test_start"])].copy()
    elif up2 is not None:
        new = pd.read_csv(up2, parse_dates=["Date"], dtype={"StateHoliday": str})

    if new is not None:
        need = {"Store", "Date", "Sales", "Open", "Promo", "StateHoliday", "SchoolHoliday"}
        if need - set(new.columns):
            st.error(f"Missing columns: {', '.join(sorted(need - set(new.columns)))}")
        else:
            new = new[(new.Open == 1) & (new.Sales > 0)].copy()
            cut = new.Date.quantile(0.7)
            fit_part, test_part = new[new.Date <= cut].copy(), new[new.Date > cut].copy()
            st.write(f"New data: {len(new):,} rows from {new.Date.min().date()} to {new.Date.max().date()} "
                     f"→ {len(fit_part):,} rows to learn from, {len(test_part):,} rows to test on (after {cut.date()}).")
            if st.button("Run the update", type="primary"):
                f_fit = build_features(fit_part, store_c, stats, dow_stats)
                f_test = build_features(test_part, store_c, stats, dow_stats)
                base = load_model()
                p_test = np.expm1(base.predict(xgb.DMatrix(f_test[FEATURES])))
                before = rmspe(test_part.Sales, p_test)
                t0 = time.time()
                if method == "Recalibrate store levels":
                    p_fit = np.expm1(base.predict(xgb.DMatrix(f_fit[FEATURES])))
                    fit_part["res"] = np.log(fit_part.Sales.values) - np.log(p_fit)
                    g = fit_part.groupby("Store").res.agg(["mean", "size"])
                    corr = g["mean"] * g["size"] / (g["size"] + 10)  # shrink stores with few new days
                    after = rmspe(test_part.Sales, p_test * np.exp(test_part.Store.map(corr).fillna(0).values))
                    st.session_state["candidate"] = ("corr", corr)
                else:
                    params = {**meta["xgb_params"], "eta": 0.02, "max_depth": 6}
                    upd = xgb.train(params, xgb.DMatrix(f_fit[FEATURES], np.log1p(f_fit.Sales)), extra, xgb_model=base.copy())
                    after = rmspe(test_part.Sales, np.expm1(upd.predict(xgb.DMatrix(f_test[FEATURES]))))
                    st.session_state["candidate"] = ("model", upd)
                secs = time.time() - t0
                st.session_state["update_result"] = (method, before, after, secs)

            if "update_result" in st.session_state:
                m_, before, after, secs = st.session_state["update_result"]
                r1, r2, r3 = st.columns(3)
                r1.metric("RMSPE before update", f"{before:.4f}")
                r2.metric(f"RMSPE after ({m_.lower()})", f"{after:.4f}", f"{after - before:+.4f}", delta_color="inverse")
                r3.metric("Update time", f"{secs:.1f} s")
                if after < before and "candidate" in st.session_state:
                    if st.button("Use the updated model for forecasts"):
                        kind, obj = st.session_state.pop("candidate")
                        st.session_state.pop("model" if kind == "corr" else "corr", None)  # one update at a time
                        st.session_state[kind] = obj
                        st.session_state.pop("update_result", None)
                        st.session_state["flash"] = "Done. The forecast tabs now use the updated model."
                        st.rerun()
                elif after >= before:
                    st.warning("This update did not lower the error on the held-back days, so the current model is kept. "
                               "Try the other method, or wait until more new data is available.")
            if is_updated() and st.button("Go back to the original model"):
                for k in ("model", "corr", "candidate", "update_result"):
                    st.session_state.pop(k, None)
                st.session_state["flash"] = "Original model restored."
                st.rerun()

# ------------------------------------------------------------------ tab 5
with tab_e:
    st.subheader("Main findings from the exploratory data analysis")
    gallery = [
        ("02_sales_over_time.png", "Sales per store are stable with a strong December peak every year."),
        ("03_day_of_week.png", "Monday is the busiest day; almost all stores close on Sunday."),
        ("05_promo_effect.png", "Promo days sell about 39% more, and the uplift differs by store type."),
        ("04_month_seasonality.png", "December is about 14% above November in every year."),
        ("07_store_type.png", "Type b stores sell the most but have the smallest basket per customer."),
        ("08_competition_customers.png", "Competitor distance barely matters; customers drive sales but are unknown in advance."),
    ]
    for i in range(0, len(gallery), 2):
        cols = st.columns(2)
        for col, (f, cap) in zip(cols, gallery[i:i + 2]):
            col.image(str(FIG / f), caption=cap, width="stretch")
