"""Shared data loading and feature engineering for the Rossmann sales forecasting project.

The same functions are used by the notebooks and by the Streamlit app, so the model
always sees features built the same way at training time and at prediction time.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# The last 6 weeks of the data are kept aside as the test period (same length as the
# official Kaggle test set). Nothing from this period is used for training.
VAL_START = pd.Timestamp("2015-06-20")
TRAIN_END = VAL_START - pd.Timedelta(days=1)

MONTH_ABBR = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
              7: "Jul", 8: "Aug", 9: "Sept", 10: "Oct", 11: "Nov", 12: "Dec"}

CAT_FEATURES = ["DayOfWeek", "Month", "StoreType", "Assortment", "StateHoliday"]

FEATURES = [
    "Store", "DayOfWeek", "Day", "Month", "Year", "WeekOfYear", "DayOfYear",
    "Promo", "StateHoliday", "SchoolHoliday",
    "StoreType", "Assortment", "CompetitionDistance", "CompetitionOpenMonths",
    "Promo2", "Promo2Weeks", "IsPromo2Month",
    "StoreAvgSales", "StoreAvgCustomers", "StoreSalesPerCustomer",
    "StorePromoUplift", "StoreDowFactor",
]


def load_raw():
    train = pd.read_csv(DATA / "train.csv", dtype={"StateHoliday": str}, parse_dates=["Date"])
    store = pd.read_csv(DATA / "store.csv")
    return train, store


def clean_store(store):
    s = store.copy()
    # 3 stores have no competition distance: treat as "competitor very far away"
    s["CompetitionDistance"] = s["CompetitionDistance"].fillna(s["CompetitionDistance"].max() * 2)
    s["StoreType"] = s["StoreType"].map({"a": 0, "b": 1, "c": 2, "d": 3})
    s["Assortment"] = s["Assortment"].map({"a": 0, "b": 1, "c": 2})
    s["PromoInterval"] = s["PromoInterval"].fillna("")
    return s


def add_date_parts(df):
    d = df["Date"]
    df["Year"] = d.dt.year
    df["Month"] = d.dt.month
    df["Day"] = d.dt.day
    df["WeekOfYear"] = d.dt.isocalendar().week.astype(int)
    df["DayOfYear"] = d.dt.dayofyear
    df["DayOfWeek"] = d.dt.dayofweek + 1  # 1 = Monday, same as the original column
    return df


def add_store_features(df):
    """Competition and Promo2 features that change over time."""
    comp_months = 12 * (df["Year"] - df["CompetitionOpenSinceYear"]) + (df["Month"] - df["CompetitionOpenSinceMonth"])
    df["CompetitionOpenMonths"] = comp_months.fillna(0).clip(lower=0)

    p2_weeks = 52 * (df["Year"] - df["Promo2SinceYear"]) + (df["WeekOfYear"] - df["Promo2SinceWeek"])
    df["Promo2Weeks"] = np.where(df["Promo2"] == 1, p2_weeks.fillna(0).clip(lower=0), 0)

    month_name = df["Month"].map(MONTH_ABBR)
    in_interval = [m in s.split(",") for m, s in zip(month_name, df["PromoInterval"])]
    df["IsPromo2Month"] = (np.array(in_interval) & (df["Promo2Weeks"] > 0)).astype(int)
    return df


def store_history_stats(hist):
    """Per-store averages computed ONLY from the training period (no leakage).

    We use these instead of short lags (yesterday's sales) because the model has to
    forecast up to 6 weeks ahead, and yesterday's sales are not known that far out.
    """
    h = hist[(hist["Open"] == 1) & (hist["Sales"] > 0)]
    g = h.groupby("Store")
    stats = pd.DataFrame({
        "StoreAvgSales": g["Sales"].mean(),
        "StoreAvgCustomers": g["Customers"].mean(),
    })
    stats["StoreSalesPerCustomer"] = stats["StoreAvgSales"] / stats["StoreAvgCustomers"]
    promo = h.groupby(["Store", "Promo"])["Sales"].mean().unstack()
    stats["StorePromoUplift"] = (promo[1] / promo[0]).fillna(1.0)

    dow = h.groupby(["Store", "DayOfWeek"])["Sales"].mean().rename("dow_mean").reset_index()
    dow = dow.merge(stats["StoreAvgSales"].reset_index(), on="Store")
    dow["StoreDowFactor"] = dow["dow_mean"] / dow["StoreAvgSales"]
    return stats.reset_index(), dow[["Store", "DayOfWeek", "StoreDowFactor"]]


def build_features(rows, store_clean, stats, dow_stats):
    """rows needs: Store, Date, Promo, StateHoliday, SchoolHoliday (+ Open/Sales if known)."""
    df = rows.copy()
    df["StateHoliday"] = df["StateHoliday"].astype(str).map({"0": 0, "a": 1, "b": 2, "c": 3}).fillna(0).astype(int)
    df = add_date_parts(df)
    df = df.merge(store_clean, on="Store", how="left")
    df = add_store_features(df)
    df = df.merge(stats, on="Store", how="left")
    df = df.merge(dow_stats, on=["Store", "DayOfWeek"], how="left")
    df["StoreDowFactor"] = df["StoreDowFactor"].fillna(1.0)
    return df


def rmspe(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true > 0
    return float(np.sqrt(np.mean(((y_true[mask] - y_pred[mask]) / y_true[mask]) ** 2)))


def prepare_all():
    """Load data, split by date, and return model-ready train/test tables."""
    train, store = load_raw()
    store_c = clean_store(store)
    hist = train[train["Date"] <= TRAIN_END]
    stats, dow = store_history_stats(hist)
    full = build_features(train, store_c, stats, dow)
    full = full[(full["Open"] == 1) & (full["Sales"] > 0)].copy()
    tr = full[full["Date"] <= TRAIN_END].reset_index(drop=True)
    te = full[full["Date"] >= VAL_START].reset_index(drop=True)
    return tr, te, store_c, stats, dow
