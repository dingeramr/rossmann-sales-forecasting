"""Builds training samples for the LSTM model.

Idea: to forecast store s on day (o + h), the LSTM reads the last 28 days of that store
up to the forecast origin o, plus what we already know about the target day (promo,
holidays, weekday, how many days ahead it is). This matches how the model would be used
in real life: we know the past 4 weeks and want the next 6 weeks.
"""
import numpy as np
import pandas as pd

WINDOW = 28
HORIZON = 42
N_SEQ_FEATS = 8
N_TGT_FEATS = 15


class Panel:
    """Daily store x date arrays (missing days filled and flagged)."""

    def __init__(self, train, train_end):
        self.dates = pd.date_range(train.Date.min(), train.Date.max(), freq="D")
        self.stores = np.arange(1, train.Store.max() + 1)
        S, D = len(self.stores) + 1, len(self.dates)
        di = (train.Date - self.dates[0]).dt.days.values
        si = train.Store.values

        def grid(values, fill=0.0):
            g = np.full((S, D), fill, dtype=np.float32)
            g[si, di] = values
            return g

        self.avail = grid(1.0)
        self.open = grid(train.Open.values)
        self.promo = grid(train.Promo.values)
        self.school = grid(train.SchoolHoliday.values)
        self.state = grid((train.StateHoliday.astype(str) != "0").astype(float).values)
        sales = train.Sales.values.astype(float)
        good = (train.Open.values == 1) & (sales > 0)
        self.logs = grid(np.where(good, np.log1p(sales), 0.0))
        self.good = grid(good.astype(float))

        # per-store mean/std of log sales, from the training period only
        self.train_end_idx = int((train_end - self.dates[0]).days)
        m = self.good[:, : self.train_end_idx + 1] > 0
        x = self.logs[:, : self.train_end_idx + 1]
        cnt = np.maximum(m.sum(1), 1)
        self.mu = (x * m).sum(1) / cnt
        self.sd = np.sqrt((((x - self.mu[:, None]) ** 2) * m).sum(1) / cnt) + 1e-3
        self.norm = np.where(self.good > 0, (self.logs - self.mu[:, None]) / self.sd[:, None], 0.0).astype(np.float32)
        dow = self.dates.dayofweek.values
        self.dow = dow
        self.dow_sin = np.sin(2 * np.pi * dow / 7).astype(np.float32)
        self.dow_cos = np.cos(2 * np.pi * dow / 7).astype(np.float32)
        self.month = self.dates.month.values

    def window_ok(self, s, o):
        return self.avail[s, o - WINDOW + 1: o + 1].min() > 0

    def seq(self, s, o):
        sl = slice(o - WINDOW + 1, o + 1)
        return np.stack([
            self.norm[s, sl], self.open[s, sl], self.promo[s, sl], self.school[s, sl],
            self.state[s, sl], self.avail[s, sl], self.dow_sin[sl], self.dow_cos[sl],
        ], axis=1)

    def target_feats(self, s, t, h, promo=None, school=None, state=None):
        f = np.zeros(N_TGT_FEATS, dtype=np.float32)
        f[0] = self.promo[s, t] if promo is None else promo
        f[1] = self.school[s, t] if school is None else school
        f[2] = self.state[s, t] if state is None else state
        f[3 + self.dow[t]] = 1.0
        f[10] = h / HORIZON
        m = self.month[t]
        f[11] = np.sin(2 * np.pi * m / 12)
        f[12] = np.cos(2 * np.pi * m / 12)
        f[13] = float(m == 12)
        f[14] = self.mu[s] - 8.8  # store size, centred
        return f

    def sample_training(self, n, seed=0):
        """Random (store, origin, horizon) triples with origin + horizon <= train end."""
        rng = np.random.default_rng(seed)
        X_seq, X_tgt, X_store, y = [], [], [], []
        tries = 0
        while len(y) < n and tries < n * 4:
            tries += 1
            s = int(rng.integers(1, len(self.stores) + 1))
            h = int(rng.integers(1, HORIZON + 1))
            o = int(rng.integers(WINDOW, self.train_end_idx - h + 1))
            t = o + h
            if self.good[s, t] == 0 or not self.window_ok(s, o):
                continue
            X_seq.append(self.seq(s, o)); X_tgt.append(self.target_feats(s, t, h))
            X_store.append(s); y.append(self.norm[s, t])
        return np.array(X_seq), np.array(X_tgt), np.array(X_store), np.array(y, dtype=np.float32)

    def build_eval(self, rows, origin_idx):
        """Rows of a test table (Store, Date). All forecasts are made from one origin."""
        X_seq, X_tgt, X_store = [], [], []
        seq_cache = {}
        for s, d in zip(rows.Store.values, rows.Date.values):
            t = int((pd.Timestamp(d) - self.dates[0]).days)
            h = t - origin_idx
            if s not in seq_cache:
                seq_cache[s] = self.seq(s, origin_idx)
            X_seq.append(seq_cache[s]); X_tgt.append(self.target_feats(s, t, h)); X_store.append(s)
        return np.array(X_seq), np.array(X_tgt), np.array(X_store)

    def to_sales(self, stores, pred_norm):
        return np.expm1(pred_norm * self.sd[stores] + self.mu[stores])
