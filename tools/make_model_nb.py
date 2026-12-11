import nbformat as nbf

nb = nbf.v4.new_notebook()
C = nb.cells
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 02 - Modelling: 5 models, comparison and model selection

**Goal:** forecast daily sales of each Rossmann store for the next 6 weeks.

**Set-up used by every model**
- Training data: 1 Jan 2013 to 19 Jun 2015 (open days only, about 804k rows).
- Test data: 20 Jun to 31 Jul 2015 (the last 6 weeks, about 40k rows). No model ever sees this period while training.
- Target: log(1 + Sales). Predictions are converted back to normal sales.
- Main metric: **RMSPE** (root mean square percentage error), the official metric of the Kaggle competition.
  We also report MAE (in EUR), RMSE and R².

**Models**
1. Linear Regression (baseline)
2. Random Forest
3. XGBoost
4. MLP neural network with embeddings (deep learning)
5. LSTM network (deep learning, reads the last 28 days of each store)

For each model we record accuracy, training time, prediction time and model size. We also check overfitting
(train vs test error), stability over 3 different time periods (backtest), and how retraining on new data helps.
""")

code("""
import sys, os, time, json, warnings, pickle
sys.path.append('..')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb, joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from src.features import *
from src.sequence import Panel, WINDOW, N_SEQ_FEATS, N_TGT_FEATS

sns.set_theme(style='whitegrid')
plt.rcParams['figure.dpi'] = 110
FIG = Path('../figures'); MOD = Path('../models'); RES = Path('../results')
for p in (FIG, MOD, RES): p.mkdir(exist_ok=True)
def save(name):
    plt.tight_layout(); plt.savefig(FIG / f'{name}.png', dpi=150, bbox_inches='tight'); plt.show()

np.random.seed(42); tf.random.set_seed(42)
tr, te, store_c, stats, dow_stats = prepare_all()
y_tr = np.log1p(tr.Sales.values); y_te = te.Sales.values
print('train rows:', len(tr), '| test rows:', len(te))
print('train period:', tr.Date.min().date(), '->', tr.Date.max().date())
print('test period :', te.Date.min().date(), '->', te.Date.max().date())
print('features used by the tabular models:', len(FEATURES))
""")

md("""
### Helper: evaluate a model the same way every time
`train_sample` is a fixed random 100k rows from the training data, used to measure the training error
(to see if a model overfits). For the train-vs-test check we use the **median** absolute percentage error (MdAPE).
RMSPE is not a good choice there: the training data has about 140 strange days where a store sold less than 20% of
its usual sales (probably partial closures), and a single one of those days can dominate the RMSPE.
""")

code("""
RESULTS = {}
train_sample = tr.sample(100_000, random_state=0).index.values

def mdape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.median(np.abs(y - p) / y))

def evaluate(name, pred_test, pred_train_sample, fit_seconds, predict_seconds, size_mb, y_train_true=None):
    y_train_true = tr.Sales.values[train_sample] if y_train_true is None else y_train_true
    r = dict(
        RMSPE=rmspe(y_te, pred_test),
        MAE=mean_absolute_error(y_te, pred_test),
        RMSE=float(np.sqrt(mean_squared_error(y_te, pred_test))),
        R2=r2_score(y_te, pred_test),
        Test_MdAPE=mdape(y_te, pred_test),
        Train_MdAPE=mdape(y_train_true, pred_train_sample),
        Train_time_s=fit_seconds,
        Predict_ms_per_1k=1e6 * predict_seconds / len(te),
        Size_MB=size_mb,
    )
    RESULTS[name] = r
    print(f"{name:18s} RMSPE={r['RMSPE']:.4f}  MAE={r['MAE']:.0f}  R2={r['R2']:.3f}  "
          f"MdAPE train/test={r['Train_MdAPE']:.3f}/{r['Test_MdAPE']:.3f}  fit={fit_seconds:.0f}s  size={size_mb:.1f}MB")
    return r

def file_mb(path):
    return os.path.getsize(path) / 1e6

PRED = {}
""")

md("""
## Model 1 - Linear Regression (baseline)
A linear model cannot learn interactions by itself, so we give it one-hot weekday, month, store type, assortment and
holiday, plus the per-store averages (log scale) and a promo × store-uplift term. It is the simplest model, so every
other model has to beat it.
""")

code("""
def lr_frame(df):
    out = df[FEATURES].copy()
    out['logCompDist'] = np.log1p(out.CompetitionDistance)
    out['logCompMonths'] = np.log1p(out.CompetitionOpenMonths.clip(upper=600))
    out['logAvgSales'] = np.log(out.StoreAvgSales)
    out['logAvgCust'] = np.log(out.StoreAvgCustomers)
    out['logDow'] = np.log(out.StoreDowFactor.clip(lower=0.05))
    out['PromoXUplift'] = out.Promo * np.log(out.StorePromoUplift)
    return out

LR_NUM = ['Promo', 'SchoolHoliday', 'logCompDist', 'logCompMonths', 'Promo2', 'Promo2Weeks', 'IsPromo2Month',
          'logAvgSales', 'logAvgCust', 'StoreSalesPerCustomer', 'logDow', 'PromoXUplift', 'Year']
lr = Pipeline([
    ('prep', ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), CAT_FEATURES),
                                ('num', StandardScaler(), LR_NUM)])),
    ('model', LinearRegression()),
])
Xtr_lr, Xte_lr = lr_frame(tr), lr_frame(te)
t0 = time.time(); lr.fit(Xtr_lr, y_tr); fit_s = time.time() - t0
t0 = time.time(); p = np.expm1(lr.predict(Xte_lr)); pred_s = time.time() - t0
joblib.dump(lr, MOD / 'linear_regression.joblib')
PRED['Linear Regression'] = p
evaluate('Linear Regression', p, np.expm1(lr.predict(Xtr_lr.iloc[train_sample])), fit_s, pred_s, file_mb(MOD / 'linear_regression.joblib'))
""")

md("""
## Model 2 - Random Forest
An ensemble of decision trees, each trained on a random 40% of the rows. It learns non-linear effects and
interactions (for example, promo matters more on Monday) without extra work. We limit depth and leaf size to keep
training time and model size reasonable on a normal laptop.
""")

code("""
rf = RandomForestRegressor(n_estimators=60, max_depth=20, min_samples_leaf=5, max_features=0.6,
                           max_samples=0.4, n_jobs=-1, random_state=42)
t0 = time.time(); rf.fit(tr[FEATURES], y_tr); fit_s = time.time() - t0
t0 = time.time(); p = np.expm1(rf.predict(te[FEATURES])); pred_s = time.time() - t0
joblib.dump(rf, MOD / 'random_forest.joblib', compress=3)
PRED['Random Forest'] = p
evaluate('Random Forest', p, np.expm1(rf.predict(tr[FEATURES].iloc[train_sample])), fit_s, pred_s, file_mb(MOD / 'random_forest.joblib'))
""")

md("""
## Model 3 - XGBoost
Gradient boosting builds trees one after another, each one fixing the errors of the previous ones. It is
usually the strongest model on tabular data like ours [Chen & Guestrin, 2016]. We use the fast `hist` method.

The most important setting is the tree depth: deep trees can memorise noise, shallow trees can miss patterns.
We try depths 8, 9 and 10 and pick the one with the lowest error on a **validation** period (9 May to 19 Jun 2015)
that comes before the test period, so the test weeks stay completely unseen.
""")

code("""
XGB_PARAMS = dict(objective='reg:squarederror', eta=0.05, subsample=0.9, colsample_bytree=0.7,
                  min_child_weight=5, tree_method='hist', nthread=os.cpu_count(), seed=42)
XGB_ROUNDS = 1500

# Tune tree depth on a VALIDATION window (9 May - 19 Jun 2015), never on the test weeks.
v_start = pd.Timestamp('2015-05-09')
train_raw, _ = load_raw()
st_v, dw_v = store_history_stats(train_raw[train_raw.Date < v_start])
fv = build_features(train_raw[train_raw.Date <= TRAIN_END], store_c, st_v, dw_v)
fv = fv[(fv.Open == 1) & (fv.Sales > 0)]
fa, fb = fv[fv.Date < v_start], fv[fv.Date >= v_start]
da, db = xgb.DMatrix(fa[FEATURES], np.log1p(fa.Sales)), xgb.DMatrix(fb[FEATURES])
tuning = {}
for depth in (8, 9, 10):
    m = xgb.train({**XGB_PARAMS, 'max_depth': depth}, da, XGB_ROUNDS)
    m.save_model('/tmp/_tune.ubj')
    tuning[depth] = dict(val_RMSPE=rmspe(fb.Sales, np.expm1(m.predict(db))), size_MB=file_mb('/tmp/_tune.ubj'))
    print(f'max_depth={depth}: validation RMSPE={tuning[depth]["val_RMSPE"]:.4f}, size={tuning[depth]["size_MB"]:.1f} MB')
tuning = pd.DataFrame(tuning).T; tuning.index.name = 'max_depth'; tuning.to_csv(RES / 'xgb_tuning.csv')
XGB_PARAMS['max_depth'] = int(tuning.val_RMSPE.idxmin())
print('chosen max_depth:', XGB_PARAMS['max_depth'])
dtr = xgb.DMatrix(tr[FEATURES], y_tr); dte = xgb.DMatrix(te[FEATURES])
t0 = time.time(); booster = xgb.train(XGB_PARAMS, dtr, XGB_ROUNDS); fit_s = time.time() - t0
t0 = time.time(); p = np.expm1(booster.predict(dte)); pred_s = time.time() - t0
booster.save_model(MOD / 'xgboost.ubj')
PRED['XGBoost'] = p
evaluate('XGBoost', p, np.expm1(booster.predict(xgb.DMatrix(tr[FEATURES].iloc[train_sample]))), fit_s, pred_s, file_mb(MOD / 'xgboost.ubj'))
""")

md("""
## Model 4 - MLP neural network with entity embeddings
A feed-forward neural network. Instead of one-hot encoding the store number (1,115 values), the network learns a
small vector (embedding) for each store, weekday, month and day. This idea was used by the 3rd place team in the
original Rossmann competition [Guo & Berkhahn, 2016].
""")

code("""
EMB = {'Store': (1116, 10), 'DayOfWeek': (8, 3), 'Month': (13, 4), 'Day': (32, 4),
       'StateHoliday': (4, 2), 'StoreType': (4, 2), 'Assortment': (3, 2)}
MLP_NUM = ['Promo', 'SchoolHoliday', 'logCompDist', 'logCompMonths', 'Promo2', 'Promo2Weeks', 'IsPromo2Month',
           'logAvgSales', 'logAvgCust', 'StoreSalesPerCustomer', 'StorePromoUplift', 'logDow',
           'WeekOfYear', 'DayOfYear', 'Year']
mlp_scaler = StandardScaler().fit(Xtr_lr[MLP_NUM])
y_mu, y_sd = y_tr.mean(), y_tr.std()

def mlp_inputs(df, X_lr):
    d = {k: df[k].values.astype('int32') for k in EMB}
    d['num'] = mlp_scaler.transform(X_lr[MLP_NUM]).astype('float32')
    return d

def build_mlp():
    ins, parts = [], []
    for k, (n, dim) in EMB.items():
        i = keras.Input((1,), name=k, dtype='int32'); ins.append(i)
        parts.append(layers.Flatten()(layers.Embedding(n, dim)(i)))
    num = keras.Input((len(MLP_NUM),), name='num'); ins.append(num); parts.append(num)
    x = layers.Concatenate()(parts)
    for units in (256, 128, 64):
        x = layers.Dense(units, activation='relu')(x); x = layers.Dropout(0.1)(x)
    m = keras.Model(ins, layers.Dense(1)(x))
    m.compile(keras.optimizers.Adam(1e-3), 'mse')
    return m

mlp = build_mlp()
stop = keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
perm = np.random.default_rng(0).permutation(len(tr))   # shuffle first, so the 5% validation part is random
X_mlp = {k: v[perm] for k, v in mlp_inputs(tr, Xtr_lr).items()}
t0 = time.time()
hist_mlp = mlp.fit(X_mlp, ((y_tr - y_mu) / y_sd)[perm], batch_size=2048, epochs=20,
                   validation_split=0.05, callbacks=[stop], verbose=0)
fit_s = time.time() - t0
t0 = time.time(); p = np.expm1(mlp.predict(mlp_inputs(te, Xte_lr), batch_size=8192, verbose=0).ravel() * y_sd + y_mu); pred_s = time.time() - t0
mlp.save(MOD / 'mlp.keras')
PRED['MLP'] = p
p_tr = np.expm1(mlp.predict(mlp_inputs(tr.iloc[train_sample], Xtr_lr.iloc[train_sample]), batch_size=8192, verbose=0).ravel() * y_sd + y_mu)
evaluate('MLP', p, p_tr, fit_s, pred_s, file_mb(MOD / 'mlp.keras'))
print('epochs trained:', len(hist_mlp.history['loss']))
""")

md("""
## Model 5 - LSTM network
The LSTM [Hochreiter & Schmidhuber, 1997] reads a **sequence**: the last 28 days of a store (normalised sales, open,
promo, holidays, weekday). It combines this with what is already known about the target day (promo, holidays,
weekday, how many days ahead) and a store embedding, then predicts sales for that day.

For the test period, every forecast is made from the same starting point (19 Jun 2015), so the model forecasts
1 to 42 days ahead using only data it would really have. Training samples are random (store, start day, days-ahead)
combinations from the training period, and windows that fall inside the 2014 data gap are skipped.
""")

code("""
panel = Panel(train_raw, TRAIN_END)
t0 = time.time()
S_seq, S_tgt, S_store, S_y = panel.sample_training(400_000, seed=1)
E_seq, E_tgt, E_store = panel.build_eval(te, panel.train_end_idx)
print('LSTM training samples:', S_seq.shape, '| built in', round(time.time() - t0, 1), 's')

def build_lstm():
    a = keras.Input((WINDOW, N_SEQ_FEATS), name='history')
    b = keras.Input((N_TGT_FEATS,), name='target_day')
    c = keras.Input((1,), dtype='int32', name='store')
    x = layers.LSTM(64)(a)
    e = layers.Flatten()(layers.Embedding(1116, 8)(c))
    z = layers.Concatenate()([x, b, e])
    z = layers.Dense(128, activation='relu')(z); z = layers.Dropout(0.1)(z)
    z = layers.Dense(64, activation='relu')(z)
    m = keras.Model([a, b, c], layers.Dense(1)(z))
    m.compile(keras.optimizers.Adam(1e-3), 'mse')
    return m

lstm = build_lstm()
lstm.summary()
""")

code("""
t0 = time.time()
hist_lstm = lstm.fit([S_seq, S_tgt, S_store], S_y, batch_size=512, epochs=12, validation_split=0.05,
                     callbacks=[keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)], verbose=0)
fit_s = time.time() - t0
t0 = time.time(); p = panel.to_sales(E_store, lstm.predict([E_seq, E_tgt, E_store], batch_size=8192, verbose=0).ravel()); pred_s = time.time() - t0
lstm.save(MOD / 'lstm.keras')
PRED['LSTM'] = p

# training error on in-sample windows (same idea as the other models)
idx = np.random.default_rng(0).choice(len(S_y), 100_000, replace=False)
p_tr = lstm.predict([S_seq[idx], S_tgt[idx], S_store[idx]], batch_size=8192, verbose=0).ravel()
true_tr = panel.to_sales(S_store[idx], S_y[idx]); pred_tr = panel.to_sales(S_store[idx], p_tr)
evaluate('LSTM', p, pred_tr, fit_s, pred_s, file_mb(MOD / 'lstm.keras'), y_train_true=true_tr)
print('epochs trained:', len(hist_lstm.history['loss']))
""")

code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
for a, h, t in [(ax[0], hist_mlp, 'MLP'), (ax[1], hist_lstm, 'LSTM')]:
    a.plot(h.history['loss'], label='train'); a.plot(h.history['val_loss'], label='validation')
    a.set_title(f'{t} learning curve'); a.set_xlabel('epoch'); a.set_ylabel('MSE (scaled log sales)'); a.legend()
save('20_learning_curves')
""")

md("## Comparison of the 5 models")

code("""
res = pd.DataFrame(RESULTS).T
res['Overfit_gap'] = res.Test_MdAPE - res.Train_MdAPE
res = res.sort_values('RMSPE')
res.to_csv(RES / 'model_comparison.csv')
res.style.format({'RMSPE': '{:.4f}', 'Test_MdAPE': '{:.4f}', 'Train_MdAPE': '{:.4f}', 'Overfit_gap': '{:+.4f}', 'MAE': '{:,.0f}',
                  'RMSE': '{:,.0f}', 'R2': '{:.3f}', 'Train_time_s': '{:,.1f}', 'Predict_ms_per_1k': '{:.2f}', 'Size_MB': '{:.1f}'})
""")

code("""
order = res.index.tolist()
colors = ['tab:green' if i == 0 else 'tab:gray' for i in range(len(order))]
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].barh(order[::-1], res.RMSPE[::-1], color=colors[::-1]); ax[0].set_title('Test RMSPE (lower is better)')
for i, v in enumerate(res.RMSPE[::-1]): ax[0].text(v, i, f' {v:.3f}', va='center')
ax[1].barh(order[::-1], res.Train_time_s[::-1], color='tab:blue'); ax[1].set_title('Training time (s)'); ax[1].set_xscale('log')
ax[2].barh(order[::-1], res.Predict_ms_per_1k[::-1], color='tab:orange'); ax[2].set_title('Prediction time (ms per 1,000 rows)'); ax[2].set_xscale('log')
ax[0].set_xlim(0, res.RMSPE.max() * 1.25)
save('21_model_comparison')
""")

code("""
fig, ax = plt.subplots(figsize=(7, 3.6))
x = np.arange(len(order))
ax.bar(x - 0.2, res.Train_MdAPE * 100, 0.4, label='train'); ax.bar(x + 0.2, res.Test_MdAPE * 100, 0.4, label='test')
ax.set_xticks(x); ax.set_xticklabels(order, rotation=15); ax.set_ylabel('median abs. % error'); ax.legend()
ax.set_title('Train vs test error (overfitting check)')
save('22_train_vs_test')
""")

md("""
### Simple ensemble
Different models make different mistakes, so averaging the best ones often helps. We average the two best models
(on log scale) and see whether it beats the single best one.
""")

code("""
best2 = order[:2]
p_ens = np.expm1((np.log1p(PRED[best2[0]]) + np.log1p(PRED[best2[1]])) / 2)
ens_rmspe = rmspe(y_te, p_ens)
print(f'Average of {best2[0]} + {best2[1]}: RMSPE = {ens_rmspe:.4f}  (best single: {res.RMSPE.iloc[0]:.4f})')
json.dump({'models': best2, 'RMSPE': ens_rmspe}, open(RES / 'ensemble.json', 'w'))
""")

md("## Error analysis of the best model")

code("""
best = order[0]
te_err = te[['Store', 'Date', 'DayOfWeek', 'StoreType', 'Promo', 'Sales']].copy()
te_err['Pred'] = PRED[best]
te_err['APE'] = (te_err.Sales - te_err.Pred).abs() / te_err.Sales
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
te_err.groupby('DayOfWeek').APE.mean().plot(kind='bar', ax=ax[0], color='tab:blue'); ax[0].set_title(f'{best}: mean % error by weekday')
ax[0].set_xticklabels(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'], rotation=0)
te_err.groupby('StoreType').APE.mean().rename({0:'a',1:'b',2:'c',3:'d'}).plot(kind='bar', ax=ax[1], color='tab:orange'); ax[1].set_title('mean % error by store type'); ax[1].tick_params(axis='x', rotation=0)
te_err.groupby('Promo').APE.mean().rename({0:'no promo',1:'promo'}).plot(kind='bar', ax=ax[2], color='tab:green'); ax[2].set_title('mean % error by promo'); ax[2].tick_params(axis='x', rotation=0)
save('23_error_breakdown')
print('Median absolute % error:', round(te_err.APE.median() * 100, 1), '%')
print('Share of days within 10% of actual:', round((te_err.APE < 0.10).mean() * 100, 1), '%')
""")

code("""
fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
for ax, s in zip(axes, [1, 262, 817]):
    d = te_err[te_err.Store == s].sort_values('Date')
    ax.plot(d.Date, d.Sales, 'o-', ms=3, label='actual')
    for name, c in [(order[0], 'tab:green'), (order[1], 'tab:red')]:
        ax.plot(d.Date, PRED[name][d.index], '--', label=name, color=c)
    ax.set_title(f'Store {s}'); ax.legend(loc='upper right', fontsize=8)
save('24_forecast_examples')
""")

code("""
# Which features does XGBoost rely on? SHAP values are computed with XGBoost's built-in TreeSHAP.
sample = te[FEATURES].sample(5000, random_state=0)
contrib = booster.predict(xgb.DMatrix(sample), pred_contribs=True)[:, :-1]
imp = pd.Series(np.abs(contrib).mean(0), index=FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(7, 6))
imp.plot(kind='barh', ax=ax, color='tab:purple'); ax.set_title('XGBoost: mean |SHAP value| (impact on log sales)')
save('25_feature_importance')
imp.sort_values(ascending=False).head(8).round(4)
""")

md("""
## Generalization: backtest on 3 different 6-week periods
One test period can be lucky. We repeat the full process (recompute store averages, retrain, test on the next 6 weeks)
for three test windows. Random Forest and XGBoost use fewer trees here to save time.
""")

code("""
def run_fold(val_start, models=('Linear Regression', 'Random Forest', 'XGBoost')):
    val_start = pd.Timestamp(val_start); val_end = val_start + pd.Timedelta(days=41)
    train_end = val_start - pd.Timedelta(days=1)
    hist = train_raw[train_raw.Date <= train_end]
    st, dw = store_history_stats(hist)
    full = build_features(train_raw[train_raw.Date <= val_end], store_c, st, dw)
    full = full[(full.Open == 1) & (full.Sales > 0)]
    a, b = full[full.Date <= train_end], full[full.Date >= val_start]
    out = {}
    if 'Linear Regression' in models:
        m = clone(lr).fit(lr_frame(a), np.log1p(a.Sales)); out['Linear Regression'] = rmspe(b.Sales, np.expm1(m.predict(lr_frame(b))))
    if 'Random Forest' in models:
        m = RandomForestRegressor(n_estimators=30, max_depth=20, min_samples_leaf=5, max_features=0.6, max_samples=0.4, n_jobs=-1, random_state=42)
        m.fit(a[FEATURES], np.log1p(a.Sales)); out['Random Forest'] = rmspe(b.Sales, np.expm1(m.predict(b[FEATURES])))
    if 'XGBoost' in models:
        m = xgb.train({**XGB_PARAMS, 'eta': 0.1}, xgb.DMatrix(a[FEATURES], np.log1p(a.Sales)), 600)
        out['XGBoost'] = rmspe(b.Sales, np.expm1(m.predict(xgb.DMatrix(b[FEATURES]))))
    return out

folds = {}
for vs in ['2015-03-28', '2015-05-09', '2015-06-20']:
    t0 = time.time(); folds[vs] = run_fold(vs); print(vs, {k: round(v, 4) for k, v in folds[vs].items()}, f'({time.time()-t0:.0f}s)')
bt = pd.DataFrame(folds).T; bt.index.name = 'test window start'
bt.loc['mean'] = bt.mean(); bt.loc['std'] = bt.iloc[:3].std()
bt.to_csv(RES / 'backtest.csv'); bt.round(4)
""")

md("""
## Retraining on new data
In real use new sales arrive every day, so the model must be updated. We compare 3 options for XGBoost and Linear
Regression, all tested on the same final 6 weeks:

- **Old model:** trained only on data up to 31 Dec 2014 and never updated (5.5 months out of date).
- **Full retrain:** trained again from scratch on all data up to 19 Jun 2015 (the main model above).
- **Incremental update (XGBoost only):** take the old model and add 300 more trees trained only on the new
  data (1 Jan to 19 Jun 2015). This is much faster than a full retrain, and it is what the app's
  "Update model" tab does.
""")

code("""
old_end = pd.Timestamp('2014-12-31')
st_old, dw_old = store_history_stats(train_raw[train_raw.Date <= old_end])
full_old = build_features(train_raw, store_c, st_old, dw_old)
full_old = full_old[(full_old.Open == 1) & (full_old.Sales > 0)]
a_old = full_old[full_old.Date <= old_end]
new = full_old[(full_old.Date > old_end) & (full_old.Date <= TRAIN_END)]
test_old = full_old[full_old.Date >= VAL_START]

rt = {}
t0 = time.time(); b_old = xgb.train(XGB_PARAMS, xgb.DMatrix(a_old[FEATURES], np.log1p(a_old.Sales)), XGB_ROUNDS); t_old = time.time() - t0
rt['XGBoost - old model (data to Dec 2014)'] = (rmspe(test_old.Sales, np.expm1(b_old.predict(xgb.DMatrix(test_old[FEATURES])))), t_old)
t0 = time.time()
b_inc = xgb.train(XGB_PARAMS, xgb.DMatrix(new[FEATURES], np.log1p(new.Sales)), 300, xgb_model=b_old)
t_inc = time.time() - t0
rt['XGBoost - incremental update (+300 trees on new data)'] = (rmspe(test_old.Sales, np.expm1(b_inc.predict(xgb.DMatrix(test_old[FEATURES])))), t_inc)
rt['XGBoost - full retrain (data to Jun 2015)'] = (RESULTS['XGBoost']['RMSPE'], RESULTS['XGBoost']['Train_time_s'])

m_old = clone(lr).fit(lr_frame(a_old), np.log1p(a_old.Sales))
rt['Linear Regression - old model'] = (rmspe(test_old.Sales, np.expm1(m_old.predict(lr_frame(test_old)))), np.nan)
rt['Linear Regression - full retrain'] = (RESULTS['Linear Regression']['RMSPE'], RESULTS['Linear Regression']['Train_time_s'])

retrain = pd.DataFrame(rt, index=['Test RMSPE', 'Training time (s)']).T
retrain.to_csv(RES / 'retraining.csv'); retrain.round(4)
""")

code("""
fig, ax = plt.subplots(figsize=(9, 3.2))
r = retrain.iloc[:3]
ax.barh([s.replace('XGBoost - ', '') for s in r.index[::-1]], r['Test RMSPE'][::-1], color=['tab:green', 'tab:blue', 'tab:gray'])
for i, (v, t) in enumerate(zip(r['Test RMSPE'][::-1], r['Training time (s)'][::-1])): ax.text(v, i, f'  {v:.4f}  ({t:.0f}s)', va='center')
ax.set_xlim(0, r['Test RMSPE'].max() * 1.35); ax.set_title('XGBoost: effect of retraining on new data (test RMSPE, training time)')
save('26_retraining')
""")

md("## Save everything the app needs")

code("""
# store info + store averages used at prediction time, and the last 10 weeks of real sales for charts
store_c.to_csv(MOD / 'store_clean.csv', index=False)
stats.to_csv(MOD / 'store_stats.csv', index=False)
dow_stats.to_csv(MOD / 'store_dow_stats.csv', index=False)
recent = train_raw[(train_raw.Date > TRAIN_END - pd.Timedelta(days=70)) & (train_raw.Date <= TRAIN_END)][['Store', 'Date', 'Sales', 'Open', 'Promo', 'StateHoliday', 'SchoolHoliday']]
recent.to_csv(MOD / 'recent_sales.csv', index=False)
# the hold-out 6 weeks, used in the app as an example of "new data" for the update tab
newdata = train_raw[train_raw.Date >= VAL_START][['Store', 'DayOfWeek', 'Date', 'Sales', 'Customers', 'Open', 'Promo', 'StateHoliday', 'SchoolHoliday']]
newdata.to_csv(MOD / 'sample_new_data.csv', index=False)
te_err[['Store', 'Date', 'Sales', 'Pred']].to_csv(RES / 'test_predictions_best_model.csv', index=False)
meta = dict(best_model=best, test_rmspe=float(res.RMSPE.iloc[0]),
            test_median_ape=float(te_err.APE.median()),
            xgb_test_rmspe=float(RESULTS['XGBoost']['RMSPE']),
            xgb_params={k: v for k, v in XGB_PARAMS.items() if k not in ('nthread', 'seed')},
            train_end=str(TRAIN_END.date()), test_start=str(VAL_START.date()), features=FEATURES)
json.dump(meta, open(MOD / 'meta.json', 'w'), indent=2)
print(json.dumps(meta, indent=2)[:400])
""")

nbf.write(nb, '/home/claude/proj/notebooks/02_Modeling.ipynb')
print('written')
