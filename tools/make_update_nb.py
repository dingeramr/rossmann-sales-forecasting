import nbformat as nbf

nb = nbf.v4.new_notebook()
C = nb.cells
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 03 - Updating the deployed model with a few weeks of new data

In notebook 02 we saw that adding trees to an old XGBoost model with **5.5 months** of new data works well
(RMSPE 0.127 → 0.119). But in real life a store manager may only have a few **weeks** of new sales.
Here we test what works best in that case, using the 6 weeks after the training data (20 Jun - 31 Jul 2015)
as the "new data". This is the same logic used in the app's *Update model* tab.

For each test we learn from the earlier part of the new weeks and measure RMSPE on the later part.

Two methods:
1. **Add trees:** continue training the saved XGBoost model on the new rows only.
2. **Recalibrate store levels:** for each store, take the average log-error of the model on the new rows
   (how much the store is above/below the forecast lately) and shift its future forecasts by that amount.
   The shift is shrunk for stores with few new days: shift = mean error × n / (n + k).
""")

code("""
import sys, json, time, warnings
sys.path.append('..'); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, xgboost as xgb
import matplotlib.pyplot as plt, seaborn as sns
from src.features import FEATURES, build_features, rmspe
sns.set_theme(style='whitegrid')
M = '../models/'
store_c = pd.read_csv(M + 'store_clean.csv'); store_c['PromoInterval'] = store_c.PromoInterval.fillna('')
stats = pd.read_csv(M + 'store_stats.csv'); dow = pd.read_csv(M + 'store_dow_stats.csv')
meta = json.load(open(M + 'meta.json'))
base = xgb.Booster(); base.load_model(M + 'xgboost.ubj')
new = pd.read_csv(M + 'sample_new_data.csv', parse_dates=['Date'], dtype={'StateHoliday': str})
new = new[(new.Open == 1) & (new.Sales > 0)]
print('new rows:', len(new), '|', new.Date.min().date(), '->', new.Date.max().date())
""")

code("""
def run(frac, k=10, trees=((0.05, 10, 200), (0.02, 6, 100), (0.01, 3, 300))):
    cut = new.Date.quantile(frac)
    a, b = new[new.Date <= cut].copy(), new[new.Date > cut].copy()
    fa, fb = build_features(a, store_c, stats, dow), build_features(b, store_c, stats, dow)
    pb = np.expm1(base.predict(xgb.DMatrix(fb[FEATURES])))
    row = {'learn from': f"{a.Date.min():%d %b} - {a.Date.max():%d %b}", 'test on': f"{b.Date.min():%d %b} - {b.Date.max():%d %b}",
           'no update': rmspe(b.Sales, pb)}
    t0 = time.time()
    a['res'] = np.log(a.Sales.values) - np.log(np.expm1(base.predict(xgb.DMatrix(fa[FEATURES]))))
    g = a.groupby('Store').res.agg(['mean', 'size'])
    corr = g['mean'] * g['size'] / (g['size'] + k)
    row['recalibrate (k=10)'] = rmspe(b.Sales, pb * np.exp(b.Store.map(corr).fillna(0).values))
    row['recalibrate time (s)'] = time.time() - t0
    da = xgb.DMatrix(fa[FEATURES], np.log1p(fa.Sales))
    for eta, depth, n in trees:
        m = xgb.train({**meta['xgb_params'], 'eta': eta, 'max_depth': depth}, da, n, xgb_model=base.copy())
        row[f'add {n} trees (eta {eta}, depth {depth})'] = rmspe(b.Sales, np.expm1(m.predict(xgb.DMatrix(fb[FEATURES]))))
    return row

res = pd.DataFrame([run(0.5), run(0.7)], index=['50/50 split', '70/30 split'])
res.to_csv('../results/short_update_test.csv')
res.round(4).T
""")

code("""
cols = [c for c in res.columns if c not in ('learn from', 'test on', 'recalibrate time (s)')]
ax = res[cols].T.astype(float).plot(kind='barh', figsize=(9, 4))
ax.set_xlabel('RMSPE on the held-back new days (lower is better)'); ax.set_title('Updating with a few weeks of new data')
ax.invert_yaxis(); plt.tight_layout(); plt.savefig('../figures/27_short_update.png', dpi=150, bbox_inches='tight'); plt.show()
""")

md("""
## Conclusion
With only a few weeks of new data, **adding trees makes the model worse**: the new trees fit the noise of those
specific weeks. **Recalibrating each store's level** is fast (under a second) and lowers the error, because the most
useful thing a few weeks can tell us is whether a store is currently selling above or below its usual level.

So the app offers both: *recalibrate* for short updates and *add trees* when months of new data are available. Either
way, it only switches to the updated model if the error on the held-back days actually goes down.
""")

nbf.write(nb, '/home/claude/proj/notebooks/03_Updating_With_New_Data.ipynb')
print('written')
