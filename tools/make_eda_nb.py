import nbformat as nbf

nb = nbf.v4.new_notebook()
C = nb.cells
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 01 - Exploratory Data Analysis: Rossmann Store Sales

**Project:** Retail Sales Forecasting for Smarter Inventory Planning

**Dataset:** Rossmann Store Sales (Kaggle, 2015). `train.csv` has the daily sales of 1,115 Rossmann drug stores in Germany
from 1 Jan 2013 to 31 Jul 2015. `store.csv` has one row per store with its type, assortment, competition and promotion info.

In this notebook we:
1. check the data quality (missing values, closed days, gaps),
2. look at what drives sales (day of week, season, promotions, holidays, store type, competition),
3. write down the insights that shaped our features and models.

All plots are also saved in the `figures/` folder so we can reuse them in the report and the app.
""")

code("""
import sys, warnings
sys.path.append('..')
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from src.features import load_raw

sns.set_theme(style='whitegrid', palette='deep')
plt.rcParams['figure.dpi'] = 110
FIG = Path('../figures'); FIG.mkdir(exist_ok=True)
def save(name):
    plt.tight_layout(); plt.savefig(FIG / f'{name}.png', dpi=150, bbox_inches='tight'); plt.show()

train, store = load_raw()
print('train:', train.shape, ' store:', store.shape)
train.head()
""")

code("store.head()")

md("## 1. Data quality")

code("""
print('Date range:', train.Date.min().date(), 'to', train.Date.max().date())
print('Number of stores:', train.Store.nunique())
print()
print('Missing values in train.csv:', int(train.isna().sum().sum()))
print('Missing values in store.csv:')
print(store.isna().sum()[store.isna().sum() > 0])
""")

code("""
closed = (train.Open == 0).mean()
open_zero = ((train.Open == 1) & (train.Sales == 0)).sum()
days_per_store = train.groupby('Store').Date.nunique()
print(f'Share of rows where the store is closed: {closed:.1%}')
print(f'Rows where the store was open but sold nothing: {open_zero}')
print('Days of data per store:')
print(days_per_store.value_counts())
""")

code("""
# Which period is missing for the 180 stores with only 758 days?
short = days_per_store[days_per_store == 758].index
sub = train[train.Store.isin(short)]
cnt = sub.groupby(sub.Date.dt.to_period('M')).size()
cnt = cnt.reindex(pd.period_range('2013-01', '2015-07', freq='M'), fill_value=0)
fig, ax = plt.subplots(figsize=(10, 3))
ax.bar(range(len(cnt)), cnt.values, color='tab:orange')
ax.set_title('Rows per month for the 180 stores with missing data'); ax.set_ylabel('rows')
ax.set_xticks(range(0, len(cnt), 3)); ax.set_xticklabels([str(p) for p in cnt.index[::3]], rotation=45)
save('00_missing_period')
""")

md("""
**Notes on data quality**
- `train.csv` has no missing values. In `store.csv`, competition-open dates are missing for 354 stores and Promo2 dates
  for 544 stores. Promo2 dates are missing only because those stores never joined Promo2, so they are not real gaps.
  Only 3 stores have no competition distance; we treat them as having no competitor nearby.
- About 17% of the rows are days when the store was closed. Their sales are always 0, so we remove them from training
  and predict 0 for any closed day. Another 54 rows show a store as open with zero sales, which looks like a recording
  error, so we drop them too.
- 180 stores have no data from July to December 2014. We keep them, but this is one reason we use averages per store
  instead of a model that needs an unbroken daily history.
""")

md("## 2. What do sales look like?")

code("""
op = train[(train.Open == 1) & (train.Sales > 0)].merge(store, on='Store')
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
sns.histplot(op.Sales, bins=80, ax=ax[0]); ax[0].set_title(f'Daily sales (skew = {op.Sales.skew():.2f})')
sns.histplot(np.log1p(op.Sales), bins=80, ax=ax[1], color='tab:green'); ax[1].set_title(f'log(1 + sales) (skew = {np.log1p(op.Sales).skew():.2f})')
save('01_sales_distribution')
op.Sales.describe().round(0)
""")

md("""
Sales are skewed to the right: most days sit between 4,000 and 9,000, with a long tail of very busy days. After a log
transform the distribution is close to normal, so **all our models are trained on log(1 + Sales)**. Predictions are then
converted back to normal sales values.
""")

code("""
daily = op.groupby('Date').Sales.mean()
weekly = daily.resample('W').mean()
fig, ax = plt.subplots(figsize=(12, 3.8))
ax.plot(weekly.index, weekly.values, lw=1.2, alpha=0.8, label='weekly average')
ax.plot(weekly.index, weekly.rolling(8, center=True).mean(), lw=2.2, color='tab:red', label='8-week trend')
ax.set_title('Average sales per open store per day'); ax.set_ylabel('EUR'); ax.legend()
save('02_sales_over_time')
""")

md("""
We plot the average per open store instead of the total, because the total drops in the second half of 2014 only
because 180 stores are missing from the data. Sales per store are fairly stable and grow slowly (about 6,800 in 2013,
7,000 in 2014 and 7,100 in 2015), with a clear spike every December before Christmas. The weekly line still moves up
and down because promotions run every other week.
""")

md("## 3. Weekly and yearly patterns")

code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
dow = op.groupby('DayOfWeek').Sales.mean()
sns.barplot(x=dow.index, y=dow.values, ax=ax[0], color='tab:blue')
ax[0].set_xticklabels(['Mon','Tue','Wed','Thu','Fri','Sat','Sun']); ax[0].set_title('Average sales on open days'); ax[0].set_xlabel('')
open_share = train.groupby('DayOfWeek').Open.mean()
sns.barplot(x=open_share.index, y=open_share.values, ax=ax[1], color='tab:gray')
ax[1].set_xticklabels(['Mon','Tue','Wed','Thu','Fri','Sat','Sun']); ax[1].set_title('Share of stores open'); ax[1].set_xlabel('')
save('03_day_of_week')
print('Stores that ever open on Sunday:', train[(train.DayOfWeek == 7) & (train.Open == 1)].Store.nunique())
""")

md("""
- Monday is the busiest normal day (about 8,200 on average). Sales drop through the week and Saturday is the lowest.
- Almost every store is closed on Sunday. Only 33 stores ever open on Sunday, and they sell a lot when they do
  (they are probably in train stations or tourist areas). The model needs to learn this per store.
""")

code("""
op['Year'] = op.Date.dt.year; op['Month'] = op.Date.dt.month
fig, ax = plt.subplots(figsize=(10, 3.6))
sns.lineplot(data=op, x='Month', y='Sales', hue='Year', estimator='mean', errorbar=None, marker='o', ax=ax, palette='tab10')
ax.set_title('Average daily sales per month'); ax.set_xticks(range(1, 13))
save('04_month_seasonality')
""")

md("""
December is the strongest month every year (about 8,600 per store per day, 14% above November). There is a smaller bump
in spring and a dip in late summer. The pattern repeats each year, so month and week-of-year are useful features.
""")

md("## 4. Promotions and holidays")

code("""
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
sns.boxplot(data=op, x='Promo', y='Sales', ax=ax[0], showfliers=False)
ax[0].set_xticklabels(['No promo', 'Promo']); ax[0].set_title('Sales with and without Promo'); ax[0].set_xlabel('')
sns.barplot(data=op, x='DayOfWeek', y='Sales', hue='Promo', errorbar=None, ax=ax[1])
ax[1].set_title('Promo effect by weekday'); ax[1].set_xticklabels(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'])
up = op.groupby(['StoreType', 'Promo']).Sales.mean().unstack()
((up[1] / up[0] - 1) * 100).plot(kind='bar', ax=ax[2], color='tab:green')
ax[2].set_title('Promo uplift by store type (%)'); ax[2].set_xlabel('store type'); ax[2].tick_params(axis='x', rotation=0)
save('05_promo_effect')
print(op.groupby('Promo')[['Sales', 'Customers']].mean().round(0))
""")

md("""
Promotion is the strongest controllable driver. On promo days the average store sells **about 8,230 vs 5,930**, which is
+39%. Customers rise by only about 21%, so promos also make each customer spend more. Promos only run Monday to Friday.
The uplift is not the same for every store type (about +43% for type a, +18% for type b), so each store gets its own
promo uplift feature.
""")

code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
sh = op.groupby('StateHoliday').Sales.mean().reindex(['0', 'a', 'b', 'c'])
sns.barplot(x=['None', 'Public', 'Easter', 'Christmas'], y=sh.values, ax=ax[0], color='tab:purple')
ax[0].set_title('Sales of stores that open on state holidays')
sc = op.groupby('SchoolHoliday').Sales.mean()
sns.barplot(x=['No', 'Yes'], y=sc.values, ax=ax[1], color='tab:cyan'); ax[1].set_title('School holiday')
save('06_holidays')
print('Open rows on state holidays:', (op.StateHoliday != '0').sum())
""")

md("""
Most stores close on state holidays, so there are only about 900 open rows on those days. The few stores that do open
sell much more than usual. School holidays add a small boost (about +4%).
""")

md("## 5. Store type, assortment and competition")

code("""
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
sns.barplot(data=op, x='StoreType', y='Sales', order=list('abcd'), errorbar=None, ax=ax[0]); ax[0].set_title('Avg daily sales by store type')
op['SalesPerCustomer'] = op.Sales / op.Customers
sns.barplot(data=op, x='StoreType', y='SalesPerCustomer', order=list('abcd'), errorbar=None, ax=ax[1], color='tab:orange'); ax[1].set_title('Sales per customer by store type')
sns.barplot(data=op, x='Assortment', y='Sales', order=list('abc'), errorbar=None, ax=ax[2], color='tab:green'); ax[2].set_title('Avg daily sales by assortment')
save('07_store_type')
print(store.StoreType.value_counts().sort_index())
""")

md("""
- Type **b** stores (only 17 of them) sell the most per day, but each customer spends the least (about 5 EUR). They look
  like busy, high-traffic locations with small baskets.
- Type **d** stores have fewer customers but the highest basket (about 11 EUR per customer).
- The "b" (extra) assortment exists in only 9 stores, and they sell more than the others.
""")

code("""
per_store = op.groupby('Store').agg(AvgSales=('Sales', 'mean'), Dist=('CompetitionDistance', 'first'), Type=('StoreType', 'first'))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
sns.scatterplot(data=per_store, x='Dist', y='AvgSales', hue='Type', hue_order=list('abcd'), s=14, alpha=0.7, ax=ax[0])
ax[0].set_xscale('log'); ax[0].set_title('Competitor distance vs store avg sales'); ax[0].set_xlabel('distance to nearest competitor (m, log)')
sample = op.sample(30000, random_state=1)
sns.scatterplot(data=sample, x='Customers', y='Sales', s=5, alpha=0.3, ax=ax[1])
ax[1].set_title(f"Customers vs sales (r = {op[['Sales','Customers']].corr().iloc[0,1]:.2f})")
save('08_competition_customers')
print('Spearman correlation, distance vs avg sales:', per_store[['Dist', 'AvgSales']].corr(method='spearman').iloc[0, 1].round(3))
""")

md("""
- Surprisingly, distance to the nearest competitor has almost no relation to a store's sales (Spearman about -0.03).
  Stores with a competitor close by are usually in busy city centres, which balances out the competition.
- Customers and sales are strongly linked (r = 0.82). But we **cannot** use the daily customer count as a feature,
  because when we forecast next month we don't know how many customers will come. We only use each store's
  *historical average* number of customers.
""")

code("""
num = op[['Sales', 'Customers', 'Promo', 'SchoolHoliday', 'DayOfWeek', 'Month', 'CompetitionDistance', 'Promo2']].copy()
fig, ax = plt.subplots(figsize=(7, 5.2))
sns.heatmap(num.corr(), annot=True, fmt='.2f', cmap='RdBu_r', center=0, ax=ax, cbar=False)
ax.set_title('Correlation between numeric columns (open days)')
save('09_correlation')
""")

code("""
fig, ax = plt.subplots(figsize=(6, 3.4))
sns.barplot(data=op, x='Promo2', y='Sales', errorbar=None, ax=ax, color='tab:brown')
ax.set_xticklabels(['Not in Promo2', 'In Promo2']); ax.set_xlabel(''); ax.set_title('Avg sales: stores in Promo2 vs not')
save('10_promo2')
""")

md("""
Stores in the long-running Promo2 programme actually sell **less** on average (about 6,560 vs 7,350). Promo2 doesn't
reduce sales; Rossmann probably put weaker stores into it to push them. This is a good example of correlation not
meaning causation, so we keep Promo2 as a feature and let the models decide how to use it.
""")

md("""
## 6. Summary of insights and how they shaped the models

| # | Insight | What we did with it |
|---|---|---|
| 1 | Closed days always have 0 sales (17% of rows) | Removed from training; app predicts 0 when a store is closed |
| 2 | Sales are right-skewed | Trained on log(1 + Sales) |
| 3 | Strong weekly cycle, Sunday almost always closed | DayOfWeek feature + per-store weekday factor |
| 4 | December peak (+14% vs Nov), repeating every year | Month, WeekOfYear, DayOfYear features |
| 5 | Promo gives about +39% sales, and the effect differs by store | Promo flag + per-store promo uplift feature |
| 6 | Store size matters more than anything else | Per-store average sales and customers (from training period only) |
| 7 | Daily customers are known only after the fact | Not used as a feature (would leak the answer) |
| 8 | Competition distance is weakly related on its own | Kept, together with how long the competitor has been open |
| 9 | 180 stores miss 6 months of 2014 | Store averages instead of short lags; LSTM skips windows with gaps |
| 10 | Data is a time series | Time-based split: last 6 weeks (20 Jun to 31 Jul 2015) kept as test set, never seen in training |
""")

nbf.write(nb, '/home/claude/proj/notebooks/01_EDA.ipynb')
print('written')
