# Retail Sales Forecasting for Smarter Inventory Planning

ML course project (FEHU '26).

**Live app:** https://rossmann-forecast-fehu.streamlit.app

We forecast the daily sales of 1,115 Rossmann stores up to 6 weeks ahead, compare
5 models, and deploy the best one in a Streamlit web app that also suggests how much stock to hold.

## Results (unseen test period: 20 Jun - 31 Jul 2015)

| Model | Test RMSPE | MAE (EUR) | R² | Training time | Model size |
|---|---|---|---|---|---|
| **XGBoost (deployed)** | **0.1225** | **584** | **0.921** | 58 s | 72.6 MB |
| LSTM | 0.1310 | 657 | 0.895 | 344 s | 0.6 MB |
| MLP with embeddings | 0.1326 | 671 | 0.892 | 52 s | 0.9 MB |
| Random Forest | 0.1385 | 670 | 0.895 | 40 s | 77.4 MB |
| Linear Regression | 0.1640 | 825 | 0.850 | 2 s | 0.005 MB |

Average of XGBoost + LSTM: RMSPE 0.1174. Full tables are in `results/`.

## Project structure

```
app.py                          Streamlit web app (4 tabs)
src/features.py                 data loading + feature engineering (shared by notebooks and app)
src/sequence.py                 builds the 28-day input windows for the LSTM
notebooks/01_EDA.ipynb          data quality checks, 11 plots, insights
notebooks/02_Modeling.ipynb     5 models, tuning, comparison, backtest, retraining test, error analysis
notebooks/03_Updating_With_New_Data.ipynb   how to update the model with a few weeks of new data
models/                         saved XGBoost model + small tables the app needs
results/                        all comparison tables as CSV
figures/                        every plot + app screenshots
data/                           put train.csv and store.csv here (see data/README.md)
tools/                          scripts that generate the notebooks and diagrams
```

## Run the app on your laptop

```bash
pip install -r requirements.txt
streamlit run app.py
```
The app opens at http://localhost:8501.

## Re-run the notebooks

```bash
pip install -r requirements-notebooks.txt
cd notebooks
jupyter notebook
```
Run 01, then 02 (about 15 minutes on a normal laptop CPU), then 03. Notebook 02 saves the models into `models/`.

## Deploy for free on Streamlit Community Cloud

1. Create a **public** GitHub repository and push this whole folder to it with git or GitHub Desktop.
   Use git rather than the GitHub website upload, because the website only accepts files under 25 MB and
   `models/xgboost.ubj` is 73 MB. Git accepts files up to 100 MB.
   ```bash
   git init
   git add .
   git commit -m "Rossmann sales forecasting app"
   git branch -M main
   git remote add origin https://github.com/<your-user>/<your-repo>.git
   git push -u origin main
   ```
   The `.gitignore` leaves out the large Random Forest, MLP and LSTM files because the app does not need them.
   The Rossmann data files are not in this repository; `data/README.md` says where to download them (only the notebooks need them).
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**, pick the repository, branch `main`
   and main file `app.py`, then click **Deploy**.
3. After 2-3 minutes you get a public link like `https://<name>.streamlit.app` to put in the report and video.

## Dataset

Rossmann Store Sales, Kaggle competition (2015): https://www.kaggle.com/c/rossmann-store-sales
