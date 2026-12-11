import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
E_="#333"
def box(ax,x,y,w,h,t,fc,fs=9,b=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.08",fc=fc,ec=E_,lw=1))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,fontweight="bold" if b else "normal")
def arr(ax,a,b,ls="-"):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=11,lw=1.1,color=E_,linestyle=ls))
fig,ax=plt.subplots(figsize=(12,5.6),dpi=200); ax.set_xlim(0,12); ax.set_ylim(0,5.6); ax.axis("off")
G,B,O,Gr,P="#eeeeee","#dbe7f5","#fbe5cc","#dff0dc","#ece0f5"
# offline pipeline
ax.text(0.1,5.35,"OFFLINE: training pipeline (Jupyter notebooks)",fontsize=10,fontweight="bold")
box(ax,0.1,4.1,2.0,1.0,"Rossmann data\ntrain.csv (1.02M rows)\nstore.csv (1,115 stores)",G,8.5)
box(ax,2.5,4.1,2.0,1.0,"Cleaning + EDA\n(01_EDA.ipynb)",B,8.8)
box(ax,4.9,4.1,2.2,1.0,"Feature engineering\n22 features\n(src/features.py)",B,8.5)
box(ax,7.5,4.1,2.1,1.0,"Time split\ntrain: to 19 Jun 2015\ntest: last 6 weeks",B,8.3)
for x1,x2 in [(2.1,2.5),(4.5,4.9),(7.1,7.5)]: arr(ax,(x1,4.6),(x2,4.6))
ax.add_patch(FancyBboxPatch((9.9,1.95),2.0,3.15,boxstyle="round,pad=0.02,rounding_size=0.1",fc="white",ec=E_,lw=1,ls="--"))
ax.text(10.9,4.9,"5 models",ha="center",fontsize=9.5,fontweight="bold")
for i,m in enumerate(["Linear Regression","Random Forest","XGBoost","MLP + embeddings","LSTM (28-day window)"]):
    box(ax,10.05,4.3-i*0.47,1.7,0.38,m,O,7.8)
arr(ax,(9.6,4.6),(9.9,4.6))
box(ax,6.9,2.2,2.6,1.25,"Evaluation & selection\nRMSPE, MAE, R², time, size\nbacktest + retraining test",Gr,8.3)
arr(ax,(9.9,2.8),(9.5,2.8))
box(ax,7.15,0.35,2.1,1.1,"Best model saved\nxgboost.ubj\n+ store tables",Gr,8.5)
arr(ax,(8.2,2.2),(8.2,1.45))
# online app
ax.add_patch(FancyBboxPatch((0.1,0.15),6.3,3.3,boxstyle="round,pad=0.02,rounding_size=0.1",fc="#fafafa",ec=E_,lw=1))
ax.text(0.3,3.15,"ONLINE: Streamlit web app (app.py)",fontsize=10,fontweight="bold")
tabs=["Forecast\n+ stock level","Batch forecast\n(CSV upload)","Model\ncomparison","Update model\nwith new data","Data\ninsights"]
for i,t in enumerate(tabs): box(ax,0.3+i*1.2,1.85,1.1,0.95,t,P,7.4)
box(ax,0.3,0.4,2.6,0.9,"Store manager / analyst\n(browser)",G,8.5)
box(ax,3.4,0.4,2.7,0.9,"Forecast chart, stock level,\nSHAP explanation, CSV",G,8.2)
arr(ax,(1.6,1.3),(1.6,1.85)); arr(ax,(4.8,1.85),(4.8,1.3))
arr(ax,(7.15,1.1),(6.4,1.1))
arr(ax,(6.4,0.6),(7.15,0.6),ls="--")
ax.text(6.78,1.18,"load",fontsize=7.3,ha="center",style="italic")
ax.text(6.78,0.33,"new data\n→ +trees",fontsize=7.3,ha="center",style="italic",va="center")
fig.savefig("/home/claude/proj/figures/30_system_architecture.png",bbox_inches="tight",pad_inches=0.05,facecolor="white")
