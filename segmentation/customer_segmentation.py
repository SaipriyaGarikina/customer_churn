"""
customer_segmentation.py — K-Means Clustering (v3 unique feature)
Run AFTER churn_analysis.py.
RUN: cd segmentation && python customer_segmentation.py
"""
import os, sys, logging, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
warnings.filterwarnings("ignore")

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR,"..","data")
CHART_DIR = os.path.join(BASE_DIR,"..","charts")
CLEAN_CSV = os.path.join(DATA_DIR,"cleaned_churn_data.csv")
SEG_CSV   = os.path.join(DATA_DIR,"customer_segments.csv")
os.makedirs(CHART_DIR,exist_ok=True)
logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s",datefmt="%H:%M:%S")
log=logging.getLogger(__name__)
RED,GREEN,BLUE,ORANGE="#e74c3c","#2ecc71","#2980b9","#e67e22"
COLORS=[BLUE,RED,GREEN,ORANGE,"#8e44ad"]
sns.set_theme(style="whitegrid",font_scale=1.05)

def _save(fig,name):
    fig.savefig(os.path.join(CHART_DIR,name),dpi=150,bbox_inches="tight",facecolor="white"); plt.close(fig)
    log.info("Saved: %s",name)

def main():
    print("\n"+"█"*55+"\n  K-MEANS CUSTOMER SEGMENTATION\n"+"█"*55+"\n")
    if not os.path.exists(CLEAN_CSV):
        log.error("Run churn_analysis.py first!"); sys.exit(1)
    df=pd.read_csv(CLEAN_CSV); log.info("Loaded %d rows",len(df))

    # Feature selection (no Churn label)
    num=["tenure","MonthlyCharges","TotalCharges","Service_Count"]
    feat=df[num].copy()
    feat["Contract"]=df["Contract"].map({"Month-to-month":0,"One year":1,"Two year":2})
    feat["Internet"]=df["InternetService"].map({"No":0,"DSL":1,"Fiber optic":2})
    feat.fillna(0,inplace=True)

    sc=StandardScaler(); X=sc.fit_transform(feat)

    # Elbow chart
    ks=range(2,9); inertias=[KMeans(n_clusters=k,random_state=42,n_init=10).fit(X).inertia_ for k in ks]
    fig,ax=plt.subplots(figsize=(9,5))
    ax.plot(list(ks),inertias,marker="o",color=BLUE,lw=2.5,markersize=8)
    ax.axvline(4,color=RED,ls="--",lw=2,label="Selected K=4")
    ax.set_title("Elbow Method — Choosing Optimal K",fontsize=15,fontweight="bold")
    ax.set_xlabel("Number of Clusters (K)",fontsize=12); ax.set_ylabel("Inertia",fontsize=12)
    ax.legend(fontsize=11)
    _save(fig,"chart_15_elbow_method.png")

    # K-Means K=4
    km=KMeans(n_clusters=4,random_state=42,n_init=15); df["Segment"]=km.fit_predict(X)
    prof=df.groupby("Segment").agg(tenure=("tenure","mean"),charges=("MonthlyCharges","mean"),
                                    churn=("Churn_Binary","mean"),n=("customerID","count")).round(2)
    # Name segments
    names={prof["churn"].idxmax():"At Risk",prof["tenure"].idxmax():"Loyal Champions",
           prof["charges"].idxmin():"Budget Users"}
    for s in range(4):
        if s not in names: names[s]="Big Spenders"
    df["Segment_Name"]=df["Segment"].map(names)

    # PCA scatter
    pca=PCA(n_components=2,random_state=42); X2=pca.fit_transform(X)
    fig,ax=plt.subplots(figsize=(11,7))
    for i,(seg,grp) in enumerate(pd.DataFrame({"PC1":X2[:,0],"PC2":X2[:,1],"Seg":df["Segment_Name"]}).groupby("Seg")):
        ax.scatter(grp["PC1"],grp["PC2"],c=COLORS[i],alpha=0.4,s=12,label=seg)
    ax.set_title("Customer Segments — K-Means (PCA View)",fontsize=15,fontweight="bold")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)"); ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    ax.legend(title="Segment",fontsize=11); _save(fig,"chart_16_segment_scatter.png")

    # Churn rate by segment
    sc2=df.groupby("Segment_Name").agg(Customers=("customerID","count"),Churn_Rate=("Churn_Binary","mean")).reset_index()
    sc2["Churn_Pct"]=(sc2["Churn_Rate"]*100).round(1); sc2.sort_values("Churn_Pct",ascending=False,inplace=True)
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    clrs=[RED if v==sc2["Churn_Pct"].max() else ORANGE if v>sc2["Churn_Pct"].mean() else GREEN for v in sc2["Churn_Pct"]]
    bars=axes[0].bar(sc2["Segment_Name"],sc2["Churn_Pct"],color=clrs,edgecolor="white",width=0.5)
    axes[0].set_title("Churn Rate by Segment",fontsize=14,fontweight="bold"); axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_ylim(0,sc2["Churn_Pct"].max()*1.3)
    for b,v in zip(bars,sc2["Churn_Pct"]): axes[0].text(b.get_x()+b.get_width()/2,b.get_height()+0.5,f"{v:.1f}%",ha="center",va="bottom",fontsize=12,fontweight="bold")
    axes[1].bar(sc2["Segment_Name"],sc2["Customers"],color=COLORS[:len(sc2)],edgecolor="white",width=0.5)
    axes[1].set_title("Customer Count per Segment",fontsize=14,fontweight="bold"); axes[1].set_ylabel("Customers")
    for b,v in zip(axes[1].patches,sc2["Customers"]): axes[1].text(b.get_x()+b.get_width()/2,b.get_height()+20,f"{v:,}",ha="center",va="bottom",fontsize=11,fontweight="bold")
    plt.suptitle("K-Means Segmentation Analysis",fontsize=15,fontweight="bold",y=1.02); plt.tight_layout()
    _save(fig,"chart_17_segment_analysis.png")

    # Profile heatmap
    pcols=["tenure","MonthlyCharges","TotalCharges","Service_Count","Churn_Binary"]
    sh=df.groupby("Segment_Name")[pcols].mean().round(2)
    sn=(sh-sh.min())/(sh.max()-sh.min()+1e-9)
    sn.columns=["Avg Tenure","Avg Monthly $","Avg Total $","Avg Services","Churn Rate"]
    fig,ax=plt.subplots(figsize=(10,5))
    sns.heatmap(sn,annot=sh.values,fmt=".1f",cmap="RdYlGn_r",ax=ax,linewidths=0.5,annot_kws={"size":11,"weight":"bold"},cbar_kws={"shrink":0.8})
    ax.set_title("Segment Profile Heatmap\n(Raw values shown; colour = relative level)",fontsize=14,fontweight="bold")
    plt.tight_layout(); _save(fig,"chart_18_segment_heatmap.png")

    df.to_csv(SEG_CSV,index=False)
    log.info("Segments saved -> data/customer_segments.csv")

    print("\n"+"="*55+"\n  SEGMENT SUMMARY\n"+"="*55)
    for seg in df["Segment_Name"].unique():
        sub=df[df["Segment_Name"]==seg]
        print(f"\n  {seg} ({len(sub):,} customers)")
        print(f"  Churn Rate    : {sub['Churn_Binary'].mean()*100:.1f}%")
        print(f"  Avg Tenure    : {sub['tenure'].mean():.0f} months")
        print(f"  Avg Monthly $ : ${sub['MonthlyCharges'].mean():.2f}")
        print(f"  Top Contract  : {sub['Contract'].value_counts().index[0]}")

    print("\n  INTERVIEW ANSWER:\n  'K-Means found 4 natural customer groups WITHOUT using Churn.\n   When I overlaid churn data, each segment had completely\n   different churn rates — enabling targeted retention actions\n   instead of one-size-fits-all campaigns.'\n")
    print("█"*55+"\n  SEGMENTATION COMPLETE!\n  Charts -> charts/ (chart_15 to chart_18)\n"+"█"*55+"\n")

if __name__=="__main__": main()
