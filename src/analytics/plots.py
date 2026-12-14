import numpy as np, pandas as pd
import plotly.express as px, plotly.graph_objects as go
from sklearn.metrics import precision_recall_curve, roc_curve

LAYOUT = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(8,16,36,.4)",
              font=dict(color="#cfe3ff"), margin=dict(l=40, r=20, t=50, b=40))
PAL = {0: "#3d7bff", 1: "#ff5d8f"}


def style(fig):
    fig.update_layout(**LAYOUT); return fig


def pha_distribution(df):
    c = df["pha"].map({0: "Non-PHA", 1: "PHA"}).value_counts().reset_index()
    return style(px.bar(c, x="pha", y="count", color="pha", color_discrete_map={"Non-PHA": "#3d7bff", "PHA": "#ff5d8f"}, title="PHA vs non-PHA (log scale)", log_y=True))


def hist(df, col, log=False):
    d = df.assign(cls=df["pha"].map({0: "Non-PHA", 1: "PHA"}))
    return style(px.histogram(d, x=col, color="cls", nbins=80, barmode="overlay", opacity=.7, log_y=log,
                              color_discrete_map={"Non-PHA": "#3d7bff", "PHA": "#ff5d8f"}, title=f"Distribution of {col}"))


def scatter(df, x, y, sample=8000, logx=False, logy=False):
    d = df.sample(min(sample, len(df)), random_state=1).assign(cls=lambda t: t["pha"].map({0: "Non-PHA", 1: "PHA"}))
    return style(px.scatter(d, x=x, y=y, color="cls", opacity=.6, log_x=logx, log_y=logy, hover_name="full_name" if "full_name" in d else None,
                            color_discrete_map={"Non-PHA": "#3d7bff", "PHA": "#ff5d8f"}, title=f"{y} vs {x}"))


def corr(df):
    c = df.select_dtypes("number").drop(columns=[x for x in ["pha", "epoch"] if x in df], errors="ignore").corr()
    return style(px.imshow(c, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Orbital parameter correlation matrix"))


def model_comparison(comp, metric="pr_auc"):
    return style(px.bar(comp, x="model", y=metric, color="experiment", barmode="group", title=f"Model comparison - {metric}"))


def roc_pr(curves):
    f1, f2 = go.Figure(), go.Figure()
    for m, d in curves.items():
        fpr, tpr, _ = roc_curve(d["y"], d["score"]); p, r, _ = precision_recall_curve(d["y"], d["score"])
        f1.add_scatter(x=fpr, y=tpr, name=m, mode="lines"); f2.add_scatter(x=r, y=p, name=m, mode="lines")
    f1.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="grey"), showlegend=False)
    f1.update_layout(title="ROC curves", xaxis_title="FPR", yaxis_title="TPR"); f2.update_layout(title="Precision-Recall curves", xaxis_title="Recall", yaxis_title="Precision")
    return style(f1), style(f2)


def confusion(tn, fp, fn, tp, title="Confusion matrix"):
    return style(px.imshow([[tn, fp], [fn, tp]], text_auto=True, x=["Pred non-PHA", "Pred PHA"], y=["True non-PHA", "True PHA"],
                           color_continuous_scale="Blues", title=title))


def importance(imp, title="Feature importance"):
    return style(px.bar(imp.sort_values("importance"), x="importance", y="feature", orientation="h", title=title))


def local_explanation(ex):
    ex = ex.sort_values("contribution")
    return style(px.bar(ex, x="contribution", y="feature", orientation="h", color=ex.contribution > 0,
                        color_discrete_map={True: "#27c4ff", False: "#ff5d8f"}, title="Local explanation: score change vs training median"))
