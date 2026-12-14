"""Downloadable reports (PDF / CSV / JSON) built with ReportLab + matplotlib."""
import io, json
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

NAVY, CYAN = colors.HexColor("#050b1f"), colors.HexColor("#27c4ff")
SS = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=SS["Heading1"], textColor=colors.HexColor("#0a2a5e"), fontSize=17, spaceAfter=8)
BODY = ParagraphStyle("b", parent=SS["BodyText"], fontSize=9.5, leading=14)
NOTE = ParagraphStyle("n", parent=BODY, textColor=colors.HexColor("#8a1f1f"), fontSize=8.5)

DISCLAIMER = ("ASTRA reports are educational/analytical outputs. PHA status is a classification based on MOID and H; "
              "it is not an impact probability. Hypothetical simulations are not official impact predictions: "
              "reliable assessment requires uncertainty propagation and full gravitational modelling (e.g. NASA/JPL CNEOS).")


def fig_to_image(fig, width=16 * cm):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=160, bbox_inches="tight"); plt.close(fig); buf.seek(0)
    w, h = fig.get_size_inches(); return Image(buf, width=width, height=width * h / w)


def df_table(df, max_rows=30, col_widths=None):
    df = df.head(max_rows).copy()
    for c in df.select_dtypes("float").columns:
        df[c] = df[c].map(lambda v: f"{v:.4g}")
    data = [list(map(str, df.columns))] + df.astype(str).values.tolist()
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0a2a5e")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("FONTSIZE", (0, 0), (-1, -1), 7.5), ("GRID", (0, 0), (-1, -1), .25, colors.grey),
                           ("ROWBACKGROUNDS", (1, 0), (-1, -1), [colors.white, colors.HexColor("#eef4ff")])]))
    return t


def _cover(canvas, doc):
    canvas.saveState(); w, h = A4
    canvas.setFillColor(NAVY); canvas.rect(0, 0, w, h, fill=1, stroke=0)
    import random; random.seed(7)
    for _ in range(220):
        canvas.setFillColor(colors.Color(1, 1, 1, random.random() * .8)); canvas.circle(random.random() * w, random.random() * h, random.random() * 1.1, fill=1, stroke=0)
    canvas.setFillColor(colors.HexColor("#0d3b7a")); canvas.circle(w * .5, h * .30, 150, fill=1, stroke=0)
    canvas.setFillColor(colors.HexColor("#1565c0")); canvas.circle(w * .5 - 20, h * .30 + 20, 120, fill=1, stroke=0)
    canvas.setFillColor(CYAN); canvas.setFont("Helvetica-Bold", 54); canvas.drawCentredString(w / 2, h * .78, "ASTRA")
    canvas.setFont("Helvetica", 12); canvas.setFillColor(colors.white)
    canvas.drawCentredString(w / 2, h * .74, "ASTEROID THREAT INTELLIGENCE & RESEARCH PLATFORM")
    canvas.setFont("Helvetica-Bold", 20); canvas.drawCentredString(w / 2, h * .62, doc.report_title)
    canvas.setFont("Helvetica", 10); canvas.drawCentredString(w / 2, h * .58, f"Generated {datetime.utcnow():%Y-%m-%d %H:%M} UTC")
    canvas.restoreState()


def _page(canvas, doc):
    canvas.saveState(); canvas.setFont("Helvetica", 8); canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, 1.2 * cm, "ASTRA - " + doc.report_title); canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(title, sections) -> bytes:
    """sections: list of {heading, paras:[str], table:DataFrame|None, figs:[matplotlib Figure]}"""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm)
    doc.report_title = title
    story = [PageBreak()]
    for s in sections:
        story.append(Paragraph(s["heading"], H1))
        for p in s.get("paras", []): story += [Paragraph(p, BODY), Spacer(1, 6)]
        if s.get("table") is not None: story += [df_table(s["table"]), Spacer(1, 8)]
        for f in s.get("figs", []): story += [fig_to_image(f), Spacer(1, 8)]
    story += [Paragraph("Limitations & Disclaimer", H1), Paragraph(DISCLAIMER, NOTE)]
    doc.build(story, onFirstPage=_cover, onLaterPages=_page)
    return buf.getvalue()


# ---------- the four report types ----------
def asteroid_report(row, pred_a=None, pred_b=None, explanation=None):
    ident = pd.DataFrame({"field": ["Designation", "Name", "Known PHA label"],
                          "value": [row.get("pdes", "-"), row.get("full_name", "-"), "Yes" if row.get("pha") == 1 else "No"]})
    orb = pd.DataFrame({"parameter": [c for c in ["a", "e", "i", "om", "w", "ma", "q", "ad", "per", "moid", "H"] if c in row],
                        "value": [row[c] for c in ["a", "e", "i", "om", "w", "ma", "q", "ad", "per", "moid", "H"] if c in row]})
    figs = []
    if explanation is not None:
        fig, ax = plt.subplots(figsize=(6, 3)); ex = explanation.head(8)[::-1]
        ax.barh(ex.feature, ex.contribution, color=["#27c4ff" if v > 0 else "#c44" for v in ex.contribution])
        ax.set_title("Local explanation (occlusion): score change vs median"); figs.append(fig)
    paras = ["PHA status is a MOID/H-based classification and is <b>not</b> an impact probability."]
    if pred_a is not None: paras.append(f"Experiment A (with MOID, H) score: {pred_a[0]:.3f} - predicted PHA: {bool(pred_a[1])}")
    if pred_b is not None: paras.append(f"Experiment B (orbital-only) score: {pred_b[0]:.3f} - predicted PHA: {bool(pred_b[1])}")
    secs = [{"heading": "1. Identification", "table": ident}, {"heading": "2. Orbital parameters", "table": orb},
            {"heading": "3. Classification & explanation", "paras": paras, "figs": figs}]
    return build_pdf("Asteroid Assessment Report", secs), orb, {"identification": ident.to_dict("records"), "orbit": orb.to_dict("records"), "pred_a": pred_a, "pred_b": pred_b}


def dataset_report(df, qual):
    miss = pd.DataFrame({"column": list(qual["missing_per_column"]), "missing": list(qual["missing_per_column"].values())})
    figs = []
    num = df.select_dtypes("number")
    for c in [c for c in ["e", "i", "H", "moid"] if c in df][:4]:
        fig, ax = plt.subplots(figsize=(5, 2.6)); ax.hist(df[c].dropna(), bins=60, color="#27c4ff"); ax.set_title(f"Distribution of {c}"); figs.append(fig)
    secs = [{"heading": "1. Dataset description", "paras": [f"Rows in: {qual['rows_in']}, rows out: {qual['rows_out']}, columns: {df.shape[1]}."]},
            {"heading": "2. Data quality", "paras": [f"Duplicates removed: {qual['duplicates']}. Invalid rows removed: {qual['invalid_rows']}."], "table": miss},
            {"heading": "3. Statistical findings", "table": num.describe().T.reset_index().rename(columns={"index": "feature"})},
            {"heading": "4. Visualisations", "figs": figs}]
    return build_pdf("Dataset Analysis Report", secs), num.describe().T.reset_index(), {"quality": qual}


def model_report(comp: pd.DataFrame, curves_a=None, curves_b=None):
    from sklearn.metrics import roc_curve, precision_recall_curve
    figs = []
    for name, cv in [("A", curves_a), ("B", curves_b)]:
        if not cv: continue
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        for m, d in cv.items():
            f, t, _ = roc_curve(d["y"], d["score"]); p, r, _ = precision_recall_curve(d["y"], d["score"])
            ax[0].plot(f, t, label=m, lw=1); ax[1].plot(r, p, lw=1)
        ax[0].set_title(f"Experiment {name}: ROC"); ax[1].set_title(f"Experiment {name}: Precision-Recall"); ax[0].legend(fontsize=5); figs.append(fig)
    meth = ["Stratified 80/20 split (seed 42); imputation and scaling are fitted on the training fold only (inside the Pipeline).",
            "Class imbalance handled with class weights / scale_pos_weight; decision threshold tuned on training scores only.",
            "Experiment A uses orbital elements + MOID + H (largely reproduces the NASA PHA definition). Experiment B removes MOID and H to test what orbital geometry alone predicts."]
    cols = ["experiment", "model", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    secs = [{"heading": "1. Algorithms & methodology", "paras": meth},
            {"heading": "2. Performance metrics (PHA = positive class)", "table": comp[cols]},
            {"heading": "3. ROC and PR curves", "figs": figs},
            {"heading": "4. Conclusions", "paras": ["Experiment A is expected to score near-perfectly because PHA is defined by MOID and H; this measures label reproduction, not discovery. "
                                                     "Experiment B quantifies the residual predictive information in orbital shape/orientation alone."]}]
    return build_pdf("Model Evaluation Report", secs), comp, comp.to_dict("records")


def simulation_report(params, res, name="object"):
    from src.simulation.orbit import jd_to_iso
    fig, ax = plt.subplots(figsize=(5.5, 5.5)); ax.plot(res.pos[:, 0], res.pos[:, 1], color="#27c4ff", lw=1, label=name)
    ax.plot(res.earth[:, 0], res.earth[:, 1], color="#4a8", lw=.8, label="Earth"); ax.plot(0, 0, "o", color="gold"); ax.set_aspect("equal"); ax.legend()
    ax.set_xlabel("x (AU)"); ax.set_ylabel("y (AU)"); ax.set_title("Heliocentric ecliptic projection")
    fig2, ax2 = plt.subplots(figsize=(6, 2.6)); ax2.plot(res.t_jd - res.t_jd[0], res.dist_earth); ax2.set_yscale("log"); ax2.set_xlabel("days"); ax2.set_ylabel("Earth distance (AU)")
    summ = pd.DataFrame({"quantity": ["Minimum Earth distance (AU)", "Minimum distance (km)", "Date of minimum", "Relative energy drift"],
                         "value": [f"{res.min_dist_au:.5f}", f"{res.min_dist_au * 1.495978707e8:,.0f}", jd_to_iso(res.min_dist_jd), f"{res.energy_drift:.2e}"]})
    secs = [{"heading": "1. Initial conditions & parameters", "table": pd.DataFrame({"parameter": list(params), "value": list(params.values())})},
            {"heading": "2. Calculated trajectory", "table": summ, "figs": [fig, fig2]},
            {"heading": "3. Limitations", "paras": ["Point-mass Sun plus Earth perturbation only; no other planets, no Yarkovsky/radiation forces, no orbital uncertainty. "
                                                      "The minimum distance is a deterministic nominal value - <b>not</b> an impact probability."]}]
    traj = pd.DataFrame({"jd": res.t_jd, "x": res.pos[:, 0], "y": res.pos[:, 1], "z": res.pos[:, 2], "earth_dist_au": res.dist_earth})
    return build_pdf("Simulation Report", secs), traj, {"params": params, "min_dist_au": res.min_dist_au, "min_dist_jd": res.min_dist_jd}


def to_json(obj) -> bytes:
    return json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)).encode()
