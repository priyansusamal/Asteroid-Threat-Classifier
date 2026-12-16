"""ASTRA pages. Shared state lives in st.session_state:
raw_df, df (cleaned), qual, selected (asteroid name), sim (last simulation), activity (log)."""
import json
from datetime import datetime
from pathlib import Path
import joblib, numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
import streamlit.components.v1 as components

from src.analytics import plots
from src.data_collection import nasa
from src.models import predict as P
from src.preprocessing.pipeline import FEATURES_A, FEATURES_B, clean, normalise_columns, validate_schema
from src.report_generation import reports as R
from src.simulation import orbit as O
from src.simulation.three_view import build_html
from src.ui.theme import disclaimer, glass

ROOT = Path(__file__).resolve().parents[2]
CLEAN_PATH = ROOT / "data/processed/asteroids_clean.csv"
COMP_PATH = ROOT / "reports/model_comparison.csv"
MODULES = [("Dataset Lab", "", "Import, validate, clean and export asteroid data."),
           ("Analytics", "", "EDA, orbital analysis, model evaluation and explanations."),
           ("Simulation", "", "2D / 3D orbital simulator with hypothetical scenarios."),
           ("Threat Monitor", "", "NASA/JPL CAD, Sentry and PHA monitoring."),
           ("Reports", "", "Polished PDF, CSV and JSON scientific reports.")]


# ---------------- shared helpers ----------------
@st.cache_data(show_spinner=False)
def _load_csv(path, mtime):
    return pd.read_csv(path, low_memory=False)


def get_df():
    if "df" in st.session_state:
        return st.session_state["df"]
    if CLEAN_PATH.exists():
        return normalise_columns(_load_csv(str(CLEAN_PATH), CLEAN_PATH.stat().st_mtime))
    return None


def get_comp():
    return pd.read_csv(COMP_PATH) if COMP_PATH.exists() else None


def log(msg):
    st.session_state.setdefault("activity", []).insert(0, f"{datetime.now():%H:%M:%S}  {msg}")


def need_data(df):
    if df is None:
        st.info("No dataset loaded. Open **Dataset Lab** to upload a CSV or download NASA SBDB data.")
        return True
    return False


def pick_asteroid(df, key):
    names = df["full_name"].astype(str).tolist() if "full_name" in df else df.index.astype(str).tolist()
    default = names.index(st.session_state["selected"]) if st.session_state.get("selected") in names else 0
    name = st.selectbox("Asteroid", names, index=default, key=key)
    st.session_state["selected"] = name
    return df.iloc[names.index(name)]


def elements(row):
    return dict(a=float(row.a), e=float(row.e), i=float(row.i), om=float(row.om), w=float(row.w), ma=float(row.ma))


def epoch_of(row):
    v = row.get("epoch", np.nan)
    return float(v) if pd.notna(v) else 2460000.5


def go_to(page):
    st.session_state["nav"] = page


# ---------------- 01 Mission Control ----------------
def mission_control():
    st.markdown('<div class="hero"><div class="tag">ASTEROID THREAT INTELLIGENCE</div><h1>ASTRA</h1>'
                '<div class="tag">MISSION CONTROL &nbsp;·&nbsp; EXPLORE. ANALYSE. PREDICT. SIMULATE.</div><div class="earth"></div></div>',
                unsafe_allow_html=True)
    glass("<b>ASTRA</b> is an end-to-end asteroid intelligence platform: it collects NASA/JPL data, trains machine-learning classifiers for "
          "potentially hazardous asteroids (PHAs), propagates orbits numerically, cross-references official Sentry / close-approach records and "
          "exports scientific reports. <i>PHA classification ≠ impact probability.</i>")
    df, comp = get_df(), get_comp()
    n_models = sum(1 for _ in (ROOT / "models").glob("experiment_*/*.joblib"))
    c = st.columns(4)
    c[0].metric("Raw NEO records", f"{len(st.session_state['raw_df']):,}" if "raw_df" in st.session_state else (f"{len(df):,}" if df is not None else "—"))
    c[1].metric("Known PHA labels", f"{int(df['pha'].notna().sum()):,}" if df is not None and "pha" in df else "—")
    c[2].metric("Trained models", n_models)
    if comp is not None:
        b = comp.sort_values("pr_auc", ascending=False).iloc[0]
        c[3].metric("Best PR-AUC", f"{b.pr_auc:.3f}", f"Exp {b.experiment} · {b.model}")
    else:
        c[3].metric("Best PR-AUC", "—", "train models first")
    st.subheader("Platform modules")
    cols = st.columns(5)
    for col, (name, icon, desc) in zip(cols, MODULES):
        with col:
            glass(f"<div style='font-size:2rem'>{icon}</div><b>{name}</b><br><span style='font-size:.85rem;opacity:.8'>{desc}</span>")
            st.button("Open", key=f"open_{name}", on_click=go_to, args=(name,), use_container_width=True)
    l, r = st.columns([3, 2])
    with l:
        st.subheader("Recent classification activity")
        act = st.session_state.get("activity", [])
        st.code("\n".join(act[:8]) if act else "No activity yet - classify an asteroid in Analytics → Individual Asteroid.")
    with r:
        st.subheader("NASA / JPL data source status")
        if st.button("Check services"):
            with st.spinner("Pinging JPL..."):
                st.session_state["status"] = nasa.status()
        for k, v in st.session_state.get("status", {}).items():
            st.markdown(f"{'' if v else ''} **{k}** — {'online' if v else 'unreachable'}")


# ---------------- 02 Dataset Lab ----------------
def dataset_lab():
    st.header("Dataset Lab")
    tabs = st.tabs(["Import", "NASA datasets", "Preview", "Feature explorer", "Data quality", "Visualise", "Preprocess & Export", "Train"])
    raw = st.session_state.get("raw_df")
    with tabs[0]:
        up = st.file_uploader("Upload CSV", type="csv")
        if up:
            d = pd.read_csv(up, low_memory=False); v = validate_schema(d)
            st.write(f"{len(d):,} rows × {d.shape[1]} columns")
            st.markdown(f"- Target `pha`: {'' if v['has_target'] else ''}\n- Orbital elements {', '.join(['a','e','i','om','w','ma'])}: "
                        f"{'' if not v['missing_base'] else ' missing ' + ', '.join(v['missing_base'])}\n"
                        f"- `moid`, `H` (Experiment A): {'' if not v['missing_exp_a'] else ' missing ' + ', '.join(v['missing_exp_a'])}")
            if v["experiment_b_ready"]:
                st.success("Compatible with Experiment B" + (" and Experiment A." if v["experiment_a_ready"] else " (Experiment A unavailable)."))
                if st.button("Accept dataset into ML pipeline"):
                    st.session_state["raw_df"] = normalise_columns(d); st.session_state.pop("df", None); log(f"Imported {up.name}"); st.rerun()
            else:
                st.error("Dataset rejected: it lacks the columns required for asteroid classification.")
    with tabs[1]:
        st.write("Download the SBDB catalogue via the JPL Query API (needs internet).")
        lim = st.number_input("Row limit (0 = all)", 0, 100000, 0)
        if st.button("Fetch from NASA/JPL SBDB"):
            try:
                with st.spinner("Querying SBDB..."):
                    d = nasa.fetch_sbdb(limit=lim or None)
                (ROOT / "data/raw").mkdir(parents=True, exist_ok=True); d.to_csv(ROOT / "data/raw/sbdb_neo.csv", index=False)
                st.session_state["raw_df"] = normalise_columns(d); st.session_state.pop("df", None); log(f"Fetched {len(d):,} SBDB records"); st.success(f"{len(d):,} records")
            except nasa.NasaAPIError as e:
                st.error(f"NASA API unavailable: {e}")
        local = sorted((ROOT / "data").glob("*/*.csv"))
        if local:
            f = st.selectbox("…or load a local file", local, format_func=lambda p: str(p.relative_to(ROOT)))
            if st.button("Load local file"):
                st.session_state["raw_df"] = normalise_columns(pd.read_csv(f, low_memory=False)); st.session_state.pop("df", None); st.rerun()
    cur = get_df() if raw is None else raw
    if cur is None:
        for t in tabs[2:7]: t.info("Load a dataset first.")
    else:
        with tabs[2]: st.dataframe(cur.head(500), use_container_width=True, height=420)
        with tabs[3]:
            info = pd.DataFrame({"dtype": cur.dtypes.astype(str), "non-null": cur.notna().sum(), "unique": cur.nunique()})
            st.dataframe(info, use_container_width=True)
            st.dataframe(cur.describe().T, use_container_width=True)
        with tabs[4]:
            miss = cur.isna().sum().rename("missing").to_frame().assign(pct=lambda t: 100 * t.missing / len(cur))
            st.dataframe(miss, use_container_width=True)
            c = st.columns(3); c[0].metric("Duplicate rows", int(cur.duplicated().sum()))
            c[1].metric("e outside [0,1)", int(((cur.get("e", pd.Series(dtype=float)) < 0) | (cur.get("e", pd.Series(dtype=float)) >= 1)).sum()))
            c[2].metric("a ≤ 0", int((cur.get("a", pd.Series(dtype=float)) <= 0).sum()))
        with tabs[5]:
            num = cur.select_dtypes("number").columns.tolist(); col = st.selectbox("Column", num)
            kind = st.radio("Plot", ["Histogram", "Box"], horizontal=True)
            fig = go.Figure(go.Histogram(x=cur[col], nbinsx=80) if kind == "Histogram" else go.Box(y=cur[col], name=col))
            st.plotly_chart(plots.style(fig), use_container_width=True)
        with tabs[6]:
            if raw is not None and st.button("Run cleaning pipeline"):
                d, q = clean(raw); st.session_state["df"], st.session_state["qual"] = d, q
                CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True); d.to_csv(CLEAN_PATH, index=False); log(f"Cleaned dataset: {len(d):,} rows")
            if "qual" in st.session_state:
                q = st.session_state["qual"]; st.json({k: v for k, v in q.items() if k != "missing_per_column"})
            d = st.session_state.get("df")
            if d is not None:
                st.download_button("Download cleaned CSV", d.to_csv(index=False).encode(), "asteroids_clean.csv", "text/csv")
    with tabs[7]:
        d = st.session_state.get("df")
        if d is None: st.info("Run the cleaning pipeline first.")
        else:
            fast = st.checkbox("Fast mode (fewer trees)", True)
            v = validate_schema(d)
            if not v["experiment_a_ready"]: st.warning("Experiment A needs moid and H; training will fail without them.")
            if st.button("Train Experiments A and B (8 algorithms each)"):
                from src.models import train
                d.to_csv(CLEAN_PATH, index=False)
                with st.spinner("Training... (SVM/KNN can take a minute)"):
                    train.main(str(CLEAN_PATH), fast)
                log("Trained Experiments A & B"); st.success("Done - see Analytics → Machine Learning.")


# ---------------- 03 Analytics ----------------
def analytics():
    df = get_df()
    with st.sidebar:
        sec = st.radio("Analytics", ["A · Exploratory", "B · Orbital", "C · Machine learning", "D · Individual asteroid"])
    st.header("Asteroid Analytics")
    if need_data(df): return
    if sec.startswith("A"):
        c = st.columns(2)
        c[0].plotly_chart(plots.pha_distribution(df), use_container_width=True)
        for k, col in enumerate([x for x in ["moid", "e", "i", "H"] if x in df]):
            c[(k + 1) % 2].plotly_chart(plots.hist(df, col, log=True), use_container_width=True)
    elif sec.startswith("B"):
        c = st.columns(2)
        c[0].plotly_chart(plots.scatter(df, "a", "e", logx=True), use_container_width=True)
        if "moid" in df and "H" in df: c[1].plotly_chart(plots.scatter(df, "H", "moid", logy=True), use_container_width=True)
        if "q" in df: c[0].plotly_chart(plots.scatter(df, "q", "e"), use_container_width=True)
        c[1].plotly_chart(plots.corr(df), use_container_width=True)
    elif sec.startswith("C"):
        comp = get_comp()
        if comp is None: st.info("Train models in Dataset Lab → Train (or `python -m src.models.train`)."); return
        disclaimer("Experiment A (with MOID & H) mostly learns to <b>reproduce the NASA PHA definition</b>. Experiment B (orbital-only) shows how much "
                   "predictive information remains without those defining features.")
        m = st.selectbox("Metric", ["pr_auc", "roc_auc", "f1", "precision", "recall"])
        st.plotly_chart(plots.model_comparison(comp, m), use_container_width=True)
        st.dataframe(comp.drop(columns=["tn", "fp", "fn", "tp"]).style.format(precision=4), use_container_width=True)
        exp = st.radio("Experiment", ["A", "B"], horizontal=True); sub = comp[comp.experiment == exp]
        mname = st.selectbox("Model", sub.model.tolist()); r = sub[sub.model == mname].iloc[0]
        fname = mname.lower().replace(" ", "_").replace("(", "").replace(")", "")
        curves = joblib.load(ROOT / f"models/experiment_{exp.lower()}/curves.joblib")
        c = st.columns(3); roc, pr = plots.roc_pr({mname: curves[mname]})
        c[0].plotly_chart(roc, use_container_width=True); c[1].plotly_chart(pr, use_container_width=True)
        c[2].plotly_chart(plots.confusion(r.tn, r.fp, r.fn, r.tp), use_container_width=True)
        b = P.load_named(exp, fname); imp = P.feature_importance(b) if b else None
        if imp is not None: st.plotly_chart(plots.importance(imp, f"Feature importance - {mname}"), use_container_width=True)
    else:
        row = pick_asteroid(df, "an_pick")
        st.dataframe(row[[c for c in ["pdes", "full_name", "a", "e", "i", "om", "w", "ma", "q", "ad", "per", "moid", "H", "pha"] if c in row.index]].to_frame("value"))
        out = {}
        for exp in ["a", "b"]:
            b = P.load_best(exp)
            if b is None: continue
            try:
                s, lab = P.predict_row(b, row); out[exp] = (s, lab)
                ref = joblib.load(ROOT / f"models/experiment_{exp}/reference.joblib")["X_ref"]
                st.subheader(f"Experiment {exp.upper()} · {b['model']}")
                st.write(f"Score **{s:.3f}** → predicted **{'PHA' if lab else 'non-PHA'}** (NASA label: {'PHA' if row.get('pha') == 1 else 'non-PHA'})")
                ex = P.explain_row(b, row, ref); st.plotly_chart(plots.local_explanation(ex), use_container_width=True)
                st.session_state[f"ex_{exp}"] = ex
            except KeyError as e:
                st.warning(f"Missing feature for experiment {exp.upper()}: {e}")
        if out:
            st.session_state["pred"] = out; log(f"Classified {row.get('full_name', '?')}")
        else: st.info("No trained models found.")
        c = st.columns(2)
        c[0].button("Send to Simulator →", on_click=go_to, args=("Simulation",)); c[1].button("Open in Threat Monitor →", on_click=go_to, args=("Threat Monitor",))


# ---------------- 04 Orbital Simulator ----------------
def _earth_path():
    return O.orbit_path(O.EARTH["a"], O.EARTH["e"], O.EARTH["i"], O.EARTH["om"], O.EARTH["w"])


def simulation():
    st.header("Orbital Simulator")
    df = get_df()
    if need_data(df): return
    row = pick_asteroid(df, "sim_pick"); el = elements(row); ep = epoch_of(row)
    disclaimer("Hypothetical simulations are <b>not official impact predictions</b>. Reliable impact assessment requires uncertainty propagation and full gravitational modelling.")
    t2, t3, th = st.tabs(["2D Orbital Simulator", "3D Solar System", "Hypothetical Scenario"])
    q, Q = O.apsides(el["a"], el["e"]); n = O.K / el["a"] ** 1.5
    with t2:
        period = 2 * np.pi / n
        day = st.slider("Time since epoch (days)", 0.0, float(period), 0.0, float(period) / 400)
        path = O.orbit_path(el["a"], el["e"], el["i"], el["om"], el["w"]); ep_path = _earth_path()
        pos = O.elements_to_state(**el, dM=n * day)[0]; epos = O.earth_position(ep + day)[0]
        peri = O.elements_to_state(**{**el, "ma": 0.0})[0]; apo = O.elements_to_state(**{**el, "ma": 180.0})[0]
        f = go.Figure()
        f.add_scatter(x=[0], y=[0], mode="markers", marker=dict(size=18, color="gold"), name="Sun")
        f.add_scatter(x=ep_path[:, 0], y=ep_path[:, 1], mode="lines", line=dict(color="#4aa8ff"), name="Earth orbit")
        f.add_scatter(x=path[:, 0], y=path[:, 1], mode="lines", line=dict(color="#ff5d8f"), name="Asteroid orbit")
        f.add_scatter(x=[epos[0]], y=[epos[1]], mode="markers", marker=dict(size=10, color="#4aa8ff"), name="Earth")
        f.add_scatter(x=[pos[0]], y=[pos[1]], mode="markers", marker=dict(size=9, color="#ff5d8f"), name="Asteroid")
        f.add_scatter(x=[peri[0]], y=[peri[1]], mode="markers+text", text=["perihelion"], textposition="top center", marker=dict(color="#00ffcc", symbol="diamond"), name="Perihelion")
        f.add_scatter(x=[apo[0]], y=[apo[1]], mode="markers+text", text=["aphelion"], textposition="top center", marker=dict(color="#ff66cc", symbol="diamond"), name="Aphelion")
        f.update_yaxes(scaleanchor="x"); f.update_layout(height=640, title="Ecliptic-plane projection (AU)")
        st.plotly_chart(plots.style(f), use_container_width=True)
        c = st.columns(5); c[0].metric("a (AU)", f"{el['a']:.3f}"); c[1].metric("e", f"{el['e']:.3f}"); c[2].metric("i (°)", f"{el['i']:.2f}")
        c[3].metric("Perihelion q (AU)", f"{q:.3f}"); c[4].metric("Aphelion Q (AU)", f"{Q:.3f}")
    with t3:
        extra = st.multiselect("Additional asteroids", df["full_name"].astype(str).tolist()[:2000], max_selections=5)
        yrs = st.slider("Animation span (years)", 0.5, 10.0, 2.0, 0.5); N = 480
        t = np.linspace(0, yrs * 365.25, N); dates = [O.jd_to_iso(ep + x) for x in t]
        rows = [row] + [df[df["full_name"].astype(str) == nm].iloc[0] for nm in extra]; bodies = []
        for k, r in enumerate(rows):
            e_ = elements(r); nn = O.K / e_["a"] ** 1.5; q_, Q_ = O.apsides(e_["a"], e_["e"])
            bodies.append(dict(name=str(r.get("full_name", "asteroid")), color=["#ff5d8f", "#ffd24a", "#7dff9a", "#c58bff", "#ff9d2e", "#66ddff"][k % 6],
                               path=O.orbit_path(e_["a"], e_["e"], e_["i"], e_["om"], e_["w"]),
                               track=np.array([O.elements_to_state(**e_, dM=nn * x)[0] for x in t]), a=e_["a"], e=e_["e"], i=e_["i"], q=q_, Q=Q_,
                               peri=O.elements_to_state(**{**e_, "ma": 0.0})[0], apo=O.elements_to_state(**{**e_, "ma": 180.0})[0],
                               note=f"NASA PHA label: {'yes' if r.get('pha') == 1 else 'no'}"))
        planets = O.planet_data(ep + t)
        html = build_html(_earth_path(), O.earth_position(ep + t), dates, bodies, planets, height=700)
        components.html(html, height=710)
        st.caption("Two-body Keplerian animation for visualisation; use the Hypothetical tab for numerical propagation with Earth perturbation. "
                   "Body sizes are exaggerated; the asteroid belt is decorative.")
    with th:
        c = st.columns(3)
        a = c[0].slider("Semi-major axis (AU)", 0.3, 6.0, float(np.clip(el["a"], .3, 6)), 0.005)
        e = c[0].slider("Eccentricity", 0.0, 0.95, float(np.clip(el["e"], 0, .95)), 0.005)
        inc = c[1].slider("Inclination (°)", 0.0, 90.0, float(np.clip(el["i"], 0, 90)), 0.1)
        ma = c[1].slider("Initial mean anomaly (°)", 0.0, 360.0, float(el["ma"] % 360), 1.0)
        yrs = c[2].slider("Duration (years)", 0.5, 20.0, 5.0, 0.5)
        dv = [c[2].number_input(f"Δv {ax} (km/s)", -5.0, 5.0, 0.0, 0.01, key=f"dv{ax}") for ax in "xyz"]
        pert = st.checkbox("Include Earth gravitational perturbation", True)
        if st.button("Run numerical propagation", type="primary"):
            with st.spinner("Integrating (DOP853)..."):
                base = O.propagate(**el, epoch_jd=ep, years=yrs, include_earth=pert)
                mod = O.propagate(a, e, inc, el["om"], el["w"], ma, ep, yrs, dv, pert)
            params = dict(a=a, e=e, i=inc, om=el["om"], w=el["w"], ma=ma, dv_x=dv[0], dv_y=dv[1], dv_z=dv[2], years=yrs, epoch_jd=ep, earth_perturbation=pert)
            st.session_state["sim"] = dict(base=base, mod=mod, params=params, name=str(row.get("full_name", "object"))); log(f"Simulated {yrs}y scenario")
        s = st.session_state.get("sim")
        if s:
            b, m = s["base"], s["mod"]; f = go.Figure()
            f.add_scatter3d(x=[0], y=[0], z=[0], mode="markers", marker=dict(size=7, color="gold"), name="Sun")
            for res, nm, col in [(b, "Baseline", "#7a8aa8"), (m, "Hypothetical", "#ff5d8f")]:
                f.add_scatter3d(x=res.pos[:, 0], y=res.pos[:, 1], z=res.pos[:, 2], mode="lines", line=dict(color=col, width=3), name=nm)
            f.add_scatter3d(x=m.earth[:, 0], y=m.earth[:, 1], z=m.earth[:, 2], mode="lines", line=dict(color="#4aa8ff"), name="Earth")
            f.update_layout(height=600, scene=dict(aspectmode="data")); st.plotly_chart(plots.style(f), use_container_width=True)
            c = st.columns(4)
            c[0].metric("Baseline min distance (AU)", f"{b.min_dist_au:.4f}"); c[1].metric("Hypothetical min distance (AU)", f"{m.min_dist_au:.4f}", f"{m.min_dist_au - b.min_dist_au:+.4f}")
            c[2].metric("Date of closest approach", O.jd_to_iso(m.min_dist_jd)); c[3].metric("Energy drift (numerical)", f"{m.energy_drift:.1e}")
            st.caption("1 lunar distance ≈ 0.00257 AU. Nominal deterministic orbit only - no covariance, no other planets.")

            # cinematic replay of the numerically integrated orbits
            st.subheader("Cinematic replay (numerical trajectories)")
            idx = np.linspace(0, len(m.pos) - 1, 480).astype(int)
            hb = [dict(name="Baseline", color="#7a8aa8", path=b.pos, track=b.pos[idx], a=el["a"], e=el["e"], i=el["i"], q=q, Q=Q, note="numerical propagation"),
                  dict(name="Hypothetical", color="#ff5d8f", path=m.pos, track=m.pos[idx], a=a, e=e, i=inc, q=a * (1 - e), Q=a * (1 + e), note="numerical propagation")]
            dts = [O.jd_to_iso(x) for x in m.t_jd[idx]]
            components.html(build_html(m.earth, m.earth[idx], dts, hb, O.planet_data(m.t_jd[idx]), height=650), height=660)
            st.button("Generate simulation report →", on_click=go_to, args=("Reports",))


# ---------------- 05 Threat Monitor ----------------
def threat_monitor():
    st.header("Threat Monitor")
    disclaimer("<b>PHA classification ≠ impact probability.</b> A PHA is defined by MOID ≤ 0.05 AU and H ≤ 22. Only NASA Sentry/ESA NEOCC risk tables give impact probabilities.")
    df = get_df()
    tabs = st.tabs(["NEO Explorer", "Close Approach", "NASA Sentry", "PHA Monitor", "Threat Assessment"])
    with tabs[0]:
        if need_data(df): pass
        else:
            c = st.columns(3); hmax = c[0].slider("Max H", 10.0, 33.0, 25.0) if "H" in df else 99
            emax = c[1].slider("Max eccentricity", 0.0, 1.0, 1.0); only = c[2].checkbox("Only PHA-labelled")
            d = df[(df.get("H", 0) <= hmax) & (df.e <= emax)] if "H" in df else df[df.e <= emax]
            d = d[d.pha == 1] if only else d
            st.write(f"{len(d):,} objects"); st.dataframe(d.head(1000), use_container_width=True, height=420)
    with tabs[1]:
        c = st.columns(4); des = c[0].text_input("Designation (blank = all NEOs)", ""); dmin = c[1].text_input("From", "now"); dmax = c[2].text_input("To", "+60"); dist = c[3].text_input("Max dist (AU)", "0.05")
        if st.button("Query JPL Close Approach Data"):
            try:
                cad = nasa.fetch_close_approaches(des or None, dmin, dmax, dist)
                st.session_state["cad"] = cad
            except nasa.NasaAPIError as e: st.error(f"CAD API error: {e}")
        cad = st.session_state.get("cad")
        if cad is not None and len(cad):
            st.dataframe(cad, use_container_width=True)
            if "dist" in cad: st.plotly_chart(plots.style(go.Figure(go.Scatter(x=cad["cd"], y=cad["dist"] * 149597870.7 / 384400, mode="markers")).update_layout(title="Approach distance (lunar distances)", yaxis_type="log")), use_container_width=True)
    with tabs[2]:
        st.caption("Official NASA/JPL Sentry impact-monitoring records.")
        if st.button("Load Sentry risk table"):
            try: st.session_state["sentry"] = nasa.fetch_sentry_list()
            except nasa.NasaAPIError as e: st.error(f"Sentry API error: {e}")
        s = st.session_state.get("sentry")
        if s is not None and len(s):
            st.dataframe(s.sort_values("ps_cum", ascending=False), use_container_width=True, height=420)
            st.caption("ip = cumulative impact probability; ps_cum = cumulative Palermo Scale; ts_max = max Torino Scale.")
    with tabs[3]:
        if need_data(df): pass
        elif "moid" in df and "H" in df:
            crit = (df.moid <= 0.05) & (df.H <= 22); lab = df.pha == 1
            c = st.columns(3); c[0].metric("Labelled PHA", int(lab.sum())); c[1].metric("Meet MOID/H criteria", int(crit.sum())); c[2].metric("Label/criteria mismatch", int((crit != lab).sum()))
            st.dataframe(df[lab].sort_values("moid").head(500), use_container_width=True, height=380)
        else: st.info("Dataset lacks moid/H.")
    with tabs[4]:
        if need_data(df): return
        row = pick_asteroid(df, "tm_pick"); st.session_state["selected"] = str(row.get("full_name"))
        c = st.columns(3)
        with c[0]:
            st.subheader("Classification (ML)")
            for exp in "ab":
                b = P.load_best(exp)
                if b:
                    try: s, lab = P.predict_row(b, row); st.write(f"Exp {exp.upper()}: score {s:.3f} → **{'PHA' if lab else 'non-PHA'}**")
                    except KeyError: st.write(f"Exp {exp.upper()}: missing features")
            st.write(f"NASA label: **{'PHA' if row.get('pha') == 1 else 'non-PHA'}**")
        with c[1]:
            st.subheader("Official Sentry")
            if st.button("Look up in Sentry"):
                try:
                    js = nasa.fetch_sentry_object(str(row.get("pdes", "")).strip()); st.session_state["sentry_obj"] = js
                except nasa.NasaAPIError as e: st.error(str(e))
            js = st.session_state.get("sentry_obj")
            if js:
                if "summary" in js: sm = js["summary"]; st.metric("Impact probability", sm.get("ip", "?")); st.write(f"Palermo cum.: {sm.get('ps_cum')} · Torino max: {sm.get('ts_max')}")
                else: st.success("Not listed on Sentry (no impact solutions currently found).")
        with c[2]:
            st.subheader("Next approaches")
            if st.button("Query CAD for this object"):
                try: st.session_state["cad_obj"] = nasa.fetch_close_approaches(str(row.get("pdes", "")).strip(), "now", "+365", "0.2")
                except nasa.NasaAPIError as e: st.error(str(e))
            if st.session_state.get("cad_obj") is not None: st.dataframe(st.session_state["cad_obj"][["cd", "dist", "v_rel"]] if len(st.session_state["cad_obj"]) else pd.DataFrame())
        st.button("Generate asteroid report →", on_click=go_to, args=("Reports",))


# ---------------- 06 Report Centre ----------------
def _downloads(prefix, pdf, df_csv, js):
    c = st.columns(3)
    c[0].download_button("⬇ PDF", pdf, f"{prefix}.pdf", "application/pdf", key=f"{prefix}_pdf")
    c[1].download_button("⬇ CSV", df_csv.to_csv(index=False).encode(), f"{prefix}.csv", "text/csv", key=f"{prefix}_csv")
    c[2].download_button("⬇ JSON", R.to_json(js), f"{prefix}.json", "application/json", key=f"{prefix}_json")
    (ROOT / "reports/generated").mkdir(parents=True, exist_ok=True); (ROOT / "reports/generated" / f"{prefix}.pdf").write_bytes(pdf)


def reports():
    st.header("Report Centre")
    df = get_df()
    t = st.tabs(["Asteroid Assessment", "Dataset Analysis", "Model Evaluation", "Simulation"])
    with t[0]:
        if not need_data(df):
            row = pick_asteroid(df, "rp_pick")
            if st.button("Generate asteroid report"):
                preds = st.session_state.get("pred", {})
                pdf, tab, js = R.asteroid_report(row.to_dict(), preds.get("a"), preds.get("b"), st.session_state.get("ex_b", st.session_state.get("ex_a")))
                st.session_state["rep_ast"] = (pdf, tab, js)
            if "rep_ast" in st.session_state: _downloads("asteroid_assessment", *st.session_state["rep_ast"])
    with t[1]:
        if not need_data(df):
            if st.button("Generate dataset report"):
                q = st.session_state.get("qual") or {"rows_in": len(df), "rows_out": len(df), "duplicates": 0, "invalid_rows": 0, "missing_per_column": df.isna().sum().to_dict()}
                st.session_state["rep_ds"] = R.dataset_report(df, q)
            if "rep_ds" in st.session_state: _downloads("dataset_analysis", *st.session_state["rep_ds"])
    with t[2]:
        comp = get_comp()
        if comp is None: st.info("Train models first.")
        else:
            if st.button("Generate model evaluation report"):
                ca = joblib.load(ROOT / "models/experiment_a/curves.joblib"); cb = joblib.load(ROOT / "models/experiment_b/curves.joblib")
                st.session_state["rep_ml"] = R.model_report(comp, ca, cb)
            if "rep_ml" in st.session_state: _downloads("model_evaluation", *st.session_state["rep_ml"])
    with t[3]:
        s = st.session_state.get("sim")
        if not s: st.info("Run a hypothetical simulation first (Simulation → Hypothetical Scenario).")
        else:
            if st.button("Generate simulation report"): st.session_state["rep_sim"] = R.simulation_report(s["params"], s["mod"], s["name"])
            if "rep_sim" in st.session_state: _downloads("simulation", *st.session_state["rep_sim"])


# ---------------- 07 Live Intelligence ----------------

def live_intelligence():
    from src.data_collection import live_intelligence as LI

    st.header("Live Asteroid Intelligence")
    st.caption(
        "NASA / JPL data streams · Snapshot comparison · "
        "Operational intelligence"
    )

    disclaimer(
        "Live data is retrieved from NASA/JPL services. "
        "PHA classification is not equivalent to impact probability. "
        "Catalogue and Sentry snapshot differences are informational."
    )

    # Refresh controls
    st.subheader("Intelligence Sources")

    sources = ["NeoWs", "CAD", "SBDB", "Sentry"]

    cols = st.columns(4)

    for col, source in zip(cols, sources):
        with col:
            cached = LI.get_latest_snapshot(source)
            count = cached["record_count"] if cached else 0

            st.metric(
                source,
                f"{count:,} records" if cached else "Not loaded",
                "Cached snapshot" if cached else "Awaiting refresh"
            )

    c1, c2 = st.columns([1, 3])

    with c1:
        refresh_clicked = st.button(
            "Refresh all sources",
            type="primary",
            use_container_width=True
        )

    with c2:
        selected_source = st.selectbox(
            "Refresh individual source",
            sources,
            key="live_selected_source"
        )

    c3, c4 = st.columns(2)

    with c3:
        if st.button("Refresh selected source"):
            with st.spinner(f"Refreshing {selected_source}..."):
                result = LI.refresh_source(selected_source)

            if result["success"]:
                st.success(
                    f"{selected_source}: {result['count']:,} records retrieved."
                )
            else:
                st.error(result["message"])

            st.rerun()

    if refresh_clicked:
        with st.spinner("Contacting NASA/JPL services..."):
            results = LI.refresh_all()

        for source, result in results.items():
            if result["success"]:
                st.success(
                    f"{source}: {result['count']:,} records retrieved."
                )
            else:
                st.warning(
                    f"{source}: Refresh failed. "
                    f"{'Using cached data.' if result.get('cached_available') else 'No cached data available.'}"
                )

        st.rerun()

    st.divider()

    # Main intelligence tabs
    tabs = st.tabs([
        "Daily NEO Feed",
        "Close Approaches",
        "Catalogue Changes",
        "Sentry Changes",
        "API Health & History"
    ])

    # --------------------------------------------------------
    # 1. Daily NEO Feed
    # --------------------------------------------------------

    with tabs[0]:
        st.subheader("NASA Near-Earth Object Feed")

        cached = LI.get_latest_snapshot("NeoWs")

        if cached is None:
            st.info("No NeoWs data available. Refresh the source first.")
        else:
            df = cached["data"]

            st.caption(
                f"Last successful update: {cached['fetched_at']} UTC"
            )

            if not df.empty:
                c = st.columns(4)

                c[0].metric("Objects", len(df))
                c[1].metric(
                    "Potentially hazardous",
                    int(df["pha_flag"].fillna(False).astype(bool).sum())
                    if "pha_flag" in df else "—"
                )
                c[2].metric(
                    "Average miss distance",
                    f"{df['miss_km'].mean():,.0f} km"
                    if "miss_km" in df and df["miss_km"].notna().any()
                    else "—"
                )
                c[3].metric(
                    "Maximum diameter",
                    f"{df['diam_max_m'].max():.1f} m"
                    if "diam_max_m" in df and df["diam_max_m"].notna().any()
                    else "—"
                )

                if "pha_flag" in df:
                    only_pha = st.checkbox(
                        "Show only potentially hazardous objects",
                        key="live_only_pha"
                    )

                    if only_pha:
                        df = df[
                            df["pha_flag"].fillna(False).astype(bool)
                        ]

                st.dataframe(
                    df,
                    use_container_width=True,
                    height=420
                )
            else:
                st.info("The latest feed returned no objects.")

    # --------------------------------------------------------
    # 2. Close Approaches
    # --------------------------------------------------------

    with tabs[1]:
        st.subheader("Upcoming Close Approaches")

        cached = LI.get_latest_snapshot("CAD")

        if cached is None:
            st.info("No close-approach data available. Refresh CAD first.")
        else:
            df = cached["data"]

            st.caption(
                f"Last successful update: {cached['fetched_at']} UTC"
            )

            if not df.empty:
                c = st.columns(3)

                c[0].metric("Approach records", len(df))

                if "dist" in df:
                    c[1].metric(
                        "Closest recorded distance",
                        f"{df['dist'].min():.5f} AU"
                    )

                if "v_rel" in df:
                    c[2].metric(
                        "Maximum relative velocity",
                        f"{df['v_rel'].max():.2f} km/s"
                    )

                st.dataframe(
                    df,
                    use_container_width=True,
                    height=420
                )
            else:
                st.info("No matching close approaches were returned.")

    # --------------------------------------------------------
    # 3. Catalogue Changes
    # --------------------------------------------------------

    with tabs[2]:
        st.subheader("SBDB Catalogue Snapshot Comparison")

        latest, previous = LI.get_snapshot_pair("SBDB")

        if latest is None:
            st.info(
                "At least two successful SBDB refreshes are needed "
                "to compare catalogue snapshots."
            )
        else:
            additions = LI.detect_catalogue_additions()

            c = st.columns(3)

            c[0].metric(
                "Latest snapshot",
                f"{latest['record_count']:,}"
            )

            c[1].metric(
                "Previous snapshot",
                f"{previous['record_count']:,}"
            )

            c[2].metric(
                "New entries in snapshot",
                len(additions)
            )

            st.caption(
                f"Latest: {latest['fetched_at']} UTC · "
                f"Previous: {previous['fetched_at']} UTC"
            )

            if additions.empty:
                st.info("No additional catalogue entries detected.")
            else:
                st.dataframe(
                    additions,
                    use_container_width=True,
                    height=400
                )

            disclaimer(
                "These are entries present in the latest snapshot but "
                "absent from the previous snapshot. They are not "
                "necessarily newly discovered asteroids."
            )

    # --------------------------------------------------------
    # 4. Sentry Changes
    # --------------------------------------------------------

    with tabs[3]:
        st.subheader("NASA Sentry Snapshot Comparison")

        latest, previous = LI.get_snapshot_pair("Sentry")

        if latest is None:
            st.info(
                "At least two successful Sentry refreshes are required "
                "to detect changes."
            )
        else:
            changes = LI.detect_sentry_changes()

            c = st.columns(3)

            c[0].metric("Latest records", latest["record_count"])
            c[1].metric("Previous records", previous["record_count"])
            c[2].metric("Detected changes", len(changes))

            if changes.empty:
                st.info("No Sentry record changes detected.")
            else:
                st.dataframe(
                    changes,
                    use_container_width=True,
                    height=400
                )

            disclaimer(
                "A removed or changed Sentry entry does not, by itself, "
                "establish that an asteroid is harmless. Consult the "
                "official NASA/JPL record for current impact solutions."
            )

    # --------------------------------------------------------
    # 5. API Health and Refresh History
    # --------------------------------------------------------

    with tabs[4]:
        st.subheader("NASA / JPL API Health")

        if st.button("Check API availability"):
            with st.spinner("Checking NASA/JPL services..."):
                st.session_state["live_api_health"] = LI.get_api_health()

        health = st.session_state.get("live_api_health", {})

        if health:
            cols = st.columns(len(health))

            for col, (name, online) in zip(cols, health.items()):
                with col:
                    st.metric(
                        name,
                        "Online" if online else "Unavailable"
                    )

        st.divider()

        st.subheader("Refresh History")

        history = LI.get_refresh_history()

        if history.empty:
            st.info("No refresh attempts recorded yet.")
        else:
            st.dataframe(
                history,
                use_container_width=True,
                height=400
            )

            csv = history.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download refresh history",
                csv,
                "astra_refresh_history.csv",
                "text/csv"
            )

        st.caption(
            "All timestamps are stored in UTC. "
            "Failed refreshes do not overwrite successful snapshots."
        )
