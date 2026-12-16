import streamlit as st
from dotenv import load_dotenv
load_dotenv()
st.set_page_config(page_title="ASTRA - Asteroid Threat Intelligence", page_icon="", layout="wide", initial_sidebar_state="collapsed")

from src.ui.theme import apply_theme
from src.ui import pages

PAGES = {
    "Mission Control": pages.mission_control,
    "Dataset Lab": pages.dataset_lab,
    "Analytics": pages.analytics,
    "Simulation": pages.simulation,
    "Threat Monitor": pages.threat_monitor,
    "Live Intelligence": pages.live_intelligence,
    "Reports": pages.reports
}

apply_theme()
st.session_state.setdefault("nav", "Mission Control")
c1, c2 = st.columns([1, 5])
c1.markdown('<div class="brand">ASTRA</div>', unsafe_allow_html=True)
with c2:
    st.radio("nav", list(PAGES), horizontal=True, key="nav", label_visibility="collapsed")
st.divider()
PAGES[st.session_state["nav"]]()
