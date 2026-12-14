import streamlit as st


def glass(html: str):
    st.markdown(f'<div class="glass">{html}</div>', unsafe_allow_html=True)


def disclaimer(text: str):
    st.markdown(f'<div class="warn"> {text}</div>', unsafe_allow_html=True)


def module_card(icon: str, title: str, desc: str):
    glass(f"<div style='font-size:2rem'>{icon}</div><b>{title}</b>"
          f"<br><span style='font-size:.85rem;opacity:.8'>{desc}</span>")