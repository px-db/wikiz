"""Entrypoint aplikasi simulasi interaktif Streamlit untuk Wikiz."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_ST_DIR = Path(__file__).resolve().parent
if str(_ST_DIR) not in sys.path:
    sys.path.insert(0, str(_ST_DIR))

st.set_page_config(
    page_title="Wikiz Studio — Simulasi Interaktif",
    page_icon=":material/hub:",
    layout="wide",
)

if "last_query" not in st.session_state:
    st.session_state.last_query = "Apa hubungan antara Open Knowledge Format dan LLM Wiki?"

page = st.navigation(
    [
        st.Page(
            "app_pages/wiki_explorer.py",
            title="Eksplorasi Wiki & OKF",
            icon=":material/account_tree:",
            help=(
                "Jelajahi halaman wiki Bahasa Indonesia, uji pencarian hibrida OKF, "
                "lihat graf relasi interaktif, dan pantau hasil audit lint."
            ),
            default=True,
        ),
        st.Page(
            "app_pages/attention_sim.py",
            title="Simulasi Self-Attention",
            icon=":material/psychology:",
            help=(
                "Simulasikan Scaled vs Unscaled Dot-Product Attention, causal masking, "
                "serta efek temperature, top-k, dan top-p pada probabilitas token."
            ),
        ),
        st.Page(
            "app_pages/quantization_sim.py",
            title="Simulasi Sub-1-Bit (LittleBit)",
            icon=":material/compress:",
            help=(
                "Eksperimen interaktif faktorisasi laten biner, Joint-ITQ vs SVD standar, "
                "Spectral Break-Even Condition, serta kalkulator VRAM dan KV-cache."
            ),
        ),
        st.Page(
            "app_pages/transformer_lab.py",
            title="Simulasi Transformer",
            icon=":material/psychology:",
            help=(
                "Simulasi Transfer tahap demi tahap, "
                "dengan visualisasi"
            ),
        ),
    ],
    position="top",
)

st.title(page.title, icon=page.icon)
page.run()
