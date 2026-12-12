"""Halaman simulasi interaktif kuantisasi sub-1-bit (LittleBit & LittleBit-2)."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from wikiz.sim_utils import (
    compute_spectral_breakeven_df,
    estimate_memory_comparison,
    simulate_latent_geometry,
)

st.caption(
    "Eksplorasi faktorisasi laten biner, Latent Geometry Alignment via Joint-ITQ (LittleBit-2), "
    "Spectral Break-Even Condition, serta estimasi reduksi VRAM dan KV-cache."
)

tab_mode = st.segmented_control(
    "Pilih modul simulasi kuantisasi",
    [
        "Penyelarasan geometri (Joint-ITQ vs SVD)",
        "Spectral Break-Even Condition",
        "Kalkulator VRAM & KV-cache",
    ],
    default="Penyelarasan geometri (Joint-ITQ vs SVD)",
    key="quant_sim_mode",
)


@st.cache_data
def cached_latent_geometry(rank: int, itq_iters: int, seed: int) -> dict:
    return simulate_latent_geometry(d_out=128, d_in=128, rank=rank, itq_iters=itq_iters, seed=seed)


if tab_mode == "Penyelarasan geometri (Joint-ITQ vs SVD)":
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            rank = st.select_slider(
                "Peringkat laten (r)",
                options=[8, 16, 32, 64],
                value=16,
                key="quant_rank_slider",
            )
        with c2:
            itq_iters = st.slider(
                "Iterasi Joint-ITQ",
                min_value=1,
                max_value=60,
                value=35,
                key="quant_itq_iters",
            )
        with c3:
            seed = st.number_input(
                "Seed matriks sintetis",
                min_value=1,
                max_value=999,
                value=7,
                key="quant_seed",
            )

    geo = cached_latent_geometry(int(rank), int(itq_iters), int(seed))

    with st.grid(4):
        st.metric("Distorsi rata-rata SVD", f"{geo['mean_lambda_svd']:.3f}", border=True)
        st.metric("Distorsi Rotasi Acak", f"{geo['mean_lambda_rot']:.3f}", border=True)
        st.metric("Distorsi Joint-ITQ", f"{geo['mean_lambda_itq']:.3f}", border=True)
        st.metric("Batas Gaussian (1 - 2/pi)", f"{geo['gaussian_limit']:.3f}", border=True)

    # Buat histogram terbinning di Python agar ukuran data Altair ringkas dan cepat
    bins = np.linspace(-2.5, 2.5, 42)
    centers = 0.5 * (bins[:-1] + bins[1:])

    def _hist_rows(values: np.ndarray, label: str) -> list[dict]:
        scaled = values / max(float(np.std(values)), 1e-6)
        counts, _ = np.histogram(np.clip(scaled, -2.49, 2.49), bins=bins, density=True)
        return [
            {"nilai_ternormalisasi": round(float(c), 3), "kepadatan": round(float(d), 4), "metode": label}
            for c, d in zip(centers, counts, strict=True)
        ]

    hist_df = pd.DataFrame(
        _hist_rows(geo["u_svd"], "1. SVD Standar (Spiky)")
        + _hist_rows(geo["u_rot"], "2. Rotasi Acak (Gaussian)")
        + _hist_rows(geo["u_itq"], "3. LittleBit-2 Joint-ITQ (Bimodal)")
    )

    hist_chart = (
        alt.Chart(hist_df)
        .mark_area(opacity=0.45, interpolate="monotone")
        .encode(
            x=alt.X("nilai_ternormalisasi:Q", title="Nilai faktor laten (ternormalisasi)"),
            y=alt.Y("kepadatan:Q", stack=None, title="Kepadatan probabilitas"),
            color=alt.Color("metode:N", title="Metode inisialisasi"),
            tooltip=["metode", "nilai_ternormalisasi", "kepadatan"],
        )
        .properties(title="Transformasi distribusi faktor laten menuju simpul biner {-1, +1}", height=360)
    )
    st.altair_chart(hist_chart, alt="Perbandingan histogram distribusi faktor laten SVD, Rotasi Acak, dan Joint-ITQ")

    st.info(
        f"Puncak distorsi lokal maksimum turun dari {geo['max_lambda_svd']:.3f} (SVD standar) menjadi "
        f"{geo['max_lambda_itq']:.3f} setelah {itq_iters} iterasi Joint-ITQ, sehingga bobot laten menjauh "
        "dari batas keputusan nol dan lebih stabil saat QAT.",
        title="Efek margin geometris Joint-ITQ",
    )

elif tab_mode == "Spectral Break-Even Condition":
    with st.container(border=True):
        c1, c2 = st.columns(2)
        with c1:
            rank_fp16 = st.slider(
                "Peringkat Tiny-Rank FP16 (r_A)",
                min_value=2,
                max_value=24,
                value=8,
                key="spec_rank_fp",
            )
        with c2:
            expansion = st.select_slider(
                "Faktor ekspansi peringkat biner (r_B / r_A)",
                options=[8, 12, 16, 20],
                value=16,
                key="spec_exp",
            )

    df_spec = compute_spectral_breakeven_df(rank_fp16=int(rank_fp16), expansion_factor=int(expansion))
    spec_chart = (
        alt.Chart(df_spec)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("gamma:Q", title="Laju peluruhan spektral gamma (lebih kecil = lebih heavy-tailed)"),
            y=alt.Y("galat_relatif:Q", title="Galat aproksimasi relatif (lebih rendah lebih baik)"),
            color=alt.Color("metode:N", title="Strategi kompresi"),
            tooltip=["metode", "gamma", alt.Tooltip("galat_relatif:Q", format=".4f")],
        )
        .properties(title="Perbandingan galat rekonstruksi vs laju peluruhan spektral gamma", height=380)
    )
    st.altair_chart(spec_chart, alt="Kurva Spectral Break-Even antara Tiny-Rank FP16 dan strategi Low-Rank Binary")

    st.info(
        "Pada lapisan linear LLM nyata (misalnya Llama-2 7B dengan median gamma ~ 0.27), spektrum "
        "bersifat heavy-tailed sehingga perluasan peringkat biner (r_B = 16 * r_A) mengalahkan Tiny-Rank FP16. "
        "Joint-ITQ menekan lambda sehingga titik potong (gamma*) melebar ke kanan.",
        title="Interpretasi Spectral Break-Even",
    )

else:
    with st.container(border=True):
        m_col, b_col = st.columns([2, 2], vertical_alignment="bottom")
        with m_col:
            model_label = st.segmented_control(
                "Pilih model dasar",
                ["Llama-2 7B", "Llama-3 8B", "Llama-2 13B", "Llama-2 70B"],
                default="Llama-2 13B",
                key="mem_model_select",
            )
        with b_col:
            bpw = st.select_slider(
                "Target effective bits per weight (BPW)",
                options=[1.0, 0.8, 0.55, 0.3, 0.1],
                value=0.3,
                key="mem_bpw_slider",
            )

    est = estimate_memory_comparison(str(model_label), float(bpw))
    with st.grid(4):
        st.metric("Total FP16", f"{est['fp16_total_gb']} GB", border=True)
        st.metric("Total terkuantisasi", f"{est['quant_total_gb']} GB", border=True)
        st.metric("Rasio kompresi", f"{est['compression_ratio']}x", border=True)
        st.metric("Reduksi KV-cache", f"~{est['kv_reduction_x']}x", border=True)

    mem_df = pd.DataFrame(
        [
            {"Komponen": "Bobot blok Transformer", "Ukuran (GB)": est["quant_body_gb"]},
            {"Komponen": "Embedding & LM Head (FP16)", "Ukuran (GB)": round(est["quant_total_gb"] - est["quant_body_gb"], 2)},
        ]
    )
    mem_chart = (
        alt.Chart(mem_df)
        .mark_bar()
        .encode(
            x=alt.X("Komponen:N", title="Komponen memori"),
            y=alt.Y("Ukuran (GB):Q", title="Estimasi VRAM (GB)"),
            color=alt.Color("Komponen:N", legend=None),
            tooltip=["Komponen", "Ukuran (GB)"],
        )
        .properties(title=f"Komposisi VRAM {model_label} pada {bpw} BPW", height=300)
    )
    st.altair_chart(mem_chart, alt="Komposisi kebutuhan memori model terkuantisasi sub-1-bit")
