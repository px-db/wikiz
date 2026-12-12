"""Halaman simulasi interaktif mekanisme Self-Attention dan Sampling Generasi Token."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from wikiz.sim_utils import (
    compute_sampling_distribution,
    compute_self_attention,
    tokenize_prompt,
)

st.caption(
    "Eksplorasi interaktif Scaled Dot-Product Attention (Vaswani dkk., 2017) serta efek "
    "hiperparameter generasi teks (Transformer Explainer, Cho dkk., CHI '26)."
)

sim_section = st.segmented_control(
    "Pilih laboratorium simulasi",
    ["Scaled vs Unscaled Self-Attention", "Eksperimen Sampling Token (Temperature, Top-k, Top-p)"],
    default="Scaled vs Unscaled Self-Attention",
    key="attention_sim_section",
)

if sim_section == "Scaled vs Unscaled Self-Attention":
    with st.container(border=True):
        col_prompt, col_dk, col_mask = st.columns([3, 2, 1], vertical_alignment="bottom")
        with col_prompt:
            prompt_text = st.text_input(
                "Kalimat masukan (maks. 12 token)",
                value="Model Transformer memproses urutan token secara paralel",
                key="attn_prompt_input",
            )
        with col_dk:
            d_k = st.select_slider(
                "Dimensi kunci (d_k)",
                options=[4, 16, 64, 256, 512],
                value=64,
                key="attn_dk_slider",
            )
        with col_mask:
            causal_mask = st.toggle(
                "Causal mask",
                value=True,
                key="attn_causal_toggle",
                help="Aktifkan masking segitiga atas seperti pada decoder GPT-2.",
            )

    tokens = tokenize_prompt(prompt_text)
    result = compute_self_attention(tokens=tokens, d_k=int(d_k), causal_mask=causal_mask)

    with st.grid(3):
        st.metric("Jumlah token (n)", str(len(tokens)), border=True)
        st.metric(
            "Entropi rata-rata (Scaled)",
            f"{result['entropy_scaled']:.2f} bit",
            border=True,
        )
        st.metric(
            "Entropi rata-rata (Unscaled)",
            f"{result['entropy_unscaled']:.2f} bit",
            border=True,
        )

    def _matrix_to_df(matrix, token_list: list[str]) -> pd.DataFrame:
        rows = []
        for i, q_tok in enumerate(token_list):
            for j, k_tok in enumerate(token_list):
                rows.append(
                    {
                        "Query": f"{i}:{q_tok}",
                        "Key": f"{j}:{k_tok}",
                        "q_idx": i,
                        "k_idx": j,
                        "Bobot": round(float(matrix[i, j]), 4),
                    }
                )
        return pd.DataFrame(rows)

    def _heatmap(df: pd.DataFrame, title: str) -> alt.Chart:
        return (
            alt.Chart(df)
            .mark_rect()
            .encode(
                x=alt.X("Key:N", sort=alt.EncodingSortField("k_idx"), title="Token Key"),
                y=alt.Y("Query:N", sort=alt.EncodingSortField("q_idx"), title="Token Query"),
                color=alt.Color("Bobot:Q", scale=alt.Scale(scheme="blues", domain=[0, 1])),
                tooltip=["Query", "Key", alt.Tooltip("Bobot:Q", format=".3f")],
            )
            .properties(title=title, height=340)
        )

    left_col, right_col = st.columns(2)
    with left_col:
        df_scaled = _matrix_to_df(result["weights_scaled"], tokens)
        st.altair_chart(
            _heatmap(df_scaled, f"Scaled Attention (1 / sqrt({d_k}))"),
            alt="Heatmap bobot Scaled Dot-Product Attention",
        )
    with right_col:
        df_unscaled = _matrix_to_df(result["weights_unscaled"], tokens)
        st.altair_chart(
            _heatmap(df_unscaled, f"Unscaled Attention (tanpa 1 / sqrt({d_k}))"),
            alt="Heatmap bobot Unscaled Dot-Product Attention",
        )

    st.info(
        "Saat d_k membesar (misalnya 256 atau 512), varians dot-product QK^T tumbuh sebanding dengan d_k. "
        "Tanpa pembagian sqrt(d_k), fungsi softmax jenuh ke bobot mendekati 0 atau 1 (entropi anjlok) dan "
        "gradien menjadi sangat kecil.",
        title="Intuisi penskalaan 1 / sqrt(d_k)",
    )

else:
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            temperature = st.slider(
                "Temperature (T)",
                min_value=0.1,
                max_value=2.0,
                value=1.0,
                step=0.05,
                key="samp_temp",
            )
        with c2:
            top_k = st.slider(
                "Top-k",
                min_value=1,
                max_value=8,
                value=5,
                step=1,
                key="samp_topk",
            )
        with c3:
            top_p = st.slider(
                "Top-p (nucleus)",
                min_value=0.2,
                max_value=1.0,
                value=0.9,
                step=0.05,
                key="samp_topp",
            )

    df_dist = compute_sampling_distribution(temperature=temperature, top_k=top_k, top_p=top_p)
    top_token = df_dist.iloc[0]

    with st.grid(3):
        st.metric("Token probabilitas tertinggi", str(top_token["token"]), border=True)
        st.metric("Probabilitas teratas", f"{top_token['prob_akhir_persen']:.1f}%", border=True)
        st.metric(
            "Kandidat lolos filter",
            str(int((df_dist["status"] == "Lolos Filter").sum())),
            border=True,
        )

    chart = (
        alt.Chart(df_dist)
        .mark_bar()
        .encode(
            x=alt.X("token:N", sort="-y", title="Kandidat token berikutnya"),
            y=alt.Y("prob_akhir_persen:Q", title="Probabilitas akhir (%)"),
            color=alt.Color(
                "status:N",
                scale=alt.Scale(
                    domain=["Lolos Filter", "Dipangkas"],
                    range=["#2563EB", "#94A3B8"],
                ),
                title="Status",
            ),
            tooltip=["token", "logit", "prob_sebelum_filter", "prob_akhir_persen", "status"],
        )
        .properties(title="Distribusi probabilitas token berikutnya", height=340)
    )
    st.altair_chart(chart, alt="Grafik batang distribusi probabilitas token hasil sampling")
    st.dataframe(df_dist, hide_index=True, alt="Tabel probabilitas kandidat token")
