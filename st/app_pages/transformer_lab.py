"""
Transformer Mathematics Lab — Streamlit
========================================
Interactive, stage-by-stage numerical simulation of a small Transformer.

Run:
    pip install streamlit numpy pandas plotly
    streamlit run transformer_lab.py

Notes:
- This is an educational, deterministic miniature Transformer.
- Tokenization uses whitespace splitting (not a production BPE tokenizer).
- Embeddings and weights are generated deterministically from the seed.
- The default block uses Post-LayerNorm, matching the equations in the
  accompanying explanation. Modern architectures may use Pre-LayerNorm.
- The output head demonstrates next-token probabilities. The training page
  demonstrates cross-entropy and a simple gradient-descent update conceptually.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ---------------------------------------------------------------------------
# Page setup and styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Transformer Mathematics Lab",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🧠 Transformer Mathematics Lab")
st.caption(
    "Simulasi numerik interaktif dari teks → token → embedding → attention "
    "→ Transformer block → output."
)

st.markdown(
    """
    <style>
      .small-note { color: #777; font-size: 0.88rem; }
      div[data-testid="stMetric"] { border: 1px solid rgba(128,128,128,.2);
        padding: .55rem; border-radius: .55rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Mathematical helpers
# ---------------------------------------------------------------------------

def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(x_shifted)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def layer_norm(x: np.ndarray, eps: float = 1e-5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    normalized = (x - mean) / np.sqrt(var + eps)
    return normalized, mean, var


def sinusoidal_positional_encoding(length: int, dim: int) -> np.ndarray:
    pe = np.zeros((length, dim), dtype=float)
    positions = np.arange(length)[:, None]
    dims = np.arange(dim)[None, :]
    angles = positions / np.power(10000.0, (2 * (dims // 2)) / dim)
    pe[:, 0::2] = np.sin(angles[:, 0::2])
    if dim > 1:
        pe[:, 1::2] = np.cos(angles[:, 1::2])
    return pe


def matrix_df(a: np.ndarray, row_labels=None, col_labels=None, precision=4) -> pd.DataFrame:
    a = np.asarray(a)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    df = pd.DataFrame(a)
    if row_labels is not None and len(row_labels) == df.shape[0]:
        df.index = row_labels
    if col_labels is not None and len(col_labels) == df.shape[1]:
        df.columns = col_labels
    return df.round(precision)


def show_matrix(
    title: str,
    a: np.ndarray,
    row_labels=None,
    col_labels=None,
    precision=4,
    color_scale="Blues",
):
    st.markdown(f"**{title}**")
    df = matrix_df(a, row_labels, col_labels, precision)
    st.dataframe(
        df,
        alt=f"Matriks {title}",
    )
    st.caption(f"Shape: `{np.asarray(a).shape}`")


def heatmap(title: str, a: np.ndarray, xlabels=None, ylabels=None, color_scale="Blues"):
    a = np.asarray(a)
    fig = px.imshow(
        a,
        text_auto=".3f" if a.size <= 160 else False,
        aspect="auto",
        color_continuous_scale=color_scale,
        x=xlabels,
        y=ylabels,
        title=title,
    )
    fig.update_layout(height=max(330, min(650, 45 * a.shape[0] + 140)))
    st.plotly_chart(fig, use_container_width=True)


def explain_shape(name: str, arr: np.ndarray, explanation: str):
    st.info(f"**{name}** memiliki shape `{arr.shape}`. {explanation}")


def section_formula(formula: str):
    with st.container(border=True):
        st.latex(formula)


# ---------------------------------------------------------------------------
# Sidebar configuration
# ---------------------------------------------------------------------------

st.sidebar.header("⚙️ Konfigurasi simulasi")
text_input = st.sidebar.text_area(
    "Input teks",
    value="Saya belajar Transformer",
    help="Simulasi tokenizer sederhana memecah teks berdasarkan spasi dan tanda baca.",
)
seed = st.sidebar.number_input("Random seed", min_value=0, max_value=99999, value=17, step=1)
dim = st.sidebar.select_slider("Dimensi embedding (d)", options=[4, 6, 8, 12], value=4)
heads = st.sidebar.select_slider("Jumlah attention head", options=[1, 2, 4], value=2)
vocab_size = st.sidebar.slider("Ukuran vocabulary simulasi", min_value=8, max_value=40, value=16)
ffn_dim = st.sidebar.select_slider("Dimensi hidden FFN", options=[8, 12, 16, 24], value=8)
temperature = st.sidebar.slider("Temperature output", min_value=0.2, max_value=2.0, value=1.0, step=0.1)

stage_names = [
    "01 · Input text",
    "02 · Tokenization",
    "03 · Token ID & vocabulary",
    "04 · Word embedding",
    "05 · Positional encoding",
    "06 · Query, Key, Value",
    "07 · Attention score",
    "08 · Softmax & attention weight",
    "09 · Attention output",
    "10 · Multi-head attention",
    "11 · Residual & LayerNorm",
    "12 · Feed Forward Network",
    "13 · Transformer block",
    "14 · Linear projection & logits",
    "15 · Softmax & token selection",
    "16 · Detokenization",
    "17 · Training: loss & gradient",
    "18 · End-to-end overview",
]
stage = st.sidebar.radio("🧭 Pilih tahapan", stage_names, index=0)

st.sidebar.divider()
st.sidebar.markdown("**Urutan proses**")
st.sidebar.caption("Input → Token → ID → Embedding → Posisi → Q/K/V → Attention → FFN → Output")


# ---------------------------------------------------------------------------
# Build deterministic miniature model
# ---------------------------------------------------------------------------

rng = np.random.default_rng(int(seed))

# Basic educational tokenizer: words and punctuation as separate tokens.
tokens = re.findall(r"\w+|[^\w\s]", text_input.strip(), flags=re.UNICODE)
if not tokens:
    tokens = ["[EMPTY]"]
tokens = tokens[:12]  # keep the visual matrices readable
L = len(tokens)
d = int(dim)
if d % int(heads) != 0:
    heads = 1
head_dim = d // int(heads)

# Build a vocabulary containing current tokens and synthetic alternatives.
base_vocab = list(dict.fromkeys(tokens))
extra_vocab = [f"token_{i}" for i in range(max(0, int(vocab_size) - len(base_vocab)))]
vocab = (base_vocab + extra_vocab)[: max(int(vocab_size), len(base_vocab))]
V = len(vocab)
token_to_id = {tok: i for i, tok in enumerate(vocab)}
ids = np.array([token_to_id[t] for t in tokens], dtype=int)

# Deterministic embedding table and positional encoding.
E = rng.normal(0, 0.35, size=(V, d))
X_emb = E[ids]
PE = sinusoidal_positional_encoding(L, d)
H0 = X_emb + PE

# Q/K/V projections.
WQ = rng.normal(0, 1 / math.sqrt(d), size=(d, d))
WK = rng.normal(0, 1 / math.sqrt(d), size=(d, d))
WV = rng.normal(0, 1 / math.sqrt(d), size=(d, d))
WO = rng.normal(0, 1 / math.sqrt(d), size=(d, d))
Q = H0 @ WQ
K = H0 @ WK
Val = H0 @ WV

# Single-head attention for the core stage.
scores = Q @ K.T / math.sqrt(d)
A = softmax(scores, axis=1)
O = A @ Val

# Multi-head attention: split projected Q/K/V into heads.
head_outputs = []
head_weights = []
for h in range(int(heads)):
    start = h * head_dim
    end = start + head_dim
    qh, kh, vh = Q[:, start:end], K[:, start:end], Val[:, start:end]
    sh = qh @ kh.T / math.sqrt(head_dim)
    ah = softmax(sh, axis=1)
    oh = ah @ vh
    head_weights.append(ah)
    head_outputs.append(oh)
concat_heads = np.concatenate(head_outputs, axis=1)
mha = concat_heads @ WO

# Post-LayerNorm Transformer block.
residual1 = H0 + mha
ln1, mean1, var1 = layer_norm(residual1)

W1 = rng.normal(0, 1 / math.sqrt(d), size=(d, int(ffn_dim)))
b1 = np.zeros(int(ffn_dim))
W2 = rng.normal(0, 1 / math.sqrt(int(ffn_dim)), size=(int(ffn_dim), d))
b2 = np.zeros(d)
ffn_pre = ln1 @ W1 + b1
ffn_hidden = np.maximum(0, ffn_pre)  # ReLU
ffn_out = ffn_hidden @ W2 + b2
residual2 = ln1 + ffn_out
H2, mean2, var2 = layer_norm(residual2)

# One output distribution from the final sequence position.
W_vocab = rng.normal(0, 1 / math.sqrt(d), size=(d, V))
bias_vocab = np.zeros(V)
logits = H2[-1] @ W_vocab + bias_vocab
probs = softmax(logits / float(temperature))
pred_id = int(np.argmax(probs))
pred_token = vocab[pred_id]

token_labels = [f"{i}: {t}" for i, t in enumerate(tokens)]
dim_labels = [f"d{i}" for i in range(d)]


# ---------------------------------------------------------------------------
# Stage 01 — Input text
# ---------------------------------------------------------------------------

if stage == stage_names[0]:
    st.header("01. Input text")
    st.write("Tahap pertama adalah menerima teks mentah. Pada tahap ini belum ada operasi embedding atau Attention.")
    section_formula(r"X = \text{raw text}")
    st.text_area("Representasi input X", value=text_input, height=100, disabled=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah karakter", len(text_input))
    c2.metric("Jumlah token hasil tokenizer", L)
    c3.metric("Dimensi embedding", d)
    st.markdown("**Apa yang perlu diperhatikan?**")
    st.markdown(
        "- Input masih berupa string/karakter.\n"
        "- Neural network bekerja dengan tensor numerik, bukan string mentah.\n"
        "- Karena itu, input perlu melalui tokenization dan pemetaan ke Token ID."
    )


# ---------------------------------------------------------------------------
# Stage 02 — Tokenization
# ---------------------------------------------------------------------------

elif stage == stage_names[1]:
    st.header("02. Tokenization")
    st.write("Tokenizer memecah teks menjadi unit token. Untuk transparansi, simulasi ini menggunakan pemisahan kata dan tanda baca, bukan BPE/WordPiece.")
    section_formula(r"X \xrightarrow{\text{Tokenizer}} T=[t_1,t_2,\ldots,t_L]")
    st.code(f"Input: {text_input!r}\n\nTokens: {tokens}", language="text")
    df = pd.DataFrame({
        "Posisi": np.arange(1, L + 1),
        "Token": tokens,
        "Panjang karakter": [len(t) for t in tokens],
    })
    st.dataframe(df, use_container_width=True, hide_index=True)
    c1, c2 = st.columns(2)
    c1.metric("Sequence length (L)", L)
    c2.metric("Rata-rata karakter/token", round(np.mean([len(t) for t in tokens]), 2))
    st.warning("Tokenizer produksi biasanya memakai BPE, WordPiece, atau SentencePiece. Satu kata dapat terpecah menjadi beberapa subword.")


# ---------------------------------------------------------------------------
# Stage 03 — Token IDs
# ---------------------------------------------------------------------------

elif stage == stage_names[2]:
    st.header("03. Token ID & vocabulary")
    st.write("Setiap token dipetakan ke indeks integer di dalam vocabulary.")
    section_formula(r"I=f(T),\qquad i_j\in\{0,1,\ldots,V-1\}")
    df = pd.DataFrame({
        "Posisi": np.arange(1, L + 1),
        "Token": tokens,
        "Token ID": ids,
    })
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.markdown("**Vocabulary simulasi**")
    vocab_df = pd.DataFrame({"Token ID": range(V), "Token": vocab})
    st.dataframe(vocab_df, use_container_width=True, height=350, hide_index=True)
    st.caption("Token ID adalah indeks lookup, bukan angka yang menyatakan makna atau tingkat kepentingan token.")
    st.metric("Ukuran vocabulary simulasi", V)


# ---------------------------------------------------------------------------
# Stage 04 — Embedding
# ---------------------------------------------------------------------------

elif stage == stage_names[3]:
    st.header("04. Word embedding")
    st.write("Token ID digunakan untuk mengambil baris dari embedding matrix E.")
    section_formula(r"E\in\mathbb{R}^{V\times d},\qquad X_{\mathrm{emb}}=E[I]")
    show_matrix("Embedding matrix E (baris vocabulary)", E, [f"{i}: {t}" for i, t in enumerate(vocab)], dim_labels)
    show_matrix("Embedding hasil lookup X_emb", X_emb, token_labels, dim_labels)
    heatmap("Visualisasi embedding token", X_emb, dim_labels, tokens)
    explain_shape("X_emb", X_emb, "Setiap baris adalah vector embedding untuk satu token input.")
    st.markdown("**Interpretasi**")
    st.write("Nilai pada setiap dimensi merupakan parameter numerik yang dipelajari saat training. Dimensi embedding tidak otomatis memiliki arti manusiawi seperti 'dimensi kata benda' atau 'dimensi emosi'.")


# ---------------------------------------------------------------------------
# Stage 05 — Positional encoding
# ---------------------------------------------------------------------------

elif stage == stage_names[4]:
    st.header("05. Positional encoding")
    st.write("Positional encoding memberi informasi urutan token. Pada contoh ini digunakan sinusoidal encoding.")
    section_formula(r"PE(pos,2i)=\sin\left(\frac{pos}{10000^{2i/d}}\right)")
    section_formula(r"PE(pos,2i+1)=\cos\left(\frac{pos}{10000^{2i/d}}\right)")
    show_matrix("Positional encoding PE", PE, token_labels, dim_labels, color_scale="Viridis")
    show_matrix("Embedding + positional encoding = H₀", H0, token_labels, dim_labels)
    heatmap("Heatmap positional encoding", PE, dim_labels, tokens, "Viridis")
    st.markdown("**Perbandingan satu token**")
    selected_pos = st.slider("Pilih posisi token", 0, L - 1, 0)
    compare = pd.DataFrame({
        "Dimensi": dim_labels,
        "Embedding": X_emb[selected_pos],
        "Positional encoding": PE[selected_pos],
        "H₀ = jumlah": H0[selected_pos],
    })
    st.dataframe(compare.round(4), use_container_width=True, hide_index=True)
    st.caption(f"Token terpilih: **{tokens[selected_pos]}** pada posisi {selected_pos} (indeks dimulai dari 0).")


# ---------------------------------------------------------------------------
# Stage 06 — Q, K, V
# ---------------------------------------------------------------------------

elif stage == stage_names[5]:
    st.header("06. Query, Key, Value")
    st.write("Input H₀ diproyeksikan dengan tiga matriks bobot yang berbeda.")
    section_formula(r"Q=H_0W_Q,\qquad K=H_0W_K,\qquad V=H_0W_V")
    c1, c2, c3 = st.columns(3)
    with c1:
        show_matrix("W_Q", WQ, dim_labels, dim_labels)
        show_matrix("Q", Q, token_labels, dim_labels)
    with c2:
        show_matrix("W_K", WK, dim_labels, dim_labels)
        show_matrix("K", K, token_labels, dim_labels)
    with c3:
        show_matrix("W_V", WV, dim_labels, dim_labels)
        show_matrix("V", Val, token_labels, dim_labels)
    st.markdown("**Perbandingan Q, K, V untuk satu token**")
    pos = st.slider("Pilih token", 0, L - 1, 0, key="qkv_pos")
    qkv_df = pd.DataFrame({"Dimensi": dim_labels, "Query": Q[pos], "Key": K[pos], "Value": Val[pos]})
    st.dataframe(qkv_df.round(4), use_container_width=True, hide_index=True)
    st.info("Q dan K menentukan bobot hubungan; V membawa informasi yang digabungkan menggunakan bobot tersebut.")


# ---------------------------------------------------------------------------
# Stage 07 — Attention score
# ---------------------------------------------------------------------------

elif stage == stage_names[6]:
    st.header("07. Attention score")
    st.write("Dot product antara setiap Query dan seluruh Key menghasilkan skor hubungan token.")
    section_formula(r"S=\frac{QK^T}{\sqrt{d_k}}")
    show_matrix("QKᵀ / √dₖ", scores, tokens, tokens, color_scale="RdBu_r")
    heatmap("Attention score matrix", scores, tokens, tokens, "RdBu_r")
    st.markdown("**Cara membaca matriks**")
    st.write("Baris menunjukkan token yang sedang melakukan query; kolom menunjukkan token yang menjadi key. Nilai lebih tinggi berarti skor kesesuaian lebih tinggi sebelum Softmax.")
    st.caption(f"Pada simulasi single-head ini, dₖ = {d}.")


# ---------------------------------------------------------------------------
# Stage 08 — Softmax weights
# ---------------------------------------------------------------------------

elif stage == stage_names[7]:
    st.header("08. Softmax & attention weight")
    st.write("Softmax diterapkan pada setiap baris score untuk menghasilkan bobot yang berjumlah 1.")
    section_formula(r"A_{ij}=\frac{\exp(S_{ij})}{\sum_{k=1}^{L}\exp(S_{ik})}")
    show_matrix("Attention weight A", A, tokens, tokens, color_scale="Greens")
    heatmap("Attention weight heatmap", A, tokens, tokens, "Greens")
    sums = A.sum(axis=1)
    st.dataframe(
        pd.DataFrame({"Query token": tokens, "Jumlah bobot per baris": sums}).round(6),
        use_container_width=True,
        hide_index=True,
    )
    selected = st.selectbox("Lihat distribusi untuk query token", list(range(L)), format_func=lambda i: f"{i}: {tokens[i]}")
    fig = px.bar(x=tokens, y=A[selected], labels={"x": "Key token", "y": "Attention weight"}, title=f"Attention distribution untuk query '{tokens[selected]}'")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Jumlah bobot pada setiap baris ≈ 1 karena Softmax dinormalisasi per query token.")


# ---------------------------------------------------------------------------
# Stage 09 — Attention output
# ---------------------------------------------------------------------------

elif stage == stage_names[8]:
    st.header("09. Attention output")
    st.write("Attention weight menggabungkan Value melalui weighted sum.")
    section_formula(r"O=AV")
    show_matrix("Attention weight A", A, tokens, tokens)
    show_matrix("Value V", Val, token_labels, dim_labels)
    show_matrix("Attention output O = A × V", O, token_labels, dim_labels)
    heatmap("Attention output", O, dim_labels, tokens, "Purples")
    pos = st.slider("Pilih query token", 0, L - 1, 0, key="attn_out_pos")
    contributions = A[pos, :, None] * Val
    st.markdown(f"**Kontribusi setiap token terhadap output untuk query '{tokens[pos]}'**")
    show_matrix("A[pos, j] × V[j, :]", contributions, tokens, dim_labels, color_scale="Oranges")
    st.caption("Menjumlahkan seluruh baris kontribusi menghasilkan O untuk token query yang dipilih.")


# ---------------------------------------------------------------------------
# Stage 10 — Multi-head attention
# ---------------------------------------------------------------------------

elif stage == stage_names[9]:
    st.header("10. Multi-head attention")
    st.write("Q, K, dan V dibagi menjadi beberapa bagian dimensi. Setiap head menghitung Attention secara terpisah.")
    st.latex(r"\mathrm{head}_r=\mathrm{softmax}\left(\frac{Q_rK_r^T}{\sqrt{d_k}}\right)V_r")
    st.latex(r"\mathrm{MHA}=\mathrm{Concat}(\mathrm{head}_1,\ldots,\mathrm{head}_h)W_O")
    st.metric("Jumlah head", heads)
    st.metric("Dimensi per head", head_dim)
    for h, (aw, ho) in enumerate(zip(head_weights, head_outputs), start=1):
        with st.expander(f"Head {h}", expanded=(h == 1)):
            heatmap(f"Attention weight — Head {h}", aw, tokens, tokens, "Greens")
            show_matrix(f"Output — Head {h}", ho, token_labels, [f"h{h}_d{i}" for i in range(head_dim)])
    show_matrix("Concatenated heads", concat_heads, token_labels, [f"concat_{i}" for i in range(d)])
    show_matrix("Output projection W_O", WO, dim_labels, dim_labels)
    show_matrix("Final MHA output", mha, token_labels, dim_labels)
    st.caption("Pada implementasi ini, proyeksi Q/K/V dilakukan lebih dahulu, lalu hasilnya dibagi ke head untuk memudahkan visualisasi.")


# ---------------------------------------------------------------------------
# Stage 11 — Residual and LayerNorm
# ---------------------------------------------------------------------------

elif stage == stage_names[10]:
    st.header("11. Residual connection & Layer Normalization")
    st.write("Residual menggabungkan input sublayer dengan output sublayer. LayerNorm menormalkan fitur pada setiap token.")
    section_formula(r"R_1=H_0+\mathrm{MHA}(H_0)")
    section_formula(r"H_1=\mathrm{LayerNorm}(R_1)")
    show_matrix("Input H₀", H0, token_labels, dim_labels)
    show_matrix("MHA output", mha, token_labels, dim_labels)
    show_matrix("Residual sum R₁", residual1, token_labels, dim_labels)
    show_matrix("LayerNorm output H₁", ln1, token_labels, dim_labels, color_scale="RdBu_r")
    pos = st.slider("Pilih token untuk statistik LayerNorm", 0, L - 1, 0, key="ln_pos")
    stats = pd.DataFrame({
        "Dimensi": dim_labels,
        "Residual input": residual1[pos],
        "Normalized": ln1[pos],
    })
    st.dataframe(stats.round(4), use_container_width=True, hide_index=True)
    c1, c2 = st.columns(2)
    c1.metric("Mean sebelum LN", f"{mean1[pos, 0]:.5f}")
    c2.metric("Variance sebelum LN", f"{var1[pos, 0]:.5f}")


# ---------------------------------------------------------------------------
# Stage 12 — FFN
# ---------------------------------------------------------------------------

elif stage == stage_names[11]:
    st.header("12. Feed Forward Network")
    st.write("FFN diterapkan secara independen pada setiap token, menggunakan bobot yang sama.")
    section_formula(r"\mathrm{FFN}(x)=W_2\mathrm{ReLU}(W_1x+b_1)+b_2")
    show_matrix("W₁: d → d_ff", W1, dim_labels, [f"ff{i}" for i in range(ffn_dim)])
    show_matrix("Pre-activation = H₁W₁ + b₁", ffn_pre, token_labels, [f"ff{i}" for i in range(ffn_dim)])
    show_matrix("ReLU activation", ffn_hidden, token_labels, [f"ff{i}" for i in range(ffn_dim)], color_scale="Oranges")
    show_matrix("W₂: d_ff → d", W2, [f"ff{i}" for i in range(ffn_dim)], dim_labels)
    show_matrix("FFN output", ffn_out, token_labels, dim_labels)
    st.metric("Dimensi FFN", f"{d} → {ffn_dim} → {d}")
    st.caption("ReLU(x) = max(0, x). Nilai negatif menjadi nol; nilai positif dipertahankan.")


# ---------------------------------------------------------------------------
# Stage 13 — Full Transformer block
# ---------------------------------------------------------------------------

elif stage == stage_names[12]:
    st.header("13. Transformer block")
    st.write("Halaman ini menggabungkan operasi Attention, residual, LayerNorm, FFN, residual, dan LayerNorm kedua.")
    st.latex(r"H_1=\mathrm{LN}(H_0+\mathrm{MHA}(H_0))")
    st.latex(r"H_2=\mathrm{LN}(H_1+\mathrm{FFN}(H_1))")
    matrices = {
        "H₀ · Input": H0,
        "MHA output": mha,
        "Residual 1": residual1,
        "LayerNorm 1 / H₁": ln1,
        "FFN output": ffn_out,
        "Residual 2": residual2,
        "H₂ · Block output": H2,
    }
    selected = st.selectbox("Pilih representasi untuk divisualisasikan", list(matrices.keys()))
    show_matrix(selected, matrices[selected], token_labels, dim_labels)
    heatmap(f"Heatmap: {selected}", matrices[selected], dim_labels, tokens, "Viridis")
    st.markdown("**Perubahan representasi**")
    norms = pd.DataFrame({
        "Tahap": list(matrices.keys()),
        "Frobenius norm": [float(np.linalg.norm(v)) for v in matrices.values()],
        "Mean": [float(v.mean()) for v in matrices.values()],
        "Std": [float(v.std()) for v in matrices.values()],
    })
    st.dataframe(norms.round(4), use_container_width=True, hide_index=True)
    st.caption("Nilai norm/mean/std hanya ringkasan numerik, bukan ukuran kualitas pemahaman model.")


# ---------------------------------------------------------------------------
# Stage 14 — Linear projection and logits
# ---------------------------------------------------------------------------

elif stage == stage_names[13]:
    st.header("14. Linear projection & logits")
    st.write("Representasi token diproyeksikan ke dimensi vocabulary untuk menghasilkan skor setiap kandidat token.")
    section_formula(r"Z=H_NW_{\mathrm{vocab}}+b")
    show_matrix("W_vocab", W_vocab, dim_labels, [f"{i}:{t}" for i, t in enumerate(vocab)])
    st.markdown("**Logits untuk seluruh posisi**")
    all_logits = H2 @ W_vocab + bias_vocab
    show_matrix("Logits (L × vocabulary)", all_logits, token_labels, [f"{i}:{t}" for i, t in enumerate(vocab)])
    st.markdown("**Logits pada posisi terakhir**")
    logit_df = pd.DataFrame({"Token kandidat": vocab, "Token ID": range(V), "Logit": logits})
    st.dataframe(logit_df.sort_values("Logit", ascending=False).round(4), use_container_width=True, hide_index=True)
    fig = px.bar(logit_df.sort_values("Logit", ascending=False), x="Token kandidat", y="Logit", title="Raw logits pada posisi terakhir")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Logits adalah skor mentah dan belum merupakan probabilitas; nilainya dapat negatif atau lebih besar dari 1.")


# ---------------------------------------------------------------------------
# Stage 15 — Softmax and token selection
# ---------------------------------------------------------------------------

elif stage == stage_names[14]:
    st.header("15. Softmax & token selection")
    st.write("Logits dibagi temperature, lalu Softmax menghasilkan distribusi probabilitas.")
    section_formula(r"P_i=\frac{\exp(z_i/\tau)}{\sum_j\exp(z_j/\tau)}")
    st.metric("Temperature (τ)", temperature)
    prob_df = pd.DataFrame({"Token": vocab, "Token ID": range(V), "Logit": logits, "Probability": probs})
    prob_df = prob_df.sort_values("Probability", ascending=False)
    st.dataframe(prob_df.round(5), use_container_width=True, hide_index=True)
    fig = px.bar(prob_df, x="Token", y="Probability", title="Distribusi probabilitas token berikutnya")
    st.plotly_chart(fig, use_container_width=True)
    st.success(f"Greedy decoding memilih token **{pred_token}** (ID {pred_id}) dengan probabilitas {probs[pred_id]:.4f}.")
    st.caption("Temperature rendah membuat distribusi cenderung lebih tajam; temperature tinggi membuat distribusi cenderung lebih rata.")


# ---------------------------------------------------------------------------
# Stage 16 — Detokenization
# ---------------------------------------------------------------------------

elif stage == stage_names[15]:
    st.header("16. Detokenization")
    st.write("Token ID dipetakan kembali menjadi token, lalu token output digabung menjadi teks.")
    section_formula(r"Y=\mathrm{Detokenize}([t_1,t_2,\ldots,t_n])")
    st.write("**Token input**")
    st.code(" | ".join(tokens), language="text")
    st.write("**Contoh token hasil prediksi**")
    st.code(f"Token ID: {pred_id}\nToken: {pred_token}", language="text")
    output_text = " ".join(tokens + [pred_token])
    st.text_area("Teks setelah token prediksi ditambahkan", value=output_text, height=100, disabled=True)
    st.warning("Penggabungan token di sini memakai spasi sederhana. Detokenizer nyata menangani aturan subword, spasi, tanda baca, dan karakter khusus.")


# ---------------------------------------------------------------------------
# Stage 17 — Training
# ---------------------------------------------------------------------------

elif stage == stage_names[16]:
    st.header("17. Training: loss, backpropagation & optimizer")
    st.write("Halaman ini memperlihatkan cross-entropy untuk satu target token dan ilustrasi update parameter sederhana.")
    target = st.selectbox(
        "Pilih token target (ground truth)",
        list(range(V)),
        index=min(1, V - 1),
        format_func=lambda i: f"{i}: {vocab[i]}",
    )
    p_target = max(float(probs[target]), 1e-12)
    loss = -math.log(p_target)
    st.latex(r"\mathcal{L}=-\log P(y_{\mathrm{true}}\mid context)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Target token", vocab[target])
    c2.metric("P(target)", f"{p_target:.6f}")
    c3.metric("Cross-entropy loss", f"{loss:.5f}")
    st.markdown("**Gradient untuk logits (single example)**")
    # For softmax + cross entropy: dL/dz = p - one_hot(y)
    grad_logits = probs.copy()
    grad_logits[target] -= 1.0
    show_matrix("∂L / ∂logits = p − one_hot(y)", grad_logits, ["gradient"], [f"{i}:{t}" for i, t in enumerate(vocab)], precision=5, color_scale="RdBu_r")
    st.latex(r"\theta_{t+1}=\theta_t-\eta\nabla_\theta\mathcal{L}")
    lr = st.slider("Learning rate ilustrasi", min_value=0.001, max_value=0.5, value=0.1, step=0.001)
    example_theta = 0.8
    example_gradient = 0.35
    updated_theta = example_theta - lr * example_gradient
    update_df = pd.DataFrame({
        "Komponen": ["Parameter awal", "Gradient", "Learning rate", "Parameter baru"],
        "Nilai": [example_theta, example_gradient, lr, updated_theta],
    })
    st.dataframe(update_df.round(6), use_container_width=True, hide_index=True)
    st.caption("Update parameter di atas adalah contoh skalar untuk menjelaskan Gradient Descent. Training model nyata memperbarui seluruh tensor parameter menggunakan optimizer seperti AdamW.")


# ---------------------------------------------------------------------------
# Stage 18 — Overview
# ---------------------------------------------------------------------------

elif stage == stage_names[17]:
    st.header("18. End-to-end overview")
    st.write("Ringkasan tensor utama yang dihasilkan sepanjang simulasi.")
    overview = [
        ("Input tokens", (L,), "Token sequence"),
        ("Token IDs", ids.shape, "Integer indices"),
        ("Embedding matrix E", E.shape, "Vocabulary × dimension"),
        ("X_emb", X_emb.shape, "Embedding lookup"),
        ("PE", PE.shape, "Positional encoding"),
        ("H₀", H0.shape, "Embedding + position"),
        ("Q", Q.shape, "Query projection"),
        ("K", K.shape, "Key projection"),
        ("V", Val.shape, "Value projection"),
        ("Attention score", scores.shape, "QKᵀ / √dₖ"),
        ("Attention weight", A.shape, "Softmax scores"),
        ("Attention output", O.shape, "A × V"),
        ("MHA output", mha.shape, "Concatenated heads + W_O"),
        ("H₁", ln1.shape, "After attention residual + LN"),
        ("FFN output", ffn_out.shape, "Position-wise feed forward"),
        ("H₂", H2.shape, "Transformer block output"),
        ("Logits", logits.shape, "Last position × vocabulary"),
        ("Probabilities", probs.shape, "Softmax output"),
    ]
    overview_df = pd.DataFrame(overview, columns=["Tensor", "Shape", "Keterangan"])
    st.dataframe(overview_df, use_container_width=True, hide_index=True)
    st.markdown("**Pipeline ringkas**")
    st.code(
        """text
  ↓ tokenizer
tokens
  ↓ vocabulary lookup
token IDs
  ↓ embedding lookup
X_emb
  + positional encoding
H0
  ↓ Q, K, V projections
Q, K, V
  ↓ scaled dot-product attention
attention output
  ↓ multi-head + output projection
MHA
  ↓ residual + LayerNorm
H1
  ↓ FFN + residual + LayerNorm
H2
  ↓ vocabulary projection
logits
  ↓ softmax + decoding
next token""",
        language="text",
    )
    st.success(f"Simulasi selesai. Token kandidat dengan probabilitas tertinggi: **{pred_token}**.")


st.divider()
st.caption(
    "Transformer Mathematics Lab · Educational miniature model. "
    "Angka yang ditampilkan bergantung pada input, seed, dimensi, dan konfigurasi sidebar."
)
