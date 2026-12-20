"""
Transformer Mathematics Lab — Streamlit
========================================
Interactive, stage-by-stage numerical simulation of a small Transformer.

Run:
    pip install streamlit numpy pandas plotly
    streamlit run transformer_lab.py

Notes:
- This is an educational, deterministic miniature Transformer.
- Tokenization uses Byte-Pair Encoding (BPE) via `tiktoken` (`cl100k_base`).
- Embeddings and weights are generated deterministically from the seed.
- Every stage in `stage_names` is persisted to SQLite (`st/db/transformer_lab.db3`).
- The default block uses Post-LayerNorm, matching the equations in the
  accompanying explanation. Modern architectures may use Pre-LayerNorm.
- The output head demonstrates next-token probabilities. The training page
  demonstrates cross-entropy and a simple gradient-descent update conceptually.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import tiktoken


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
    st.plotly_chart(fig, width="stretch", alt=f"Heatmap {title}")


def explain_shape(name: str, arr: np.ndarray, explanation: str):
    st.info(f"**{name}** memiliki shape `{arr.shape}`. {explanation}")


def section_formula(formula: str):
    with st.container(border=True):
        st.latex(formula)


# ---------------------------------------------------------------------------
# BPE Tokenizer & SQLite persistence helpers
# ---------------------------------------------------------------------------

DB_PATH = Path(__file__).resolve().parent.parent / "db" / "transformer_lab.db3"
BPE_ENCODING_NAME = "cl100k_base"


@st.cache_resource
def get_bpe_encoder(encoding_name: str = BPE_ENCODING_NAME) -> tiktoken.Encoding:
    return tiktoken.get_encoding(encoding_name)


def bpe_tokenize(text: str, enc: tiktoken.Encoding, max_tokens: int = 12) -> Tuple[List[str], List[int]]:
    cleaned = text.strip()
    if not cleaned:
        return ["[EMPTY]"], [0]
    bpe_ids = enc.encode(cleaned)[:max_tokens]
    tokens = [
        enc.decode_single_token_bytes(tid).decode("utf-8", errors="replace")
        for tid in bpe_ids
    ]
    return tokens, bpe_ids


def format_token_visual(tok: str) -> str:
    return tok.replace(" ", "␣").replace("\n", "↵").replace("\t", "⇥")


def stage_prefix(stage_name: str) -> str:
    num_match = re.match(r"^(\d{2})", stage_name.strip())
    num = num_match.group(1) if num_match else "00"
    return f"stage_{num}_"


def _save_matrix_rows(
    conn: sqlite3.Connection,
    table_name: str,
    run_key: str,
    arr: np.ndarray,
    row_labels: List[str],
    col_labels: List[str],
) -> None:
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS "{table_name}" (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_key TEXT NOT NULL,
            row_idx INTEGER NOT NULL,
            row_label TEXT NOT NULL,
            col_idx INTEGER NOT NULL,
            col_label TEXT NOT NULL,
            value REAL NOT NULL,
            FOREIGN KEY (run_key) REFERENCES simulation_runs(run_key) ON DELETE CASCADE
        )
        """
    )
    conn.execute(f'DELETE FROM "{table_name}" WHERE run_key = ?', (run_key,))
    a2d = np.asarray(arr, dtype=float)
    if a2d.ndim == 1:
        a2d = a2d.reshape(1, -1)
    rows = [
        (run_key, r_idx, str(row_labels[r_idx]), c_idx, str(col_labels[c_idx]), float(a2d[r_idx, c_idx]))
        for r_idx in range(a2d.shape[0])
        for c_idx in range(a2d.shape[1])
    ]
    conn.executemany(
        f'INSERT INTO "{table_name}" (run_key, row_idx, row_label, col_idx, col_label, value) VALUES (?, ?, ?, ?, ?, ?)',
        rows,
    )


def _save_head_matrix_rows(
    conn: sqlite3.Connection,
    table_name: str,
    run_key: str,
    matrices: List[np.ndarray],
    row_labels: List[str],
    col_labels_fn,
) -> None:
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS "{table_name}" (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_key TEXT NOT NULL,
            head_idx INTEGER NOT NULL,
            row_idx INTEGER NOT NULL,
            row_label TEXT NOT NULL,
            col_idx INTEGER NOT NULL,
            col_label TEXT NOT NULL,
            value REAL NOT NULL,
            FOREIGN KEY (run_key) REFERENCES simulation_runs(run_key) ON DELETE CASCADE
        )
        """
    )
    conn.execute(f'DELETE FROM "{table_name}" WHERE run_key = ?', (run_key,))
    rows = []
    for h_idx, mat in enumerate(matrices, start=1):
        m2d = np.asarray(mat, dtype=float)
        c_labels = col_labels_fn(h_idx, m2d.shape[1])
        for r_idx in range(m2d.shape[0]):
            for c_idx in range(m2d.shape[1]):
                rows.append(
                    (run_key, h_idx, r_idx, str(row_labels[r_idx]), c_idx, str(c_labels[c_idx]), float(m2d[r_idx, c_idx]))
                )
    conn.executemany(
        f'INSERT INTO "{table_name}" (run_key, head_idx, row_idx, row_label, col_idx, col_label, value) VALUES (?, ?, ?, ?, ?, ?, ?)',
        rows,
    )


def persist_stages_to_sqlite(
    db_path: Path,
    run_key: str,
    config: Dict[str, Any],
    data: Dict[str, Any],
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON")

        # Migrate away from legacy payload_json-only tables if present
        has_sim_runs = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='simulation_runs'"
        ).fetchone()
        if not has_sim_runs:
            legacy_tables = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'stage_%'"
                ).fetchall()
            ]
            for tbl in legacy_tables:
                conn.execute(f'DROP TABLE IF EXISTS "{tbl}"')

        # Parameter table (separated from stage result tables)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS simulation_runs (
                run_key TEXT PRIMARY KEY,
                input_text TEXT NOT NULL,
                seed INTEGER NOT NULL,
                dim INTEGER NOT NULL,
                heads INTEGER NOT NULL,
                vocab_size INTEGER NOT NULL,
                ffn_dim INTEGER NOT NULL,
                temperature REAL NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO simulation_runs (
                run_key, input_text, seed, dim, heads, vocab_size, ffn_dim, temperature, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_key) DO UPDATE SET
                updated_at = excluded.updated_at
            """,
            (
                run_key,
                config["input_text"],
                int(config["seed"]),
                int(config["dim"]),
                int(config["heads"]),
                int(config["vocab_size"]),
                int(config["ffn_dim"]),
                float(config["temperature"]),
                now_iso,
            ),
        )

        # Stage 01 · Input text
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stage_01_input_text (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_key TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                char_count INTEGER NOT NULL,
                token_count INTEGER NOT NULL,
                dim INTEGER NOT NULL,
                FOREIGN KEY (run_key) REFERENCES simulation_runs(run_key) ON DELETE CASCADE
            )
            """
        )
        conn.execute("DELETE FROM stage_01_input_text WHERE run_key = ?", (run_key,))
        conn.execute(
            "INSERT INTO stage_01_input_text (run_key, raw_text, char_count, token_count, dim) VALUES (?, ?, ?, ?, ?)",
            (run_key, config["input_text"], len(config["input_text"]), data["L"], data["d"]),
        )

        # Stage 02 · Tokenization (BPE)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stage_02_tokenization (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_key TEXT NOT NULL,
                position INTEGER NOT NULL,
                encoding_name TEXT NOT NULL,
                token_raw TEXT NOT NULL,
                token_visual TEXT NOT NULL,
                bpe_id INTEGER NOT NULL,
                char_len INTEGER NOT NULL,
                byte_len INTEGER NOT NULL,
                FOREIGN KEY (run_key) REFERENCES simulation_runs(run_key) ON DELETE CASCADE
            )
            """
        )
        conn.execute("DELETE FROM stage_02_tokenization WHERE run_key = ?", (run_key,))
        conn.executemany(
            "INSERT INTO stage_02_tokenization (run_key, position, encoding_name, token_raw, token_visual, bpe_id, char_len, byte_len) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (run_key, idx + 1, BPE_ENCODING_NAME, tok, vis, int(bid), len(tok), len(tok.encode("utf-8")))
                for idx, (tok, vis, bid) in enumerate(zip(data["tokens"], data["tokens_visual"], data["bpe_ids"]))
            ],
        )

        # Stage 03 · Token ID & vocabulary (2 tables)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stage_03_token_ids (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_key TEXT NOT NULL,
                position INTEGER NOT NULL,
                token_visual TEXT NOT NULL,
                bpe_id INTEGER NOT NULL,
                sim_token_id INTEGER NOT NULL,
                FOREIGN KEY (run_key) REFERENCES simulation_runs(run_key) ON DELETE CASCADE
            )
            """
        )
        conn.execute("DELETE FROM stage_03_token_ids WHERE run_key = ?", (run_key,))
        conn.executemany(
            "INSERT INTO stage_03_token_ids (run_key, position, token_visual, bpe_id, sim_token_id) VALUES (?, ?, ?, ?, ?)",
            [
                (run_key, idx + 1, vis, int(bid), int(sid))
                for idx, (vis, bid, sid) in enumerate(zip(data["tokens_visual"], data["bpe_ids"], data["ids"]))
            ],
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stage_03_vocabulary (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_key TEXT NOT NULL,
                sim_token_id INTEGER NOT NULL,
                token_raw TEXT NOT NULL,
                token_visual TEXT NOT NULL,
                FOREIGN KEY (run_key) REFERENCES simulation_runs(run_key) ON DELETE CASCADE
            )
            """
        )
        conn.execute("DELETE FROM stage_03_vocabulary WHERE run_key = ?", (run_key,))
        conn.executemany(
            "INSERT INTO stage_03_vocabulary (run_key, sim_token_id, token_raw, token_visual) VALUES (?, ?, ?, ?)",
            [(run_key, i, v, format_token_visual(v)) for i, v in enumerate(data["vocab"])],
        )

        # Stage 04 · Word embedding (2 tables)
        vocab_labels = [f"{i}: {format_token_visual(t)}" for i, t in enumerate(data["vocab"])]
        _save_matrix_rows(conn, "stage_04_embedding_matrix_e", run_key, data["E"], vocab_labels, data["dim_labels"])
        _save_matrix_rows(conn, "stage_04_x_emb", run_key, data["X_emb"], data["token_labels"], data["dim_labels"])

        # Stage 05 · Positional encoding (2 tables)
        _save_matrix_rows(conn, "stage_05_pe", run_key, data["PE"], data["token_labels"], data["dim_labels"])
        _save_matrix_rows(conn, "stage_05_h0", run_key, data["H0"], data["token_labels"], data["dim_labels"])

        # Stage 06 · Query, Key, Value (6 tables)
        _save_matrix_rows(conn, "stage_06_w_q", run_key, data["WQ"], data["dim_labels"], data["dim_labels"])
        _save_matrix_rows(conn, "stage_06_w_k", run_key, data["WK"], data["dim_labels"], data["dim_labels"])
        _save_matrix_rows(conn, "stage_06_w_v", run_key, data["WV"], data["dim_labels"], data["dim_labels"])
        _save_matrix_rows(conn, "stage_06_q", run_key, data["Q"], data["token_labels"], data["dim_labels"])
        _save_matrix_rows(conn, "stage_06_k", run_key, data["K"], data["token_labels"], data["dim_labels"])
        _save_matrix_rows(conn, "stage_06_v", run_key, data["Val"], data["token_labels"], data["dim_labels"])

        # Stage 07 · Attention score
        _save_matrix_rows(conn, "stage_07_attention_scores", run_key, data["scores"], data["tokens_visual"], data["tokens_visual"])

        # Stage 08 · Softmax & attention weight (2 tables)
        _save_matrix_rows(conn, "stage_08_attention_weights", run_key, data["A"], data["tokens_visual"], data["tokens_visual"])
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stage_08_row_sums (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_key TEXT NOT NULL,
                position INTEGER NOT NULL,
                query_token TEXT NOT NULL,
                row_sum REAL NOT NULL,
                FOREIGN KEY (run_key) REFERENCES simulation_runs(run_key) ON DELETE CASCADE
            )
            """
        )
        conn.execute("DELETE FROM stage_08_row_sums WHERE run_key = ?", (run_key,))
        conn.executemany(
            "INSERT INTO stage_08_row_sums (run_key, position, query_token, row_sum) VALUES (?, ?, ?, ?)",
            [(run_key, i + 1, tok, float(s)) for i, (tok, s) in enumerate(zip(data["tokens_visual"], data["A"].sum(axis=1)))],
        )

        # Stage 09 · Attention output
        _save_matrix_rows(conn, "stage_09_attention_output", run_key, data["O"], data["token_labels"], data["dim_labels"])

        # Stage 10 · Multi-head attention (5 tables)
        _save_head_matrix_rows(
            conn, "stage_10_head_weights", run_key, data["head_weights"], data["tokens_visual"],
            lambda _h, _n: data["tokens_visual"],
        )
        _save_head_matrix_rows(
            conn, "stage_10_head_outputs", run_key, data["head_outputs"], data["token_labels"],
            lambda h, n: [f"h{h}_d{i}" for i in range(n)],
        )
        _save_matrix_rows(conn, "stage_10_concat_heads", run_key, data["concat_heads"], data["token_labels"], [f"concat_{i}" for i in range(data["d"])])
        _save_matrix_rows(conn, "stage_10_w_o", run_key, data["WO"], data["dim_labels"], data["dim_labels"])
        _save_matrix_rows(conn, "stage_10_mha_output", run_key, data["mha"], data["token_labels"], data["dim_labels"])

        # Stage 11 · Residual & LayerNorm (3 tables)
        _save_matrix_rows(conn, "stage_11_residual1", run_key, data["residual1"], data["token_labels"], data["dim_labels"])
        _save_matrix_rows(conn, "stage_11_layernorm1", run_key, data["ln1"], data["token_labels"], data["dim_labels"])
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stage_11_stats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_key TEXT NOT NULL,
                position INTEGER NOT NULL,
                token_visual TEXT NOT NULL,
                mean_before_ln REAL NOT NULL,
                var_before_ln REAL NOT NULL,
                FOREIGN KEY (run_key) REFERENCES simulation_runs(run_key) ON DELETE CASCADE
            )
            """
        )
        conn.execute("DELETE FROM stage_11_stats WHERE run_key = ?", (run_key,))
        conn.executemany(
            "INSERT INTO stage_11_stats (run_key, position, token_visual, mean_before_ln, var_before_ln) VALUES (?, ?, ?, ?, ?)",
            [
                (run_key, i, tok, float(data["mean1"][i, 0]), float(data["var1"][i, 0]))
                for i, tok in enumerate(data["tokens_visual"])
            ],
        )

        # Stage 12 · Feed Forward Network (5 tables)
        ff_labels = [f"ff{i}" for i in range(int(config["ffn_dim"]))]
        _save_matrix_rows(conn, "stage_12_w1", run_key, data["W1"], data["dim_labels"], ff_labels)
        _save_matrix_rows(conn, "stage_12_ffn_pre", run_key, data["ffn_pre"], data["token_labels"], ff_labels)
        _save_matrix_rows(conn, "stage_12_ffn_hidden", run_key, data["ffn_hidden"], data["token_labels"], ff_labels)
        _save_matrix_rows(conn, "stage_12_w2", run_key, data["W2"], ff_labels, data["dim_labels"])
        _save_matrix_rows(conn, "stage_12_ffn_out", run_key, data["ffn_out"], data["token_labels"], data["dim_labels"])

        # Stage 13 · Transformer block (3 tables)
        _save_matrix_rows(conn, "stage_13_residual2", run_key, data["residual2"], data["token_labels"], data["dim_labels"])
        _save_matrix_rows(conn, "stage_13_h2", run_key, data["H2"], data["token_labels"], data["dim_labels"])
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stage_13_block_summary (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_key TEXT NOT NULL,
                step_name TEXT NOT NULL,
                frobenius_norm REAL NOT NULL,
                mean_val REAL NOT NULL,
                std_val REAL NOT NULL,
                FOREIGN KEY (run_key) REFERENCES simulation_runs(run_key) ON DELETE CASCADE
            )
            """
        )
        conn.execute("DELETE FROM stage_13_block_summary WHERE run_key = ?", (run_key,))
        block_mats = [
            ("H0 · Input", data["H0"]),
            ("MHA output", data["mha"]),
            ("Residual 1", data["residual1"]),
            ("LayerNorm 1 / H1", data["ln1"]),
            ("FFN output", data["ffn_out"]),
            ("Residual 2", data["residual2"]),
            ("H2 · Block output", data["H2"]),
        ]
        conn.executemany(
            "INSERT INTO stage_13_block_summary (run_key, step_name, frobenius_norm, mean_val, std_val) VALUES (?, ?, ?, ?, ?)",
            [(run_key, name, float(np.linalg.norm(m)), float(m.mean()), float(m.std())) for name, m in block_mats],
        )

        # Stage 14 · Linear projection & logits (3 tables)
        vocab_short = [f"{i}:{format_token_visual(t)}" for i, t in enumerate(data["vocab"])]
        _save_matrix_rows(conn, "stage_14_w_vocab", run_key, data["W_vocab"], data["dim_labels"], vocab_short)
        _save_matrix_rows(conn, "stage_14_all_logits", run_key, data["all_logits"], data["token_labels"], vocab_short)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stage_14_last_logits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_key TEXT NOT NULL,
                sim_token_id INTEGER NOT NULL,
                token_visual TEXT NOT NULL,
                logit REAL NOT NULL,
                FOREIGN KEY (run_key) REFERENCES simulation_runs(run_key) ON DELETE CASCADE
            )
            """
        )
        conn.execute("DELETE FROM stage_14_last_logits WHERE run_key = ?", (run_key,))
        conn.executemany(
            "INSERT INTO stage_14_last_logits (run_key, sim_token_id, token_visual, logit) VALUES (?, ?, ?, ?)",
            [(run_key, i, format_token_visual(t), float(l)) for i, (t, l) in enumerate(zip(data["vocab"], data["logits"]))],
        )

        # Stage 15 · Softmax & token selection
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stage_15_probabilities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_key TEXT NOT NULL,
                sim_token_id INTEGER NOT NULL,
                token_visual TEXT NOT NULL,
                logit REAL NOT NULL,
                probability REAL NOT NULL,
                is_predicted INTEGER NOT NULL,
                FOREIGN KEY (run_key) REFERENCES simulation_runs(run_key) ON DELETE CASCADE
            )
            """
        )
        conn.execute("DELETE FROM stage_15_probabilities WHERE run_key = ?", (run_key,))
        conn.executemany(
            "INSERT INTO stage_15_probabilities (run_key, sim_token_id, token_visual, logit, probability, is_predicted) VALUES (?, ?, ?, ?, ?, ?)",
            [
                (run_key, i, format_token_visual(t), float(l), float(p), 1 if i == data["pred_id"] else 0)
                for i, (t, l, p) in enumerate(zip(data["vocab"], data["logits"], data["probs"]))
            ],
        )

        # Stage 16 · Detokenization
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stage_16_detokenization (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_key TEXT NOT NULL,
                input_tokens_visual TEXT NOT NULL,
                pred_id INTEGER NOT NULL,
                pred_token TEXT NOT NULL,
                detokenized_text TEXT NOT NULL,
                FOREIGN KEY (run_key) REFERENCES simulation_runs(run_key) ON DELETE CASCADE
            )
            """
        )
        conn.execute("DELETE FROM stage_16_detokenization WHERE run_key = ?", (run_key,))
        conn.execute(
            "INSERT INTO stage_16_detokenization (run_key, input_tokens_visual, pred_id, pred_token, detokenized_text) VALUES (?, ?, ?, ?, ?)",
            (run_key, " | ".join(data["tokens_visual"]), int(data["pred_id"]), data["pred_token"], data["detokenized_text"]),
        )

        # Stage 17 · Training: loss & gradient (2 tables)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stage_17_loss_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_key TEXT NOT NULL,
                target_id INTEGER NOT NULL,
                target_token TEXT NOT NULL,
                p_target REAL NOT NULL,
                cross_entropy_loss REAL NOT NULL,
                FOREIGN KEY (run_key) REFERENCES simulation_runs(run_key) ON DELETE CASCADE
            )
            """
        )
        conn.execute("DELETE FROM stage_17_loss_metrics WHERE run_key = ?", (run_key,))
        conn.execute(
            "INSERT INTO stage_17_loss_metrics (run_key, target_id, target_token, p_target, cross_entropy_loss) VALUES (?, ?, ?, ?, ?)",
            (run_key, data["default_target_idx"], data["vocab"][data["default_target_idx"]], data["default_p_target"], data["default_loss"]),
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stage_17_grad_logits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_key TEXT NOT NULL,
                sim_token_id INTEGER NOT NULL,
                token_visual TEXT NOT NULL,
                grad_value REAL NOT NULL,
                FOREIGN KEY (run_key) REFERENCES simulation_runs(run_key) ON DELETE CASCADE
            )
            """
        )
        conn.execute("DELETE FROM stage_17_grad_logits WHERE run_key = ?", (run_key,))
        conn.executemany(
            "INSERT INTO stage_17_grad_logits (run_key, sim_token_id, token_visual, grad_value) VALUES (?, ?, ?, ?)",
            [(run_key, i, format_token_visual(t), float(g)) for i, (t, g) in enumerate(zip(data["vocab"], data["default_grad_logits"]))],
        )

        # Stage 18 · End-to-end overview
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stage_18_overview (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_key TEXT NOT NULL,
                tensor_name TEXT NOT NULL,
                shape_str TEXT NOT NULL,
                description TEXT NOT NULL,
                FOREIGN KEY (run_key) REFERENCES simulation_runs(run_key) ON DELETE CASCADE
            )
            """
        )
        conn.execute("DELETE FROM stage_18_overview WHERE run_key = ?", (run_key,))
        conn.executemany(
            "INSERT INTO stage_18_overview (run_key, tensor_name, shape_str, description) VALUES (?, ?, ?, ?)",
            [(run_key, name, str(shape), desc) for name, shape, desc in data["overview_rows"]],
        )

        conn.commit()


# ---------------------------------------------------------------------------
# Sidebar configuration
# ---------------------------------------------------------------------------

st.sidebar.header("⚙️ Konfigurasi simulasi")
text_input = st.sidebar.text_area(
    "Input teks",
    value="Saya belajar Transformer",
    help="Tokenizer menggunakan Byte-Pair Encoding (BPE) tiktoken (cl100k_base) untuk memecah teks menjadi subword.",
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

# BPE tokenizer (Byte-Pair Encoding) using tiktoken cl100k_base.
bpe_encoder = get_bpe_encoder(BPE_ENCODING_NAME)
tokens, bpe_ids = bpe_tokenize(text_input, bpe_encoder, max_tokens=12)
tokens_visual = [format_token_visual(t) for t in tokens]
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

token_labels = [f"{i}: {t}" for i, t in enumerate(tokens_visual)]
dim_labels = [f"d{i}" for i in range(d)]

# Persist all 18 stage snapshots to SQLite (st/db/transformer_lab.db3)
sim_config: Dict[str, Any] = {
    "input_text": text_input,
    "seed": int(seed),
    "dim": d,
    "heads": int(heads),
    "vocab_size": V,
    "ffn_dim": int(ffn_dim),
    "temperature": float(temperature),
}
run_key = hashlib.sha256(json.dumps(sim_config, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]

all_logits_matrix = H2 @ W_vocab + bias_vocab
default_target_idx = min(1, V - 1)
default_p_target = max(float(probs[default_target_idx]), 1e-12)
default_loss = -math.log(default_p_target)
default_grad_logits = probs.copy()
default_grad_logits[default_target_idx] -= 1.0
detokenized_text = "".join(tokens) + (pred_token if not pred_token.startswith("token_") else f" {pred_token}")

overview_rows = [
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

stage_data_bundle: Dict[str, Any] = {
    "L": L,
    "d": d,
    "tokens": tokens,
    "tokens_visual": tokens_visual,
    "bpe_ids": bpe_ids,
    "ids": ids,
    "vocab": vocab,
    "token_labels": token_labels,
    "dim_labels": dim_labels,
    "E": E,
    "X_emb": X_emb,
    "PE": PE,
    "H0": H0,
    "WQ": WQ,
    "WK": WK,
    "WV": WV,
    "WO": WO,
    "Q": Q,
    "K": K,
    "Val": Val,
    "scores": scores,
    "A": A,
    "O": O,
    "head_weights": head_weights,
    "head_outputs": head_outputs,
    "concat_heads": concat_heads,
    "mha": mha,
    "residual1": residual1,
    "ln1": ln1,
    "mean1": mean1,
    "var1": var1,
    "W1": W1,
    "W2": W2,
    "ffn_pre": ffn_pre,
    "ffn_hidden": ffn_hidden,
    "ffn_out": ffn_out,
    "residual2": residual2,
    "H2": H2,
    "W_vocab": W_vocab,
    "all_logits": all_logits_matrix,
    "logits": logits,
    "probs": probs,
    "pred_id": pred_id,
    "pred_token": pred_token,
    "detokenized_text": detokenized_text,
    "default_target_idx": default_target_idx,
    "default_p_target": default_p_target,
    "default_loss": default_loss,
    "default_grad_logits": default_grad_logits,
    "overview_rows": overview_rows,
}

# Re-save if parameters changed, DB missing, or legacy schema still present
need_persist = st.session_state.get("_transformer_lab_last_run_key_v2") != run_key or not DB_PATH.exists()
if not need_persist:
    with sqlite3.connect(DB_PATH) as _check_conn:
        need_persist = (
            _check_conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='simulation_runs'"
            ).fetchone()
            is None
        )
if need_persist:
    persist_stages_to_sqlite(DB_PATH, run_key, sim_config, stage_data_bundle)
    st.session_state["_transformer_lab_last_run_key_v2"] = run_key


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
    st.header("02. Tokenization (BPE)")
    st.write(
        f"Tokenizer Byte-Pair Encoding (**BPE**, encoding `{BPE_ENCODING_NAME}` via `tiktoken`) "
        "memecah teks menjadi unit *subword* berdasarkan frekuensi pasangan byte."
    )
    section_formula(r"X \xrightarrow{\text{BPE Tokenizer}} T=[t_1,t_2,\ldots,t_L]")
    st.code(f"Input: {text_input!r}\n\nBPE Tokens: {tokens}\nBPE IDs ({BPE_ENCODING_NAME}): {bpe_ids}", language="text")
    df = pd.DataFrame({
        "Posisi": np.arange(1, L + 1),
        "Token BPE (raw)": tokens,
        "Token BPE (visual)": tokens_visual,
        "BPE ID (cl100k_base)": bpe_ids,
        "Panjang karakter": [len(t) for t in tokens],
        "Panjang byte (UTF-8)": [len(t.encode("utf-8")) for t in tokens],
    })
    st.dataframe(df, width="stretch", hide_index=True, alt="Tabel hasil tokenisasi BPE")
    c1, c2 = st.columns(2)
    c1.metric("Sequence length (L)", L)
    c2.metric("Rata-rata karakter/token", round(np.mean([len(t) for t in tokens]), 2))
    st.info("Simbol `␣` pada kolom visual menandakan spasi awal yang melekat pada subword BPE (misalnya `' bel'` → `'␣bel'`).")


# ---------------------------------------------------------------------------
# Stage 03 — Token IDs
# ---------------------------------------------------------------------------

elif stage == stage_names[2]:
    st.header("03. Token ID & vocabulary")
    st.write("Setiap token BPE memiliki ID global pada tokenizer dan dipetakan ke indeks lokal `0..V-1` di dalam vocabulary simulasi.")
    section_formula(r"I=f(T),\qquad i_j\in\{0,1,\ldots,V-1\}")
    df = pd.DataFrame({
        "Posisi": np.arange(1, L + 1),
        "Token BPE": tokens_visual,
        "BPE ID (cl100k_base)": bpe_ids,
        "Sim Token ID": ids,
    })
    st.dataframe(df, width="stretch", hide_index=True, alt="Tabel pemetaan token BPE ke Token ID simulasi")
    st.markdown("**Vocabulary simulasi**")
    vocab_df = pd.DataFrame({"Sim Token ID": range(V), "Token": [format_token_visual(v) for v in vocab]})
    st.dataframe(vocab_df, width="stretch", height=350, hide_index=True, alt="Daftar vocabulary simulasi")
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
    st.dataframe(compare.round(4), width="stretch", hide_index=True, alt="Perbandingan embedding dan positional encoding")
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
    st.dataframe(qkv_df.round(4), width="stretch", hide_index=True, alt="Perbandingan Query, Key, dan Value untuk satu token")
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
        width="stretch",
        hide_index=True,
        alt="Jumlah bobot attention per baris query",
    )
    selected = st.selectbox("Lihat distribusi untuk query token", list(range(L)), format_func=lambda i: f"{i}: {tokens_visual[i]}")
    fig = px.bar(x=tokens_visual, y=A[selected], labels={"x": "Key token", "y": "Attention weight"}, title=f"Attention distribution untuk query '{tokens_visual[selected]}'")
    st.plotly_chart(fig, width="stretch", alt="Distribusi bobot attention untuk token query terpilih")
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
    st.dataframe(stats.round(4), width="stretch", hide_index=True, alt="Statistik LayerNorm untuk token terpilih")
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
    st.dataframe(norms.round(4), width="stretch", hide_index=True, alt="Ringkasan norm, mean, dan std antar tahap Transformer block")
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
    st.dataframe(logit_df.sort_values("Logit", ascending=False).round(4), width="stretch", hide_index=True, alt="Skor logit kandidat token pada posisi terakhir")
    fig = px.bar(logit_df.sort_values("Logit", ascending=False), x="Token kandidat", y="Logit", title="Raw logits pada posisi terakhir")
    st.plotly_chart(fig, width="stretch", alt="Grafik batang raw logits pada posisi terakhir")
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
    st.dataframe(prob_df.round(5), width="stretch", hide_index=True, alt="Distribusi probabilitas softmax untuk token berikutnya")
    fig = px.bar(prob_df, x="Token", y="Probability", title="Distribusi probabilitas token berikutnya")
    st.plotly_chart(fig, width="stretch", alt="Grafik batang distribusi probabilitas token berikutnya")
    st.success(f"Greedy decoding memilih token **{pred_token}** (ID {pred_id}) dengan probabilitas {probs[pred_id]:.4f}.")
    st.caption("Temperature rendah membuat distribusi cenderung lebih tajam; temperature tinggi membuat distribusi cenderung lebih rata.")


# ---------------------------------------------------------------------------
# Stage 16 — Detokenization
# ---------------------------------------------------------------------------

elif stage == stage_names[15]:
    st.header("16. Detokenization")
    st.write("Token ID dipetakan kembali menjadi subword BPE, lalu digabung menjadi teks utuh.")
    section_formula(r"Y=\mathrm{Detokenize}([t_1,t_2,\ldots,t_n])")
    st.write("**Token BPE input**")
    st.code(" | ".join(tokens_visual), language="text")
    st.write("**Contoh token hasil prediksi**")
    st.code(f"Sim Token ID: {pred_id}\nToken: {format_token_visual(pred_token)}", language="text")
    st.text_area("Teks hasil detokenisasi BPE + token prediksi", value=detokenized_text, height=100, disabled=True)
    st.info("Pada BPE, spasi antar-kata sudah melekat pada subword (misalnya `'␣bel'`), sehingga penggabungan subword langsung merekonstruksi spasi secara alami.")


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
    st.dataframe(update_df.round(6), width="stretch", hide_index=True, alt="Ilustrasi pembaruan parameter dengan Gradient Descent")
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
    st.dataframe(overview_df, width="stretch", hide_index=True, alt="Ringkasan seluruh tensor dan shape pada pipeline Transformer")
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


active_prefix = stage_prefix(stage)
db_exp = st.expander(
    f"🗄️ Database SQLite: `st/db/transformer_lab.db3` (prefix tahap: `{active_prefix}*`)",
    expanded=False,
    on_change="rerun",
)
if db_exp.open:
    with db_exp:
        if DB_PATH.exists():
            with sqlite3.connect(DB_PATH) as conn:
                all_tables_df = pd.read_sql_query(
                    "SELECT name AS table_name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name",
                    conn,
                )
                stage_tables = [
                    t for t in all_tables_df["table_name"].tolist() if t.startswith(active_prefix)
                ]
                runs_df = pd.read_sql_query(
                    "SELECT * FROM simulation_runs ORDER BY updated_at DESC LIMIT 20",
                    conn,
                )
                st.caption(
                    f"Lokasi berkas: `{DB_PATH}` · Total tabel: {len(all_tables_df)} "
                    f"(1 tabel parameter `simulation_runs` + {len(all_tables_df) - 1} tabel hasil stage)"
                )
                if stage_tables:
                    selected_tbl = st.selectbox(
                        "Pilih tabel hasil untuk tahap ini",
                        stage_tables,
                        key="db_stage_table_select",
                    )
                    rows_df = pd.read_sql_query(
                        f'SELECT * FROM "{selected_tbl}" WHERE run_key = ? LIMIT 100',
                        conn,
                        params=(run_key,),
                    )
                    st.dataframe(rows_df, width="stretch", hide_index=True, alt=f"Data hasil pada tabel {selected_tbl}")
                with st.popover("Lihat tabel parameter (`simulation_runs`) & daftar seluruh tabel"):
                    st.markdown("**Parameter simulasi (`simulation_runs`)**")
                    st.dataframe(runs_df, width="stretch", hide_index=True, alt="Tabel parameter simulasi")
                    st.markdown("**Seluruh tabel di `transformer_lab.db3`**")
                    st.dataframe(all_tables_df, width="stretch", hide_index=True, alt="Daftar seluruh tabel SQLite")
        else:
            st.warning("Berkas database SQLite belum tersedia.")

st.divider()
st.caption(
    "Transformer Mathematics Lab · Educational miniature model. "
    "Angka yang ditampilkan bergantung pada input, seed, dimensi, dan konfigurasi sidebar."
)
