"""Fungsi komputasi murni dan pemuat basis pengetahuan untuk simulasi Streamlit Wikiz."""

from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wikiz.config import WikizConfig  # noqa: E402
from wikiz.models import LintReport, WikiPage  # noqa: E402
from wikiz.retrieval.search import SearchHit, hybrid_search  # noqa: E402
from wikiz.wiki.linter import lint_wiki  # noqa: E402
from wikiz.wiki.parser import load_wiki_pages  # noqa: E402


def get_wikiz_config() -> WikizConfig:
    """Bangun konfigurasi Wikiz mengarah ke root repositori."""
    return WikizConfig.from_env(root_dir=PROJECT_ROOT, offline=True)


def load_knowledge_snapshot() -> tuple[list[WikiPage], dict[str, Any], LintReport, str]:
    """Muat halaman wiki, graf relasi OKF, laporan lint, dan log kronologis."""
    config = get_wikiz_config()
    pages, _ = load_wiki_pages(config)
    graph_data: dict[str, Any] = {"edges": []}
    if config.relations_file.exists():
        graph_data = yaml.safe_load(config.relations_file.read_text(encoding="utf-8")) or {"edges": []}
    report = lint_wiki(config)
    log_text = config.log_file.read_text(encoding="utf-8") if config.log_file.exists() else ""
    return pages, graph_data, report, log_text


def run_hybrid_search(query: str, top_k: int = 5) -> list[SearchHit]:
    """Jalankan pencarian hibrida (leksikal + graf OKF)."""
    return hybrid_search(get_wikiz_config(), query=query, top_k=top_k)


# ---------------------------------------------------------------------------
# Simulasi 1: Mekanisme Self-Attention & Sampling Token Next-Prediction
# ---------------------------------------------------------------------------

def tokenize_prompt(text: str) -> list[str]:
    """Pecah teks menjadi token sederhana untuk simulasi visual."""
    tokens = [tok.strip() for tok in text.split() if tok.strip()]
    return tokens[:12] if tokens else ["Data", "visualisasi", "memperjelas", "Transformer"]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def _token_embedding(token: str, pos: int, dim: int) -> np.ndarray:
    digest = hashlib.sha256(token.lower().encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim)
    # Tambahkan positional encoding sinusoidal ala Vaswani et al. (2017)
    positions = np.arange(dim)
    angles = pos / np.power(10000.0, (2 * (positions // 2)) / max(dim, 1))
    pe = np.where(positions % 2 == 0, np.sin(angles), np.cos(angles))
    combined = vec + 0.35 * pe
    norm = np.linalg.norm(combined)
    return combined / norm if norm > 0 else combined


def compute_self_attention(
    tokens: list[str],
    d_k: int = 64,
    causal_mask: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Hitung matriks Scaled vs Unscaled Dot-Product Attention."""
    n = len(tokens)
    x = np.stack([_token_embedding(tok, idx, d_k) for idx, tok in enumerate(tokens)], axis=0)
    rng = np.random.default_rng(seed)
    w_q = rng.standard_normal((d_k, d_k)) / math.sqrt(d_k)
    w_k = rng.standard_normal((d_k, d_k)) / math.sqrt(d_k)

    # Skala magnitudo Q dan K proporsional agar efek varians ~ d_k terlihat jelas saat unscaled
    q = (x @ w_q) * math.sqrt(max(d_k, 1)) * 0.65
    k = (x @ w_k) * math.sqrt(max(d_k, 1)) * 0.65

    raw_scores = q @ k.T
    scaled_scores = raw_scores / math.sqrt(max(d_k, 1))

    if causal_mask:
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        raw_masked = np.where(mask, -1e9, raw_scores)
        scaled_masked = np.where(mask, -1e9, scaled_scores)
    else:
        raw_masked = raw_scores
        scaled_masked = scaled_scores

    weights_unscaled = _softmax(raw_masked)
    weights_scaled = _softmax(scaled_masked)

    def _mean_entropy(mat: np.ndarray) -> float:
        safe = np.clip(mat, 1e-12, 1.0)
        ent = -np.sum(safe * np.log2(safe), axis=-1)
        return float(np.mean(ent))

    return {
        "tokens": tokens,
        "raw_scores": raw_scores,
        "scaled_scores": scaled_scores,
        "weights_unscaled": weights_unscaled,
        "weights_scaled": weights_scaled,
        "entropy_scaled": _mean_entropy(weights_scaled),
        "entropy_unscaled": _mean_entropy(weights_unscaled),
    }


def compute_sampling_distribution(
    temperature: float = 1.0,
    top_k: int = 5,
    top_p: float = 0.9,
) -> pd.DataFrame:
    """Hitung distribusi probabilitas token berikutnya dengan temperature, top-k, dan top-p."""
    candidates = [
        ("memahami", 4.3),
        ("menjelaskan", 3.8),
        ("memprediksi", 3.3),
        ("mengompresi", 2.7),
        ("menghasilkan", 2.2),
        ("menyusun", 1.7),
        ("mengukur", 1.1),
        ("lainnya", 0.5),
    ]
    tokens = [c[0] for c in candidates]
    logits = np.array([c[1] for c in candidates], dtype=float)
    temp = max(temperature, 0.05)
    scaled_logits = logits / temp
    probs_raw = _softmax(scaled_logits)

    order = np.argsort(-probs_raw)
    kept_mask = np.zeros(len(tokens), dtype=bool)

    # Terapkan top-k
    top_k_indices = order[: max(1, min(top_k, len(tokens)))]
    kept_mask[top_k_indices] = True

    # Terapkan top-p (nucleus) di antara kandidat yang lolos top-k
    sorted_probs = probs_raw[order]
    cum_probs = np.cumsum(sorted_probs)
    for rank_idx, orig_idx in enumerate(order):
        if not kept_mask[orig_idx]:
            continue
        if rank_idx > 0 and cum_probs[rank_idx - 1] >= top_p:
            kept_mask[orig_idx] = False

    filtered_probs = np.where(kept_mask, probs_raw, 0.0)
    total = float(np.sum(filtered_probs))
    final_probs = filtered_probs / total if total > 0 else probs_raw

    return pd.DataFrame(
        {
            "token": tokens,
            "logit": np.round(logits, 2),
            "prob_sebelum_filter": np.round(probs_raw * 100.0, 2),
            "prob_akhir_persen": np.round(final_probs * 100.0, 2),
            "status": ["Lolos Filter" if ok else "Dipangkas" for ok in kept_mask],
        }
    ).sort_values("prob_akhir_persen", ascending=False, ignore_index=True)


# ---------------------------------------------------------------------------
# Simulasi 2: Kuantisasi Sub-1-Bit (LittleBit & LittleBit-2)
# ---------------------------------------------------------------------------

def local_distortion(matrix: np.ndarray) -> np.ndarray:
    """Hitung koefisien distorsi lokal lambda(u) = 1 - (1/r) * (||u||_1 / ||u||_2)^2."""
    r = matrix.shape[1]
    l1 = np.sum(np.abs(matrix), axis=1)
    l2 = np.linalg.norm(matrix, axis=1)
    safe_l2 = np.where(l2 > 1e-12, l2, 1.0)
    ratio = l1 / safe_l2
    lam = 1.0 - (ratio**2) / max(r, 1)
    return np.clip(lam, 0.0, 1.0)


def simulate_latent_geometry(
    d_out: int = 128,
    d_in: int = 128,
    rank: int = 16,
    itq_iters: int = 35,
    seed: int = 7,
) -> dict[str, Any]:
    """Simulasikan distribusi faktor laten dan distorsi: SVD standar vs Rotasi Acak vs Joint-ITQ."""
    rng = np.random.default_rng(seed)
    # Buat vektor singular dengan koherensi tinggi (spiky) mirip lapisan LLM
    raw_u = rng.standard_normal((d_out, rank))
    raw_v = rng.standard_normal((d_in, rank))
    # Suntikkan outlier koheren pada sebagian dimensi dominan
    spike_mask_u = rng.random((d_out, rank)) < 0.08
    spike_mask_v = rng.random((d_in, rank)) < 0.08
    raw_u = np.where(spike_mask_u, raw_u * 7.5, raw_u * 0.25)
    raw_v = np.where(spike_mask_v, raw_v * 7.5, raw_v * 0.25)

    # 1. SVD standar
    u_svd = raw_u
    v_svd = raw_v

    # 2. Rotasi Ortogonal Acak (QR decomposition)
    q_rand, _ = np.linalg.qr(rng.standard_normal((rank, rank)))
    u_rot = u_svd @ q_rand
    v_rot = v_svd @ q_rand

    # 3. Joint-ITQ (Procrustes bergantian pada Z = [U; V])
    z = np.vstack([u_svd, v_svd])
    r_itq = q_rand.copy()
    for _ in range(max(1, itq_iters)):
        b_code = np.where((z @ r_itq) >= 0.0, 1.0, -1.0)
        phi, _, psi_t = np.linalg.svd(b_code.T @ z, full_matrices=False)
        r_itq = psi_t.T @ phi.T

    u_itq = u_svd @ r_itq
    v_itq = v_svd @ r_itq

    lam_svd = local_distortion(u_svd)
    lam_rot = local_distortion(u_rot)
    lam_itq = local_distortion(u_itq)

    return {
        "u_svd": u_svd.ravel(),
        "u_rot": u_rot.ravel(),
        "u_itq": u_itq.ravel(),
        "lambda_svd": lam_svd,
        "lambda_rot": lam_rot,
        "lambda_itq": lam_itq,
        "mean_lambda_svd": float(np.mean(lam_svd)),
        "mean_lambda_rot": float(np.mean(lam_rot)),
        "mean_lambda_itq": float(np.mean(lam_itq)),
        "max_lambda_svd": float(np.max(lam_svd)),
        "max_lambda_itq": float(np.max(lam_itq)),
        "gaussian_limit": round(1.0 - 2.0 / math.pi, 4),
    }


def compute_spectral_breakeven_df(
    rank_fp16: int = 8,
    expansion_factor: int = 16,
    lambda_svd: float = 0.68,
    lambda_rot: float = 0.36,
    lambda_itq: float = 0.30,
) -> pd.DataFrame:
    """Hitung galat aproksimasi relatif terhadap laju peluruhan spektral gamma."""
    gammas = np.round(np.linspace(0.12, 0.75, 28), 3)
    k = np.arange(1, 513, dtype=float)
    r_bin = min(rank_fp16 * expansion_factor, 256)

    rows: list[dict[str, float | str]] = []
    for gamma in gammas:
        sig_sq = np.power(k, -2.0 * gamma)
        total_energy = float(np.sum(sig_sq))
        trunc_fp = float(np.sum(sig_sq[rank_fp16:])) / total_energy
        trunc_bin = float(np.sum(sig_sq[r_bin:])) / total_energy
        retained_bin = float(np.sum(sig_sq[:r_bin])) / total_energy

        rows.append({"gamma": float(gamma), "metode": "Tiny-Rank FP16", "galat_relatif": round(trunc_fp, 4)})
        rows.append(
            {
                "gamma": float(gamma),
                "metode": f"LittleBit SVD (lambda={lambda_svd:.2f})",
                "galat_relatif": round(trunc_bin + lambda_svd * retained_bin, 4),
            }
        )
        rows.append(
            {
                "gamma": float(gamma),
                "metode": f"Random Rotation (lambda={lambda_rot:.2f})",
                "galat_relatif": round(trunc_bin + lambda_rot * retained_bin, 4),
            }
        )
        rows.append(
            {
                "gamma": float(gamma),
                "metode": f"LittleBit-2 Joint-ITQ (lambda={lambda_itq:.2f})",
                "galat_relatif": round(trunc_bin + lambda_itq * retained_bin, 4),
            }
        )

    return pd.DataFrame(rows)


def estimate_memory_comparison(model_label: str, bpw: float) -> dict[str, float]:
    """Estimasi kebutuhan VRAM & rasio kompresi KV-cache berdasarkan tabel LittleBit/LittleBit-2."""
    specs = {
        "Llama-2 7B": {"fp16_body": 12.97, "fp16_head": 0.52, "d_model": 4096},
        "Llama-2 13B": {"fp16_body": 25.40, "fp16_head": 0.66, "d_model": 5120},
        "Llama-3 8B": {"fp16_body": 14.00, "fp16_head": 2.10, "d_model": 4096},
        "Llama-2 70B": {"fp16_body": 136.00, "fp16_head": 2.04, "d_model": 8192},
    }
    spec = specs[model_label]
    fp16_total = spec["fp16_body"] + spec["fp16_head"]
    quant_body = spec["fp16_body"] * (bpw / 16.0)
    quant_total = quant_body + spec["fp16_head"]
    compression_ratio = fp16_total / max(quant_total, 1e-6)

    # Estimasi rasio reduksi KV cache ~ d_model / r, di mana r proporsional dengan BPW
    est_rank = max(64, int(spec["d_model"] * (bpw / 2.1)))
    kv_reduction = spec["d_model"] / est_rank
    return {
        "fp16_total_gb": round(fp16_total, 2),
        "quant_body_gb": round(quant_body, 2),
        "quant_total_gb": round(quant_total, 2),
        "compression_ratio": round(compression_ratio, 2),
        "est_kv_rank": float(est_rank),
        "kv_reduction_x": round(kv_reduction, 1),
    }
