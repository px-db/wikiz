"""Pengujian logika simulasi dan UI multipage Streamlit (AppTest) di folder st/."""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
ST_DIR = REPO_ROOT / "st"
if str(ST_DIR) not in sys.path:
    sys.path.insert(0, str(ST_DIR))

from sim_utils import (  # noqa: E402
    compute_sampling_distribution,
    compute_self_attention,
    compute_spectral_breakeven_df,
    estimate_memory_comparison,
    simulate_latent_geometry,
)


def test_self_attention_scaling_reduces_saturation() -> None:
    tokens = ["Model", "Transformer", "memproses", "urutan", "token"]
    res = compute_self_attention(tokens=tokens, d_k=256, causal_mask=True)
    assert res["weights_scaled"].shape == (5, 5)
    assert res["weights_unscaled"].shape == (5, 5)
    assert res["entropy_scaled"] >= res["entropy_unscaled"]


def test_sampling_distribution_sums_to_100_percent() -> None:
    df = compute_sampling_distribution(temperature=0.8, top_k=4, top_p=0.9)
    assert abs(float(df["prob_akhir_persen"].sum()) - 100.0) < 0.2
    assert int((df["status"] == "Lolos Filter").sum()) <= 4


def test_latent_geometry_joint_itq_reduces_distortion() -> None:
    geo = simulate_latent_geometry(d_out=64, d_in=64, rank=16, itq_iters=25, seed=7)
    assert geo["mean_lambda_rot"] < geo["mean_lambda_svd"]
    assert geo["mean_lambda_itq"] <= geo["mean_lambda_rot"]


def test_spectral_breakeven_and_memory_estimator() -> None:
    df_spec = compute_spectral_breakeven_df(rank_fp16=8, expansion_factor=16)
    assert not df_spec.empty
    assert set(df_spec.columns) == {"gamma", "metode", "galat_relatif"}

    est = estimate_memory_comparison("Llama-2 13B", 0.1)
    assert est["quant_total_gb"] < 1.5
    assert est["compression_ratio"] > 15.0


def test_streamlit_multipage_apptest() -> None:
    entrypoint = str(ST_DIR / "streamlit_app.py")
    at = AppTest.from_file(entrypoint, default_timeout=15).run()
    assert not at.exception

    # Halaman 1: Eksplorasi Wiki & OKF — uji pindah mode ke pembaca halaman dan audit lint
    at.segmented_control(key="wiki_explorer_mode").set_value("Pembaca halaman wiki").run()
    assert not at.exception
    at.segmented_control(key="wiki_explorer_mode").set_value("Audit lint & log").run()
    assert not at.exception

    # Halaman 2: Simulasi Self-Attention
    at.switch_page("app_pages/attention_sim.py").run()
    assert not at.exception
    at.segmented_control(key="attention_sim_section").set_value(
        "Eksperimen Sampling Token (Temperature, Top-k, Top-p)"
    ).run()
    assert not at.exception

    # Halaman 3: Simulasi Kuantisasi Sub-1-Bit
    at.switch_page("app_pages/quantization_sim.py").run()
    assert not at.exception
    at.segmented_control(key="quant_sim_mode").set_value("Spectral Break-Even Condition").run()
    assert not at.exception
    at.segmented_control(key="quant_sim_mode").set_value("Kalkulator VRAM & KV-cache").run()
    assert not at.exception
