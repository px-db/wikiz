---
id: okf:system:littlebit
title: LittleBit (Kuantisasi Ultra Rendah-Bit via Faktorisasi Laten)
type: system
status: verified
confidence: 0.96
tags:
  - littlebit
  - kuantisasi
  - sub-1-bit
  - qat
  - dual-svid
created_at: "2026-12-04T14:48:00Z"
updated_at: "2026-12-12T11:14:00Z"
sources:
  - path: raw/papers/arXiv-2506.13771v5/main.tex
    title: "LittleBit: Ultra Low-Bit Quantization via Latent Factorization (Lee et al., NeurIPS 2025)"
    credibility: high
  - path: raw/papers/arXiv-2603.00042v2/main.tex
    title: "LittleBit-2: Maximizing the Spectral Energy Gain in Sub-1-Bit LLMs via Latent Geometry Alignment"
    credibility: high
relations:
  - target: okf:concept:kuantisasi-sub-1-bit
    type: implements
    note: Mengimplementasikan kompresi sub-1-bit hingga 0,1 BPW berbasis faktorisasi matriks laten
  - target: okf:system:littlebit-2
    type: relates_to
    note: LittleBit-2 menyempurnakan fase inisialisasi LittleBit melalui Joint-ITQ untuk mengatasi misalignment geometri
---

## Ringkasan

**LittleBit** (Lee dkk., NeurIPS 2025) adalah kerangka kerja [[kuantisasi-sub-1-bit|kuantisasi sub-1-bit]] untuk LLM yang mampu mengompresi bobot hingga **$0{,}1$ bit per bobot (BPW)** melalui faktorisasi matriks laten berperingkat rendah yang dibinerisasi dan dikompensasi dengan skala FP16 multi-dimensi.

## Arsitektur dan Inovasi Inti

1. **Faktorisasi Tri-Skala (*Scale–Binary–Scale–Binary–Scale*)**:
   Matriks bobot $\mathbf{W}$ direkonstruksi secara implisit dari faktor biner $\mathbf{U}_{\text{sign}}, \mathbf{V}_{\text{sign}} \in \{-1, +1\}$ serta tiga vektor skala FP16 yang dapat dipelajari (baris $\mathbf{h}$, kolom $\mathbf{g}$, dan dimensi laten $\boldsymbol{\ell} \in \mathbb{R}^r$):
   $$\widehat{\mathbf{W}}_{\text{pri}} = \mathrm{diag}(\mathbf{h})\,\mathbf{U}_{\text{sign}}\,\mathrm{diag}(\boldsymbol{\ell})\,\mathbf{V}_{\text{sign}}^\top\,\mathrm{diag}(\mathbf{g})$$
   Komputasi *forward pass* menggantikan GEMM presisi penuh menjadi perkalian matriks biner kecil plus penskalaan per elemen.
2. **Inisialisasi Dual-SVID**:
   Mengambil faktor SVD terpotong ($\mathbf{U}', \mathbf{V}'$), menetapkan tanda awal lewat $\mathrm{sign}(\cdot)$, lalu mengekstrak skala $\mathbf{h}_0, \mathbf{g}_0, \boldsymbol{\ell}_0$ melalui dekomposisi SVD peringkat-1 terhadap nilai magnitudo $|\mathbf{U}'|$ dan $|\mathbf{V}'|$.
3. **Residual Compensation**:
   Menambahkan jalur paralel kedua ($\widehat{\mathbf{W}}_{\text{res}}$) dengan anggaran bit terbagi untuk memodelkan galat aproksimasi awal $\mathbf{W} - \widehat{\mathbf{W}}_{\text{pri}, 0}$, lalu melatih kedua jalur secara bersama-sama dengan *Quantization-Aware Training* (QAT) berbasis distilasi pengetahuan ($\mathcal{L}_{\text{QAT}} = \mathcal{L}_{\text{out}} + 10\,\mathcal{L}_{\text{inter}}$) serta gradien *SmoothSign* ($\tanh(100x)$).

## Hasil Utama & Efisiensi

- **Kualitas (WikiText-2 PPL & Zero-Shot)**: Pada $0{,}55$ BPW, LittleBit mencatat PPL $10{,}47$ pada Llama2-7B (jauh mengungguli STBLLM $30{,}67$) dan PPL $18{,}47$ pada Llama3-8B (STBLLM $241{,}95$). Pada $0{,}1$ BPW, Llama2-13B mencatat PPL $15{,}09$.
- **Pengurangan Memori**: Pada $0{,}1$ BPW, Llama2-13B menyusut dari $26{,}06$ GB menjadi **$0{,}84$ GB** ($31{,}02\times$), dan Llama2-70B menyusut dari $138{,}04$ GB menjadi **$1{,}98$ GB** ($69{,}72\times$).
- **Kompresi KV-Cache & Percepatan**: Karena proyeksi K/V beroperasi di dimensi laten $r$, ukuran KV-cache Llama2-7B turun hingga **$21{,}3\times$** pada $0{,}1$ BPW. Kernel CUDA 1-bit kustom mencapai *speedup* **$11{,}6\times$** pada lapisan MLP Llama2-70B ($0{,}1$ BPW) dan percepatan *decoding* *end-to-end* **$2{,}46\times$** pada Llama2-7B.

## Keterbatasan yang Ditemukan Berikutnya

Penelitian lanjutan [[littlebit-2|LittleBit-2]] mengidentifikasi bahwa vektor singular SVD standar memiliki distribusi *spiky* (koherensi tinggi), sehingga memicu galat inisialisasi yang membatasi kinerja 1-bit LittleBit dibandingkan OneBit—masalah yang diselesaikan oleh LittleBit-2 lewat *Latent Geometry Alignment*.

## Halaman Terkait

- [[kuantisasi-sub-1-bit|Kuantisasi Sub-1-Bit untuk LLM]]
- [[littlebit-2|LittleBit-2: Penyelarasan Geometri Laten Sub-1-Bit]]
- [[evolusi-transformer-ke-kuantisasi-sub-1-bit|Sintesis: Dari Arsitektur Transformer hingga Kuantisasi Sub-1-Bit]]
