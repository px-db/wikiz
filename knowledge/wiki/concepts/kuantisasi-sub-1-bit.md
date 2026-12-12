---
id: okf:concept:kuantisasi-sub-1-bit
title: Kuantisasi Sub-1-Bit untuk LLM
type: concept
status: verified
confidence: 0.95
tags:
  - kuantisasi
  - sub-1-bit
  - kompresi-llm
  - low-rank
created_at: "2026-12-04T14:48:00Z"
updated_at: "2026-12-12T11:14:00Z"
sources:
  - path: raw/papers/arXiv-2506.13771v5/main.tex
    title: "LittleBit: Ultra Low-Bit Quantization via Latent Factorization"
    credibility: high
  - path: raw/papers/arXiv-2603.00042v2/main.tex
    title: "LittleBit-2: Maximizing the Spectral Energy Gain in Sub-1-Bit LLMs via Latent Geometry Alignment"
    credibility: high
relations:
  - target: okf:concept:arsitektur-transformer
    type: relates_to
    note: Kuantisasi sub-1-bit menekan kebutuhan VRAM pada bobot blok linear Transformer
  - target: okf:system:littlebit
    type: relates_to
    note: LittleBit merealisasikan kompresi hingga 0,1 BPW lewat faktorisasi laten biner
  - target: okf:system:littlebit-2
    type: relates_to
    note: LittleBit-2 merumuskan syarat teoretis Spectral Break-Even Condition untuk sub-1-bit
---

## Ringkasan

**Kuantisasi Sub-1-Bit** adalah teknik kompresi ekstrem pada *Large Language Models* (LLM) untuk menekan rata-rata bit efektif per bobot (*bits per weight* / BPW) menjadi kurang dari $1{,}0$ bit (misalnya $0{,}55$ hingga $0{,}1$ BPW) agar model berukuran miliaran parameter dapat dijalankan pada perangkat tepi (*edge*) dengan VRAM terbatas.

## Latar Belakang: Tembok Memori (*Memory Wall*)

Model berbasis [[arsitektur-transformer|Transformer]] berukuran 70B parameter membutuhkan sekitar $138\text{--}140$ GB VRAM dalam presisi FP16. Meskipun kuantisasi 4-bit (*Post-Training Quantization* / PTQ seperti GPTQ dan AWQ) atau 1-bit QAT (seperti BitNet dan OneBit) memangkas ukuran secara drastis, model 1-bit berukuran 70B masih memerlukan $\sim 15$ GB memori—tetap terlalu berat untuk banyak perangkat konsumen.

## Mengapa Faktorisasi Berperingkat Rendah + Biner?

Kuantisasi konvensional per elemen memiliki batas bawah teoretis $1$ bit per parameter untuk bobot biner ($\pm 1$). Untuk menembus batas sub-1-bit tanpa bergantung pada masker indeks jarang yang membebani memori, pendekatan modern menggabungkan **dekomposisi berperingkat rendah** ($W \approx U V^\top$, dengan peringkat $r \ll \min(d_{\text{in}}, d_{\text{out}})$) dan **binarisasi faktor** ($U_b, V_b \in \{-1, +1\}$).

Dalam makalah [[littlebit-2|LittleBit-2]], keunggulan strategi *Low-Rank Binary* atas *Tiny-Rank FP16* dianalisis secara formal melalui **Spectral Break-Even Condition**:

$$\int_{r_A}^{r_B} \sigma(x)^2\,dx > \int_{0}^{r_B} \Lambda\,\sigma(x)^2\,dx$$

Karena spektrum nilai singular bobot LLM mengikuti peluruhan hukum pangkat $\sigma_k \approx C k^{-\gamma}$ yang bersifat *heavy-tailed* (pada Llama-2 7B, mayoritas lapisan linear memiliki $\gamma \in [0{,}19, 0{,}47]$ dengan median $0{,}27$), ekspansi peringkat sebesar $r_B \approx 16 r_A$ menghasilkan perolehan energi ekor (*tail energy gain*) yang lebih besar daripada galat kuantisasi biner, asalkan koefisien distorsi $\Lambda$ ditekan serendah mungkin.

## Halaman Terkait

- [[littlebit|LittleBit: Kuantisasi Ultra Rendah-Bit via Faktorisasi Laten]]
- [[littlebit-2|LittleBit-2: Penyelarasan Geometri Laten Sub-1-Bit]]
- [[arsitektur-transformer|Arsitektur Transformer]]
- [[evolusi-transformer-ke-kuantisasi-sub-1-bit|Sintesis: Dari Arsitektur Transformer hingga Kuantisasi Sub-1-Bit]]
