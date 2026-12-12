---
id: okf:concept:mekanisme-self-attention
title: Mekanisme Self-Attention
type: concept
status: verified
confidence: 0.96
tags:
  - self-attention
  - multi-head-attention
  - transformer
  - qkv
created_at: "2026-12-04T14:48:00Z"
updated_at: "2026-12-12T11:14:00Z"
sources:
  - path: raw/papers/arXiv-1706.03762v7/model_architecture.tex
    title: Attention Is All You Need — Model Architecture
    credibility: high
  - path: raw/papers/arXiv-1706.03762v7/why_self_attention.tex
    title: Attention Is All You Need — Why Self-Attention
    credibility: high
  - path: raw/papers/arXiv-2408.04619v2/main.tex
    title: Transformer Explainer (Cho et al., CHI '26)
    credibility: high
relations:
  - target: okf:concept:arsitektur-transformer
    type: part_of
    note: Komponen komputasi inti di dalam setiap blok encoder dan decoder Transformer
  - target: okf:system:transformer-explainer
    type: relates_to
    note: Proyeksi Query, Key, Value dan pola atensi antar-token divisualisasikan secara interaktif di Transformer Explainer
---

## Ringkasan

**Mekanisme Self-Attention** memetakan himpunan vektor *query* ($Q$), *key* ($K$), dan *value* ($V$) yang berasal dari urutan yang sama untuk menghitung representasi kontekstual setiap token sebagai jumlah berbobot dari nilai-nilai terkait.

## Scaled Dot-Product Attention

Fungsi atensi inti pada [[arsitektur-transformer|Arsitektur Transformer]] dihitung melalui perkalian matriks:

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

Faktor penskalaan $\frac{1}{\sqrt{d_k}}$ sangat krusial ketika dimensi kunci $d_k$ besar: tanpa penskalaan, hasil perkalian titik (*dot product*) memiliki varians sebesar $d_k$, yang mendorong fungsi `softmax` ke area bergradien sangat kecil sehingga menghambat proses pelatihan.

## Multi-Head Attention

Alih-alih menghitung satu atensi berdimensi penuh, Transformer memproyeksikan $Q$, $K$, dan $V$ sebanyak $h$ kali secara paralel ($h = 8$, dengan $d_k = d_v = d_{\text{model}} / h = 64$ pada konfigurasi *base*):

$$\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}(\mathrm{head}_1, \dots, \mathrm{head}_h)W^O$$

Pendekatan ini memungkinkan setiap *head* menangkap subruang representasi sintaksis maupun semantik yang berbeda secara bersamaan tanpa menaikkan total biaya komputasi secara signifikan.

## Peran dalam Model Generatif (Decoder-Only)

Pada LLM generatif *decoder-only* seperti GPT-2 yang dijelaskan dalam [[transformer-explainer|Transformer Explainer]], *causal masking* menetapkan nilai logit koneksi ke token masa depan menjadi $-\infty$ sebelum `softmax`. Dengan demikian, *query* token saat ini hanya mencocokkan kemiripan dengan *key* token sebelumnya untuk mengambil informasi *value* yang relevan secara otoregresif.

## Halaman Terkait

- [[arsitektur-transformer|Arsitektur Transformer]]
- [[transformer-explainer|Transformer Explainer]]
- [[evolusi-transformer-ke-kuantisasi-sub-1-bit|Sintesis: Dari Arsitektur Transformer hingga Kuantisasi Sub-1-Bit]]
