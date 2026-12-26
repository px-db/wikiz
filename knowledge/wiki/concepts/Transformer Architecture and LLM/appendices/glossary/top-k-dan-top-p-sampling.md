---
id: okf:concept:glosarium-transformer-top-k-dan-top-p-sampling
title: Top-k dan Top-p Sampling
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - glosarium
  - inference
created_at: "2026-12-26T00:00:00Z"
updated_at: "2026-12-26T00:00:00Z"
sources:
  - path: raw/papers/arXiv-1904.09751v2/main.tex
    title: The Curious Case of Neural Text Degeneration (Holtzman et al., 2019)
    credibility: high
relations:
  - target: okf:concept:glosarium-transformer
    type: part_of
    note: Istilah ini merupakan bagian dari Glosarium Transformer dan LLM.
  - target: okf:concept:glosarium-transformer-autoregressive-decoding
    type: relates_to
    note: Strategi sampling stokastik yang digunakan pada autoregressive decoding.
---

# Top-k dan Top-p Sampling

## Definisi

**Top-$k$ Sampling** dan **Top-$p$ (*Nucleus*) Sampling** adalah strategi penyaringan distribusi probabilitas [[token|token]] saat [[autoregressive-decoding|autoregressive decoding]] untuk memangkas "ekor panjang" token berprobabilitas sangat rendah sebelum melakukan pemilihan acak:

- **Top-$k$ Sampling**: hanya mempertahankan $k$ token dengan probabilitas tertinggi (misalnya $k = 40$).
- **Top-$p$ (*Nucleus*) Sampling**: mempertahankan himpunan terkecil token berprobabilitas tertinggi yang jumlah probabilitas kumulatifnya mencapai ambang $p$ (misalnya $p = 0{,}9$).

## Peran dalam Transformer

Berbeda dengan *Top-k* yang jumlah kandidatnya tetap, *Top-p* bersifat adaptif terhadap bentuk distribusi: saat model sangat yakin, hanya sedikit token yang dipertimbangkan; saat banyak pilihan setara, kandidat yang dipertahankan lebih luas. Keduanya sering dikombinasikan dengan [[temperature|temperature]].

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[autoregressive-decoding|Autoregressive Decoding]]
- [[temperature|Temperature]]
