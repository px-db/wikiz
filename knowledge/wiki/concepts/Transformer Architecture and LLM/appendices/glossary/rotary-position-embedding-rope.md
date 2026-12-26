---
id: okf:concept:glosarium-transformer-rotary-position-embedding-rope
title: Rotary Position Embedding (RoPE)
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - glosarium
created_at: "2026-12-26T00:00:00Z"
updated_at: "2026-12-26T00:00:00Z"
sources:
  - path: raw/papers/arXiv-2104.09864v5/main.tex
    title: RoFormer - Enhanced Transformer with Rotary Position Embedding (Su et al., 2021)
    credibility: high
relations:
  - target: okf:concept:glosarium-transformer
    type: part_of
    note: Istilah ini merupakan bagian dari Glosarium Transformer dan LLM.
  - target: okf:concept:glosarium-transformer-positional-encoding
    type: implements
    note: RoPE mengodekan posisi relatif melalui rotasi vektor Query dan Key.
---

# Rotary Position Embedding (RoPE)

## Definisi

**Rotary Position Embedding (RoPE)** adalah metode [[positional-encoding|positional encoding]] yang menyisipkan informasi posisi dengan merotasi pasangan dimensi vektor *Query* ($q_m$) dan *Key* ($k_n$) di ruang kompleks/2D sebesar sudut yang proporsional terhadap indeks posisi ($m$ dan $n$).

## Peran dalam Transformer

Hasil kali titik antara vektor *Query* pada posisi $m$ dan vektor *Key* pada posisi $n$ setelah rotasi hanya bergantung pada **jarak relatif** $(m - n)$ serta isi kedua vektor. Sifat ini membuat RoPE lebih unggul dalam menangkap ketergantungan jarak jauh dan mudah diperpanjang ke [[context-window|context window]] yang lebih panjang (misalnya melalui *NTK-aware scaling* atau YaRN).

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[positional-encoding|Positional Encoding]]
- [[context-window|Context Window]]
