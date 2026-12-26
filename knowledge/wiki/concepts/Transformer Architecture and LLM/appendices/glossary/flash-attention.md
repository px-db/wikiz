---
id: okf:concept:glosarium-transformer-flash-attention
title: FlashAttention
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - glosarium
  - optimization
created_at: "2026-12-26T00:00:00Z"
updated_at: "2026-12-26T00:00:00Z"
sources:
  - path: raw/papers/arXiv-2205.14135v2/flash.tex
    title: FlashAttention (Dao et al., 2022)
    credibility: high
relations:
  - target: okf:concept:glosarium-transformer
    type: part_of
    note: Istilah ini merupakan bagian dari Glosarium Transformer dan LLM.
  - target: okf:concept:glosarium-transformer-scaled-dot-product-attention
    type: implements
    note: FlashAttention mengimplementasikan exact scaled dot-product attention secara IO-aware.
---

# FlashAttention

## Definisi

**FlashAttention** adalah algoritma komputasi [[scaled-dot-product-attention|Scaled Dot-Product Attention]] yang *IO-aware* (sadar hierarki memori GPU). Algoritma ini menghitung hasil atensi yang **persis sama** secara matematis tanpa mematerialisasi matriks atensi berukuran $N \times N$ di memori utama GPU (HBM).

## Peran dalam Transformer

Dengan teknik *tiling* dan *online softmax* di SRAM GPU yang cepat, FlashAttention memangkas lalu-lintas baca/tulis HBM secara drastis, mempercepat pelatihan dan inferensi, serta menurunkan kebutuhan memori dari $O(N^2)$ menjadi $O(N)$ sehingga memungkinkan [[context-window|context window]] yang jauh lebih panjang.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[scaled-dot-product-attention|Scaled Dot-Product Attention]]
- [[context-window|Context Window]]
