---
id: okf:concept:glosarium-transformer-attention-head
title: Attention Head
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - glosarium
  - attention-mechanism
created_at: "2026-12-26T00:00:00Z"
updated_at: "2026-12-26T00:00:00Z"
sources:
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
relations:
  - target: okf:concept:glosarium-transformer
    type: part_of
    note: Istilah ini merupakan bagian dari Glosarium Transformer dan LLM.
  - target: okf:concept:glosarium-transformer-multi-head-attention-mha
    type: part_of
    note: Multi-Head Attention terdiri atas beberapa attention head yang berjalan paralel.
---

# Attention Head

## Definisi

**Attention Head** adalah satu unit komputasi atensi independen di dalam mekanisme [[multi-head-attention-mha|Multi-Head Attention (MHA)]]. Setiap *head* memiliki matriks proyeksi linear tersendiri untuk membentuk [[query-key-value-qkv|Query, Key, dan Value]] berdimensi lebih kecil ([[head-dimension|head dimension]], $d_k$).

## Peran dalam Transformer

Dengan menjalankan beberapa *attention head* secara paralel, model dapat memperhatikan informasi dari berbagai sub-ruang representasi sekaligus—misalnya satu *head* menangkap hubungan sintaksis (subjek-predikat), sementara *head* lain menangkap rujukan kata ganti atau jarak posisi token. Hasil seluruh *head* kemudian digabungkan (*concatenate*) dan diproyeksikan kembali ke dimensi [[d-model|$d_{\text{model}}$]].

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[multi-head-attention-mha|Multi-Head Attention (MHA)]]
- [[head-dimension|Head Dimension]]
