---
id: okf:concept:glosarium-transformer-mixture-of-experts-moe
title: Mixture of Experts (MoE)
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
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
relations:
  - target: okf:concept:glosarium-transformer
    type: part_of
    note: Istilah ini merupakan bagian dari Glosarium Transformer dan LLM.
  - target: okf:concept:glosarium-transformer-feed-forward-network-ffn
    type: extends
    note: MoE menggantikan satu FFN padat dengan beberapa FFN pakar yang diaktifkan secara jarang.
---

# Mixture of Experts (MoE)

## Definisi

**Mixture of Experts (MoE)** adalah arsitektur jarang (*sparse architecture*) yang menggantikan satu lapisan [[feed-forward-network-ffn|Feed-Forward Network (FFN)]] padat dengan sekumpulan sub-jaringan "pakar" (*experts*) beserta sebuah jaringan *router* (*gating network*) yang hanya mengaktifkan sebagian kecil pakar (misalnya Top-2) untuk setiap [[token|token]].

## Peran dalam Transformer

Dengan aktivasi bersyarat (*conditional computation*), MoE memungkinkan model memiliki total parameter yang sangat besar (kapasitas pengetahuan tinggi), tetapi biaya komputasi (FLOPs) per token saat pelatihan dan inferensi tetap sebanding dengan model padat yang jauh lebih kecil. Contoh populer meliputi Mixtral dan DeepSeek-MoE.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[feed-forward-network-ffn|Feed-Forward Network (FFN)]]
