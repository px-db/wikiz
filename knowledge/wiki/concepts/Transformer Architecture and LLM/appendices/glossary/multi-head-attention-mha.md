---
id: okf:concept:glosarium-transformer-multi-head-attention-mha
title: Multi-Head Attention (MHA)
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
  - target: okf:concept:glosarium-transformer-attention-head
    type: relates_to
    note: MHA menggabungkan keluaran beberapa attention head yang berjalan paralel.
---

# Multi-Head Attention (MHA)

## Definisi

**Multi-Head Attention (MHA)** adalah mekanisme yang menjalankan beberapa [[scaled-dot-product-attention|Scaled Dot-Product Attention]] secara paralel pada beberapa [[attention-head|attention head]] dengan proyeksi [[query-key-value-qkv|Q, K, V]] terpisah, lalu menggabungkan (*concatenate*) dan memproyeksikan hasilnya kembali ke dimensi [[d-model|$d_{\text{model}}$]].

## Peran dalam Transformer

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W^O$$

Pendekatan ini membuat model mampu menangkap beragam jenis ketergantungan (lokal, jarak jauh, sintaksis, dan semantik) secara simultan. Untuk efisiensi memori [[kv-cache|KV Cache]], varian seperti [[multi-query-attention-mqa|MQA]] dan [[grouped-query-attention-gqa|GQA]] sering digunakan pada LLM modern.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[attention-head|Attention Head]]
- [[grouped-query-attention-gqa|Grouped-Query Attention (GQA)]]
- [[multi-query-attention-mqa|Multi-Query Attention (MQA)]]
