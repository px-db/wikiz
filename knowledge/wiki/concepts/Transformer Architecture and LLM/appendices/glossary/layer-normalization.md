---
id: okf:concept:glosarium-transformer-layer-normalization
title: Layer Normalization (LayerNorm)
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - glosarium
  - normalization
created_at: "2026-12-26T00:00:00Z"
updated_at: "2026-12-26T00:00:00Z"
sources:
  - path: raw/papers/arXiv-1607.06450v1/main.tex
    title: Layer Normalization (Ba et al., 2016)
    credibility: high
relations:
  - target: okf:concept:glosarium-transformer
    type: part_of
    note: Istilah ini merupakan bagian dari Glosarium Transformer dan LLM.
  - target: okf:concept:glosarium-transformer-rms-norm
    type: relates_to
    note: RMSNorm merupakan varian penyederhanaan dari LayerNorm.
---

# Layer Normalization (LayerNorm)

## Definisi

**Layer Normalization (LayerNorm)** adalah teknik normalisasi yang menghitung rata-rata ($\mu$) dan varians ($\sigma^2$) di sepanjang dimensi fitur ($d_{\text{model}}$) untuk **setiap token secara independen**, lalu menskalakan hasilnya dengan parameter terlatih $\gamma$ dan $\beta$.

## Peran dalam Transformer

Berbeda dengan *BatchNorm* yang bergantung pada ukuran *batch*, LayerNorm bekerja konsisten untuk panjang urutan maupun ukuran *batch* berapa pun. Ia menstabilkan distribusi aktivasi dan aliran gradien pada jaringan Transformer yang dalam, baik dalam skema [[pre-norm-vs-post-norm|Post-Norm maupun Pre-Norm]]. Pada banyak LLM modern, LayerNorm digantikan oleh [[rms-norm|RMSNorm]] yang lebih cepat.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[rms-norm|RMSNorm]]
- [[pre-norm-vs-post-norm|Pre-Norm dan Post-Norm]]
