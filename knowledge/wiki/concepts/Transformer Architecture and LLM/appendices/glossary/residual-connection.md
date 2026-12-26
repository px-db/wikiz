---
id: okf:concept:glosarium-transformer-residual-connection
title: Residual Connection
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
  - path: raw/papers/arXiv-1512.03385v1/resnet.tex
    title: Deep Residual Learning for Image Recognition (He et al., 2015)
    credibility: high
relations:
  - target: okf:concept:glosarium-transformer
    type: part_of
    note: Istilah ini merupakan bagian dari Glosarium Transformer dan LLM.
  - target: okf:concept:glosarium-transformer-pre-norm-vs-post-norm
    type: relates_to
    note: Penempatan normalisasi relatif terhadap residual connection menentukan skema Pre-Norm atau Post-Norm.
---

# Residual Connection

## Definisi

**Residual Connection** (*skip connection*) adalah jalur pintas yang menjumlahkan langsung masukan suatu sub-lapisan ($x$) ke keluarannya ($F(x)$), sehingga keluaran sub-lapisan berbentuk $x + F(x)$.

## Peran dalam Transformer

Dalam arsitektur Transformer, *residual connection* membungkus setiap blok [[multi-head-attention-mha|Multi-Head Attention]] dan [[feed-forward-network-ffn|Feed-Forward Network]]. Jalur penjumlahan langsung (*residual stream*) ini mencegah masalah *vanishing gradient* dan memungkinkan penumpukan puluhan hingga ratusan lapisan Transformer secara stabil.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[pre-norm-vs-post-norm|Pre-Norm dan Post-Norm]]
- [[d-model|Model Dimension (d_model)]]
