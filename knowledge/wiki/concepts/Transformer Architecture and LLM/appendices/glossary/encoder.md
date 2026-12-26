---
id: okf:concept:glosarium-transformer-encoder
title: Encoder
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
  - target: okf:concept:glosarium-transformer-self-attention
    type: relates_to
    note: Encoder menggunakan bidirectional self-attention.
---

# Encoder

## Definisi

**Encoder** adalah komponen Transformer yang memproses seluruh urutan masukan secara serentak menggunakan [[self-attention|self-attention]] dua arah (*bidirectional*), sehingga setiap token dapat memperhatikan konteks dari sisi kiri maupun sisi kanan sekaligus.

## Peran dalam Transformer

- Setiap blok *encoder* terdiri atas sub-lapisan *bidirectional* [[multi-head-attention-mha|Multi-Head Attention]] dan [[feed-forward-network-ffn|Feed-Forward Network]], masing-masing dilengkapi [[residual-connection|residual connection]] dan normalisasi.
- Digunakan pada model *encoder-only* seperti BERT (untuk klasifikasi, *embedding* kalimat, dan NER) maupun sebagai pembaca masukan pada model *encoder-decoder* seperti T5 dan Transformer asli.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[decoder|Decoder]]
- [[self-attention|Self-Attention]]
