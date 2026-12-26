---
id: okf:concept:glosarium-transformer-autoregressive-decoding
title: Autoregressive Decoding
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
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
relations:
  - target: okf:concept:glosarium-transformer
    type: part_of
    note: Istilah ini merupakan bagian dari Glosarium Transformer dan LLM.
  - target: okf:concept:glosarium-transformer-kv-cache
    type: relates_to
    note: KV Cache mempercepat proses autoregressive decoding secara signifikan.
---

# Autoregressive Decoding

## Definisi

**Autoregressive Decoding** adalah mekanisme pembangkitan teks di mana model memprediksi [[token|token]] satu per satu secara berurutan. Setiap token baru yang dihasilkan dimasukkan kembali sebagai bagian dari masukan (*context*) untuk memprediksi token berikutnya hingga mencapai token berhenti (`<eos>`) atau batas panjang maksimum.

## Peran dalam Transformer

Arsitektur *decoder-only* LLM (seperti GPT dan LLaMA) menggunakan *autoregressive decoding* saat inferensi:

1. Tahap *prefill*: seluruh *prompt* awal diproses paralel.
2. Tahap *decode*: token baru dibangkitkan satu per langkah menggunakan metode seperti *greedy decoding*, [[beam-search|beam search]], atau [[top-k-dan-top-p-sampling|top-k/top-p sampling]], dibantu oleh [[kv-cache|KV Cache]] agar perhitungan sebelumnya tidak diulang.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[kv-cache|KV Cache]]
- [[causal-attention|Causal Attention]]
