---
id: okf:concept:glosarium-transformer-beam-search
title: Beam Search
type: concept
status: active
confidence: 0.94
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
  - target: okf:concept:glosarium-transformer-autoregressive-decoding
    type: relates_to
    note: Beam search adalah salah satu strategi pencarian pada autoregressive decoding.
---

# Beam Search

## Definisi

**Beam Search** adalah algoritma pencarian heuristik dalam [[autoregressive-decoding|autoregressive decoding]] yang mempertahankan sejumlah $B$ (*beam width*) kandidat urutan token terbaik pada setiap langkah berdasarkan probabilitas kumulatifnya, alih-alih hanya memilih satu token teratas (*greedy decoding*).

## Peran dalam Transformer

- Umum dipakai pada tugas terjemahan mesin dan peringkasan (seperti pada Transformer encoder-decoder asli dengan $B = 4$).
- Pada LLM percakapan modern, *beam search* jarang digunakan karena cenderung menghasilkan teks yang repetitif; metode stokastik seperti [[top-k-dan-top-p-sampling|Top-k dan Top-p Sampling]] lebih disukai.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[autoregressive-decoding|Autoregressive Decoding]]
- [[top-k-dan-top-p-sampling|Top-k dan Top-p Sampling]]
