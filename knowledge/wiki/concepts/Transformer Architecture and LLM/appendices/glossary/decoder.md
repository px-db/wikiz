---
id: okf:concept:glosarium-transformer-decoder
title: Decoder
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
  - target: okf:concept:glosarium-transformer-causal-attention
    type: relates_to
    note: Decoder menggunakan causal attention agar pembangkitan bersifat autoregressive.
---

# Decoder

## Definisi

**Decoder** adalah komponen Transformer yang bertugas membangkitkan urutan keluaran token secara [[autoregressive-decoding|autoregressive]] (satu token per langkah) dengan memanfaatkan [[causal-attention|causal attention]].

## Peran dalam Transformer

- **Pada arsitektur Encoder-Decoder** (seperti Transformer asli dan T5): setiap lapisan *decoder* memiliki tiga sub-lapisan: *masked self-attention*, [[cross-attention|cross-attention]] ke keluaran [[encoder|encoder]], dan [[feed-forward-network-ffn|FFN]].
- **Pada arsitektur Decoder-Only** (seperti GPT, LLaMA, Claude): tidak terdapat blok *encoder* maupun *cross-attention*; model hanya menumpuk blok *causal self-attention* dan *FFN* untuk memprediksi token berikutnya.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[encoder|Encoder]]
- [[causal-attention|Causal Attention]]
- [[cross-attention|Cross-Attention]]
