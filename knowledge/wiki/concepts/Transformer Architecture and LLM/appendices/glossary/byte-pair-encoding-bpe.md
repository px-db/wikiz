---
id: okf:concept:glosarium-transformer-byte-pair-encoding-bpe
title: Byte-Pair Encoding (BPE)
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - glosarium
  - tokenization
created_at: "2026-12-26T00:00:00Z"
updated_at: "2026-12-26T00:00:00Z"
sources:
  - path: raw/papers/arXiv-1508.07909v5/sennrich16bpe.tex
    title: Neural Machine Translation of Rare Words with Subword Units (Sennrich et al., 2016)
    credibility: high
relations:
  - target: okf:concept:glosarium-transformer
    type: part_of
    note: Istilah ini merupakan bagian dari Glosarium Transformer dan LLM.
  - target: okf:concept:glosarium-transformer-tokenization
    type: relates_to
    note: BPE adalah algoritma subword tokenization yang paling umum pada LLM.
---

# Byte-Pair Encoding (BPE)

## Definisi

**Byte-Pair Encoding (BPE)** adalah algoritma kompresi dan [[tokenization|tokenisasi]] berbasis *subword* yang membangun [[vocabulary|kosakata]] dengan cara menggabungkan pasangan karakter atau *byte* yang paling sering muncul secara iteratif hingga mencapai ukuran kosakata target.

## Peran dalam Transformer

BPE (termasuk varian *byte-level BPE* pada GPT-2, GPT-4, dan LLaMA) mengatasi masalah *out-of-vocabulary* (OOV) dengan memecah kata jarang menjadi potongan *subword* yang bermakna, sementara kata yang sering muncul tetap direpresentasikan sebagai satu [[token|token]] utuh.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[tokenization|Tokenization (Tokenisasi)]]
- [[vocabulary|Vocabulary (Kosakata Model)]]
