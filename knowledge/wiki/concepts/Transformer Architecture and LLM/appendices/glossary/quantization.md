---
id: okf:concept:glosarium-transformer-quantization
title: Quantization (Kuantisasi)
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - glosarium
  - quantization
created_at: "2026-12-26T00:00:00Z"
updated_at: "2026-12-26T00:00:00Z"
sources:
  - path: raw/papers/arXiv-2506.13771v5/main.tex
    title: LittleBit - Ultra-Low-Bit Quantization via Latent Factorization
    credibility: high
relations:
  - target: okf:concept:glosarium-transformer
    type: part_of
    note: Istilah ini merupakan bagian dari Glosarium Transformer dan LLM.
  - target: okf:concept:kuantisasi-sub-1-bit
    type: relates_to
    note: Kuantisasi sub-1-bit merupakan bentuk kompresi bobot ekstrem pada LLM.
---

# Quantization (Kuantisasi)

## Definisi

**Quantization (Kuantisasi)** adalah teknik kompresi model dengan menurunkan presisi numerik bobot (*weights*) dan/atau aktivasi dari format *floating-point* presisi tinggi (seperti FP32, FP16, atau BF16) ke representasi bit yang lebih rendah (seperti INT8, INT4, NF4, hingga sub-1-bit).

## Peran dalam Transformer

Kuantisasi mengurangi jejak memori VRAM secara drastis serta mempercepat inferensi yang dibatasi oleh *memory bandwidth* (seperti [[autoregressive-decoding|autoregressive decoding]]). Pendekatan populer meliputi *Post-Training Quantization* (PTQ) seperti GPTQ dan AWQ, *Quantization-Aware Training* (QAT), serta [[kuantisasi-sub-1-bit|kuantisasi sub-1-bit]].

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[perplexity|Perplexity]]
- [[lora-low-rank-adaptation|LoRA (Low-Rank Adaptation)]]
