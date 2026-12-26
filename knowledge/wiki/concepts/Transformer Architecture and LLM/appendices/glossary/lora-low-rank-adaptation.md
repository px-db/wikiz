---
id: okf:concept:glosarium-transformer-lora-low-rank-adaptation
title: LoRA (Low-Rank Adaptation)
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - glosarium
  - fine-tuning
created_at: "2026-12-26T00:00:00Z"
updated_at: "2026-12-26T00:00:00Z"
sources:
  - path: raw/papers/arXiv-2106.09685v2/paper.tex
    title: LoRA - Low-Rank Adaptation of Large Language Models (Hu et al., 2021)
    credibility: high
relations:
  - target: okf:concept:glosarium-transformer
    type: part_of
    note: Istilah ini merupakan bagian dari Glosarium Transformer dan LLM.
---

# LoRA (Low-Rank Adaptation)

## Definisi

**LoRA (Low-Rank Adaptation)** adalah metode *parameter-efficient fine-tuning* (PEFT) yang membekukan bobot asli model terlatih ($W_0$) dan menyisipkan sepasang matriks berperingkat rendah (*low-rank*) $B \cdot A$ dengan peringkat $r \ll \min(d, k)$ untuk mempelajari pembaruan bobot $\Delta W = BA$.

## Peran dalam Transformer

Alih-alih melatih miliaran parameter penuh, LoRA hanya melatih matriks $A$ dan $B$ (umumnya pada proyeksi $Q, K, V, O$ di lapisan atensi maupun FFN), sehingga kebutuhan memori GPU turun drastis. Setelah pelatihan selesai, matriks $BA$ dapat digabungkan kembali ke $W_0$ tanpa menambah latensi saat inferensi.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[quantization|Quantization (Kuantisasi)]]
