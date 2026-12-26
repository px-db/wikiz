---
id: okf:concept:glosarium-transformer-grouped-query-attention-gqa
title: Grouped-Query Attention (GQA)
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
  - path: raw/papers/arXiv-2305.13245v3/main.tex
    title: GQA - Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (Ainslie et al., 2023)
    credibility: high
relations:
  - target: okf:concept:glosarium-transformer
    type: part_of
    note: Istilah ini merupakan bagian dari Glosarium Transformer dan LLM.
  - target: okf:concept:glosarium-transformer-multi-head-attention-mha
    type: relates_to
    note: GQA adalah generalisasi antara MHA dan MQA.
  - target: okf:concept:glosarium-transformer-kv-cache
    type: relates_to
    note: GQA mengurangi ukuran KV Cache secara signifikan dibanding MHA.
---

# Grouped-Query Attention (GQA)

## Definisi

**Grouped-Query Attention (GQA)** adalah varian mekanisme atensi yang membagi sejumlah $H$ *Query head* ke dalam $G$ kelompok ($1 < G < H$), di mana setiap kelompok berbagi satu pasangan *Key* ($K$) dan *Value* ($V$) yang sama.

## Peran dalam Transformer

GQA menjembatani [[multi-head-attention-mha|Multi-Head Attention (MHA)]] ($G = H$) dan [[multi-query-attention-mqa|Multi-Query Attention (MQA)]] ($G = 1$). Dengan berbagi $K$ dan $V$ per kelompok, GQA menekan ukuran [[kv-cache|KV Cache]] serta *bandwidth* memori saat inferensi sambil mempertahankan kualitas representasi yang mendekati MHA. Teknik ini digunakan luas pada model seperti LLaMA-2 (70B), LLaMA-3, dan Mistral.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[multi-head-attention-mha|Multi-Head Attention (MHA)]]
- [[multi-query-attention-mqa|Multi-Query Attention (MQA)]]
- [[kv-cache|KV Cache]]
