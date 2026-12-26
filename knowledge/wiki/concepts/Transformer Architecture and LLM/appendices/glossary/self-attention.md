---
id: okf:concept:glosarium-transformer-self-attention
title: Self-Attention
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
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
relations:
  - target: okf:concept:glosarium-transformer
    type: part_of
    note: Istilah ini merupakan bagian dari Glosarium Transformer dan LLM.
  - target: okf:concept:mekanisme-self-attention
    type: relates_to
    note: Merujuk pada halaman pembahasan lengkap Mekanisme Self-Attention.
---

# Self-Attention

## Definisi

**Self-Attention** (*intra-attention*) adalah mekanisme atensi di mana vektor [[query-key-value-qkv|Query ($Q$), Key ($K$), dan Value ($V$)]] seluruhnya berasal dari **urutan masukan yang sama**. Mekanisme ini memungkinkan setiap token berinteraksi langsung dengan token lain dalam urutan yang sama untuk membangun representasi kontekstual.

## Peran dalam Transformer

Berbeda dengan RNN yang memproses kata secara sekuensial, *self-attention* menghubungkan dua posisi sembarang dalam jarak konstan $O(1)$ langkah operasi dan sepenuhnya dapat diparalelkan saat pelatihan. Dalam bentuk ter-masking, ia menjadi [[causal-attention|causal attention]] pada blok *decoder*.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[mekanisme-self-attention|Mekanisme Self-Attention]]
- [[causal-attention|Causal Attention]]
- [[cross-attention|Cross-Attention]]
