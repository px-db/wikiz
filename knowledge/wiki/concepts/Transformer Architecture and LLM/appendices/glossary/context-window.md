---
id: okf:concept:glosarium-transformer-context-window
title: Context Window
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
  - target: okf:concept:glosarium-transformer-rotary-position-embedding-rope
    type: relates_to
    note: Ekstensi posisi seperti RoPE memengaruhi panjang context window yang dapat ditangani model.
---

# Context Window

## Definisi

**Context Window** (*context length*) adalah jumlah maksimum [[token|token]] (gabungan *input prompt* dan *output* yang dihasilkan) yang dapat diproses oleh model Transformer dalam satu kali pemanggilan (*forward pass*).

## Peran dalam Transformer

Karena kompleksitas komputasi dan memori [[self-attention|self-attention]] standar tumbuh secara kuadratik $O(N^2)$ terhadap panjang urutan $N$, ukuran *context window* dibatasi oleh kapasitas memori GPU, efisiensi [[kv-cache|KV Cache]], serta jangkauan [[positional-encoding|positional encoding]] seperti [[rotary-position-embedding-rope|RoPE]].

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[token|Token]]
- [[kv-cache|KV Cache]]
