---
id: okf:concept:glosarium-transformer-kv-cache
title: KV Cache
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
  - target: okf:concept:glosarium-transformer-autoregressive-decoding
    type: relates_to
    note: KV Cache menyimpan Key dan Value token sebelumnya agar tidak dihitung ulang saat decoding.
---

# KV Cache

## Definisi

**KV Cache** (*Key-Value Cache*) adalah teknik penyimpanan sementara di memori GPU untuk vektor *Key* ($K$) dan *Value* ($V$) dari seluruh token sebelumnya pada setiap lapisan atensi selama [[autoregressive-decoding|autoregressive decoding]].

## Peran dalam Transformer

Tanpa *KV Cache*, setiap kali model menghasilkan satu token baru, seluruh urutan dari awal harus dihitung ulang ($O(N^2)$ per token). Dengan *KV Cache*, model cukup menghitung $Q, K, V$ untuk token terbaru saja, lalu menggabungkan $K$ dan $V$ baru tersebut ke dalam *cache*. Ukuran memori *KV Cache* tumbuh seiring panjang [[context-window|context window]], jumlah lapisan, dan jumlah *KV head*, sehingga teknik seperti [[grouped-query-attention-gqa|GQA]] dan [[multi-query-attention-mqa|MQA]] dirancang untuk mengecilkannya.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[autoregressive-decoding|Autoregressive Decoding]]
- [[grouped-query-attention-gqa|Grouped-Query Attention (GQA)]]
- [[multi-query-attention-mqa|Multi-Query Attention (MQA)]]
