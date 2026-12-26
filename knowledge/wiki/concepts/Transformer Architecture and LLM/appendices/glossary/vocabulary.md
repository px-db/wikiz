---
id: okf:concept:glosarium-transformer-vocabulary
title: Vocabulary (Kosakata Model)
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
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
relations:
  - target: okf:concept:glosarium-transformer
    type: part_of
    note: Istilah ini merupakan bagian dari Glosarium Transformer dan LLM.
  - target: okf:concept:glosarium-transformer-token
    type: relates_to
    note: Kosakata berisi daftar seluruh token unik yang dikenali model.
---

# Vocabulary (Kosakata Model)

## Definisi

**Vocabulary** (kosakata model, disimbolkan $V$ dengan ukuran $|V|$) adalah daftar lengkap seluruh [[token|token]] unik—termasuk kata, *subword*, karakter, serta token kontrol khusus—yang dikenali oleh *tokenizer* dan model Transformer.

## Peran dalam Transformer

Ukuran kosakata $|V|$ menentukan jumlah baris pada matriks [[embedding|embedding]] masukan serta dimensi keluaran [[logits|logits]] pada *LM head*. LLM modern umumnya memiliki $|V|$ antara $32.000$ (misalnya LLaMA-2) hingga $128.000$–$256.000$ (misalnya LLaMA-3 dan Gemma) agar lebih efisien mengodekan teks multibahasa dan kode program.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[token|Token]]
- [[tokenization|Tokenization (Tokenisasi)]]
- [[embedding|Embedding]]
