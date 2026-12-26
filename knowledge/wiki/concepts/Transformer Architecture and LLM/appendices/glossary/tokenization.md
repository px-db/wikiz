---
id: okf:concept:glosarium-transformer-tokenization
title: Tokenization (Tokenisasi)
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
  - target: okf:concept:glosarium-transformer-byte-pair-encoding-bpe
    type: relates_to
    note: BPE adalah salah satu algoritma tokenisasi subword yang paling populer.
---

# Tokenization (Tokenisasi)

## Definisi

**Tokenization (Tokenisasi)** adalah proses memecah teks mentah (*raw string*) menjadi urutan [[token|token]] diskrit dan mengubahnya menjadi deretan indeks bilangan bulat (*token IDs*) sesuai tabel [[vocabulary|kosakata]] model menggunakan *tokenizer*.

## Peran dalam Transformer

LLM modern umumnya menggunakan tokenisasi tingkat *subword*—seperti [[byte-pair-encoding-bpe|Byte-Pair Encoding (BPE)]], WordPiece, atau Unigram (SentencePiece)—untuk menyeimbangkan ukuran kosakata dengan kemampuan menangani kata langka, multibahasa, maupun kode program tanpa menghasilkan token *unknown* (`<unk>`).

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[token|Token]]
- [[byte-pair-encoding-bpe|Byte-Pair Encoding (BPE)]]
- [[vocabulary|Vocabulary (Kosakata Model)]]
