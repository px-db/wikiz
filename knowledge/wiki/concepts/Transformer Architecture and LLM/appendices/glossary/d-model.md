---
id: okf:concept:glosarium-transformer-d-model
title: Model Dimension (d_model)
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
  - target: okf:concept:glosarium-transformer-head-dimension
    type: relates_to
    note: d_model dibagi ke sejumlah attention head menjadi head dimension.
---

# Model Dimension ($d_{\text{model}}$)

## Definisi

**Model Dimension ($d_{\text{model}}$)** adalah ukuran dimensi vektor [[embedding|embedding]] dan [[hidden-state|hidden state]] yang mengalir di sepanjang jalur utama (*residual stream*) arsitektur Transformer.

Secara teknis, setiap [[token|token]] diubah menjadi vektor berisi daftar angka sepanjang ukuran dimensi tersebut. Misalnya, pada model dengan $d_{\text{model}} = 4.096$ (seperti LLaMA 3-8B), setiap token direpresentasikan oleh $4.096$ nilai numerik berbeda.

## Peran dalam Transformer

- Seluruh sub-lapisan dalam blok Transformer ([[multi-head-attention-mha|MHA]], [[feed-forward-network-ffn|FFN]], dan [[residual-connection|residual connection]]) menghasilkan vektor berdimensi $d_{\text{model}}$ agar dapat dijumlahkan langsung.
- Pada Transformer asli (Vaswani dkk., 2017), $d_{\text{model}} = 512$; pada LLM modern berskala besar, nilainya berkisar antara $4.096$ hingga lebih dari $12.288$.
- Umumnya memenuhi relasi $d_{\text{model}} = h \times d_k$, di mana $h$ adalah jumlah [[attention-head|attention head]] dan $d_k$ adalah [[head-dimension|head dimension]].

## Fungsi Utama Dimensi pada Transformer

- **Menampung Nuansa Makna dan Konteks**: Setiap elemen dalam vektor mewakili fitur atau karakteristik abstrak tertentu (seperti jenis kata, sentimen, tata bahasa, atau topik). Semakin besar dimensinya, semakin banyak detail makna dan nuansa kontekstual yang dapat disimpan oleh satu token.
- **Membedakan Kata yang Mirip**: Dimensi yang tinggi menyediakan ruang koordinat yang luas sehingga kata-kata dengan makna berdekatan (misalnya *raja*, *ratu*, *pangeran*) dapat diposisikan secara presisi tanpa saling bertumpuk.
- **Menjadi Jalur Utama Aliran Data (*Residual Stream*)**: Ukuran $d_{\text{model}}$ menjadi standar lebar jalur data dari lapisan pertama hingga terakhir. Keluaran dari [[embedding|embedding]], [[positional-encoding|positional encoding]], dan setiap blok Transformer harus memiliki dimensi yang sama agar dapat dijumlahkan melalui [[residual-connection|residual connection]].
- **Membagi Tugas pada Multi-Head Attention**: Dalam mekanisme [[self-attention|self-attention]], dimensi utama ini dipecah menjadi beberapa bagian lebih kecil sesuai jumlah [[attention-head|attention head]] ($d_k = d_{\text{model}} / h$), sehingga tiap *head* dapat mempelajari jenis hubungan kata yang berbeda secara paralel.

## Pengaruh Ukuran Dimensi

| Aspek | Dimensi Kecil (misal: 512 – 768) | Dimensi Besar (misal: 4.096 – 8.192+) |
| :--- | :--- | :--- |
| **Pemahaman Bahasa** | Mampu menangkap pola dasar, tetapi terbatas pada penalaran kompleks. | Mampu menangkap nuansa bahasa yang halus, logika rumit, dan hubungan antar-konsep jarak jauh. |
| **Kebutuhan Komputasi** | Ringan, cepat dilatih, dan hemat memori (VRAM). | Jauh lebih berat karena ukuran matriks bobot ($Q, K, V$, dan FFN) membesar secara kuadratik terhadap $d_{\text{model}}$. |

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[head-dimension|Head Dimension]]
- [[hidden-state|Hidden State]]
- [[embedding|Embedding]]
- [[residual-connection|Residual Connection]]
