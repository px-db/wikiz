---
id: okf:concept:transformer-llm:transformer-architecture:multi-head-attention:multi-head-attention-equation
type: Reference
title: Multi-Head Attention Equation
description: Formulasi matematis, mekanisme tensor, dan contoh numerik persamaan Multi-Head Attention pada arsitektur Transformer.
tags: [transformer, attention, multi-head-attention, deep-learning, sequence-modeling]
status: stable
generated: { by: "qwen/qwen-max", at: "2027-01-01T00:00:00Z" }
x-chapter: Multi-Head Attention
x-topic: Multi-Head Attention Equation
x-language: id
x-concept-id: chapters/multi-head-attention/multi-head-attention-equation
sources:
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Attention Is All You Need"
    author: "team:vaswani-et-al"
  - id: bahdanau2014
    resource: https://arxiv.org/abs/1409.0473
    title: "Neural Machine Translation by Jointly Learning to Align and Translate"
    author: "team:bahdanau-et-al"
  - id: bhojanapalli2020
    resource: https://arxiv.org/abs/2002.07028
    title: "Low-Rank Bottleneck in Multi-head Attention Models"
    author: "team:bhojanapalli-et-al"
  - id: michel2019
    resource: https://arxiv.org/abs/1905.10650
    title: "Are Sixteen Heads Really Better than One?"
    author: "team:michel-et-al"
  - id: voita2019
    resource: https://arxiv.org/abs/1905.09418
    title: "Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned"
    author: "team:voita-et-al"
  - id: shazeer2019
    resource: https://arxiv.org/abs/1911.02150
    title: "Fast Transformer Decoding: One Write-Head is All You Need"
    author: "human:noam-shazeer"
  - id: ainslie2023
    resource: https://arxiv.org/abs/2305.13245
    title: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"
    author: "team:ainslie-et-al"
  - id: dao2022
    resource: https://arxiv.org/abs/2205.14135
    title: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"
    author: "team:dao-et-al"
  - id: elhage2021
    resource: https://transformer-circuits.pub/2021/framework/index.html
    title: "A Mathematical Framework for Transformer Circuits"
    author: "team:anthropic-interpretability"
  - id: su2021
    resource: https://arxiv.org/abs/2104.09864
    title: "RoFormer: Enhanced Transformer with Rotary Position Embedding"
    author: "team:su-et-al"
  - id: press2021
    resource: https://arxiv.org/abs/2108.12409
    title: "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation"
    author: "team:press-et-al"
  - id: pytorchmha
    resource: https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html
    title: "torch.nn.MultiheadAttention — PyTorch documentation"
    author: "team:pytorch"
  - id: okfspec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: "Open Knowledge Format (OKF) Specification v0.3"
---

# Multi-Head Attention Equation

> [!info] Konteks Dokumen
> **Bab (chapter):** Multi-Head Attention
> **Topik (topic):** Multi-Head Attention Equation
> **Concept ID:** `chapters/multi-head-attention/multi-head-attention-equation`
> **Sasaran pembaca:** mahasiswa/praktisi dengan dasar aljabar linear dan pemrograman Python, tanpa keharusan memiliki latar belakang NLP lanjutan.
> **Tujuan:** memahami *apa*, *mengapa*, dan *bagaimana* persamaan Multi-Head Attention (MHA) bekerja, sampai mampu menghitungnya secara manual dan mengimplementasikannya.

**Navigasi bundle (tautan OKF standar):**

- [Indeks bab Multi-Head Attention](index.md)
- [Scaled Dot-Product Attention](scaled-dot-product-attention.md) — prasyarat langsung
- [Positional Encoding](../positional-encoding/positional-encoding.md)
- [Transformer Architecture](../transformer-architecture/transformer-architecture.md)
- [Indeks bundle](/index.md)

> [!note] Catatan tautan
> Tautan di atas menggunakan **standard Markdown links** sesuai OKF §6.1; sebagian target belum ditulis dan hal itu **sah** dalam OKF (broken links tolerated). Padanan Obsidian `[[Scaled Dot-Product Attention]]`, `[[Transformer Architecture]]`, dan `[[Multi-Head Attention]]` dapat dipakai di dalam vault, tetapi **bukan** link yang dikenali konsumen OKF (lihat [Catatan Kepatuhan](#catatan-kepatuhan-okf-dan-obsidian)).

---

## 1. Pengetahuan Prasyarat dan Fondasi (Prerequisite Knowledge and Fundamentals)

### 1.1 Aljabar linear yang wajib dikuasai

| Konsep | Bentuk formal | Relevansi terhadap MHA |
| :--- | :--- | :--- |
| Vektor baris token | $x_t \in \mathbb{R}^{1 \times d_{\text{model}}}$ | Satu token direpresentasikan sebagai satu baris matriks input |
| Perkalian matriks | $(n \times a)(a \times b) \rightarrow (n \times b)$ | Semua proyeksi $Q, K, V$ dan $W^O$ adalah perkalian matriks |
| Transpos | $K^{\top} \in \mathbb{R}^{d_k \times n}$ | Membentuk matriks skor $QK^{\top}$ berukuran $n \times n$ |
| Produk titik (dot product) | $q \cdot k = \sum_{j=1}^{d_k} q_j k_j$ | Mengukur kompatibilitas query–key |
| Rank matriks | $\operatorname{rank}(AB) \le \min(\operatorname{rank} A, \operatorname{rank} B)$ | Menjelaskan *low-rank bottleneck* per head |
| Kombinasi konveks | $\sum_j a_j v_j$ dengan $a_j \ge 0, \sum_j a_j = 1$ | Output attention adalah rata-rata berbobot dari value |

### 1.2 Konsep machine learning yang diperlukan

1. **Embedding dan residual stream.** Setiap token dipetakan ke vektor berdimensi $d_{\text{model}}$; seluruh sublayer membaca dan menulis pada representasi berdimensi sama.
2. **Proyeksi linear terlatih (learned linear projection).** $Q = XW^Q$ adalah transformasi linear whose parameter $W^Q$ dipelajari lewat backpropagation. Tidak ada nonlinieritas di dalam proyeksi ini.
3. **Softmax.** Mengubah vektor skor real menjadi distribusi probabilitas; bersifat *row-wise* pada matriks skor.
4. **Gradien dan saturasi.** Softmax yang sangat "tajam" (mendekati one-hot) memiliki gradien sangat kecil — inilah alasan penskalaan $1/\sqrt{d_k}$.
5. **Paralelisasi tensor.** Operasi attention dapat ditulis sebagai batched matrix multiplication (`bmm`), sehingga seluruh head dihitung sekaligus.

### 1.3 Notasi yang dipakai konsisten di seluruh dokumen

Kita memakai **konvensi vektor baris** (row-vector convention), sama seperti paper asli: token adalah baris, sehingga proyeksi ditulis $XW$, bukan $WX$.

| Simbol | Makna |
| :--- | :--- |
| $n_q$ | jumlah posisi query (panjang序列 target) |
| $n_k$ | jumlah posisi key/value (panjang序列 sumber) |
| $d_{\text{model}}$ | lebar representasi model |
| $h$ | jumlah head |
| $d_k, d_v$ | dimensi key/query dan value **per head** |
| $X$ | matriks input, $n \times d_{\text{model}}$ |
| $A_i$ | matriks bobot attention head ke-$i$ |

> [!tip] Cara membaca notasi bertumpuk
> $W_i^Q$ dibaca "W superskrip Q subskrip i": matriks proyeksi **Query** milik **head ke-$i$**. Superskrip = peran (Q/K/V/O), subskrip = indeks head.

---

## 2. Rumusan Masalah dan Motivasi (Problem Statement and Motivation)

### 2.1 Masalah dasar: satu token harus memperhatikan banyak hal sekaligus

Dalam bahasa, satu token secara simultan terikat pada beberapa relasi berbeda: agreement gramatikal, rujukan anafora (coreference), batas frasa, dan makna leksikal. Contoh: pada kalimat *"The animal didn't cross the street because **it** was too tired"*, token *it* harus menunjuk *animal*, bukan *street*.

Model seq2seq klasik berbasis RNN memampatkan seluruh kalimat sumber menjadi satu vektor konteks tetap; Bahdanau et al. menunjukkan bahwa bottleneck inilah yang membatasi kualitas, dan mengusulkan mekanisme attention yang menghitung konteks berbeda untuk setiap posisi target.[^bahdanau2014]

### 2.2 Keterbatasan single-head attention

Scaled dot-product attention menghasilkan **satu** distribusi bobot per query:

$$
\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
$$

Konsekuensinya, satu query hanya dapat membentuk **satu** rata-rata berbobot. Jika sebuah token perlu mengambil informasi sintaksis dari posisi $j_1$ **dan** informasi semantik dari posisi $j_2$, satu distribusi terpaksa mencampur keduanya menjadi satu rata-rata. Paper asli menyatakannya secara eksplisit: *"Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this."*[^vaswani2017]

### 2.3 Mengapa bukan sekadar "memperlebar" satu head?

Memperbesar $d_k$ pada satu head menambah biaya komputasi $O(n^2 d_k)$ dan tetap menghasilkan **satu** distribusi attention. Multi-head memilih trade-off berbeda: **memecah** lebar yang sama menjadi $h$ subruang berdimensi $d_k = d_{\text{model}}/h$, sehingga diperoleh $h$ distribusi berbeda dengan biaya total yang setara.[^vaswani2017]

### 2.4 Signifikansi praktis

- **Kualitas model:** ablasi pada paper asli menunjukkan single-head 0,9 BLEU lebih buruk daripada setelan terbaik, sementara jumlah head yang terlalu banyak juga menurunkan kualitas.[^vaswani2017]
- **Efisiensi inference:** struktur head menjadi dasar varian MQA dan GQA yang memangkas ukuran KV cache secara drastis.[^shazeer2019][^ainslie2023]
- **Interpretability:** dekomposisi per head memungkinkan analisis sirkuit QK/OV pada model bahasa.[^elhage2021]
- **Domain lain:** pola yang sama dipakai pada Vision Transformer, model protein, speech, dan sistem rekomendasi sekuensial.

---

## 3. Definisi dan Konsep Inti (Definitions and Core Concepts)

> [!abstract] Definisi formal
> **Attention head** adalah satu instans scaled dot-product attention yang bekerja pada tripel proyeksi linear terlatih $(W_i^Q, W_i^K, W_i^V)$ dan menghasilkan matriks keluaran $\mathrm{head}_i \in \mathbb{R}^{n_q \times d_v}$.
>
> **Multi-Head Attention (MHA)** adalah operator yang menjalankan $h$ attention head secara paralel atas input yang sama, menggabungkan keluarannya melalui concatenation pada dimensi fitur, lalu memproyeksikannya kembali ke $\mathbb{R}^{n_q \times d_{\text{model}}}$ melalui $W^O$.[^vaswani2017]

### 3.1 Terminologi kunci

| Istilah | Definisi presisi | Catatan pembeda |
| :--- | :--- | :--- |
| **Query ($Q$)** | representasi "apa yang saya cari" | berasal dari sisi yang *menerima* informasi |
| **Key ($K$)** | representasi "apa yang saya tawarkan untuk dicocokkan" | hanya memengaruhi **bobot**, bukan isi |
| **Value ($V$)** | konten yang benar-benar dirata-rata | menentukan **isi** keluaran |
| **Head** | satu tripel proyeksi + satu fungsi attention | bukan satu layer, bukan satu model terpisah |
| **Concat** | penyambungan sepanjang dimensi fitur: $h$ blok $n_q \times d_v \Rightarrow n_q \times h d_v$ | bukan penjumlahan, bukan rata-rata |
| **$W^O$** | matriks proyeksi keluaran $h d_v \times d_{\text{model}}$ | satu-satunya tempat antar-head "berbicara" |
| **Self-attention** | $Q, K, V$ berasal dari tensor yang sama | $n_q = n_k$ |
| **Cross-attention** | $Q$ dari decoder, $K,V$ dari encoder | $n_q \ne n_k$ diperbolehkan |
| **Causal mask** | masker yang melarang posisi $t$ melihat $j > t$ | diimplementasikan sebagai $-\infty$ sebelum softmax |

### 3.2 Miskonsepsi yang sering terjadi

> [!warning] Enam kesalahpahaman umum
> 1. **"Lebih banyak head = lebih banyak parameter."** Salah, jika $h d_k = h d_v = d_{\text{model}}$ jumlah parameter tetap $4 d_{\text{model}}^2$ dan tidak bergantung pada $h$.
> 2. **"Head ke-$i$ hanya melihat sebagian dimensi input."** Salah. $W_i^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}$ bersifat *dense*: setiap head membaca **seluruh** $d_{\text{model}}$ dimensi. Yang dipotong adalah dimensi **keluaran** head, bukan input.
> 3. **"Softmax dilakukan antar-head."** Salah. Softmax selalu sepanjang **dimensi key** di dalam satu head; head tidak saling menormalisasi.
> 4. **"Concat lalu $W^O$ sama dengan merata-rata head."** Salah. Perata-rataan hanyalah kasus khusus ketika $W_i^O = \tfrac{1}{h} I$; secara umum $W^O$ memberi bobot dan rotasi berbeda per head.
> 5. **"Multi-head = ensemble model independen."** Menyesatkan. Head berbagi input, bergabung melalui $W^O$ dan residual stream, serta dilatih jointly.
> 6. **"$d_{\text{model}}$ harus habis dibagi $h$ secara matematis."** Bukan keharusan matematis — paper asli mengizinkan $d_k, d_v$ bebas. Namun implementasi standar (mis. PyTorch) memakai `embed_dim // num_heads`, sehingga divisibilitas menjadi syarat praktis.[^pytorchmha]

---

## 4. Penjelasan Teknis Rinci (Detailed Technical Explanation)

### 4.1 Dari satu head ke banyak head: ide inti

Alih-alih satu attention berdimensi penuh, MHA melakukan tiga langkah:[^vaswani2017]

1. **Project** — proyeksikan $Q, K, V$ sebanyak $h$ kali dengan matriks berbeda ke dimensi kecil $d_k, d_k, d_v$.
2. **Attend** — jalankan scaled dot-product attention pada setiap tripel secara paralel.
3. **Mix** — concat hasilnya dan proyeksikan kembali dengan $W^O$.

Secara intuitif: setiap head adalah "pertanyaan berbeda" yang diajukan pada kalimat yang sama, dan $W^O$ adalah editor yang menyusun jawaban-jawaban itu menjadi satu representasi.

### 4.2 Algoritma langkah demi langkah

```text
Input : X ∈ R^{n × d_model}, jumlah head h, d_k = d_v = d_model / h
Output: Y ∈ R^{n × d_model}

for i = 1..h (paralel):
    Q_i ← X W_i^Q            # n × d_k
    K_i ← X W_i^K            # n × d_k
    V_i ← X W_i^V            # n × d_v
    S_i ← Q_i K_i^T / sqrt(d_k)   # n × n
    S_i ← S_i + M            # M = 0 atau -inf (mask opsional)
    A_i ← softmax(S_i, axis = key)
    head_i ← A_i V_i         # n × d_v
C ← Concat(head_1, ..., head_h)   # n × (h·d_v)
Y ← C W^O                    # n × d_model
```

### 4.3 Implementasi nyata: satu matriks besar, bukan loop

Implementasi produksi tidak melakukan loop $h$ kali. Ketiga proyeksi per head digabung secara horizontal:

$$
W^Q_{\text{all}} = \left[\, W_1^Q \;\middle|\; W_2^Q \;\middle|\; \cdots \;\middle|\; W_h^Q \,\right] \in \mathbb{R}^{d_{\text{model}} \times h d_k}
$$

lalu hasilnya di-*reshape* menjadi $(b, n, h, d_k)$ dan di-*transpose* menjadi $(b, h, n, d_k)$ agar `matmul` bekerja batched. Kedua cara **identik secara numerik** (diverifikasi pada §7.6).

Pada PyTorch, `nn.MultiheadAttention` menyimpan `in_proj_weight` berbentuk $(3 \cdot \text{embed\_dim}, \text{embed\_dim})$ ketika `kdim = vdim = embed_dim`, dan `out_proj` memetakan `embed_dim → embed_dim`; setiap head berdimensi `embed_dim // num_heads`.[^pytorchmha]

> [!important] Perbedaan konvensi baris/kolom
> Paper menulis $Q = XW^Q$ dengan $W^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}$. Framework deep learning menyimpan bobot `Linear` sebagai $(\text{out}, \text{in})$ dan menghitung $XW^{\top}$. Keduanya ekuivalen; yang berbeda hanya orientasi penyimpanan.

### 4.4 Masking

Masking bekerja **sebelum softmax** dengan menambahkan $0$ (boleh) atau $-\infty$ (dilarang), sehingga $\exp(-\infty) = 0$. Dua jenis utama:

- **Causal mask:** $M_{tj} = -\infty$ untuk $j > t$ (menjaga sifat auto-regresif decoder).
- **Padding mask:** $M_{tj} = -\infty$ untuk posisi key yang merupakan token padding.

Dalam praktik digunakan nilai negatif besar (mis. `-1e9` pada fp32 atau `-inf` dengan penanganan aman), bukan angka negatif kecil.

### 4.5 Tiga penggunaan MHA dalam Transformer

Paper asli memakai MHA dalam tiga konfigurasi:[^vaswani2017]

| Konfigurasi | Sumber $Q$ | Sumber $K, V$ | Mask | Bentuk $A_i$ |
| :--- | :--- | :--- | :--- | :--- |
| Encoder self-attention | output layer encoder sebelumnya | sama dengan $Q$ | padding saja | $n_{\text{src}} \times n_{\text{src}}$ |
| Decoder masked self-attention | output layer decoder sebelumnya | sama dengan $Q$ | causal + padding | $n_{\text{tgt}} \times n_{\text{tgt}}$ |
| Encoder–decoder (cross) attention | decoder | output encoder | padding pada sumber | $n_{\text{tgt}} \times n_{\text{src}}$ |

### 4.6 Kompleksitas, parameter, dan memori

Dengan $h d_k = h d_v = d_{\text{model}} = d$ dan $n_q = n_k = n$:

| Aspek | Nilai | Bergantung pada $h$? |
| :--- | :--- | :--- |
| Parameter (tanpa bias) | $4d^2$ | Tidak |
| FLOPs proyeksi | $\approx 8nd^2$ | Tidak |
| FLOPs attention | $\approx 4n^2 d$ | Tidak |
| Memori matriks attention | $b \cdot h \cdot n^2$ entri | **Ya** (linear terhadap $h$) |
| KV cache per token per layer | $2 d$ elemen | Tidak (untuk MHA murni) |

Kompleksitas per layer adalah $O(n^2 d + n d^2)$; klaim paper bahwa biaya total setara single-head berdimensi penuh berlaku untuk **komputasi**, bukan untuk **memori matriks attention** yang tetap $h \cdot n^2$.[^vaswani2017] FlashAttention mengatasi biaya memori tersebut dengan tiling tanpa mengubah hasil matematis (exact, bukan aproksimasi).[^dao2022]

### 4.7 Asumsi, kelebihan, dan keterbatasan

**Asumsi implisit:**
- Representasi token hidup dalam ruang berdimensi tetap $d_{\text{model}}$ yang sama di seluruh sublayer.
- Informasi posisi harus sudah tersedia pada $Q$ dan $K$ (via positional encoding, RoPE pada $Q,K$ per head,[^su2021] atau bias jarak seperti ALiBi[^press2021]); persamaan MHA sendiri **tidak** memuat notion urutan.
- Motivasi penskalaan $1/\sqrt{d_k}$ mengasumsikan komponen $q,k$ ber-mean 0 dan bervariansi 1 — sebuah heuristik, bukan sifat yang dijamin setelah proyeksi terlatih.

**Kelebihan:** banyak pola relasi simultan; sangat paralel; biaya tidak bertambah terhadap $h$; mudah diinterpretasi per head.

**Keterbatasan:**
1. **Low-rank bottleneck.** $\operatorname{rank}(W_i^Q (W_i^K)^{\top}) \le d_k = d/h$, sehingga head banyak berarti tiap pola attention makin terbatas rank-nya; Bhojanapalli et al. mengusulkan ukuran head yang tidak terikat pada $h$.[^bhojanapalli2020]
2. **Redundansi head.** Banyak head dapat dipangkas setelah training dengan degradasi kecil.[^michel2019][^voita2019]
3. **Kuadratik terhadap panjang序列.** $O(n^2)$ tetap menjadi bottleneck konteks panjang.
4. **Memori KV cache saat decoding** tumbuh linear terhadap $h$, $n$, dan jumlah layer — pemicu lahirnya MQA/GQA.

### 4.8 Varian penting (konteks lanjutan)

| Varian | Perubahan pada persamaan | Efek |
| :--- | :--- | :--- |
| **Multi-Query Attention (MQA)** | $W_i^K, W_i^V$ dibagi pakai untuk semua head ($h_{kv}=1$) | KV cache menyusut $\times h$; sedikit penurunan kualitas[^shazeer2019] |
| **Grouped-Query Attention (GQA)** | head dikelompokkan; tiap grup berbagi satu $K,V$ ($1 < h_{kv} < h$) | kompromi kualitas–memori[^ainslie2023] |
| **FlashAttention** | persamaan **tidak berubah**; algoritma evaluasi diubah (tiling, online softmax) | memori $O(n)$, hasil exact[^dao2022] |

---

## 5. Formulasi Matematis dan Persamaan (Mathematical Formulations and Equations)

### 5.1 Tabel simbol master

| Simbol | Domain/bentuk | Makna |
| :--- | :--- | :--- |
| $Q$ | $\mathbb{R}^{n_q \times d_{\text{model}}}$ | matriks query (sebelum proyeksi per head) |
| $K, V$ | $\mathbb{R}^{n_k \times d_{\text{model}}}$ | matriks key dan value |
| $X$ | $\mathbb{R}^{n \times d_{\text{model}}}$ | input self-attention ($Q=K=V=X$) |
| $h$ | $\mathbb{Z}^{+}$ | jumlah head |
| $d_k$ | $\mathbb{Z}^{+}$ | dimensi query/key per head |
| $d_v$ | $\mathbb{Z}^{+}$ | dimensi value per head |
| $W_i^Q, W_i^K$ | $\mathbb{R}^{d_{\text{model}} \times d_k}$ | proyeksi query/key head $i$ |
| $W_i^V$ | $\mathbb{R}^{d_{\text{model}} \times d_v}$ | proyeksi value head $i$ |
| $W^O$ | $\mathbb{R}^{h d_v \times d_{\text{model}}}$ | proyeksi keluaran |
| $S_i$ | $\mathbb{R}^{n_q \times n_k}$ | skor terskala head $i$ |
| $A_i$ | $\mathbb{R}^{n_q \times n_k}$ | bobot attention (row-stochastic) |
| $M$ | $\{0, -\infty\}^{n_q \times n_k}$ | mask |
| $\mathrm{head}_i$ | $\mathbb{R}^{n_q \times d_v}$ | keluaran head $i$ |
| $L$ | $\mathbb{Z}^{+}$ | jumlah layer |
| $h_{kv}$ | $\mathbb{Z}^{+}$ | jumlah head key/value (MHA: $h_{kv}=h$) |

### 5.2 (E1) Scaled Dot-Product Attention

$$
\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V \tag{E1}
$$

- **Cara membaca:** "Attention dari Q, K, V sama dengan softmax dari Q kali K transpos dibagi akar d-k, dikalikan V."
- **Hubungan matematis:** $QK^{\top}$ menghasilkan matriks $n_q \times n_k$ berisi seluruh produk titik; softmax menormalisasi tiap baris; perkalian dengan $V$ memetakan $n_q \times n_k$ menjadi $n_q \times d_v$.
- **Intuisi:** skor mengukur kecocokan; softmax mengubahnya menjadi anggaran perhatian berjumlah 1; output adalah rata-rata berbobot konten.
- **Asumsi:** $Q$ dan $K$ berdimensi kolom sama ($d_k$); jumlah baris $K$ dan $V$ sama ($n_k$); softmax dilakukan per baris.
- **Peran:** ini adalah "mesin" yang dijalankan $h$ kali di dalam MHA.[^vaswani2017]

### 5.3 (E2) Softmax row-wise

$$
\mathrm{softmax}(z)_j = \frac{\exp(z_j)}{\sum_{l=1}^{n_k}\exp(z_l)}, \qquad j = 1,\dots,n_k \tag{E2}
$$

- **Cara membaca:** "bobot ke-j sama dengan eksponensial skor ke-j dibagi jumlah eksponensial seluruh skor."
- **Hubungan:** $A_{tj} \ge 0$ dan $\sum_j A_{tj} = 1$ untuk setiap baris $t$ (row-stochastic).
- **Intuisi:** soft-argmax yang terdiferensiasi; suhu efektif dikendalikan oleh skala $1/\sqrt{d_k}$.
- **Asumsi/syarat:** skor berhingga; untuk stabilitas numerik gunakan $z \leftarrow z - \max_j z_j$ (invarian terhadap pergeseran konstanta). Baris yang seluruhnya $-\infty$ menghasilkan `NaN` dan harus ditangani.
- **Peran:** menjamin output attention adalah kombinasi konveks dari value, sehingga skala keluaran stabil.

### 5.4 (E3) Persamaan per head

$$
\mathrm{head}_i = \mathrm{Attention}\!\left(QW_i^Q,\; KW_i^K,\; VW_i^V\right) \tag{E3}
$$

- **Cara membaca:** "head ke-i adalah attention dari Q diproyeksikan dengan W-Q-i, K dengan W-K-i, dan V dengan W-V-i."
- **Hubungan:** $(n_q \times d_{\text{model}})(d_{\text{model}} \times d_k) \rightarrow (n_q \times d_k)$; hasil akhir $n_q \times d_v$.
- **Intuisi:** setiap head mempelajari "sudut pandang" (subruang) berbeda untuk mencocokkan dan mengambil informasi.
- **Asumsi:** $W_i$ berbeda dan independen antar head; jika identik, head menjadi redundan (lihat soal 2).
- **Peran:** sumber keberagaman representasi pada MHA.[^vaswani2017]

### 5.5 (E4) Persamaan utama Multi-Head Attention

$$
\mathrm{MultiHead}(Q,K,V) = \mathrm{Concat}\!\left(\mathrm{head}_1,\dots,\mathrm{head}_h\right)W^O \tag{E4}
$$

- **Cara membaca:** "MultiHead dari Q, K, V sama dengan concatenation head satu sampai head h, dikalikan W-O."
- **Hubungan bentuk:** $\underbrace{(n_q \times h d_v)}_{\text{Concat}} \underbrace{(h d_v \times d_{\text{model}})}_{W^O} \rightarrow (n_q \times d_{\text{model}})$.
- **Intuisi:** concat mempertahankan identitas tiap head; $W^O$ mempelajari cara mencampur (dan mencoret) kontribusi tiap head.
- **Asumsi:** concatenation pada **dimensi fitur**, bukan dimensi token; urutan blok head harus konsisten dengan urutan blok baris $W^O$.
- **Peran:** persamaan yang mendefinisikan seluruh topik ini; menjamin keluaran berdimensi $d_{\text{model}}$ sehingga dapat masuk ke residual connection.[^vaswani2017]

### 5.6 (E5) Dimensi parameter proyeksi

$$
W_i^Q \in \mathbb{R}^{d_{\text{model}} \times d_k},\quad
W_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k},\quad
W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v},\quad
W^O \in \mathbb{R}^{h d_v \times d_{\text{model}}} \tag{E5}
$$

- **Cara membaca:** sebutkan tiap matriks beserta ruang dimensinya.
- **Intuisi:** $3h$ matriks kecil + satu matriks besar; setara satu matriks besar per peran.
- **Syarat:** $d_k$ harus sama untuk $Q$ dan $K$ (agar produk titik terdefinisi); $d_v$ bebas.
- **Peran:** menjadi dasar perhitungan parameter (E11) dan implementasi tensor.[^vaswani2017]

### 5.7 (E6) Bentuk self-attention

$$
\mathrm{MHA}(X) = \mathrm{Concat}\Big(\mathrm{Attention}\big(XW_i^Q, XW_i^K, XW_i^V\big)\Big)_{i=1}^{h} W^O \tag{E6}
$$

- **Cara membaca:** "MHA dari X adalah concat attention dari tiga proyeksi X untuk setiap head, dikali W-O."
- **Hubungan:** substitusi $Q=K=V=X$ pada (E3)–(E4).
- **Intuisi:** satu tensor berperan sebagai pencari, penawar kecocokan, dan penyedia konten sekaligus.
- **Syarat:** hanya berlaku pada self-attention; pada cross-attention $Q$ dan $K,V$ berasal dari tensor berbeda.
- **Peran:** bentuk yang paling sering diimplementasikan pada encoder/decoder layer.

### 5.8 (E7) Masking aditif

$$
S_i = \frac{Q_iK_i^{\top}}{\sqrt{d_k}} + M, \qquad
M_{tj} = \begin{cases} 0 & \text{koneksi diizinkan} \\ -\infty & \text{koneksi dilarang} \end{cases} \tag{E7}
$$

- **Cara membaca:** "skor adalah produk titik terskala ditambah mask, dengan mask nol atau minus tak hingga."
- **Hubungan:** $\exp(-\infty)=0 \Rightarrow A_{tj}=0$ pada posisi terlarang.
- **Intuisi:** melarang aliran informasi tanpa merusak normalisasi baris.
- **Syarat:** diterapkan **sebelum** softmax; setiap baris harus menyisakan minimal satu posisi yang diizinkan.
- **Peran:** menjaga sifat auto-regresif dan mengabaikan padding.[^vaswani2017]

### 5.9 (E8) Dekomposisi concat menjadi jumlah kontribusi head

$$
W^O = \begin{bmatrix} W_1^O \\ \vdots \\ W_h^O \end{bmatrix},\quad W_i^O \in \mathbb{R}^{d_v \times d_{\text{model}}}
\qquad\Longrightarrow\qquad
\mathrm{MultiHead} = \sum_{i=1}^{h} \mathrm{head}_i \, W_i^O \tag{E8}
$$

- **Cara membaca:** "MultiHead sama dengan jumlah dari setiap head dikalikan blok baris W-O miliknya."
- **Hubungan:** identitas aljabar blok: $[H_1 \mid \cdots \mid H_h]\,[W_1^O; \cdots; W_h^O] = \sum_i H_i W_i^O$.
- **Intuisi:** setiap head **menulis** kontribusinya sendiri ke residual stream; concat hanyalah cara efisien menuliskannya.
- **Syarat:** partisi $W^O$ harus persis selebar $d_v$ per head.
- **Peran:** menjelaskan mengapa pruning head mungkin dilakukan, dan menjadi jembatan ke analisis sirkuit.[^elhage2021][^michel2019]

### 5.10 (E9) Bentuk bilinear penuh (sirkuit QK dan OV)

$$
\mathrm{MHA}(X) = \sum_{i=1}^{h} A_i X W_i^{VO},
\qquad
A_i = \mathrm{softmax}\!\left(\frac{X W_i^{QK} X^{\top}}{\sqrt{d_k}} + M\right) \tag{E9}
$$

dengan $W_i^{QK} = W_i^Q (W_i^K)^{\top}$ dan $W_i^{VO} = W_i^V W_i^O$.

- **Cara membaca:** "MHA dari X adalah jumlah, atas semua head, dari A-i kali X kali W-V-O-i; A-i adalah softmax dari X W-Q-K-i X transpos dibagi akar d-k."
- **Hubungan:** dua matriks $d_{\text{model}} \times d_{\text{model}}$ per head: satu menentukan **ke mana** perhatian pergi (QK), satu menentukan **apa** yang dipindahkan (OV).
- **Intuisi:** memisahkan mekanisme "routing" dari mekanisme "content".
- **Syarat:** hanya untuk self-attention tanpa nonlinieritas di antara proyeksi; berlaku juga dengan RoPE bila rotasi dimasukkan ke dalam bentuk kuadratik.
- **Peran:** bentuk paling berguna untuk interpretability dan analisis rank.[^elhage2021]

### 5.11 (E10) Batas rank per head

$$
\operatorname{rank}\!\left(W_i^{QK}\right) \le \min(d_k, d_{\text{model}}) = d_k = \frac{d_{\text{model}}}{h} \tag{E10}
$$

- **Cara membaca:** "rank W-Q-K-i tidak melebihi d-k, yaitu d-model dibagi h."
- **Hubungan:** rank hasil kali dibatasi rank faktor terkecil.
- **Intuisi:** menambah head berarti mempersempit "kapasitas pencocokan" tiap head — trade-off antara banyak pola dan ekspresivitas tiap pola.
- **Syarat:** berlaku pada skema standar $d_k = d_{\text{model}}/h$; tidak berlaku bila ukuran head ditetapkan independen terhadap $h$.[^bhojanapalli2020]
- **Peran:** menjelaskan mengapa kualitas menurun ketika head terlalu banyak (h=32 pada paper asli).

### 5.12 (E11) Jumlah parameter

$$
P_{\mathrm{MHA}} = 3\,d_{\text{model}}\,(h d_k) + (h d_v)\,d_{\text{model}} \;\xrightarrow[\;h d_k = h d_v = d_{\text{model}}\;]{}\; 4 d_{\text{model}}^{2} \tag{E11}
$$

- **Cara membaca:** "tiga kali d-model kali h-d-k ditambah h-d-v kali d-model; pada setelan standar menjadi empat kali d-model kuadrat."
- **Hubungan:** $h$ muncul hanya melalui hasil kali $h d_k$, sehingga saling meniadakan.
- **Intuisi:** multi-head adalah **repartisi** kapasitas, bukan penambahan kapasitas.
- **Syarat:** tanpa bias; dengan bias tambahkan $3d_{\text{model}} + d_{\text{model}} = 4d_{\text{model}}$ (untuk $hd_k=hd_v=d_{\text{model}}$).
- **Peran:** dasar perhitungan anggaran model dan perbandingan MHA vs FFN.

### 5.13 (E12) Perkiraan FLOPs dan kompleksitas

$$
\mathrm{FLOPs}_{\mathrm{MHA}} \approx \underbrace{8 n d_{\text{model}}^{2}}_{\text{proyeksi } Q,K,V,W^O} + \underbrace{4 n^{2} d_{\text{model}}}_{QK^{\top} \text{ dan } AV} = O(n^2 d + n d^2) \tag{E12}
$$

- **Cara membaca:** "delapan kali n kali d kuadrat ditambah empat kali n kuadrat kali d."
- **Hubungan:** satu multiply–accumulate dihitung 2 FLOP; suku attention mengandung $h d_k = d$ sehingga $h$ hilang.
- **Intuisi:** pada $n \ll d$ biaya didominasi proyeksi; pada $n \gg d$ didominasi attention kuadratik.
- **Syarat:** $n_q=n_k=n$, tanpa penghematan causal (yang mengurangi suku $n^2$ sekitar separuh), tanpa optimasi kernel.
- **Peran:** menjelaskan kapan multi-head "gratis" dan kapan konteks panjang menjadi mahal.

### 5.14 (E13) Justifikasi penskalaan $1/\sqrt{d_k}$

Jika $q_j, k_j$ independen dengan $\mathbb{E}[q_j]=\mathbb{E}[k_j]=0$ dan $\operatorname{Var}=1$, maka

$$
\mathbb{E}[q \cdot k] = 0, \qquad \operatorname{Var}(q \cdot k) = d_k, \qquad
\operatorname{Var}\!\left(\frac{q \cdot k}{\sqrt{d_k}}\right) = 1 \tag{E13}
$$

- **Cara membaca:** "varians produk titik sama dengan d-k; setelah dibagi akar d-k variansnya satu."
- **Hubungan:** varians jumlah variabel independen = jumlah varians.
- **Intuisi:** menjaga skor pada skala $O(1)$ agar softmax tidak masuk daerah saturasi bergradien sangat kecil.
- **Syarat:** asumsi statistik ini adalah **ilustrasi heuristik** dari paper asli, bukan sifat yang dijamin pada model terlatih.
- **Peran:** alasan matematis keberadaan $\sqrt{d_k}$ pada (E1).[^vaswani2017]

### 5.15 (E14) Ukuran KV cache (implikasi praktis jumlah head)

$$
\text{Bytes}_{KV} = 2 \cdot L \cdot n \cdot h_{kv} \cdot d_{\text{head}} \cdot b \tag{E14}
$$

- **Simbol baru:** $L$ = jumlah layer, $h_{kv}$ = jumlah head K/V, $d_{\text{head}}$ = dimensi per head, $b$ = byte per elemen (2 untuk fp16/bf16), faktor 2 = menyimpan K **dan** V.
- **Cara membaca:** "dua kali L kali n kali h-kv kali d-head kali b byte."
- **Hubungan:** MHA $h_{kv}=h$; GQA $1<h_{kv}<h$; MQA $h_{kv}=1$.
- **Intuisi:** jumlah head attention tidak menambah FLOPs, tetapi **menambah memori decoding** secara linear.
- **Syarat:** decoding auto-regresif dengan cache; tidak berlaku untuk training paralel penuh.
- **Peran:** motivasi utama MQA/GQA.[^shazeer2019][^ainslie2023]

---

## 6. Diagram dan Penjelasan Visual (Diagrams and Visual Explanations)

### 6.1 Aliran data lengkap MHA

```mermaid
flowchart LR
    X["Input X<br/>n x d_model"] --> P1["Proyeksi head 1<br/>W_1^Q, W_1^K, W_1^V"]
    X --> P2["Proyeksi head 2<br/>W_2^Q, W_2^K, W_2^V"]
    X --> PH["Proyeksi head h<br/>W_h^Q, W_h^K, W_h^V"]
    P1 --> A1["Scaled Dot-Product Attention<br/>head_1: n x d_v"]
    P2 --> A2["Scaled Dot-Product Attention<br/>head_2: n x d_v"]
    PH --> AH["Scaled Dot-Product Attention<br/>head_h: n x d_v"]
    A1 --> C["Concat pada dimensi fitur<br/>n x h*d_v"]
    A2 --> C
    AH --> C
    C --> O["Proyeksi keluaran W^O<br/>h*d_v x d_model"]
    O --> Y["MultiHead output<br/>n x d_model"]
```

**Penjelasan.** Input yang **sama** bercabang ke $h$ jalur independen; tidak ada panah antar-head sebelum `Concat`. Ini menegaskan dua hal: (a) head berjalan paralel, bukan berurutan; (b) satu-satunya titik interaksi antar-head adalah $W^O$. Perhatikan bahwa dimensi menyusut di setiap head ($d_{\text{model}} \to d_v$) lalu dipulihkan oleh $W^O$.

### 6.2 Anatomi satu head

```mermaid
flowchart TD
    Q["Q_i = X W_i^Q<br/>n x d_k"] --> S["Skor S_i = Q_i K_i^T / sqrt d_k<br/>n x n"]
    K["K_i = X W_i^K<br/>n x d_k"] --> S
    S --> M["Tambah mask M<br/>0 atau minus tak hingga"]
    M --> SM["softmax per baris<br/>A_i: n x n, jumlah baris = 1"]
    V["V_i = X W_i^V<br/>n x d_v"] --> WS["head_i = A_i V_i<br/>n x d_v"]
    SM --> WS
    WS --> H["keluaran head_i"]
```

**Penjelasan.** Jalur $Q$ dan $K$ bertemu untuk membentuk **pola** perhatian, sedangkan $V$ masuk belakangan sebagai **isi**. Diagram ini memvisualkan pemisahan sirkuit QK vs OV pada (E9), dan menunjukkan posisi masking yang benar: setelah penskalaan, sebelum softmax.

### 6.3 Tiga penempatan MHA dalam Transformer

```mermaid
flowchart TB
    subgraph ENC["Encoder layer"]
        E1["MHA self-attention<br/>Q = K = V"] --> E2["Feed Forward"]
    end
    subgraph DEC["Decoder layer"]
        D1["Masked MHA self-attention<br/>causal mask"] --> D2["Cross MHA<br/>Q dari decoder, K dan V dari encoder"]
        D2 --> D3["Feed Forward"]
    end
    ENC -->|"memory K dan V"| D2
```

**Penjelasan.** Persamaan (E4) identik pada ketiga kotak; yang berubah hanya **sumber tensor** dan **mask**. Inilah alasan satu implementasi MHA dapat dipakai untuk ketiganya dengan argumen berbeda.

### 6.4 Dua sirkuit per head

```mermaid
flowchart LR
    XT["x_t: token tujuan"] --> QK["Sirkuit QK<br/>W_i^Q dikali transpose W_i^K"]
    XS["x_s: token sumber"] --> QK
    QK --> A["a_ts: bobot attention"]
    XS --> OV["Sirkuit OV<br/>W_i^V dikali W_i^O"]
    A --> OUT["kontribusi ke residual stream"]
    OV --> OUT
```

**Penjelasan.** Representasi (E9): sirkuit QK menjawab "seberapa besar", sirkuit OV menjawab "apa yang dikirim". Keduanya berdimensi $d_{\text{model}} \times d_{\text{model}}$ namun ber-rank $\le d_k$ dan $\le d_v$ — inilah bentuk formal *low-rank bottleneck*.[^elhage2021][^bhojanapalli2020]

---

## 7. Contoh Numerik dan Ilustrasi Praktis (Numerical Examples and Practical Illustrations)

### 7.1 Setup contoh mini (dapat dihitung tangan)

Ambil $d_{\text{model}} = 4$, $h = 2$, sehingga $d_k = d_v = 2$, dan $n = 3$ token (self-attention, tanpa mask).

$$
X = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 1 & 1 & 0 & 0 \end{bmatrix}
$$

**Head 1** (membaca pasangan dimensi 1–2):

$$
W_1^Q = W_1^K = W_1^V = \begin{bmatrix} 1&0\\0&1\\0&0\\0&0 \end{bmatrix}
$$

**Head 2** (membaca pasangan dimensi 3–4, dengan value berbeda dari key):

$$
W_2^Q = W_2^K = \begin{bmatrix} 0&0\\0&0\\1&0\\0&1 \end{bmatrix},
\qquad
W_2^V = \begin{bmatrix} 0&0\\0&0\\1&1\\0&1 \end{bmatrix}
$$

$$
W^O = \begin{bmatrix} 1&0&1&0\\ 0&1&0&1\\ 1&0&-1&0\\ 0&1&0&-1 \end{bmatrix}
$$

> [!note] Mengapa contoh ini dipilih
> $W^O$ sengaja dibuat menghasilkan **[jumlah head, selisih head]**, sehingga terlihat bahwa $W^O$ dapat melakukan operasi campuran yang tidak mungkin dilakukan perata-rataan biasa.

### 7.2 Head 1 langkah demi langkah

**Langkah 1 — proyeksi:**

$$
Q_1 = K_1 = V_1 = XW_1 = \begin{bmatrix} 1&0\\0&1\\1&1 \end{bmatrix}
$$

**Langkah 2 — skor mentah $Q_1K_1^{\top}$:**

$$
\begin{bmatrix} 1&0&1\\ 0&1&1\\ 1&1&2 \end{bmatrix}
$$

**Langkah 3 — penskalaan $\div\sqrt{2} = 1{,}414214$:**

$$
S_1 = \begin{bmatrix} 0{,}7071 & 0 & 0{,}7071\\ 0 & 0{,}7071 & 0{,}7071\\ 0{,}7071 & 0{,}7071 & 1{,}4142 \end{bmatrix}
$$

**Langkah 4 — softmax baris 1:** $\exp = [2{,}0281;\ 1{,}0000;\ 2{,}0281]$, jumlah $= 5{,}0562$

$$
A_1[1,:] = [0{,}4011;\ 0{,}1978;\ 0{,}4011]
$$

Baris 3: $\exp = [2{,}0281;\ 2{,}0281;\ 4{,}1133]$, jumlah $= 8{,}1695 \Rightarrow [0{,}2483;\ 0{,}2483;\ 0{,}5035]$.

$$
A_1 = \begin{bmatrix} 0{,}4011 & 0{,}1978 & 0{,}4011\\ 0{,}1978 & 0{,}4011 & 0{,}4011\\ 0{,}2483 & 0{,}2483 & 0{,}5035 \end{bmatrix}
$$

**Langkah 5 — $\mathrm{head}_1 = A_1V_1$**, contoh baris 1:
$0{,}4011\,[1,0] + 0{,}1978\,[0,1] + 0{,}4011\,[1,1] = [0{,}8022;\ 0{,}5989]$.

$$
\mathrm{head}_1 = \begin{bmatrix} 0{,}8022 & 0{,}5989\\ 0{,}5989 & 0{,}8022\\ 0{,}7517 & 0{,}7517 \end{bmatrix}
$$

### 7.3 Head 2 langkah demi langkah

$$
Q_2 = K_2 = \begin{bmatrix} 1&0\\0&1\\0&0 \end{bmatrix}, \qquad
V_2 = \begin{bmatrix} 1&1\\0&1\\0&0 \end{bmatrix}
$$

Skor mentah $=\begin{bmatrix}1&0&0\\0&1&0\\0&0&0\end{bmatrix}$, terskala $=\begin{bmatrix}0{,}7071&0&0\\0&0{,}7071&0\\0&0&0\end{bmatrix}$.

$$
A_2 = \begin{bmatrix} 0{,}5035 & 0{,}2483 & 0{,}2483\\ 0{,}2483 & 0{,}5035 & 0{,}2483\\ 0{,}3333 & 0{,}3333 & 0{,}3333 \end{bmatrix},
\qquad
\mathrm{head}_2 = \begin{bmatrix} 0{,}5035 & 0{,}7517\\ 0{,}2483 & 0{,}7517\\ 0{,}3333 & 0{,}6667 \end{bmatrix}
$$

> [!important] Observasi kunci
> Untuk **token yang sama** (baris 3), head 1 memberi bobot $[0{,}2483;\ 0{,}2483;\ 0{,}5035]$ (fokus pada dirinya sendiri), sedangkan head 2 memberi $[0{,}3333;\ 0{,}3333;\ 0{,}3333]$ (seragam, karena query-nya nol). Inilah bukti konkret kalimat *"jointly attend to information from different representation subspaces"* — mustahil dicapai satu head.

### 7.4 Concat dan proyeksi keluaran

$$
C = [\mathrm{head}_1 \mid \mathrm{head}_2] =
\begin{bmatrix}
0{,}8022 & 0{,}5989 & 0{,}5035 & 0{,}7517\\
0{,}5989 & 0{,}8022 & 0{,}2483 & 0{,}7517\\
0{,}7517 & 0{,}7517 & 0{,}3333 & 0{,}6667
\end{bmatrix}
$$

$$
Y = CW^O =
\begin{bmatrix}
1{,}3057 & 1{,}3506 & 0{,}2987 & -0{,}1529\\
0{,}8471 & 1{,}5540 & 0{,}3506 & 0{,}0505\\
1{,}0851 & 1{,}4184 & 0{,}4184 & 0{,}0851
\end{bmatrix}
$$

Verifikasi manual baris 1 kolom 1: $0{,}8022 + 0{,}5035 = 1{,}3057$ ✓; kolom 3: $0{,}8022 - 0{,}5035 = 0{,}2987$ ✓.

### 7.5 Verifikasi dekomposisi (E8)

$$
\mathrm{head}_1 W_1^O + \mathrm{head}_2 W_2^O
= \begin{bmatrix}0{,}8022 & 0{,}5989\\ \cdot & \cdot\\ \cdot & \cdot\end{bmatrix}\!\!\begin{bmatrix}1&0&1&0\\0&1&0&1\end{bmatrix}
+ \begin{bmatrix}0{,}5035 & 0{,}7517\\ \cdot & \cdot\\ \cdot & \cdot\end{bmatrix}\!\!\begin{bmatrix}1&0&-1&0\\0&1&0&-1\end{bmatrix}
$$

menghasilkan $Y$ yang **identik** (dicek numerik: `True`). Concat + $W^O$ memang setara penjumlahan kontribusi head.

### 7.6 Kode reproduksi (NumPy)

```python
import numpy as np

def softmax(Z):
    Z = Z - Z.max(axis=-1, keepdims=True)   # stabilitas numerik
    E = np.exp(Z)
    return E / E.sum(axis=-1, keepdims=True)

X = np.array([[1.,0.,1.,0.],
              [0.,1.,0.,1.],
              [1.,1.,0.,0.]])
W1  = np.array([[1.,0.],[0.,1.],[0.,0.],[0.,0.]])
W2Q = np.array([[0.,0.],[0.,0.],[1.,0.],[0.,1.]])
W2V = np.array([[0.,0.],[0.,0.],[1.,1.],[0.,1.]])
WO  = np.array([[1.,0.,1.,0.],[0.,1.,0.,1.],
                [1.,0.,-1.,0.],[0.,1.,0.,-1.]])

def head(X, WQ, WK, WV, dk):
    Q, K, V = X@WQ, X@WK, X@WV
    A = softmax(Q @ K.T / np.sqrt(dk))
    return A, A @ V

_, H1 = head(X, W1,  W1,  W1,  dk=2)
_, H2 = head(X, W2Q, W2Q, W2V, dk=2)
C = np.concatenate([H1, H2], axis=-1)      # (3, 4)
Y = C @ WO
print(np.round(Y, 4))

# Ekuivalensi implementasi "satu matriks besar + reshape"
n, h, dh = 3, 2, 2
WQ_all = np.concatenate([W1, W2Q], axis=1) # (4, 4)
WV_all = np.concatenate([W1, W2V], axis=1)
Qb = (X @ WQ_all).reshape(n, h, dh).transpose(1, 0, 2)   # (h, n, dh)
Vb = (X @ WV_all).reshape(n, h, dh).transpose(1, 0, 2)
A  = softmax(Qb @ Qb.transpose(0, 2, 1) / np.sqrt(dh))
Hb = (A @ Vb).transpose(1, 0, 2).reshape(n, h*dh)
print(np.allclose(Hb, C))                  # True
```

Keluaran: matriks $Y$ pada §7.4 dan `True`.

### 7.7 Contoh skala realistis

**(a) Parameter — model base Transformer ($d_{\text{model}}=512$, $h=8$, $d_k=d_v=64$):**

$$
P = 4 \times 512^2 = 1{,}048{,}576 \approx 1{,}05\ \text{juta parameter per layer MHA}
$$

Dengan bias: $1{,}048{,}576 + 4(512) = 1{,}050{,}624$.

| $d_{\text{model}}$ | $h$ | $d_k=d_v$ | Parameter MHA/layer (tanpa bias) |
| ---: | ---: | ---: | ---: |
| 512 | 8 | 64 | 1.048.576 |
| 768 | 12 | 64 | 2.359.296 |
| 1024 | 16 | 64 | 4.194.304 |
| 4096 | 32 | 128 | 67.108.864 |

**(b) FLOPs ($d=512$):**

| $n$ | Proyeksi (GFLOP) | Attention (GFLOP) | Porsi attention |
| ---: | ---: | ---: | ---: |
| 128 | 0,268 | 0,034 | 11% |
| 512 | 1,074 | 0,537 | 33% |
| 1024 | 2,147 | 2,147 | 50% |
| 4096 | 8,590 | 34,360 | 80% |

Interpretasi: titik silang terjadi pada $n = 2d$; di atas itu, biaya kuadratik mendominasi.

**(c) KV cache ($d_{\text{model}}=4096$, $h=32$, $d_{\text{head}}=128$, $L=32$, $n=8192$, bf16):**

$$
\text{MHA} = 2 \cdot 32 \cdot 8192 \cdot 32 \cdot 128 \cdot 2 = 4{,}294{,}967{,}296\ \text{B} = 4{,}0\ \text{GiB}
$$

GQA dengan $h_{kv}=8$: **1,0 GiB**; MQA ($h_{kv}=1$): **0,125 GiB**. Inilah alasan praktis GQA dipakai pada LLM modern.[^ainslie2023]

**(d) Bukti empiris pilihan $h$ (paper asli, Tabel 3 baris A, newstest2013 EN→DE):**[^vaswani2017]

| $h$ | $d_k=d_v$ | BLEU |
| ---: | ---: | ---: |
| 1 | 512 | 24,9 |
| 4 | 128 | 25,5 |
| 8 | 64 | **25,8** |
| 16 | 32 | 25,4 |
| 32 | 16 | 25,4 |

Komputasi dijaga konstan; kualitas memuncak di tengah — konsisten dengan trade-off (E10).

---

## 8. Ringkasan dan Poin Kunci (Summary and Key Takeaways)

1. **Satu persamaan inti:** $\mathrm{MultiHead}(Q,K,V)=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)W^O$ dengan $\mathrm{head}_i=\mathrm{Attention}(QW_i^Q,KW_i^K,VW_i^V)$.[^vaswani2017]
2. **Tiga tahap:** *project → attend → mix*. Semua keberagaman berasal dari proyeksi berbeda; semua interaksi antar-head terjadi di $W^O$.
3. **Repartisi, bukan penambahan:** dengan $h d_k = h d_v = d_{\text{model}}$, parameter tetap $4d_{\text{model}}^2$ dan FLOPs $\approx 8nd^2 + 4n^2d$ — tidak bergantung $h$.
4. **Concat ≡ penjumlahan kontribusi:** $\mathrm{MultiHead}=\sum_i \mathrm{head}_i W_i^O$, yang menjelaskan pruning head dan sirkuit OV.
5. **Dua sirkuit per head:** QK menentukan *ke mana*, OV menentukan *apa*; keduanya ber-rank $\le d_k$ — sumber *low-rank bottleneck*.
6. **Softmax selalu sepanjang key, di dalam head**, dengan masking $-\infty$ sebelum softmax dan penskalaan $1/\sqrt{d_k}$ untuk mencegah saturasi gradien.
7. **Konsekuensi sistem:** memori attention $h n^2$ dan KV cache $\propto h$ adalah harga yang dibayar; FlashAttention menyerang yang pertama, MQA/GQA yang kedua.
8. **Keterkaitan antar konsep:** scaled dot-product attention (mesin) → multi-head (paralelisasi subruang) → residual & layer norm (stabilitas) → KV cache & varian efisiensi (deployment).

---

## 9. Kartu Referensi Cepat (Quick Reference Card / Cheatsheet)

### 9.1 Persamaan esensial

| No | Persamaan |
| :--- | :--- |
| Attention | $\mathrm{Attention}(Q,K,V)=\mathrm{softmax}(QK^{\top}/\sqrt{d_k})V$ |
| Head | $\mathrm{head}_i=\mathrm{Attention}(QW_i^Q,KW_i^K,VW_i^V)$ |
| MHA | $\mathrm{MultiHead}=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)W^O$ |
| Dekomposisi | $\mathrm{MultiHead}=\sum_i \mathrm{head}_i W_i^O$ |
| Sirkuit | $W_i^{QK}=W_i^Q(W_i^K)^{\top}$, $W_i^{VO}=W_i^VW_i^O$ |
| Parameter | $4d_{\text{model}}^2$ (+ $4d_{\text{model}}$ bila bias) |
| FLOPs | $8nd^2+4n^2d$ |
| KV cache | $2 L n h_{kv} d_{\text{head}} b$ byte |
| Rank | $\operatorname{rank}(W_i^{QK})\le d_k$ |

### 9.2 Bentuk tensor (self-attention, batch $b$)

| Tensor | Bentuk |
| :--- | :--- |
| input | $(b, n, d_{\text{model}})$ |
| $W^Q_{\text{all}},W^K_{\text{all}},W^V_{\text{all}}$ | $(d_{\text{model}}, h d_k)$ |
| setelah reshape+transpose | $(b, h, n, d_k)$ |
| skor / bobot | $(b, h, n, n)$ |
| head output | $(b, h, n, d_v)$ |
| concat | $(b, n, h d_v)$ |
| $W^O$ | $(h d_v, d_{\text{model}})$ |
| output | $(b, n, d_{\text{model}})$ |

### 9.3 Hiperparameter umum

| Parameter | Setelan khas | Fungsi |
| :--- | :--- | :--- |
| $h$ | 8 (base), 12 (BERT-base), 32 (LLM 7B) | jumlah pola attention paralel |
| $d_k=d_v$ | 64 atau 128 | kapasitas per head |
| $d_{\text{model}}$ | $h \times d_{\text{head}}$ | lebar residual stream |
| $h_{kv}$ | $h$ (MHA), 8 (GQA), 1 (MQA) | ukuran KV cache |
| mask | causal / padding / none | kontrol aliran informasi |

### 9.4 Checklist debugging

- [ ] `d_model % h == 0`?
- [ ] Softmax pada **dimensi key** (`axis=-1`), bukan dimensi head?
- [ ] Mask ditambahkan **sebelum** softmax dengan $-\infty$/$-1e9$?
- [ ]Urutan blok head pada concat cocok dengan blok baris $W^O$?
- [ ] `transpose(1,2)` dilakukan sebelum `matmul` batched?
- [ ] Pembagi $\sqrt{d_k}$ memakai **dimensi per head**, bukan $d_{\text{model}}$?
- [ ] Baris yang sepenuhnya ter-mask ditangani (hindari `NaN`)?

---

## 10. Uji Pemahaman (Knowledge Assessment)

> [!question] Soal 1 — Konseptual
> Jelaskan mengapa menaikkan $h$ dari 8 ke 16 (dengan $d_{\text{model}}$ tetap) **tidak** menambah jumlah parameter maupun FLOPs secara berarti, tetapi nevertheless mengubah kapasitas representasi. Sebutkan satu keuntungan dan satu kerugian perubahan tersebut, dan kaitkan dengan (E10).

> [!question] Soal 2 — Analitis
> (a) Turunkan identitas $\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)W^O=\sum_i \mathrm{head}_i W_i^O$.
> (b) Misalkan seluruh head memakai $W_i^Q$ dan $W_i^K$ yang **identik** (tetapi $W_i^V$ berbeda). Tunjukkan bahwa MHA runtuh menjadi single-head attention, dan sebutkan bentuk matriks value–output efektifnya. Apa implikasinya bagi inisialisasi parameter?

> [!question] Soal 3 — Numerik
> Sebuah model memiliki $d_{\text{model}}=768$, $h=12$, $L=12$, $d_{ff}=3072$, tanpa bias.
> (a) Hitung parameter MHA per layer dan total untuk 12 layer.
> (b) Hitung parameter FFN per layer ($2 d_{\text{model}} d_{ff}$) dan rasio MHA terhadap total MHA+FFN.
> (c) Hitung KV cache (MiB, fp16) untuk $n=1024$ pada MHA, lalu pada GQA dengan $h_{kv}=4$. Berapa faktor penghematannya?

> [!question] Soal 4 — Numerik
> Diberikan satu query $q=[2,\,0]$ dengan $d_k=2$, key $k_1=[1,1]$, $k_2=[0,2]$, $k_3=[2,0]$, dan value $v_1=[1,0]$, $v_2=[0,1]$, $v_3=[1,1]$.
> (a) Hitung bobot attention dan output **dengan** penskalaan $1/\sqrt{d_k}$.
> (b) Hitung ulang **tanpa** penskalaan.
> (c) Jelaskan perbedaan hasilnya dan kaitannya dengan (E13).

> [!question] Soal 5 — Analitis/Konseptual
> Seorang engineer menerapkan `softmax(A, dim=head)` — yaitu menormalisasi skor **antar head** — dan mengklaim "head saling berkompetisi sehingga lebih efisien". Identifikasi minimal tiga kesalahan konsekuensinya (bentuk tensor, sifat kombinasi konveks, dan aliran informasi), lalu jelaskan cara yang benar untuk menerapkan causal masking pada MHA.

---

## 11. Kunci Jawaban dan Pembahasan (Assessment Answers and Explanations)

### Jawaban Soal 1

Parameter total adalah $3 d_{\text{model}}(h d_k) + (h d_v) d_{\text{model}}$. Karena $h d_k = h d_v = d_{\text{model}}$ dijaga konstan, hasil kalinya tetap $4d_{\text{model}}^2$ — naik-turunnya $h$ hanya **memindahkan** parameter antar blok, bukan menambahnya. Hal yang sama berlaku pada FLOPs karena suku attention $2n^2 h d_k = 2n^2 d_{\text{model}}$ juga hanya bergantung pada hasil kali.

- **Keuntungan:** jumlah distribusi attention independen bertambah (16 pola alih-alih 8), sehingga lebih banyak relasi simultan dapat direpresentasikan.
- **Kerugian:** $d_k$ turun dari 64 ke 48 (untuk $d_{\text{model}}=768$), sehingga $\operatorname{rank}(W_i^{QK}) \le d_k$ mengecil — tiap pola menjadi kurang ekspresif (*low-rank bottleneck*).[^bhojanapalli2020]

Konsisten dengan Tabel 3 paper asli: kualitas turun baik pada $h=1$ maupun $h=32$.[^vaswani2017]

### Jawaban Soal 2

**(a)** Tulis $C=[H_1 \mid H_2 \mid \cdots \mid H_h]$ dengan $H_i \in \mathbb{R}^{n \times d_v}$, dan partisi $W^O$ menurut baris menjadi blok $W_i^O \in \mathbb{R}^{d_v \times d_{\text{model}}}$. Berdasarkan definisi perkalian matriks blok, elemen $(t,c)$ dari $CW^O$ adalah

$$
\sum_{k=1}^{h d_v} C_{tk} W^O_{kc} = \sum_{i=1}^{h}\sum_{j=1}^{d_v} (H_i)_{tj} (W_i^O)_{jc} = \left(\sum_{i=1}^h H_i W_i^O\right)_{tc}
$$

Terbukti. (Diverifikasi numerik pada §7.5.)

**(b)** Jika $W_i^Q=W^Q$ dan $W_i^K=W^K$ untuk semua $i$, maka $A_i = A$ identik untuk semua head. Karena itu

$$
\mathrm{MHA}(X)=\sum_i A X W_i^V W_i^O = A X \underbrace{\left(\sum_i W_i^V W_i^O\right)}_{W^{VO}_{\text{eff}} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}}
$$

yaitu **satu** distribusi attention dengan matriks value–output efektif $W^{VO}_{\text{eff}}=\sum_i W_i^V W_i^O$. Seluruh keuntungan multi-head hilang.

**Implikasi inisialisasi:** inisialisasi harus **memecah simetri** antar head (mis. inisialisasi acak independen per blok). Menginisialisasi semua head dengan nilai identik membuat gradien simetris dan head tetap redundan sepanjang training.

### Jawaban Soal 3

**(a)** $P_{\text{MHA}} = 4 \times 768^2 = 4 \times 589{,}824 = \mathbf{2{,}359{,}296}$ per layer.
Total 12 layer: $12 \times 2{,}359{,}296 = \mathbf{28{,}311{,}552}$.

**(b)** $P_{\text{FFN}} = 2 \times 768 \times 3072 = \mathbf{4{,}718{,}592}$ per layer.
Rasio $= \dfrac{2{,}359{,}296}{2{,}359{,}296+4{,}718{,}592} = \dfrac{1}{3} \approx \mathbf{33{,}3\%}$ (MHA : FFN = 1 : 2).

**(c)** MHA ($h_{kv}=12$, $d_{\text{head}}=64$, $b=2$ byte):

$$
2 \times 12 \times 1024 \times 12 \times 64 \times 2 = 37{,}748{,}736\ \text{B} = \frac{37{,}748{,}736}{1{,}048{,}576} = \mathbf{36\ \text{MiB}}
$$

GQA ($h_{kv}=4$): $2 \times 12 \times 1024 \times 4 \times 64 \times 2 = 12{,}582{,}912$ B $= \mathbf{12\ \text{MiB}}$.
Faktor penghematan $= 12/4 = \mathbf{3\times}$, karena hanya $h_{kv}$ yang berubah pada (E14).

### Jawaban Soal 4

**(a) Dengan penskalaan.** Skor mentah: $q\cdot k_1 = 2$, $q\cdot k_2 = 0$, $q\cdot k_3 = 4$. Dibagi $\sqrt{2}=1{,}414214$: $[1{,}4142;\ 0;\ 2{,}8284]$.
Eksponensial: $[4{,}1133;\ 1{,}0000;\ 16{,}9188]$, jumlah $=22{,}0321$.

$$
a = [0{,}1867;\ 0{,}0454;\ 0{,}7679]
$$
$$
\text{output} = 0{,}1867[1,0]+0{,}0454[0,1]+0{,}7679[1,1] = [0{,}9546;\ 0{,}8133]
$$

**(b) Tanpa penskalaan.** $\exp([2,0,4]) = [7{,}3891;\ 1{,}0000;\ 54{,}5982]$, jumlah $=62{,}9872$.

$$
a' = [0{,}1173;\ 0{,}0159;\ 0{,}8668], \qquad \text{output}' = [0{,}9841;\ 0{,}8827]
$$

**(c)** Tanpa penskalaan, bobot maksimum naik dari $0{,}7679$ ke $0{,}8668$ — distribusi lebih tajam dan lebih mendekati one-hot. Sesuai (E13), varians skor mentah tumbuh sebesar $d_k$; pada $d_k$ besar (64 atau 128) efek ini jauh lebih ekstrem, softmax masuk daerah saturasi, Jacobian $\operatorname{diag}(a)-aa^{\top}$ mendekati nol, dan gradien menghilang. Penskalaan menjaga varians skor $\approx 1$ sehingga training stabil.[^vaswani2017]

### Jawaban Soal 5

**Kesalahan 1 — bentuk/semantik tensor.** Skor berbentuk $(b,h,n_q,n_k)$. Normalisasi sepanjang $h$ membuat bobot untuk satu pasangan (query, key) berjumlah 1 **antar head**, sehingga tiap baris $A_i[t,:]$ **tidak lagi** berjumlah 1. Padahal kunci attention adalah row-stochasticity sepanjang key.

**Kesalahan 2 — hilangnya sifat kombinasi konveks.** Output $\mathrm{head}_i = A_i V_i$ tidak lagi merupakan rata-rata berbobot value; skalanya bisa menyusut drastis (kira-kira $1/h$) dan bergantung pada head lain. Ini merusak asumsi skala yang menstabilkan residual stream dan layer normalization.

**Kesalahan 3 — rusaknya independensi head.** Gradien satu head menjadi terkopel ke head lain melalui normalisasi, menghilangkan justru properti yang menjadi alasan keberadaan MHA: $h$ distribusi independen pada subruang berbeda. Selain itu, "kompetisi antar head" sudah diakomodasi secara *learned* oleh $W^O$, bukan oleh softmax.

**Cara yang benar untuk causal masking:**
1. Bentuk $M \in \{0,-\infty\}^{n_q \times n_k}$ dengan $M_{tj}=-\infty$ bila $j>t$ (matriks segitiga atas).
2. *Broadcast* ke semua head dan batch: bentuk $(1,1,n_q,n_k)$.
3. Tambahkan **sebelum** softmax: $S_i \leftarrow Q_iK_i^{\top}/\sqrt{d_k} + M$.
4. Softmax pada `dim=-1` (key). Hasilnya $A_i[t,j]=0$ untuk $j>t$, dan tiap baris tetap berjumlah 1.
5. Gabungkan dengan padding mask (logical OR) dan pastikan tidak ada baris yang seluruhnya ter-mask.

---

## Catatan Kepatuhan OKF dan Obsidian

> [!check] Yang diverifikasi terhadap spesifikasi
> Dokumen ini mengikuti **OKF v0.3** sebagaimana dipublikasikan pada repositori `open-knowledge-format/open-knowledge-format` (`SPEC.md`).[^okfspec]
> - **Frontmatter:** `type` adalah satu-satunya kunci wajib; dokumen ini memakai `type: Reference` (nilai type tidak diregistrasi secara terpusat, konsumen wajib menerima type tak dikenal).
> - **Kunci opsional standar:** `title`, `description`, `tags`, `status: stable` (nilai sah: `draft | stable | deprecated`), `generated` dengan `by` mengikuti konvensi actor `<scheme>:<id>` dan `at` dalam RFC 3339.
> - **Provenance:** `sources[]` dengan `resource` (wajib per entri) dan `id` stabil; atribusi per klaim memakai **footnote berlabel `sources[].id`**, bukan indeks posisi.
> - **Tautan:** memakai standard Markdown links; target relatif resolving dari direktori file, target berawalan `/` dari bundle root. Broken links sah menurut spesifikasi.
> - **Reserved filenames:** `index.md` dan `log.md` **tidak** dipakai sebagai nama concept; contoh strukturnya ditampilkan di bawah.
> - **Body:** OKF tidak mewajibkan section body apa pun; `# Schema`, `# Examples`, `# Computation` hanyalah konvensi. Struktur 11 bagian di dokumen ini adalah pilihan pedagogis, bukan persyaratan OKF.

> [!warning] Keterbatasan yang dinyatakan secara eksplisit (tidak dikarang)
> 1. **WikiLinks bukan link OKF.** Spesifikasi menyatakan hanya text link dan reference-style link yang dihitung sebagai link; `[[wikilinks]]` **bukan** link dalam OKF. Karena itu navigasi utama dokumen memakai Markdown links; bentuk WikiLink disebut hanya sebagai bantuan Obsidian.
> 2. **Tidak ada `verified`.** Tidak ada peristiwa verifikasi manusia/proses yang benar-benar terjadi terhadap keseluruhan dokumen, sehingga kunci `verified` sengaja **dikosongkan/diabaikan** — mengisinya akan memalsukan trust tier. Contoh numerik pada §7 memang dieksekusi dengan NumPy dan dapat direproduksi, tetapi itu bukan verifikasi seluruh isi terhadap sumber.
> 3. **Tidak ada `stale_after`.** Spesifikasi melarang mengarang tanggal review; karena tidak ada jadwal review yang diketahui, kunci ini dihilangkan.
> 4. **Sinyal kredibilitas tidak diisi.** `usage_count`, `usage_window`, dan `last_modified` pada `sources` dihilangkan karena tidak diukur, bukan karena diabaikan.
> 5. **`okf_version` bukan milik concept.** Kunci tersebut hanya berlaku pada frontmatter `index.md` di root bundle (§8.1), sehingga tidak dicantumkan pada frontmatter dokumen ini.
> 6. **Mermaid, LaTeX, dan callout bukan bagian dari spesifikasi OKF.** Ketiganya adalah Markdown bebas yang diizinkan di body; konsumen OKF non-Obsidian akan memperlakukannya sebagai code block/teks biasa. Callout `> [!note]` tetap valid sebagai blockquote Markdown standar.
> 7. **Penamaan file bukan mandat spesifikasi.** Pola `lowercase-hyphen` dan struktur direktori bab adalah pilihan produser; OKF hanya menetapkan nama reserved, case-sensitivity, dan percent-encoding.

### Contoh struktur bundle (ilustrasi, bukan bagian dari concept ini)

```text
transformer-knowledge/
├── index.md                 # bundle metadata + progressive disclosure
├── log.md                   # riwayat perubahan (tanpa frontmatter)
└── chapters/
    └── multi-head-attention/
        ├── index.md
        ├── multi-head-attention-equation.md   <-- dokumen ini
        ├── scaled-dot-product-attention.md
        └── kv-cache-and-gqa.md
```

`index.md` root bundle:

```markdown
---
okf_version: "0.3"
title: Transformer Knowledge Bundle
description: Konsep, persamaan, dan perhitungan Attention pada arsitektur Transformer.
license: CC-BY-4.0
---

# Chapters

* [Multi-Head Attention](chapters/multi-head-attention/index.md) - persamaan, mekanisme, dan efisiensi multi-head attention.
```

`chapters/multi-head-attention/index.md` (tanpa frontmatter):

```markdown
# Multi-Head Attention

* [Multi-Head Attention Equation](multi-head-attention-equation.md) - Formulasi matematis, mekanisme tensor, dan contoh numerik persamaan Multi-Head Attention pada arsitektur Transformer.
* [Scaled Dot-Product Attention](scaled-dot-product-attention.md) - prasyarat langsung: mesin attention per head.
```

`log.md` (tanpa frontmatter, tanggal ISO 8601, terbaru di atas):

```markdown
# Directory Update Log

## 2027-01-01
* **Creation**: Menulis concept Multi-Head Attention Equation beserta contoh numerik terverifikasi NumPy.
```

---

## Referensi

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS 2017. https://arxiv.org/abs/1706.03762 — sumber §3.2.1–3.2.3, Tabel 1 & Tabel 3.
2. Bahdanau, D., Cho, K., & Bengio, Y. (2014). *Neural Machine Translation by Jointly Learning to Align and Translate*. https://arxiv.org/abs/1409.0473
3. Bhojanapalli, S., Yun, C., Rawat, A. S., Reddi, S. J., & Kumar, S. (2020). *Low-Rank Bottleneck in Multi-head Attention Models*. ICML 2020. https://arxiv.org/abs/2002.07028
4. Michel, P., Levy, O., & Neubig, G. (2019). *Are Sixteen Heads Really Better than One?* NeurIPS 2019. https://arxiv.org/abs/1905.10650
5. Voita, E., Talbot, D., Moiseev, F., Sennrich, R., & Titov, I. (2019). *Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned*. ACL 2019. https://arxiv.org/abs/1905.09418
6. Shazeer, N. (2019). *Fast Transformer Decoding: One Write-Head is All You Need*. https://arxiv.org/abs/1911.02150
7. Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. EMNLP 2023. https://arxiv.org/abs/2305.13245
8. Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. NeurIPS 2022. https://arxiv.org/abs/2205.14135
9. Elhage, N., et al. (2021). *A Mathematical Framework for Transformer Circuits*. Anthropic / Transformer Circuits Thread. https://transformer-circuits.pub/2021/framework/index.html
10. Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. https://arxiv.org/abs/2104.09864
11. Press, O., Smith, N. A., & Lewis, M. (2021). *Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation*. https://arxiv.org/abs/2108.12409
12. PyTorch Documentation. *torch.nn.MultiheadAttention*. https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html
13. Open Knowledge Format. *SPEC.md, Version 0.3*. https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md

[^vaswani2017]: Vaswani et al. (2017), *Attention Is All You Need* — https://arxiv.org/abs/1706.03762
[^bahdanau2014]: Bahdanau, Cho & Bengio (2014), *Neural Machine Translation by Jointly Learning to Align and Translate* — https://arxiv.org/abs/1409.0473
[^bhojanapalli2020]: Bhojanapalli et al. (2020), *Low-Rank Bottleneck in Multi-head Attention Models* — https://arxiv.org/abs/2002.07028
[^michel2019]: Michel, Levy & Neubig (2019), *Are Sixteen Heads Really Better than One?* — https://arxiv.org/abs/1905.10650
[^voita2019]: Voita et al. (2019), *Analyzing Multi-Head Self-Attention* — https://arxiv.org/abs/1905.09418
[^shazeer2019]: Shazeer (2019), *Fast Transformer Decoding: One Write-Head is All You Need* — https://arxiv.org/abs/1911.02150
[^ainslie2023]: Ainslie et al. (2023), *GQA* — https://arxiv.org/abs/2305.13245
[^dao2022]: Dao et al. (2022), *FlashAttention* — https://arxiv.org/abs/2205.14135
[^elhage2021]: Elhage et al. (2021), *A Mathematical Framework for Transformer Circuits* — https://transformer-circuits.pub/2021/framework/index.html
[^su2021]: Su et al. (2021), *RoFormer* — https://arxiv.org/abs/2104.09864
[^press2021]: Press, Smith & Lewis (2021), *ALiBi* — https://arxiv.org/abs/2108.12409
[^pytorchmha]: PyTorch Documentation, *torch.nn.MultiheadAttention* — https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html
[^okfspec]: Open Knowledge Format, *SPEC.md v0.3* — https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md