---
id: okf:concept:transformer-llm:transformer-architecture:introduction-to-transformer:konsep-attention-based-architecture
title: Konsep Attention-Based Architecture
description: Materi belajar mandiri tentang attention mechanism dan arsitektur berbasis attention sebagai pengantar Transformer.
type: Learning Material
tags: [artificial-intelligence, deep-learning, transformer, attention]
status: draft
generated: { by: "claude/sonnet-5-6", at: "2026-12-27" }
sources:
  - id: seq2seq
    resource: https://arxiv.org/abs/1409.3215
    title: Sequence to Sequence Learning with Neural Networks
  - id: cho
    resource: https://arxiv.org/abs/1406.1078
    title: Learning Phrase Representations using RNN Encoder-Decoder
  - id: bahdanau
    resource: https://arxiv.org/abs/1409.0473
    title: Neural Machine Translation by Jointly Learning to Align and Translate
  - id: luong
    resource: https://arxiv.org/abs/1508.04025
    title: Effective Approaches to Attention-based Neural Machine Translation
  - id: vaswani
    resource: https://arxiv.org/abs/1706.03762
    title: Attention Is All You Need
  - id: resnet
    resource: https://arxiv.org/abs/1512.03385
    title: Deep Residual Learning for Image Recognition
  - id: layernorm
    resource: https://arxiv.org/abs/1607.06450
    title: Layer Normalization
  - id: prenorm
    resource: https://arxiv.org/abs/2002.04745
    title: On Layer Normalization in the Transformer Architecture
  - id: bert
    resource: https://arxiv.org/abs/1810.04805
    title: "BERT: Pre-training of Deep Bidirectional Transformers"
  - id: vit
    resource: https://arxiv.org/abs/2010.11929
    title: "An Image is Worth 16x16 Words"
  - id: rope
    resource: https://arxiv.org/abs/2104.09864
    title: "RoFormer: Enhanced Transformer with Rotary Position Embedding"
  - id: flash
    resource: https://arxiv.org/abs/2205.14135
    title: "FlashAttention: Fast and Memory-Efficient Exact Attention"
  - id: jain
    resource: https://arxiv.org/abs/1902.10186
    title: Attention is not Explanation
  - id: wiegreffe
    resource: https://arxiv.org/abs/1908.04626
    title: Attention is not not Explanation
  - id: d2l
    resource: https://d2l.ai/
    title: Dive into Deep Learning
  - id: okf
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: Open Knowledge Format Specification v0.3
---


# Konsep Attention-Based Architecture

**Bab:** Introduction to Transformer

> [!abstract] Tujuan pembelajaran
> Setelah mempelajari materi ini, pembaca mampu:
> 1. menjelaskan masalah yang melatarbelakangi attention;
> 2. menghitung scaled dot-product attention secara manual;
> 3. membedakan self-attention, cross-attention, dan causal attention;
> 4. menjelaskan susunan komponen arsitektur Transformer;
> 5. menilai keterbatasan arsitektur berbasis attention.

**Peta materi:** 1 Prasyarat, 2 Masalah dan motivasi, 3 Definisi, 4 Penjelasan teknis, 5 Formulasi matematis, 6 Diagram arsitektur, 7 Contoh numerik, 8 Ringkasan, 9 Cheatsheet, 10 Asesmen, 11 Jawaban.

---

## 1. Pengetahuan Prasyarat dan Fundamental

### 1.1 Representasi data sebagai vektor

Komputer tidak memproses kata secara langsung. Teks dipecah menjadi **token** (kata, potongan kata, atau karakter). Setiap token diberi nomor, lalu nomor tersebut dipetakan ke sebuah vektor yang dapat dipelajari, disebut **embedding**.

Untuk kalimat dengan $n$ token dan dimensi embedding $d$, seluruh kalimat menjadi matriks $X \in \mathbb{R}^{n \times d}$: satu baris untuk satu token.

**Kaitan dengan topik:** attention menerima matriks ini dan menghasilkan matriks baru yang setiap barisnya sudah mengandung informasi konteks.

### 1.2 Aljabar linear

**Dot product** mengukur kesearahan dua vektor, dipengaruhi juga oleh panjangnya:

$$
a \cdot b = \sum_{i=1}^{d} a_i b_i = \lVert a \rVert \, \lVert b \rVert \cos\theta
$$

**Perkalian matriks** $AB$ terdefinisi bila jumlah kolom $A$ sama dengan jumlah baris $B$. Hasil $A_{m \times k} B_{k \times n}$ berukuran $m \times n$. Elemen $(i,j)$ adalah dot product baris ke-$i$ dari $A$ dengan kolom ke-$j$ dari $B$.

**Linear projection** $y = xW$ memindahkan vektor ke ruang representasi lain. Isi $W$ dipelajari saat training. Materi ini memakai konvensi vektor baris.

### 1.3 Probabilitas dan softmax

Fungsi **softmax** mengubah sekumpulan skor real $z$ menjadi bobot positif yang berjumlah 1:

$$
\operatorname{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{n} e^{z_j}}
$$

Selisih skor yang besar menghasilkan distribusi yang tajam (hampir one-hot). Selisih kecil menghasilkan distribusi yang hampir rata.

### 1.4 Neural network dan training

- **Feed-forward network (FFN):** lapisan linear yang diselingi fungsi aktivasi non-linear.
- **Loss function:** ukuran kesalahan prediksi.
- **Backpropagation:** perhitungan gradien loss terhadap setiap parameter.
- **Gradient descent:** pembaruan parameter ke arah yang menurunkan loss.

### 1.5 Recurrent Neural Network (RNN)

RNN membaca urutan satu per satu dan menyimpan ringkasannya dalam **hidden state**:

$$
h_t = \tanh(x_t W_x + h_{t-1} W_h + b)
$$

Dibaca: "h-t sama dengan tanh dari x-t kali W-x ditambah h-t-minus-satu kali W-h ditambah b." Di sini $x_t$ adalah input pada langkah $t$, $h_{t-1}$ state sebelumnya, $W_x$ dan $W_h$ matriks bobot, serta $b$ bias. LSTM dan GRU adalah varian RNN dengan mekanisme gate untuk mempertahankan informasi lebih lama.

```mermaid
flowchart LR
    A["Token dan embedding"] --> D["Attention"]
    B["Dot product dan matriks"] --> D
    C["Softmax"] --> D
    E["RNN dan Seq2Seq"] --> F["Motivasi attention"]
    F --> D
    D --> G["Transformer"]
```

**Cara membaca:** tiga fondasi di kiri membentuk perhitungan attention. RNN dan Seq2Seq menjelaskan mengapa attention dibutuhkan.

---

## 2. Rumusan Masalah dan Motivasi

### 2.1 Masalah dasar: konteks

Makna token bergantung pada token lain. Pada kalimat "Dia menyimpan uang di bank" dan "Perahu merapat ke bank sungai", kata "bank" berbeda makna. Model memerlukan cara untuk memilih informasi konteks yang relevan, termasuk yang letaknya jauh.

### 2.2 Fixed-length context vector pada Seq2Seq

Arsitektur encoder-decoder berbasis RNN[^cho][^seq2seq] memampatkan seluruh kalimat sumber menjadi satu vektor berukuran tetap, umumnya hidden state terakhir:

$$
c = h_T
$$

Vektor $c$ harus memuat semua informasi, baik kalimatnya 5 token maupun 80 token. Inilah **information bottleneck**.

```mermaid
flowchart LR
    subgraph ENC["Encoder RNN"]
        x1["x1"] --> h1["h1"]
        x2["x2"] --> h2["h2"]
        x3["x3"] --> h3["h3"]
        h1 --> h2 --> h3
    end
    h3 --> c["Satu context vector c"]
    c --> s1["Decoder s1"] --> s2["Decoder s2"] --> s3["Decoder s3"]
```

**Cara membaca:** semua informasi dari $x_1$ sampai $x_3$ harus melewati satu simpul $c$.

### 2.3 Keterbatasan pendekatan sebelumnya

| Pendekatan | Keterbatasan utama |
| --- | --- |
| RNN vanilla | Vanishing atau exploding gradient; dependensi jarak jauh sulit dipelajari |
| LSTM / GRU | Lebih stabil, tetapi komputasi antar-langkah waktu tetap berurutan |
| Seq2Seq tanpa attention | Informasi dipaksa masuk ke satu vektor berukuran tetap |
| CNN untuk urutan | Receptive field terbatas; jarak jauh memerlukan banyak layer atau dilation |

### 2.4 Gagasan solusi

1. **Attention pada RNN** (Bahdanau dkk.): decoder boleh melihat **semua** hidden state encoder, dengan bobot yang berbeda pada setiap langkah output.[^bahdanau]
2. **Transformer** (Vaswani dkk., 2017): recurrence dan convolution dihilangkan; interaksi antar-token dibangun terutama dengan attention.[^vaswani]

### 2.5 Signifikansi praktis

- Machine translation, summarization, dan question answering.
- Large Language Model (LLM) untuk percakapan dan pembuatan kode.
- Encoder untuk klasifikasi dan pencarian informasi, misalnya BERT.[^bert]
- Computer vision, misalnya Vision Transformer (ViT) yang memperlakukan patch gambar sebagai token.[^vit]
- Pemrosesan audio dan model multimodal.

---

## 3. Definisi dan Konsep Inti

**Attention mechanism** adalah fungsi yang memetakan sebuah query dan sekumpulan pasangan key-value ke sebuah output. Output berupa jumlah berbobot dari value, dengan bobot ditentukan oleh kecocokan antara query dan key.[^vaswani]

**Attention-based architecture** adalah arsitektur neural network yang menjadikan attention sebagai mekanisme utama untuk mempertukarkan informasi antar-elemen input. Transformer adalah contoh paling berpengaruh.

| Istilah | Definisi | Analogi perpustakaan |
| --- | --- | --- |
| Query ($Q$) | Representasi "apa yang dicari" | Pertanyaan pengunjung |
| Key ($K$) | Representasi untuk dicocokkan dengan query | Label katalog buku |
| Value ($V$) | Informasi yang diambil | Isi buku |
| Attention score | Skor kecocokan sebelum dinormalisasi | Tingkat kesesuaian label |
| Attention weight | Skor setelah softmax | Porsi perhatian tiap buku |
| Head | Satu fungsi attention dengan proyeksinya sendiri | Satu sudut pandang pencarian |

> [!note] Batas analogi
> Perpustakaan biasanya memberikan buku tertentu (**hard lookup**). Attention mengambil **campuran** semua value sesuai bobotnya (**soft lookup**), sehingga dapat diturunkan (differentiable).

### 3.1 Jenis attention berdasarkan sumber

| Jenis | Asal $Q$ | Asal $K$ dan $V$ | Fungsi |
| --- | --- | --- | --- |
| Self-attention | Urutan $X$ | Urutan $X$ | Konteks di dalam satu urutan |
| Causal (masked) self-attention | Urutan $X$ | Urutan $X$, hanya posisi saat ini dan sebelumnya | Generasi autoregressive |
| Cross-attention | Decoder | Output encoder | Menghubungkan dua urutan |

### 3.2 Konsep yang sering tertukar

- **Attention dan Transformer:** attention adalah mekanisme; Transformer adalah arsitektur yang juga memakai FFN, residual connection, normalization, dan informasi posisi.
- **Self-attention dan attention:** self-attention adalah kasus khusus ketika $Q$, $K$, dan $V$ berasal dari urutan yang sama.
- **Weight attention dan parameter model:** $W^Q$, $W^K$, $W^V$ adalah parameter yang dipelajari dan tetap saat inference. Attention weight $A$ dihitung ulang untuk setiap input.
- **Multi-head dan multi-layer:** head bekerja paralel dalam satu layer; layer disusun berurutan.
- **Attention weight dan penjelasan model:** bobot besar tidak otomatis berarti token tersebut menyebabkan keputusan model. Hal ini diperdebatkan dalam literatur.[^jain][^wiegreffe]

---

## 4. Penjelasan Teknis Terperinci

### 4.1 Intuisi: rata-rata berbobot

Representasi baru sebuah token adalah campuran informasi dari token-token lain. Token yang lebih relevan mendapat porsi lebih besar. Relevansi tidak ditulis secara manual, melainkan dipelajari dari data.

### 4.2 Cikal bakal: attention pada encoder-decoder

Pada Bahdanau attention, context vector dihitung ulang untuk setiap langkah output $t$.[^bahdanau] Luong dkk. kemudian mempelajari beberapa fungsi skor yang lebih sederhana, termasuk bentuk dot product.[^luong] Perumusannya ada di bagian 5.1.

### 4.3 Scaled dot-product attention, langkah demi langkah

1. **Proyeksi:** bentuk $Q$, $K$, dan $V$ dari input.
2. **Skor:** hitung dot product setiap query dengan setiap key.
3. **Scaling:** bagi skor dengan $\sqrt{d_k}$.
4. **Masking (opsional):** larang posisi tertentu.
5. **Normalisasi:** terapkan softmax per baris.
6. **Agregasi:** jumlahkan value sesuai bobot.

```mermaid
flowchart TD
    X["Input X"] --> Q["Q = X W_Q"]
    X --> K["K = X W_K"]
    X --> V["V = X W_V"]
    Q --> S["Skor S = Q K transpose"]
    K --> S
    S --> SC["Bagi akar d_k"]
    SC --> M["Mask opsional"]
    M --> SM["Softmax per baris"]
    SM --> A["Bobot A"]
    A --> Z["Output Z = A V"]
    V --> Z
```

**Cara membaca:** $Q$ dan $K$ menentukan **seberapa banyak** informasi diambil. $V$ menentukan **apa** yang diambil.

### 4.4 Multi-head attention

Satu head hanya menghasilkan satu pola pembobotan per token. **Multi-head attention** menjalankan $h$ attention secara paralel, masing-masing dengan proyeksi sendiri, sehingga model dapat menangkap beberapa jenis hubungan sekaligus.[^vaswani] Contoh seperti "head sintaksis" atau "head rujukan" hanyalah ilustrasi; spesialisasi tiap head tidak dijamin.

```mermaid
flowchart TD
    X["Input X"] --> H1["Head 1"]
    X --> H2["Head 2"]
    X --> Hh["Head h"]
    H1 --> C["Concatenate"]
    H2 --> C
    Hh --> C
    C --> O["Proyeksi output W_O"]
    O --> Z["Output"]
```

**Cara membaca:** setiap head menerima input yang sama, menghitung attention secara independen, lalu hasilnya digabung dan dicampur oleh $W^O$.

### 4.5 Positional information

Self-attention tanpa informasi posisi dan tanpa mask bersifat **permutation equivariant**: jika urutan token diacak, output ikut teracak dengan cara yang sama, tetapi isinya tidak berubah. Karena urutan penting dalam bahasa, informasi posisi ditambahkan. Pilihannya antara lain:

- **Sinusoidal positional encoding** (Transformer asli).[^vaswani]
- **Learned positional embedding**, misalnya pada BERT.[^bert]
- **Rotary Position Embedding (RoPE)**, yang memutar query dan key sesuai posisi.[^rope]

### 4.6 Komponen pendukung dalam Transformer block

| Komponen | Cara kerja | Alasan diperlukan |
| --- | --- | --- |
| Multi-head attention | Mencampur informasi **antar-token** | Membangun konteks |
| Position-wise FFN | Memproses **tiap token** secara terpisah dengan bobot yang sama | Menambah transformasi non-linear |
| Residual connection | Menambahkan input ke output sublayer[^resnet] | Memperlancar aliran gradien |
| Layer normalization | Menormalkan fitur tiap token[^layernorm] | Menstabilkan training |
| Dropout | Menonaktifkan sebagian aktivasi saat training | Regularisasi |

Transformer asli memakai **post-norm**, yaitu normalisasi setelah penjumlahan residual. Banyak model kemudian memakai **pre-norm**, yaitu normalisasi sebelum sublayer, yang cenderung lebih mudah dilatih.[^prenorm]

### 4.7 Tiga keluarga arsitektur

| Keluarga | Attention yang dipakai | Contoh | Penggunaan umum |
| --- | --- | --- | --- |
| Encoder-only | Self-attention dua arah | BERT, ViT | Klasifikasi, retrieval |
| Decoder-only | Causal self-attention | Keluarga GPT | Generasi teks dan kode |
| Encoder-decoder | Self, causal, dan cross-attention | Transformer asli, T5 | Translation, summarization |

### 4.8 Asumsi, kelebihan, dan keterbatasan

**Asumsi kerja:**
- Relevansi antar-elemen dapat direpresentasikan melalui fungsi kecocokan pada ruang vektor yang dipelajari.
- Tersedia data dan komputasi yang cukup untuk mempelajari proyeksinya.

**Kelebihan:**
- Setiap pasangan token dapat berinteraksi langsung dalam satu layer.
- Komputasi training dapat diparalelkan antar-posisi.
- Fleksibel untuk teks, gambar, dan audio.

**Keterbatasan:**
- Biaya waktu dan memori full attention tumbuh kuadratik terhadap panjang urutan.
- Urutan harus disediakan lewat mekanisme posisi.
- Inductive bias lebih lemah daripada CNN untuk gambar; ViT diuntungkan oleh pre-training skala besar.[^vit]
- Generasi pada decoder tetap berlangsung token demi token.
- Attention weight tidak cukup sebagai penjelasan kausal.

Perbandingan untuk panjang urutan $n$, dimensi $d$, dan ukuran kernel $k$:[^vaswani]

| Jenis layer | Kompleksitas | Operasi berurutan | Panjang jalur maksimum |
| --- | --- | --- | --- |
| Self-attention | $O(n^2 d)$ | $O(1)$ | $O(1)$ |
| Recurrent | $O(n d^2)$ | $O(n)$ | $O(n)$ |
| Convolutional | $O(k n d^2)$ | $O(1)$ | $O(\log_k n)$ |

> [!tip] Optimasi implementasi
> **FlashAttention** menghitung exact attention dengan akses memori yang lebih efisien, sehingga kebutuhan memori tambahan menjadi linear terhadap panjang urutan. Jumlah operasi aritmetikanya tetap kuadratik.[^flash]

---

## 5. Formulasi Matematis

### 5.1 Additive attention (Bahdanau)

$$
e_{ti} = v_a^{\top} \tanh(W_a s_{t-1} + U_a h_i), \qquad
\alpha_{ti} = \frac{\exp(e_{ti})}{\sum_{j=1}^{T} \exp(e_{tj})}, \qquad
c_t = \sum_{i=1}^{T} \alpha_{ti} h_i
$$

Persamaan ini mengikuti konvensi vektor kolom pada paper asli.[^bahdanau]

| Simbol | Arti |
| --- | --- |
| $s_{t-1}$ | Hidden state decoder sebelumnya |
| $h_i$ | Representasi (annotation) encoder pada posisi $i$ |
| $W_a, U_a, v_a$ | Parameter yang dipelajari |
| $e_{ti}$ | Skor kecocokan output $t$ dengan input $i$ |
| $\alpha_{ti}$ | Attention weight |
| $c_t$ | Context vector untuk langkah $t$ |
| $T$ | Panjang urutan sumber |

- **Cara membaca:** "c-t adalah jumlah untuk i dari satu sampai T dari alpha-t-i kali h-i."
- **Hubungan:** skor lebih tinggi menghasilkan $\alpha$ lebih besar, sehingga $h_i$ lebih dominan dalam $c_t$.
- **Intuisi:** decoder melakukan *soft alignment* ke posisi sumber.
- **Syarat:** $T \ge 1$, dimensi parameter konsisten, dan posisi padding perlu di-mask.
- **Peran:** menghilangkan ketergantungan pada satu context vector tetap.

### 5.2 Proyeksi query, key, dan value

$$
Q = X_q W^Q, \qquad K = X_{kv} W^K, \qquad V = X_{kv} W^V
$$

| Simbol | Ukuran | Arti |
| --- | --- | --- |
| $X_q$ | $n_q \times d_{model}$ | Input sumber query |
| $X_{kv}$ | $n_k \times d_{model}$ | Input sumber key dan value |
| $W^Q, W^K$ | $d_{model} \times d_k$ | Proyeksi query dan key |
| $W^V$ | $d_{model} \times d_v$ | Proyeksi value |
| $Q, K, V$ | $n_q \times d_k$, $n_k \times d_k$, $n_k \times d_v$ | Hasil proyeksi |

- **Cara membaca:** "Q sama dengan X-q kali W-Q", demikian pula $K$ dan $V$.
- **Intuisi:** satu token memainkan tiga peran berbeda.
- **Syarat:** $X_q = X_{kv}$ untuk self-attention. Untuk cross-attention, $X_q$ berasal dari decoder dan $X_{kv}$ dari encoder.
- **Peran:** menyediakan ruang yang dapat dipelajari untuk mengukur relevansi.

### 5.3 Scaled dot-product attention

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d_k}}\right) V
$$

| Simbol | Arti |
| --- | --- |
| $K^{\top}$ | Transpose dari $K$ |
| $QK^{\top}$ | Matriks skor berukuran $n_q \times n_k$ |
| $d_k$ | Dimensi key dan query |
| $\operatorname{softmax}$ | Normalisasi **per baris** |

- **Cara membaca:** "Attention dari Q, K, V sama dengan softmax dari Q kali K-transpose dibagi akar d-k, lalu dikalikan V."
- **Hubungan:** $A_{ij}$ naik bila $q_i \cdot k_j$ naik relatif terhadap key lain. Setiap baris $A$ berjumlah 1.
- **Intuisi:** setiap output adalah *convex combination* dari value.
- **Syarat:** dimensi query sama dengan dimensi key; setiap baris memiliki minimal satu posisi yang tidak di-mask.
- **Peran:** inti perhitungan Transformer.[^vaswani]

### 5.4 Mengapa dibagi akar $d_k$

Asumsikan komponen $q_i$ dan $k_i$ saling independen dengan mean 0 dan variance 1. Maka:

$$
\mathbb{E}[q \cdot k] = 0, \qquad \operatorname{Var}(q \cdot k) = \sum_{i=1}^{d_k} \operatorname{Var}(q_i k_i) = d_k
$$

sehingga

$$
\operatorname{Var}\!\left(\frac{q \cdot k}{\sqrt{d_k}}\right) = 1
$$

- **Simbol:** $\mathbb{E}$ adalah nilai harapan, $\operatorname{Var}$ variance, dan $q_i, k_i$ komponen ke-$i$.
- **Cara membaca:** "variance dari q dot k dibagi akar d-k sama dengan satu."
- **Intuisi:** tanpa scaling, simpangan baku skor tumbuh sebesar $\sqrt{d_k}$. Softmax menjadi sangat tajam dan gradiennya mengecil.
- **Syarat:** hasil ini bergantung pada asumsi statistik di atas. Pada model terlatih asumsi tersebut tidak harus berlaku persis.

### 5.5 Masked attention

$$
A = \operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}} + M\right), \qquad
M_{ij} = \begin{cases} 0, & \text{jika posisi } j \text{ boleh dilihat oleh } i \\ -\infty, & \text{jika tidak} \end{cases}
$$

- **Simbol:** $M$ adalah matriks mask seukuran matriks skor; $A$ matriks bobot.
- **Cara membaca:** "A sama dengan softmax dari skor berskala ditambah M."
- **Intuisi:** $e^{-\infty} = 0$, sehingga posisi terlarang mendapat bobot nol.
- **Syarat:** causal mask mengizinkan $j \le i$. Implementasi numerik sering memakai bilangan negatif sangat besar.
- **Peran:** mencegah decoder melihat token masa depan; mask juga dipakai untuk padding.

### 5.6 Multi-head attention

$$
\operatorname{head}_i = \operatorname{Attention}(X_q W_i^Q,\; X_{kv} W_i^K,\; X_{kv} W_i^V)
$$

$$
\operatorname{MultiHead}(X_q, X_{kv}) = \operatorname{Concat}(\operatorname{head}_1, \ldots, \operatorname{head}_h)\, W^O
$$

| Simbol | Arti |
| --- | --- |
| $h$ | Jumlah head |
| $W_i^Q, W_i^K, W_i^V$ | Proyeksi milik head ke-$i$ |
| $\operatorname{Concat}$ | Penggabungan pada dimensi fitur |
| $W^O \in \mathbb{R}^{h d_v \times d_{model}}$ | Proyeksi output |

- **Cara membaca:** "MultiHead adalah gabungan head satu sampai head h, dikali W-O."
- **Intuisi:** beberapa pencarian paralel dalam subruang berbeda.
- **Syarat:** pilihan umum adalah $d_k = d_v = d_{model}/h$, sehingga $d_{model}$ habis dibagi $h$.
- **Peran:** memperkaya jenis hubungan yang dapat direpresentasikan.

### 5.7 Sinusoidal positional encoding

$$
PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{model}}}\right), \qquad
PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

- **Simbol:** $pos$ adalah posisi token (mulai 0), $i$ indeks pasangan dimensi, $d_{model}$ dimensi model.
- **Cara membaca:** "PE pada posisi pos dimensi genap adalah sinus dari pos dibagi sepuluh ribu pangkat dua-i per d-model"; dimensi ganjil memakai cosinus.
- **Intuisi:** setiap dimensi berosilasi dengan frekuensi berbeda, membentuk "sidik jari" posisi.
- **Syarat:** rumus berpasangan ini mengasumsikan $d_{model}$ genap.
- **Peran:** input layer pertama menjadi $X = E + PE$, dengan $E$ matriks token embedding. Transformer asli juga mengalikan embedding dengan $\sqrt{d_{model}}$.[^vaswani]

### 5.8 FFN, residual connection, dan layer normalization

$$
\operatorname{FFN}(x) = \max(0,\; x W_1 + b_1) W_2 + b_2
$$

$$
y = \operatorname{LayerNorm}(x + \operatorname{Sublayer}(x))
$$

$$
\operatorname{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
$$

| Simbol | Arti |
| --- | --- |
| $x, y$ | Vektor input dan output untuk satu token |
| $W_1, W_2, b_1, b_2$ | Bobot dan bias FFN |
| $\max(0, \cdot)$ | Aktivasi ReLU per elemen |
| $\operatorname{Sublayer}$ | Attention atau FFN |
| $\mu, \sigma^2$ | Mean dan variance fitur pada satu token |
| $\gamma, \beta$ | Parameter skala dan geser yang dipelajari |
| $\epsilon$ | Konstanta kecil untuk mencegah pembagian nol |
| $\odot$ | Perkalian per elemen |

- **Cara membaca:** "y adalah LayerNorm dari x ditambah Sublayer x."
- **Intuisi:** sublayer cukup mempelajari **perubahan** terhadap input.
- **Syarat:** $x$ dan $\operatorname{Sublayer}(x)$ harus berdimensi sama. Bentuk di atas adalah post-norm. Pre-norm: $y = x + \operatorname{Sublayer}(\operatorname{LayerNorm}(x))$.
- **Peran:** memungkinkan banyak block ditumpuk secara stabil.

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Arsitektur encoder-decoder Transformer

```mermaid
flowchart TB
    subgraph ENC["Encoder block, diulang N kali"]
        ESA["Multi-head self-attention"] --> EN1["Add and Norm"]
        EN1 --> EFF["Feed-forward"]
        EFF --> EN2["Add and Norm"]
    end
    subgraph DEC["Decoder block, diulang N kali"]
        DSA["Masked self-attention"] --> DN1["Add and Norm"]
        DN1 --> DCA["Cross-attention"]
        DCA --> DN2["Add and Norm"]
        DN2 --> DFF["Feed-forward"]
        DFF --> DN3["Add and Norm"]
    end
    SRC["Source embedding + posisi"] --> ESA
    TGT["Target embedding + posisi, shifted right"] --> DSA
    EN2 -->|"K dan V"| DCA
    DN3 --> OUT["Linear lalu softmax"]
```

**Penjelasan hubungan:**
1. Encoder membangun representasi kontekstual kalimat sumber.
2. Decoder melihat token target sebelumnya melalui masked self-attention.
3. Cross-attention memakai $Q$ dari decoder, serta $K$ dan $V$ dari output encoder terakhir.
4. Lapisan linear dan softmax menghasilkan probabilitas token berikutnya.

Residual connection tidak digambar sebagai garis terpisah; fungsinya diwakili oleh simpul "Add and Norm". Konfigurasi dasar paper asli: $N = 6$, $d_{model} = 512$, $h = 8$, $d_{ff} = 2048$.[^vaswani]

### 6.2 Generasi autoregressive saat inference

```mermaid
sequenceDiagram
    participant U as Input
    participant E as Encoder
    participant D as Decoder
    participant O as Output layer
    U->>E: Token sumber
    E-->>D: Representasi encoder
    loop Sampai token akhir atau batas panjang
        D->>D: Masked self-attention
        D->>D: Cross-attention dan FFN
        D->>O: State posisi terakhir
        O-->>D: Token terpilih
    end
```

**Cara membaca:** encoder cukup dijalankan sekali. Decoder berulang karena setiap token baru menjadi input langkah berikutnya. **KV cache** dapat menyimpan key dan value lama agar tidak dihitung ulang.

Saat **training**, token target yang benar sudah tersedia (*teacher forcing*), sehingga semua posisi dapat dihitung paralel. Causal mask menjaga agar posisi $i$ tidak melihat jawaban setelahnya.

### 6.3 Ilustrasi causal mask

```text
                  key
            saya  suka  kopi
query saya [  V     x     x  ]
      suka [  V     V     x  ]
      kopi [  V     V     V  ]

V = boleh dilihat, x = di-mask
```

---

## 7. Contoh Numerik

Angka berikut adalah **ilustrasi** yang dipilih agar mudah dihitung, bukan bobot model terlatih. Hasil dibulatkan; perhitungan antara memakai presisi lebih tinggi.

### 7.1 Self-attention lengkap

Tiga token: "saya", "suka", "kopi", dengan $d_{model} = d_k = d_v = 2$.

$$
X = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix},\quad
W^Q = \begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix},\quad
W^K = \begin{bmatrix} 2 & 0 \\ 0 & 1 \end{bmatrix},\quad
W^V = \begin{bmatrix} 1 & 1 \\ 0 & 2 \end{bmatrix}
$$

**Langkah 1: proyeksi**

$$
Q = \begin{bmatrix} 1 & 0 \\ 0 & 2 \\ 1 & 2 \end{bmatrix},\quad
K = \begin{bmatrix} 2 & 0 \\ 0 & 1 \\ 2 & 1 \end{bmatrix},\quad
V = \begin{bmatrix} 1 & 1 \\ 0 & 2 \\ 1 & 3 \end{bmatrix}
$$

**Langkah 2: skor**

$$
S = QK^{\top} = \begin{bmatrix} 2 & 0 & 2 \\ 0 & 2 & 2 \\ 2 & 2 & 4 \end{bmatrix}
$$

Contoh: $S_{33} = (1)(2) + (2)(1) = 4$.

**Langkah 3: scaling** dengan $\sqrt{2} \approx 1{,}4142$

$$
\frac{S}{\sqrt{2}} \approx \begin{bmatrix} 1{,}414 & 0 & 1{,}414 \\ 0 & 1{,}414 & 1{,}414 \\ 1{,}414 & 1{,}414 & 2{,}828 \end{bmatrix}
$$

**Langkah 4: softmax per baris**

Baris "saya": $e^{1{,}414} \approx 4{,}113$ dan $e^0 = 1$. Jumlahnya $9{,}227$.

Baris "kopi": $e^{2{,}828} \approx 16{,}919$. Jumlahnya $4{,}113 + 4{,}113 + 16{,}919 = 25{,}145$.

$$
A \approx \begin{bmatrix} 0{,}446 & 0{,}108 & 0{,}446 \\ 0{,}108 & 0{,}446 & 0{,}446 \\ 0{,}164 & 0{,}164 & 0{,}673 \end{bmatrix}
$$

**Langkah 5: agregasi** $Z = AV$

Untuk "kopi":

$$
z_3 \approx 0{,}164\,[1,1] + 0{,}164\,[0,2] + 0{,}673\,[1,3] \approx [0{,}836,\; 2{,}509]
$$

$$
Z \approx \begin{bmatrix} 0{,}892 & 2{,}000 \\ 0{,}554 & 2{,}337 \\ 0{,}836 & 2{,}509 \end{bmatrix}
$$

**Interpretasi:** representasi "kopi" paling banyak mengambil value miliknya sendiri (sekitar 67%), dan sisanya dari dua token lain. Baris-baris $Z$ kini merupakan campuran konteks.

### 7.2 Pengaruh scaling

Untuk baris "kopi" dengan skor mentah $[2, 2, 4]$:

| Kondisi | Bobot |
| --- | --- |
| Dengan scaling | $[0{,}164;\; 0{,}164;\; 0{,}673]$ |
| Tanpa scaling | $[0{,}107;\; 0{,}107;\; 0{,}787]$ |

Tanpa scaling, distribusi lebih tajam. Efeknya jauh lebih kuat bila $d_k$ besar. Misalnya, skor $[10, 0, 0]$ memberi bobot pertama sekitar $0{,}99991$.

### 7.3 Causal attention pada data yang sama

- Baris 1 hanya melihat token 1: bobot $[1, 0, 0]$, sehingga $z_1 = [1, 1]$.
- Baris 2 melihat token 1 dan 2: skor berskala $[0;\; 1{,}414]$, bobot $\approx [0{,}196;\; 0{,}804;\; 0]$, sehingga $z_2 \approx [0{,}196;\; 1{,}804]$.
- Baris 3 boleh melihat semua token, sehingga sama dengan sebelumnya.

### 7.4 Jumlah parameter dan memori

Untuk $d_{model} = 512$, $h = 8$, maka $d_k = 64$. Tanpa bias:

- $W^Q$, $W^K$, $W^V$ gabungan seluruh head: $3 \times 512 \times 512 = 786.432$
- $W^O$: $512 \times 512 = 262.144$
- Total multi-head attention: $1.048.576$ parameter
- FFN dengan $d_{ff} = 2048$: $2 \times 512 \times 2048 = 2.097.152$ parameter

Bila matriks bobot disimpan penuh dalam float32, satu layer dengan $n = 1.000$ memerlukan $8 \times 1.000^2 \times 4 = 32$ MB per sampel. Pada $n = 10.000$ kebutuhannya menjadi 3,2 GB. Panjang naik 10 kali, memori naik 100 kali.

### 7.5 Reproduksi dengan Python

```python
import numpy as np

def attention(Q, K, V, causal=False):
    S = Q @ K.T / np.sqrt(K.shape[-1])
    if causal:
        S = np.where(np.tril(np.ones(S.shape)) == 1, S, -np.inf)
    E = np.exp(S - S.max(axis=-1, keepdims=True))
    A = E / E.sum(axis=-1, keepdims=True)
    return A, A @ V

X  = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
WQ = np.array([[1, 0], [0, 2]], dtype=float)
WK = np.array([[2, 0], [0, 1]], dtype=float)
WV = np.array([[1, 1], [0, 2]], dtype=float)

for causal in (False, True):
    A, Z = attention(X @ WQ, X @ WK, X @ WV, causal)
    print(np.round(A, 3), np.round(Z, 3), sep="\n")
```

---

## 8. Ringkasan dan Poin Kunci

1. Seq2Seq lama memampatkan input ke satu vektor, sehingga terjadi bottleneck.
2. Attention memberi akses ke semua posisi dengan bobot yang bergantung pada input.
3. $Q$ dan $K$ menentukan bobot; $V$ membawa informasi.
4. Scaling dengan $\sqrt{d_k}$ menjaga skala skor.
5. Multi-head memberi beberapa pola perhatian paralel.
6. Informasi posisi diperlukan agar urutan token bermakna.
7. Transformer menggabungkan attention, FFN, residual connection, dan normalization.
8. Keunggulan akses global dibayar dengan biaya kuadratik.

```mermaid
flowchart LR
    P["Bottleneck Seq2Seq"] --> A["Attention"]
    A --> S["Self-attention"]
    S --> M["Multi-head"]
    M --> T["Transformer block"]
    POS["Informasi posisi"] --> T
    FFN["FFN, residual, norm"] --> T
    T --> APP["Encoder, decoder, encoder-decoder"]
```

---

## 9. Quick Reference Card (Cheatsheet)

### Definisi inti

| Istilah | Arti singkat |
| --- | --- |
| Attention | Jumlah berbobot value berdasarkan kecocokan query dan key |
| Self-attention | $Q, K, V$ dari urutan yang sama |
| Cross-attention | $Q$ dari satu urutan; $K, V$ dari urutan lain |
| Causal mask | Melarang akses ke posisi masa depan |
| Multi-head | Beberapa attention paralel |
| Positional encoding | Informasi urutan token |
| Transformer | Arsitektur yang berpusat pada attention |

### Persamaan penting

$$
Q = X_q W^Q,\quad K = X_{kv} W^K,\quad V = X_{kv} W^V
$$

$$
\operatorname{Attention}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}} + M\right)V
$$

$$
\operatorname{MultiHead} = \operatorname{Concat}(\operatorname{head}_1,\ldots,\operatorname{head}_h)W^O
$$

### Simbol dan parameter

| Simbol | Fungsi |
| --- | --- |
| $n$ | Panjang urutan |
| $d_{model}$ | Lebar representasi model |
| $d_k, d_v$ | Dimensi key dan value per head |
| $h$ | Jumlah head |
| $N$ | Jumlah block |
| $d_{ff}$ | Lebar tersembunyi FFN |
| $M$ | Mask: $0$ boleh, $-\infty$ dilarang |

### Algoritma

**Proyeksi → skor → scaling → mask → softmax → jumlah berbobot.**

### Prinsip

- Softmax dilakukan pada dimensi key.
- Ukuran $A$ adalah $n_q \times n_k$.
- Attention mencampur antar-token; FFN mengolah tiap token.
- Attention weight bukan bukti kausal.

---

## 10. Asesmen Pemahaman

**Soal 1 (konseptual).** Mengapa single fixed-length context vector menjadi masalah, dan bagaimana attention mengatasinya?

**Soal 2 (numerik).** Diketahui $d_k = 2$, $q = [1, 1]$, serta

$$
K = \begin{bmatrix} 2 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}, \qquad V = \begin{bmatrix} 4 & 0 \\ 0 & 4 \\ 2 & 2 \end{bmatrix}
$$

Hitung attention weight dan output.

**Soal 3 (analitis).** Sebuah head memiliki $d_k = 256$. Dengan asumsi bagian 5.4, berapa simpangan baku dot product sebelum dan sesudah scaling? Apa akibatnya bila scaling dihilangkan?

**Soal 4 (analitis).** Model encoder-decoder memproses 7 token sumber dan 5 token target. Berapa ukuran matriks bobot per head untuk encoder self-attention, decoder self-attention, dan cross-attention? Berapa entri decoder self-attention yang diizinkan causal mask?

**Soal 5 (analitis).** Self-attention tanpa informasi posisi dan tanpa mask menerima "anjing menggigit orang" dan "orang menggigit anjing". Dapatkah representasi token "anjing" berbeda pada kedua kalimat? Jelaskan.

---

## 11. Jawaban dan Pembahasan

> [!warning] Kerjakan soal terlebih dahulu sebelum membaca bagian ini.

### Jawaban 1

Seluruh informasi input harus dimuat dalam vektor berdimensi tetap, sehingga detail dapat hilang, terutama pada urutan panjang. Attention mempertahankan semua representasi encoder dan membentuk context vector baru $c_t = \sum_i \alpha_{ti} h_i$ pada setiap langkah output. Decoder dapat memilih bagian sumber yang relevan untuk kata yang sedang dibuat.

### Jawaban 2

Skor: $qK^{\top} = [2, 1, 2]$.

Setelah dibagi $\sqrt{2}$: $[1{,}414;\; 0{,}707;\; 1{,}414]$.

Eksponensial: $[4{,}113;\; 2{,}028;\; 4{,}113]$, jumlahnya $10{,}255$.

Bobot: $\alpha \approx [0{,}401;\; 0{,}198;\; 0{,}401]$.

Output:

$$
z = 0{,}401\,[4,0] + 0{,}198\,[0,4] + 0{,}401\,[2,2] \approx [2{,}407;\; 1{,}593]
$$

Key pertama dan ketiga sama cocoknya dengan query, sehingga bobotnya sama.

### Jawaban 3

Variance sebelum scaling adalah $d_k = 256$, jadi simpangan bakunya $\sqrt{256} = 16$. Setelah dibagi 16, simpangan bakunya 1. Tanpa scaling, selisih antar-skor cenderung besar, softmax mendekati one-hot, dan gradiennya sangat kecil pada daerah jenuh. Training menjadi lebih sulit.

### Jawaban 4

- Encoder self-attention: $7 \times 7$
- Decoder self-attention: $5 \times 5$
- Cross-attention: $5 \times 7$, karena query dari target dan key dari sumber

Entri yang diizinkan: $1 + 2 + 3 + 4 + 5 = 15$ dari 25.

### Jawaban 5

Tidak. Kedua kalimat memiliki multiset token yang sama. Query "anjing" dibandingkan dengan himpunan key dan value yang sama, hanya urutannya berbeda, dan penjumlahan tidak bergantung pada urutan. Sifat ini tetap berlaku walaupun beberapa layer semacam ini ditumpuk bersama FFN per posisi. Dengan positional information, vektor input "anjing" di posisi pertama dan ketiga menjadi berbeda, sehingga model dapat membedakan pelaku dan sasaran.

---

## Referensi

Label catatan kaki sama dengan `id` pada `sources` di frontmatter. Bacaan pendamping umum: *Dive into Deep Learning*, bab attention dan Transformer.[^d2l] Konvensi dokumen mengikuti OKF v0.3.[^okf]

## Catatan Kepatuhan Format

- Dokumen memakai frontmatter dengan `type` wajib, `sources`, `generated`, dan `status: draft`. Field `verified` sengaja tidak diisi karena belum ada peninjauan.
- Body OKF didefinisikan sebagai CommonMark dengan tabel GFM dan footnote. **LaTeX, rendering Mermaid, dan callout** adalah fitur Obsidian di luar dialek tersebut; konsumen OKF lain mungkin menampilkannya sebagai teks, blok kode, atau blockquote biasa.
- `[[WikiLinks]]` tidak dianggap sebagai link oleh OKF, sehingga relasi antarkonsep memakai link Markdown standar. Contoh: [indeks bab](./index.md).
- Belum ada pemeriksaan dengan validator OKF.

[^cho]: [Cho et al. (2014), Learning Phrase Representations using RNN Encoder-Decoder](https://arxiv.org/abs/1406.1078)
[^seq2seq]: [Sutskever, Vinyals, Le (2014), Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215)
[^bahdanau]: [Bahdanau, Cho, Bengio (2014), Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)
[^luong]: [Luong, Pham, Manning (2015), Effective Approaches to Attention-based NMT](https://arxiv.org/abs/1508.04025)
[^vaswani]: [Vaswani et al. (2017), Attention Is All You Need](https://arxiv.org/abs/1706.03762)
[^resnet]: [He et al. (2015), Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
[^layernorm]: [Ba, Kiros, Hinton (2016), Layer Normalization](https://arxiv.org/abs/1607.06450)
[^prenorm]: [Xiong et al. (2020), On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)
[^bert]: [Devlin et al. (2018), BERT](https://arxiv.org/abs/1810.04805)
[^vit]: [Dosovitskiy et al. (2020), An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
[^rope]: [Su et al. (2021), RoFormer](https://arxiv.org/abs/2104.09864)
[^flash]: [Dao et al. (2022), FlashAttention](https://arxiv.org/abs/2205.14135)
[^jain]: [Jain, Wallace (2019), Attention is not Explanation](https://arxiv.org/abs/1902.10186)
[^wiegreffe]: [Wiegreffe, Pinter (2019), Attention is not not Explanation](https://arxiv.org/abs/1908.04626)
[^d2l]: [Zhang et al., Dive into Deep Learning](https://d2l.ai/)
[^okf]: [Open Knowledge Format, SPEC v0.3](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md)