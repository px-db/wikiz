---
id: okf:concept:transformer-llm:transformer-architecture:complete-transformer-architecture:cross-attention-data-flow
title: "Cross-Attention Data Flow"
description: Pembahasan akademis mengenai aliran data Cross-Attention dalam arsitektur Transformer Encoder-Decoder, termasuk Q, K, V, Scaled Dot-Product Attention, Multi-Head Attention, tensor dimensions, dan numerical examples.
type: Learning Material
status: draft
confidence: 0.5
tags:
  - artificial-intelligence
  - deep-learning
  - transformer
  - cross-attention
  - attention-mechanism
  - neural-network
  - mathematics
language: id
generated:
  by: "claude/sonnet-5.5"
  at: "2026-12-20T00:00:00Z"
sources:
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: Attention Is All You Need
  - id: annotated-transformer
    resource: https://nlp.seas.harvard.edu/annotated-transformer/
    title: The Annotated Transformer
  - id: okf-spec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: Open Knowledge Format Specification v0.3
relations: []
---

# Cross-Attention Data Flow

## 1. Prerequisite Knowledge and Fundamentals

Sebelum memahami Cross-Attention, terdapat beberapa konsep fundamental yang perlu dipahami karena mekanisme ini merupakan kombinasi dari operasi matematika, representasi data, dan arsitektur Neural Network.

### 1.1 Sequence Modeling

Sequence Modeling adalah pendekatan Machine Learning untuk memproses data yang memiliki urutan tertentu.

Contohnya:

- Natural Language Processing (NLP): urutan kata dalam kalimat.
- Time Series Forecasting: urutan harga saham berdasarkan waktu.
- Speech Recognition: urutan sinyal suara.
- Machine Translation: mengubah urutan kata dari satu bahasa ke bahasa lainnya.

Misalnya terdapat kalimat:

```text
I love artificial intelligence
```

Kalimat tersebut merupakan sequence yang terdiri dari empat token:

```text
[I, love, artificial, intelligence]
```

Dalam Transformer, sequence direpresentasikan sebagai kumpulan vector yang memiliki dimensi tertentu.

### 1.2 Encoder-Decoder Architecture

Encoder-Decoder merupakan arsitektur Neural Network yang memisahkan proses pemahaman input dan pembentukan output.

**Encoder:**

Bertugas memproses input dan menghasilkan representasi informasi yang disebut Hidden States atau Encoder Outputs.

**Decoder:**

Bertugas menghasilkan output berdasarkan informasi dari Encoder dan output yang telah dihasilkan sebelumnya.

Contoh Machine Translation:

```text
Input:
I love artificial intelligence

Encoder:
Memahami representasi kalimat bahasa Inggris.

Decoder:
Menghasilkan representasi kalimat bahasa Indonesia.

Output:
Saya menyukai kecerdasan buatan.
```

Secara matematis:

$$
Z = Encoder(X)
$$

$$
Y = Decoder(Y_{previous}, Z)
$$

Keterangan:

| Simbol | Arti |
|---|---|
| $X$ | Input sequence |
| $Z$ | Output Encoder |
| $Y_{previous}$ | Token output sebelumnya |
| $Y$ | Output Decoder |

Cara membaca:

"Z merupakan hasil pemrosesan X oleh Encoder, sedangkan Y merupakan hasil pemrosesan token sebelumnya dan representasi Z oleh Decoder."

### 1.3 Vector Representation dan Hidden States

Transformer tidak memproses kata secara langsung. Input terlebih dahulu diubah menjadi representasi numerik.

Misalnya:

$$
X =
\begin{bmatrix}
0.2 & 0.5 & 0.1\\
0.8 & 0.3 & 0.4\\
0.1 & 0.9 & 0.7
\end{bmatrix}
$$

Matriks tersebut memiliki:

- 3 baris: jumlah token.
- 3 kolom: dimensi representasi setiap token.

Secara umum:

$$
X \in \mathbb{R}^{L \times d_{model}}
$$

Keterangan:

- $L$: sequence length.
- $d_{model}$: embedding dimension atau hidden dimension.

Setelah melalui Encoder, setiap token memiliki representasi yang telah diperkaya informasi kontekstual dari token-token lainnya.

Representasi inilah yang digunakan sebagai sumber informasi oleh Cross-Attention.

### 1.4 Query, Key, dan Value

Ketiga komponen ini merupakan fondasi Attention Mechanism.

| Komponen | Fungsi konseptual |
|---|---|
| Query (Q) | Menentukan informasi yang sedang dicari |
| Key (K) | Menentukan karakteristik informasi yang tersedia untuk dicocokkan |
| Value (V) | Menyediakan informasi yang akan diambil dan dikombinasikan |

Analogi sederhana:

Bayangkan sebuah perpustakaan.

- Query: pertanyaan yang dibawa seseorang.
- Key: katalog atau indeks buku.
- Value: isi buku yang relevan.

Prosesnya:

1. Seseorang memiliki pertanyaan.
2. Pertanyaan dicocokkan dengan katalog.
3. Sistem menentukan buku mana yang paling relevan.
4. Isi buku yang relevan diambil.
5. Informasi tersebut dikombinasikan menjadi jawaban.

Dalam Transformer, mekanisme ini dilakukan menggunakan operasi aljabar linear dan probabilitas.

### 1.5 Matrix Multiplication

Cross-Attention menggunakan operasi perkalian matriks untuk menghitung kesesuaian Query dan Key.

Jika:

$$
Q \in \mathbb{R}^{L_q \times d_k}
$$

$$
K \in \mathbb{R}^{L_k \times d_k}
$$

Maka:

$$
QK^T \in \mathbb{R}^{L_q \times L_k}
$$

Hasilnya adalah matriks Attention Scores.

Setiap elemen menunjukkan tingkat kesesuaian antara satu posisi Query dan satu posisi Key.

### 1.6 Softmax Function

Softmax mengubah sekumpulan angka menjadi distribusi probabilitas.

$$
Softmax(x_i)=
\frac{e^{x_i}}
{\sum_{j=1}^{n}e^{x_j}}
$$

Sifat penting:

$$
0 < Softmax(x_i) < 1
$$

$$
\sum_{i=1}^{n}Softmax(x_i)=1
$$

Dalam Attention, Softmax digunakan untuk mengubah Attention Scores menjadi Attention Weights.

---

## 2. Problem Statement and Motivation

### 2.1 Masalah yang Ingin Diselesaikan

Dalam arsitektur Encoder-Decoder, Encoder dan Decoder memiliki tugas berbeda.

Encoder memproses input sequence, sedangkan Decoder menghasilkan output sequence.

Masalahnya adalah:

**Bagaimana Decoder dapat mengakses informasi yang paling relevan dari seluruh representasi yang telah dihasilkan Encoder ketika sedang menghasilkan setiap token output?**

Misalnya:

Input:

```text
The animal did not cross the street because it was tired.
```

Output yang ingin dihasilkan:

```text
Hewan tersebut tidak menyeberangi jalan karena kelelahan.
```

Ketika Decoder menghasilkan kata yang berhubungan dengan "it", Decoder perlu mengakses informasi mengenai "the animal".

Informasi tersebut tidak harus berada pada posisi yang sama dalam kedua sequence.

Oleh karena itu, dibutuhkan mekanisme yang memungkinkan setiap posisi Decoder memilih informasi relevan dari berbagai posisi Encoder.

Mekanisme tersebut adalah Cross-Attention.

### 2.2 Mengapa Self-Attention Saja Tidak Cukup?

Self-Attention memungkinkan token dalam sebuah sequence berinteraksi dengan token lain dalam sequence yang sama.

Pada Encoder:

```text
Input Token A
      |
      v
Self-Attention
      |
      v
Memperhatikan Token B, C, D, dan seterusnya.
```

Pada Decoder:

```text
Output Token A
      |
      v
Masked Self-Attention
      |
      v
Memperhatikan output sebelumnya.
```

Namun, Decoder juga memerlukan akses terhadap informasi input yang telah dipahami Encoder.

Self-Attention pada Decoder tidak secara langsung menyediakan hubungan tersebut.

Cross-Attention menyelesaikan masalah ini dengan menghubungkan representasi Decoder dengan representasi Encoder.

### 2.3 Evolusi Mekanisme

Sebelum Transformer, model Sequence-to-Sequence umumnya menggunakan RNN atau LSTM.

Salah satu keterbatasan Encoder-Decoder konvensional adalah penggunaan fixed-length context vector sebagai representasi seluruh input.

Pada pendekatan tersebut, informasi input diringkas menjadi satu representasi sebelum Decoder menghasilkan output.

Attention Mechanism memungkinkan Decoder mengakses kumpulan representasi Encoder secara langsung berdasarkan relevansi setiap langkah.

Transformer mengembangkan pendekatan ini dengan menggunakan Multi-Head Attention tanpa memerlukan recurrent computation.

### 2.4 Aplikasi Cross-Attention

| Aplikasi | Fungsi Cross-Attention |
|---|---|
| Machine Translation | Menghubungkan token bahasa target dengan representasi bahasa sumber |
| Text Summarization | Menghubungkan token ringkasan dengan informasi dokumen |
| Text-to-Image | Menghubungkan representasi visual dengan kondisi teks |
| Speech Recognition | Menghubungkan representasi output dengan fitur audio |
| Multimodal AI | Menghubungkan representasi dari modality berbeda |
| Time Series Forecasting | Menghubungkan representasi prediksi dengan representasi input historis |

---

## 3. Definitions and Core Concepts

### 3.1 Definisi Cross-Attention

Cross-Attention adalah mekanisme Attention yang memungkinkan suatu sequence menggunakan informasi dari sequence lain untuk menghasilkan representasi kontekstual baru.

Dalam Transformer Encoder-Decoder:

- Query berasal dari Decoder.
- Key berasal dari Encoder.
- Value berasal dari Encoder.

Secara formal:

$$
Q = X_D W_Q
$$

$$
K = Z_E W_K
$$

$$
V = Z_E W_V
$$

Kemudian:

$$
CrossAttention(Q,K,V)
=
Softmax\left(
\frac{QK^T}{\sqrt{d_k}}
\right)V
$$

Keterangan:

- $X_D$: input Hidden States dari Decoder.
- $Z_E$: output Encoder.
- $W_Q$: Query Projection Matrix.
- $W_K$: Key Projection Matrix.
- $W_V$: Value Projection Matrix.

### 3.2 Perbedaan Self-Attention dan Cross-Attention

| Aspek | Self-Attention | Cross-Attention |
|---|---|---|
| Query | Sequence A | Sequence A |
| Key | Sequence A | Sequence B |
| Value | Sequence A | Sequence B |
| Sumber informasi | Satu sequence | Dua sequence |
| Tujuan | Hubungan internal sequence | Hubungan antar-sequence |
| Contoh | Encoder Self-Attention | Encoder-Decoder Attention |

Perlu diperhatikan bahwa Self-Attention tidak selalu berarti menggunakan sequence yang sama secara temporal. Pada Encoder, semua posisi dapat saling memperhatikan. Pada Decoder, akses dibatasi menggunakan Causal Mask.

### 3.3 Perbedaan Cross-Attention dan Encoder-Decoder Attention

Dalam konteks Transformer klasik, istilah Encoder-Decoder Attention merupakan nama lain untuk Cross-Attention.

Namun, Cross-Attention adalah istilah yang lebih umum.

Cross-Attention juga dapat diterapkan pada dua modality berbeda, misalnya:

- Text Query terhadap Image Features.
- Audio Query terhadap Text Features.
- Video Features terhadap Text Features.

### 3.4 Perbedaan Q, K, dan V

Kesalahan konseptual yang sering terjadi adalah menganggap Q, K, dan V merupakan tiga data independen yang sudah tersedia dari awal.

Sebenarnya, ketiganya dibentuk melalui Linear Projection dari representasi input.

| Komponen | Sumber | Transformasi |
|---|---|---|
| Q | Decoder Hidden States | Linear Projection |
| K | Encoder Outputs | Linear Projection |
| V | Encoder Outputs | Linear Projection |

Key dan Value berasal dari representasi Encoder yang sama, tetapi menggunakan parameter transformasi berbeda.

Akibatnya:

$$
K \neq V
$$

meskipun keduanya berasal dari sumber yang sama.

---

## 4. Detailed Technical Explanation

### 4.1 Complete Transformer Architecture

Sebelum masuk ke mekanisme Cross-Attention, perhatikan arsitektur Transformer secara keseluruhan.

```mermaid
flowchart TB
    subgraph ENC["ENCODER"]
        A["Input Tokens"]
        B["Embedding + Positional Encoding"]
        C["Multi-Head Self-Attention"]
        D["Add & Norm"]
        E["Feed Forward Network"]
        F["Add & Norm"]
        G["Encoder Output"]
        A --> B --> C --> D --> E --> F --> G
    end

    subgraph DEC["DECODER"]
        H["Previous Output Tokens"]
        I["Embedding + Positional Encoding"]
        J["Masked Self-Attention"]
        K["Add & Norm"]
        L["Cross-Attention"]
        M["Add & Norm"]
        N["Feed Forward Network"]
        O["Add & Norm"]
        P["Linear + Softmax"]
        Q["Next Token"]
        H --> I --> J --> K --> L --> M --> N --> O --> P --> Q
    end

    G -->|"Encoder Memory"| L
    K -->|"Decoder Hidden States"| L
```

Encoder menghasilkan representasi input yang kemudian digunakan Decoder melalui Cross-Attention.

Dalam arsitektur asli Transformer, Encoder dan Decoder masing-masing memiliki beberapa layer yang disusun secara bertingkat. Setiap Decoder layer memiliki satu sublayer Cross-Attention.

### 4.2 Data Flow pada Cross-Attention

Ini merupakan bagian terpenting dalam pembahasan.

Perhatikan aliran data berikut:

```mermaid
flowchart TB
    A["Encoder Output Z"]
    B["Decoder Hidden States X"]

    A --> C["Key Projection Wk"]
    A --> D["Value Projection Wv"]
    B --> E["Query Projection Wq"]

    C --> F["Key K"]
    D --> G["Value V"]
    E --> H["Query Q"]

    H --> I["Q × K Transpose"]
    F --> I

    I --> J["Scale by √dk"]
    J --> K["Softmax"]
    K --> L["Attention Weights"]

    L --> M["Attention Weights × V"]
    G --> M

    M --> N["Context Representation"]
    N --> O["Output Projection Wo"]
    O --> P["Cross-Attention Output"]
```

Terdapat dua jalur data utama:

**Jalur pertama: Decoder**

Decoder menghasilkan Hidden States yang kemudian ditransformasikan menjadi Query.

**Jalur kedua: Encoder**

Encoder menghasilkan representasi yang ditransformasikan menjadi Key dan Value.

Kedua jalur bertemu pada operasi Attention.

### 4.3 Tahap 1 — Encoder Menghasilkan Memory

Encoder menerima input sequence dan memprosesnya melalui beberapa Encoder Layers.

Secara umum:

$$
Z = Encoder(X)
$$

Misalkan:

$$
X \in \mathbb{R}^{5 \times 512}
$$

Setelah diproses:

$$
Z \in \mathbb{R}^{5 \times 512}
$$

Artinya:

- Encoder memproses 5 token.
- Setiap token memiliki 512 dimensi representasi.
- Encoder menghasilkan 5 buah contextual vectors.

Output Encoder sering disebut Encoder Memory.

Mengapa disebut Memory?

Karena representasi ini menjadi sumber informasi yang dapat diakses oleh setiap Decoder Layer melalui Cross-Attention.

Penting: Encoder Memory bukan database eksternal atau penyimpanan permanen. Istilah tersebut hanya menunjukkan kumpulan representasi yang tersedia untuk mekanisme Attention.

### 4.4 Tahap 2 — Decoder Menghasilkan Query

Decoder terlebih dahulu melakukan Masked Self-Attention.

Hasilnya merupakan representasi yang mengandung informasi dari token-token output sebelumnya.

Misalkan:

$$
X_D \in \mathbb{R}^{3 \times 512}
$$

Decoder memiliki 3 posisi output.

Query dibentuk menggunakan:

$$
Q = X_D W_Q
$$

Dengan:

$$
W_Q \in \mathbb{R}^{512 \times 512}
$$

Maka:

$$
Q \in \mathbb{R}^{3 \times 512}
$$

Interpretasinya:

Decoder memiliki tiga Query, masing-masing berukuran 512 dimensi.

Setiap Query mewakili kebutuhan informasi pada posisi output tertentu.

Perlu diperhatikan: Query bukan pertanyaan dalam bentuk bahasa manusia. Query merupakan vector numerik yang dipelajari selama proses training.

### 4.5 Tahap 3 — Encoder Menghasilkan Key

Key diperoleh dari Encoder Memory.

$$
K = ZW_K
$$

Misalkan:

$$
Z \in \mathbb{R}^{5 \times 512}
$$

$$
W_K \in \mathbb{R}^{512 \times 512}
$$

Maka:

$$
K \in \mathbb{R}^{5 \times 512}
$$

Setiap posisi Encoder memiliki satu Key.

Key digunakan untuk menentukan kesesuaian antara Query Decoder dan informasi yang tersedia pada Encoder.

### 4.6 Tahap 4 — Encoder Menghasilkan Value

Value dibentuk menggunakan transformasi yang berbeda:

$$
V = ZW_V
$$

Dengan:

$$
W_V \in \mathbb{R}^{512 \times 512}
$$

Maka:

$$
V \in \mathbb{R}^{5 \times 512}
$$

Key dan Value berasal dari Encoder Memory yang sama, tetapi memiliki fungsi berbeda.

Key berfungsi untuk menghitung relevansi.

Value berfungsi menyediakan konten informasi yang akan dikombinasikan.

Analogi:

- Key seperti indeks buku.
- Value seperti isi buku.
- Query seperti kebutuhan informasi pembaca.

### 4.7 Tahap 5 — Menghitung Attention Scores

Setelah Q dan K tersedia, Transformer menghitung hubungan keduanya.

$$
S = QK^T
$$

Dimensi:

$$
Q \in \mathbb{R}^{3 \times 512}
$$

$$
K^T \in \mathbb{R}^{512 \times 5}
$$

Sehingga:

$$
S \in \mathbb{R}^{3 \times 5}
$$

Artinya, setiap posisi Decoder memiliki skor kesesuaian terhadap seluruh 5 posisi Encoder.

Contoh visual:

| Decoder Query | Encoder Key 1 | Encoder Key 2 | Encoder Key 3 | Encoder Key 4 | Encoder Key 5 |
|---|---:|---:|---:|---:|---:|
| Query 1 | 2.1 | 0.5 | 1.8 | 0.3 | 0.9 |
| Query 2 | 0.4 | 2.5 | 1.1 | 0.8 | 1.7 |
| Query 3 | 1.2 | 0.7 | 0.2 | 2.8 | 1.0 |

Nilai-nilai tersebut hanya ilustrasi.

Nilai skor yang lebih tinggi menunjukkan kecocokan yang lebih tinggi sebelum normalisasi Softmax.

### 4.8 Tahap 6 — Scaling

Dot Product dapat menghasilkan nilai besar ketika dimensi vector meningkat.

Untuk mengendalikan skala tersebut, Transformer menggunakan:

$$
S_{scaled} =
\frac{QK^T}{\sqrt{d_k}}
$$

Keterangan:

- $d_k$: dimensi setiap Key dan Query.
- $\sqrt{d_k}$: faktor normalisasi.

Mengapa menggunakan akar kuadrat?

Jika setiap komponen Query dan Key diasumsikan memiliki mean 0, variance 1, dan independen, variance Dot Product akan meningkat sebanding dengan $d_k$.

Pembagian dengan $\sqrt{d_k}$ membantu menjaga skala skor sehingga Softmax tidak terlalu cepat mengalami saturasi.

### 4.9 Tahap 7 — Softmax dan Attention Weights

Attention Scores yang telah di-scaling kemudian diproses menggunakan Softmax.

$$
A =
Softmax\left(
\frac{QK^T}{\sqrt{d_k}}
\right)
$$

Hasilnya adalah Attention Weights.

Dimensi:

$$
A \in \mathbb{R}^{3 \times 5}
$$

Setiap baris berisi distribusi bobot untuk satu Query.

Contoh:

| Query | Key 1 | Key 2 | Key 3 | Key 4 | Key 5 |
|---|---:|---:|---:|---:|---:|
| Query 1 | 0.40 | 0.10 | 0.30 | 0.05 | 0.15 |
| Query 2 | 0.05 | 0.45 | 0.10 | 0.10 | 0.30 |
| Query 3 | 0.15 | 0.10 | 0.05 | 0.55 | 0.15 |

Jumlah setiap baris adalah 1.

Artinya:

- Query 1 memberikan bobot terbesar kepada Key 1.
- Query 2 memberikan bobot terbesar kepada Key 2.
- Query 3 memberikan bobot terbesar kepada Key 4.

### 4.10 Tahap 8 — Mengambil Informasi dari Value

Attention Weights kemudian dikalikan dengan Value.

$$
C = AV
$$

Dimensi:

$$
A \in \mathbb{R}^{3 \times 5}
$$

$$
V \in \mathbb{R}^{5 \times 512}
$$

Hasil:

$$
C \in \mathbb{R}^{3 \times 512}
$$

C merupakan Context Representation.

Setiap posisi Decoder sekarang memiliki representasi informasi yang diperoleh dari kombinasi Value Encoder.

Hal penting:

Attention tidak memilih satu Value secara mutlak. Attention menghasilkan kombinasi berbobot dari berbagai Value.

### 4.11 Tahap 9 — Output Projection

Pada Multi-Head Attention, hasil dari berbagai Attention Heads digabungkan menggunakan Concatenation.

Kemudian dilakukan Linear Projection:

$$
O = Concat(head_1,\ldots,head_h)W_O
$$

Output Projection menggabungkan informasi dari berbagai representational subspaces.

### 4.12 Tahap 10 — Residual Connection dan Layer Normalization

Dalam Transformer asli, hasil Cross-Attention diproses menggunakan Residual Connection dan Layer Normalization.

$$
Y = LayerNorm(X_D + CrossAttention(X_D,Z))
$$

Persamaan ini menggambarkan Post-Layer Normalization pada arsitektur asli.

Residual Connection mempertahankan jalur informasi dari input sublayer.

Layer Normalization membantu menstabilkan representasi.

Beberapa arsitektur Transformer modern menggunakan Pre-Layer Normalization, sehingga urutan operasi normalisasinya berbeda.

### 4.13 Tahap 11 — Feed Forward Network

Hasil Cross-Attention kemudian diteruskan ke Feed Forward Network.

$$
FFN(x)=
W_2 \sigma(W_1x+b_1)+b_2
$$

Keterangan:

- $W_1,W_2$: weight matrices.
- $b_1,b_2$: bias vectors.
- $\sigma$: activation function.

FFN diterapkan secara terpisah pada setiap posisi sequence menggunakan parameter yang sama dalam satu layer.

### 4.14 Tahap 12 — Proses Berulang pada Decoder Layers

Pada Transformer dengan beberapa Decoder Layers, proses Cross-Attention dilakukan pada setiap Decoder Layer.

```mermaid
flowchart TB
    A["Encoder Memory Z"]
    B["Decoder Input"]

    B --> C["Decoder Layer 1"]
    C --> D["Masked Self-Attention"]
    D --> E["Cross-Attention 1"]
    A --> E
    E --> F["Feed Forward 1"]

    F --> G["Decoder Layer 2"]
    G --> H["Masked Self-Attention"]
    H --> I["Cross-Attention 2"]
    A --> I
    I --> J["Feed Forward 2"]

    J --> K["Decoder Layer N"]
    A --> K
    K --> L["Final Decoder Representation"]
    L --> M["Linear + Softmax"]
    M --> N["Output Token"]
```

Perhatikan bahwa Encoder Memory yang sama digunakan oleh berbagai Decoder Layers, tetapi masing-masing layer memiliki parameter proyeksi Attention tersendiri.

Dengan kata lain:

- Encoder Memory dapat digunakan kembali.
- Query berubah mengikuti representasi Decoder pada layer terkait.
- Proyeksi Q, K, dan V dipelajari secara terpisah pada setiap layer.

---

## 5. Mathematical Formulations and Equations

Bagian ini merangkum persamaan matematika Cross-Attention secara sistematis.

### 5.1 Encoder Representation

$$
Z = Encoder(X)
$$

Membaca: Z sama dengan hasil pemrosesan X oleh Encoder.

### 5.2 Query Projection

$$
Q = X_DW_Q
$$

Membaca: Query diperoleh dengan mengalikan Hidden States Decoder dengan Query Projection Matrix.

### 5.3 Key Projection

$$
K = ZW_K
$$

Membaca: Key diperoleh dengan mengalikan Encoder Memory dengan Key Projection Matrix.

### 5.4 Value Projection

$$
V = ZW_V
$$

Membaca: Value diperoleh dengan mengalikan Encoder Memory dengan Value Projection Matrix.

### 5.5 Attention Scores

$$
S=QK^T
$$

Membaca: Attention Scores diperoleh dengan mengalikan Query dengan transpose Key.

### 5.6 Scaled Dot-Product

$$
S_{scaled}=\frac{QK^T}{\sqrt{d_k}}
$$

Membaca: Hasil Dot Product dibagi dengan akar kuadrat dimensi Key.

### 5.7 Attention Weights

$$
A=Softmax(S_{scaled})
$$

Membaca: Scaled Scores diubah menjadi distribusi Attention Weights.

### 5.8 Context Representation

$$
C=AV
$$

Membaca: Context diperoleh dengan mengalikan Attention Weights dengan Value.

### 5.9 Complete Cross-Attention Equation

Dengan memasukkan seluruh komponen:

$$
\boxed{
C =
Softmax\left(
\frac{
(X_DW_Q)(ZW_K)^T
}{
\sqrt{d_k}
}
\right)
ZW_V
}
$$

Persamaan tersebut merupakan bentuk matematis dasar Single-Head Cross-Attention tanpa Mask.

### 5.10 Multi-Head Cross-Attention

Untuk setiap Attention Head:

$$
head_i =
Attention(
X_DW_i^Q,
ZW_i^K,
ZW_i^V
)
$$

Kemudian:

$$
\boxed{
MHA(Q,K,V)=
Concat(head_1,\ldots,head_h)W_O
}
$$

Keterangan:

| Simbol | Penjelasan |
|---|---|
| $h$ | Jumlah Attention Heads |
| $W_i^Q$ | Query projection untuk head ke-i |
| $W_i^K$ | Key projection untuk head ke-i |
| $W_i^V$ | Value projection untuk head ke-i |
| $W_O$ | Output projection |
| $head_i$ | Output Attention Head ke-i |

### 5.11 Dimensional Analysis

Contoh konfigurasi:

- Encoder sequence length = 5.
- Decoder sequence length = 3.
- Model dimension = 512.
- Attention Heads = 8.
- Head dimension = 64.

| Komponen | Shape |
|---|---|
| Encoder Output | (5, 512) |
| Decoder Hidden States | (3, 512) |
| Query | (3, 512) |
| Key | (5, 512) |
| Value | (5, 512) |
| Attention Scores | (3, 5) |
| Attention Weights | (3, 5) |
| Context | (3, 512) |
| Multi-Head Output | (3, 512) |

Untuk satu head:

| Komponen | Shape |
|---|---|
| Q | (3, 64) |
| K | (5, 64) |
| V | (5, 64) |
| QKᵀ | (3, 5) |
| Attention Weights | (3, 5) |
| Head Output | (3, 64) |

Dimensional analysis sangat penting untuk memastikan bahwa operasi perkalian matriks valid.

### 5.12 Attention Mask

Cross-Attention dapat menggunakan Source Padding Mask untuk mencegah Decoder memperhatikan posisi padding pada input Encoder.

Secara umum:

$$
A =
Softmax\left(
\frac{QK^T}{\sqrt{d_k}}+M
\right)
$$

Dengan:

$$
M_{ij}=
\begin{cases}
0 & \text{posisi valid}\\
-\infty & \text{posisi padding}
\end{cases}
$$

Masking dilakukan sebelum Softmax.

Perlu dibedakan:

- Causal Mask digunakan pada Decoder Self-Attention untuk mencegah akses ke token masa depan.
- Padding Mask digunakan untuk mengabaikan posisi padding.
- Cross-Attention standar pada Transformer tidak memerlukan Causal Mask terhadap Encoder karena Encoder telah memproses seluruh input sequence.

### 5.13 Kompleksitas Komputasi

Misalkan:

- $L_q$: Decoder sequence length.
- $L_k$: Encoder sequence length.
- $d$: model dimension.

Biaya operasi utama Attention adalah:

$$
O(L_qL_kd)
$$

Ukuran matriks Attention:

$$
O(L_qL_k)
$$

Biaya tersebut belum memasukkan keseluruhan biaya Linear Projections dan Feed Forward Network.

Pada implementasi Multi-Head Attention, dimensi total seluruh heads biasanya tetap sebanding dengan $d_{model}$, bukan dikalikan penuh dengan jumlah head.

---

## 6. Diagrams and Visual Explanations

### 6.1 Perbandingan Data Flow

```mermaid
flowchart TB
    subgraph SA["SELF-ATTENTION"]
        X["Input Sequence"]
        X --> Q1["Query"]
        X --> K1["Key"]
        X --> V1["Value"]
        Q1 --> A1["Attention"]
        K1 --> A1
        V1 --> A1
    end

    subgraph CA["CROSS-ATTENTION"]
        D["Decoder Sequence"]
        E["Encoder Sequence"]

        D --> Q2["Query"]
        E --> K2["Key"]
        E --> V2["Value"]

        Q2 --> A2["Attention"]
        K2 --> A2
        V2 --> A2
    end
```

Perbedaan fundamental adalah sumber representasi Q, K, dan V.

### 6.2 Sequence-to-Sequence Alignment

Misalkan:

Input Encoder:

```text
I love artificial intelligence
```

Output Decoder:

```text
Saya menyukai kecerdasan buatan
```

Ilustrasi hubungan Attention:

```text
                  ENCODER
             I   love   AI
Decoder      |    |     |
Saya         0.7  0.2   0.1
menyukai     0.1  0.8   0.1
kecerdasan   0.0  0.1   0.9
buatan       0.0  0.1   0.9
```

Angka di atas merupakan contoh ilustratif, bukan hasil model yang benar-benar dilatih.

Interpretasi:

- Token "Saya" lebih memperhatikan informasi yang terkait dengan "I".
- Token "menyukai" lebih memperhatikan "love".
- Token "kecerdasan" dan "buatan" lebih memperhatikan representasi "AI".

Pada praktiknya, Attention tidak selalu membentuk alignment satu-ke-satu. Satu token dapat memperhatikan banyak posisi input sekaligus.

### 6.3 Sequence Diagram

```mermaid
sequenceDiagram
    participant E as Encoder
    participant D as Decoder
    participant Q as Query Projection
    participant K as Key Projection
    participant V as Value Projection
    participant A as Attention

    E->>K: Encoder Memory
    E->>V: Encoder Memory

    D->>Q: Decoder Hidden States

    Q->>A: Query
    K->>A: Key
    V->>A: Value

    A->>A: Dot Product
    A->>A: Scaling
    A->>A: Softmax
    A->>A: Weighted Sum

    A->>D: Context Representation
```

Diagram tersebut memperlihatkan bahwa Encoder dan Decoder menghasilkan komponen berbeda sebelum proses Attention dilakukan.

---

## 7. Numerical Examples and Practical Illustrations

### 7.1 Contoh Sederhana Single-Head Cross-Attention

Agar perhitungan mudah dipahami, kita gunakan:

$$
d_k=2
$$

Satu Query dan dua Key.

Query:

$$
Q=
\begin{bmatrix}
1 & 0
\end{bmatrix}
$$

Key:

$$
K=
\begin{bmatrix}
1 & 0\\
0 & 1
\end{bmatrix}
$$

Value:

$$
V=
\begin{bmatrix}
10 & 0\\
0 & 6
\end{bmatrix}
$$

Dalam contoh ini, kita langsung menggunakan Q, K, dan V yang sudah diproyeksikan.

#### Langkah 1: Menghitung Dot Product

$$
QK^T =
\begin{bmatrix}
1 & 0
\end{bmatrix}
\begin{bmatrix}
1 & 0\\
0 & 1
\end{bmatrix}^T
$$

Hasil:

$$
QK^T=
\begin{bmatrix}
1 & 0
\end{bmatrix}
$$

#### Langkah 2: Scaling

$$
\sqrt{d_k}=\sqrt{2}=1.4142
$$

$$
S_{scaled}=
\begin{bmatrix}
1/1.4142 & 0/1.4142
\end{bmatrix}
$$

$$
S_{scaled}=
\begin{bmatrix}
0.7071 & 0
\end{bmatrix}
$$

#### Langkah 3: Softmax

$$
A_1=
\frac{e^{0.7071}}
{e^{0.7071}+e^0}
$$

$$
A_1 \approx 0.6698
$$

Kemudian:

$$
A_2=
\frac{e^0}
{e^{0.7071}+e^0}
$$

$$
A_2 \approx 0.3302
$$

Attention Weights:

$$
A=
\begin{bmatrix}
0.6698 & 0.3302
\end{bmatrix}
$$

#### Langkah 4: Menghitung Weighted Sum

$$
C=AV
$$

$$
C=
\begin{bmatrix}
0.6698 & 0.3302
\end{bmatrix}
\begin{bmatrix}
10 & 0\\
0 & 6
\end{bmatrix}
$$

Hasil:

$$
C=
\begin{bmatrix}
6.698 & 1.9812
\end{bmatrix}
$$

<ins>Interpretasi:</ins>

Query memiliki tingkat kecocokan lebih tinggi terhadap Key pertama.

Akibatnya, Value pertama mendapatkan bobot lebih besar.

Context Representation merupakan kombinasi kedua Value dengan proporsi 66.98% dan 33.02%.

### 7.2 Contoh Multi-Head Cross-Attention

Misalkan terdapat 4 Attention Heads.

Masing-masing head mempelajari representasi hubungan yang berbeda.

```text
                   Query
                     |
       +-------------+-------------+
       |             |             |
       v             v             v
     Head 1        Head 2        Head 3 ... Head 4
       |             |             |
       v             v             v
    Context 1     Context 2     Context 3
       |             |             |
       +-------------+-------------+
                     |
                     v
                 Concatenate
                     |
                     v
              Output Projection
                     |
                     v
                Final Output
```

Sebagai ilustrasi konseptual:

- Head 1 mungkin memperhatikan hubungan subjek.
- Head 2 mungkin memperhatikan hubungan objek.
- Head 3 mungkin memperhatikan hubungan temporal.
- Head 4 mungkin memperhatikan hubungan semantik.

Pembagian fungsi tersebut bukan aturan yang ditetapkan arsitektur. Setiap head belajar pola representasinya sendiri selama training.

### 7.3 Contoh pada Time Series Forecasting

Cross-Attention dapat diterapkan pada model prediksi harga saham menggunakan arsitektur Encoder-Decoder.

Misalnya:

Input historis:

```text
Tanggal 1  OHLCV
Tanggal 2  OHLCV
Tanggal 3  OHLCV
...
Tanggal 30 OHLCV
```

Encoder memproses seluruh histori:

$$
Z=Encoder(X_{historical})
$$

Decoder memproses representasi output yang telah tersedia untuk membentuk prediksi beberapa hari ke depan.

$$
Q=DecoderHiddenStatesW_Q
$$

$$
K=ZW_K
$$

$$
V=ZW_V
$$

Kemudian:

$$
C=Softmax\left(
\frac{QK^T}{\sqrt{d_k}}
\right)V
$$

Misalnya:

- Encoder sequence length = 30 hari.
- Decoder sequence length = 10 hari.
- Model dimension = 256.
- Head count = 8.
- Head dimension = 32.

Shape:

| Komponen | Dimensi |
|---|---|
| Encoder Memory | (30, 256) |
| Decoder Hidden States | (10, 256) |
| Query | (10, 256) |
| Key | (30, 256) |
| Value | (30, 256) |
| Attention Matrix per head | (10, 30) |
| Context | (10, 256) |

Interpretasi:

Setiap posisi prediksi dapat mengakses informasi dari seluruh 30 posisi historis melalui Cross-Attention.

Namun, penting untuk memahami bahwa Cross-Attention tidak otomatis menjamin model menemukan pola pasar yang benar. Kualitas prediksi tetap bergantung pada data, objective function, training procedure, dan generalisasi model.

Pada forecasting, desain Decoder juga harus menjaga agar target masa depan tidak bocor ke input model selama training.

---

## 8. Summary and Key Takeaways

Cross-Attention merupakan mekanisme penghubung informasi antara Encoder dan Decoder dalam Transformer.

Hal-hal paling penting:

1. Encoder memproses input dan menghasilkan Encoder Memory.
2. Decoder memproses token output sebelumnya melalui Masked Self-Attention.
3. Decoder Hidden States menjadi sumber Query.
4. Encoder Memory menjadi sumber Key dan Value.
5. Query dan Key digunakan untuk menghitung Attention Scores.
6. Scaling menjaga skala Dot Product.
7. Softmax mengubah Scores menjadi Attention Weights.
8. Attention Weights mengombinasikan Value.
9. Hasilnya merupakan Context Representation.
10. Output Cross-Attention diteruskan melalui Residual Connection, Layer Normalization, dan Feed Forward Network.

Hubungan paling fundamental:

$$
\boxed{
Q \leftarrow Decoder
}
$$

$$
\boxed{
K,V \leftarrow Encoder
}
$$

$$
\boxed{
Output=Attention(Q,K,V)
}
$$

**Inti pemahaman:** Decoder menentukan informasi apa yang dibutuhkan melalui Query, Encoder menyediakan informasi melalui Key dan Value, sedangkan Attention menentukan bagaimana informasi tersebut dikombinasikan.

---

## 9. Quick Reference Card (Cheatsheet)

### Definitions

| Istilah | Definisi singkat |
|---|---|
| Cross-Attention | Attention antar dua sequence |
| Query | Representasi kebutuhan informasi |
| Key | Representasi untuk pencocokan |
| Value | Representasi konten informasi |
| Encoder Memory | Output Encoder |
| Attention Score | Skor kesesuaian Q terhadap K |
| Attention Weight | Bobot hasil Softmax |
| Context | Weighted Sum dari Value |
| Multi-Head | Beberapa Attention Heads paralel |

### Essential Equations

| Operasi | Persamaan |
|---|---|
| Query | $Q=X_DW_Q$ |
| Key | $K=ZW_K$ |
| Value | $V=ZW_V$ |
| Score | $S=QK^T$ |
| Scaling | $S'=S/\sqrt{d_k}$ |
| Softmax | $A=Softmax(S')$ |
| Context | $C=AV$ |
| Multi-Head | $Concat(head_i)W_O$ |

### Data Flow

```text
Encoder Output
   |
   +----> Wk ----> Key -----+
   |                        |
   +----> Wv ----> Value    |
                            |
Decoder Output              |
   |                        |
   +----> Wq ----> Query ---+
                            |
                            v
                    Q × K Transpose
                            |
                            v
                         Scaling
                            |
                            v
                         Softmax
                            |
                            v
                      Attention Weights
                            |
                            v
                      Weights × Value
                            |
                            v
                       Context Output
```

### Important Parameters

| Parameter | Fungsi |
|---|---|
| $d_{model}$ | Hidden dimension |
| $d_k$ | Query/Key dimension per head |
| $d_v$ | Value dimension per head |
| $h$ | Number of attention heads |
| $W_Q$ | Query projection |
| $W_K$ | Key projection |
| $W_V$ | Value projection |
| $W_O$ | Output projection |

### Important Principles

- Q berasal dari Decoder.
- K dan V berasal dari Encoder.
- Q dan K menentukan relevansi.
- V membawa informasi yang dikombinasikan.
- Softmax menghasilkan distribusi bobot.
- Cross-Attention menghubungkan dua representasi sequence.
- Setiap Decoder Layer memiliki Cross-Attention sendiri.
- Encoder Memory dapat digunakan kembali oleh seluruh Decoder Layers.

---

## 10. Knowledge Assessment

### Question 1 — Conceptual Understanding

Apa perbedaan paling mendasar antara Self-Attention dan Cross-Attention dalam Transformer?

Jelaskan sumber Query, Key, dan Value pada masing-masing mekanisme.

### Question 2 — Data Flow Analysis

Dalam sebuah Transformer terdapat:

- Encoder Output berukuran (20, 512).
- Decoder Hidden States berukuran (5, 512).
- Jumlah Attention Heads sebanyak 8.

Tentukan:

1. Shape Query.
2. Shape Key.
3. Shape Value.
4. Shape Attention Scores per head.
5. Shape Context per head.
6. Shape final Multi-Head Attention Output.

Asumsikan $d_k=d_v=512/8$.

### Question 3 — Numerical Calculation

Diketahui:

$$
Q=[1,0]
$$

$$
K=
\begin{bmatrix}
1&0\\
0&1
\end{bmatrix}
$$

$$
V=
\begin{bmatrix}
8&0\\
0&4
\end{bmatrix}
$$

Hitung:

1. Attention Scores.
2. Scaled Scores.
3. Attention Weights.
4. Context Representation.

Gunakan $d_k=2$.

### Question 4 — Architecture Analysis

Mengapa Cross-Attention menggunakan Query dari Decoder dan Key serta Value dari Encoder?

Apa yang akan berubah jika Query, Key, dan Value semuanya berasal dari Encoder?

### Question 5 — Advanced Understanding

Dalam Transformer dengan 6 Decoder Layers, apakah semua Decoder Layers menggunakan Encoder Memory yang sama?

Apakah proyeksi Query, Key, dan Value juga menggunakan parameter yang sama?

Jelaskan alasannya.

---

## 11. Assessment Answers and Explanations

### Answer 1

Self-Attention menggunakan satu sequence sebagai sumber Query, Key, dan Value.

Cross-Attention menggunakan dua sequence berbeda.

Pada Transformer Encoder-Decoder:

**Self-Attention Encoder:**

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
$$

**Self-Attention Decoder:**

$$
Q=DW_Q,\quad K=DW_K,\quad V=DW_V
$$

dengan causal masking.

**Cross-Attention:**

$$
Q=DW_Q
$$

$$
K=ZW_K
$$

$$
V=ZW_V
$$

Perbedaan utamanya adalah sumber informasi.

Cross-Attention memungkinkan Decoder mengakses informasi dari Encoder.

### Answer 2

Diketahui:

$$
L_k=20
$$

$$
L_q=5
$$

$$
d_{model}=512
$$

$$
h=8
$$

Dimensi setiap head:

$$
d_k=d_v=\frac{512}{8}=64
$$

Hasil:

**1. Query**

$$
Q \in \mathbb{R}^{5 \times 64}
$$

**2. Key**

$$
K \in \mathbb{R}^{20 \times 64}
$$

**3. Value**

$$
V \in \mathbb{R}^{20 \times 64}
$$

**4. Attention Scores**

$$
QK^T:
(5\times64)(64\times20)
$$

$$
=(5\times20)
$$

**5. Context**

$$
AV:
(5\times20)(20\times64)
$$

$$
=(5\times64)
$$

**6. Final Multi-Head Output**

Delapan head digabungkan:

$$
8\times64=512
$$

Sehingga:

$$
Output \in \mathbb{R}^{5\times512}
$$

### Answer 3

Diketahui:

$$
Q=[1,0]
$$

$$
K^T=
\begin{bmatrix}
1&0\\
0&1
\end{bmatrix}
$$

**1. Attention Scores**

$$
QK^T=[1,0]
$$

**2. Scaling**

$$
\sqrt{2}=1.4142
$$

$$
S'=[0.7071,0]
$$

**3. Softmax**

$$
A_1=
\frac{e^{0.7071}}
{e^{0.7071}+1}
\approx0.6698
$$

$$
A_2\approx0.3302
$$

Jadi:

$$
A=[0.6698,0.3302]
$$

**4. Context Representation**

$$
C=
[0.6698,0.3302]
\begin{bmatrix}
8&0\\
0&4
\end{bmatrix}
$$

$$
C=
[5.3584,1.3208]
$$

Interpretasi:

Value pertama memberikan kontribusi lebih besar karena mendapatkan Attention Weight lebih tinggi.

### Answer 4

Query berasal dari Decoder karena Decoder merupakan komponen yang sedang membentuk output dan menentukan kebutuhan informasinya.

Key dan Value berasal dari Encoder karena Encoder menyediakan representasi input yang telah diproses.

Jika semuanya berasal dari Encoder, mekanisme tersebut akan menjadi Self-Attention terhadap representasi Encoder, bukan Cross-Attention Decoder-Encoder.

Akibatnya, hubungan antara kebutuhan informasi Decoder dan sumber informasi Encoder tidak lagi dihitung dengan mekanisme yang sama.

### Answer 5

Ya. Dalam Transformer Encoder-Decoder standar, seluruh Decoder Layers dapat mengakses Encoder Memory yang sama.

Namun, masing-masing Decoder Layer memiliki parameter proyeksi Attention sendiri.

Secara matematis:

$$
K_l=ZW_{K,l}
$$

$$
V_l=ZW_{V,l}
$$

$$
Q_l=X_lW_{Q,l}
$$

dengan $l$ menunjukkan indeks Decoder Layer.

Karena:

$$
W_{K,1}\neq W_{K,2}
$$

dan:

$$
W_{V,1}\neq W_{V,2}
$$

maka Key dan Value yang dihasilkan dapat berbeda meskipun sumber Encoder Memory sama.

Demikian juga Query dapat berbeda karena Hidden States Decoder berubah pada setiap layer.

**Kesimpulan:** Encoder Memory digunakan bersama, tetapi setiap Decoder Layer mempelajari transformasi dan hubungan Attention tersendiri.

---

## References

### Primary Research Papers

1. Vaswani, A., et al. (2017). *Attention Is All You Need*. Advances in Neural Information Processing Systems (NeurIPS 2017).  
   https://arxiv.org/abs/1706.03762

### Technical Implementations and Explanations

2. Harvard NLP. *The Annotated Transformer*.  
   https://nlp.seas.harvard.edu/annotated-transformer/

### Documentation Standards

3. Open Knowledge Format. *OKF Specification v0.3*.  
   https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md

---

## Documentation Format and OKF Compliance Notes

Dokumen ini menggunakan struktur konseptual OKF v0.3 dengan ketentuan:

- YAML Frontmatter dimulai dan diakhiri dengan `---`.
- Field `type` disediakan sebagai metadata wajib.
- `title`, `description`, dan `tags` digunakan sebagai metadata tambahan.
- `sources` mencatat sumber referensi dengan `id` dan `resource`.
- Isi dokumen menggunakan struktur Markdown dan GFM Tables.
- Diagram menggunakan Mermaid dalam fenced code blocks.
- Persamaan menggunakan LaTeX yang didukung Obsidian.

**Batasan kompatibilitas:** OKF v0.3 merupakan format knowledge bundle, bukan standar khusus materi pembelajaran. Karena itu, struktur bab 1–11 merupakan organisasi konten dokumen ini, bukan kewajiban yang ditentukan OKF. Satu file Markdown dengan frontmatter `type` merupakan konsep OKF yang valid, tetapi belum dengan sendirinya membentuk keseluruhan bundle. Untuk membuat bundle lengkap, dapat ditambahkan `index.md` sebagai bundle metadata dan directory structure untuk konsep-konsep terkait.

WikiLinks Obsidian seperti `[[Self-Attention]]` dan `[[Multi-Head Attention]]` dapat digunakan sebagai navigasi lokal, tetapi bukan pengganti standard Markdown links dalam relasi antar-konsep OKF. Dokumen ini tidak mengklaim telah lolos validasi otomatis terhadap OKF conformance validator.
