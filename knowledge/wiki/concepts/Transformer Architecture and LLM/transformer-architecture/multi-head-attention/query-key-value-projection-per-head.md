---
id: okf:concept:transformer-llm:transformer-architecture:multi-head-attention:query-key-value-projection-per-head
type: Learning Material
title: "Query, Key, Value Projection per Head"
description: "Materi belajar tentang proyeksi Query, Key, dan Value per head pada Multi-Head Attention, dari aljabar linear dasar sampai GQA, dengan contoh numerik dan soal."
tags: [artificial-intelligence, deep-learning, transformer, multi-head-attention]
status: draft
generated: { by: claude/sonnet-5-6, at: "2027-01-01T00:00:00Z" }
sources:
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Vaswani et al. (2017), Attention Is All You Need"
  - id: bahdanau2014
    resource: https://arxiv.org/abs/1409.0473
    title: "Bahdanau, Cho, Bengio (2014), Neural Machine Translation by Jointly Learning to Align and Translate"
  - id: voita2019
    resource: https://arxiv.org/abs/1905.09418
    title: "Voita et al. (2019), Analyzing Multi-Head Self-Attention"
  - id: michel2019
    resource: https://arxiv.org/abs/1905.10650
    title: "Michel, Levy, Neubig (2019), Are Sixteen Heads Really Better than One?"
  - id: shazeer2019
    resource: https://arxiv.org/abs/1911.02150
    title: "Shazeer (2019), Fast Transformer Decoding: One Write-Head is All You Need"
  - id: ainslie2023
    resource: https://arxiv.org/abs/2305.13245
    title: "Ainslie et al. (2023), GQA: Training Generalized Multi-Query Transformer Models"
  - id: su2021
    resource: https://arxiv.org/abs/2104.09864
    title: "Su et al. (2021), RoFormer: Enhanced Transformer with Rotary Position Embedding"
  - id: elhage2021
    resource: https://transformer-circuits.pub/2021/framework/index.html
    title: "Elhage et al. (2021), A Mathematical Framework for Transformer Circuits"
  - id: pytorch-mha
    resource: https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html
    title: "Dokumentasi PyTorch, torch.nn.MultiheadAttention"
  - id: okf-spec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: "Open Knowledge Format, Specification v0.3"
---

# Query, Key, Value Projection per Head

**Bab:** Multi-Head Attention (MHA)

> [!info] Cara memakai materi ini
> Baca bagian 1 sampai 4 secara berurutan. Untuk mengulang cepat, buka [Cheatsheet](#9.%20Quick%20Reference%20Card). Untuk menguji diri, buka [Soal](#10.%20Knowledge%20Assessment).

**Tujuan pembelajaran.** Setelah mempelajari materi ini, pembaca mampu:

1. menjelaskan mengapa setiap head memerlukan proyeksi $Q$, $K$, dan $V$ sendiri;
2. menghitung dimensi (shape), jumlah parameter, dan output sebuah head;
3. mengimplementasikan proyeksi per head secara efisien;
4. membandingkan MHA, Multi-Query Attention (MQA), dan Grouped-Query Attention (GQA).

---

## 1. Prerequisite Knowledge and Fundamentals

### 1.1 Vektor, matriks, dan dot product

Sebuah **token** (potongan teks) direpresentasikan sebagai vektor berisi $d_{\text{model}}$ bilangan, disebut **embedding** atau **hidden state**. Kalimat berisi $n$ token membentuk matriks $X \in \mathbb{R}^{n \times d_{\text{model}}}$, dengan satu baris untuk satu token.

**Dot product** dua vektor berdimensi $d$ adalah:

$$
a \cdot b = \sum_{j=1}^{d} a_j b_j = \lVert a \rVert \, \lVert b \rVert \cos\theta
$$

| Simbol | Arti |
|---|---|
| $a, b$ | dua vektor berdimensi $d$ |
| $a_j, b_j$ | komponen ke-$j$ |
| $\lVert a \rVert$ | panjang (norm Euclidean) vektor |
| $\theta$ | sudut di antara kedua vektor |

- **Cara baca:** "a dot b sama dengan jumlah hasil kali komponen yang bersesuaian."
- **Intuisi:** nilainya besar jika arah kedua vektor serupa dan panjangnya besar. Jadi dot product **bukan** kemiripan arah murni, karena dipengaruhi norm.
- **Syarat:** kedua vektor berdimensi sama.
- **Peran:** menjadi dasar skor kecocokan antara Query dan Key.

### 1.2 Linear projection

**Linear projection** adalah perkalian vektor dengan matriks bobot yang dipelajari:

$$
y = x W, \qquad x \in \mathbb{R}^{1 \times d_{\text{in}}}, \; W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}
$$

- **Cara baca:** "y sama dengan x dikali W."
- **Arti simbol:** $x$ vektor input, $W$ matriks bobot, $y$ vektor output berdimensi $d_{\text{out}}$.
- **Intuisi:** setiap komponen $y$ adalah kombinasi berbobot dari seluruh komponen $x$. Matriks $W$ menentukan informasi mana yang diteruskan, diperkuat, atau diabaikan.
- **Syarat:** jumlah kolom $x$ sama dengan jumlah baris $W$.
- **Peran:** $Q$, $K$, dan $V$ dihasilkan oleh operasi ini.

> [!note] Istilah "projection"
> Dalam deep learning, "projection" berarti transformasi linear terpelajar. Ini tidak harus berupa proyeksi ortogonal dalam arti aljabar linear (yang mensyaratkan $P^2 = P$).

### 1.3 Softmax

$$
\operatorname{softmax}(s)_j = \frac{e^{s_j}}{\sum_{m=1}^{n} e^{s_m}}
$$

- **Cara baca:** "softmax s ke-j sama dengan e pangkat s-j dibagi jumlah e pangkat s-m untuk semua m."
- **Arti simbol:** $s$ vektor skor berukuran $n$, $s_j$ skor ke-$j$, $e$ basis logaritma natural.
- **Intuisi:** mengubah skor bebas menjadi bobot positif yang berjumlah 1. Selisih skor yang besar menghasilkan distribusi yang tajam.
- **Syarat:** berlaku untuk skor real berhingga. Posisi yang di-mask diberi skor $-\infty$ sehingga bobotnya 0, asalkan minimal satu posisi tidak di-mask.
- **Peran:** menghasilkan attention weights.

### 1.4 Attention secara umum

Attention awalnya dipakai pada neural machine translation agar decoder dapat melihat bagian input yang relevan, tidak hanya satu vektor ringkasan berukuran tetap.[^bahdanau2014] Transformer kemudian membangun arsitekturnya di atas attention tanpa recurrence maupun convolution.[^vaswani2017]

---

## 2. Problem Statement and Motivation

### 2.1 Masalah dasar

Makna sebuah token bergantung pada konteks. Pada kalimat **"Budi memberikan bukunya kepada Ani karena dia memintanya"**, kata "dia" perlu dihubungkan dengan token lain. Sebuah token juga dapat memiliki beberapa hubungan sekaligus: sintaksis, rujukan (coreference), dan posisi.

### 2.2 Keterbatasan pendekatan sebelumnya

| Pendekatan | Keterbatasan |
|---|---|
| RNN/LSTM | Diproses berurutan sehingga sulit diparalelkan. Dependensi jarak jauh sulit dipelajari. |
| CNN untuk teks | Jangkauan konteks per layer dibatasi ukuran kernel. |
| Attention tanpa proyeksi, yaitu $Q=K=V=X$ | Tidak ada parameter untuk mendefinisikan arti "relevan". Skor $x_a x_b^\top$ selalu simetris. |
| Single-head attention | Setiap query hanya menghasilkan satu distribusi bobot per layer. Beberapa jenis hubungan terpaksa dicampur dalam satu rata-rata berbobot. |

### 2.3 Mengapa proyeksi per head diperlukan

Proyeksi menyelesaikan dua masalah berbeda:

1. **Pemisahan peran ($Q$, $K$, $V$).** Apa yang *dicari* token, apa yang membuatnya *ditemukan*, dan apa yang *dikirimkannya* dapat berbeda.
2. **Pemisahan sudut pandang (per head).** Setiap head memiliki matriks sendiri, sehingga dapat mengukur relevansi dalam subspace representasi yang berbeda.[^vaswani2017]

Pada eksperimen translation di paper asli, dengan komputasi yang dibuat setara, BLEU pada development set adalah 24.9 untuk $h=1$ dan 25.8 untuk $h=8$. Namun nilai untuk $h=16$ dan $h=32$ turun ke 25.4, jadi head yang lebih banyak tidak selalu lebih baik.[^vaswani2017]

### 2.4 Signifikansi praktis

Mekanisme ini dipakai pada large language model, machine translation, Vision Transformer, speech recognition, dan pemodelan sekuens protein.

---

## 3. Definitions and Core Concepts

### 3.1 Definisi

| Istilah | Definisi |
|---|---|
| **Query** ($q$) | Vektor hasil proyeksi dari posisi yang sedang mengumpulkan informasi. |
| **Key** ($k$) | Vektor hasil proyeksi dari posisi sumber, dipakai untuk dicocokkan dengan query. |
| **Value** ($v$) | Vektor hasil proyeksi dari posisi sumber, dipakai sebagai isi yang digabungkan. |
| **Head** | Satu jalur attention dengan $W_i^Q$, $W_i^K$, $W_i^V$ sendiri. |
| **Head dimension** | $d_k$ untuk query dan key, $d_v$ untuk value. |
| **Output projection** ($W^O$) | Matriks yang mencampur hasil seluruh head. |

### 3.2 Analogi dan batasnya

Bayangkan pencarian di perpustakaan. **Query** adalah pertanyaan Anda, **Key** adalah label katalog, dan **Value** adalah isi buku.

> [!warning] Batas analogi
> Database mengambil record yang cocok. Attention melakukan **soft retrieval**: semua value yang tidak di-mask ikut dijumlahkan dengan bobot tertentu. Selain itu, $q$, $k$, dan $v$ tidak memiliki arti yang dirancang manusia. Artinya terbentuk dari training.

### 3.3 Konsep yang sering tertukar

| Sering disamakan | Perbedaan |
|---|---|
| $W^Q$ dan $Q$ | $W^Q$ adalah parameter model. $Q$ adalah activation yang berubah mengikuti input. |
| Attention weights dan $W$ | Attention weights dihitung ulang untuk setiap input. $W$ tetap saat inference. |
| "Head memotong embedding" | Yang dipotong adalah **hasil proyeksi**, bukan $X$. Setiap head tetap dapat membaca seluruh dimensi $X$. |
| Self-attention dan cross-attention | Pada self-attention, $Q,K,V$ berasal dari sekuens yang sama. Pada cross-attention, $Q$ dari satu sekuens, sedangkan $K,V$ dari sekuens lain. |
| Multi-head dan multi-layer | Head bekerja paralel dalam satu layer. Layer bekerja berurutan. |

---

## 4. Detailed Technical Explanation

### 4.1 Arsitektur

```mermaid
flowchart TB
    X["Input X : n x d_model"]
    subgraph H1["Head 1"]
        Q1["Q1 = X WQ1"]
        K1["K1 = X WK1"]
        V1["V1 = X WV1"]
        A1["Scaled Dot-Product Attention"]
        Q1 --> A1
        K1 --> A1
        V1 --> A1
    end
    subgraph Hh["Head h"]
        Qh["Qh = X WQh"]
        Kh["Kh = X WKh"]
        Vh["Vh = X WVh"]
        Ah["Scaled Dot-Product Attention"]
        Qh --> Ah
        Kh --> Ah
        Vh --> Ah
    end
    X --> Q1
    X --> K1
    X --> V1
    X --> Qh
    X --> Kh
    X --> Vh
    A1 -->|"Z1 : n x d_v"| C["Concat : n x h d_v"]
    Ah -->|"Zh : n x d_v"| C
    C --> O["Output projection WO"]
    O --> Y["Output : n x d_model"]
```

**Cara membaca diagram.** Input yang sama masuk ke semua head. Tiap head membuat tiga representasi, menghitung attention secara independen, lalu hasilnya digabung (concatenate) dan dicampur oleh $W^O$. Head 2 sampai $h-1$ tidak digambar, tetapi strukturnya sama.

### 4.2 Alur langkah demi langkah

1. **Proyeksi.** Hitung $Q_i$, $K_i$, $V_i$ untuk setiap head $i$.
2. **Scoring.** Hitung $Q_i K_i^\top$, yaitu skor setiap pasangan posisi.
3. **Scaling.** Bagi dengan $\sqrt{d_k}$.
4. **Masking** (jika ada). Causal mask mencegah posisi melihat token masa depan.
5. **Normalisasi.** Terapkan softmax per baris.
6. **Agregasi.** Kalikan bobot dengan $V_i$.
7. **Penggabungan.** Concatenate semua head, lalu kalikan dengan $W^O$.

### 4.3 Interaksi antar komponen

```mermaid
sequenceDiagram
    participant X as Token states
    participant P as Projection head i
    participant S as Scorer
    participant G as Aggregator
    participant O as Output projection
    X->>P: X (n x d_model)
    P->>S: Q_i dan K_i (n x d_k)
    P->>G: V_i (n x d_v)
    S->>G: Attention weights A_i (n x n)
    G->>O: Z_i (n x d_v)
    Note over O: Menggabungkan Z_1 sampai Z_h
```

$Q$ dan $K$ hanya menentukan **ke mana** perhatian diarahkan. $V$ menentukan **apa** yang dipindahkan. Elhage et al. menyebut dua jalur ini sebagai **QK circuit** dan **OV circuit**.[^elhage2021]

### 4.4 Implementasi efisien: satu matriks besar lalu reshape

Secara konsep ada $h$ matriks kecil untuk tiap peran. Dalam implementasi, matriks tersebut biasanya disatukan:

$$
W^Q = \big[\, W_1^Q \;\; W_2^Q \;\; \cdots \;\; W_h^Q \,\big] \in \mathbb{R}^{d_{\text{model}} \times h d_k}
$$

- **Cara baca:** "W-Q adalah gabungan menyamping dari W-Q head 1 sampai head h."
- **Intuisi dan hubungan:** $XW^Q = [Q_1 \; Q_2 \; \cdots \; Q_h]$, sehingga satu perkalian matriks besar memberikan hasil yang **identik** dengan $h$ perkalian kecil.
- **Syarat:** semua head memakai input yang sama dan $d_k$ yang sama.
- **Peran:** memanfaatkan paralelisme GPU. Berlaku sama untuk $W^K$ dan $W^V$.

Perubahan shape untuk batch berukuran $B$:

```mermaid
flowchart LR
    A["X<br/>B, n, d_model"] -->|"linear"| B["Q<br/>B, n, h*d_k"]
    B -->|"reshape"| C["B, n, h, d_k"]
    C -->|"transpose"| D["B, h, n, d_k"]
```

### 4.5 Asumsi, kelebihan, dan keterbatasan

**Asumsi umum** (konvensi, bukan keharusan matematis): $d_k = d_v = d_{\text{model}}/h$, dengan $d_{\text{model}}$ habis dibagi $h$.

**Kelebihan**

- Setiap head dapat mempelajari kriteria relevansi yang berbeda.
- Seluruh head dapat dihitung paralel.
- Dengan $h d_k = d_{\text{model}}$, biayanya sebanding dengan single-head berdimensi penuh.[^vaswani2017]

**Keterbatasan**

- Tidak ada jaminan bahwa tiap head mempelajari hal berbeda. Redundansi dapat terjadi.
- Sebagian head dapat di-prune dengan dampak kecil pada model yang diteliti.[^michel2019] Voita et al. menemukan sebagian head punya peran yang dapat dikenali, misalnya sintaksis dan posisi.[^voita2019]
- Rank skor per head dibatasi oleh $d_k$ (lihat 5.6).
- Biaya attention tumbuh kuadratik terhadap $n$.
- Attention weights tidak otomatis menjadi penjelasan kausal atas keputusan model.

### 4.6 Varian: MHA, MQA, dan GQA

Saat autoregressive decoding, $K$ dan $V$ token lama disimpan dalam **KV cache**. Ukurannya sebanding dengan jumlah head key/value ($h_{kv}$).

| Varian | Jumlah head Q | Jumlah head K/V | Sifat |
|---|---|---|---|
| MHA | $h$ | $h$ | Paling ekspresif, cache terbesar |
| GQA[^ainslie2023] | $h$ | $g$, dengan $1 < g < h$ | Kompromi kualitas dan efisiensi |
| MQA[^shazeer2019] | $h$ | 1 | Cache terkecil, berpotensi menurunkan kualitas |

```mermaid
flowchart TB
    subgraph MHA["MHA"]
        a1["Q1"] --> b1["KV1"]
        a2["Q2"] --> b2["KV2"]
        a3["Q3"] --> b3["KV3"]
        a4["Q4"] --> b4["KV4"]
    end
    subgraph GQA["GQA, 2 grup"]
        c1["Q1"] --> d1["KV grup A"]
        c2["Q2"] --> d1
        c3["Q3"] --> d2["KV grup B"]
        c4["Q4"] --> d2
    end
    subgraph MQA["MQA"]
        e1["Q1"] --> f1["KV bersama"]
        e2["Q2"] --> f1
        e3["Q3"] --> f1
        e4["Q4"] --> f1
    end
```

**Cara membaca diagram.** Panah menunjukkan pasangan K/V yang dibaca setiap query head. Semakin banyak query head berbagi K/V, semakin kecil cache.

### 4.7 Positional information

Attention tanpa informasi posisi tidak mengetahui urutan token. Salah satu solusinya, **Rotary Position Embedding (RoPE)**, merotasi $Q$ dan $K$ per head sesuai posisinya sebelum dot product, sedangkan $V$ tidak dirotasi.[^su2021]

### 4.8 Use cases

| Use case | Sumber Q | Sumber K dan V |
|---|---|---|
| Encoder (BERT) | teks input | teks input |
| Decoder LLM | token saat ini | token saat ini dan sebelumnya |
| Translation (cross-attention) | decoder | output encoder |
| Vision Transformer | patch gambar | patch gambar |

---

## 5. Mathematical Formulations and Equations

Konvensi di sini adalah **row vector**. Notasi paper asli menulis $QW_i^Q$, dengan $Q$ sebagai input sebelum proyeksi.[^vaswani2017] Di sini input ditulis $X$ agar tidak tertukar dengan hasil proyeksi.

### 5.1 Tabel simbol global

| Simbol | Arti | Shape atau nilai |
|---|---|---|
| $n$ | panjang sekuens | skalar |
| $m$ | panjang sekuens sumber (cross-attention) | skalar |
| $d_{\text{model}}$ | dimensi hidden state | skalar |
| $h$ | jumlah head | skalar |
| $i$ | indeks head | $1, \dots, h$ |
| $d_k, d_v$ | dimensi query/key dan value | skalar |
| $X$ | input layer | $n \times d_{\text{model}}$ |
| $W_i^Q, W_i^K$ | bobot proyeksi query dan key | $d_{\text{model}} \times d_k$ |
| $W_i^V$ | bobot proyeksi value | $d_{\text{model}} \times d_v$ |
| $Q_i, K_i$ | query dan key head $i$ | $n \times d_k$ |
| $V_i$ | value head $i$ | $n \times d_v$ |
| $A_i$ | attention weights | $n \times n$ |
| $Z_i$ | output head $i$ | $n \times d_v$ |
| $W^O$ | output projection | $h d_v \times d_{\text{model}}$ |

### 5.2 Proyeksi per head

$$
Q_i = X W_i^Q, \qquad K_i = X W_i^K, \qquad V_i = X W_i^V
$$

- **Cara baca:** "Q head ke-i sama dengan X dikali matriks bobot query head ke-i", demikian pula untuk K dan V.
- **Arti simbol:** lihat tabel 5.1.
- **Hubungan:** ketiganya berasal dari $X$ yang sama, tetapi dengan bobot berbeda. Baris ke-$a$ dari $Q_i$ hanya bergantung pada token ke-$a$.
- **Intuisi:** setiap head melihat token melalui tiga "lensa" terpelajar.
- **Syarat:** bentuk ini untuk self-attention tanpa bias. Dengan bias, $Q_i = X W_i^Q + \mathbf{1} b_i^{Q}$, dengan $b_i^Q \in \mathbb{R}^{1 \times d_k}$ vektor bias dan $\mathbf{1}$ vektor kolom berisi $n$ angka 1.
- **Peran:** inti topik ini.

Untuk **cross-attention**:

$$
Q_i = X_{\text{tgt}} W_i^Q, \qquad K_i = X_{\text{src}} W_i^K, \qquad V_i = X_{\text{src}} W_i^V
$$

- **Cara baca:** "query dari sekuens target, key dan value dari sekuens sumber."
- **Arti simbol:** $X_{\text{tgt}} \in \mathbb{R}^{n \times d_{\text{model}}}$, $X_{\text{src}} \in \mathbb{R}^{m \times d_{\text{model}}}$.
- **Intuisi:** target bertanya, sumber menjawab.
- **Syarat:** $K_i$ dan $V_i$ harus memiliki jumlah baris yang sama ($m$). Akibatnya $A_i$ berukuran $n \times m$.
- **Peran:** menghubungkan encoder dan decoder.

### 5.3 Scaled dot-product attention per head

$$
A_i = \operatorname{softmax}\!\left( \frac{Q_i K_i^\top}{\sqrt{d_k}} + M \right), \qquad Z_i = A_i V_i
$$

- **Cara baca:** "A-i sama dengan softmax dari Q-i kali K-i transpose, dibagi akar d-k, ditambah mask M. Z-i sama dengan A-i kali V-i."
- **Arti simbol:** $M$ matriks mask bernilai $0$ (boleh dilihat) atau $-\infty$ (diblokir). $K_i^\top$ transpose dari $K_i$.
- **Hubungan:** elemen $(a,b)$ dari $Q_i K_i^\top$ adalah $q_a \cdot k_b$. Baris ke-$a$ dari $Z_i$ adalah $\sum_b A_i[a,b] \, v_b$.
- **Intuisi:** cocokkan, normalisasi, lalu ambil rata-rata berbobot.
- **Syarat:** softmax diterapkan per baris, dan tiap baris punya minimal satu posisi yang tidak diblokir.
- **Peran:** memakai hasil proyeksi untuk mencampur informasi antar posisi.

### 5.4 Alasan pembagian dengan akar d-k

Jika komponen $q$ dan $k$ independen, ber-mean 0, dan ber-variance 1, maka:[^vaswani2017]

$$
\mathbb{E}[q \cdot k] = 0, \qquad \operatorname{Var}(q \cdot k) = d_k, \qquad \operatorname{Var}\!\left(\frac{q \cdot k}{\sqrt{d_k}}\right) = 1
$$

- **Cara baca:** "nilai harapan q dot k adalah nol, variance-nya d-k, dan setelah dibagi akar d-k variance-nya satu."
- **Arti simbol:** $\mathbb{E}$ nilai harapan, $\operatorname{Var}$ variance.
- **Intuisi:** tanpa scaling, skor membesar seiring $d_k$, softmax menjadi sangat tajam, dan gradient mengecil.
- **Syarat:** asumsi statistik ini ideal, misalnya mendekati kondisi saat inisialisasi. Setelah training, asumsi tersebut tidak dijamin.
- **Peran:** menstabilkan training.

### 5.5 Penggabungan head

$$
\operatorname{MHA}(X) = \operatorname{Concat}(Z_1, \dots, Z_h)\, W^O = \sum_{i=1}^{h} Z_i W_i^O
$$

- **Cara baca:** "MHA dari X sama dengan gabungan Z-1 sampai Z-h dikali W-O, setara dengan jumlah Z-i dikali blok W-O ke-i."
- **Arti simbol:** $W_i^O \in \mathbb{R}^{d_v \times d_{\text{model}}}$ adalah blok baris ke-$i$ dari $W^O$.
- **Intuisi:** setiap head menulis kontribusinya kembali ke ruang $d_{\text{model}}$.
- **Syarat:** semua $Z_i$ memiliki jumlah baris yang sama.
- **Peran:** memulihkan dimensi agar dapat dijumlahkan dengan residual connection.

### 5.6 Skor sebagai bilinear form

Untuk token $a$ dan $b$, dengan $x_a$ baris ke-$a$ dari $X$:

$$
s_i(a,b) = \frac{x_a \, M_i \, x_b^\top}{\sqrt{d_k}}, \qquad M_i = W_i^Q (W_i^K)^\top, \qquad \operatorname{rank}(M_i) \le d_k
$$

- **Cara baca:** "skor head i untuk pasangan a dan b adalah x-a kali M-i kali x-b transpose, dibagi akar d-k."
- **Arti simbol:** $s_i(a,b)$ skor sebelum softmax, $M_i \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$ matriks interaksi (berbeda dari mask $M$ pada 5.3).
- **Hubungan dan intuisi:** head mendefinisikan ukuran kecocokan sendiri melalui $M_i$. Karena umumnya $M_i \ne M_i^\top$, maka $s_i(a,b) \ne s_i(b,a)$.
- **Syarat:** tanpa bias dan tanpa transformasi tambahan seperti RoPE.
- **Peran:** menjelaskan keterbatasan $d_k$ kecil. Skor hanya dapat memakai paling banyak $d_k$ arah interaksi.

> [!tip] Konsekuensi penting
> Untuk matriks $R$ yang invertible, mengganti $W_i^Q$ dengan $W_i^Q R$ dan $W_i^K$ dengan $W_i^K R^{-\top}$ menghasilkan $M_i$ yang sama. Jadi komponen individual query atau key tidak memiliki arti yang unik.

### 5.7 Jumlah parameter dan biaya komputasi

$$
N_{\text{param}} = \underbrace{h\, d_{\text{model}} (2 d_k + d_v)}_{Q,\,K,\,V} + \underbrace{h\, d_v\, d_{\text{model}}}_{W^O}
$$

- **Cara baca:** "jumlah parameter sama dengan parameter Q, K, V ditambah parameter output projection."
- **Hubungan:** jika $d_k = d_v = d_{\text{model}}/h$, maka $N_{\text{param}} = 4 d_{\text{model}}^2$. Jumlah ini tidak bergantung pada $h$.
- **Intuisi:** menambah head berarti membagi kapasitas yang sama menjadi bagian lebih kecil.
- **Syarat:** MHA standar tanpa bias.
- **Peran:** perencanaan memori.

$$
C \approx \underbrace{n\, d_{\text{model}}\, h (2d_k + d_v)}_{\text{proyeksi}} + \underbrace{n^2 h (d_k + d_v)}_{\text{attention}} + \underbrace{n\, h\, d_v\, d_{\text{model}}}_{\text{output}}
$$

- **Cara baca:** "biaya kira-kira sama dengan biaya proyeksi, ditambah attention, ditambah output."
- **Arti simbol:** $C$ jumlah operasi multiply-accumulate untuk satu sekuens.
- **Intuisi:** proyeksi tumbuh linear terhadap $n$, attention tumbuh kuadratik.
- **Syarat:** self-attention penuh, tanpa cache, softmax dan bias diabaikan.
- **Peran:** menunjukkan kapan attention menjadi bottleneck.

### 5.8 Gradient ke matriks proyeksi

$$
\frac{\partial \mathcal{L}}{\partial W_i^Q} = X^\top \frac{\partial \mathcal{L}}{\partial Q_i}
$$

- **Cara baca:** "turunan loss terhadap W-Q head i sama dengan X transpose dikali turunan loss terhadap Q-i."
- **Arti simbol:** $\mathcal{L}$ loss function.
- **Intuisi:** bobot diperbarui berdasarkan input yang masuk dan arah perubahan query yang menurunkan loss.
- **Syarat:** $Q_i = XW_i^Q$ dan $\mathcal{L}$ terdiferensialkan. Rumus serupa berlaku untuk $K$ dan $V$.
- **Peran:** menunjukkan bahwa setiap head belajar lewat sinyal gradient-nya sendiri.

### 5.9 Ukuran KV cache

$$
\text{Bytes} = 2 \cdot L \cdot h_{kv} \cdot d_k \cdot n \cdot B \cdot p
$$

- **Cara baca:** "ukuran cache adalah dua, kali jumlah layer, head KV, dimensi head, panjang sekuens, batch, dan byte per angka."
- **Arti simbol:** angka 2 untuk $K$ dan $V$, $L$ jumlah layer, $h_{kv}$ jumlah head K/V, $B$ batch size, $p$ byte per elemen.
- **Intuisi:** cache berkurang sebanding dengan pengurangan $h_{kv}$.
- **Syarat:** $d_v = d_k$, cache penuh tanpa kompresi atau sliding window.
- **Peran:** dasar motivasi MQA dan GQA.

---

## 6. Diagrams and Visual Explanations

Diagram utama berada di [bagian 4](#4.%20Detailed%20Technical%20Explanation). Diagram berikut merangkum **asal dan fungsi** tiap proyeksi dalam satu head.

```mermaid
flowchart LR
    xa["Token penerima a"] -->|"WQ"| q["query a"]
    xb["Token sumber b"] -->|"WK"| k["key b"]
    xb -->|"WV"| v["value b"]
    q --> s["Skor: seberapa relevan b bagi a"]
    k --> s
    s -->|"softmax atas semua b"| w["Bobot"]
    w --> z["Output a: jumlah berbobot"]
    v --> z
```

**Penjelasan.** Token penerima hanya menyumbang query. Token sumber menyumbang key (untuk penilaian) dan value (untuk isi). Pada self-attention, setiap token menjalankan kedua peran sekaligus.

Ilustrasi teks untuk pembagian dimensi dengan $d_{\text{model}}=8$ dan $h=4$:

```text
x (8 angka)
   |
   |  x W^Q   (W^Q: 8 x 8, setiap output membaca semua input)
   v
[ q1 q1 | q2 q2 | q3 q3 | q4 q4 ]
  head1   head2   head3   head4
```

---

## 7. Numerical Examples and Practical Illustrations

### 7.1 Contoh lengkap: dua head

Ditetapkan $n=3$, $d_{\text{model}}=4$, $h=2$, $d_k=d_v=2$, tanpa bias dan tanpa mask. Semua bobot dipilih agar mudah dihitung, bukan hasil training.

$$
X = \begin{bmatrix} 1&0&1&0 \\ 0&1&0&1 \\ 1&1&0&0 \end{bmatrix}
$$

$$
W_1^Q = \begin{bmatrix}1&0\\0&1\\1&0\\0&0\end{bmatrix},\;
W_1^K = \begin{bmatrix}0&1\\1&0\\0&0\\0&1\end{bmatrix},\;
W_1^V = \begin{bmatrix}1&0\\0&0\\0&1\\0&0\end{bmatrix}
$$

$$
W_2^Q = \begin{bmatrix}0&0\\0&1\\1&0\\0&1\end{bmatrix},\;
W_2^K = \begin{bmatrix}1&0\\0&0\\0&1\\1&0\end{bmatrix},\;
W_2^V = \begin{bmatrix}0&0\\1&0\\0&0\\0&1\end{bmatrix}
$$

#### Langkah 1: proyeksi

Karena $X$ berisi 0 dan 1, setiap hasil adalah jumlah baris $W$ yang bersesuaian. Contoh: token 1 adalah $[1,0,1,0]$, sehingga $q_1$ pada head 1 adalah baris 1 ditambah baris 3, yaitu $[1,0]+[1,0]=[2,0]$.

| Token | Head 1: q | k | v | Head 2: q | k | v |
|---|---|---|---|---|---|---|
| 1 | [2, 0] | [0, 1] | [1, 1] | [1, 0] | [1, 1] | [0, 0] |
| 2 | [0, 1] | [1, 1] | [0, 0] | [0, 2] | [1, 0] | [1, 1] |
| 3 | [1, 1] | [1, 1] | [1, 0] | [0, 1] | [1, 0] | [1, 0] |

#### Langkah 2: skor

$$
Q_1K_1^\top = \begin{bmatrix}0&2&2\\1&1&1\\1&2&2\end{bmatrix}, \qquad
Q_2K_2^\top = \begin{bmatrix}1&1&1\\2&0&0\\1&0&0\end{bmatrix}
$$

#### Langkah 3: scaling dan softmax

Bagi dengan $\sqrt{2} \approx 1.4142$. Contoh baris 1 head 1:

- skor terskala: $[0,\; 1.4142,\; 1.4142]$
- eksponensial: $[1,\; 4.1133,\; 4.1133]$, jumlahnya $9.2265$
- bobot: $[0.1084,\; 0.4458,\; 0.4458]$

$$
A_1 \approx \begin{bmatrix}0.1084&0.4458&0.4458\\0.3333&0.3333&0.3333\\0.1978&0.4011&0.4011\end{bmatrix}, \quad
A_2 \approx \begin{bmatrix}0.3333&0.3333&0.3333\\0.6728&0.1636&0.1636\\0.5035&0.2483&0.2483\end{bmatrix}
$$

#### Langkah 4: agregasi value

Contoh token 1 pada head 1:

$$
z_1 = 0.1084\,[1,1] + 0.4458\,[0,0] + 0.4458\,[1,0] = [0.5542,\; 0.1084]
$$

$$
Z_1 \approx \begin{bmatrix}0.5542&0.1084\\0.6667&0.3333\\0.5989&0.1978\end{bmatrix}, \quad
Z_2 \approx \begin{bmatrix}0.6667&0.3333\\0.3272&0.1636\\0.4965&0.2483\end{bmatrix}
$$

#### Langkah 5: concatenate dan output projection

Dengan $W^O = I_4$ (matriks identitas, hanya untuk penyederhanaan):

$$
\operatorname{MHA}(X) \approx \begin{bmatrix}
0.5542&0.1084&0.6667&0.3333\\
0.6667&0.3333&0.3272&0.1636\\
0.5989&0.1978&0.4965&0.2483
\end{bmatrix}
$$

#### Interpretasi

- Token 1 pada head 1 lebih memperhatikan token 2 dan 3, sedangkan pada head 2 perhatiannya merata.
- Token 2 sebaliknya: merata pada head 1, tetapi condong ke token 1 pada head 2.
- Input sama, proyeksi berbeda, sehingga pola perhatian berbeda.

### 7.2 Reproduksi dengan NumPy

```python
import numpy as np

def softmax(s):
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

X = np.array([[1,0,1,0], [0,1,0,1], [1,1,0,0]], float)
W1Q = np.array([[1,0],[0,1],[1,0],[0,0]], float)
W1K = np.array([[0,1],[1,0],[0,0],[0,1]], float)
W1V = np.array([[1,0],[0,0],[0,1],[0,0]], float)
W2Q = np.array([[0,0],[0,1],[1,0],[0,1]], float)
W2K = np.array([[1,0],[0,0],[0,1],[1,0]], float)
W2V = np.array([[0,0],[1,0],[0,0],[0,1]], float)

# Gabungkan bobot semua head, lalu proyeksikan sekali
WQ = np.concatenate([W1Q, W2Q], axis=1)
WK = np.concatenate([W1K, W2K], axis=1)
WV = np.concatenate([W1V, W2V], axis=1)
WO = np.eye(4)

def mha(X, WQ, WK, WV, WO, h):
    n = X.shape[0]
    split = lambda M: M.reshape(n, h, -1).transpose(1, 0, 2)  # h, n, d
    Q, K, V = split(X @ WQ), split(X @ WK), split(X @ WV)
    A = softmax(Q @ K.transpose(0, 2, 1) / np.sqrt(Q.shape[-1]))
    Z = (A @ V).transpose(1, 0, 2).reshape(n, -1)
    return Z @ WO, A

Y, A = mha(X, WQ, WK, WV, WO, h=2)
print(np.round(A, 4))
print(np.round(Y, 4))
```

> [!note] Catatan framework
> `torch.nn.MultiheadAttention` menyediakan mekanisme ini, dengan `bias=True` secara default dan `batch_first=False` secara default.[^pytorch-mha] Layer linear PyTorch menyimpan bobot dengan shape `(out, in)`, yaitu transpose dari konvensi dokumen ini.

### 7.3 Parameter pada konfigurasi paper asli

Untuk $d_{\text{model}}=512$, $h=8$, $d_k=d_v=64$:[^vaswani2017]

1. Satu matriks per head: $512 \times 64 = 32\,768$.
2. $Q,K,V$ per head: $3 \times 32\,768 = 98\,304$.
3. Delapan head: $8 \times 98\,304 = 786\,432$.
4. $W^O$: $512 \times 512 = 262\,144$.
5. Total: $1\,048\,576 = 4 \times 512^2$.

### 7.4 Penghematan KV cache

Konfigurasi **ilustratif**: $L=32$, $h=32$, $d_k=128$, $n=4096$, $B=1$, FP16 ($p=2$).

| Varian | $h_{kv}$ | Perhitungan | Ukuran |
|---|---|---|---|
| MHA | 32 | $2 \cdot 32 \cdot 32 \cdot 128 \cdot 4096 \cdot 2$ | 2 GiB |
| GQA | 8 | seperempat dari MHA | 512 MiB |
| MQA | 1 | 1/32 dari MHA | 64 MiB |

### 7.5 Ilustrasi konseptual

Pada kalimat "Kucing itu tidur karena **ia** lelah", satu head *dapat* belajar menghubungkan "ia" dengan "Kucing", sementara head lain memperhatikan kata tetangga. Ini hanya ilustrasi. Peran head pada model nyata harus diperiksa secara empiris.

---

## 8. Summary and Key Takeaways

1. Setiap head memiliki **tiga proyeksi sendiri**: $W_i^Q$, $W_i^K$, $W_i^V$.
2. $Q$ dan $K$ menentukan bobot perhatian. $V$ menentukan informasi yang dipindahkan.
3. Head membaca seluruh $X$. Pembagian dimensi terjadi pada hasil proyeksi.
4. Implementasi "satu linear lalu reshape" identik secara matematis dengan proyeksi terpisah.
5. Dengan $h d_k = d_{\text{model}}$, jumlah parameter tidak bergantung pada $h$.
6. Spesialisasi head dapat muncul, tetapi tidak dijamin.
7. GQA dan MQA mengurangi KV cache dengan berbagi proyeksi dan head K/V.

**Alur keterkaitan:** proyeksi menghasilkan $Q,K,V$, lalu skor $QK^\top$, scaling, softmax, agregasi $V$, concatenate, dan $W^O$.

---

## 9. Quick Reference Card

### Definisi dan terminologi

| Istilah | Fungsi singkat |
|---|---|
| Query | apa yang dicari posisi penerima |
| Key | dasar pencocokan posisi sumber |
| Value | isi yang dikirim posisi sumber |
| Head | jalur attention independen |
| $W^O$ | mencampur hasil semua head |
| QK circuit | menentukan ke mana melihat |
| OV circuit | menentukan apa yang dipindahkan |
| KV cache | simpanan K dan V saat decoding |

### Persamaan inti

$$
Q_i = XW_i^Q,\; K_i = XW_i^K,\; V_i = XW_i^V
$$

$$
Z_i = \operatorname{softmax}\!\left(\frac{Q_iK_i^\top}{\sqrt{d_k}} + M\right) V_i
$$

$$
\operatorname{MHA}(X) = \operatorname{Concat}(Z_1,\dots,Z_h)\,W^O
$$

### Simbol dan parameter

| Simbol | Arti | Pengaruh |
|---|---|---|
| $d_{\text{model}}$ | lebar model | kapasitas dan biaya |
| $h$ | jumlah query head | variasi pola perhatian |
| $h_{kv}$ | jumlah head K/V | ukuran cache |
| $d_k$ | dimensi query/key | rank skor per head |
| $d_v$ | dimensi value | lebar informasi per head |
| $n$ | panjang sekuens | biaya attention kuadratik |
| $M$ | mask | membatasi posisi yang terlihat |

### Algoritma

1. Proyeksikan.
2. Reshape menjadi $(B, h, n, d)$.
3. Hitung skor, scale, mask, softmax.
4. Kalikan dengan $V$.
5. Transpose, gabungkan, kalikan $W^O$.

### Prinsip dasar

- Parameter MHA tanpa bias: $4d_{\text{model}}^2$ jika $d_k=d_v=d_{\text{model}}/h$.
- Softmax dilakukan pada sumbu key (per baris query).
- Bagi dengan $\sqrt{d_k}$, bukan $\sqrt{d_{\text{model}}}$.

---

## 10. Knowledge Assessment

**Soal 1 (Konseptual).** Mengapa tidak cukup memotong $X$ menjadi $h$ bagian, lalu menjalankan attention pada tiap potongan tanpa proyeksi? Berikan minimal dua alasan.

**Soal 2 (Numerik).** Sebuah MHA memiliki $d_{\text{model}}=768$ dan $h=12$, dengan $d_k=d_v=d_{\text{model}}/h$. Proyeksi $Q,K,V,O$ semuanya memakai bias. Berapa $d_k$ dan jumlah total parameternya?

**Soal 3 (Numerik).** Diberikan $x_a=[1,0,1]$ dan

$$
W^Q=\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}
$$

Dua posisi sumber memiliki $k_1=[1,0]$, $k_2=[0,1]$, $v_1=[10,0]$, $v_2=[0,10]$. Hitung $q_a$, attention weights, dan output head.

**Soal 4 (Analitis).** Jika sebuah head dipaksa memakai $W_i^Q=W_i^K$, sifat apa yang muncul pada skor sebelum softmax? Apakah attention weights juga pasti memiliki sifat yang sama?

**Soal 5 (Numerik dan analitis).** Model memiliki $L=24$, $h=16$, $d_k=64$, $n=8192$, $B=4$, FP16. Hitung ukuran KV cache untuk MHA dan GQA dengan $h_{kv}=4$. Apa trade-off-nya?

---

## 11. Assessment Answers and Explanations

### Jawaban 1

- **Tidak ada pencampuran terpelajar.** Head ke-$i$ hanya dapat melihat potongan dimensinya sendiri, sedangkan $W_i^Q$ dapat mengombinasikan seluruh dimensi.
- **Tidak ada pemisahan peran.** $Q=K=V$ membuat skor mentah simetris.
- **Kriteria relevansi tidak dapat dipelajari di dalam attention.** Tanpa $W$, ukuran kecocokan hanyalah dot product biasa atas potongan tetap.

### Jawaban 2

1. $d_k = 768/12 = 64$.
2. Gabungan semua head untuk satu peran: bobot $768 \times 768 = 589\,824$.
3. Bias untuk satu peran: $768$. Totalnya $590\,592$.
4. Empat proyeksi ($Q,K,V,O$): $4 \times 590\,592 = 2\,362\,368$.

### Jawaban 3

1. $q_a$ = baris 1 + baris 3 dari $W^Q$ = $[1,0]+[1,1]=[2,1]$.
2. Skor: $q_a\cdot k_1 = 2$ dan $q_a \cdot k_2 = 1$.
3. Terskala dengan $\sqrt2$: $[1.4142,\; 0.7071]$.
4. Eksponensial: $[4.1133,\; 2.0281]$, jumlahnya $6.1414$.
5. Bobot: $[0.6698,\; 0.3302]$.
6. Output: $0.6698\,[10,0] + 0.3302\,[0,10] = [6.698,\; 3.302]$.

### Jawaban 4

$M_i = W_i^Q (W_i^Q)^\top$ bersifat simetris dan positive semidefinite. Akibatnya $s(a,b)=s(b,a)$ dan $s(a,a) \ge 0$.

Attention weights **belum tentu** simetris, karena softmax menormalisasi tiap baris dengan penyebut yang berbeda. Perhatikan juga bahwa $s(a,a)$ tidak selalu menjadi skor terbesar pada barisnya, sebab norm vektor lain dapat lebih besar.

### Jawaban 5

Untuk MHA:

$$
2 \cdot 24 \cdot 16 \cdot 64 \cdot 8192 \cdot 4 \cdot 2 = 3\,221\,225\,472 \text{ byte} = 3 \text{ GiB}
$$

Untuk GQA dengan $h_{kv}=4$, ukurannya seperempat, yaitu $805\,306\,368$ byte atau $768$ MiB.

**Trade-off:** memori dan bandwidth berkurang, tetapi empat query head harus berbagi satu pasangan K/V sehingga keragaman representasi berkurang. Dampaknya pada kualitas bergantung pada model dan training, sehingga perlu diukur.[^ainslie2023]

---

## References

Tautan lengkap setiap sumber tercatat pada field `sources` di frontmatter.

- Bahdanau et al. (2014): <https://arxiv.org/abs/1409.0473>
- Vaswani et al. (2017): <https://arxiv.org/abs/1706.03762>
- Voita et al. (2019): <https://arxiv.org/abs/1905.09418>
- Michel et al. (2019): <https://arxiv.org/abs/1905.10650>
- Shazeer (2019): <https://arxiv.org/abs/1911.02150>
- Ainslie et al. (2023): <https://arxiv.org/abs/2305.13245>
- Su et al. (2021): <https://arxiv.org/abs/2104.09864>
- Elhage et al. (2021): <https://transformer-circuits.pub/2021/framework/index.html>
- PyTorch MultiheadAttention: <https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html>
- OKF Specification v0.3: <https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md>

> [!warning] Status verifikasi
> Dokumen ini dibuat oleh AI dan belum ditinjau manusia (`status: draft`, tanpa field `verified`). Hanya spesifikasi OKF yang dibuka saat penyusunan. Rujukan akademik ditulis dari pengetahuan model, jadi periksa ke sumber asli sebelum dikutip.

## Catatan Kepatuhan Format

- **OKF v0.3:** memakai frontmatter dengan `type`, `sources`, dan footnote berlabel `id` sumber.[^okf-spec]
- **WikiLinks:** sengaja tidak dipakai, karena OKF tidak menganggap `[[...]]` sebagai link. Tautan internal memakai link Markdown standar.
- **LaTeX dan callout:** didukung Obsidian, tetapi berada di luar dialek body OKF (CommonMark dengan tabel dan footnote GFM). Pada renderer lain, rumus dapat tampil sebagai teks mentah dan callout sebagai blockquote biasa.
- **Mermaid:** ditulis sebagai fenced code block, sehingga tetap terbaca sebagai teks pada renderer tanpa Mermaid.

[^vaswani2017]: Vaswani et al. (2017), Attention Is All You Need
[^bahdanau2014]: Bahdanau et al. (2014), Neural Machine Translation
[^voita2019]: Voita et al. (2019), Analyzing Multi-Head Self-Attention
[^michel2019]: Michel et al. (2019), Are Sixteen Heads Really Better than One?
[^shazeer2019]: Shazeer (2019), Fast Transformer Decoding
[^ainslie2023]: Ainslie et al. (2023), GQA
[^su2021]: Su et al. (2021), RoFormer
[^elhage2021]: Elhage et al. (2021), A Mathematical Framework for Transformer Circuits
[^pytorch-mha]: Dokumentasi PyTorch, torch.nn.MultiheadAttention
[^okf-spec]: Open Knowledge Format, Specification v0.3