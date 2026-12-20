---
id: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:dot-product-attention
title: "Dot-Product Attention"
type: concept
status: active
confidence: 0.94
tags:
  - transformer
  - large-language-model
  - attention-mechanism
  - dot-product-attention
  - multiplicative-attention
created_at: "2026-12-13T00:00:00Z"
updated_at: "2026-12-20T19:45:53Z"
sources:
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
  - path: raw/papers/arXiv-1706.03762v7/model_architecture.tex
    title: Transformer Model Architecture (Attention Variants Comparison)
    credibility: high
relations:
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:scaled-dot-product-attention
    type: relates_to
    note: Scaled Dot-Product Attention merupakan pengembangan langsung dari Dot-Product Attention dengan tambahan faktor 1/sqrt(d_k)
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:attention-score
    type: relates_to
    note: Dot-Product Attention mendefinisikan fungsi skor kecocokan berbasis hasil kali titik (q^T k)
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:query-key-dan-value
    type: depends_on
    note: Memerlukan representasi vektor Query, Key, dan Value dengan dimensi Q dan K yang identik
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:softmax-function
    type: depends_on
    note: Menggunakan fungsi softmax untuk mengubah skor dot product menjadi bobot probabilitas
generated:
  by: gemini:hydrogen
  at: "2026-12-20T00:00:00+07:00"
---

# Dot-Product Attention

> [!ABSTRACT] Ringkasan Singkat
> **Dot-Product Attention** (sering disebut pula *Multiplicative Attention*) adalah mekanisme *attention* yang menghitung tingkat keselarasan antara vektor *Query* dan *Key* secara langsung melalui operasi **hasil kali titik (*dot product*)** $\mathbf{q}^\top \mathbf{k}$, sebelum dinormalisasi oleh [[softmax-function|fungsi Softmax]] untuk membobot vektor *Value*. Diperkenalkan secara luas oleh Luong et al. (2015), metode ini jauh lebih cepat dan hemat memori dibanding *Additive Attention* karena dapat dieksekusi menggunakan perkalian matriks paralel pada GPU, dan menjadi pendahulu langsung dari [[scaled-dot-product-attention|Scaled Dot-Product Attention]].

---

## 1. Prasyarat Pengetahuan dan Dasar-Dasar

Untuk memahami **Dot-Product Attention** secara menyeluruh, pembaca perlu menguasai konsep dasar berikut:

1. **Hasil Kali Titik (*Dot Product* / *Inner Product*)**
   - Untuk dua vektor $\mathbf{a}, \mathbf{b} \in \mathbb{R}^d$, *dot product* didefinisikan secara aljabar sebagai $\mathbf{a} \cdot \mathbf{b} = \sum_{m=1}^{d} a_m b_m = \mathbf{a}^\top \mathbf{b}$.
   - Secara geometris, $\mathbf{a} \cdot \mathbf{b} = \|\mathbf{a}\| \|\mathbf{b}\| \cos\theta$, di mana $\|\cdot\|$ adalah panjang (*norm* L2) vektor dan $\theta$ adalah sudut di antara keduanya. Nilai ini positif jika kedua vektor searah ($\theta < 90^\circ$), nol jika ortogonal ($\theta = 90^\circ$), dan negatif jika berlawanan arah ($\theta > 90^\circ$).

2. **Perkalian Matriks Paralel (*Matrix Multiplication*)**
   - Kumpulan $n_q$ vektor *query* dalam matriks $Q \in \mathbb{R}^{n_q \times d}$ dan $n_k$ vektor *key* dalam matriks $K \in \mathbb{R}^{n_k \times d}$ dapat dihitung seluruh *dot product*-nya sekaligus dalam satu operasi matriks $Q K^\top \in \mathbb{R}^{n_q \times n_k}$.

3. **Konsep Dasar [[query-key-dan-value|Query, Key, dan Value]] serta [[softmax-function|Softmax]]**
   - *Dot product* bertugas menghasilkan [[attention-score|Attention Score]] mentah.
   - *Softmax* mengonversi skor tersebut menjadi distribusi probabilitas untuk melakukan [[weighted-sum|Weighted Sum]] terhadap *Value*.

---

## 2. Pernyataan Masalah dan Motivasi

### Masalah Utama yang Diselesaikan
Dalam mekanisme *attention*, komponen penentu kecepatan sekaligus kualitas penyelarasan adalah **fungsi kecocokan (*alignment / compatibility function*)** $f(\mathbf{q}, \mathbf{k})$ yang memberi skor relevansi antara kueri $\mathbf{q}$ dan kunci $\mathbf{k}$. Pertanyaannya adalah: *bagaimana merancang fungsi kecocokan yang secara matematis ekspresif namun sangat efisien ketika dieksekusi untuk jutaan pasangan token secara paralel?*

### Keterbatasan Pendekatan Sebelumnya (*Additive Attention*)
*Additive Attention* (Bahdanau et al., 2014) menghitung skor menggunakan jaringan saraf *feed-forward* satu lapis tersembunyi:
$$e_{ij} = \mathbf{v}_a^\top \tanh(W_q \mathbf{q}_i + W_k \mathbf{k}_j)$$
Pendekatan ini memiliki dua keterbatasan praktis utama:
1. **Beban Memori dan Komputasi Tinggi:** Untuk $n_q$ *query* dan $n_k$ *key*, penjumlahan $W_q \mathbf{q}_i + W_k \mathbf{k}_j$ membentuk tensor perantara berdimensi tiga berukuran $n_q \times n_k \times d_{\text{attn}}$ sebelum diterapkan fungsi $\tanh(\cdot)$, yang sangat boros memori GPU.
2. **Kurang Optimal di Perangkat Keras Modern:** Operasi *element-wise* $\tanh$ dan penjumlahan *broadcast* tidak secepat operasi perkalian matriks murni (*GEMM*) pada akselerator TPU/GPU.

### Mengapa *Dot-Product Attention* Diperlukan dan Signifikansinya
*Dot-Product Attention* mengganti lapisan $\tanh$ non-linear dengan satu operasi perkalian matriks $Q K^\top$. Keuntungannya:
- **Tanpa parameter tambahan** di dalam fungsi skor (seluruh proyeksi sudah ditangani oleh $W^Q$ dan $W^K$).
- **Eksekusi jauh lebih cepat dan hemat memori** karena memanfaatkan langsung *matrix multiplication* yang teroptimasi di perangkat keras.
- Menjadi jembatan konseptual menuju [[scaled-dot-product-attention|Scaled Dot-Product Attention]] pada [[arsitektur-transformer|Arsitektur Transformer]].

---

## 3. Definisi dan Konsep Inti

**Dot-Product Attention** adalah varian mekanisme *attention* yang mendefinisikan fungsi skor kecocokan (*compatibility function*) sebagai hasil kali titik langsung antara vektor *Query* dan vektor *Key*:

$$\text{score}(\mathbf{q}_i, \mathbf{k}_j) = \mathbf{q}_i^\top \mathbf{k}_j$$

### Perbandingan Tiga Fungsi Skor *Attention* Utama

| Varian *Attention* | Rumus Skor $e_{ij}$ | Syarat Dimensi | Parameter Tambahan di Fungsi Skor | Kecepatan GPU |
| :--- | :--- | :--- | :--- | :--- |
| **Additive (Bahdanau)** | $\mathbf{v}_a^\top \tanh(W_q \mathbf{q}_i + W_k \mathbf{k}_j)$ | $d_q$ dan $d_k$ bebas | Ada ($W_q, W_k, \mathbf{v}_a$) | Lebih lambat |
| **Dot-Product (Luong)** | $\mathbf{q}_i^\top \mathbf{k}_j$ | $d_q = d_k$ (wajib sama) | Tidak ada (jika $Q, K$ sudah diproyeksikan) | Sangat cepat |
| **Bilinear / General (Luong)** | $\mathbf{q}_i^\top W_a \mathbf{k}_j$ | $d_q$ dan $d_k$ bebas | Ada ($W_a \in \mathbb{R}^{d_q \times d_k}$) | Cepat |
| **Scaled Dot-Product (Vaswani)** | $\frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_k}}$ | $d_q = d_k$ (wajib sama) | Tidak ada | Sangat cepat & stabil |

### Klarifikasi Miskonsepsi Umum
- **Miskonsepsi 1:** *"Dot-Product Attention sama persis dengan Cosine Similarity."*  
  **Fakta:** Berbeda. *Cosine similarity* hanya mengukur sudut ($\cos\theta = \frac{\mathbf{q}^\top \mathbf{k}}{\|\mathbf{q}\|\|\mathbf{k}\|}$) sehingga nilainya selalu berada di $[-1, 1]$. Sebaliknya, *dot product* juga dipengaruhi oleh **panjang (*norm*) vektor** ($\|\mathbf{q}\| \|\mathbf{k}\| \cos\theta$). Token yang memiliki vektor ber-norm besar dapat menghasilkan skor lebih tinggi meskipun sudutnya sama—ini memungkinkan model menyandikan "tingkat kepentingan/kepercayaan" ke dalam magnitudo vektor.
- **Miskonsepsi 2:** *"Dot-Product Attention selalu inferior secara akurasi dibanding Additive Attention."*  
  **Fakta:** Vaswani et al. (2017) menjelaskan bahwa untuk dimensi $d_k$ kecil, keduanya memiliki akurasi teoretis yang sebanding. *Dot-Product Attention* baru tertinggal pada $d_k$ besar **hanya karena ketiadaan faktor skala $\frac{1}{\sqrt{d_k}}$**, bukan karena operasi *dot product*-nya tidak ekspresif.

---

## 4. Penjelasan Teknis Mendalam

### 4.1 Interpretasi Geometris dan Aljabar
Ketika vektor $\mathbf{q}_i$ dan $\mathbf{k}_j$ berada di ruang vektor $\mathbb{R}^{d_k}$:
- Setiap dimensi ke-$m$ dari ruang fitur dapat dipandang sebagai suatu atribut semantik atau sintaksis laten.
- Produk $q_{im} k_{jm}$ bernilai positif besar apabila kedua vektor sama-sama aktif kuat (atau sama-sama negatif kuat) pada dimensi ke-$m$.
- Penjumlahan $\sum_{m=1}^{d_k} q_{im} k_{jm}$ mengakumulasi kesepakatan di seluruh dimensi fitur tersebut menjadi satu angka skalar.

### 4.2 Eksekusi Matriks dan Kompleksitas
Dalam bentuk batch/sekuens:
1. $Q \in \mathbb{R}^{n_q \times d_k}$ dan $K^\top \in \mathbb{R}^{d_k \times n_k}$ dikalikan menjadi matriks skor $S = Q K^\top \in \mathbb{R}^{n_q \times n_k}$.
2. *Softmax* diterapkan per baris pada $S$ untuk memperoleh bobot $A \in \mathbb{R}^{n_q \times n_k}$.
3. Bobot $A$ dikalikan dengan $V \in \mathbb{R}^{n_k \times d_v}$ untuk mendapatkan output $Z = A V \in \mathbb{R}^{n_q \times d_v}$.

Total kompleksitas komputasi adalah $O(n_q n_k d_k + n_q n_k d_v)$, dan memori antara yang dibutuhkan adalah $O(n_q n_k)$.

### 4.3 Keterbatasan Utama: Masalah Dimensi Tinggi (*Large $d_k$*)
Meskipun sangat cepat, *Dot-Product Attention* murni memiliki satu kelemahan kritis ketika $d_k$ membesar (misalnya $d_k \ge 64$):
- Jika komponen $\mathbf{q}$ dan $\mathbf{k}$ memiliki variansi $1$, maka variansi dari $\mathbf{q}^\top \mathbf{k}$ meningkat secara linear menjadi $d_k$.
- Pada $d_k$ besar, skor mentah mudah mencapai nilai ekstrem (misalnya $+25$ atau $-25$), yang membuat *softmax* mengalami saturasi dan mematikan gradien saat *backpropagation*.
- Kelemahan inilah yang memicu lahirnya [[scaled-dot-product-attention|Scaled Dot-Product Attention]] dengan membagi skor oleh $\sqrt{d_k}$.

---

## 5. Formulasi Matematika dan Persamaan

### 5.1 Bentuk Matriks *Dot-Product Attention*

$$\text{Attention}_{\text{dot}}(Q, K, V) = \text{softmax}\left(Q K^\top\right) V$$

- **Cara membaca:** "Dot-Product Attention terhadap $Q, K, V$ adalah hasil perkalian antara softmax dari perkalian matriks $Q$ dan transpose $K$, dengan matriks $V$."

### 5.2 Bentuk Vektor dan Geometris per Pasangan Token

$$e_{ij} = \mathbf{q}_i^\top \mathbf{k}_j = \sum_{m=1}^{d_k} q_{im} k_{jm} = \|\mathbf{q}_i\|_2 \, \|\mathbf{k}_j\|_2 \cos(\theta_{ij})$$

$$\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{r=1}^{n_k} \exp(e_{ir})}, \qquad \mathbf{z}_i = \sum_{j=1}^{n_k} \alpha_{ij} \mathbf{v}_j$$

- **Syarat Validitas:** Dimensi vektor *Query* dan *Key* **harus identik** ($d_q = d_k$) agar operasi *dot product* terdefinisi. Apabila dimensi awal keduanya berbeda, diperlukan proyeksi linear terlebih dahulu (seperti pada bentuk *general/bilinear* $\mathbf{q}_i^\top W_a \mathbf{k}_j$ atau proyeksi terpisah $W^Q$ dan $W^K$).

### Tabel Simbol

| Simbol | Makna / Deskripsi | Dimensi |
| :--- | :--- | :--- |
| $Q$ ($\mathbf{q}_i$) | Matriks (atau vektor) *Query* | $n_q \times d_k$ ($\mathbb{R}^{d_k}$) |
| $K$ ($\mathbf{k}_j$) | Matriks (atau vektor) *Key* | $n_k \times d_k$ ($\mathbb{R}^{d_k}$) |
| $V$ ($\mathbf{v}_j$) | Matriks (atau vektor) *Value* | $n_k \times d_v$ ($\mathbb{R}^{d_v}$) |
| $e_{ij}$ | Skor *dot product* mentah antara *query* $i$ dan *key* $j$ | Skalar $\in \mathbb{R}$ |
| $\theta_{ij}$ | Sudut geometris antara vektor $\mathbf{q}_i$ dan $\mathbf{k}_j$ | Radian $\in [0, \pi]$ |
| $\alpha_{ij}$ | Bobot *attention* ternormalisasi | Skalar $\in (0, 1)$ |
| $\mathbf{z}_i$ ($Z$) | Vektor (matriks) keluaran kontekstual | $\mathbb{R}^{d_v}$ ($n_q \times d_v$) |

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Perbandingan Arsitektural *Additive* vs *Dot-Product Attention*

```mermaid
flowchart LR
    subgraph Additive["Additive Attention (Bahdanau)"]
        direction TB
        QA["Query q"] --> LinA["Proyeksi W_q + W_k"]
        KA["Key k"] --> LinA
        LinA --> Tanh["Aktivasi tanh"]
        Tanh --> Va["Proyeksi v_a^T"]
        Va --> ScoreA["Skor e_ij"]
    end

    subgraph DotProd["Dot-Product Attention (Luong)"]
        direction TB
        QD["Query Q"] --> MatMul["Perkalian Matriks Q * K^T"]
        KD["Key K"] --> MatMul
        MatMul --> ScoreD["Skor e_ij (Tanpa Parameter Tambahan)"]
    end
```

**Penjelasan Diagram 6.1:**
*Additive Attention* menggabungkan $q$ dan $k$ melalui penjumlahan berparameter dan fungsi non-linear $\tanh$ sebelum diproyeksikan menjadi skalar. Sebaliknya, *Dot-Product Attention* langsung mengalikan matriks $Q$ dan $K^\top$ tanpa lapisan tersembunyi tambahan, menghasilkan jalur komputasi yang jauh lebih ringkas dan ramah GPU.

### 6.2 Interpretasi Geometris *Dot Product* pada Ruang 2D

```mermaid
flowchart TD
    QVec["Vektor Query q = (2, 1)"] --> K1["Key k_1 = (2, 1): Searah (theta = 0 deg) -> Skor = 5 (Tinggi)"]
    QVec --> K2["Key k_2 = (1, 2): Sudut Kecil -> Skor = 4 (Sedang-Tinggi)"]
    QVec --> K3["Key k_3 = (-1, 1): Sudut Tumpul (> 90 deg) -> Skor = -1 (Rendah)"]
```

**Penjelasan Diagram 6.2:**
Semakin kecil sudut $\theta$ antara vektor *Query* dan *Key* (dan semakin besar panjang vektornya), semakin tinggi skor *dot product* yang dihasilkan. Sebaliknya, vektor yang mengarah ke kuadran berlawanan menghasilkan skor negatif sehingga mendapat bobot *softmax* sangat kecil.

---

## 7. Contoh Numerik dan Ilustrasi Praktis

Misalkan kita memiliki satu vektor *Query* $\mathbf{q} = [2, 1]^\top$ ($d_k = 2$) dan tiga pasangan *Key-Value*:
- $\mathbf{k}_1 = [2, 1]^\top$, $\mathbf{v}_1 = [1, 0]^\top$
- $\mathbf{k}_2 = [1, 2]^\top$, $\mathbf{v}_2 = [0, 1]^\top$
- $\mathbf{k}_3 = [-1, 1]^\top$, $\mathbf{v}_3 = [1, 1]^\top$

### Langkah 1: Hitung Skor *Dot Product* ($e_j = \mathbf{q}^\top \mathbf{k}_j$)
- $e_1 = 2(2) + 1(1) = 5$
- $e_2 = 2(1) + 1(2) = 4$
- $e_3 = 2(-1) + 1(1) = -1$

Vektor skor mentah adalah $\mathbf{e} = [5, 4, -1]$.

### Langkah 2: Hitung Bobot *Softmax* ($\alpha_j = \text{softmax}(\mathbf{e})_j$)
Dengan *Safe Softmax* (mengurangkan nilai maksimum $e_{\max} = 5$):
- $\mathbf{e}_{\text{shift}} = [5 - 5, \; 4 - 5, \; -1 - 5] = [0, -1, -6]$
- $\exp(0) = 1{,}0000$
- $\exp(-1) \approx 0{,}3679$
- $\exp(-6) \approx 0{,}0025$
- Jumlah penyebut: $S = 1{,}0000 + 0{,}3679 + 0{,}0025 = 1{,}3704$

Maka bobot *attention*:
- $\alpha_1 = \frac{1{,}0000}{1{,}3704} \approx 0{,}7297$
- $\alpha_2 = \frac{0{,}3679}{1{,}3704} \approx 0{,}2685$
- $\alpha_3 = \frac{0{,}0025}{1{,}3704} \approx 0{,}0018$

### Langkah 3: Hitung Output Berbobot ($\mathbf{z} = \sum_{j=1}^3 \alpha_j \mathbf{v}_j$)
$$\mathbf{z} = 0{,}7297 \begin{bmatrix} 1 \\ 0 \end{bmatrix} + 0{,}2685 \begin{bmatrix} 0 \\ 1 \end{bmatrix} + 0{,}0018 \begin{bmatrix} 1 \\ 1 \end{bmatrix} = \begin{bmatrix} 0{,}7297 + 0 + 0{,}0018 \\ 0 + 0{,}2685 + 0{,}0018 \end{bmatrix} = \begin{bmatrix} 0{,}7315 \\ 0{,}2703 \end{bmatrix}$$

**Interpretasi Hasil:**
Karena $\mathbf{k}_1$ searah penuh dengan $\mathbf{q}$, ia memperoleh bobot terbesar ($72{,}97\%$). Sementara $\mathbf{k}_3$ yang bersudut tumpul terhadap $\mathbf{q}$ hampir diabaikan ($0{,}18\%$). Oleh karena itu, vektor keluaran $\mathbf{z} = [0{,}7315; \; 0{,}2703]$ didominasi oleh informasi dari $\mathbf{v}_1 = [1, 0]$ dengan sedikit kontribusi dari $\mathbf{v}_2 = [0, 1]$.

---

## 8. Ringkasan dan Poin-Poin Penting

1. **Definisi Inti:** *Dot-Product Attention* menghitung kecocokan *Query* dan *Key* melalui operasi $\mathbf{q}^\top \mathbf{k}$ (atau $Q K^\top$ dalam bentuk matriks).
2. **Keunggulan Kecepatan:** Menggunakan perkalian matriks murni tanpa parameter skor tambahan dan tanpa fungsi non-linear $\tanh$ seperti pada *Additive Attention*.
3. **Makna Geometris:** Skor dipengaruhi oleh kesamaan arah ($\cos\theta$) sekaligus panjang vektor ($\|\mathbf{q}\| \|\mathbf{k}\|$).
4. **Batasan Dimensi:** Mensyaratkan dimensi $Q$ dan $K$ sama ($d_q = d_k$), dan rentan terhadap saturasi *softmax* ketika $d_k$ besar—yang kemudian diatasi oleh faktor skala $\frac{1}{\sqrt{d_k}}$ pada [[scaled-dot-product-attention|Scaled Dot-Product Attention]].

---

## 9. Kartu Referensi Cepat (*Cheatsheet*)

- **Rumus Matriks:** $\text{Attention}_{\text{dot}}(Q, K, V) = \text{softmax}(Q K^\top) V$
- **Rumus Geometris:** $\mathbf{q} \cdot \mathbf{k} = \|\mathbf{q}\| \|\mathbf{k}\| \cos\theta$
- **Syarat Wajib:** $\text{dim}(\mathbf{q}) = \text{dim}(\mathbf{k}) = d_k$
- **Kompleksitas:** Waktu $O(n_q n_k (d_k + d_v))$, Memori $O(n_q n_k)$
- **Perbedaan dari *Cosine Similarity*:** *Dot product* tidak menormalisasi panjang vektor.
- **Perbedaan dari *Scaled Dot-Product*:** Tidak membagi $Q K^\top$ dengan $\sqrt{d_k}$.

---

## 10. Evaluasi Pemahaman (*Knowledge Assessment*)

1. **(Konseptual)** Mengapa *Dot-Product Attention* dapat dieksekusi jauh lebih cepat pada GPU modern dibandingkan *Additive Attention* (Bahdanau)?
2. **(Geometris)** Jelaskan perbedaan antara *Dot-Product Attention* dengan *Cosine Similarity Attention* apabila seluruh vektor *Key* memiliki sudut yang sama terhadap *Query*, tetapi panjang (*norm*) vektornya berbeda-beda!
3. **(Analitis)** Apa yang terjadi jika dimensi vektor *Query* ($d_q = 128$) berbeda dengan dimensi vektor *Key* ($d_k = 64$) pada *Dot-Product Attention* murni, dan bagaimana cara mengatasinya?
4. **(Numerik)** Diketahui $\mathbf{q} = [1, 2]$, $\mathbf{k}_1 = [2, 1]$, $\mathbf{k}_2 = [0, 0]$, $\mathbf{v}_1 = [4, 2]$, dan $\mathbf{v}_2 = [0, 6]$. Hitunglah vektor keluaran *Dot-Product Attention* $\mathbf{z}$! *(Petunjuk: $e^4 \approx 54{,}5982$)*
5. **(Analitis - Keterbatasan)** Kapan *Dot-Product Attention* tanpa penskalaan mulai mengalami penurunan performa yang signifikan dibanding *Additive Attention*, dan mengapa hal itu terjadi?

---

## 11. Kunci Jawaban dan Penjelasan

1. **Jawaban Soal 1:**
   *Dot-Product Attention* menghitung seluruh skor pasangan token menggunakan satu operasi perkalian matriks murni ($Q K^\top$) yang sangat teroptimasi pada unit tensor GPU/TPU (*GEMM*). Sebaliknya, *Additive Attention* harus membentuk tensor 3D berukuran $n_q \times n_k \times d_{\text{attn}}$, menerapkan aktivasi *element-wise* $\tanh$, lalu mengalikannya dengan vektor $\mathbf{v}_a$, yang jauh lebih boros *bandwidth* memori dan lebih lambat.

2. **Jawaban Soal 2:**
   Pada *Cosine Similarity Attention*, panjang vektor dibagi habis ($\frac{\mathbf{q}^\top \mathbf{k}}{\|\mathbf{q}\|\|\mathbf{k}\|}$), sehingga jika sudutnya sama, semua *Key* akan mendapat skor dan bobot *attention* yang **identik**. Sebaliknya, pada *Dot-Product Attention* ($\|\mathbf{q}\|\|\mathbf{k}\|\cos\theta$), *Key* yang memiliki panjang (*norm* $\|\mathbf{k}\|$) lebih besar akan mendapatkan skor lebih tinggi dan bobot *attention* lebih besar.

3. **Jawaban Soal 3:**
   Operasi *dot product* $\mathbf{q}^\top \mathbf{k}$ menjadi **tidak terdefinisi** karena jumlah elemen kedua vektor tidak sama. Cara mengatasinya ada dua: (1) memproyeksikan keduanya ke ruang dimensi yang sama menggunakan matriks bobot $W^Q \in \mathbb{R}^{128 \times d_{\text{head}}}$ dan $W^K \in \mathbb{R}^{64 \times d_{\text{head}}}$, atau (2) menggunakan varian *Bilinear / General Attention* dengan matriks penghubung $W_a \in \mathbb{R}^{128 \times 64}$ sehingga skornya menjadi $\mathbf{q}^\top W_a \mathbf{k}$.

4. **Jawaban Soal 4:**
   - Hitung skor *dot product*:
     - $e_1 = \mathbf{q}^\top \mathbf{k}_1 = 1(2) + 2(1) = 4$
     - $e_2 = \mathbf{q}^\top \mathbf{k}_2 = 1(0) + 2(0) = 0$
   - Hitung *softmax*:
     - $\exp(4) \approx 54{,}5982$, $\exp(0) = 1{,}0000$, jumlah $= 55{,}5982$.
     - $\alpha_1 = \frac{54{,}5982}{55{,}5982} \approx 0{,}9820$
     - $\alpha_2 = \frac{1{,}0000}{55{,}5982} \approx 0{,}0180$
   - Hitung output $\mathbf{z}$:
     $$\mathbf{z} = 0{,}9820 \begin{bmatrix} 4 \\ 2 \end{bmatrix} + 0{,}0180 \begin{bmatrix} 0 \\ 6 \end{bmatrix} = \begin{bmatrix} 3{,}9280 + 0 \\ 1{,}9640 + 0{,}1080 \end{bmatrix} = \begin{bmatrix} 3{,}9280 \\ 2{,}0720 \end{bmatrix}$$

5. **Jawaban Soal 5:**
   Penurunan performa terjadi ketika dimensi $d_k$ menjadi **besar** (misalnya $d_k \ge 64$ atau $512$). Hal ini terjadi karena variansi *dot product* tumbuh secara linear sebanding dengan $d_k$, sehingga nilai skor mentah membesar secara ekstrem dan mendorong fungsi *softmax* masuk ke wilayah jenuh (*saturation*) dengan gradien yang mendekati nol.

---

## 12. Referensi

1. Luong, M.-T., Pham, H., & Manning, C. D. (2015). *Effective Approaches to Attention-based Neural Machine Translation*. Proceedings of the 2015 Conference on Empirical Methods in Natural Language Processing (EMNLP).
2. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS, 30. Sumber lokal: `raw/papers/arXiv-1706.03762v7/ms.tex`.
3. Bahdanau, D., Cho, K., & Bengio, Y. (2014). *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR 2015.
