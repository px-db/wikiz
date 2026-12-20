---
id: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:attention-matrix
title: "Attention Matrix"
type: concept
status: active
confidence: 0.94
tags:
  - transformer
  - large-language-model
  - attention-mechanism
  - attention-matrix
  - interpretability
created_at: "2026-12-13T00:00:00Z"
updated_at: "2026-12-20T19:50:58Z"
sources:
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
  - path: raw/papers/arXiv-1706.03762v7/model_architecture.tex
    title: Transformer Model Architecture (Scaled Dot-Product Attention)
    credibility: high
relations:
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:scaled-dot-product-attention
    type: part_of
    note: Attention Matrix adalah matriks bobot probabilitas perantara yang dihasilkan sebelum dikalikan dengan V
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:attention-weight
    type: relates_to
    note: Setiap elemen pada Attention Matrix merupakan skalar attention weight alpha_ij
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:masking-mechanism
    type: relates_to
    note: Masking mengubah struktur Attention Matrix (misalnya menjadi matriks segitiga bawah pada causal attention)
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:computational-complexity
    type: relates_to
    note: Materialisasi Attention Matrix berukuran n x n menjadi sumber utama kompleksitas memori kuadratik O(n^2)
generated:
  by: gemini:hydrogen
  at: "2026-12-20T00:00:00+07:00"
---

# Attention Matrix

> [!ABSTRACT] Ringkasan Singkat
> **Attention Matrix** ($A \in \mathbb{R}^{n_q \times n_k}$) adalah matriks dua dimensi yang merangkum seluruh [[attention-weight|bobot perhatian (*attention weights*)]] hasil [[softmax-function|Softmax]] antara $n_q$ token *Query* (baris) dan $n_k$ token *Key* (kolom) di dalam satu *head* pada [[scaled-dot-product-attention|Scaled Dot-Product Attention]]. Secara matematis, matriks ini merupakan **matriks stokastik kanan (*right-stochastic matrix*)** yang menjadi jembatan antara tahap pencocokan ($Q K^\top$) dan tahap agregasi ([[weighted-sum|Weighted Sum]] $A V$), sekaligus menjadi objek utama dalam interpretabilitas pola perhatian dan analisis [[computational-complexity|kompleksitas memori $O(n^2)$]] pada Transformer.

---

## 1. Prasyarat Pengetahuan dan Dasar-Dasar

Untuk memahami **Attention Matrix** secara mendalam, pembaca perlu menguasai konsep dasar berikut:

1. **Matriks dan Pengindeksan Baris-Kolom ($A_{i, j}$)**
   - Dalam konvensi Transformer, indeks baris $i \in \{1, \dots, n_q\}$ merepresentasikan token **Query** (penerima informasi), sedangkan indeks kolom $j \in \{1, \dots, n_k\}$ merepresentasikan token **Key** (sumber informasi).
   - Pada *Multi-Head Attention* dengan *batch*, tensor *attention* berbentuk 4 dimensi: `(batch_size, num_heads, n_q, n_k)`.

2. **Matriks Stokastik Kanan (*Right-Stochastic Matrix*)**
   - Matriks persegi atau persegi panjang dengan seluruh elemen non-negatif ($A_{ij} \ge 0$) di mana jumlah setiap baris tepat sama dengan $1$ ($\sum_{j=1}^{n_k} A_{ij} = 1$).
   - Dalam *attention*, sifat ini dihasilkan langsung oleh fungsi [[softmax-function|Softmax]] yang bekerja sepanjang sumbu kolom (`dim=-1`).

3. **Alur [[scaled-dot-product-attention|Scaled Dot-Product Attention]] & [[masking-mechanism|Masking]]**
   - *Attention Matrix* lahir tepat setelah $\text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right)$ dan tepat sebelum perkalian dengan $V$.

---

## 2. Pernyataan Masalah dan Motivasi

### Masalah Utama yang Diselesaikan
Dalam sebuah sekuens berisi $n$ token, setiap token perlu berinteraksi dengan seluruh token lain secara serentak tanpa harus memproses kata satu per satu seperti pada RNN. Model membutuhkan sebuah **struktur data terpadu yang dapat memetakan relasi *all-to-all* (semua-ke-semua)** dalam satu langkah paralel, sekaligus tetap menjaga agar bobot kontribusi tiap token ternormalisasi dengan baik.

### Keterbatasan Pendekatan Sebelumnya
- **Representasi Tersembunyi Tunggal pada RNN/LSTM:** Informasi interaksi antar-token tersimpan secara implisit di dalam *hidden state* berurutan yang terus tertimpa seiring waktu, sehingga sulit dilacak atau diparalelkan.
- **Vektor Penyelarasan (*Alignment Vector*) Satu-per-Satu pada Attention Klasik:** Pada decoder RNN (Bahdanau et al., 2014), vektor bobot hanya dihitung satu baris per langkah waktu $t$. Sebaliknya, dengan membentuk **seluruh matriks $A$ sekaligus**, Transformer dapat menghitung interaksi seluruh pasangan token $(i, j)$ secara serentak dalam satu operasi GPU.

### Mengapa Konsep *Attention Matrix* Penting
1. **Paralelisme Penuh:** Mengubah komputasi sekuensial menjadi operasi matriks 2D yang sangat cepat.
2. **Interpretabilitas Visual:** Dengan memvisualisasikan matriks $A$ sebagai *heatmap*, peneliti dapat mengamati ke mana suatu kata "memperhatikan" (misalnya koreferensi kata ganti, hubungan subjek-predikat, atau pola *attention sink*).
3. **Titik Fokus Optimasi Sistem LLM:** Karena ukuran $A$ adalah $n \times n$, hampir seluruh inovasi efisiensi LLM modern (seperti *FlashAttention*, *Sparse Attention*, dan *Sliding Window Attention*) berfokus pada cara menyederhanakan atau menghindari penyimpanan matriks $A$ secara penuh di memori GPU.

---

## 3. Definisi dan Konsep Inti

**Attention Matrix** ($A \in \mathbb{R}^{n_q \times n_k}$) adalah matriks bobot probabilitas hasil normalisasi *softmax* per baris atas matriks skor terskala (dan bermasker) dari pasangan *Query* dan *Key*.

### Makna Baris, Kolom, dan Elemen
- **Baris ke-$i$ ($\mathbf{a}_{i,:}$):** Menunjukkan distribusi perhatian yang **diberikan oleh** token *query* ke-$i$ ke seluruh token *key*. Jumlah nilai dalam satu baris selalu $1$.
- **Kolom ke-$j$ ($\mathbf{a}_{:,j}$):** Menunjukkan seberapa besar perhatian yang **diterima oleh** token *key* ke-$j$ dari seluruh token *query*. Jumlah nilai dalam satu kolom **tidak harus** $1$ (bisa $> 1$ atau $< 1$).
- **Elemen $A_{ij}$ ($\alpha_{ij}$):** Skalar [[attention-weight|Attention Weight]] dari token *query* $i$ menuju token *key* $j$.

### Pola Karakteristik *Attention Matrix* dalam Praktik
1. **Diagonal Dominan:** Token banyak memperhatikan dirinya sendiri atau tetangga terdekatnya (hubungan sintaksis lokal).
2. **Segitiga Bawah (*Lower-Triangular*):** Pola wajib pada *decoder* LLM akibat [[masking-mechanism|Causal Mask]], di mana seluruh elemen di atas diagonal utama ($j > i$) bernilai $0$.
3. **Garis Vertikal (*Vertical Stripe / Attention Sink*):** Fenomena pada LLM di mana hampir semua token memberikan bobot tinggi ke kolom pertama (`<BOS>` / token awal) meskipun secara semantik tidak relevan, sebagai "tempat pembuangan" kelebihan probabilitas *softmax* (Xiao et al., 2023).

### Klarifikasi Miskonsepsi Umum
- **Miskonsepsi 1:** *"Attention Matrix selalu berbentuk matriks bujur sangkar ($n \times n$) dan selalu simetris ($A = A^\top$)."*  
  **Fakta:** Salah ganda! Pertama, pada *Cross-Attention*, panjang *query* dan *key* sering berbeda sehingga $A$ berbentuk persegi panjang ($n_q \times n_k$). Kedua, bahkan pada *Self-Attention* yang berukuran $n \times n$, matriks $A$ **hampir tidak pernah simetris** karena proyeksi $W^Q \neq W^K$ dan *softmax* menormalisasi per baris (bukan per kolom).
- **Miskonsepsi 2:** *"Bobot tinggi pada $A_{ij}$ selalu berarti token $j$ adalah kata yang paling penting bagi makna kalimat secara keseluruhan."*  
  **Fakta:** Bobot tinggi pada $A_{ij}$ hanya berarti vektor $V_j$ diserap dengan porsi besar untuk membentuk representasi $Z_i$. Jika norma vektor $\|V_j\|$ sangat kecil (mendekati nol), kontribusi aktualnya terhadap $Z_i$ tetap kecil (Kobayashi et al., 2020). Selain itu, adanya *attention sink* membuktikan bobot besar bisa bersifat struktural, bukan semantik.

---

## 4. Penjelasan Teknis Mendalam

### 4.1 Sifat Aljabar sebagai Matriks Stokastik
Karena setiap baris $\mathbf{a}_{i,:}$ adalah keluaran *softmax*:
1. **Non-negatif:** $A_{ij} \ge 0$ (atau $> 0$ jika tidak di-*masking*).
2. **Jumlah baris = 1:** $A \mathbf{1}_{n_k} = \mathbf{1}_{n_q}$, di mana $\mathbf{1}$ adalah vektor berisi angka $1$.
3. **Nilai Eigen (pada *Self-Attention* bujur sangkar):** Setiap matriks stokastik kanan selalu memiliki nilai eigen terbesar $\lambda_1 = 1$, dan seluruh nilai eigen lainnya memenuhi $|\lambda| \le 1$. Sifat ini berperan penting menjaga agar magnitudo sinyal tidak meledak secara eksponensial saat dikalikan dengan $V$.

### 4.2 Mengukur Ketajaman dengan Entropi Shannon
Untuk menganalisis apakah suatu *head* memiliki fokus tajam (hanya memperhatikan 1–2 token spesifik) atau menyebar (merangkum seluruh kalimat), kita dapat menghitung **Entropi Shannon** pada setiap baris $i$ dari *Attention Matrix*:
$$H(\mathbf{a}_{i,:}) = -\sum_{j=1}^{n_k} A_{ij} \ln(A_{ij})$$
- **Entropi rendah ($H \approx 0$):** Perhatian sangat terpusat pada satu token (misalnya $A_{i,:} \approx [1, 0, 0]$).
- **Entropi tinggi ($H \approx \ln(n_k)$):** Perhatian tersebar merata hampir seragam ke semua token.

### 4.3 Tantangan Memori Kuadratik $O(n^2)$ dan Solusi *FlashAttention*
Dalam implementasi standar, *Attention Matrix* $A \in \mathbb{R}^{B \times H \times n \times n}$ harus ditulis ke memori utama GPU (HBM) setelah *softmax* dan dibaca kembali untuk dikalikan dengan $V$.
- Untuk *batch* $B = 1$, *heads* $H = 32$, panjang konteks $n = 32\,768$, dan presisi FP16 (2 byte):  
  Ukuran satu *Attention Matrix* di satu lapisan mencapai $32 \times 32\,768^2 \times 2 \text{ byte} \approx \mathbf{68{,}7 \text{ GB}}$!
- Inilah alasan mengapa **FlashAttention** (Dao et al., 2022) dirancang untuk menghitung $\text{softmax}(QK^\top / \sqrt{d_k}) V$ secara blok demi blok (*tiling*) di SRAM GPU yang cepat, **tanpa pernah mematerialisasi seluruh *Attention Matrix* $A$ di HBM**, sehingga memori menyusut dari $O(n^2)$ menjadi $O(n)$.

---

## 5. Formulasi Matematika dan Persamaan

### 5.1 Definisi *Attention Matrix*

$$A = \text{softmax}_{\text{row}}\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) \in \mathbb{R}^{n_q \times n_k}$$

### 5.2 Aksioma Baris dan Keterkaitan dengan *Output*

$$\forall i \in \{1, \dots, n_q\}: \quad A_{ij} \ge 0, \qquad \sum_{j=1}^{n_k} A_{ij} = 1, \qquad Z = A V$$

- **Cara membaca:** "Attention Matrix $A$ berukuran $n_q$ kali $n_k$ diperoleh melalui softmax per baris atas skor $Q K^\top / \sqrt{d_k}$ yang telah ditambah masker $M$; setiap elemennya non-negatif, jumlah tiap baris sama dengan satu, dan perkaliannya dengan $V$ menghasilkan output $Z$."

### Tabel Properti dan Dimensi

| Properti | *Self-Attention* (Encoder) | *Causal Self-Attention* (Decoder) | *Cross-Attention* |
| :--- | :--- | :--- | :--- |
| **Dimensi $A$** | $n \times n$ | $n \times n$ | $n_{\text{dec}} \times n_{\text{enc}}$ |
| **Struktur Nol** | Penuh (kecuali `<PAD>`) | Segitiga bawah ($A_{ij} = 0$ untuk $j > i$) | Penuh (kecuali `<PAD>` encoder) |
| **Jumlah Baris** | $1$ | $1$ | $1$ |
| **Jumlah Kolom** | Bebas ($\ge 0$) | Bebas ($\ge 0$) | Bebas ($\ge 0$) |
| **Simetri** | Umumnya **tidak simetris** | **Tidak simetris** (segitiga bawah) | Tidak terdefinisi ($n_q \neq n_k$) |

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Peta *Attention Matrix* ($3 \times 3$) dengan dan tanpa *Causal Mask*

```mermaid
flowchart LR
    subgraph Enc["Encoder Attention Matrix (Bidireksional)"]
        direction TB
        E1["Kucing: [0.69, 0.15, 0.15]"]
        E2["mengejar: [0.38, 0.23, 0.38]"]
        E3["tikus: [0.14, 0.63, 0.23]"]
    end

    subgraph Dec["Decoder Attention Matrix (Causal)"]
        direction TB
        D1["Kucing: [1.00, 0.00, 0.00]"]
        D2["mengejar: [0.62, 0.38, 0.00]"]
        D3["tikus: [0.14, 0.63, 0.23]"]
    end
```

**Penjelasan Diagram 6.1:**
Pada matriks bidireksional (*Encoder*), token pertama `"Kucing"` dapat membagi perhatiannya ke `"mengejar"` dan `"tikus"`. Sebaliknya, pada matriks kausal (*Decoder*), segitiga atas bernilai tepat $0{,}00$ sehingga `"Kucing"` hanya melihat dirinya sendiri ($1{,}00$) dan `"mengejar"` hanya melihat `"Kucing"` dan dirinya sendiri.

### 6.2 Posisi *Attention Matrix* dalam Alur Memori GPU

```mermaid
flowchart TD
    QK["Q dan K^T"] --> Score["Skor S (n x n)"]
    Score --> Soft["Softmax per baris"]
    Soft --> AMat["Attention Matrix A (n x n) -> Bottleneck Memori O(n^2)"]
    AMat --> Out["A * V -> Output Z (n x d_v)"]
```

**Penjelasan Diagram 6.2:**
*Attention Matrix* $A$ merupakan struktur perantara berukuran $n \times n$. Pada sekuens panjang, ukuran kuadratik inilah yang menjadi *bottleneck* memori utama sebelum akhirnya dikonsumsi oleh perkalian dengan $V$.

---

## 7. Contoh Numerik dan Ilustrasi Praktis

Misalkan kalimat `"Kucing mengejar tikus"` ($n = 3$) menghasilkan matriks skor terskala $S = \frac{Q K^\top}{\sqrt{d_k}}$:

$$S = \begin{bmatrix} 2{,}0 & 0{,}5 & 0{,}5 \\ 1{,}5 & 1{,}0 & 1{,}5 \\ 0{,}5 & 2{,}0 & 1{,}0 \end{bmatrix}$$

### Kasus A: *Attention Matrix* Bidireksional (*Encoder*, Tanpa *Causal Mask*)
Kita hitung *softmax* untuk setiap baris:
1. **Baris 1 ("Kucing" $\to [2{,}0; \; 0{,}5; \; 0{,}5]$):**
   - $\exp(2{,}0) \approx 7{,}3891$, $\exp(0{,}5) \approx 1{,}6487$, jumlah $= 10{,}6865$.
   - $A_{1,:} \approx [0{,}6914; \; 0{,}1543; \; 0{,}1543]$.
   - Entropi $H_1 = -(0{,}6914\ln 0{,}6914 + 2 \times 0{,}1543\ln 0{,}1543) \approx 0{,}8318$.
2. **Baris 2 ("mengejar" $\to [1{,}5; \; 1{,}0; \; 1{,}5]$):**
   - $\exp(1{,}5) \approx 4{,}4817$, $\exp(1{,}0) \approx 2{,}7183$, jumlah $= 11{,}6817$.
   - $A_{2,:} \approx [0{,}3837; \; 0{,}2327; \; 0{,}3837]$.
   - Entropi $H_2 \approx 1{,}0744$ (lebih menyebar antara subjek `"Kucing"` dan objek `"tikus"`).
3. **Baris 3 ("tikus" $\to [0{,}5; \; 2{,}0; \; 1{,}0]$):**
   - $\exp(0{,}5) \approx 1{,}6487$, $\exp(2{,}0) \approx 7{,}3891$, $\exp(1{,}0) \approx 2{,}7183$, jumlah $= 11{,}7561$.
   - $A_{3,:} \approx [0{,}1402; \; 0{,}6285; \; 0{,}2312]$.
   - Entropi $H_3 \approx 0{,}9060$.

$$A_{\text{enc}} \approx \begin{bmatrix} 0{,}6914 & 0{,}1543 & 0{,}1543 \\ 0{,}3837 & 0{,}2327 & 0{,}3837 \\ 0{,}1402 & 0{,}6285 & 0{,}2312 \end{bmatrix}$$

*(Verifikasi sifat matriks: jumlah tiap baris $= 1{,}0000$; sedangkan jumlah kolom ke-2 adalah $0{,}1543 + 0{,}2327 + 0{,}6285 = 1{,}0155 \neq 1$, membuktikan bahwa kolom tidak ternormalisasi ke $1$).*

### Kasus B: *Attention Matrix* Kausal (*Decoder*, Dengan *Causal Mask*)
Dengan memblokir $j > i$ menggunakan $-\infty$:
- **Baris 1:** $[1{,}0000; \; 0; \; 0]$, $H_1 = 0$.
- **Baris 2 ($[1{,}5; \; 1{,}0; \; -\infty]$):** $\frac{\exp(1{,}5)}{\exp(1{,}5)+\exp(1{,}0)} = \frac{4{,}4817}{7{,}2000} \approx 0{,}6225$, sisanya $0{,}3775$. $H_2 \approx 0{,}6628$.
- **Baris 3:** Tidak berubah karena semua token berada di masa lalu/sekarang ($j \le 3$).

$$A_{\text{dec}} \approx \begin{bmatrix} 1{,}0000 & 0{,}0000 & 0{,}0000 \\ 0{,}6225 & 0{,}3775 & 0{,}0000 \\ 0{,}1402 & 0{,}6285 & 0{,}2312 \end{bmatrix}$$

---

## 8. Ringkasan dan Poin-Poin Penting

1. **Definisi Matriks:** *Attention Matrix* $A \in \mathbb{R}^{n_q \times n_k}$ adalah matriks bobot probabilitas hasil *softmax* per baris atas skor $Q K^\top / \sqrt{d_k}$.
2. **Sifat Stokastik Kanan:** Setiap baris berjumlah tepat $1$ dan non-negatif, sedangkan jumlah kolom tidak dibatasi dan matriks umumnya tidak simetris.
3. **Alat Interpretabilitas:** Visualisasi *heatmap* dan metrik Entropi Shannon pada baris $A$ mengungkap apakah sebuah *head* fokus secara lokal, menyebar global, atau membentuk *attention sink*.
4. **Hambatan Memori:** Ukuran $O(n^2)$ pada *Attention Matrix* menjadi alasan utama pengembangan algoritma *IO-aware* seperti *FlashAttention* yang menghindari penyimpanan $A$ secara utuh di memori GPU.

---

## 9. Kartu Referensi Cepat (*Cheatsheet*)

- **Rumus:** $A = \text{softmax}_{\text{row}}\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right)$
- **Dimensi Penuh (*Batch + Multi-Head*):** `(B, H, n_q, n_k)`
- **Sifat Baris:** $\sum_j A_{ij} = 1$, $A_{ij} \in [0, 1]$
- **Entropi Baris:** $H_i = -\sum_j A_{ij} \ln A_{ij}$ ($0 \to \text{fokus tajam}$, $\ln n \to \text{seragam}$)
- **Kebutuhan Memori (FP16):** $B \times H \times n^2 \times 2$ byte (tanpa *FlashAttention*)

---

## 10. Evaluasi Pemahaman (*Knowledge Assessment*)

1. **(Konseptual)** Mengapa jumlah setiap **baris** pada *Attention Matrix* selalu sama dengan $1$, sedangkan jumlah setiap **kolom** tidak harus sama dengan $1$?
2. **(Analitis - Asimetri)** Pada *Self-Attention* tanpa *masking* (Encoder), mengapa *Attention Matrix* $A$ hampir tidak pernah simetris ($A_{ij} \neq A_{ji}$), bahkan ketika $Q$ dan $K$ berasal dari matriks input $X$ yang sama?
3. **(Kalkulasi Memori)** Sebuah model LLM memproses satu *batch* ($B = 2$) dengan $H = 16$ *attention heads* dan panjang sekuens $n = 4\,096$ menggunakan presisi FP16 (2 byte per elemen). Berapakah memori yang dibutuhkan untuk menyimpan **satu** *Attention Matrix* pada satu lapisan?
4. **(Numerik - Entropi)** Diketahui satu baris *Attention Matrix* untuk sekuens $n = 4$ adalah $\mathbf{a} = [0{,}25; \; 0{,}25; \; 0{,}25; \; 0{,}25]$. Hitunglah Entropi Shannon baris tersebut dan jelaskan maknanya! *(Petunjuk: $\ln(4) \approx 1{,}3863$)*
5. **(Terapan - Interpretabilitas)** Mengapa melihat nilai $A_{ij}$ yang besar pada *heatmap Attention Matrix* saja terkadang belum cukup untuk menyimpulkan bahwa token $j$ sangat menentukan representasi keluaran token $i$?

---

## 11. Kunci Jawaban dan Penjelasan

1. **Jawaban Soal 1:**
   Karena fungsi *softmax* diterapkan secara independen pada **setiap baris** (`dim=-1`), yaitu menormalisasi distribusi perhatian satu token *Query* ($i$) ke seluruh token *Key* ($j$). Sebaliknya, kolom ke-$j$ hanyalah kumpulan bobot yang diterima oleh token *Key* $j$ dari berbagai *Query* yang masing-masing melakukan normalisasi sendiri, sehingga jumlah kolom bisa bernilai $0$ (jika di-*mask*) hingga mendekati $n_q$.

2. **Jawaban Soal 2:**
   Ada dua penyebab utama: (1) $Q = X W^Q$ dan $K = X W^K$ menggunakan matriks bobot proyeksi yang berbeda ($W^Q \neq W^K$), sehingga matriks skor $Q K^\top$ sendiri sudah tidak simetris; (2) bahkan jika $Q K^\top$ kebetulan simetris, *softmax* menormalisasi tiap baris dengan **penyebut baris yang berbeda-beda** ($\sum_m \exp(S_{im}) \neq \sum_m \exp(S_{jm})$), sehingga $A_{ij} \neq A_{ji}$.

3. **Jawaban Soal 3:**
   Jumlah elemen $= B \times H \times n \times n = 2 \times 16 \times 4\,096 \times 4\,096 = 536\,870\,912$ elemen.  
   Dalam FP16 (2 byte/elemen): $536\,870\,912 \times 2 \text{ byte} = 1\,073\,741\,824 \text{ byte} = \mathbf{1{,}0 \text{ GiB}}$ ($\approx 1{,}07 \text{ GB}$) hanya untuk satu lapisan!

4. **Jawaban Soal 4:**
   $$H(\mathbf{a}) = -\sum_{j=1}^4 0{,}25 \ln(0{,}25) = -4 \times 0{,}25 \times (-\ln 4) = \ln(4) \approx \mathbf{1{,}3863 \text{ nats}}$$
   Ini adalah **entropi maksimum** untuk $n = 4$, yang bermakna perhatian token tersebut tersebar merata sempurna (*uniform*) ke seluruh token tanpa preferensi khusus.

5. **Jawaban Soal 5:**
   Karena keluaran *attention* adalah $\mathbf{z}_i = \sum_j A_{ij} \mathbf{v}_j$. Besar pengaruh token $j$ ditentukan oleh perkalian **$A_{ij} \mathbf{v}_j$**, bukan $A_{ij}$ saja. Apabila vektor $\mathbf{v}_j$ memiliki norma yang sangat kecil ($\|\mathbf{v}_j\| \approx 0$), maka kontribusinya terhadap $\mathbf{z}_i$ tetap kecil meskipun $A_{ij}$ besar (fenomena yang sering ditemukan pada *attention sink* atau token tanda baca).

---

## 12. Referensi

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS, 30. Sumber lokal: `raw/papers/arXiv-1706.03762v7/ms.tex`.
2. Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. NeurIPS 2022.
3. Kobayashi, G., Kuribayashi, T., Yokoi, S., & Inui, K. (2020). *Attention Is Not Only a Weight: Analyzing Transformers with Vector Norms*. EMNLP 2020.
4. Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2023). *Efficient Streaming Language Models with Attention Sinks*. arXiv:2309.17453.
