---
id: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:masking-mechanism
title: "Masking Mechanism"
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - attention-mechanism
  - masking
  - causal-attention
  - padding-mask
created_at: "2026-12-13T00:00:00Z"
updated_at: "2026-12-20T19:48:07Z"
sources:
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
  - path: raw/papers/arXiv-1706.03762v7/model_architecture.tex
    title: Transformer Model Architecture (Masked Multi-Head Attention)
    credibility: high
relations:
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:scaled-dot-product-attention
    type: part_of
    note: Masking diterapkan di dalam Scaled Dot-Product Attention tepat sebelum fungsi softmax
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:softmax-function
    type: depends_on
    note: Memanfaatkan sifat exp(-inf) = 0 pada softmax untuk meniadakan bobot posisi terlarang
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:attention-matrix
    type: relates_to
    note: Causal mask membentuk struktur matriks segitiga bawah pada Attention Matrix
  - target: okf:concept:arsitektur-transformer
    type: part_of
    note: Masking menjaga sifat autoregresif pada decoder Transformer dan LLM modern
generated:
  by: gemini:hydrogen
  at: "2026-12-20T00:00:00+07:00"
---

# Masking Mechanism

> [!ABSTRACT] Ringkasan Singkat
> **Masking Mechanism** (*Attention Masking*) adalah teknik penyaringan selektif di dalam [[scaled-dot-product-attention|Scaled Dot-Product Attention]] yang memblokir aliran informasi dari posisi token tertentu dengan menambahkan nilai $-\infty$ ke [[attention-score|Attention Score]] **sebelum** tahap [[softmax-function|Softmax]]. Mekanisme ini memiliki dua fungsi utama pada [[arsitektur-transformer|Arsitektur Transformer]] dan *Large Language Models* (LLM): mencegah kebocoran informasi token masa depan pada pemodelan autoregresif (**Causal / Look-Ahead Mask**) serta mengabaikan token pengisi buatan pada pemrosesan *batch* (**Padding Mask**).

---

## 1. Prasyarat Pengetahuan dan Dasar-Dasar

Untuk memahami **Masking Mechanism** secara menyeluruh, pembaca perlu menguasai konsep dasar berikut:

1. **Alur [[scaled-dot-product-attention|Scaled Dot-Product Attention]]**
   - Matriks skor mentah $S = \frac{Q K^\top}{\sqrt{d_k}} \in \mathbb{R}^{n_q \times n_k}$ menyatakan tingkat relevansi setiap *Query* baris ke-$i$ terhadap *Key* kolom ke-$j$.
   - [[softmax-function|Softmax]] kemudian menormalisasi setiap baris menjadi bobot probabilitas $\alpha_{ij} \in [0, 1]$ dengan $\sum_j \alpha_{ij} = 1$.

2. **Sifat Batas Fungsi Eksponensial ($\exp(-\infty) = 0$)**
   - Untuk nilai riil hingga $x$, $\exp(x) > 0$. Namun ketika $x \to -\infty$, $\exp(x) \to 0$.
   - Sifat ini memungkinkan kita membuat bobot $\alpha_{ij}$ menjadi **tepat nol** tanpa merusak normalisasi sisa token yang valid.

3. **Pemodelan Bahasa Autoregresif (*Autoregressive Language Modeling*) dan *Batching***
   - Pada model seperti GPT atau LLaMA, probabilitas kalimat dimodelkan sebagai $P(x_1, \dots, x_T) = \prod_{t=1}^T P(x_t \mid x_1, \dots, x_{t-1})$: prediksi token ke-$t$ hanya boleh bergantung pada token $1$ hingga $t-1$.
   - Pada pelatihan paralel berbasis *batch*, kalimat-kalimat dengan panjang berbeda disamakan panjangnya menggunakan token khusus `<PAD>`.

---

## 2. Pernyataan Masalah dan Motivasi

### Masalah Utama yang Diselesaikan
Secara bawaan (*default*), [[mekanisme-self-attention|Self-Attention]] bersifat **bidireksional penuh**: setiap token $i$ dapat melihat seluruh token $j \in \{1, \dots, n\}$ secara paralel. Sifat ini menimbulkan dua masalah kritis:

1. **Kebocoran Informasi Masa Depan (*Future Token Leakage*):**  
   Saat melatih *decoder* Transformer atau LLM secara paralel menggunakan *teacher forcing*, seluruh kalimat target $[x_1, x_2, \dots, x_n]$ dimasukkan sekaligus dalam satu matriks $X$. Jika token pada posisi $t$ dapat melihat token pada posisi $t+1$ lewat $Q K^\top$, model cukup "menyontek" token berikutnya alih-alih belajar memprediksinya. Akibatnya, saat inferensi nyata (ketika token masa depan belum ada), performa model runtuh.
2. **Kontaminasi oleh Token `<PAD>`:**  
   Dalam satu *batch* pelatihan, kalimat pendek dipanjangkan dengan token `<PAD>` agar membentuk tensor persegi panjang yang seragam. Tanpa *masking*, token asli akan memberikan perhatian (*attention weight*) ke token `<PAD>`, dan sinyal semu dari `<PAD>` akan mencemari representasi *Value* ($V$).

### Mengapa Pendekatan Naif Tidak Berhasil
- **Mengganti skor terlarang dengan $0$:** Salah besar! Karena $\exp(0) = 1$, skor $0$ justru memberi bobot positif yang signifikan pada *softmax* (bahkan lebih besar daripada skor negatif seperti $-2$).
- **Membuang bobot setelah *softmax*:** Jika bobot terlarang dinolkan *setelah* *softmax*, maka: (1) jumlah bobot baris tidak lagi sama dengan $1$, dan (2) eksponensial skor token terlarang tetap ikut membesarkan penyebut $\sum_m \exp(e_{im})$ sehingga mengecilkan bobot token yang valid.

### Signifikansi Praktis
*Masking* memungkinkan **pelatihan paralel penuh** pada GPU (tanpa loop sekuensial token-per-token seperti RNN) sekaligus menjaga **kausalitas matematis** yang ketat pada seluruh LLM modern, serta memampatkan *batch* berpanjang variatif tanpa kontaminasi `<PAD>`.

---

## 3. Definisi dan Konsep Inti

**Masking Mechanism** adalah penerapan matriks masker aditif $M \in \{0, -\infty\}^{n_q \times n_k}$ (atau masker boolean yang memetakan posisi terlarang ke $-\infty$) pada matriks skor *attention* terskala sebelum tahap *softmax*.

### Dua Jenis Utama *Attention Mask*

| Aspek | *Causal Mask* (*Look-Ahead Mask*) | *Padding Mask* |
| :--- | :--- | :--- |
| **Tujuan** | Mencegah token $i$ melihat token masa depan ($j > i$) | Mengabaikan token pengisi `<PAD>` pada posisi $j$ |
| **Posisi Terlarang** | Segitiga atas ketat ($j > i$) pada [[attention-matrix|Attention Matrix]] | Seluruh kolom $j$ di mana $\text{token}_j = \texttt{<PAD>}$ |
| **Pola Matriks** | Matriks segitiga bawah (*lower-triangular*) untuk posisi valid | Pola kolom vertikal seragam untuk semua baris dalam satu sampel *batch* |
| **Penggunaan Utama** | *Decoder* Transformer, LLM *decoder-only* (GPT, LLaMA) | *Encoder* (BERT), *Cross-Attention*, dan *batching* di *Decoder* |
| **Ketergantungan Data** | Statis (hanya bergantung pada panjang sekuens $n$) | Dinamis (bergantung pada posisi `<PAD>` tiap kalimat dalam *batch*) |

### Varian Masking Lanjutan pada Arsitektur Modern
- **Prefix-LM / Bidirectional Prefix Mask:** Membolehkan bagian *prompt/prefix* saling melihat secara dua arah, sementara bagian *completion* tetap menggunakan *causal mask* (misalnya pada T5 / PaLM).
- **Sliding Window Attention Mask (Mistral):** Mengizinkan token $i$ hanya melihat maksimal $W$ token sebelumnya ($i - W \le j \le i$) untuk menekan memori konteks panjang.
- **Document / Packing Mask:** Saat beberapa dokumen pendek digabung (*packed*) ke dalam satu sekuens pelatihan, *mask* memblokir *attention* lintas batas dokumen agar dokumen A tidak membocorkan konteks ke dokumen B.

### Klarifikasi Miskonsepsi Umum
- **Miskonsepsi 1:** *"Nilai masker $-\infty$ bisa diganti dengan angka $0$ pada matriks skor."*  
  **Fakta:** Pada **matriks masker aditif $M$**, angka **$0$ berarti POSISI DIIZINKAN (valid)** karena $S_{ij} + 0 = S_{ij}$, sedangkan **$-\infty$ berarti POSISI DIBLOKIR**. Sebaliknya, pada **matriks masker boolean**, `True`/`1` sering menandakan valid dan `False`/`0` menandakan diblokir (yang kemudian dikonversi menjadi $-\infty$ via `masked_fill`). Selalu periksa konvensi implementasinya!
- **Miskonsepsi 2:** *"Causal mask hanya dibutuhkan saat pelatihan, tidak saat inferensi."*  
  **Fakta:** Saat *prefill* (memproses seluruh *prompt* pengguna sekaligus pada inferensi LLM), *causal mask* tetap wajib digunakan agar token awal *prompt* tidak melihat token akhir *prompt*. Baru pada fase *decoding* token-per-token dengan *KV Cache* (di mana $n_q = 1$ untuk token terbaru terhadap $K_{1:t}$), semua *key* di *cache* memang berada di masa lalu ($j \le t$) sehingga *causal mask* secara implisit sudah terpenuhi.

---

## 4. Penjelasan Teknis Mendalam

### 4.1 Alur Eksekusi *Additive Masking* vs *Boolean Masking*
Dalam implementasi kerangka *deep learning* (seperti PyTorch):
1. Skor terskala dihitung: $S = \frac{Q K^\top}{\sqrt{d_k}}$.
2. **Pendekatan Aditif:** $S_{\text{masked}} = S + M_{\text{add}}$, di mana elemen $M_{\text{add}}[i, j] = 0$ jika valid dan $-\infty$ jika terlarang.
3. **Pendekatan Boolean:** `S.masked_fill(mask == 0, float('-inf'))`.
4. Selanjutnya diterapkan `softmax(S_masked, dim=-1)`.

### 4.2 Masalah Numerik: `-inf` vs Nilai Negatif Besar (`-1e9` / `-1e4`)
- Menggunakan `-1e9` pada presisi **FP16** akan menyebabkan *overflow* menjadi `-inf` atau error rentang (karena batas minimum FP16 adalah sekitar $-65\,504$). Oleh sebab itu, praktik terbaik modern menggunakan `torch.finfo(S.dtype).min` atau `float('-inf')` yang sesuai dengan tipe data tensor.
- **Perangkap `NaN` pada Baris yang Terblokir Penuh (*All-Masked Row*):** Jika seluruh elemen pada satu baris $i$ bernilai $-\infty$ (misalnya sebuah baris yang merupakan token `<PAD>` itu sendiri apabila *padding mask* diterapkan di kedua sumbu), maka $\exp(-\infty) = 0$ untuk semua kolom, menghasilkan $0 / 0 = \texttt{NaN}$! Dalam praktiknya, *padding mask* hanya memblokir **kolom *Key*** ($j$), atau hasil baris `<PAD>` diabaikan dalam perhitungan *loss*.

### 4.3 Kombinasi *Causal Mask* dan *Padding Mask*
Pada *decoder* saat pelatihan dengan *batch* berukuran variatif, kedua masker digabungkan menggunakan operasi logika `AND` (pada masker boolean validitas) atau penjumlahan (pada masker aditif $0 / -\infty$):
$$M_{\text{total}}[b, i, j] = M_{\text{causal}}[i, j] + M_{\text{pad}}[b, j]$$
di mana $b$ adalah indeks sampel dalam *batch*. Posisi $(i, j)$ hanya akan bernilai $0$ apabila **keduanya** valid ($j \le i$ **dan** token ke-$j$ bukan `<PAD>`).

---

## 5. Formulasi Matematika dan Persamaan

### 5.1 Persamaan *Masked Scaled Dot-Product Attention*

$$\text{Attention}(Q, K, V, M) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$$

### 5.2 Definisi Matriks *Causal Mask* ($M_{\text{causal}} \in \mathbb{R}^{n \times n}$)

$$M_{\text{causal}}[i, j] = \begin{cases} 0, & \text{jika } j \le i \\ -\infty, & \text{jika } j > i \end{cases}$$

### 5.3 Definisi Matriks *Padding Mask* ($M_{\text{pad}} \in \mathbb{R}^{n_q \times n_k}$)

$$M_{\text{pad}}[i, j] = \begin{cases} 0, & \text{jika } \text{token}_j \neq \texttt{<PAD>} \\ -\infty, & \text{jika } \text{token}_j = \texttt{<PAD>} \end{cases}$$

### 5.4 Efek pada Fungsi *Softmax*
Untuk baris ke-$i$, misalkan $\mathcal{V}_i = \{j \mid M_{ij} = 0\}$ adalah himpunan indeks *Key* yang valid:

$$\alpha_{ij} = \frac{\exp(S_{ij} + M_{ij})}{\sum_{m=1}^{n_k} \exp(S_{im} + M_{im})} = \begin{cases} \dfrac{\exp(S_{ij})}{\sum_{m \in \mathcal{V}_i} \exp(S_{im})}, & \text{jika } j \in \mathcal{V}_i \\ 0, & \text{jika } j \notin \mathcal{V}_i \end{cases}$$

- **Cara membaca:** "Bobot attention pada posisi terlarang bernilai tepat nol karena eksponensial tak hingga negatif sama dengan nol, sedangkan bobot pada posisi valid hanya dinormalisasi terhadap sesama posisi valid sehingga jumlah totalnya tetap satu."
- **Syarat Validitas:** Himpunan $\mathcal{V}_i$ harus tidak kosong ($\mathcal{V}_i \neq \emptyset$) agar penyebut tidak bernilai nol.

### Tabel Simbol

| Simbol | Makna / Deskripsi | Dimensi / Nilai |
| :--- | :--- | :--- |
| $S$ | Matriks skor terskala $\frac{Q K^\top}{\sqrt{d_k}}$ | $n_q \times n_k$ |
| $M$ | Matriks masker aditif | $n_q \times n_k$, elemen $\in \{0, -\infty\}$ |
| $\mathcal{V}_i$ | Himpunan indeks *Key* yang diizinkan untuk *Query* ke-$i$ | Subhimpunan dari $\{1, \dots, n_k\}$ |
| $\alpha_{ij}$ | Bobot *attention* hasil *softmax* bermasker | $[0, 1]$, dengan $\sum_{j \in \mathcal{V}_i} \alpha_{ij} = 1$ |

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Posisi *Masking* di Dalam *Scaled Dot-Product Attention*

```mermaid
flowchart TD
    S["Skor Terskala S = (Q * K^T) / sqrt(d_k)"] --> Add["Penjumlahan Masker: S_masked = S + M"]
    Mask["Matriks Mask M (0 = Valid, -inf = Blokir)"] --> Add
    Add --> Softmax["Softmax per baris: exp(-inf) -> 0"]
    Softmax --> AttMat["Attention Matrix A (Bobot Terlarang = 0)"]
    AttMat --> Out["Weighted Sum: A * V"]
```

**Penjelasan Diagram 6.1:**
Operasi *masking* ditempatkan tepat di antara tahap *scaling* dan tahap *softmax*. Penempatan ini menjamin bahwa kontribusi skor dari token terlarang dihapus sebelum normalisasi probabilitas dilakukan.

### 6.2 Pola Matriks *Causal Mask* vs *Padding Mask* ($n = 4$)

```mermaid
flowchart LR
    subgraph Causal["Causal Mask (Segitiga Bawah Valid)"]
        direction TB
        C1["t1: [ 0, -inf, -inf, -inf ]"]
        C2["t2: [ 0,   0, -inf, -inf ]"]
        C3["t3: [ 0,   0,   0,  -inf ]"]
        C4["t4: [ 0,   0,   0,    0  ]"]
    end

    subgraph Padding["Padding Mask (t4 adalah PAD)"]
        direction TB
        P1["t1: [ 0,  0,  0, -inf ]"]
        P2["t2: [ 0,  0,  0, -inf ]"]
        P3["t3: [ 0,  0,  0, -inf ]"]
        P4["t4: [ 0,  0,  0, -inf ]"]
    end
```

**Penjelasan Diagram 6.2:**
Pada *Causal Mask*, token $t_1$ hanya boleh melihat $t_1$; $t_2$ boleh melihat $t_1, t_2$; dan seterusnya hingga membentuk matriks segitiga bawah. Pada *Padding Mask*, jika $t_4$ adalah `<PAD>`, maka seluruh kolom ke-$4$ diblokir dengan $-\infty$ untuk semua baris agar tidak ada token yang menyerap informasi dari `<PAD>`.

---

## 7. Contoh Numerik dan Ilustrasi Praktis

Misalkan terdapat sekuens berisi $n = 3$ token dengan matriks skor terskala $S \in \mathbb{R}^{3 \times 3}$:

$$S = \begin{bmatrix} 1{,}0 & 2{,}0 & 0{,}5 \\ 1{,}5 & 0{,}5 & 2{,}5 \\ 0{,}0 & 1{,}0 & 2{,}0 \end{bmatrix}$$

Kita ingin menerapkan **Causal Mask** agar setiap token tidak dapat melihat token di masa depan.

### Langkah 1: Bentuk Matriks *Causal Mask* ($M$) dan Jumlahkan ($S_{\text{masked}} = S + M$)

$$M = \begin{bmatrix} 0 & -\infty & -\infty \\ 0 & 0 & -\infty \\ 0 & 0 & 0 \end{bmatrix} \implies S_{\text{masked}} = S + M = \begin{bmatrix} 1{,}0 & -\infty & -\infty \\ 1{,}5 & 0{,}5 & -\infty \\ 0{,}0 & 1{,}0 & 2{,}0 \end{bmatrix}$$

### Langkah 2: Hitung *Softmax* per Baris ($A = \text{softmax}(S_{\text{masked}})$)
- **Baris 1 ($[1{,}0; \; -\infty; \; -\infty]$):**
  - $\exp(1{,}0) \approx 2{,}7183$, $\exp(-\infty) = 0$, $\exp(-\infty) = 0$. Jumlah $= 2{,}7183$.
  - $\alpha_{11} = \frac{2{,}7183}{2{,}7183} = 1{,}0000$, $\alpha_{12} = 0$, $\alpha_{13} = 0$.
- **Baris 2 ($[1{,}5; \; 0{,}5; \; -\infty]$):**
  - $\exp(1{,}5) \approx 4{,}4817$, $\exp(0{,}5) \approx 1{,}6487$, $\exp(-\infty) = 0$. Jumlah $= 6{,}1304$.
  - $\alpha_{21} = \frac{4{,}4817}{6{,}1304} \approx 0{,}7311$, $\alpha_{22} = \frac{1{,}6487}{6{,}1304} \approx 0{,}2689$, $\alpha_{23} = 0$.
- **Baris 3 ($[0{,}0; \; 1{,}0; \; 2{,}0]$):**
  - $\exp(0{,}0) = 1{,}0000$, $\exp(1{,}0) \approx 2{,}7183$, $\exp(2{,}0) \approx 7{,}3891$. Jumlah $= 11{,}1073$.
  - $\alpha_{31} = \frac{1{,}0000}{11{,}1073} \approx 0{,}0900$, $\alpha_{32} = \frac{2{,}7183}{11{,}1073} \approx 0{,}2447$, $\alpha_{33} = \frac{7{,}3891}{11{,}1073} \approx 0{,}6652$.

### Hasil Akhir *Attention Matrix* ($A$)

$$A \approx \begin{bmatrix} 1{,}0000 & 0{,}0000 & 0{,}0000 \\ 0{,}7311 & 0{,}2689 & 0{,}0000 \\ 0{,}0900 & 0{,}2447 & 0{,}6652 \end{bmatrix}$$

**Interpretasi Hasil:**
Meskipun pada skor awal $S$ token ke-2 memiliki skor tertinggi ke token ke-3 ($2{,}5$), setelah *causal mask* diterapkan, bobotnya ke token ke-3 menjadi tepat $0{,}0000$. Seluruh probabilitas token ke-2 ($0{,}7311 + 0{,}2689 = 1{,}0000$) terdistribusi hanya pada token ke-1 dan dirinya sendiri.

---

## 8. Ringkasan dan Poin-Poin Penting

1. **Fungsi Utama:** *Masking Mechanism* memblokir posisi token tertentu dalam perhitungan *attention* dengan menambahkan $-\infty$ pada skor mentah sebelum *softmax*.
2. **Dua Tipe Dasar:** *Causal Mask* (segitiga atas diblokir) untuk menjaga sifat autoregresif, dan *Padding Mask* (kolom `<PAD>` diblokir) untuk pemrosesan *batch* yang bersih.
3. **Alasan Posisi Pra-*Softmax*:** Karena $\exp(-\infty) = 0$, *softmax* otomatis menolkan bobot terlarang sekaligus menjaga jumlah bobot posisi valid tetap $1$.
4. **Pelatihan Paralel:** *Causal mask* memungkinkan seluruh token dalam kalimat pelatihan diproses paralel dalam satu langkah *forward pass* tanpa kebocoran masa depan.

---

## 9. Kartu Referensi Cepat (*Cheatsheet*)

- **Persamaan:** $A = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right)$
- **Konvensi Matriks Aditif $M$:** $0 \rightarrow \text{diizinkan}$, $-\infty \rightarrow \text{diblokir}$
- **Causal Mask:** $M_{ij} = -\infty$ untuk $j > i$ (menghasilkan matriks bobot segitiga bawah)
- **Padding Mask:** $M_{ij} = -\infty$ untuk $\text{token}_j = \texttt{<PAD>}$
- **Pengisian Nilai Aman di PyTorch:** `torch.finfo(scores.dtype).min` atau `float('-inf')` (hindari `-1e9` pada FP16)
- **Waspada `NaN`:** Jangan memblokir seluruh kolom pada satu baris sekaligus ($\mathcal{V}_i = \emptyset \implies 0/0 = \texttt{NaN}$).

---

## 10. Evaluasi Pemahaman (*Knowledge Assessment*)

1. **(Konseptual)** Mengapa kita menggunakan nilai $-\infty$ (bukan $0$) pada matriks masker aditif $M$ untuk memblokir posisi token tertentu?
2. **(Analitis)** Jelaskan dua masalah yang muncul jika kita membuang/menolkan bobot *attention* terlarang **setelah** fungsi *softmax* dijalankan, bukan sebelumnya!
3. **(Terapan - Kombinasi Masker)** Misalkan satu *batch* memiliki kalimat sepanjang $4$ token: `["Saya", "suka", "AI", "<PAD>"]`. Tuliskan matriks gabungan *Causal + Padding Mask* aditif ($4 \times 4$) menggunakan nilai $0$ dan $-\infty$ untuk posisi baris $1, 2, 3$ (token asli)!
4. **(Numerik)** Diketahui satu baris skor terskala $\mathbf{s} = [2{,}0; \; 0{,}0; \; 4{,}0; \; 1{,}0]$ dengan *causal mask* untuk token posisi ke-2 (hanya posisi $1$ dan $2$ yang diizinkan). Hitunglah vektor bobot *attention* $\boldsymbol{\alpha}$! *(Petunjuk: $e^2 \approx 7{,}3891$)*
5. **(Debugging)** Seorang insinyur ML melatih Transformer dengan presisi `float16` (FP16) dan mendapati error/overflow atau `NaN` saat menerapkan masker menggunakan nilai `-1e9` atau saat memblokir seluruh baris `<PAD>`. Jelaskan dua penyebab teknisnya!

---

## 11. Kunci Jawaban dan Penjelasan

1. **Jawaban Soal 1:**
   Karena operasi *masking* bersifat **aditif** ($S + M$) sebelum *softmax*. Nilai $0$ justru berarti **tidak mengubah skor** ($S_{ij} + 0 = S_{ij}$), dan bahkan jika skor diubah menjadi $0$, $\exp(0) = 1$ masih menghasilkan bobot positif yang besar. Sebaliknya, $-\infty$ membuat $S_{ij} + (-\infty) = -\infty$, sehingga $\exp(-\infty) = 0$ dan bobot akhirnya menjadi tepat nol.

2. **Jawaban Soal 2:**
   (1) Jumlah bobot pada baris tersebut menjadi kurang dari $1$ ($\sum_{j \in \mathcal{V}_i} \alpha_{ij} < 1$), sehingga merusak sifat kombinasi konveks dan mengecilkan skala vektor keluaran. (2) Token terlarang tetap ikut menyumbang $\exp(S_{ij})$ ke dalam penyebut *softmax*, sehingga mendistorsi rasio peluang relatif antar-token yang valid.

3. **Jawaban Soal 3:**
   Token ke-4 (`<PAD>`) tidak boleh dilihat oleh token mana pun (kolom 4 selalu $-\infty$), dan *causal mask* memblokir $j > i$:
   $$M_{\text{gabungan}} = \begin{bmatrix} 0 & -\infty & -\infty & -\infty \\ 0 & 0 & -\infty & -\infty \\ 0 & 0 & 0 & -\infty \\ \cdot & \cdot & \cdot & -\infty \end{bmatrix}$$
   *(Catatan: Pada baris ke-4 milik `<PAD>` itu sendiri, dalam implementasi *causal* umumnya diisi `[0, 0, 0, -inf]` agar tidak semua kolom $-\infty$, lalu outputnya diabaikan oleh loss mask).*

4. **Jawaban Soal 4:**
   - Masker untuk posisi ke-2: $M = [0, \; 0, \; -\infty, \; -\infty]$.
   - Skor bermasker: $[2{,}0; \; 0{,}0; \; -\infty; \; -\infty]$.
   - Eksponensial: $\exp(2{,}0) \approx 7{,}3891$, $\exp(0{,}0) = 1{,}0000$, $\exp(-\infty) = 0$, $\exp(-\infty) = 0$.
   - Jumlah penyebut $= 7{,}3891 + 1{,}0000 = 8{,}3891$.
   - Bobot *attention*:
     $$\boldsymbol{\alpha} = \left[\frac{7{,}3891}{8{,}3891}, \; \frac{1{,}0000}{8{,}3891}, \; 0, \; 0\right] \approx [0{,}8808; \; 0{,}1192; \; 0; \; 0]$$

5. **Jawaban Soal 5:**
   (1) Pada FP16, rentang nilai maksimum/minimum yang dapat direpresentasikan hanyalah sekitar $\pm 65\,504$, sehingga konstanta `-1e9` berada di luar rentang FP16 dan memicu *overflow/underflow* saat inisialisasi atau konversi tipe. (2) Apabila seluruh elemen dalam satu baris bernilai $-\infty$ (*all-masked row*), maka semua hasil $\exp(-\infty) = 0$, sehingga *softmax* menghitung $0 / 0 = \texttt{NaN}$ yang langsung merusak seluruh gradien *batch*.

---

## 12. Referensi

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS, 30. Sumber lokal: `raw/papers/arXiv-1706.03762v7/ms.tex`.
2. Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2018). *Improving Language Understanding by Generative Pre-Training (GPT-1)*. OpenAI.
3. Jiang, A. Q., et al. (2023). *Mistral 7B (Sliding Window Attention)*. arXiv:2310.06825.
