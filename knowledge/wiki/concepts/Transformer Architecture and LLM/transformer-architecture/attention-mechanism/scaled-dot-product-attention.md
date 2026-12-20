---
id: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:scaled-dot-product-attention
title: "Scaled Dot-Product Attention"
type: concept
status: active
confidence: 0.94
tags:
  - transformer
  - large-language-model
  - attention-mechanism
  - scaled-dot-product
  - softmax
created_at: "2026-12-13T00:00:00Z"
updated_at: "2026-12-20T19:42:17Z"
sources:
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
  - path: raw/papers/arXiv-1706.03762v7/model_architecture.tex
    title: Transformer Model Architecture (Scaled Dot-Product Attention)
    credibility: high
relations:
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:query-key-dan-value
    type: depends_on
    note: Scaled Dot-Product Attention beroperasi langsung pada matriks Query, Key, dan Value
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:dot-product-attention
    type: extends
    note: Menambahkan faktor penskalaan 1/sqrt(d_k) pada dot-product attention untuk stabilitas gradien
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:softmax-function
    type: depends_on
    note: Menggunakan fungsi softmax per baris untuk menormalisasi skor menjadi bobot probabilitas
  - target: okf:concept:arsitektur-transformer
    type: part_of
    note: Merupakan blok komputasi inti di dalam setiap head pada Multi-Head Attention Transformer
generated:
  by: gemini:hydrogen
  at: "2026-12-20T00:00:00+07:00"
---

# Scaled Dot-Product Attention

> [!ABSTRACT] Ringkasan Singkat
> **Scaled Dot-Product Attention** adalah mekanisme *attention* inti yang diperkenalkan dalam [[arsitektur-transformer|Arsitektur Transformer]] (Vaswani et al., 2017). Mekanisme ini menghitung keselarasan antara [[query-key-dan-value|Query ($Q$) dan Key ($K$)]] melalui perkalian *dot product*, menskalakannya dengan faktor $\frac{1}{\sqrt{d_k}}$ untuk mencegah saturasi gradien pada dimensi besar, menormalisasinya dengan [[softmax-function|fungsi Softmax]], lalu melakukan [[weighted-sum|penjumlahan berbobot]] terhadap **Value ($V$)**.

---

## 1. Prasyarat Pengetahuan dan Dasar-Dasar

Untuk memahami **Scaled Dot-Product Attention** secara menyeluruh, pembaca perlu menguasai fondasi berikut:

1. **Representasi [[query-key-dan-value|Query, Key, dan Value ($Q, K, V$)]]**
   - $Q \in \mathbb{R}^{n_q \times d_k}$ merepresentasikan kueri pencari informasi.
   - $K \in \mathbb{R}^{n_k \times d_k}$ merepresentasikan kunci pengenal setiap token sumber.
   - $V \in \mathbb{R}^{n_k \times d_v}$ merepresentasikan konten informasi aktual yang akan diagregasi.

2. **Operasi Matriks dan *Dot Product***
   - Perkalian matriks $Q K^\top$ menghitung *dot product* antara setiap baris vektor $\mathbf{q}_i$ dengan setiap baris vektor $\mathbf{k}_j$ secara serentak.
   - Operasi ini sangat dioptimalkan pada perangkat keras akselerator modern (GPU/TPU) melalui pustaka GEMM (*General Matrix Multiply*).

3. **Teori Probabilitas Dasar: Rata-rata (*Mean*) dan Variansi (*Variance*)**
   - Untuk dua variabel acak independen $X$ dan $Y$ dengan rata-rata $0$ dan variansi $1$, hasil kali $XY$ memiliki rata-rata $0$ dan variansi $1$.
   - Jika $d_k$ suku independen tersebut dijumlahkan, variansi totalnya bertambah secara linear menjadi $d_k$, sehingga simpangan bakunya menjadi $\sqrt{d_k}$.

4. **Fungsi Eksponensial dan [[softmax-function|Softmax]]**
   - Fungsi $\text{softmax}$ mengubah vektor skor riil $(-\infty, +\infty)$ menjadi distribusi probabilitas $(0, 1)$ yang berjumlah $1$.
   - Sifat fungsi eksponensial $e^x$ membuat perbedaan nilai input yang besar menghasilkan distribusi yang sangat tajam (mendekati *one-hot*).

---

## 2. Pernyataan Masalah dan Motivasi

### Masalah Utama yang Diselesaikan
Dalam perancangan mekanisme *attention* berbasis perkalian matriks, terdapat dua tantangan teknis utama:
1. **Efisiensi Komputasi:** Bagaimana menghitung skor relevansi antar semua pasangan token dalam sekuens secara paralel dan cepat?
2. **Stabilitas Numerik dan Gradien pada Dimensi Tinggi:** Mengapa [[dot-product-attention|Dot-Product Attention]] biasa gagal atau melambat secara drastis ketika dimensi vektor $d_k$ membesar?

### Keterbatasan Pendekatan Sebelumnya
- **Additive Attention (Bahdanau et al., 2014):** Menggunakan jaringan saraf *feed-forward* satu lapis tersembunyi ($\mathbf{v}_a^\top \tanh(W_1 \mathbf{q} + W_2 \mathbf{k})$) untuk menghitung skor kecocokan. Meskipun stabil pada berbagai dimensi, metode ini memerlukan lebih banyak memori dan operasi non-linear per pasangan token sehingga lebih lambat dibanding perkalian matriks murni.
- **Unscaled Dot-Product Attention (Luong et al., 2015):** Menghitung skor secara langsung dengan $Q K^\top$ tanpa pembagian $\sqrt{d_k}$. Untuk nilai $d_k$ kecil, performanya setara dengan *Additive Attention*. Namun, ketika $d_k$ besar (misalnya $d_k = 64$ atau $512$), magnitudo *dot product* tumbuh sangat besar. Akibatnya:
  - Fungsi *softmax* terdorong ke wilayah di mana satu elemen mendekati $1$ dan sisanya mendekati $0$.
  - Di wilayah saturasi ini, **gradien fungsi *softmax* mendekati nol**, sehingga proses *backpropagation* terhambat (*vanishing gradient*) dan model sulit belajar.

### Mengapa Penskalaan $\frac{1}{\sqrt{d_k}}$ Diperlukan dan Signifikansinya
Dengan menambahkan satu operasi pembagian sederhana $\frac{1}{\sqrt{d_k}}$, *Scaled Dot-Product Attention* menggabungkan **kecepatan komputasi perkalian matriks** (seperti *Dot-Product Attention*) dengan **stabilitas gradien pada dimensi besar** (seperti *Additive Attention*). Mekanisme ini kini menjadi standar de facto pada hampir seluruh *Large Language Models* modern (GPT, LLaMA, Gemma, Claude, Mistral) serta arsitektur Vision Transformer (ViT).

---

## 3. Definisi dan Konsep Inti

**Scaled Dot-Product Attention** adalah fungsi pemetaan dari sebuah *Query* dan himpunan pasangan *Key-Value* menuju sebuah vektor keluaran, di mana keluaran tersebut dihitung sebagai penjumlahan berbobot dari seluruh *Value*, dengan bobot tiap *Value* ditentukan oleh fungsi kecocokan *dot product* antara *Query* dan *Key* yang telah diskalakan dengan $\frac{1}{\sqrt{d_k}}$ dan dinormalisasi menggunakan *softmax*.

### Komponen Operasional Utama
1. **Unscaled Similarity ($Q K^\top$):** Menghasilkan [[attention-score|Attention Score]] mentah untuk setiap pasangan $(i, j)$.
2. **Scaling Factor ($\frac{1}{\sqrt{d_k}}$):** Faktor normalisasi variansi yang menjaga skala skor sebelum masuk ke *softmax*.
3. **Masking (Opsional):** Penambahan matriks *mask* $M$ (berisi $0$ untuk posisi valid dan $-\infty$ untuk posisi terlarang) guna mendukung *causal attention* atau *padding mask*.
4. **Attention Weights ($\text{softmax}$):** Mengubah skor menjadi [[attention-weight|bobot probabilitas]] pada [[attention-matrix|Attention Matrix]].
5. **Context Aggregation ($\cdot V$):** Mengalikan bobot probabilitas dengan matriks *Value* untuk menghasilkan representasi kontekstual baru.

### Klarifikasi Miskonsepsi Umum
- **Miskonsepsi 1:** *"Faktor $\frac{1}{\sqrt{d_k}}$ bertujuan agar nilai skor berada di rentang $[0, 1]$."*  
  **Fakta:** Salah. Pembagian oleh $\sqrt{d_k}$ **tidak** membatasi skor ke rentang $[0, 1]$; skor masih bisa bernilai negatif atau lebih dari $1$. Tujuannya adalah menormalkan **variansi** distribusi skor dari $d_k$ kembali menjadi $1$. Rentang $[0, 1]$ baru dihasilkan oleh fungsi *softmax* setelahnya.
- **Miskonsepsi 2:** *"Scaling menggunakan $\frac{1}{d_k}$ (tanpa akar) memberikan efek yang sama."*  
  **Fakta:** Salah. Karena $\text{Var}(c X) = c^2 \text{Var}(X)$, jika $\text{Var}(Q K^\top) = d_k$, maka untuk membuat variansinya menjadi $1$ dibutuhkan $c^2 = \frac{1}{d_k}$, yaitu $c = \frac{1}{\sqrt{d_k}}$. Jika dibagi $d_k$, variansi akan menyusut menjadi $\frac{1}{d_k}$ (terlalu kecil/seragam), yang justru melemahkan kemampuan model membedakan token relevan.

---

## 4. Penjelasan Teknis Mendalam

### 4.1 Alur Komputasi Langkah demi Langkah
1. **Perkalian Matriks $Q$ dan $K^\top$:**  
   Matriks $Q \in \mathbb{R}^{n_q \times d_k}$ dikalikan dengan $K^\top \in \mathbb{R}^{d_k \times n_k}$, menghasilkan matriks skor mentah $S_{\text{raw}} \in \mathbb{R}^{n_q \times n_k}$. Kompleksitas langkah ini adalah $O(n_q n_k d_k)$.
2. **Penskalaan (*Scaling*):**  
   Setiap elemen $S_{\text{raw}}$ dibagi dengan $\sqrt{d_k}$. Secara numerik pada GPU, operasi ini diimplementasikan sebagai perkalian dengan konstanta prahitung `scale = 1.0 / sqrt(d_k)` karena perkalian lebih cepat daripada pembagian titik-ambang (*floating-point division*).
3. **Penerapan *Masking* (Opsional):**  
   Sebelum *softmax*, [[masking-mechanism|matriks mask]] $M \in \mathbb{R}^{n_q \times n_k}$ dapat ditambahkan: $S_{\text{masked}} = S + M$. Posisi yang di-*mask* diberi nilai $-\infty$ (atau nilai negatif sangat besar seperti `-1e9` / `-inf` pada presisi FP16/BF16) sehingga $\exp(-\infty) = 0$.
4. **Normalisasi *Softmax*:**  
   *Softmax* diterapkan secara independen pada **setiap baris** (sumbu $n_k$). Dalam implementasi nyata, digunakan *safe softmax* dengan mengurangkan nilai maksimum baris terlebih dahulu ($\max_j S_{ij}$) untuk mencegah *numerical overflow* pada $\exp(\cdot)$.
5. **Agregasi *Value*:**  
   Matriks bobot $A \in \mathbb{R}^{n_q \times n_k}$ dikalikan dengan $V \in \mathbb{R}^{n_k \times d_v}$, menghasilkan $Z \in \mathbb{R}^{n_q \times d_v}$ dengan kompleksitas $O(n_q n_k d_v)$.

### 4.2 Peran dalam *Multi-Head Attention* dan Optimasi Modern
- Di dalam Transformer, *Scaled Dot-Product Attention* dijalankan secara paralel oleh $h$ kepala (*heads*). Jika $d_{\text{model}} = 512$ dan $h = 8$, maka setiap *head* memiliki $d_k = d_v = 64$, sehingga faktor skalanya adalah $\sqrt{64} = 8$.
- **FlashAttention (Dao et al., 2022):** Secara matematis tetap menghitung *Scaled Dot-Product Attention* yang persis sama, namun menghindari penulisan matriks $A \in \mathbb{R}^{n \times n}$ ke memori utama GPU (HBM) dengan teknik *tiling* dan *online softmax* di SRAM.

### 4.3 Kelebihan dan Keterbatasan
- **Kelebihan:** Sangat paralel; tidak ada parameter belajar tambahan di dalam fungsi *attention* itu sendiri (seluruh parameter berada pada proyeksi linear sebelum dan sesudahnya); stabil pada berbagai ukuran $d_k$.
- **Keterbatasan:** Matriks antara $S$ dan $A$ berukuran $n_q \times n_k$, sehingga [[computational-complexity|kompleksitas memori dan komputasi]] tumbuh kuadratik $O(n^2)$ pada *self-attention* terhadap panjang sekuens $n$.

---

## 5. Formulasi Matematika dan Persamaan

### 5.1 Persamaan Utama *Scaled Dot-Product Attention*

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

Jika menyertakan matriks *mask* opsional $M$:

$$\text{Attention}(Q, K, V, M) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$$

- **Cara membaca:** "Attention terhadap Query $Q$, Key $K$, dan Value $V$ sama dengan softmax dari hasil kali $Q$ dan transpose $K$ yang dibagi akar $d_k$ (ditambah mask $M$ bila ada), lalu dikalikan dengan matriks Value $V$."

### 5.2 Pembuktian Variansi dan Alasan Faktor Skala $\sqrt{d_k}$
Misalkan $\mathbf{q} = (q_1, \dots, q_{d_k})$ dan $\mathbf{k} = (k_1, \dots, k_{d_k})$ adalah dua vektor acak di mana setiap komponen $q_m$ dan $k_m$ merupakan variabel acak independen berdistribusi identik (*i.i.d.*) dengan rata-rata $\mathbb{E}[q_m] = \mathbb{E}[k_m] = 0$ dan variansi $\text{Var}(q_m) = \text{Var}(k_m) = 1$.

Untuk *dot product* $\mathbf{q} \cdot \mathbf{k} = \sum_{m=1}^{d_k} q_m k_m$:
1. **Rata-rata:**
   $$\mathbb{E}[\mathbf{q} \cdot \mathbf{k}] = \sum_{m=1}^{d_k} \mathbb{E}[q_m]\mathbb{E}[k_m] = 0$$
2. **Variansi:**
   $$\text{Var}(\mathbf{q} \cdot \mathbf{k}) = \sum_{m=1}^{d_k} \text{Var}(q_m k_m) = \sum_{m=1}^{d_k} \mathbb{E}[q_m^2]\mathbb{E}[k_m^2] = \sum_{m=1}^{d_k} (1)(1) = d_k$$

Dengan membagi skor oleh $\sqrt{d_k}$:

$$\text{Var}\left(\frac{\mathbf{q} \cdot \mathbf{k}}{\sqrt{d_k}}\right) = \left(\frac{1}{\sqrt{d_k}}\right)^2 \text{Var}(\mathbf{q} \cdot \mathbf{k}) = \frac{d_k}{d_k} = 1$$

**Asumsi Validitas:** Pembuktian di atas mengasumsikan komponen $q_m$ dan $k_m$ memiliki rata-rata $0$, variansi satuan, dan tidak saling berkorelasi. Meski dalam jaringan saraf terlatih asumsi independensi sempurna tidak selalu terpenuhi secara ketat, faktor $\frac{1}{\sqrt{d_k}}$ secara empiris sangat efektif menjaga skala logit di sekitar orde satuan.

### Tabel Simbol dan Dimensi

| Simbol | Makna / Deskripsi | Dimensi |
| :--- | :--- | :--- |
| $Q$ | Matriks *Query* | $n_q \times d_k$ |
| $K$ | Matriks *Key* | $n_k \times d_k$ |
| $V$ | Matriks *Value* | $n_k \times d_v$ |
| $d_k$ | Dimensi fitur *Query* dan *Key* | Skalar bilangan bulat $\ge 1$ |
| $d_v$ | Dimensi fitur *Value* | Skalar bilangan bulat $\ge 1$ |
| $M$ | Matriks *mask* ($0$ untuk valid, $-\infty$ untuk terlarang) | $n_q \times n_k$ |
| $\text{softmax}(\cdot)$ | Normalisasi eksponensial per baris | $n_q \times n_k \rightarrow n_q \times n_k$ |
| $Z$ | Matriks keluaran *attention* | $n_q \times d_v$ |

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Arsitektur Operasi *Scaled Dot-Product Attention*

```mermaid
flowchart TD
    Q["Query Q (n_q x d_k)"] --> MatMul1["MatMul: Q * K^T"]
    K["Key K (n_k x d_k)"] --> MatMul1
    MatMul1 --> Scale["Scale: dibagi sqrt(d_k)"]
    Scale --> Mask["Mask (Opsional: + M)"]
    Mask --> Softmax["Softmax (per baris)"]
    Softmax --> MatMul2["MatMul: A * V"]
    V["Value V (n_k x d_v)"] --> MatMul2
    MatMul2 --> Out["Output Z (n_q x d_v)"]
```

**Penjelasan Diagram 6.1:**
Diagram di atas merepresentasikan alur data *Scaled Dot-Product Attention* sebagaimana digambarkan dalam makalah *Attention Is All You Need*. Operasi dimulai dari pencocokan matriks $Q$ dan $K$, diikuti penskalaan konstanta, penyaringan opsional melalui *mask*, normalisasi probabilitas lewat *softmax*, dan diakhiri oleh perkalian dengan matriks $V$.

### 6.2 Efek *Scaling* terhadap Distribusi *Softmax*

```mermaid
flowchart LR
    Raw["Skor Besar pada d_k Tinggi (mis. 0, 24, 8)"] --> NoScale["Tanpa Scaling"]
    Raw --> WithScale["Dengan Scaling (dibagi sqrt(64) = 8)"]
    NoScale --> Sat["Softmax Jenuh: (0.00, 1.00, 0.00)"]
    WithScale --> Smooth["Softmax Halus: (0.04, 0.84, 0.11)"]
    Sat --> Vanish["Gradien Mendekati Nol"]
    Smooth --> Healthy["Gradien Sehat untuk Backprop"]
```

**Penjelasan Diagram 6.2:**
Ketika $d_k$ besar (misalnya $64$), skor mentah dapat mencapai nilai puluhan. Tanpa *scaling*, fungsi eksponensial pada *softmax* membesar secara ekstrem sehingga menghasilkan distribusi nyaris deterministik *(100% pada satu token)* dan mematikan gradien. Penskalaan membawa skor kembali ke rentang moderat $[0, 3, 1]$ sehingga beberapa token relevan tetap berbagi bobot dan sinyal gradien mengalir lancar.

---

## 7. Contoh Numerik dan Ilustrasi Praktis

Misalkan terdapat $n = 3$ token dengan $d_k = 4$ dan $d_v = 2$. Diketahui matriks $Q, K \in \mathbb{R}^{3 \times 4}$ dan $V \in \mathbb{R}^{3 \times 2}$:

$$Q = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 2 & 0 & 1 \\ 1 & 1 & 1 & 1 \end{bmatrix}, \quad K = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 2 & 0 & 0 & 1 \end{bmatrix}, \quad V = \begin{bmatrix} 1 & 0 \\ 0 & 2 \\ 3 & 1 \end{bmatrix}$$

### Langkah 1: Hitung $Q K^\top$
Dengan $K^\top \in \mathbb{R}^{4 \times 3}$:

$$Q K^\top = \begin{bmatrix} 1(1)+0+1(1)+0 & 0+0+0+0 & 1(2)+0+0+0 \\ 0+0+0+0 & 0+2(1)+0+1(1) & 0+0+0+1(1) \\ 1(1)+0+1(1)+0 & 0+1(1)+0+1(1) & 1(2)+0+0+1(1) \end{bmatrix} = \begin{bmatrix} 2 & 0 & 2 \\ 0 & 3 & 1 \\ 2 & 2 & 3 \end{bmatrix}$$

### Langkah 2: Penskalaan dengan $\sqrt{d_k} = \sqrt{4} = 2$
Bagi setiap elemen dengan $2$:

$$S = \frac{Q K^\top}{2} = \begin{bmatrix} 1{,}0 & 0{,}0 & 1{,}0 \\ 0{,}0 & 1{,}5 & 0{,}5 \\ 1{,}0 & 1{,}0 & 1{,}5 \end{bmatrix}$$

### Langkah 3: Terapkan *Softmax* per Baris ($A = \text{softmax}(S)$)
- **Baris 1 ($[1{,}0; \; 0{,}0; \; 1{,}0]$):**
  - $\exp(1{,}0) \approx 2{,}7183$, $\exp(0{,}0) = 1{,}0000$, $\exp(1{,}0) \approx 2{,}7183$. Jumlah $= 6{,}4366$.
  - $A_{1,:} \approx [0{,}4223; \; 0{,}1554; \; 0{,}4223]$.
- **Baris 2 ($[0{,}0; \; 1{,}5; \; 0{,}5]$):**
  - $\exp(0{,}0) = 1{,}0000$, $\exp(1{,}5) \approx 4{,}4817$, $\exp(0{,}5) \approx 1{,}6487$. Jumlah $= 7{,}1304$.
  - $A_{2,:} \approx [0{,}1402; \; 0{,}6285; \; 0{,}2312]$.
- **Baris 3 ($[1{,}0; \; 1{,}0; \; 1{,}5]$):**
  - $\exp(1{,}0) \approx 2{,}7183$, $\exp(1{,}0) \approx 2{,}7183$, $\exp(1{,}5) \approx 4{,}4817$. Jumlah $= 9{,}9183$.
  - $A_{3,:} \approx [0{,}2741; \; 0{,}2741; \; 0{,}4519]$.

### Langkah 4: Hitung Output Akhir ($Z = A V$)
- **Token 1:** $0{,}4223[1, 0] + 0{,}1554[0, 2] + 0{,}4223[3, 1] = [1{,}6893; \; 0{,}7330]$
- **Token 2:** $0{,}1402[1, 0] + 0{,}6285[0, 2] + 0{,}2312[3, 1] = [0{,}8339; \; 1{,}4883]$
- **Token 3:** $0{,}2741[1, 0] + 0{,}2741[0, 2] + 0{,}4519[3, 1] = [1{,}6297; \; 1{,}0000]$

$$Z \approx \begin{bmatrix} 1{,}6893 & 0{,}7330 \\ 0{,}8339 & 1{,}4883 \\ 1{,}6297 & 1{,}0000 \end{bmatrix}$$

**Perbandingan Tanpa *Scaling* pada $d_k = 64$:**  
Jika $d_k = 64$ menghasilkan skor mentah $[0, 24, 8]$, tanpa *scaling* hasil *softmax*-nya adalah $[0{,}00000000; \; 0{,}99999989; \; 0{,}00000011]$ (hampir jenuh total). Dengan dibagi $\sqrt{64} = 8$ menjadi $[0, 3, 1]$, *softmax* menghasilkan $[0{,}0420; \; 0{,}8438; \; 0{,}1142]$, menjaga gradien tetap sehat.

---

## 8. Ringkasan dan Poin-Poin Penting

1. **Inti Mekanisme:** *Scaled Dot-Product Attention* menghitung $\text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$.
2. **Keunggulan Komputasi:** Mengandalkan perkalian matriks murni sehingga jauh lebih cepat dan hemat memori dibanding *Additive Attention* pada implementasi GPU modern.
3. **Kunci Stabilitas ($\frac{1}{\sqrt{d_k}}$):** Menjaga variansi *dot product* tetap sebesar $1$ terlepas dari seberapa besar $d_k$, sehingga menghindari wilayah saturasi fungsi *softmax* (*vanishing gradient*).
4. **Dukungan *Masking*:** Dapat langsung dikombinasikan dengan *causal mask* atau *padding mask* sebelum tahap *softmax*.
5. **Batu Bata *Multi-Head Attention*:** Setiap *head* pada Transformer mengeksekusi persamaan ini secara independen dan paralel.

---

## 9. Kartu Referensi Cepat (*Cheatsheet*)

- **Rumus Dasar:** $\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$
- **Rumus dengan Masking:** $\text{Attention}(Q, K, V, M) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$
- **Faktor Skala:** $s = \frac{1}{\sqrt{d_k}}$ (bukan $\frac{1}{d_k}$)
- **Sifat Matriks Bobot $A$:** Berukuran $n_q \times n_k$, setiap elemen $A_{ij} \in [0, 1]$, dan $\sum_{j=1}^{n_k} A_{ij} = 1$.
- **Kompleksitas Waktu:** $O(n_q n_k d_k + n_q n_k d_v) \approx O(n^2 d)$ untuk *self-attention*.
- **Kompleksitas Memori (Standar vs FlashAttention):** $O(n^2)$ pada implementasi naif; $O(n)$ pada *FlashAttention* melalui *tiling*.

---

## 10. Evaluasi Pemahaman (*Knowledge Assessment*)

1. **(Konseptual)** Apa perbedaan struktural utama antara *Dot-Product Attention* (Luong) dan *Scaled Dot-Product Attention* (Vaswani), dan masalah apa yang dipecahkan oleh perbedaan tersebut?
2. **(Matematis - Variansi)** Jika komponen vektor $\mathbf{q}$ dan $\mathbf{k}$ berdimensi $d_k = 100$ adalah variabel acak independen dengan rata-rata $0$ dan variansi $1$, berapakah variansi dari $\mathbf{q} \cdot \mathbf{k}$ sebelum dan sesudah dikalikan dengan $\frac{1}{\sqrt{d_k}}$?
3. **(Analitis)** Mengapa operasi *masking* (penambahan nilai $-\infty$ untuk token masa depan) harus dilakukan **sebelum** fungsi *softmax* dan bukan sesudahnya?
4. **(Numerik)** Diketahui $d_k = 9$, dengan satu *query* $\mathbf{q}$ dan dua *key* $\mathbf{k}_1, \mathbf{k}_2$ yang menghasilkan *dot product* mentah $\mathbf{q} \cdot \mathbf{k}_1 = 6$ dan $\mathbf{q} \cdot \mathbf{k}_2 = 3$. Jika $\mathbf{v}_1 = [1, 4]$ dan $\mathbf{v}_2 = [5, 0]$, hitunglah bobot *attention* $(\alpha_1, \alpha_2)$ dan vektor keluaran $\mathbf{z}$! *(Petunjuk: $e^1 \approx 2{,}7183$)*
5. **(Analitis - Implementasi)** Dalam implementasi *Scaled Dot-Product Attention* pada GPU, mengapa *softmax* biasanya dihitung dalam presisi FP32 meskipun $Q, K, V$ bertipe FP16 atau BF16, dan mengapa nilai maksimum baris selalu dikurangkan terlebih dahulu?

---

## 11. Kunci Jawaban dan Penjelasan

1. **Jawaban Soal 1:**
   Perbedaan strukturalnya adalah penambahan faktor pembagi $\frac{1}{\sqrt{d_k}}$ sebelum fungsi *softmax*. Faktor ini memecahkan masalah **saturasi fungsi *softmax* (*vanishing gradient*)** ketika dimensi $d_k$ bernilai besar, di mana magnitudo *dot product* membesar dan mendorong *softmax* menghasilkan distribusi hampir *one-hot* dengan gradien mendekati nol.

2. **Jawaban Soal 2:**
   - **Sebelum penskalaan:** $\text{Var}(\mathbf{q} \cdot \mathbf{k}) = d_k = 100$ (simpangan baku $= 10$).
   - **Sesudah dikalikan $\frac{1}{\sqrt{100}} = \frac{1}{10}$:** $\text{Var}\left(\frac{\mathbf{q} \cdot \mathbf{k}}{10}\right) = \left(\frac{1}{10}\right)^2 \cdot 100 = 1$.

3. **Jawaban Soal 3:**
   Penambahan $-\infty$ sebelum *softmax* memastikan bahwa $\exp(-\infty) = 0$, sehingga bobot token terlarang menjadi tepat $0$ **dan** sisa bobot pada token-token yang valid tetap ternormalisasi sehingga jumlah totalnya sama dengan $1$. Jika dilakukan setelah *softmax* (misalnya langsung mengalikan bobot menjadi $0$), jumlah bobot baris tidak lagi sama dengan $1$ dan nilai token terlarang tetap memengaruhi penyebut *softmax* token yang valid.

4. **Jawaban Soal 4:**
   - Faktor skala: $\sqrt{d_k} = \sqrt{9} = 3$.
   - Skor terskala: $e_1 = \frac{6}{3} = 2$, $e_2 = \frac{3}{3} = 1$.
   - Selisih untuk memudahkan perhitungan (sifat *shift invariance* softmax): $\alpha_1 = \frac{e^2}{e^2 + e^1} = \frac{e^1}{e^1 + 1} \approx \frac{2{,}7183}{3{,}7183} \approx 0{,}7311$, dan $\alpha_2 = 1 - 0{,}7311 = 0{,}2689$.
   - Output $\mathbf{z}$:
     $$\mathbf{z} = 0{,}7311 \begin{bmatrix} 1 & 4 \end{bmatrix} + 0{,}2689 \begin{bmatrix} 5 & 0 \end{bmatrix} = \begin{bmatrix} 0{,}7311 + 1{,}3445 & 2{,}9244 + 0 \end{bmatrix} = \begin{bmatrix} 2{,}0756 & 2{,}9244 \end{bmatrix}$$

5. **Jawaban Soal 5:**
   - Pengurangan nilai maksimum baris ($x_j - \max_m x_m$) menjamin seluruh argumen $\exp(\cdot)$ bernilai $\le 0$ sehingga nilainya berada di $(0, 1]$ dan tidak mengalami *numerical overflow* (NaN/Inf).
   - Perhitungan *softmax* dilakukan dalam presisi FP32 karena operasi eksponensial dan penjumlahan panjang sekuens rentan terhadap galat pembulatan (*rounding error*) dan *underflow* apabila dieksekusi pada rentang dinamis FP16 yang sempit.

---

## 12. Referensi

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. Advances in Neural Information Processing Systems (NeurIPS), 30. Sumber lokal: `raw/papers/arXiv-1706.03762v7/ms.tex`.
2. Luong, M.-T., Pham, H., & Manning, C. D. (2015). *Effective Approaches to Attention-based Neural Machine Translation*. EMNLP 2015.
3. Bahdanau, D., Cho, K., & Bengio, Y. (2014). *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR 2015.
4. Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. NeurIPS 2022.
