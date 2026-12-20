---
id: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:weighted-sum
title: "Weighted Sum"
type: concept
status: active
confidence: 0.94
tags:
  - transformer
  - large-language-model
  - attention-mechanism
  - weighted-sum
  - convex-combination
created_at: "2026-12-13T00:00:00Z"
updated_at: "2026-12-20T19:49:27Z"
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
    note: Weighted sum merupakan tahap akhir dalam Scaled Dot-Product Attention untuk menghasilkan matriks output Z
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:attention-weight
    type: depends_on
    note: Menggunakan skalar attention weight hasil softmax sebagai koefisien pembobotan
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:query-key-dan-value
    type: depends_on
    note: Mengagregasi vektor-vektor Value (V) menjadi representasi kontekstual
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:attention-matrix
    type: relates_to
    note: Dalam bentuk matriks, weighted sum dieksekusi sebagai perkalian Attention Matrix A dengan Value V
generated:
  by: gemini:hydrogen
  at: "2026-12-20T00:00:00+07:00"
---

# Weighted Sum

> [!ABSTRACT] Ringkasan Singkat
> **Weighted Sum** (*penjumlahan berbobot*) adalah operasi aljabar linear terakhir di dalam [[scaled-dot-product-attention|Scaled Dot-Product Attention]] yang menggabungkan seluruh vektor [[query-key-dan-value|Value ($V$)]] menggunakan koefisien [[attention-weight|Attention Weight]] ($\alpha_{ij}$) hasil [[softmax-function|Softmax]]. Karena setiap baris bobot bernilai non-negatif dan berjumlah tepat $1$, operasi ini membentuk **kombinasi konveks (*convex combination*)** yang memadukan informasi kontekstual dari berbagai token relevan menjadi satu representasi vektor keluaran yang stabil.

---

## 1. Prasyarat Pengetahuan dan Dasar-Dasar

Untuk memahami **Weighted Sum** dalam konteks mekanisme *attention*, pembaca perlu menguasai konsep dasar berikut:

1. **Kombinasi Linear Vektor (*Linear Combination*)**
   - Untuk himpunan vektor $\{\mathbf{v}_1, \dots, \mathbf{v}_n\} \subset \mathbb{R}^{d_v}$ dan skalar $\{c_1, \dots, c_n\} \subset \mathbb{R}$, kombinasi linearnya adalah $\sum_{j=1}^n c_j \mathbf{v}_j$.
   - Operasi ini dilakukan secara *element-wise* pada setiap komponen dimensi vektor.

2. **Kombinasi Konveks (*Convex Combination*)**
   - Kombinasi linear khusus di mana seluruh koefisien bersifat non-negatif ($c_j \ge 0$) dan berjumlah tepat satu ($\sum_{j=1}^n c_j = 1$).
   - Secara geometris, hasil kombinasi konveks selalu berada di dalam **selubung konveks (*convex hull*)** dari vektor-vektor penyusunnya, sehingga besar (*norm*) vektor keluaran tidak akan meledak melebihi norma vektor input terbesar.

3. **Perkalian Matriks ($A \cdot V$)**
   - Penjumlahan berbobot untuk seluruh $n_q$ token *query* secara bersamaan diekspresikan sebagai perkalian antara [[attention-matrix|Attention Matrix]] $A \in \mathbb{R}^{n_q \times n_k}$ dan matriks *Value* $V \in \mathbb{R}^{n_k \times d_v}$.

---

## 2. Pernyataan Masalah dan Motivasi

### Masalah Utama yang Diselesaikan
Setelah mekanisme *attention* menghitung seberapa relevan setiap token sumber ($K$) terhadap token target ($Q$) dalam bentuk probabilitas $\alpha_{ij}$, muncul pertanyaan: **bagaimana cara mengonstruksi vektor representasi kontekstual baru bagi token target berdasarkan tingkat relevansi tersebut?**

### Keterbatasan Pendekatan Alternatif
- **Pemilihan Tunggal (`argmax` / *Hard Attention*):** Hanya mengambil satu vektor *Value* dengan bobot tertinggi ($\mathbf{z}_i = \mathbf{v}_{\arg\max_j \alpha_{ij}}$). Pendekatan ini membuang seluruh konteks sekunder dari kata lain dan tidak dapat dilatih dengan *backpropagation* standar karena fungsi indeks diskrit tidak terdiferensiasi.
- **Rata-Rata Seragam (*Mean Pooling*):** Menjumlahkan semua vektor *Value* dengan bobot sama $\frac{1}{n_k}$ tanpa memandang relevansi. Ini membuat sinyal token penting tenggelam oleh kata-kata pengisi (*noise*) pada kalimat panjang.
- **Penjumlahan Tanpa Normalisasi Bobot:** Jika bobot $\alpha_{ij}$ tidak berjumlah $1$, magnitudo vektor keluaran akan berubah-ubah secara drastis tergantung panjang sekuens $n_k$, menyebabkan ketidakstabilan skala aktivasi di lapisan *Transformer* berikutnya.

### Mengapa *Weighted Sum* Berbasis Probabilitas Diperlukan
*Weighted sum* dengan koefisien hasil *softmax* ($\sum_j \alpha_{ij} = 1$) memungkinkan setiap token target **mencampur informasi dari banyak token secara halus (*soft blending*)**, sepenuhnya **terdiferensiasi**, dan **invarian terhadap panjang sekuens** dalam hal skala norma vektor.

---

## 3. Definisi dan Konsep Inti

**Weighted Sum** pada *attention* adalah proses agregasi vektor di mana representasi keluaran $\mathbf{z}_i \in \mathbb{R}^{d_v}$ untuk *query* ke-$i$ dihitung sebagai jumlah seluruh vektor *Value* $\mathbf{v}_j$ yang masing-masing diskalakan oleh bobot probabilitas $\alpha_{ij}$:

$$\mathbf{z}_i = \sum_{j=1}^{n_k} \alpha_{ij} \mathbf{v}_j$$

### Peran dalam Ekosistem *Attention*
1. **Tahap Pencarian ($Q K^\top$):** Menentukan *siapa* yang relevan.
2. **Tahap Pembobotan (*Softmax*):** Menentukan *seberapa besar* porsi kontribusi tiap token.
3. **Tahap Agregasi (*Weighted Sum* dengan $V$):** Menentukan *isi informasi* apa yang benar-benar diambil dan digabungkan.

### Klarifikasi Miskonsepsi Umum
- **Miskonsepsi 1:** *"Weighted sum melakukan perkalian elemen antara satu vektor dengan vektor lain (element-wise vector product)."*  
  **Fakta:** Salah. Pada tahap ini, setiap bobot $\alpha_{ij}$ adalah **skalar**, sedangkan $\mathbf{v}_j$ adalah **vektor** berdimensi $d_v$. Skalar $\alpha_{ij}$ mengalikan seluruh $d_v$ komponen pada vektor $\mathbf{v}_j$, lalu hasilnya dijumlahkan lintas indeks $j$.
- **Miskonsepsi 2:** *"Dimensi output weighted sum harus sama dengan dimensi Query dan Key ($d_k$)."*  
  **Fakta:** Tidak harus. Dimensi keluaran $\mathbf{z}_i$ mengikuti dimensi vektor **Value ($d_v$)**, bukan $d_k$. Dalam matriks $Z = A V$, perkalian $(n_q \times n_k) \cdot (n_k \times d_v)$ menghasilkan dimensi $(n_q \times d_v)$.

---

## 4. Penjelasan Teknis Mendalam

### 4.1 Mekanisme Pencampuran Informasi (*Information Blending*)
Bayangkan sebuah kalimat: *"Kucing itu tidur karena **ia** lelah."*  
Saat memproses kata **"ia"** (sebagai *Query*):
- Bobot *attention* terhadap **"Kucing"** bernilai tinggi, misalnya $\alpha_{\text{ia, Kucing}} = 0{,}75$.
- Bobot terhadap **"tidur"** bernilai sedang, misalnya $\alpha_{\text{ia, tidur}} = 0{,}15$, dan sisanya tersebar kecil ke kata lain.
Melalui *weighted sum*, vektor keluaran untuk **"ia"** menjadi $0{,}75 \mathbf{v}_{\text{Kucing}} + 0{,}15 \mathbf{v}_{\text{tidur}} + \dots$. Artinya, representasi kata **"ia"** kini secara matematis membawa $75\%$ fitur semantik dari **"Kucing"** (hewan, subjek tunggal) dan konteks aktivitas **"tidur"**.

### 4.2 Jaminan Batas Norma (*Norm Bound*)
Karena $\alpha_{ij} \ge 0$ dan $\sum_j \alpha_{ij} = 1$, berdasarkan pertidaksamaan segitiga:
$$\|\mathbf{z}_i\|_2 = \left\|\sum_{j=1}^{n_k} \alpha_{ij} \mathbf{v}_j\right\|_2 \le \sum_{j=1}^{n_k} \alpha_{ij} \|\mathbf{v}_j\|_2 \le \max_{j} \|\mathbf{v}_j\|_2$$
Hal ini menjamin bahwa panjang vektor keluaran tidak pernah melebihi vektor *Value* terpanjang, menjaga kestabilan numerik bahkan pada jaringan Transformer yang sangat dalam (puluhan hingga ratusan lapis).

### 4.3 Implementasi Matriks dan Aliran Gradien
Dalam implementasi GPU, *weighted sum* untuk seluruh sekuens dieksekusi dalam satu operasi `torch.matmul(A, V)`. Selama *backpropagation*:
- Gradien terhadap *Value*: $\frac{\partial \mathcal{L}}{\partial V} = A^\top \frac{\partial \mathcal{L}}{\partial Z}$
- Gradien terhadap *Attention Weight*: $\frac{\partial \mathcal{L}}{\partial A} = \frac{\partial \mathcal{L}}{\partial Z} V^\top$

Perhatikan bahwa gradien mengalir langsung secara linear dari $Z$ ke $V$ melalui bobot $A$ tanpa fungsi aktivasi non-linear yang dapat menyumbat gradien.

---

## 5. Formulasi Matematika dan Persamaan

### 5.1 Bentuk Matriks

$$Z = A V = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

- **Cara membaca:** "Matriks keluaran kontekstual $Z$ diperoleh dengan mengalikan matriks bobot attention $A$ terhadap matriks Value $V$."

### 5.2 Bentuk Vektor dan Elemen Individual
Untuk token *query* ke-$i$ dan komponen fitur ke-$d \in \{1, \dots, d_v\}$:

$$\mathbf{z}_i = \sum_{j=1}^{n_k} \alpha_{ij} \mathbf{v}_j, \qquad Z_{i, d} = \sum_{j=1}^{n_k} A_{i, j} V_{j, d}$$

- **Syarat Validitas:** Jumlah kolom matriks $A$ ($n_k$) wajib sama dengan jumlah baris matriks $V$ ($n_k$). Untuk mempertahankan sifat kombinasi konveks, setiap baris $A$ harus memenuhi $A_{ij} \ge 0$ dan $\sum_{j=1}^{n_k} A_{ij} = 1$.

### Tabel Simbol dan Dimensi

| Simbol | Makna / Deskripsi | Dimensi |
| :--- | :--- | :--- |
| $A$ ($\alpha_{ij}$) | [[attention-matrix\|Attention Matrix]] berisi bobot probabilitas | $n_q \times n_k$ ($\alpha_{ij} \in [0, 1]$) |
| $V$ ($\mathbf{v}_j$) | Matriks (vektor) *Value* | $n_k \times d_v$ ($\mathbb{R}^{d_v}$) |
| $Z$ ($\mathbf{z}_i$) | Matriks (vektor) keluaran hasil *weighted sum* | $n_q \times d_v$ ($\mathbb{R}^{d_v}$) |
| $n_q, n_k$ | Jumlah token *Query* dan jumlah token *Key/Value* | Skalar bilangan bulat $\ge 1$ |
| $d_v$ | Dimensi fitur setiap vektor *Value* | Skalar bilangan bulat $\ge 1$ |

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Mekanisme *Weighted Sum* untuk Satu Token *Query* ($\mathbf{z}_i$)

```mermaid
flowchart LR
    V1["v_1"] --> M1["* alpha_i1"]
    V2["v_2"] --> M2["* alpha_i2"]
    V3["v_3"] --> M3["* alpha_i3"]

    M1 --> Sum["Penjumlahan Vektor (Sum)"]
    M2 --> Sum
    M3 --> Sum
    Sum --> Zi["Output Kontekstual z_i"]
```

**Penjelasan Diagram 6.1:**
Setiap vektor *Value* ($\mathbf{v}_1, \mathbf{v}_2, \mathbf{v}_3$) diskalakan oleh koefisien skalar bobot *attention*-nya masing-masing ($\alpha_{i1}, \alpha_{i2}, \alpha_{i3}$), kemudian dijumlahkan secara *element-wise* untuk membentuk vektor keluaran tunggal $\mathbf{z}_i$.

### 6.2 Transformasi Dimensi dalam Perkalian Matriks $Z = A V$

```mermaid
flowchart TD
    A["Attention Matrix A (n_q x n_k)"] --> MatMul["Perkalian Matriks: A * V"]
    V["Value Matrix V (n_k x d_v)"] --> MatMul
    MatMul --> Z["Output Matrix Z (n_q x d_v)"]
```

**Penjelasan Diagram 6.2:**
Dimensi dalam $n_k$ (*jumlah token sumber*) tereduksi melalui penjumlahan pada perkalian matriks, menyisakan dimensi $(n_q \times d_v)$ di mana setiap dari $n_q$ token target kini memiliki vektor representasi baru berdimensi $d_v$.

---

## 7. Contoh Numerik dan Ilustrasi Praktis

Misalkan kita memiliki sekuens $n = 3$ token dengan dimensi *Value* $d_v = 3$. Diketahui [[attention-matrix|Attention Matrix]] $A \in \mathbb{R}^{3 \times 3}$ (hasil *softmax* per baris) dan matriks *Value* $V \in \mathbb{R}^{3 \times 3}$:

$$A = \begin{bmatrix} 0{,}70 & 0{,}20 & 0{,}10 \\ 0{,}15 & 0{,}60 & 0{,}25 \\ 0{,}10 & 0{,}30 & 0{,}60 \end{bmatrix}, \qquad V = \begin{bmatrix} 2{,}0 & 0{,}0 & 1{,}0 \\ 0{,}0 & 4{,}0 & 2{,}0 \\ 1{,}0 & 2{,}0 & 5{,}0 \end{bmatrix}$$

### Langkah 1: Hitung $\mathbf{z}_1$ (Baris 1 dari $A \cdot V$)
$$\mathbf{z}_1 = 0{,}70 \begin{bmatrix} 2{,}0 \\ 0{,}0 \\ 1{,}0 \end{bmatrix} + 0{,}20 \begin{bmatrix} 0{,}0 \\ 4{,}0 \\ 2{,}0 \end{bmatrix} + 0{,}10 \begin{bmatrix} 1{,}0 \\ 2{,}0 \\ 5{,}0 \end{bmatrix} = \begin{bmatrix} 1{,}40 + 0{,}00 + 0{,}10 \\ 0{,}00 + 0{,}80 + 0{,}20 \\ 0{,}70 + 0{,}40 + 0{,}50 \end{bmatrix} = \begin{bmatrix} 1{,}50 \\ 1{,}00 \\ 1{,}60 \end{bmatrix}$$

### Langkah 2: Hitung $\mathbf{z}_2$ (Baris 2 dari $A \cdot V$)
$$\mathbf{z}_2 = 0{,}15 \begin{bmatrix} 2{,}0 \\ 0{,}0 \\ 1{,}0 \end{bmatrix} + 0{,}60 \begin{bmatrix} 0{,}0 \\ 4{,}0 \\ 2{,}0 \end{bmatrix} + 0{,}25 \begin{bmatrix} 1{,}0 \\ 2{,}0 \\ 5{,}0 \end{bmatrix} = \begin{bmatrix} 0{,}30 + 0{,}00 + 0{,}25 \\ 0{,}00 + 2{,}40 + 0{,}50 \\ 0{,}15 + 1{,}20 + 1{,}25 \end{bmatrix} = \begin{bmatrix} 0{,}55 \\ 2{,}90 \\ 2{,}60 \end{bmatrix}$$

### Langkah 3: Hitung $\mathbf{z}_3$ (Baris 3 dari $A \cdot V$)
$$\mathbf{z}_3 = 0{,}10 \begin{bmatrix} 2{,}0 \\ 0{,}0 \\ 1{,}0 \end{bmatrix} + 0{,}30 \begin{bmatrix} 0{,}0 \\ 4{,}0 \\ 2{,}0 \end{bmatrix} + 0{,}60 \begin{bmatrix} 1{,}0 \\ 2{,}0 \\ 5{,}0 \end{bmatrix} = \begin{bmatrix} 0{,}20 + 0{,}00 + 0{,}60 \\ 0{,}00 + 1{,}20 + 1{,}20 \\ 0{,}10 + 0{,}60 + 3{,}00 \end{bmatrix} = \begin{bmatrix} 0{,}80 \\ 2{,}40 \\ 3{,}70 \end{bmatrix}$$

### Matriks Keluaran Akhir ($Z = A V$)

$$Z = \begin{bmatrix} 1{,}50 & 1{,}00 & 1{,}60 \\ 0{,}55 & 2{,}90 & 2{,}60 \\ 0{,}80 & 2{,}40 & 3{,}70 \end{bmatrix}$$

**Interpretasi Hasil:**
Setiap baris pada $Z$ mencerminkan campuran fitur yang sesuai dengan bobot perhatiannya. Misalnya, pada token 2 ($\mathbf{z}_2$), komponen kedua bernilai paling besar ($2{,}90$) karena token 2 menaruh bobot $60\%$ pada $\mathbf{v}_2$ (yang memiliki nilai $4{,}0$ di dimensi kedua) dan $25\%$ pada $\mathbf{v}_3$.

---

## 8. Ringkasan dan Poin-Poin Penting

1. **Tahap Agregasi Akhir:** *Weighted Sum* ($Z = A V$) menerjemahkan bobot probabilitas abstrak $A$ menjadi representasi vektor kontekstual nyata dari informasi $V$.
2. **Kombinasi Konveks:** Karena bobot berasal dari *softmax* ($\alpha_{ij} \ge 0, \sum_j \alpha_{ij} = 1$), output dijamin berada di dalam *convex hull* vektor $V$ dan stabil secara numerik.
3. **Terdiferensiasi Penuh:** Berbeda dari pemilihan `argmax` diskrit, *weighted sum* membiarkan gradien mengalir lancar ke $V$ maupun $A$ saat pelatihan.
4. **Dimensi Keluaran:** Dimensi akhir $Z$ ditentukan oleh dimensi *Value* ($d_v$), bukan dimensi *Query/Key* ($d_k$).

---

## 9. Kartu Referensi Cepat (*Cheatsheet*)

- **Rumus Matriks:** $Z = A V$
- **Rumus Vektor:** $\mathbf{z}_i = \sum_{j=1}^{n_k} \alpha_{ij} \mathbf{v}_j$
- **Dimensi:** $A \in \mathbb{R}^{n_q \times n_k}$, $V \in \mathbb{R}^{n_k \times d_v} \implies Z \in \mathbb{R}^{n_q \times d_v}$
- **Sifat Matematis:** Kombinasi konveks ($\|\mathbf{z}_i\|_2 \le \max_j \|\mathbf{v}_j\|_2$)
- **Kompleksitas Waktu:** $O(n_q n_k d_v)$

---

## 10. Evaluasi Pemahaman (*Knowledge Assessment*)

1. **(Konseptual)** Mengapa *weighted sum* menggunakan bobot probabilitas hasil *softmax* jauh lebih unggul daripada *mean pooling* (rata-rata seragam) maupun *hard selection* (`argmax`) dalam mengagregasi vektor *Value*?
2. **(Matematis - Kombinasi Konveks)** Buktikan secara singkat mengapa panjang (*norm* L2) vektor keluaran $\mathbf{z}_i$ pada *weighted sum* tidak akan pernah lebih besar daripada panjang vektor *Value* terpanjang $\max_j \|\mathbf{v}_j\|_2$!
3. **(Analitis - Dimensi)** Sebuah lapisan *Multi-Head Attention* memproses *Cross-Attention* dengan $n_q = 12$ token *decoder*, $n_k = 40$ token *encoder*, $d_k = 64$, dan $d_v = 96$. Tentukan dimensi matriks $A$, $V$, dan hasil *weighted sum* $Z$ untuk satu *head*!
4. **(Numerik)** Diketahui bobot *attention* untuk satu token $\boldsymbol{\alpha} = [0{,}2; \; 0{,}5; \; 0{,}3]$ dan matriks *Value* $V = \begin{bmatrix} 5 & 0 \\ 2 & 4 \\ 0 & 10 \end{bmatrix}$. Hitunglah vektor keluaran $\mathbf{z}$!
5. **(Analitis - *Masking*)** Jika pada satu baris matriks $A$, token ke-3 telah diblokir oleh *Causal Mask* sehingga $\alpha_{i3} = 0$, bagaimana pengaruh vektor $\mathbf{v}_3$ terhadap keluaran $\mathbf{z}_i$ dan terhadap gradien $\frac{\partial \mathbf{z}_i}{\partial \mathbf{v}_3}$?

---

## 11. Kunci Jawaban dan Penjelasan

1. **Jawaban Soal 1:**
   *Mean pooling* memberi bobot yang sama rata ($\frac{1}{n}$) ke semua token sehingga sinyal penting tercampur *noise*, sedangkan `argmax` tidak terdiferensiasi (*non-differentiable*) sehingga menghalangi *backpropagation*. *Weighted sum* berbasis *softmax* mampu **menyeleksi dan memadukan konteks secara dinamis** (memberi bobot besar pada token relevan) sekaligus **terdiferensiasi secara halus**.

2. **Jawaban Soal 2:**
   Berdasarkan sifat *norm* dan pertidaksamaan segitiga, serta fakta bahwa $\alpha_{ij} \ge 0$ dan $\sum_{j=1}^{n_k} \alpha_{ij} = 1$:
   $$\|\mathbf{z}_i\|_2 = \left\|\sum_{j=1}^{n_k} \alpha_{ij} \mathbf{v}_j\right\|_2 \le \sum_{j=1}^{n_k} \alpha_{ij} \|\mathbf{v}_j\|_2 \le \sum_{j=1}^{n_k} \alpha_{ij} \left(\max_m \|\mathbf{v}_m\|_2\right) = \left(\max_m \|\mathbf{v}_m\|_2\right) \underbrace{\sum_{j=1}^{n_k} \alpha_{ij}}_{=1} = \max_m \|\mathbf{v}_m\|_2$$

3. **Jawaban Soal 3:**
   - Dimensi *Attention Matrix* $A$: $n_q \times n_k = 12 \times 40$.
   - Dimensi *Value Matrix* $V$: $n_k \times d_v = 40 \times 96$.
   - Dimensi hasil *Weighted Sum* $Z = A V$: $n_q \times d_v = 12 \times 96$. *(Perhatikan bahwa $d_k = 64$ tidak memengaruhi dimensi $Z$).*

4. **Jawaban Soal 4:**
   $$\mathbf{z} = 0{,}2 \begin{bmatrix} 5 & 0 \end{bmatrix} + 0{,}5 \begin{bmatrix} 2 & 4 \end{bmatrix} + 0{,}3 \begin{bmatrix} 0 & 10 \end{bmatrix} = \begin{bmatrix} 1{,}0 + 1{,}0 + 0{,}0 & 0{,}0 + 2{,}0 + 3{,}0 \end{bmatrix} = \begin{bmatrix} 2{,}0 & 5{,}0 \end{bmatrix}$$

5. **Jawaban Soal 5:**
   Karena $\alpha_{i3} = 0$, suku $\alpha_{i3} \mathbf{v}_3 = \mathbf{0}$, sehingga **$\mathbf{v}_3$ tidak memberikan kontribusi apa pun** terhadap $\mathbf{z}_i$. Demikian pula saat *backpropagation*, turunan parsial $\frac{\partial \mathbf{z}_i}{\partial \mathbf{v}_3} = \alpha_{i3} I = \mathbf{0}$, sehingga informasi gradien dari token $i$ tidak mengalir ke $\mathbf{v}_3$ (kausalitas terjaga baik pada *forward pass* maupun *backward pass*).

---

## 12. Referensi

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS, 30. Sumber lokal: `raw/papers/arXiv-1706.03762v7/ms.tex`.
2. Bahdanau, D., Cho, K., & Bengio, Y. (2014). *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR 2015.
3. Boyd, S., & Vandenberghe, L. (2004). *Convex Optimization* (Bab 2: *Convex Sets & Convex Combinations*). Cambridge University Press.
