---
id: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:query-key-dan-value
title: "Query, Key, dan Value"
type: concept
status: active
confidence: 0.92
tags:
  - transformer
  - large-language-model
  - attention-mechanism
  - query-key-value
  - linear-projection
created_at: "2026-12-13T00:00:00Z"
updated_at: "2026-12-20T19:36:58Z"
sources:
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
  - path: raw/papers/arXiv-1706.03762v7/model_architecture.tex
    title: Transformer Model Architecture (Scaled Dot-Product Attention)
    credibility: high
relations:
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:pengertian-attention
    type: part_of
    note: Query, Key, dan Value merupakan komponen representasi inti di dalam mekanisme attention
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:scaled-dot-product-attention
    type: relates_to
    note: Matriks Q, K, dan V menjadi masukan langsung bagi operasi Scaled Dot-Product Attention
  - target: okf:concept:arsitektur-transformer
    type: part_of
    note: Proyeksi Q, K, dan V digunakan pada seluruh lapisan self-attention dan cross-attention di Transformer
  - target: okf:concept:mekanisme-self-attention
    type: relates_to
    note: Pada self-attention, Q, K, dan V diproyeksikan dari matriks input yang sama
generated:
  by: gemini:hydrogen
  at: "2026-12-20T00:00:00+07:00"
---

# Query, Key, dan Value

> [!ABSTRACT] Ringkasan Singkat
> **Query ($Q$)**, **Key ($K$)**, dan **Value ($V$)** adalah tiga representasi vektor (atau matriks) hasil proyeksi linear yang menjadi fondasi operasional **Attention Mechanism** pada [[arsitektur-transformer|Arsitektur Transformer]] dan *Large Language Models* (LLM). Ketiganya memisahkan peran token dalam mekanisme pertukaran informasi kontekstual: **Query** merepresentasikan informasi apa yang sedang dicari, **Key** merepresentasikan indeks atau fitur pengenal yang ditawarkan untuk dicocokkan, dan **Value** merepresentasikan isi informasi aktual yang akan diteruskan apabila terjadi kecocokan.

---

## 1. Prasyarat Pengetahuan dan Dasar-Dasar

Untuk memahami konsep **Query, Key, dan Value** secara mendalam, pembaca perlu menguasai beberapa konsep dasar berikut:

1. **Aljabar Linear Dasar (*Basic Linear Algebra*)**
   - **Vektor dan Matriks:** Representasi data numerik dalam bentuk larik satu dimensi (vektor $\mathbf{x} \in \mathbb{R}^d$) dan dua dimensi (matriks $X \in \mathbb{R}^{n \times d}$).
   - **Perkalian Matriks (*Matrix Multiplication*):** Operasi $A B$ yang hanya terdefinisi jika jumlah kolom $A$ sama dengan jumlah baris $B$. Dalam *deep learning*, perkalian matriks digunakan untuk memproyeksikan vektor dari satu ruang dimensi ke ruang dimensi lain (*linear transformation*).
   - **Dot Product (*Inner Product*):** Operasi $\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{d} a_i b_i = \mathbf{a}^\top \mathbf{b}$ yang mengukur tingkat keselarasan arah (*alignment*) antara dua vektor. Semakin searah dua vektor, semakin besar nilai *dot product*-nya.

2. **Representasi Teks sebagai Vektor (*Token Embeddings* & *Positional Encoding*)**
   - Sebelum memasuki lapisan *attention*, setiap token dalam kalimat diubah menjadi vektor berdimensi tetap $d_{\text{model}}$ (*embedding*) dan ditambahkan informasi urutan posisi (*positional encoding*).
   - Gabungan seluruh token dalam sekuens sepanjang $n$ membentuk matriks input $X \in \mathbb{R}^{n \times d_{\text{model}}}$.

3. **Pemrosesan Sekuensial dan Konsep Dasar *Attention***
   - Dalam pemodelan bahasa (*language modeling*), makna sebuah kata sangat bergantung pada konteksnya (misalnya kata *"bank"* dalam *"bank sungai"* vs *"bank sentral"*).
   - [[pengertian-attention|Mekanisme Attention]] memungkinkan setiap token menimbang seberapa relevan token-token lain dalam sekuens untuk membentuk representasi kontekstual baru.

---

## 2. Pernyataan Masalah dan Motivasi

### Masalah Utama yang Diselesaikan
Dalam pemrosesan bahasa alami (*Natural Language Processing*) dan pemodelan sekuens, model perlu **menggabungkan informasi dari berbagai posisi token secara dinamis**. Tantangannya adalah: bagaimana sebuah token di posisi ke-$i$ dapat secara selektif mengambil informasi yang paling relevan dari token ke-$j$ (di mana pun posisinya), dengan mempertimbangkan bahwa **peran "mencari informasi" berbeda dengan peran "menawarkan informasi"**?

### Keterbatasan Pendekatan Konvensional
Sebelum paradigma $Q, K, V$ pada Transformer (Vaswani et al., 2017):
- **RNN dan LSTM (*Recurrent Neural Networks*):** Memproses token secara berurutan dari kiri ke kanan ($t_1, t_2, \dots, t_n$). Hal ini menimbulkan *sequential bottleneck* (tidak dapat diparalelkan antar-token) serta pelemahan sinyal gradien (*vanishing gradient*) ketika jarak antar-token yang saling bergantung sangat jauh.
- **Encoder-Decoder Klasik Berbasis Vektor Konteks Tunggal (Sutskever et al., 2014):** Memadatkan seluruh kalimat sumber ke dalam satu vektor berdimensi tetap (*fixed-length context vector*), yang menyebabkan hilangnya detail informasi pada kalimat panjang.
- **Mekanisme *Attention* Awal tanpa Pemisahan $Q, K, V$ Penuh (Bahdanau et al., 2014; Luong et al., 2015):** Menggunakan *hidden state* decoder sebagai kueri dan *hidden state* encoder secara langsung sebagai kunci sekaligus nilai (*key = value*). Pendekatan ini memaksa satu vektor *hidden state* yang sama untuk menjalankan dua fungsi sekaligus: pencocokan (*matching*) dan penyimpanan konten (*content representation*).
- **Penggunaan Vektor Input $X$ Secara Langsung ($X X^\top$):** Jika vektor input $X$ dikalikan langsung dengan dirinya sendiri tanpa proyeksi $W^Q$ dan $W^K$, maka matriks skor yang dihasilkan selalu simetris ($\mathbf{x}_i \cdot \mathbf{x}_j = \mathbf{x}_j \cdot \mathbf{x}_i$). Padahal, hubungan bahasa bersifat **asimetris** (misalnya kata kerja *"memakan"* perlu mencari objek *"apel"*, tetapi keterkaitan *"apel"* terhadap *"memakan"* belum tentu memiliki bobot atau makna fungsional yang identik).

### Mengapa Pemisahan $Q, K, V$ Diperlukan dan Signifikansinya
Memproyeksikan input menjadi tiga ruang vektor terpisah—**Query**, **Key**, dan **Value**—memberikan kebebasan matematis kepada model untuk:
1. Mempelajari hubungan relasional yang **asimetris** dan fleksibel antar-token.
2. Memisahkan fitur yang digunakan untuk **pencocokan relevansi** ($Q$ dan $K$) dari fitur yang digunakan untuk **agregasi makna** ($V$).
3. Membangun fondasi arsitektur modern seperti GPT, LLaMA, BERT, T5, hingga model multimodal (Vision-Language Models) di mana $Q$ berasal dari teks sementara $K$ dan $V$ berasal dari gambar.

---

## 3. Definisi dan Konsep Inti

Secara formal dalam kerangka *Scaled Dot-Product Attention*:

1. **Query ($Q$):**
   Representasi vektor yang menyatakan **"apa yang sedang dicari"** oleh suatu token (atau elemen target) dari token-token lain di dalam konteks. Setiap baris pada matriks $Q \in \mathbb{R}^{n_q \times d_k}$ berkorespondensi dengan satu elemen pencari informasi.

2. **Key ($K$):**
   Representasi vektor yang menyatakan **"identitas, label, atau fitur pengenal yang ditawarkan"** oleh setiap token sumber agar dapat dicocokkan dengan *Query*. Setiap baris pada matriks $K \in \mathbb{R}^{n_k \times d_k}$ berpasangan satu-ke-satu dengan baris pada matriks $V$.

3. **Value ($V$):**
   Representasi vektor yang menyimpan **"isi informasi aktual"** dari setiap token sumber yang akan diagregasi menggunakan pembobotan hasil pencocokan antara *Query* dan *Key*. Matriks $V$ memiliki dimensi $\mathbb{R}^{n_k \times d_v}$.

### Analogi *Soft Dictionary Lookup* (Basis Data / Sistem Temu Kembali Informasi)
Konsep $Q, K, V$ berasal dari analogi pencarian pada kamus (*dictionary*) atau basis data:
- Pada **kamus pemrograman biasa (*hard lookup*)**, jika kita memiliki `kueri = "apel"`, sistem mencari `key` yang persis sama dengan `"apel"`, lalu mengembalikan `value` tunggalnya secara deterministik (bobot $1$ untuk yang cocok, $0$ untuk yang lain).
- Pada **Attention Mechanism (*soft lookup*)**, setiap *Query* dicocokkan dengan **seluruh *Key*** secara bersamaan melalui *dot product*. Hasilnya bukan kecocokan biner ($0$ atau $1$), melainkan distribusi probabilitas (*attention weights*) yang kontinu antara $0$ dan $1$. Output akhirnya adalah **kombinasi linear berbobot** dari seluruh *Value*.

### Perbandingan Konseptual: *Self-Attention* vs *Cross-Attention*

| Aspek | *Self-Attention* | *Cross-Attention* |
| :--- | :--- | :--- |
| **Sumber $Q$** | Sekuens $X$ itu sendiri ($Q = X W^Q$) | Sekuens target / *decoder* ($Q = X_{\text{dec}} W^Q$) |
| **Sumber $K$ dan $V$** | Sekuens $X$ yang sama ($K = X W^K, V = X W^V$) | Sekuens sumber / *encoder* ($K = X_{\text{enc}} W^K, V = X_{\text{enc}} W^V$) |
| **Tujuan Utama** | Menangkap relasi kontekstual internal dalam satu sekuens | Menghubungkan dua modalitas atau dua sekuens berbeda (mis. terjemahan atau teks-ke-gambar) |
| **Jumlah Token** | $n_q = n_k = n$ | $n_q$ dan $n_k$ dapat berbeda ($n_q \neq n_k$) |

### Klarifikasi Miskonsepsi Umum
- **Miskonsepsi 1:** *"$Q$, $K$, dan $V$ adalah tiga salinan yang identik dari vektor input $X$."*  
  **Fakta:** Meskipun pada [[mekanisme-self-attention|Self-Attention]] ketiganya berasal dari input $X$ yang sama, masing-masing dikalikan dengan **matriks bobot parameter terlatih yang berbeda** ($W^Q, W^K, W^V$). Karena itu, vektor $q_i, k_i, v_i$ menempati subruang fitur yang berbeda.
- **Miskonsepsi 2:** *"Dimensi $d_k$ dan $d_v$ harus selalu sama."*  
  **Fakta:** Dimensi *Query* dan *Key* ($d_k$) **wajib sama** agar operasi *dot product* ($Q K^\top$) valid secara matematis. Namun, dimensi *Value* ($d_v$) **boleh berbeda** dari $d_k$ (meskipun dalam implementasi Transformer standar sering diatur sama, misalnya $d_k = d_v = d_{\text{model}} / h$, demi keseragaman arsitektur).
- **Miskonsepsi 3:** *"Nilai dot product $q_i \cdot k_j$ yang tinggi berarti kata $i$ dan kata $j$ bersinonim."*  
  **Fakta:** Proyeksi $W^Q$ dan $W^K$ dilatih untuk memaksimalkan fungsi tujuan tugas (*task objective*). Maka, $q_i \cdot k_j$ yang tinggi berarti **token $j$ mengandung informasi yang dibutuhkan oleh token $i$**—misalnya kata ganti *"ia"* mencari kata benda *"Rina"* sebagai antesedennya, bukan karena keduanya bersinonim.

---

## 4. Penjelasan Teknis Mendalam

### 4.1 Tahap 1: Proyeksi Linear (*Linear Projection*)
Misalkan terdapat sekuens sepanjang $n$ token dengan representasi matriks $X \in \mathbb{R}^{n \times d_{\text{model}}}$. Untuk menghasilkan $Q$, $K$, dan $V$, model menggunakan tiga matriks bobot yang dipelajari selama pelatihan (*learnable weight matrices*):
- $W^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}$
- $W^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$
- $W^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$

Setiap token $x_i$ (baris ke-$i$ dari $X$) diproyeksikan ke tiga peran berbeda secara paralel melalui perkalian matriks. Dalam implementasi efisien (seperti PyTorch), proyeksi $W^Q, W^K, W^V$ sering digabungkan menjadi satu lapisan linear besar $W^{QKV} \in \mathbb{R}^{d_{\text{model}} \times (2d_k + d_v)}$ agar komputasi GPU berjalan dalam satu operasi *matrix multiplication* (GEMM).

### 4.2 Tahap 2: Pencocokan *Query-Key* dan *Scaling*
Setelah $Q$ dan $K$ terbentuk:
1. Dihitung [[attention-score|Attention Score]] mentah melalui [[dot-product-attention|Dot-Product Attention]]: $S_{\text{raw}} = Q K^\top \in \mathbb{R}^{n_q \times n_k}$. Setiap elemen $(i, j)$ mengukur kecocokan antara *Query* token ke-$i$ dan *Key* token ke-$j$.
2. Skor mentah dibagi dengan $\sqrt{d_k}$ menjadi [[scaled-dot-product-attention|Scaled Dot-Product Attention]]. Tanpa faktor skala ini, untuk nilai $d_k$ yang besar, variansi *dot product* membesar secara proporsional terhadap $d_k$, sehingga mendorong fungsi *softmax* masuk ke daerah gradien yang sangat kecil (*vanishing gradient*).
3. Pada *decoder* autoregresif (seperti GPT), diterapkan [[masking-mechanism|Masking Mechanism]] sebelum *softmax* dengan mengisi nilai $-\infty$ pada posisi token masa depan ($j > i$) agar token saat ini tidak "mengintip" token berikutnya.

### 4.3 Tahap 3: Normalisasi dan Agregasi *Value*
1. Fungsi [[softmax-function|Softmax]] diterapkan per baris pada matriks skor yang telah diskalakan untuk menghasilkan [[attention-weight|Attention Weight]] $A \in \mathbb{R}^{n_q \times n_k}$. Setiap baris pada matriks ini (yang disebut [[attention-matrix|Attention Matrix]]) bernilai non-negatif dan berjumlah tepat $1$.
2. Matriks bobot $A$ dikalikan dengan matriks $V$ untuk melakukan [[weighted-sum|Weighted Sum]]: $Z = A V \in \mathbb{R}^{n_q \times d_v}$. Dengan demikian, representasi keluaran token ke-$i$ merupakan campuran informasi dari seluruh token yang relevan.

### 4.4 Peran $Q, K, V$ dalam *Multi-Head Attention* dan *KV Cache*
- **Multi-Head Attention:** Daripada melakukan satu proyeksi berdimensi besar, Transformer membagi proyeksi menjadi $h$ kepala (*heads*) paralel, masing-masing dengan matriks $(W_r^Q, W_r^K, W_r^V)$ untuk $r = 1, \dots, h$ dan dimensi lebih kecil ($d_k = d_v = d_{\text{model}} / h$). Hal ini memungkinkan satu *head* fokus pada relasi sintaksis (subjek-predikat), sementara *head* lain fokus pada koreferensi atau jarak posisi.
- **KV Cache pada Inferensi LLM:** Saat menghasilkan teks secara autoregresif (token demi token), nilai $K$ dan $V$ dari token-token sebelumnya **tidak berubah** karena hanya bergantung pada $X_{\text{sebelumnya}}$ dan bobot $W^K, W^V$. Oleh karena itu, LLM modern menyimpan $K$ dan $V$ yang sudah dihitung ke dalam memori GPU (**KV Cache**), sehingga pada langkah ke-$t$ model cukup menghitung $q_t, k_t, v_t$ untuk token baru saja, lalu mencocokkan $q_t$ dengan seluruh $K$ di *cache*.

### 4.5 Kelebihan, Keterbatasan, dan Asumsi
- **Kelebihan:** Komputasi sangat paralel saat pelatihan; jalur gradien antar-token berjarak konstan $O(1)$; representasi asimetris yang ekspresif.
- **Keterbatasan:** Pembentukan matriks $Q K^\top$ memerlukan [[computational-complexity|kompleksitas waktu dan memori]] sebesar $O(n^2 \cdot d_k)$ terhadap panjang sekuens $n$, yang menjadi hambatan utama pada konteks sangat panjang (*long-context LLM*). Selain itu, *KV Cache* mengonsumsi memori GPU yang besar saat inferensi.

---

## 5. Formulasi Matematika dan Persamaan

### 5.1 Persamaan Proyeksi Linear
Untuk matriks masukan $X \in \mathbb{R}^{n \times d_{\text{model}}}$ (pada *self-attention*):

$$Q = X W^Q, \quad K = X W^K, \quad V = X W^V$$

- **Cara membaca:** "Matriks Query $Q$ diperoleh dari perkalian matriks input $X$ dengan matriks bobot proyeksi $W^Q$; demikian pula matriks Key $K$ dan Value $V$ diperoleh melalui perkalian $X$ masing-masing dengan $W^K$ dan $W^V$."
- **Intuisi:** Setiap matriks bobot memutar, meregangkan, dan memproyeksikan vektor *embedding* ke subruang khusus yang optimal untuk fungsi masing-masing.
- **Asumsi:** Input $X$ berupa vektor kontinu yang telah memuat informasi semantik token dan posisi.

### 5.2 Persamaan *Scaled Dot-Product Attention* (Bentuk Matriks)

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

- **Cara membaca:** "Output attention dari Query $Q$, Key $K$, dan Value $V$ adalah hasil perkalian antara matriks probabilitas softmax dari hasil kali $Q$ dengan transpose $K$ yang diskalakan oleh akar kuadrat dimensi $d_k$, terhadap matriks Value $V$."
- **Intuisi & Alasan Faktor Skala $\frac{1}{\sqrt{d_k}}$:** Jika komponen vektor $\mathbf{q}$ dan $\mathbf{k}$ diasumsikan sebagai variabel acak independen dengan rata-rata $0$ dan variansi $1$, maka *dot product* $\mathbf{q} \cdot \mathbf{k} = \sum_{m=1}^{d_k} q_m k_m$ memiliki rata-rata $0$ dan variansi $d_k$. Membaginya dengan $\sqrt{d_k}$ menormalkan kembali variansi menjadi $1$, menjaga stabilitas gradien pada fungsi *softmax*.

### 5.3 Persamaan Tingkat Token (Bentuk Vektor)
Untuk satu vektor *query* $\mathbf{q}_i \in \mathbb{R}^{d_k}$ terhadap himpunan *key* $\{\mathbf{k}_j\}_{j=1}^n$ dan *value* $\{\mathbf{v}_j\}_{j=1}^n$:

$$e_{ij} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_k}}, \qquad \alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{m=1}^{n} \exp(e_{im})}, \qquad \mathbf{z}_i = \sum_{j=1}^{n} \alpha_{ij} \mathbf{v}_j$$

### Tabel Simbol dan Dimensi

| Simbol | Makna / Deskripsi | Dimensi |
| :--- | :--- | :--- |
| $X$ | Matriks representasi input (token embedding + posisi) | $n \times d_{\text{model}}$ |
| $n$ ($n_q, n_k$) | Panjang sekuens (jumlah token) | Skalar bilangan bulat $\ge 1$ |
| $d_{\text{model}}$ | Dimensi representasi model (*hidden size*) | Skalar bilangan bulat |
| $d_k$ | Dimensi vektor *Query* dan *Key* | Skalar bilangan bulat |
| $d_v$ | Dimensi vektor *Value* | Skalar bilangan bulat |
| $W^Q, W^K$ | Matriks bobot terlatih untuk proyeksi *Query* dan *Key* | $d_{\text{model}} \times d_k$ |
| $W^V$ | Matriks bobot terlatih untuk proyeksi *Value* | $d_{\text{model}} \times d_v$ |
| $Q, K$ | Matriks *Query* dan *Key* | $n_q \times d_k$ dan $n_k \times d_k$ |
| $V$ | Matriks *Value* | $n_k \times d_v$ |
| $e_{ij}$ | Skor *attention* terskala antara *query* $i$ dan *key* $j$ | Skalar $\in \mathbb{R}$ |
| $\alpha_{ij}$ | Bobot *attention* ternormalisasi (*softmax*) | Skalar $\in (0, 1)$, $\sum_j \alpha_{ij} = 1$ |
| $\mathbf{z}_i$ ($Z$) | Vektor (matriks) keluaran kontekstual hasil agregasi | $d_v$ ($n_q \times d_v$) |

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Alur Proyeksi $Q, K, V$ hingga Keluaran *Attention*

```mermaid
flowchart TD
    X["Matriks Input X (n x d_model)"] --> WQ["Proyeksi W^Q"]
    X --> WK["Proyeksi W^K"]
    X --> WV["Proyeksi W^V"]

    WQ --> Q["Matriks Query Q (n x d_k)"]
    WK --> K["Matriks Key K (n x d_k)"]
    WV --> V["Matriks Value V (n x d_v)"]

    Q --> MatMul1["Perkalian Matriks Q * K^T"]
    K --> MatMul1
    MatMul1 --> Scale["Scaling (dibagi sqrt(d_k))"]
    Scale --> Mask["Opsional: Causal Masking"]
    Mask --> Softmax["Softmax per baris -> Bobot A (n x n)"]
    Softmax --> MatMul2["Weighted Sum: A * V"]
    V --> MatMul2
    MatMul2 --> Z["Output Kontekstual Z (n x d_v)"]
```

**Penjelasan Diagram 6.1:**
Input $X$ bercabang menjadi tiga jalur proyeksi linear independen ($W^Q, W^K, W^V$) untuk membentuk $Q$, $K$, dan $V$. Jalur $Q$ dan $K$ bertemu pada operasi perkalian matriks (*dot product*) untuk mengukur keselarasan, lalu diskalakan dengan $\sqrt{d_k}$, diberi *mask* jika bersifat kausal, dan dinormalisasi oleh *softmax* menjadi matriks bobot probabilitas $A$. Akhirnya, bobot $A$ mengalikan $V$ sehingga setiap token menerima ringkasan informasi kontekstual $Z$.

### 6.2 Analogi *Soft Dictionary Lookup* dan Perbedaan Sumber Input

```mermaid
flowchart LR
    subgraph SelfAttn["Self-Attention (Sumber Tunggal)"]
        direction TB
        XS["Input Sekuens X"] --> QS["Query Q"]
        XS --> KS["Key K"]
        XS --> VS["Value V"]
    end

    subgraph CrossAttn["Cross-Attention (Dua Sumber)"]
        direction TB
        XD["Input Decoder X_dec"] --> QC["Query Q"]
        XE["Output Encoder X_enc"] --> KC["Key K"]
        XE --> VC["Value V"]
    end
```

**Penjelasan Diagram 6.2:**
Pada *Self-Attention*, seluruh komponen $Q, K, V$ berasal dari sekuens $X$ yang sama sehingga token-token di dalam satu kalimat saling bertukar konteks. Sebaliknya, pada *Cross-Attention*, *Query* berasal dari sekuens target (*decoder*) untuk menanyakan informasi yang dibutuhkan, sedangkan *Key* dan *Value* berasal dari sekuens sumber (*encoder*) sebagai basis pengetahuan yang dikonsultasikan.

---

## 7. Contoh Numerik dan Ilustrasi Praktis

Misalkan kita memiliki sekuens singkat berisi **$n = 2$ token** dengan dimensi model $d_{\text{model}} = 3$, serta dimensi proyeksi $d_k = 2$ dan $d_v = 2$.

Diketahui matriks input $X \in \mathbb{R}^{2 \times 3}$ dan matriks bobot proyeksi terlatih $W^Q, W^K, W^V \in \mathbb{R}^{3 \times 2}$:

$$X = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \end{bmatrix}, \quad W^Q = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 0 \end{bmatrix}, \quad W^K = \begin{bmatrix} 1 & 1 \\ 0 & 1 \\ 0 & 0 \end{bmatrix}, \quad W^V = \begin{bmatrix} 1 & 0 \\ 2 & 1 \\ 0 & 3 \end{bmatrix}$$

### Langkah 1: Menghitung Proyeksi Linear $Q, K, V$
- **Query ($Q = X W^Q$):**
  - Token 1: $[1(1)+0(0)+1(1), \; 1(0)+0(1)+1(0)] = [2, 0]$
  - Token 2: $[0(1)+1(0)+1(1), \; 0(0)+1(1)+1(0)] = [1, 1]$
  $$Q = \begin{bmatrix} 2 & 0 \\ 1 & 1 \end{bmatrix}$$

- **Key ($K = X W^K$):**
  - Token 1: $[1(1)+0(0)+1(0), \; 1(1)+0(1)+1(0)] = [1, 1]$
  - Token 2: $[0(1)+1(0)+1(0), \; 0(1)+1(1)+1(0)] = [0, 1]$
  $$K = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$$

- **Value ($V = X W^V$):**
  - Token 1: $[1(1)+0(2)+1(0), \; 1(0)+0(1)+1(3)] = [1, 3]$
  - Token 2: $[0(1)+1(2)+1(0), \; 0(0)+1(1)+1(3)] = [2, 4]$
  $$V = \begin{bmatrix} 1 & 3 \\ 2 & 4 \end{bmatrix}$$

### Langkah 2: Menghitung *Attention Score* ($Q K^\top$) dan *Scaling*
Transpose dari $K$ adalah $K^\top = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}$. Maka:

$$Q K^\top = \begin{bmatrix} 2 & 0 \\ 1 & 1 \end{bmatrix} \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 2(1)+0(1) & 2(0)+0(1) \\ 1(1)+1(1) & 1(0)+1(1) \end{bmatrix} = \begin{bmatrix} 2 & 0 \\ 2 & 1 \end{bmatrix}$$

Karena $d_k = 2$, faktor skalanya adalah $\sqrt{2} \approx 1{,}4142$. Matriks skor terskala $S = \frac{Q K^\top}{\sqrt{2}}$ menjadi:

$$S = \begin{bmatrix} 2 / 1{,}4142 & 0 / 1{,}4142 \\ 2 / 1{,}4142 & 1 / 1{,}4142 \end{bmatrix} \approx \begin{bmatrix} 1{,}4142 & 0{,}0000 \\ 1{,}4142 & 0{,}7071 \end{bmatrix}$$

### Langkah 3: Menghitung *Attention Weights* ($A = \text{softmax}(S)$)
Hitung fungsi eksponensial $\exp(S_{ij})$ per baris:
- **Baris 1 (Token 1):**
  - $\exp(1{,}4142) \approx 4{,}1133$, $\exp(0{,}0000) = 1{,}0000$, jumlah $= 5{,}1133$.
  - $\alpha_{11} = \frac{4{,}1133}{5{,}1133} \approx 0{,}8044$, $\alpha_{12} = \frac{1{,}0000}{5{,}1133} \approx 0{,}1956$.
- **Baris 2 (Token 2):**
  - $\exp(1{,}4142) \approx 4{,}1133$, $\exp(0{,}7071) \approx 2{,}0281$, jumlah $= 6{,}1414$.
  - $\alpha_{21} = \frac{4{,}1133}{6{,}1414} \approx 0{,}6698$, $\alpha_{22} = \frac{2{,}0281}{6{,}1414} \approx 0{,}3302$.

$$A \approx \begin{bmatrix} 0{,}8044 & 0{,}1956 \\ 0{,}6698 & 0{,}3302 \end{bmatrix}$$

### Langkah 4: Menghitung Output Akhir ($Z = A V$)
Kalikan matriks bobot $A$ dengan matriks $V$:
- **Token 1 ($\mathbf{z}_1$):**
  $$0{,}8044 \begin{bmatrix} 1 & 3 \end{bmatrix} + 0{,}1956 \begin{bmatrix} 2 & 4 \end{bmatrix} = \begin{bmatrix} 0{,}8044 + 0{,}3912 & 2{,}4132 + 0{,}7824 \end{bmatrix} = \begin{bmatrix} 1{,}1956 & 3{,}1956 \end{bmatrix}$$
- **Token 2 ($\mathbf{z}_2$):**
  $$0{,}6698 \begin{bmatrix} 1 & 3 \end{bmatrix} + 0{,}3302 \begin{bmatrix} 2 & 4 \end{bmatrix} = \begin{bmatrix} 0{,}6698 + 0{,}6604 & 2{,}0094 + 1{,}3208 \end{bmatrix} = \begin{bmatrix} 1{,}3302 & 3{,}3302 \end{bmatrix}$$

$$Z \approx \begin{bmatrix} 1{,}1956 & 3{,}1956 \\ 1{,}3302 & 3{,}3302 \end{bmatrix}$$

**Interpretasi Hasil:**
Token 1 memberikan bobot perhatian sebesar $80{,}44\%$ kepada dirinya sendiri dan $19{,}56\%$ kepada Token 2, sehingga representasi barunya $\mathbf{z}_1 = [1{,}1956; 3{,}1956]$ lebih dekat ke vektor *Value* Token 1 ($[1, 3]$). Sebaliknya, Token 2 memberikan bobot $66{,}98\%$ kepada Token 1 dan $33{,}02\%$ kepada dirinya sendiri, menghasilkan $\mathbf{z}_2$ yang lebih banyak menyerap informasi dari Token 1. Perhatikan pula bahwa skor mentah $Q K^\top$ **tidak simetris** ($[2, 0]$ vs $[2, 1]$), yang membuktikan peran asimetris proyeksi $W^Q$ dan $W^K$.

---

## 8. Ringkasan dan Poin-Poin Penting

1. **Tiga Peran Berbeda:** **Query ($Q$)** bertindak sebagai pencari informasi, **Key ($K$)** sebagai penanda indeks kecocokan, dan **Value ($V$)** sebagai pembawa konten informasi.
2. **Proyeksi Terlatih:** $Q, K, V$ dibentuk dengan mengalikan representasi input dengan tiga matriks bobot terpisah ($W^Q, W^K, W^V$) yang dioptimalkan melalui *backpropagation*.
3. **Asimetri Relasi:** Pemisahan $W^Q$ dan $W^K$ memungkinkan model menangkap relasi bahasa yang tidak simetris, sesuatu yang mustahil dilakukan jika hanya mengalikan $X X^\top$.
4. **Stabilitas Numerik:** Pembagian skor $Q K^\top$ dengan $\sqrt{d_k}$ menjaga variansi tetap $1$ agar fungsi *softmax* tidak mengalami saturasi gradien.
5. **Fleksibilitas Arsitektural:** Pola $Q, K, V$ berlaku seragam baik pada *Self-Attention* (sumber sama), *Cross-Attention* (sumber berbeda), maupun *Multi-Head Attention* (banyak subruang paralel), serta menjadi dasar optimasi *KV Cache* pada LLM.

---

## 9. Kartu Referensi Cepat (*Cheatsheet*)

| Komponen | Rumus / Bentuk | Dimensi | Fungsi Utama |
| :--- | :--- | :--- | :--- |
| **Query** | $Q = X W^Q$ | $n_q \times d_k$ | Merepresentasikan apa yang dicari token target |
| **Key** | $K = X W^K$ | $n_k \times d_k$ | Merepresentasikan fitur pengenal token sumber |
| **Value** | $V = X W^V$ | $n_k \times d_v$ | Menyimpan konten aktual yang akan diagregasi |
| **Attention Score** | $S = \frac{Q K^\top}{\sqrt{d_k}}$ | $n_q \times n_k$ | Mengukur kecocokan $Q$ dan $K$ dengan variansi stabil |
| **Attention Weight** | $A = \text{softmax}(S)$ | $n_q \times n_k$ | Distribusi probabilitas pembobotan ($\sum_j A_{ij} = 1$) |
| **Output** | $Z = A V$ | $n_q \times d_v$ | Kombinasi linear berbobot dari seluruh *Value* |

- **Syarat Dimensi Wajib:** $\text{kolom}(Q) = \text{kolom}(K) = d_k$ dan $\text{baris}(K) = \text{baris}(V) = n_k$. Dimensi $d_v$ bebas terhadap $d_k$.
- **Kompleksitas Memori/Waktu:** $O(n^2 d_k + n^2 d_v)$ untuk *self-attention* penuh.
- **Optimasi Inferensi:** *KV Cache* menyimpan $K$ dan $V$ token terdahulu agar komputasi per langkah generasi menjadi $O(n)$ alih-alih $O(n^2)$.

---

## 10. Evaluasi Pemahaman (*Knowledge Assessment*)

Jawablah 5 pertanyaan berikut untuk menguji pemahaman Anda:

1. **(Konseptual)** Mengapa arsitektur Transformer memproyeksikan input $X$ menggunakan dua matriks bobot berbeda $W^Q$ dan $W^K$ untuk menghitung skor *attention*, daripada langsung menghitung $X X^\top$ atau menggunakan satu matriks proyeksi yang sama ($W^Q = W^K$)?
2. **(Analitis - Dimensi)** Misalkan sebuah lapisan *Cross-Attention* menerima masukan *decoder* $X_{\text{dec}} \in \mathbb{R}^{10 \times 512}$ dan keluaran *encoder* $X_{\text{enc}} \in \mathbb{R}^{25 \times 512}$. Jika $d_k = 64$ dan $d_v = 128$, tentukan dimensi dari $Q$, $K$, $V$, matriks skor $Q K^\top$, dan matriks keluaran $Z$!
3. **(Analitis - Stabilitas)** Apa yang terjadi pada distribusi *softmax* dan proses pelatihan (*backpropagation*) jika $d_k = 512$ dan faktor skala $\frac{1}{\sqrt{d_k}}$ dihilangkan?
4. **(Numerik)** Diketahui satu vektor *query* $\mathbf{q} = [2, 2]$ ($d_k = 2$), dua vektor *key* $\mathbf{k}_1 = [1, 0]$ dan $\mathbf{k}_2 = [0, 1]$, serta dua vektor *value* $\mathbf{v}_1 = [10, 0]$ dan $\mathbf{v}_2 = [0, 20]$. Hitunglah vektor keluaran *attention* $\mathbf{z}$!
5. **(Terapan - LLM)** Dalam proses generasi teks autoregresif menggunakan LLM, mengapa *KV Cache* hanya menyimpan matriks $K$ dan $V$ dari token sebelumnya, dan tidak perlu menyimpan matriks $Q$ dari token-token sebelumnya?

---

## 11. Kunci Jawaban dan Penjelasan

1. **Jawaban Soal 1:**
   Jika menggunakan $X X^\top$ atau $W^Q = W^K$, maka matriks skor *attention* akan selalu bersifat **simetris** ($\mathbf{q}_i \cdot \mathbf{k}_j = \mathbf{q}_j \cdot \mathbf{k}_i$). Padahal, hubungan ketergantungan dalam bahasa bersifat **asimetris** (sebuah kata kerja membutuhkan kata benda sebagai objeknya dengan derajat yang berbeda daripada kata benda tersebut membutuhkan kata kerja). Selain itu, pemisahan $W^Q$ dan $W^K$ memungkinkan model belajar dua peran berbeda—mencari fitur tertentu ($Q$) dan mengiklankan fitur tertentu ($K$)—pada subruang vektor yang terpisah.

2. **Jawaban Soal 2:**
   Pada *Cross-Attention*, $Q$ berasal dari *decoder* ($n_q = 10$), sedangkan $K$ dan $V$ berasal dari *encoder* ($n_k = 25$):
   - $Q = X_{\text{dec}} W^Q \rightarrow 10 \times 64$
   - $K = X_{\text{enc}} W^K \rightarrow 25 \times 64$
   - $V = X_{\text{enc}} W^V \rightarrow 25 \times 128$
   - Matriks skor $Q K^\top \rightarrow (10 \times 64)(64 \times 25) = 10 \times 25$
   - Matriks keluaran $Z = \text{softmax}(\dots) V \rightarrow (10 \times 25)(25 \times 128) = 10 \times 128$

3. **Jawaban Soal 3:**
   Jika $d_k = 512$ tanpa dibagi $\sqrt{512} \approx 22{,}63$, maka variansi nilai *dot product* $\mathbf{q} \cdot \mathbf{k}$ membesar sebesar $512$ kali lipat (simpangan baku $\approx 22{,}63$). Nilai skor yang sangat ekstrem positif/negatif akan mendorong fungsi *softmax* menghasilkan distribusi mendekati *one-hot* (satu nilai mendekati $1$, sisanya mendekati $0$). Di wilayah saturasi *softmax* ini, turunan (gradien) fungsi *softmax* mendekati nol (*vanishing gradient*), sehingga pembaruan bobot selama pelatihan menjadi sangat lambat atau macet.

4. **Jawaban Soal 4:**
   - Hitung skor mentah:
     - $\mathbf{q} \cdot \mathbf{k}_1 = 2(1) + 2(0) = 2$
     - $\mathbf{q} \cdot \mathbf{k}_2 = 2(0) + 2(1) = 2$
   - Lakukan *scaling* dengan $\sqrt{d_k} = \sqrt{2}$:
     - $e_1 = \frac{2}{\sqrt{2}} = \sqrt{2} \approx 1{,}4142$
     - $e_2 = \frac{2}{\sqrt{2}} = \sqrt{2} \approx 1{,}4142$
   - Hitung *softmax*:
     Karena $e_1 = e_2$, maka $\alpha_1 = \frac{\exp(e_1)}{\exp(e_1) + \exp(e_1)} = 0{,}5$ dan $\alpha_2 = 0{,}5$.
   - Hitung *weighted sum* terhadap *Value*:
     $$\mathbf{z} = 0{,}5 \begin{bmatrix} 10 & 0 \end{bmatrix} + 0{,}5 \begin{bmatrix} 0 & 20 \end{bmatrix} = \begin{bmatrix} 5 & 10 \end{bmatrix}$$

5. **Jawaban Soal 5:**
   Pada langkah generasi token baru ke-$t$, model hanya perlu menghitung representasi kontekstual untuk **token terbaru ($t$)** guna memprediksi token ke-$(t+1)$. Untuk itu, model hanya membutuhkan *Query* dari token saat ini ($\mathbf{q}_t$) untuk dicocokkan terhadap seluruh *Key* masa lalu hingga sekarang ($K_{1:t}$) dan mengambil informasi dari seluruh *Value* ($V_{1:t}$). *Query* milik token-token terdahulu ($\mathbf{q}_1, \dots, \mathbf{q}_{t-1}$) sudah selesai digunakan pada langkah-langkah sebelumnya dan tidak pernah dipakai lagi (karena dalam *causal attention*, token masa lalu tidak boleh memperhatikan token masa depan).

---

## 12. Referensi

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. Advances in Neural Information Processing Systems (NeurIPS), 30. Sumber lokal: `raw/papers/arXiv-1706.03762v7/ms.tex`.
2. Bahdanau, D., Cho, K., & Bengio, Y. (2014). *Neural Machine Translation by Jointly Learning to Align and Translate*. arXiv:1409.0473.
3. Luong, M.-T., Pham, H., & Manning, C. D. (2015). *Effective Approaches to Attention-based Neural Machine Translation*. Empirical Methods in Natural Language Processing (EMNLP).
4. Phuong, M., & Hutter, M. (2022). *Formal Algorithms for Transformers*. DeepMind, arXiv:2207.09238.
