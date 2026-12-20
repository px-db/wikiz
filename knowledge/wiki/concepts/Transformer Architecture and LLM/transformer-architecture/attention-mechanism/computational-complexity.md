---
id: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:computational-complexity
title: "Computational Complexity"
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - attention-mechanism
  - computational-complexity
  - flash-attention
  - kv-cache
created_at: "2026-12-13T00:00:00Z"
updated_at: "2026-12-20T19:55:26Z"
sources:
  - path: raw/papers/arXiv-1706.03762v7/why_self_attention.tex
    title: Why Self-Attention (Vaswani et al., 2017 - Table 1 Complexity)
    credibility: high
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
relations:
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:scaled-dot-product-attention
    type: relates_to
    note: Operasi QK^T dan AV pada Scaled Dot-Product Attention menghasilkan kompleksitas kuadratik O(n^2) terhadap panjang sekuens
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:attention-matrix
    type: relates_to
    note: Materialisasi Attention Matrix berukuran n x n menjadi sumber utama bottleneck memori O(n^2)
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:query-key-dan-value
    type: relates_to
    note: Proyeksi linear Q, K, V menyumbang kompleksitas O(n d^2) dan menjadi dasar efisiensi KV Cache
  - target: okf:concept:arsitektur-transformer
    type: part_of
    note: Analisis kompleksitas menjelaskan trade-off antara Self-Attention, RNN, dan CNN pada Transformer
generated:
  by: gemini:hydrogen
  at: "2026-12-20T00:00:00+07:00"
---

# Computational Complexity

> [!ABSTRACT] Ringkasan Singkat
> **Computational Complexity** pada *Attention Mechanism* menganalisis kebutuhan waktu (*time complexity* / FLOPs), memori (*space complexity*), operasi sekuensial, dan panjang jalur dependensi (*maximum path length*) pada [[arsitektur-transformer|Arsitektur Transformer]]. Meskipun *Self-Attention* unggul telak atas RNN dan CNN dalam paralelisme $O(1)$ dan jalur sinyal jarak jauh $O(1)$, pembentukan [[attention-matrix|Attention Matrix]] berukuran $n \times n$ memicu kompleksitas **kuadratik $O(n^2)$** terhadap panjang sekuens $n$—yang menjadi tantangan utama penskalaan *long-context* pada *Large Language Models* (LLM).

---

## 1. Prasyarat Pengetahuan dan Dasar-Dasar

Untuk memahami analisis **Computational Complexity** pada mekanisme *attention*, pembaca perlu menguasai konsep dasar berikut:

1. **Notasi Asimtotik Big-$O$ ($O(\cdot)$)**
   - Mengukur laju pertumbuhan kebutuhan waktu atau ruang memori ketika ukuran input ($n$ atau $d$) membesar menuju tak hingga, dengan mengabaikan faktor konstanta.

2. **Kompleksitas Perkalian Matriks (*GEMM*) dan FLOPs**
   - Mengalikan matriks $A \in \mathbb{R}^{a \times b}$ dengan $B \in \mathbb{R}^{b \times c}$ membutuhkan $a \cdot b \cdot c$ operasi *multiply-accumulate* (MAC), atau sekitar **$2abc$ FLOPs** (*Floating-Point Operations*, karena $1$ perkalian + $1$ penjumlahan $= 2$ FLOPs).

3. **Alur Komputasi [[scaled-dot-product-attention|Scaled Dot-Product Attention]]**
   - Terdiri dari proyeksi linear ($Q, K, V, O$), pencocokan $Q K^\top$, *softmax*, dan agregasi $A V$.

4. **Hierarki Memori GPU (HBM vs SRAM)**
   - GPU modern memiliki memori utama berkapasitas besar namun relatif lambat (**HBM** / *High Bandwidth Memory*) dan *cache* on-chip berukuran kecil namun sangat cepat (**SRAM**). Kecepatan LLM sering dibatasi oleh transfer data HBM $\leftrightarrow$ SRAM (*memory-bandwidth bound*), bukan hanya oleh jumlah FLOPs (*compute bound*).

---

## 2. Pernyataan Masalah dan Motivasi

### Masalah Utama yang Diselesaikan
Dalam memilih arsitektur pemrosesan sekuens (RNN, CNN, atau *Self-Attention*), perancang sistem AI menghadapi tiga kriteria persaingan utama (Vaswani et al., 2017):
1. **Total kompleksitas komputasi per lapisan** (FLOPs dan memori).
2. **Jumlah komputasi yang dapat diparalelkan** (diukur dari minimum operasi sekuensial yang wajib menunggu langkah sebelumnya).
3. **Panjang jalur antara dependensi jarak jauh (*maximum path length*)** di dalam jaringan: semakin pendek jalur yang harus ditempuh sinyal antara posisi ke-$i$ dan ke-$j$, semakin mudah model mempelajari ketergantungan jarak jauh.

### Keterbatasan Arsitektur Sebelumnya
- **Recurrent Neural Networks (RNN/LSTM):** Memiliki kompleksitas per lapisan $O(n \cdot d^2)$, namun membutuhkan **$O(n)$ operasi sekuensial** (token $t$ harus menunggu $t-1$) sehingga tidak bisa diparalelkan sepanjang sumbu waktu, serta memiliki *maximum path length* $O(n)$.
- **Convolutional Neural Networks (CNN):** Dapat diparalelkan ($O(1)$ sekuensial), tetapi dengan kernel berukuran $k$, dibutuhkan $O(\log_k(n))$ lapisan (dengan *dilated convolution*) atau $O(n/k)$ lapisan untuk menghubungkan dua token terjauh, dan biaya komputasinya $O(k \cdot n \cdot d^2)$.

### Mengapa Analisis Kompleksitas *Attention* Penting
*Self-Attention* memangkas operasi sekuensial dan *maximum path length* menjadi **$O(1)$** (konstan!). Namun, sebagai gantinya ia membayar biaya **$O(n^2 \cdot d)$** untuk waktu dan **$O(n^2)$** untuk memori. Memahami titik impas antara $O(n^2 d)$ dan $O(n d^2)$ sangat krusial untuk merancang *long-context LLM*, *FlashAttention*, dan manajemen *KV Cache*.

---

## 3. Definisi dan Konsep Inti

Dalam *Attention Mechanism*, kompleksitas dibagi menjadi empat metrik utama:

1. **Time Complexity (*Computational Cost* / FLOPs):** Jumlah operasi aritmetika total. Pada *Self-Attention* standar, terdiri dari komponen proyeksi $O(n d^2)$ dan komponen interaksi pasangan token $O(n^2 d)$.
2. **Space Complexity (*Memory Footprint*):** Kapasitas memori HBM yang diperlukan untuk menyimpan aktivasi antara—didominasi oleh [[attention-matrix|Attention Matrix]] $O(B \cdot H \cdot n^2)$ saat pelatihan, dan **KV Cache** $O(B \cdot L \cdot n \cdot d)$ saat inferensi.
3. **Sequential Operations:** Banyaknya langkah komputasi yang tidak bisa dieksekusi bersamaan (*dependency chain* sepanjang $n$).
4. **Maximum Path Length:** Jumlah maksimum langkah *forward/backward* yang harus dilalui sinyal untuk menghubungkan dua posisi token sembarang dalam sekuens.

### Perbandingan Kompleksitas Antar-Arsitektur (Vaswani et al., 2017 - Tabel 1)

| Jenis Lapisan | Kompleksitas per Lapisan | Operasi Sekuensial | Panjang Jalur Maksimum (*Max Path Length*) |
| :--- | :--- | :--- | :--- |
| **Self-Attention** | $O(n^2 \cdot d)$ | $O(1)$ | $O(1)$ |
| **Recurrent (RNN)** | $O(n \cdot d^2)$ | $O(n)$ | $O(n)$ |
| **Convolutional (CNN)** | $O(k \cdot n \cdot d^2)$ | $O(1)$ | $O(\log_k(n))$ *(dilated)* / $O(n/k)$ |
| **Self-Attention (Restricted, radius $r$)** | $O(r \cdot n \cdot d)$ | $O(1)$ | $O(n / r)$ |

*(Catatan: $n$ = panjang sekuens, $d$ = dimensi representasi $d_{\text{model}}$, $k$ = lebar kernel konvolusi, $r$ = ukuran jendela lingkungan pada restricted/sliding-window attention).*

### Klarifikasi Miskonsepsi Umum
- **Miskonsepsi 1:** *"Self-Attention selalu lebih lambat dan lebih mahal daripada RNN karena faktor $n^2$."*  
  **Fakta:** Salah! *Self-Attention* memiliki biaya $O(n^2 d)$, sedangkan RNN memiliki biaya $O(n d^2)$. Apabila panjang sekuens **$n$ lebih kecil daripada dimensi representasi $d$** (yang sangat sering terjadi pada kalimat standar, misalnya $n = 512$ dan $d = 4\,096$), maka $n^2 d < n d^2$, sehingga *Self-Attention* justru **lebih cepat secara FLOPs** sekaligus dapat diparalelkan penuh.
- **Miskonsepsi 2:** *"FlashAttention mengubah kompleksitas waktu Attention dari $O(n^2)$ menjadi $O(n)$."*  
  **Fakta:** Tidak! **FlashAttention** tetap menghitung hasil *Scaled Dot-Product Attention* yang eksak dengan kompleksitas **waktu tetap $O(n^2 d)$**. Yang diturunkan oleh *FlashAttention* menjadi **$O(n)$** adalah **kompleksitas memori (*space complexity*)** di HBM GPU karena tidak mematerialisasi matriks $n \times n$.

---

## 4. Penjelasan Teknis Mendalam

### 4.1 Rincian Kompleksitas Satu Lapisan *Multi-Head Self-Attention*
Misalkan satu lapisan memiliki dimensi model $d$ ($d = h \cdot d_k$ dengan $h$ *heads* dan $d_k = d_v = d/h$) untuk sekuens sepanjang $n$ (dengan *batch size* $B = 1$):
1. **Proyeksi Linear $Q, K, V$ dan Proyeksi Output $O$:**  
   Ada $4$ matriks bobot berukuran $d \times d$ ($W^Q, W^K, W^V, W^O$). Masing-masing mengalikan input $(n \times d)$ dengan $(d \times d)$, memerlukan $n d^2$ MACs ($2 n d^2$ FLOPs). Total 4 proyeksi $= \mathbf{8 n d^2}$ **FLOPs** atau $O(n d^2)$.
2. **Perkalian $Q K^\top$ (untuk $h$ *heads*):**  
   Setiap *head* mengalikan $(n \times d_k)$ dengan $(d_k \times n) \to n^2 d_k$ MACs. Untuk $h$ *heads*: $h \cdot n^2 d_k = n^2 d$ MACs ($2 n^2 d$ FLOPs).
3. **Scaling, Masking, dan Softmax:**  
   Beroperasi *element-wise* pada matriks $h \times n \times n$, membutuhkan $O(h n^2)$ operasi.
4. **Perkalian $A V$ (untuk $h$ *heads*):**  
   Setiap *head* mengalikan $(n \times n)$ dengan $(n \times d_v) \to n^2 d_v$ MACs. Untuk $h$ *heads*: $h \cdot n^2 d_v = n^2 d$ MACs ($2 n^2 d$ FLOPs).

**Total FLOPs Lapisan Attention:**
$$\text{FLOPs}_{\text{total}} \approx 8 n d^2 + 4 n^2 d$$

**Titik Impas (*Crossover Point*):**  
Komputasi kuadratik $4 n^2 d$ baru melampaui biaya proyeksi linear $8 n d^2$ ketika:
$$4 n^2 d > 8 n d^2 \iff n > 2 d$$
Artinya, untuk model dengan $d = 4\,096$, suku kuadratik baru mendominasi total FLOPs apabila panjang konteks $n > 8\,192$ token! Namun, **konsumsi memori HBM $O(h n^2)$** biasanya menjadi hambatan jauh lebih awal sebelum $n$ mencapai $2d$.

### 4.2 Kompleksitas Saat Pelatihan vs Inferensi (*KV Cache*)
- **Saat Pelatihan (*Training*) / *Prefill*:** Seluruh $n$ token diproses sekaligus, sehingga kompleksitasnya $O(n^2 d + n d^2)$.
- **Saat Inferensi Autoregresif (*Decoding* dengan *KV Cache*):** Untuk menghasilkan token ke-$t$, hanya $1$ vektor *query* baru $\mathbf{q}_t$ yang dicocokkan terhadap $t$ vektor *key* di *cache* ($K_{1:t}$). Biaya per langkah menjadi **$O(t \cdot d + d^2)$** (linear terhadap panjang konteks saat itu), dan total untuk membangkitkan $n$ token tetap $\sum_{t=1}^n O(t d) = O(n^2 d)$, namun *memory-bandwidth* pembacaan *KV Cache* sering menjadi *bottleneck* utama.

### 4.3 Strategi Mengatasi Kompleksitas Kuadratik $O(n^2)$
1. **IO-Aware Exact Attention (*FlashAttention*):** Mempertahankan hasil eksak, memangkas memori HBM dari $O(n^2)$ menjadi $O(n)$ lewat *tiling* di SRAM.
2. **Sparse / Sliding Window Attention (Mistral, Longformer):** Membatasi setiap token hanya memperhatikan $r$ tetangga terdekat $\to$ waktu $O(r \cdot n \cdot d)$ yang linear terhadap $n$.
3. **Linear Attention / State Space Models (Mamba):** Mengganti $\text{softmax}(QK^\top)V$ dengan sifat asosiatif perkalian $\phi(Q)(\phi(K)^\top V)$ sehingga kompleksitasnya $O(n d^2)$ tanpa matriks $n \times n$.
4. **Grouped-Query Attention (GQA) & Multi-Query Attention (MQA):** Berbagi matriks $K$ dan $V$ antar banyak *head* *Query* untuk memangkas ukuran memori *KV Cache* secara drastis saat inferensi.

---

## 5. Formulasi Matematika dan Persamaan

### 5.1 Persamaan Total FLOPs dan Memori Lapisan *Self-Attention*

$$\text{FLOPs}_{\text{attn}}(n, d) = \underbrace{8 n d^2}_{\text{Proyeksi } Q,K,V,O} + \underbrace{4 n^2 d}_{Q K^\top \text{ dan } A V} + O(h n^2)$$

$$\text{Memori}_{\text{AttnMatrix}} = B \cdot h \cdot n^2 \cdot b_{\text{elem}} \quad (\text{implementasi standar})$$

$$\text{Memori}_{\text{KV-Cache}} = 2 \cdot B \cdot L \cdot n \cdot d_{\text{kv}} \cdot b_{\text{elem}}$$

- **Cara membaca:** "Total FLOPs satu lapisan self-attention merupakan penjumlahan dari delapan kali n kali d kuadrat untuk proyeksi linear, ditambah empat kali n kuadrat kali d untuk perkalian attention QK-transpose dan AV."

### Tabel Simbol

| Simbol | Makna / Deskripsi | Satuan / Domain |
| :--- | :--- | :--- |
| $n$ | Panjang sekuens (*sequence length*) | Token ($\ge 1$) |
| $d$ ($d_{\text{model}}$) | Dimensi model (*hidden size*) | Bilangan bulat |
| $h$ | Jumlah *attention heads* | Bilangan bulat |
| $L$ | Jumlah lapisan (*layers*) Transformer | Bilangan bulat |
| $B$ | Ukuran *batch* (*batch size*) | Bilangan bulat |
| $b_{\text{elem}}$ | Ukuran memori per elemen ($2$ byte untuk FP16/BF16) | Byte |

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Pertumbuhan Dominasi Komputasi: $n < 2d$ vs $n > 2d$

```mermaid
flowchart LR
    Short["Sekuens Pendek (n < 2d)"] --> DomProj["Didominasi Proyeksi Linear: 8*n*d^2"]
    Long["Sekuens Panjang (n > 2d)"] --> DomAttn["Didominasi Matriks Attention: 4*n^2*d"]
    DomAttn --> MemBot["Bottleneck Memori HBM: O(h * n^2)"]
    MemBot --> Flash["Solusi Memori: FlashAttention -> O(n)"]
```

**Penjelasan Diagram 6.1:**
Pada sekuens pendek ($n < 2d$), biaya proyeksi linear mendominasi FLOPs. Ketika $n$ melewati titik impas $2d$, suku kuadratik $n^2$ meledak dan mendominasi baik komputasi maupun memori HBM, yang memotivasi penggunaan *FlashAttention* atau *Sparse Attention*.

### 6.2 Perbandingan Panjang Jalur Sinyal (*Maximum Path Length*)

```mermaid
flowchart TD
    RNN["RNN: Token 1 -> 2 -> 3 -> ... -> n (Jalur O(n), Sekuensial O(n))"]
    CNN["CNN (kernel k): Hirarki Pohon (Jalur O(log_k(n)), Paralel O(1))"]
    SA["Self-Attention: Token 1 <-> Token n Langsung (Jalur O(1), Paralel O(1))"]
```

**Penjelasan Diagram 6.2:**
*Self-Attention* menghubungkan token pertama dan token ke-$n$ secara langsung dalam satu lompatan ($O(1)$), sedangkan RNN harus melewati $n$ langkah berurutan dan CNN memerlukan tumpukan lapisan logaritmik.

---

## 7. Contoh Numerik dan Ilustrasi Praktis

Misalkan kita menganalisis **satu lapisan** *Self-Attention* pada LLM berukuran 7B–8B parameter dengan konfigurasi:
- $d = 4\,096$, $h = 32$ *heads* ($d_k = d_v = 128$), $B = 1$, presisi FP16 ($b_{\text{elem}} = 2$ byte).

Mari kita bandingkan dua panjang konteks: **$n = 1\,024$** vs **$n = 32\,768$** ($32\times$ lebih panjang).

### Kasus A: $n = 1\,024$ Token ($n < 2d = 8\,192$)
1. **FLOPs Proyeksi ($8 n d^2$):**
   $$8 \times 1\,024 \times 4\,096^2 \approx 137{,}44 \times 10^9 \text{ FLOPs} = \mathbf{137{,}44 \text{ GFLOPs}}$$
2. **FLOPs Attention ($4 n^2 d$):**
   $$4 \times 1\,024^2 \times 4\,096 \approx 17{,}18 \times 10^9 \text{ FLOPs} = \mathbf{17{,}18 \text{ GFLOPs}}$$
   *(Total $= 154{,}62\text{ GFLOPs}$; proyeksi menyumbang $88{,}9\%$ komputasi).*
3. **Memori *Attention Matrix* Standar ($h \cdot n^2 \cdot 2$ byte):**
   $$32 \times 1\,024^2 \times 2 \text{ byte} = 67\,108\,864 \text{ byte} \approx \mathbf{67{,}11 \text{ MB}}$$
4. **Memori *KV Cache* per Lapisan ($2 \cdot n \cdot d \cdot 2$ byte):**
   $$2 \times 1\,024 \times 4\,096 \times 2 \text{ byte} = 16\,777\,216 \text{ byte} \approx \mathbf{16{,}78 \text{ MB}}$$

### Kasus B: $n = 32\,768$ Token ($n > 2d = 8\,192$)
1. **FLOPs Proyeksi ($8 n d^2$):**
   $$8 \times 32\,768 \times 4\,096^2 \approx \mathbf{4{,}40 \text{ TFLOPs}} \quad (\text{naik } 32\times)$$
2. **FLOPs Attention ($4 n^2 d$):**
   $$4 \times 32\,768^2 \times 4\,096 \approx \mathbf{17{,}59 \text{ TFLOPs}} \quad (\text{naik } 32^2 = \mathbf{1\,024\times}!)$$
   *(Total $= 21{,}99\text{ TFLOPs}$; kini *attention* kuadratik mendominasi $80{,}0\%$ komputasi).*
3. **Memori *Attention Matrix* Standar ($h \cdot n^2 \cdot 2$ byte):**
   $$32 \times 32\,768^2 \times 2 \text{ byte} \approx \mathbf{68{,}72 \text{ GB}}$$
   *(Satu lapisan saja langsung melebihi kapasitas VRAM GPU 40 GB jika tanpa FlashAttention!)*
4. **Memori *KV Cache* per Lapisan ($2 \cdot n \cdot d \cdot 2$ byte):**
   $$2 \times 32\,768 \times 4\,096 \times 2 \text{ byte} \approx \mathbf{536{,}87 \text{ MB}}$$
   *(Untuk 32 lapisan: $32 \times 536{,}87\text{ MB} \approx 17{,}18\text{ GB}$ hanya untuk KV Cache).*

---

## 8. Ringkasan dan Poin-Poin Penting

1. **Trade-off Fundamental:** *Self-Attention* menukar biaya kuadratik $O(n^2 d)$ demi memperoleh paralelisme penuh $O(1)$ dan jalur interaksi jarak jauh $O(1)$.
2. **Dua Rezim Komputasi:** Untuk $n < 2d$, proyeksi linear $O(n d^2)$ mendominasi; untuk $n > 2d$, interaksi $O(n^2 d)$ mendominasi.
3. **Bottleneck Memori $O(n^2)$:** Menyimpan *Attention Matrix* di HBM GPU menjadi pembatas utama konteks panjang—diatasi secara eksak oleh *FlashAttention* menjadi $O(n)$.
4. **Optimasi Inferensi:** *KV Cache* memangkas komputasi ulang per token menjadi linear terhadap konteks saat itu, dengan mengorbankan memori GPU yang dapat ditekan lewat *Grouped-Query Attention* (GQA).

---

## 9. Kartu Referensi Cepat (*Cheatsheet*)

| Metrik | Nilai / Rumus | Catatan |
| :--- | :--- | :--- |
| **Kompleksitas Waktu (*Self-Attn*)** | $O(n^2 d + n d^2)$ | Tepatnya $\approx 4 n^2 d + 8 n d^2$ FLOPs |
| **Titik Impas (*Crossover*)** | $n = 2d$ | Di atas $2d$, suku $n^2$ mendominasi |
| **Memori *Attention Matrix*** | $O(B \cdot h \cdot n^2)$ | Menjadi $O(n)$ dengan *FlashAttention* |
| **Operasi Sekuensial** | $O(1)$ saat training | Bandingkan dengan RNN: $O(n)$ |
| **Max Path Length** | $O(1)$ | Setiap pasangan token terhubung langsung |
| **Memori *KV Cache* (MHA)** | $2 \cdot B \cdot L \cdot n \cdot d \cdot b_{\text{elem}}$ | Bisa ditekan $4\times - 8\times$ dengan GQA |

---

## 10. Evaluasi Pemahaman (*Knowledge Assessment*)

1. **(Konseptual)** Mengapa *Self-Attention* jauh lebih mudah mempelajari dependensi kata yang terpisah jarak $500$ token dibandingkan RNN/LSTM klasik, meskipun keduanya sama-sama mampu memproses sekuens?
2. **(Analitis - *Crossover*)** Pada sebuah lapisan *Self-Attention* dengan dimensi model $d = 2\,048$, pada panjang sekuens $n$ berapakah FLOPs dari operasi matriks *attention* ($4 n^2 d$) mulai menyamai FLOPs dari keempat proyeksi linear ($8 n d^2$)?
3. **(Analitis - *FlashAttention*)** Jelaskan mengapa **FlashAttention** mampu melatih model dengan konteks sangat panjang secara jauh lebih cepat dan hemat memori, meskipun kompleksitas matematis waktunya tetap $O(n^2 d)$!
4. **(Numerik)** Hitunglah ukuran memori (dalam MB/GB desimal atau MiB/GiB biner) yang dibutuhkan untuk menyimpan **KV Cache** pada model 32 lapisan ($L = 32$), $B = 1$, $d_{\text{kv}} = 1\,024$ (menggunakan GQA), panjang konteks $n = 8\,192$, dan presisi BF16 ($2$ byte per elemen)!
5. **(Perbandingan Arsitektur)** Jika panjang sekuens diperbesar $10\times$ lipat (dari $1\,000$ menjadi $10\,000$ token), bandingkan faktor kenaikan biaya komputasi *attention* $O(n^2 d)$ dengan faktor kenaikan *Sliding Window Attention* beradius tetap $r = 512$ ($O(r \cdot n \cdot d)$)!

---

## 11. Kunci Jawaban dan Penjelasan

1. **Jawaban Soal 1:**
   Karena *maximum path length* pada *Self-Attention* adalah **$O(1)$**: token ke-$1$ dan token ke-$501$ terhubung langsung dalam satu perkalian *dot product* $\mathbf{q}_{501}^\top \mathbf{k}_1$, sehingga gradien mengalir langsung dalam 1 langkah. Pada RNN, sinyal harus melewati $500$ langkah berurutan ($O(n)$), yang rentan terhadap *vanishing/exploding gradient* dan hilangnya informasi di *hidden state*.

2. **Jawaban Soal 2:**
   Samakan kedua suku FLOPs:
   $$4 n^2 d = 8 n d^2 \implies n = 2 d$$
   Untuk $d = 2\,048$, titik impasnya adalah $n = 2 \times 2\,048 = \mathbf{4\,096 \text{ token}}$.

3. **Jawaban Soal 3:**
   Pada GPU modern, operasi *element-wise* seperti *masking*, *softmax*, dan *dropout* pada matriks $n \times n$ bersifat **memory-bandwidth bound** (waktu habis untuk membaca/menulis matriks raksasa ke HBM GPU, bukan untuk menghitung perkaliannya). *FlashAttention* memecah matriks menjadi blok-blok kecil (*tiling*) yang muat di SRAM super cepat dan menghitung *online softmax* dalam satu lintasan, sehingga menghilangkan pembacaan/penulisan matriks $O(n^2)$ ke HBM dan memotong memori ke $O(n)$.

4. **Jawaban Soal 4:**
   Menggunakan rumus $\text{Memori} = 2 \cdot B \cdot L \cdot n \cdot d_{\text{kv}} \cdot b_{\text{elem}}$ (angka $2$ mewakili *Key* dan *Value*):
   $$\text{Memori} = 2 \times 1 \times 32 \times 8\,192 \times 1\,024 \times 2 \text{ byte} = 1\,073\,741\,824 \text{ byte} = \mathbf{1{,}0 \text{ GiB}} \text{ (atau } \mathbf{1{,}07 \text{ GB}}\text{)}$$

5. **Jawaban Soal 5:**
   - Pada *Self-Attention* standar $O(n^2 d)$: kenaikan $10\times$ pada $n$ menyebabkan kenaikan biaya sebesar $10^2 = \mathbf{100\times \text{ lipat}}$.
   - Pada *Sliding Window Attention* $O(r \cdot n \cdot d)$ dengan $r$ tetap: kenaikan $10\times$ pada $n$ hanya menaikkan biaya sebesar $\mathbf{10\times \text{ lipat}}$ (pertumbuhan linear terhadap $n$, namun dengan konsekuensi *maximum path length* naik menjadi $O(n/r)$).

---

## 12. Referensi

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS, 30. Sumber lokal: `raw/papers/arXiv-1706.03762v7/why_self_attention.tex`.
2. Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. NeurIPS 2022.
3. Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. EMNLP 2023.
4. Beltagy, I., Peters, M. E., & Cohan, A. (2020). *Longformer: The Long-Document Transformer*. arXiv:2004.05150.
