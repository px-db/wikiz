---
id: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:softmax-function
title: "Softmax Function"
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - attention-mechanism
  - softmax
  - probability-distribution
created_at: "2026-12-13T00:00:00Z"
updated_at: "2026-12-20T19:44:21Z"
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
    note: Softmax digunakan untuk menormalisasi skor attention terskala menjadi bobot probabilitas
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:attention-weight
    type: relates_to
    note: Keluaran fungsi softmax pada skor attention merupakan attention weight
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:masking-mechanism
    type: relates_to
    note: Masking (-inf) diterapkan tepat sebelum softmax agar bobot token terlarang bernilai nol
  - target: okf:concept:arsitektur-transformer
    type: part_of
    note: Softmax digunakan baik pada lapisan attention maupun lapisan proyeksi keluaran kosakata LLM
generated:
  by: gemini:hydrogen
  at: "2026-12-20T00:00:00+07:00"
---

# Softmax Function

> [!ABSTRACT] Ringkasan Singkat
> **Softmax Function** (*normalized exponential function*) adalah fungsi matematis yang memetakan vektor bilangan riil sembarang (*logits*) berdimensi $n$ menjadi sebuah **distribusi probabilitas** yang seluruh elemennya berada pada rentang $(0, 1)$ dan berjumlah tepat $1$. Dalam [[arsitektur-transformer|Arsitektur Transformer]] dan *Large Language Models* (LLM), *softmax* berperan krusial di dua tempat utama: menormalisasi [[attention-score|Attention Score]] menjadi [[attention-weight|Attention Weight]] di dalam [[scaled-dot-product-attention|Scaled Dot-Product Attention]], serta mengubah *logits* lapisan keluaran menjadi probabilitas prediksi token berikutnya.

---

## 1. Prasyarat Pengetahuan dan Dasar-Dasar

Untuk memahami **Softmax Function** secara mendalam, pembaca perlu menguasai konsep dasar berikut:

1. **Fungsi Eksponensial Alami ($e^x$ atau $\exp(x)$)**
   - Untuk setiap $x \in \mathbb{R}$, nilai $\exp(x) > 0$ selalu **positif** (tidak pernah nol atau negatif untuk bilangan riil hingga).
   - Fungsi ini bersifat **monoton naik ketat**: jika $x_1 > x_2$, maka $e^{x_1} > e^{x_2}$.
   - Pertumbuhan eksponensial memperbesar jarak relatif antara nilai besar dan nilai kecil.

2. **Aksioma Distribusi Probabilitas Diskrit**
   - Himpunan nilai $\{p_1, p_2, \dots, p_n\}$ membentuk distribusi probabilitas yang sah jika dan hanya jika $p_i \ge 0$ untuk semua $i$ dan $\sum_{i=1}^n p_i = 1$.

3. **Kalkulus Diferensial Dasar (Turunan Parsial & Matriks Jacobian)**
   - Pelatihan jaringan saraf menggunakan *backpropagation* menuntut setiap fungsi aktivasi/normalisasi bersifat **terdiferensiasi (*differentiable*)** hampir di semua titik agar gradien dapat mengalir ke parameter sebelumnya.

4. **Representasi Titik-Ambang (*Floating-Point Arithmetic*)**
   - Komputer merepresentasikan bilangan riil dengan rentang terbatas (misalnya FP16 hanya mampu menampung nilai hingga sekitar $65\,504$ sebelum mengalami *overflow* menjadi `Inf`).

---

## 2. Pernyataan Masalah dan Motivasi

### Masalah Utama yang Diselesaikan
Dalam [[scaled-dot-product-attention|Scaled Dot-Product Attention]] maupun klasifikasi multi-kelas, keluaran perkalian matriks (seperti $Q K^\top / \sqrt{d_k}$) berupa skor riil mentah (*logits*) yang nilainya dapat berkisar dari $-\infty$ hingga $+\infty$, termasuk nilai negatif. Untuk melakukan [[weighted-sum|penjumlahan berbobot]] yang stabil terhadap matriks *Value* ($V$), model membutuhkan **bobot probabilitas** yang non-negatif dan berjumlah $1$.

### Keterbatasan Pendekatan Konvensional
Mengapa tidak menggunakan cara normalisasi yang lebih sederhana?
- **Normalisasi Linear Sederhana ($\frac{z_i}{\sum_j z_j}$):** Gagal jika ada skor $z_i < 0$ (menghasilkan probabilitas negatif atau pembagian dengan nol jika $\sum_j z_j = 0$).
- **Operasi `argmax` (Pemenang Tunggal / *Hard Attention*):** Memilih indeks dengan skor tertinggi ($1$ untuk maksimum, $0$ untuk lainnya). Masalah utamanya adalah `argmax` **tidak terdiferensiasi** (*non-differentiable*, turunannya $0$ di hampir semua titik dan tak terdefinisi di titik lompatan), sehingga tidak dapat dilatih dengan *gradient descent* standar.
- **Normalisasi Berbasis $\text{ReLU}(z_i) / \sum \text{ReLU}(z_j)$:** Dapat menghasilkan pembagian $0/0$ apabila seluruh skor bernilai negatif atau nol, serta tidak memiliki sifat *shift invariance* (pergeseran konstanta mengubah rasio).

### Mengapa *Softmax* Diperlukan dan Signifikansinya
*Softmax* bertindak sebagai **aproksimasi halus dan terdiferensiasi dari `argmax`** (*soft-argmax*). Fungsi ini:
1. Menjamin semua bobot bernilai positif dan berjumlah tepat $1$ meskipun input mengandung angka negatif.
2. Memberikan gradien yang halus untuk optimasi *backpropagation*.
3. Menonjolkan skor tertinggi secara eksponensial tanpa mematikan sepenuhnya peluang elemen lain (kecuali jika di-*masking* dengan $-\infty$).
4. Menjadi standar universal pada mekanisme *attention* Transformer dan *sampling* teks pada LLM (termasuk pengaturan *temperature* dan *top-p*).

---

## 3. Definisi dan Konsep Inti

**Softmax Function** $\sigma : \mathbb{R}^n \to (0, 1)^n$ adalah fungsi vektor-ke-vektor yang mengubah vektor input berdimensi $n$, $\mathbf{z} = [z_1, z_2, \dots, z_n]^\top$, menjadi vektor probabilitas $\mathbf{p} = [p_1, p_2, \dots, p_n]^\top$ dengan mengambil eksponensial setiap elemen lalu membaginya dengan jumlah eksponensial seluruh elemen.

### Hubungan dengan Konsep Terkait
- **Logits ($\mathbf{z}$):** Skor mentah tak ternormalisasi sebelum memasuki fungsi *softmax*. Dalam *attention*, *logits* adalah baris pada matriks skor terskala $\frac{Q K^\top}{\sqrt{d_k}}$.
- **Sigmoid vs Softmax:** Fungsi *sigmoid* $\sigma(x) = \frac{1}{1 + e^{-x}}$ memetakan satu skalar ke $(0, 1)$ untuk klasifikasi biner atau *multi-label* independen. *Softmax* memetakan seluruh vektor secara kolektif agar total probabilitasnya tepat $1$ (*mutually exclusive / convex combination*). Bahkan, untuk $n = 2$, *softmax* tereduksi secara matematis menjadi fungsi *sigmoid* terhadap selisih kedua input.
- **Safe Softmax (Stabilitas Numerik):** Implementasi praktis *softmax* yang mengurangkan nilai maksimum vektor ($z_{\max} = \max_j z_j$) dari setiap elemen sebelum menghitung $\exp(\cdot)$ guna mencegah *numerical overflow*.

### Klarifikasi Miskonsepsi Umum
- **Miskonsepsi 1:** *"Softmax adalah versi lembut dari fungsi maksimum (`max`)."*  
  **Fakta:** Secara terminologi, nama *softmax* sedikit menyesatkan karena outputnya berupa **vektor probabilitas** yang mendekati **`argmax`** (indeks elemen terbesar), bukan skalar nilai maksimumnya. Aproksimasi halus dari nilai `max` adalah fungsi **LogSumExp**: $\text{LSE}(\mathbf{z}) = \log \sum_j \exp(z_j)$.
- **Miskonsepsi 2:** *"Mengubah skor $[1, 2]$ menjadi $[101, 102]$ akan mengubah hasil softmax."*  
  **Fakta:** Tidak. *Softmax* bersifat **invarian terhadap pergeseran konstan (*shift-invariant*)**: menambahkan atau mengurangkan konstanta $c$ yang sama pada seluruh elemen vektor input menghasilkan vektor probabilitas yang **identik** secara matematis.

---

## 4. Penjelasan Teknis Mendalam

### 4.1 Mekanisme Kerja *Softmax* dalam *Attention*
Pada [[scaled-dot-product-attention|Scaled Dot-Product Attention]], matriks skor $S \in \mathbb{R}^{n_q \times n_k}$ diproses oleh *softmax* **per baris** (`dim=-1` di PyTorch). Artinya, setiap token *query* ke-$i$ memiliki distribusi probabilitas sendiri terhadap seluruh $n_k$ token *key*. Nilai keluaran baris ke-$i$, $\alpha_{i,:}$, membentuk kombinasi konveks ($\alpha_{ij} \ge 0, \sum_j \alpha_{ij} = 1$) yang memastikan norma vektor output $\mathbf{z}_i = \sum_j \alpha_{ij} \mathbf{v}_j$ tetap terkendali di dalam *convex hull* vektor-vektor *Value*.

### 4.2 Masalah *Numerical Overflow* dan *Safe Softmax*
Jika sebuah *logit* bernilai $z_j = 1000$, maka $e^{1000}$ melampaui batas representasi FP32 ($\approx 3{,}4 \times 10^{38}$, batas eksponen $\approx 88{,}7$) maupun FP16 (batas eksponen $\approx 11{,}0$), menghasilkan `Inf` dan berujung pada `NaN` (`Inf / Inf`).

Solusinya adalah memanfaatkan sifat *shift invariance* dengan memilih konstanta penggeser $c = \max_m z_m$:
$$\text{softmax}(z_i) = \frac{\exp(z_i - z_{\max})}{\sum_{j=1}^n \exp(z_j - z_{\max})}$$
Karena $z_j - z_{\max} \le 0$ untuk semua $j$:
- Nilai eksponensial terbesar selalu $\exp(0) = 1$.
- Tidak mungkin terjadi *overflow*.
- Penyebutnya dijamin $\ge 1$, sehingga tidak mungkin terjadi pembagian dengan nol.

### 4.3 *Temperature Scaling* ($\tau$)
Dengan membagi *logits* oleh parameter suhu $\tau > 0$ sebelum *softmax*, kita dapat mengontrol ketajaman (*entropy*) distribusi:
- **$\tau \to 0^+$ (suhu rendah):** Distribusi semakin tajam dan mendekati *one-hot* (`argmax`), model menjadi lebih deterministik/yakin.
- **$\tau = 1$:** *Softmax* standar.
- **$\tau > 1$ (suhu tinggi):** Distribusi semakin rata (*uniform*), meningkatkan keragaman saat *sampling* token pada LLM.

### 4.4 *Online Softmax* dan *FlashAttention*
*Safe softmax* konvensional membutuhkan 3 kali pembacaan memori (*3-pass*): (1) mencari $z_{\max}$, (2) menghitung jumlah eksponensial, dan (3) membagi tiap elemen. Pada sekuens panjang ($n$ besar), akses berulang ke memori HBM GPU sangat lambat. **Online Softmax** (Milakov & Gimelshein, 2018) menghitung $z_{\max}$ dan penyebut eksponensial secara inkremental dalam satu lintasan (*single-pass* / *tiled*), yang menjadi fondasi efisiensi memori $O(n)$ pada **FlashAttention**.

---

## 5. Formulasi Matematika dan Persamaan

### 5.1 Definisi Standar *Softmax*
Untuk vektor $\mathbf{z} = [z_1, z_2, \dots, z_n]^\top \in \mathbb{R}^n$:

$$\text{softmax}(\mathbf{z})_i = \frac{\exp(z_i)}{\sum_{j=1}^{n} \exp(z_j)}, \quad \text{untuk } i = 1, \dots, n$$

- **Cara membaca:** "Probabilitas softmax untuk elemen ke-$i$ sama dengan eksponensial dari $z_i$ dibagi dengan jumlah eksponensial seluruh elemen $z_j$ dari $j=1$ hingga $n$."

### 5.2 *Safe Softmax* dan *Temperature Scaling*

$$\text{softmax}_\tau(\mathbf{z})_i = \frac{\exp\left(\frac{z_i - z_{\max}}{\tau}\right)}{\sum_{j=1}^{n} \exp\left(\frac{z_j - z_{\max}}{\tau}\right)}, \quad z_{\max} = \max_{1 \le m \le n} z_m, \quad \tau > 0$$

- **Bukti *Shift Invariance*:**
  $$\frac{\exp(z_i - c)}{\sum_{j=1}^n \exp(z_j - c)} = \frac{e^{-c} \exp(z_i)}{e^{-c} \sum_{j=1}^n \exp(z_j)} = \frac{\exp(z_i)}{\sum_{j=1}^n \exp(z_j)}$$

### 5.3 Turunan Parsial (Matriks Jacobian) untuk *Backpropagation*
Misalkan $p_i = \text{softmax}(\mathbf{z})_i$. Turunan parsial $p_i$ terhadap $z_k$ memiliki dua kasus:

$$\frac{\partial p_i}{\partial z_k} = \begin{cases} p_i (1 - p_i), & \text{jika } i = k \\ -p_i p_k, & \text{jika } i \neq k \end{cases} \quad \Longleftrightarrow \quad \frac{\partial p_i}{\partial z_k} = p_i (\delta_{ik} - p_k)$$

di mana $\delta_{ik}$ adalah *Kronecker delta* ($1$ jika $i=k$, $0$ jika $i \neq k$).

**Intuisi Saturasi Gradien:** Perhatikan faktor pengali $p_i (1 - p_i)$ dan $-p_i p_k$. Apabila satu elemen mendominasi ($p_i \to 1$ dan $p_k \to 0$), maka $1 - p_i \to 0$ dan $p_i p_k \to 0$. Akibatnya **seluruh elemen matriks Jacobian mendekati nol**—inilah bukti matematis mengapa *logits* yang terlalu besar (tanpa *scaling* $\frac{1}{\sqrt{d_k}}$) menyebabkan *vanishing gradient*.

### Tabel Simbol

| Simbol | Makna / Deskripsi | Domain / Dimensi |
| :--- | :--- | :--- |
| $\mathbf{z}$ ($z_i$) | Vektor skor mentah (*logits*) | $\mathbb{R}^n$ ($z_i \in \mathbb{R}$) |
| $p_i$ ($\alpha_{ij}$) | Probabilitas keluaran *softmax* | $(0, 1)$, dengan $\sum_i p_i = 1$ |
| $z_{\max}$ | Nilai maksimum dalam vektor $\mathbf{z}$ | $\mathbb{R}$ |
| $\tau$ | Parameter suhu (*temperature*) | Skalar riil $> 0$ |
| $\delta_{ik}$ | *Kronecker delta* ($1$ jika $i=k$, $0$ jika $i \neq k$) | $\{0, 1\}$ |

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Alur Komputasi *Safe Softmax*

```mermaid
flowchart TD
    Z["Input Logits z = (z_1, ..., z_n)"] --> Max["Cari Nilai Maksimum: z_max = max(z)"]
    Z --> Sub["Kurangkan Maksimum: z_shift = z - z_max"]
    Max --> Sub
    Sub --> Exp["Eksponensial: e_i = exp(z_shift_i)"]
    Exp --> Sum["Penjumlahan: S = sum(e_j)"]
    Exp --> Div["Normalisasi: p_i = e_i / S"]
    Sum --> Div
    Div --> Out["Distribusi Probabilitas p (sum = 1)"]
```

**Penjelasan Diagram 6.1:**
Diagram ini menunjukkan urutan operasi *Safe Softmax*. Pengurangan $z_{\max}$ memastikan seluruh argumen $\exp(\cdot)$ bernilai $\le 0$, sehingga hasil eksponensial selalu berada di rentang $(0, 1]$ sebelum dijumlahkan menjadi penyebut $S$ dan dinormalisasi menjadi vektor probabilitas $\mathbf{p}$.

### 6.2 Pengaruh *Temperature* ($\tau$) terhadap Ketajaman Distribusi

```mermaid
flowchart LR
    Logits["Logits z = (2.0, 1.0, -1.0)"] --> TLow["tau = 0.5 (Tajam / Yakin)"]
    Logits --> TMid["tau = 1.0 (Standar)"]
    Logits --> THigh["tau = 2.0 (Landai / Beragam)"]

    TLow --> PLow["p = (0.8789, 0.1189, 0.0022)"]
    TMid --> PMid["p = (0.7054, 0.2595, 0.0351)"]
    THigh --> PHigh["p = (0.5465, 0.3315, 0.1220)"]
```

**Penjelasan Diagram 6.2:**
Untuk *logits* yang identik, memperkecil $\tau$ memperkuat dominasi elemen terbesar ($87{,}89\%$), sedangkan memperbesar $\tau$ meratakan peluang ke elemen-elemen lain sehingga entropi distribusi meningkat.

---

## 7. Contoh Numerik dan Ilustrasi Praktis

### Contoh 1: *Safe Softmax* untuk Menghindari *Overflow*
Misalkan sebuah vektor *logits* memiliki nilai besar: $\mathbf{z}_{\text{besar}} = [1000{,}0; \; 1001{,}0; \; 999{,}0]$.
Jika langsung dihitung $\exp(1000)$, komputer akan menghasilkan `Inf` (*overflow*).

1. **Cari $z_{\max}$:** $z_{\max} = \max(1000{,}0; \; 1001{,}0; \; 999{,}0) = 1001{,}0$.
2. **Geser nilai ($\mathbf{z} - z_{\max}$):**
   $$\mathbf{z}_{\text{shift}} = [1000{,}0 - 1001{,}0; \; 1001{,}0 - 1001{,}0; \; 999{,}0 - 1001{,}0] = [-1{,}0; \; 0{,}0; \; -2{,}0]$$
3. **Hitung $\exp(\mathbf{z}_{\text{shift}})$:**
   - $\exp(-1{,}0) \approx 0{,}3679$
   - $\exp(0{,}0) = 1{,}0000$
   - $\exp(-2{,}0) \approx 0{,}1353$
4. **Hitung jumlah penyebut:**
   $$S = 0{,}3679 + 1{,}0000 + 0{,}1353 = 1{,}5032$$
5. **Bagi dengan $S$:**
   - $p_1 = \frac{0{,}3679}{1{,}5032} \approx 0{,}2447$
   - $p_2 = \frac{1{,}0000}{1{,}5032} \approx 0{,}6652$
   - $p_3 = \frac{0{,}1353}{1{,}5032} \approx 0{,}0900$

Hasil akhir $\mathbf{p} \approx [0{,}2447; \; 0{,}6652; \; 0{,}0900]$ dengan jumlah $0{,}2447 + 0{,}6652 + 0{,}0900 = 0{,}9999 \approx 1{,}0$, sepenuhnya bebas *overflow*.

### Contoh 2: Efek *Temperature Scaling* pada $\mathbf{z} = [2{,}0; \; 1{,}0; \; -1{,}0]$
- **$\tau = 1{,}0$ (Standar):**  
  $e^{2} \approx 7{,}3891, \; e^{1} \approx 2{,}7183, \; e^{-1} \approx 0{,}3679$ (jumlah $= 10{,}4753$).  
  $\mathbf{p} \approx [0{,}7054; \; 0{,}2595; \; 0{,}0351]$.
- **$\tau = 0{,}5$ ($\mathbf{z}/\tau = [4{,}0; \; 2{,}0; \; -2{,}0]$):**  
  $\mathbf{p} \approx [0{,}8789; \; 0{,}1189; \; 0{,}0022]$ — jauh lebih fokus pada elemen pertama.
- **$\tau = 2{,}0$ ($\mathbf{z}/\tau = [1{,}0; \; 0{,}5; \; -0{,}5]$):**  
  $\mathbf{p} \approx [0{,}5465; \; 0{,}3315; \; 0{,}1220]$ — distribusi lebih merata.

---

## 8. Ringkasan dan Poin-Poin Penting

1. **Normalisasi Probabilitas:** *Softmax* mengubah vektor *logits* riil menjadi distribusi probabilitas $(0, 1)$ yang berjumlah tepat $1$.
2. **Terdiferensiasi:** Berbeda dari `argmax`, *softmax* memiliki turunan yang halus sehingga kompatibel dengan *backpropagation*.
3. **Shift Invariance & Safe Softmax:** Mengurangkan $z_{\max}$ sebelum eksponensial tidak mengubah hasil matematis, namun mutlak diperlukan untuk mencegah *numerical overflow* pada GPU.
4. **Saturasi Gradien:** Jika perbedaan antar-*logits* terlalu ekstrem, distribusi mendekati *one-hot* dan Jacobiannya mendekati nol—alasan utama perlunya penskalaan $\frac{1}{\sqrt{d_k}}$ di *attention*.
5. **Kontrol Entropi:** Parameter suhu $\tau$ mengatur keseimbangan antara ketajaman deterministik ($\tau < 1$) dan keragaman eksploratif ($\tau > 1$).

---

## 9. Kartu Referensi Cepat (*Cheatsheet*)

- **Rumus Standar:** $\text{softmax}(\mathbf{z})_i = \frac{\exp(z_i)}{\sum_j \exp(z_j)}$
- **Rumus Stabil (*Safe*):** $\text{softmax}(\mathbf{z})_i = \frac{\exp(z_i - \max(\mathbf{z}))}{\sum_j \exp(z_j - \max(\mathbf{z}))}$
- **Dengan *Temperature*:** $\mathbf{z} \leftarrow \mathbf{z} / \tau$ ($\tau \to 0 \implies \text{argmax}$, $\tau \to \infty \implies \text{uniform}$)
- **Jacobian:** $\frac{\partial p_i}{\partial z_k} = p_i(\delta_{ik} - p_k)$
- **Sumbu di *Attention*:** Diterapkan per baris (`dim=-1`) pada matriks skor $n_q \times n_k$.
- **Interaksi *Masking*:** Input $-\infty \xrightarrow{\exp} 0 \implies p_{\text{masked}} = 0$.

---

## 10. Evaluasi Pemahaman (*Knowledge Assessment*)

1. **(Konseptual)** Mengapa fungsi *softmax* lebih dipilih daripada operasi `argmax` maupun normalisasi linear $\frac{z_i}{\sum_j z_j}$ dalam mekanisme *attention* pada jaringan saraf?
2. **(Analitis - Invariansi)** Buktikan bahwa untuk setiap konstanta $c \in \mathbb{R}$, berlaku $\text{softmax}(\mathbf{z} + c) = \text{softmax}(\mathbf{z})$, lalu jelaskan bagaimana sifat ini dimanfaatkan dalam *Safe Softmax*!
3. **(Kalkulus / Gradien)** Diketahui $\mathbf{p} = \text{softmax}(\mathbf{z}) = [0{,}5; \; 0{,}5]$. Hitunglah nilai turunan parsial $\frac{\partial p_1}{\partial z_1}$ dan $\frac{\partial p_1}{\partial z_2}$!
4. **(Numerik)** Hitunglah hasil *Safe Softmax* untuk vektor $\mathbf{z} = [500; \; 500; \; 498]$! *(Petunjuk: $e^{-2} \approx 0{,}1353$)*
5. **(Terapan - LLM)** Saat melakukan *decoding* pada LLM dengan *temperature* $\tau = 0{,}1$ vs $\tau = 1{,}5$, manakah yang menghasilkan teks lebih bervariasi dan berisiko tinggi melenceng secara faktual, dan mengapa secara matematis?

---

## 11. Kunci Jawaban dan Penjelasan

1. **Jawaban Soal 1:**
   `argmax` tidak terdiferensiasi (*non-differentiable*), sehingga gradien tidak dapat mengalir selama *backpropagation*. Normalisasi linear $\frac{z_i}{\sum_j z_j}$ gagal apabila terdapat elemen negatif (menghasilkan bobot negatif) atau jumlah elemen nol (pembagian dengan nol). *Softmax* menyelesaikan keduanya dengan memetakan seluruh bilangan riil ke nilai positif $(0, 1)$ yang berjumlah $1$ serta terdiferensiasi secara halus.

2. **Jawaban Soal 2:**
   $$\text{softmax}(\mathbf{z} + c)_i = \frac{\exp(z_i + c)}{\sum_{j=1}^n \exp(z_j + c)} = \frac{e^c \exp(z_i)}{e^c \sum_{j=1}^n \exp(z_j)} = \frac{\exp(z_i)}{\sum_{j=1}^n \exp(z_j)} = \text{softmax}(\mathbf{z})_i$$
   Dalam *Safe Softmax*, kita memilih $c = -\max_m z_m$. Dengan demikian, elemen terbesar menjadi $0$ ($\exp(0) = 1$) dan elemen lainnya $\le 0$ ($\exp(\cdot) \in (0, 1]$), sehingga mustahil terjadi *numerical overflow*.

3. **Jawaban Soal 3:**
   Menggunakan rumus Jacobian $\frac{\partial p_i}{\partial z_k} = p_i (\delta_{ik} - p_k)$ dengan $p_1 = 0{,}5$ dan $p_2 = 0{,}5$:
   - Untuk $i = k = 1$: $\frac{\partial p_1}{\partial z_1} = p_1 (1 - p_1) = 0{,}5 (1 - 0{,}5) = 0{,}25$.
   - Untuk $i = 1, k = 2$: $\frac{\partial p_1}{\partial z_2} = -p_1 p_2 = -(0{,}5)(0{,}5) = -0{,}25$.

4. **Jawaban Soal 4:**
   - $z_{\max} = 500$.
   - Vektor tergeser: $\mathbf{z}_{\text{shift}} = [500 - 500; \; 500 - 500; \; 498 - 500] = [0; \; 0; \; -2]$.
   - Eksponensial: $\exp(0) = 1$, $\exp(0) = 1$, $\exp(-2) \approx 0{,}1353$.
   - Jumlah: $S = 1 + 1 + 0{,}1353 = 2{,}1353$.
   - Probabilitas:
     - $p_1 = \frac{1}{2{,}1353} \approx 0{,}4683$
     - $p_2 = \frac{1}{2{,}1353} \approx 0{,}4683$
     - $p_3 = \frac{0{,}1353}{2{,}1353} \approx 0{,}0634$

5. **Jawaban Soal 5:**
   $\tau = 1{,}5$ menghasilkan teks yang lebih bervariasi namun lebih berisiko melenceng/halusinasi. Secara matematis, membagi *logits* dengan $\tau > 1$ memperkecil selisih antar-*logits*, sehingga fungsi eksponensial pada *softmax* tidak lagi terlalu menekankan token berprobabilitas tertinggi dan menaikkan peluang terpilihnya token-token berekor panjang (*long-tail tokens*) saat *sampling*.

---

## 12. Referensi

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS, 30. Sumber lokal: `raw/papers/arXiv-1706.03762v7/ms.tex`.
2. Bridle, J. S. (1990). *Probabilistic Interpretation of Feedforward Classification Network Outputs, with Relationships to Statistical Pattern Recognition*. Neurocomputing, NATO ASI Series.
3. Milakov, M., & Gimelshein, N. (2018). *Online Normalizer Calculation for Softmax*. arXiv:1805.02867.
4. Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. NeurIPS 2022.
