---
id: okf:concept:transformer-llm:transformer-architecture:feed-forward-neural-network:position-wise-feed-forward-network
title: "Position-Wise Feed Forward Network"
description: Materi pembelajaran tentang Position-Wise Feed Forward Network (FFN) pada Transformer, mencakup prasyarat, motivasi, formulasi matematis, contoh numerik, cheatsheet, dan evaluasi.
type: Learning Material
status: draft
confidence: 0.5
tags: [deep-learning, transformer, feed-forward-network, neural-network, position-wise-ffn]
sources:
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: Attention Is All You Need (Vaswani et al., 2017)
  - id: goodfellow2016
    resource: https://www.deeplearningbook.org/contents/mlp.html
    title: Deep Learning, Bab 6 - Deep Feedforward Networks (Goodfellow, Bengio, Courville, 2016)
  - id: hornik1989
    resource: https://doi.org/10.1016/0893-6080(89)90020-8
    title: Multilayer feedforward networks are universal approximators (Hornik, Stinchcombe, White, 1989)
  - id: hendrycks2016
    resource: https://arxiv.org/abs/1606.08415
    title: Gaussian Error Linear Units (GELUs) (Hendrycks & Gimpel, 2016)
  - id: dauphin2017
    resource: https://arxiv.org/abs/1612.08083
    title: Language Modeling with Gated Convolutional Networks (Dauphin et al., 2017)
  - id: shazeer2020
    resource: https://arxiv.org/abs/2002.05202
    title: GLU Variants Improve Transformer (Shazeer, 2020)
  - id: geva2021
    resource: https://arxiv.org/abs/2012.14913
    title: Transformer Feed-Forward Layers Are Key-Value Memories (Geva et al., 2021)
  - id: touvron2023
    resource: https://arxiv.org/abs/2302.13971
    title: LLaMA - Open and Efficient Foundation Language Models (Touvron et al., 2023)
  - id: fedus2021
    resource: https://arxiv.org/abs/2101.03961
    title: Switch Transformers (Fedus, Zoph, Shazeer, 2021)
  - id: xiong2020
    resource: https://arxiv.org/abs/2002.04745
    title: On Layer Normalization in the Transformer Architecture (Xiong et al., 2020)
  - id: dong2021
    resource: https://arxiv.org/abs/2103.03404
    title: Attention is Not All You Need - Pure Attention Loses Rank Doubly Exponentially with Depth (Dong, Cordonnier, Loukas, 2021)
generated:
  by: claude/sonnet-5.5
  at: "2026-12-21T00:00:00Z"
---


# Position-Wise Feed Forward Network (FFN)

> [!info] Posisi dalam kurikulum
> Materi ini adalah bagian dari bab **Feed Forward Neural Network**. Konsep induk: [Feed Forward Neural Network](feed-forward-neural-network.md). Konsep terkait: [Transformer Block](transformer-block.md), [Self-Attention](self-attention.md). *(Tiga berkas tersebut adalah placeholder yang belum ada di bundle ini.)*

> [!warning] Catatan kepatuhan OKF
> - Dokumen ini memakai frontmatter YAML dengan field `type` (satu-satunya field wajib menurut OKF), serta `description`, `tags` (sebagai list YAML), `sources`, dan `generated`.
> - Tautan antar-konsep memakai **tautan Markdown standar**, bukan `[[WikiLink]]`. Rujukan sekunder untuk OKF 0.3 menyatakan bahwa tautan konsep ditulis sebagai tautan Markdown ke berkas konsep, bukan wiki link.
> - Tidak ada field `verified`: dokumen ini **belum ditinjau manusia** dan berstatus *unverified* menurut konvensi OKF.
> - Teks spesifikasi (`SPEC.md`) tidak dapat dibuka langsung saat penyusunan; aturan di atas diambil dari dokumentasi sekunder yang merujuk OKF 0.3 (final 18 November 2026).

---

## 1. Prasyarat dan Dasar-Dasar

### 1.1 Vektor, matriks, dan perkalian matriks

Representasi sebuah token dalam model bahasa adalah **vektor** $x \in \mathbb{R}^{d}$. Sebuah kalimat dengan $n$ token direpresentasikan sebagai matriks $X \in \mathbb{R}^{n \times d}$, dengan satu baris untuk setiap token. Dalam dokumen ini vektor ditulis sebagai **vektor baris** (row vector), sesuai konvensi makalah Transformer asli[^vaswani2017].

Perkalian $xW$ dengan $x \in \mathbb{R}^{1\times a}$ dan $W \in \mathbb{R}^{a \times b}$ menghasilkan vektor di $\mathbb{R}^{1\times b}$. Elemen ke-$j$ hasilnya adalah $\sum_i x_i W_{ij}$, yaitu hasil kali dalam (dot product) antara $x$ dan kolom ke-$j$ dari $W$.

### 1.2 Transformasi linear dan afin

- **Transformasi linear**: $x \mapsto xW$.
- **Transformasi afin** (affine): $x \mapsto xW + b$, dengan $b$ adalah vektor bias (bias).

Komposisi dua transformasi linear tetap linear: $(xW_1)W_2 = x(W_1W_2)$. Akibatnya, menumpuk lapisan linear tanpa non-linearitas tidak menambah kapasitas ekspresif. Inilah alasan fungsi aktivasi dibutuhkan.

### 1.3 Fungsi aktivasi (activation function)

Fungsi aktivasi $\phi$ adalah fungsi non-linear yang diterapkan elemen demi elemen. Dua yang relevan di sini:

- **ReLU**: $\phi(z) = \max(0, z)$.
- **GELU**: $\phi(z) = z\,\Phi(z)$ (dibahas di Bagian 5).

### 1.4 Multi-Layer Perceptron (MLP) / Feed Forward Network

MLP adalah rangkaian transformasi afin yang diselingi aktivasi non-linear. Informasi mengalir satu arah, dari input ke output, tanpa siklus[^goodfellow2016]. Satu *hidden layer* dengan lebar cukup dan aktivasi non-linear yang sesuai dapat memperkirakan fungsi kontinu pada himpunan kompak dengan ketelitian sembarang (universal approximation)[^hornik1989]. Ini adalah hasil keberadaan (existence result): ia tidak menjamin bahwa lebar yang dibutuhkan kecil atau bahwa pelatihan akan menemukan solusinya.

### 1.5 Transformer secara ringkas

Satu blok Transformer memiliki dua sub-layer[^vaswani2017]:

1. **Multi-head self-attention**: mencampur informasi **antar posisi** (antar token).
2. **Position-wise Feed Forward Network**: memproses **setiap posisi secara terpisah**.

Masing-masing dibungkus **koneksi residual** (residual connection) dan **normalisasi lapisan** (layer normalization). Ukuran vektor yang mengalir antar sub-layer disebut $d_{\text{model}}$ (512 pada model dasar makalah asli).

### 1.6 Hubungan prasyarat dengan topik utama

| Prasyarat | Peran dalam Position-Wise FFN |
|---|---|
| Perkalian matriks | FFN terdiri dari dua perkalian matriks per posisi |
| Transformasi afin | Setiap "lapisan linear" FFN adalah transformasi afin |
| Aktivasi non-linear | Sumber non-linearitas di dalam blok Transformer |
| MLP | FFN adalah MLP dua lapisan |
| Residual + LayerNorm | Membungkus FFN agar pelatihan stabil |

---

## 2. Pernyataan Masalah dan Motivasi

### 2.1 Masalah yang diselesaikan

Self-attention menghitung representasi baru untuk token $i$ sebagai kombinasi berbobot dari vektor-vektor *value* token lain. Untuk bobot atensi yang sudah tetap, operasi ini **linear** terhadap vektor value. Non-linearitas hanya masuk lewat bobot softmax. Karena itu, jika sebuah model hanya menumpuk lapisan atensi, kemampuannya melakukan transformasi non-linear yang kaya per token terbatas. Studi teoretis menunjukkan bahwa atensi murni tanpa koneksi residual dan MLP kehilangan rank representasi secara sangat cepat terhadap kedalaman[^dong2021].

Masalah yang dijawab oleh FFN: **bagaimana memberi setiap token kapasitas komputasi non-linear tambahan setelah informasi antar-token dikumpulkan oleh atensi**.

### 2.2 Mengapa masalah ini ada

Atensi dirancang untuk *routing* informasi (siapa memperhatikan siapa), bukan untuk memproses isi informasi tersebut secara mendalam. Pembagian tugas yang bersih lebih mudah dioptimalkan: atensi mencampur antar posisi, FFN mentransformasi di dalam posisi.

### 2.3 Keterbatasan pendekatan sebelumnya

| Pendekatan | Keterbatasan relevan |
|---|---|
| RNN | Pemrosesan berurutan, sulit diparalelkan sepanjang urutan |
| CNN pada urutan | Jangkauan konteks terbatas oleh ukuran kernel dan kedalaman |
| Atensi tanpa FFN | Transformasi non-linear per token terbatas[^dong2021] |
| MLP yang dipasang pada seluruh urutan sekaligus | Jumlah parameter bergantung pada panjang urutan, tidak dapat menerima panjang bervariasi |

FFN yang berbagi bobot di semua posisi menghindari masalah terakhir: jumlah parameternya tidak bergantung pada $n$.

### 2.4 Signifikansi praktis

FFN dipakai di hampir semua model berbasis Transformer (penerjemahan mesin, model bahasa besar, Vision Transformer, dan lainnya). Ia juga menyumbang **porsi besar parameter** model (lihat Bagian 4.5).

---

## 3. Definisi dan Konsep Inti

> [!note] Definisi
> **Position-wise Feed Forward Network** adalah sub-layer pada blok Transformer yang menerapkan fungsi yang sama, terdiri dari dua transformasi linear dengan satu aktivasi non-linear di antaranya, secara terpisah dan identik pada setiap posisi dalam urutan[^vaswani2017].

Makalah asli menyebutkan bahwa operasi ini dapat dipandang sebagai dua konvolusi dengan ukuran kernel 1[^vaswani2017].

### 3.1 Istilah penting

| Istilah | Arti |
|---|---|
| Position-wise | Fungsi diterapkan pada tiap posisi **secara independen**; tidak ada pertukaran informasi antar posisi |
| $d_{\text{model}}$ | Dimensi input dan output FFN (dan seluruh sub-layer) |
| $d_{ff}$ | Dimensi lapisan tersembunyi (hidden) FFN; 2048 pada model dasar makalah asli |
| Parameter sharing | Bobot $W_1, b_1, W_2, b_2$ sama untuk semua posisi **dalam satu lapisan** |
| Expansion ratio | $d_{ff}/d_{\text{model}}$; bernilai 4 pada model dasar makalah asli |

### 3.2 Kesalahpahaman umum

> [!warning] Hindari salah kaprah berikut
> 1. **"Position-wise berarti memakai informasi posisi."** Salah. Artinya fungsi dihitung per posisi. FFN sendiri tidak mengetahui indeks posisi.
> 2. **"FFN mencampur token."** Salah. Pencampuran antar token hanya dilakukan oleh atensi.
> 3. **"Bobot dibagi di seluruh lapisan."** Salah. Bobot dibagi antar posisi dalam satu lapisan; setiap lapisan Transformer memiliki FFN dengan parameter sendiri[^vaswani2017].
> 4. **"FFN mengompresi representasi."** Pada desain standar, FFN justru **memperlebar** dulu ($d_{\text{model}} \to d_{ff}$), lalu menyempitkan kembali.

---

## 4. Penjelasan Teknis Terperinci

### 4.1 Alur komputasi per posisi

Untuk satu vektor $x \in \mathbb{R}^{1\times d_{\text{model}}}$:

1. **Proyeksi ke atas** (up-projection): $z = xW_1 + b_1 \in \mathbb{R}^{1\times d_{ff}}$.
2. **Aktivasi**: $h = \phi(z)$.
3. **Proyeksi ke bawah** (down-projection): $y = hW_2 + b_2 \in \mathbb{R}^{1\times d_{\text{model}}}$.

```mermaid
flowchart LR
    X["x : d_model"] --> L1["Linear 1: xW1 + b1"]
    L1 --> Z["z : d_ff"]
    Z --> A["Aktivasi ReLU atau GELU"]
    A --> H["h : d_ff"]
    H --> L2["Linear 2: hW2 + b2"]
    L2 --> Y["y : d_model"]
```

**Penjelasan diagram.** Input berdimensi $d_{\text{model}}$ diperlebar menjadi $d_{ff}$, dilewatkan aktivasi elemen-demi-elemen, lalu dikembalikan ke $d_{\text{model}}$ agar dapat dijumlahkan dengan jalur residual yang berdimensi sama.

Ilustrasi teks untuk model dasar:

```text
512 ──(W1: 512x2048)──► 2048 ──(aktivasi)──► 2048 ──(W2: 2048x512)──► 512
```

### 4.2 Posisinya di dalam blok Transformer

```mermaid
flowchart TB
    IN["Input X : n x d_model"] --> MHA["Multi-Head Self-Attention: mencampur antar posisi"]
    IN --> ADD1["Add dan Norm"]
    MHA --> ADD1
    ADD1 --> FFN["Position-wise FFN: per posisi, independen"]
    ADD1 --> ADD2["Add dan Norm"]
    FFN --> ADD2
    ADD2 --> OUT["Output : n x d_model"]
```

**Penjelasan diagram.** Panah dari `IN` ke `ADD1` dan dari `ADD1` ke `ADD2` adalah koneksi residual. Susunan di atas adalah varian *post-LN* seperti pada makalah asli. Varian *pre-LN*, yang menaruh normalisasi sebelum sub-layer, dipelajari antara lain oleh Xiong dkk. karena memengaruhi stabilitas pelatihan[^xiong2020].

### 4.3 Independensi antar posisi

```mermaid
flowchart LR
    subgraph IN_["Input"]
        x1["x_1"]
        x2["x_2"]
        x3["x_3"]
    end
    subgraph F_["FFN dengan bobot yang sama"]
        f1["FFN"]
        f2["FFN"]
        f3["FFN"]
    end
    subgraph OUT_["Output"]
        y1["y_1"]
        y2["y_2"]
        y3["y_3"]
    end
    x1 --> f1 --> y1
    x2 --> f2 --> y2
    x3 --> f3 --> y3
```

**Penjelasan diagram.** Tidak ada panah silang antar baris. Tiga salinan "FFN" adalah satu fungsi yang sama. Secara implementasi, semuanya dihitung sekaligus sebagai perkalian matriks $X W_1$ sehingga sangat cocok untuk GPU.

### 4.4 Varian penting

| Varian | Perubahan | Catatan |
|---|---|---|
| FFN ReLU (asli) | $\max(0, xW_1+b_1)W_2+b_2$ | Makalah Transformer[^vaswani2017] |
| FFN GELU | Aktivasi diganti GELU | GELU diperkenalkan oleh Hendrycks & Gimpel[^hendrycks2016] |
| FFN gated (GLU family) | Tambah jalur gerbang (gate) multiplikatif | GLU berasal dari Dauphin dkk.[^dauphin2017]; penerapan pada FFN Transformer oleh Shazeer[^shazeer2020] |
| SwiGLU | Gate memakai Swish | Dipakai pada LLaMA[^touvron2023] |
| Mixture of Experts (MoE) | FFN diganti beberapa FFN "ahli" dengan router | Contoh: Switch Transformer[^fedus2021] |

### 4.5 Porsi parameter FFN

Misalkan $d_{ff}=4d_{\text{model}}$ dan bias diabaikan. Satu lapisan Transformer memiliki:

- Atensi: empat matriks proyeksi ($W_Q, W_K, W_V, W_O$) berukuran $d\times d$, total $4d^2$.
- FFN: dua matriks, total $2\cdot d\cdot 4d = 8d^2$.

Jadi FFN menyumbang $8d^2/(4d^2+8d^2) = 2/3$ dari parameter per lapisan. Ini hasil turunan aritmetika dari desain standar, bukan klaim universal untuk semua arsitektur.

### 4.6 Interpretasi: memori kunci-nilai (key-value memory)

Secara aljabar, FFN dapat ditulis ulang sebagai jumlah berbobot (lihat Persamaan 7). Geva dkk. mengusulkan bahwa kolom $W_1$ berperan sebagai "kunci" yang mendeteksi pola input dan baris $W_2$ sebagai "nilai" yang berkontribusi pada keluaran[^geva2021].

> [!note] Fakta vs interpretasi
> Penulisan ulang sebagai jumlah berbobot adalah **identitas matematis** (fakta). Klaim bahwa neuron tertentu "menyimpan pengetahuan" adalah **interpretasi empiris** dari makalah tersebut dan masih menjadi bidang penelitian aktif.

### 4.7 Asumsi, kelebihan, dan kekurangan

**Asumsi desain**
- Setiap token cukup diproses sendiri setelah atensi mengumpulkan konteks.
- Satu fungsi yang sama berlaku untuk semua posisi.

**Kelebihan**
- Sederhana, mudah diparalelkan, jumlah parameter tidak bergantung pada panjang urutan.
- Memberi non-linearitas dan kapasitas besar per token.

**Kekurangan**
- Biaya komputasi dan parameter besar (Bagian 4.5).
- Semua token memakai seluruh neuron (*dense*); MoE dikembangkan untuk mengatasi hal ini[^fedus2021].

### 4.8 Contoh aplikasi

Model penerjemahan mesin (Transformer asli), model bahasa besar (LLaMA memakai varian SwiGLU[^touvron2023]), dan Vision Transformer, di mana "posisi" berarti patch gambar.

---

## 5. Formulasi Matematis dan Persamaan

### 5.1 Tabel simbol

| Simbol | Arti | Dimensi |
|---|---|---|
| $n$ | Panjang urutan (jumlah token) | skalar |
| $d_{\text{model}}$ | Dimensi model | skalar |
| $d_{ff}$ | Dimensi hidden FFN | skalar |
| $x$ | Vektor input satu posisi | $1\times d_{\text{model}}$ |
| $X$ | Matriks input seluruh posisi | $n\times d_{\text{model}}$ |
| $W_1$ | Bobot lapisan 1 | $d_{\text{model}}\times d_{ff}$ |
| $b_1$ | Bias lapisan 1 | $1\times d_{ff}$ |
| $W_2$ | Bobot lapisan 2 | $d_{ff}\times d_{\text{model}}$ |
| $b_2$ | Bias lapisan 2 | $1\times d_{\text{model}}$ |
| $\phi$ | Fungsi aktivasi (elemen demi elemen) | - |
| $\mathbf{1}$ | Vektor kolom berisi satu | $n\times 1$ |
| $P$ | Matriks permutasi | $n\times n$ |

### 5.2 Persamaan 1: FFN untuk satu posisi

$$
\operatorname{FFN}(x) = \max(0,\; xW_1 + b_1)\,W_2 + b_2
$$

- **Simbol**: lihat tabel di atas; $\max(0,\cdot)$ adalah ReLU yang diterapkan per elemen.
- **Cara membaca**: "FFN dari $x$ sama dengan: kalikan $x$ dengan $W_1$ lalu tambah $b_1$; ambil bagian positifnya; kalikan hasilnya dengan $W_2$ lalu tambah $b_2$."
- **Intuisi**: setiap dari $d_{ff}$ neuron hidden menghitung skor $x\cdot w_j + b_{1,j}$ untuk suatu pola. ReLU hanya meneruskan pola yang "menyala". Lapisan kedua menggabungkan neuron aktif menjadi vektor keluaran.
- **Hubungan matematis**: keluaran adalah fungsi *piecewise-linear* dari $x$ karena ReLU. Selama himpunan neuron aktif tetap, fungsinya linear.
- **Asumsi/kondisi**: $x$ vektor baris berdimensi $d_{\text{model}}$; $W_1, W_2$ sama untuk semua posisi dalam lapisan yang sama.
- **Peran**: ini adalah definisi inti dari makalah asli[^vaswani2017].

### 5.3 Persamaan 2: bentuk matriks untuk seluruh urutan

$$
\operatorname{FFN}(X) = \phi\!\left(XW_1 + \mathbf{1}b_1\right)W_2 + \mathbf{1}b_2
$$

- **Cara membaca**: "Kalikan seluruh matriks $X$ dengan $W_1$, tambahkan bias yang sama ke setiap baris, aktifkan, kalikan $W_2$, tambahkan bias."
- **Intuisi**: ini hanya Persamaan 1 yang diterapkan ke semua baris sekaligus. $\mathbf{1}b_1$ adalah notasi *broadcasting*.
- **Peran**: bentuk inilah yang diimplementasikan di perangkat keras. Dua perkalian matriks besar menggantikan $n$ perhitungan kecil.

### 5.4 Persamaan 3: independensi per posisi dan ekuivarians permutasi

$$
Y_{i,:} = \operatorname{FFN}(X_{i,:}), \qquad \frac{\partial Y_{i,:}}{\partial X_{j,:}} = 0 \;\; \text{untuk } i \neq j
$$

$$
\operatorname{FFN}(PX) = P\,\operatorname{FFN}(X)
$$

- **Cara membaca**: "Baris ke-$i$ keluaran hanya bergantung pada baris ke-$i$ masukan. Menukar urutan baris masukan sama dengan menukar urutan baris keluaran."
- **Intuisi**: FFN buta terhadap urutan. Informasi urutan masuk ke model lewat positional encoding dan atensi, bukan lewat FFN.
- **Asumsi**: tidak ada operasi lintas baris di dalam FFN (benar untuk FFN standar; tidak berlaku bila sebuah modul menambahkan mekanisme lintas-token).
- **Peran**: menegaskan pembagian kerja atensi (antar-token) dan FFN (dalam-token).

### 5.5 Persamaan 4: GELU

$$
\operatorname{GELU}(z) = z\,\Phi(z), \qquad \Phi(z)=\tfrac{1}{2}\left[1+\operatorname{erf}\!\left(\tfrac{z}{\sqrt{2}}\right)\right]
$$

- **Simbol**: $\Phi$ adalah fungsi distribusi kumulatif (CDF) distribusi normal baku; $\operatorname{erf}$ adalah error function.
- **Cara membaca**: "$z$ dikalikan peluang bahwa variabel normal baku bernilai kurang dari $z$."
- **Intuisi**: $z$ diskalakan oleh sebuah "peluang lolos" yang halus. Nilai besar positif hampir lolos penuh, nilai besar negatif hampir nol, dan di sekitar nol transisinya mulus, tidak patah seperti ReLU[^hendrycks2016].
- **Asumsi**: tidak ada; ini fungsi deterministik. Motivasi probabilistiknya adalah interpretasi dari penulis aslinya.
- **Peran**: pilihan aktivasi umum sebagai pengganti ReLU pada banyak model Transformer.

### 5.6 Persamaan 5: FFN bergerbang SwiGLU

$$
\operatorname{FFN}_{\text{SwiGLU}}(x) = \left(\operatorname{Swish}(xW)\odot (xV)\right)W_2, \qquad \operatorname{Swish}(u)=u\,\sigma(u)
$$

- **Simbol**: $W, V \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2\in\mathbb{R}^{d_{ff}\times d_{\text{model}}}$, $\odot$ perkalian elemen demi elemen, $\sigma$ sigmoid. Varian ini tanpa bias, mengikuti Shazeer[^shazeer2020].
- **Cara membaca**: "Hitung dua proyeksi dari $x$; yang pertama diaktifkan Swish dan bertindak sebagai gerbang bagi yang kedua; hasil kalinya diproyeksikan turun."
- **Intuisi**: gerbang memungkinkan model memodulasi tiap fitur secara multiplikatif.
- **Konsekuensi parameter**: ada **tiga** matriks, sehingga untuk menyamakan jumlah parameter dengan FFN dua-matriks berlebar $4d$ digunakan $d_{ff}=\tfrac{2}{3}\cdot 4d$ (dipakai pada LLaMA[^touvron2023]).

### 5.7 Persamaan 6: jumlah parameter dan biaya komputasi

$$
P_{\text{FFN}} = 2\,d_{\text{model}}\,d_{ff} + d_{ff} + d_{\text{model}}
$$

$$
\text{FLOPs per token} \approx 4\,d_{\text{model}}\,d_{ff}
$$

- **Cara membaca**: "Parameter = dua matriks bobot ditambah dua vektor bias."
- **Asumsi FLOPs**: satu *multiply-add* dihitung 2 FLOPs, dua perkalian matriks per token; bias, aktivasi, dan operasi kecil lainnya diabaikan. Ini perkiraan orde pertama, bukan pengukuran presisi.
- **Peran**: dasar untuk membandingkan biaya FFN dengan atensi dan merancang $d_{ff}$.

### 5.8 Persamaan 7: FFN sebagai jumlah berbobot

$$
\operatorname{FFN}(x) = \sum_{j=1}^{d_{ff}} \phi\!\left(x\cdot k_j + b_{1,j}\right) v_j + b_2
$$

dengan $k_j$ adalah kolom ke-$j$ dari $W_1$ dan $v_j$ adalah baris ke-$j$ dari $W_2$.

- **Cara membaca**: "Keluaran adalah jumlah dari $d_{ff}$ vektor $v_j$, masing-masing dikalikan seberapa kuat input cocok dengan pola $k_j$."
- **Intuisi**: ini yang mendasari interpretasi key-value[^geva2021]. Persamaannya identik secara aljabar dengan Persamaan 1; hanya cara membacanya yang berbeda.

### 5.9 Persamaan 8: pembungkus residual dan normalisasi

$$
\text{output} = \operatorname{LayerNorm}\!\left(x + \operatorname{Dropout}\!\left(\operatorname{FFN}(x)\right)\right)
$$

- **Cara membaca**: "Jumlahkan input dengan keluaran FFN yang sudah di-dropout, lalu normalisasi."
- **Asumsi**: urutan *post-LN* seperti makalah asli[^vaswani2017]. Pada pre-LN urutannya berbeda[^xiong2020]. Model dasar makalah asli memakai dropout 0,1.

---

## 6. Diagram dan Penjelasan Visual

Diagram ada di **Bagian 4** (alur FFN, posisi di blok Transformer, independensi antar-posisi), ditempatkan dekat penjelasan teksnya. Ringkasan cara membaca:

| Diagram | Pesan utama |
|---|---|
| Alur komputasi per posisi | Dimensi melebar lalu menyempit: $d_{\text{model}}\to d_{ff}\to d_{\text{model}}$ |
| Posisi di blok Transformer | Atensi mencampur antar-token, FFN memproses dalam-token, keduanya dibungkus residual |
| Independensi antar-posisi | Tidak ada aliran informasi antar baris di dalam FFN |

---

## 7. Contoh Numerik dan Ilustrasi Praktis

> [!example] Skenario
> Dimensi sengaja dikecilkan agar dapat dihitung tangan: $d_{\text{model}}=3$, $d_{ff}=4$, $n=2$ token, aktivasi ReLU. Nilai bobot adalah nilai ilustratif, bukan hasil pelatihan.

### 7.1 Data

$$
X=\begin{bmatrix}1&2&-1\\0&1&3\end{bmatrix},\quad
W_1=\begin{bmatrix}1&0&-1&2\\0&1&1&-1\\2&-1&0&1\end{bmatrix},\quad
b_1=\begin{bmatrix}1&0&1&0\end{bmatrix}
$$

$$
W_2=\begin{bmatrix}1&0&2\\-1&1&0\\0&2&1\\1&1&-1\end{bmatrix},\quad
b_2=\begin{bmatrix}0&1&-1\end{bmatrix}
$$

### 7.2 Token 1: $x_1=[1,\,2,\,-1]$

**Langkah 1: $x_1W_1$** (hasil kali dalam dengan tiap kolom $W_1$)

| Kolom | Perhitungan | Hasil |
|---|---|---|
| 1 | $1\cdot1+2\cdot0+(-1)\cdot2$ | $-1$ |
| 2 | $1\cdot0+2\cdot1+(-1)\cdot(-1)$ | $3$ |
| 3 | $1\cdot(-1)+2\cdot1+(-1)\cdot0$ | $1$ |
| 4 | $1\cdot2+2\cdot(-1)+(-1)\cdot1$ | $-1$ |

Jadi $x_1W_1=[-1,\,3,\,1,\,-1]$.

**Langkah 2: tambah bias.** $z_1=[-1,3,1,-1]+[1,0,1,0]=[0,\,3,\,2,\,-1]$.

**Langkah 3: ReLU.** $h_1=[0,\,3,\,2,\,0]$. Neuron 1 bernilai tepat 0 dan neuron 4 dipotong dari $-1$ menjadi 0.

**Langkah 4: $h_1W_2$**

| Kolom | Perhitungan | Hasil |
|---|---|---|
| 1 | $0\cdot1+3\cdot(-1)+2\cdot0+0\cdot1$ | $-3$ |
| 2 | $0\cdot0+3\cdot1+2\cdot2+0\cdot1$ | $7$ |
| 3 | $0\cdot2+3\cdot0+2\cdot1+0\cdot(-1)$ | $2$ |

**Langkah 5: tambah bias.** $y_1=[-3,7,2]+[0,1,-1]=[-3,\,8,\,1]$.

### 7.3 Token 2: $x_2=[0,\,1,\,3]$

- $x_2W_1=[6,\,-2,\,1,\,2]$ (kolom 1: $0+0+3\cdot2=6$; kolom 2: $0+1-3=-2$; kolom 3: $0+1+0=1$; kolom 4: $0-1+3=2$).
- $z_2=[6,-2,1,2]+[1,0,1,0]=[7,\,-2,\,2,\,2]$.
- $h_2=[7,\,0,\,2,\,2]$.
- $h_2W_2$: kolom 1 $=7-0+0+2=9$; kolom 2 $=0+0+4+2=6$; kolom 3 $=14+0+2-2=14$, jadi $[9,6,14]$.
- $y_2=[9,6,14]+[0,1,-1]=[9,\,7,\,13]$.

### 7.4 Hasil dalam bentuk matriks

$$
Z=\begin{bmatrix}0&3&2&-1\\7&-2&2&2\end{bmatrix},\;
H=\begin{bmatrix}0&3&2&0\\7&0&2&2\end{bmatrix},\;
Y=\begin{bmatrix}-3&8&1\\9&7&13\end{bmatrix}
$$

### 7.5 Interpretasi

1. **Sparsitas ReLU**: pada token 1, dua dari empat neuron hidden mati (nilai 0); pada token 2, satu mati. Setiap token mengaktifkan himpunan neuron yang berbeda walau bobotnya sama. Inilah sumber non-linearitas yang bergantung pada input.
2. **Independensi posisi**: $y_1$ dihitung tanpa pernah menyentuh $x_2$, dan sebaliknya.
3. **Ekuivarians permutasi**: bila baris $X$ ditukar menjadi $[x_2;\,x_1]$, keluarannya adalah $[y_2;\,y_1]=\begin{bmatrix}9&7&13\\-3&8&1\end{bmatrix}$. Nilainya tidak berubah, hanya urutannya.

### 7.6 Perbandingan dengan GELU pada $z_1=[0,3,2,-1]$

Dengan $\Phi(3)\approx0{,}99865$, $\Phi(2)\approx0{,}97725$, $\Phi(-1)\approx0{,}15866$:

| $z$ | ReLU | GELU (hampiran) |
|---|---|---|
| 0 | 0 | 0 |
| 3 | 3 | $\approx 2{,}996$ |
| 2 | 2 | $\approx 1{,}954$ |
| $-1$ | 0 | $\approx -0{,}159$ |

Perbedaan utama muncul pada nilai negatif: ReLU memotong menjadi 0, GELU meneruskan nilai negatif kecil secara halus.

### 7.7 Contoh jumlah parameter (model dasar makalah asli)

Dengan $d_{\text{model}}=512$ dan $d_{ff}=2048$:

- $2\times512\times2048 = 2{,}097{,}152$ parameter bobot.
- Bias: $2048+512=2560$.
- Total: $2{,}099{,}712$ parameter per lapisan FFN.

---

## 8. Ringkasan dan Poin Kunci

- FFN adalah MLP dua lapisan: $\operatorname{FFN}(x)=\phi(xW_1+b_1)W_2+b_2$.
- "Position-wise" berarti dihitung **independen per posisi** dengan **bobot yang sama antar posisi** dalam satu lapisan. Tidak ada pencampuran antar-token.
- Pembagian tugas: **atensi mencampur antar-token, FFN mentransformasi dalam-token**.
- Dimensi melebar ($d_{ff}$, umumnya $4d_{\text{model}}$) lalu menyempit kembali, sehingga cocok dengan koneksi residual.
- FFN menyumbang sekitar dua pertiga parameter per lapisan pada desain standar.
- Varian modern: aktivasi GELU, FFN bergerbang (SwiGLU), dan Mixture of Experts.
- Interpretasi "FFN sebagai memori key-value" bersifat hipotesis empiris, bukan teorema.

---

## 9. Kartu Referensi Cepat (Cheatsheet)

**Definisi.** Position-wise FFN = dua transformasi afin dengan aktivasi di antaranya, diterapkan identik pada tiap posisi.

**Rumus inti**

| Nama | Rumus |
|---|---|
| FFN (ReLU) | $\max(0,xW_1+b_1)W_2+b_2$ |
| Bentuk matriks | $\phi(XW_1+\mathbf{1}b_1)W_2+\mathbf{1}b_2$ |
| GELU | $z\,\Phi(z)$ |
| SwiGLU | $(\operatorname{Swish}(xW)\odot xV)W_2$ |
| Parameter | $2d\,d_{ff}+d_{ff}+d$ |
| FLOPs/token (perkiraan) | $4\,d\,d_{ff}$ |
| Residual | $\operatorname{LayerNorm}(x+\operatorname{Dropout}(\operatorname{FFN}(x)))$ |

**Dimensi**

| Objek | Ukuran |
|---|---|
| $X$ | $n\times d_{\text{model}}$ |
| $W_1$ | $d_{\text{model}}\times d_{ff}$ |
| $W_2$ | $d_{ff}\times d_{\text{model}}$ |
| $b_1, b_2$ | $1\times d_{ff}$, $1\times d_{\text{model}}$ |

**Parameter umum (model dasar makalah asli):** $d_{\text{model}}=512$, $d_{ff}=2048$, dropout 0,1.

**Prinsip dasar**
1. Independen antar posisi, bobot dibagi antar posisi.
2. Bobot berbeda antar lapisan.
3. Atensi = antar-token; FFN = dalam-token.
4. SwiGLU memakai 3 matriks, $d_{ff}\approx\tfrac{2}{3}\cdot4d$ untuk kesetaraan parameter.

**Peringatan**: FFN tidak memuat informasi posisi; ia ekuivarian terhadap permutasi.

---

## 10. Penilaian Pengetahuan

**Soal 1 (konseptual).** Jelaskan arti "position-wise" pada FFN Transformer. Apakah FFN dapat mempertukarkan informasi antara token yang berbeda? Bagaimana dengan bobotnya: apa yang dibagi dan apa yang tidak?

**Soal 2 (numerik).** Hitung jumlah parameter (termasuk bias) satu FFN dengan $d_{\text{model}}=768$ dan $d_{ff}=3072$.

**Soal 3 (numerik).** Diberikan $d_{\text{model}}=2$, $d_{ff}=3$, ReLU, dan
$x=[1,\,-1]$, $W_1=\begin{bmatrix}1&2&-1\\0&1&1\end{bmatrix}$, $b_1=[0,\,-1,\,1]$, $W_2=\begin{bmatrix}2&1\\1&0\\0&3\end{bmatrix}$, $b_2=[0,\,1]$.
Hitung $\operatorname{FFN}(x)$ langkah demi langkah.

**Soal 4 (analitis).** Misalkan sebuah Transformer menghapus FFN dan hanya menyisakan self-attention (dengan residual dan LayerNorm). Mengapa kemampuan model per token berkurang? Mengapa FFN dianggap pelengkap atensi, bukan duplikatnya?

**Soal 5 (numerik-analitis).** Sebuah model memakai $d_{\text{model}}=4096$. FFN dua-matriks standar berlebar $d_{ff}=4d_{\text{model}}$. Jika diganti SwiGLU (tiga matriks, tanpa bias) dengan jumlah parameter bobot yang sama, berapa $d_{ff}$ yang diperlukan? Bila dibulatkan ke kelipatan 256, berapa nilainya?

---

## 11. Jawaban dan Penjelasan Penilaian

### Jawaban Soal 1

"Position-wise" berarti FFN dihitung **terpisah untuk setiap posisi** dalam urutan, dengan fungsi yang sama. FFN **tidak** mempertukarkan informasi antar-token: $\partial Y_{i,:}/\partial X_{j,:}=0$ untuk $i\neq j$. Pertukaran informasi antar-token adalah tugas atensi.

Bobot yang **dibagi**: $W_1,b_1,W_2,b_2$ sama untuk semua posisi **dalam satu lapisan**. Bobot yang **tidak dibagi**: setiap lapisan Transformer memiliki parameter FFN sendiri[^vaswani2017].

### Jawaban Soal 2

$$
P = 2\cdot768\cdot3072 + 3072 + 768
$$

- $768\times3072=2{,}359{,}296$, dikali 2 menjadi $4{,}718{,}592$.
- Bias: $3072+768=3840$.
- **Total: $4{,}722{,}432$ parameter.**

### Jawaban Soal 3

1. $xW_1$: kolom 1 $=1\cdot1+(-1)\cdot0=1$; kolom 2 $=1\cdot2+(-1)\cdot1=1$; kolom 3 $=1\cdot(-1)+(-1)\cdot1=-2$. Jadi $[1,1,-2]$.
2. Tambah $b_1$: $[1,1,-2]+[0,-1,1]=[1,\,0,\,-1]$.
3. ReLU: $h=[1,\,0,\,0]$.
4. $hW_2$: kolom 1 $=1\cdot2+0\cdot1+0\cdot0=2$; kolom 2 $=1\cdot1+0\cdot0+0\cdot3=1$. Jadi $[2,1]$.
5. Tambah $b_2$: $[2,1]+[0,1]=[2,\,2]$.

**$\operatorname{FFN}(x)=[2,\,2]$.** Dua dari tiga neuron hidden tidak aktif, sehingga hanya baris pertama $W_2$ yang berkontribusi (kecuali bias).

### Jawaban Soal 4

Untuk bobot atensi yang tetap, keluaran atensi token $i$ adalah $\sum_j \alpha_{ij}\,(x_jW_V)W_O$, yaitu kombinasi linear dari vektor-vektor token. Non-linearitas hanya masuk lewat bobot softmax $\alpha_{ij}$ (serta LayerNorm), sehingga transformasi non-linear per token menjadi terbatas dan tidak ada komponen yang secara khusus menambah kapasitas per token. Analisis teoretis menunjukkan atensi murni tanpa koneksi residual dan MLP kehilangan rank representasi dengan sangat cepat terhadap kedalaman[^dong2021].

FFN pelengkap karena fungsinya berbeda: atensi **mencampur antar-token**, FFN **memproses nonlinear dalam-token** dengan kapasitas besar (sekitar dua pertiga parameter per lapisan, Bagian 4.5). Catatan: kesimpulannya adalah kapasitas *berkurang*, bukan bahwa model menjadi sepenuhnya linear.

### Jawaban Soal 5

FFN standar: $2\cdot d\cdot4d = 8d^2$ parameter bobot. SwiGLU: $3\cdot d\cdot d_{ff}$. Samakan:

$$
3\,d\,d_{ff}=8d^2 \;\Rightarrow\; d_{ff}=\tfrac{8}{3}d=\tfrac{2}{3}\cdot4d
$$

Untuk $d=4096$: $d_{ff}=\tfrac{8}{3}\cdot4096\approx10{,}922{,}67$. Dibulatkan ke kelipatan 256: $10{,}922{,}67/256\approx42{,}67$, naik ke 43, jadi $43\times256=\mathbf{11{,}008}$. Aturan $\tfrac{2}{3}\cdot4d$ disebut dalam makalah LLaMA[^touvron2023]; nilai 11.008 sesuai konfigurasi publik LLaMA-7B (tidak diverifikasi ulang pada penyusunan ini).

---

## Referensi

[^vaswani2017]: Vaswani, A., dkk. (2017). *Attention Is All You Need*. NeurIPS. https://arxiv.org/abs/1706.03762
[^goodfellow2016]: Goodfellow, I., Bengio, Y., Courville, A. (2016). *Deep Learning*, Bab 6. MIT Press. https://www.deeplearningbook.org/contents/mlp.html
[^hornik1989]: Hornik, K., Stinchcombe, M., White, H. (1989). Multilayer feedforward networks are universal approximators. *Neural Networks*, 2(5). https://doi.org/10.1016/0893-6080(89)90020-8
[^hendrycks2016]: Hendrycks, D., Gimpel, K. (2016). *Gaussian Error Linear Units (GELUs)*. https://arxiv.org/abs/1606.08415
[^dauphin2017]: Dauphin, Y., dkk. (2017). *Language Modeling with Gated Convolutional Networks*. ICML. https://arxiv.org/abs/1612.08083
[^shazeer2020]: Shazeer, N. (2020). *GLU Variants Improve Transformer*. https://arxiv.org/abs/2002.05202
[^geva2021]: Geva, M., dkk. (2021). *Transformer Feed-Forward Layers Are Key-Value Memories*. EMNLP. https://arxiv.org/abs/2012.14913
[^touvron2023]: Touvron, H., dkk. (2023). *LLaMA: Open and Efficient Foundation Language Models*. https://arxiv.org/abs/2302.13971
[^fedus2021]: Fedus, W., Zoph, B., Shazeer, N. (2021). *Switch Transformers*. https://arxiv.org/abs/2101.03961
[^xiong2020]: Xiong, R., dkk. (2020). *On Layer Normalization in the Transformer Architecture*. ICML. https://arxiv.org/abs/2002.04745
[^dong2021]: Dong, Y., Cordonnier, J.-B., Loukas, A. (2021). *Attention is Not All You Need: Pure Attention Loses Rank Doubly Exponentially with Depth*. ICML. https://arxiv.org/abs/2103.03404