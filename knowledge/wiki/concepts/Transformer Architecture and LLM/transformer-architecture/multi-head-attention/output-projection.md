---
id: okf:concept:transformer-llm:transformer-architecture:multi-head-attention:output-projection
type: learning-material
title: Output Projection
description: "Materi pembelajaran mendalam tentang matriks proyeksi output W^O pada Multi-Head Attention: peran, formulasi matematis, dekomposisi per-head, contoh numerik, dan implementasi."
tags:
  - deep-learning
  - transformer
  - multi-head-attention
  - output-projection
  - attention
aliases:
  - "Output Projection"
  - "Output Projection Matrix"
  - "W^O"
language: id
chapter: "Multi-Head Attention"
generated:
  by: "qwen/qwen-max"
  at: 2027-01-01T00:00:00Z
status: stable
---

# Output Projection (Multi-Head Attention)

| Metadata | Nilai |
|---|---|
| **Topik** | Output Projection — matriks $W^O$ |
| **Bab induk** | [Multi-Head Attention](/transformer/multi-head-attention.md) |
| **Arsitektur** | Transformer (Vaswani et al., 2017) |
| **Bahasa** | Bahasa Indonesia (istilah teknis dalam English) |
| **Tanggal penyusunan** | 1 Januari 2027 |
| **Level** | Menengah–lanjut (self-study & referensi teknis) |

> [!info] Catatan Konvensi Dokumen (OKF & Obsidian)
> Dokumen ini adalah **concept document** dalam bundle **Open Knowledge Format (OKF)**. Spesifikasi telah diverifikasi langsung dari repositori resmi ([SPEC.md](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md)) dan panduan beranotasi [okf.md/spec](https://okf.md/spec/) (v0.3; aturan konformitas inti konsisten sejak v0.1/v0.2):
> - **Satu-satunya kunci frontmatter yang wajib adalah `type`** (non-kosong). Kunci `title`, `description`, `tags`, serta keluarga provenance/trust/lifecycle (`generated`, `verified`, `status`, `stale_after`, `sources`) bersifat opsional/rekomendasi.
> - **Tidak ada bagian body yang diwajibkan**; heading konvensional `Examples` dan `Citations` digunakan bila relevan (dipakai di §7 dan bagian akhir dokumen ini).
> - **Cross-linking OKF menggunakan Markdown link standar** (bentuk bundle-relative `/...` direkomendasikan; link ke target yang belum ditulis wajib ditoleransi). Tautan ke bab induk di atas mengikuti konvensi ini.
> - **Batasan yang dinyatakan eksplisit**: (1) field `verified` sengaja tidak diisi — materi ini belum diverifikasi pihak lain, dan ketiadaannya memang bermakna "unverified" menurut spesifikasi; (2) field `sources` tidak diisi di frontmatter karena skema detail per-source tidak sepenuhnya diverifikasi — referensi lengkap dicantumkan di bagian **Citations**; (3) `[[WikiLinks]]` di bawah adalah ekstensi navigasi **Obsidian**, bukan konvensi tautan OKF.
> - Nama file yang disarankan: `output-projection.md` (mis. dalam direktori `transformer/multi-head-attention/`). Jangan gunakan nama tereservasi `index.md` atau `log.md` untuk dokumen konsep ini.

> [!note] Navigasi Vault (Obsidian)
> Materi terkait: [[Multi-Head Attention]] · [[Scaled Dot-Product Attention]] · [[Residual Connection]] · [[Layer Normalization]] · [[Feed-Forward Network]] · [[Transformer]]

---

## 1. Pengetahuan Prasyarat dan Fondasi (Prerequisite Knowledge and Fundamentals)

### 1.1 Vektor, Matriks, dan Perkalian Matriks

Seluruh komputasi attention dinyatakan dalam aljabar linear. Konvensi yang dipakai konsisten di seluruh dokumen ini adalah **row-vector convention**: satu token direpresentasikan sebagai vektor baris $x \in \mathbb{R}^{1 \times d}$, dan sebuah sekuens sebagai matriks $X \in \mathbb{R}^{n \times d}$ dengan $n$ jumlah token. Transformasi linear ditulis sebagai perkalian kanan:

$$
y = xW, \qquad W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}, \quad y \in \mathbb{R}^{1 \times d_{\text{out}}}
$$

Aturan bentuk (shape): $(n \times a)(a \times b) \rightarrow (n \times b)$. Dimensi dalam harus cocok; dimensi luar menentukan hasil. Pemahaman aturan ini krusial karena output projection pada dasarnya adalah satu perkalian matriks dengan bentuk yang sangat spesifik.

### 1.2 Transformasi Linear, Bias, dan Parameter yang Dipelajari

Transformasi linear $y = xW$ memetakan vektor dari satu ruang ke ruang lain; versi affine menambahkan bias: $y = xW + b$. Dalam deep learning, $W$ (dan opsional $b$) adalah **parameter yang dipelajari (learnable parameters)** melalui gradient descent dan backpropagation. Tidak ada fungsi aktivasi pada transformasi ini — ia murni linear. Output projection adalah transformasi semacam ini, dan sifat "murni linear" tersebut sering disalahpahami (lihat §3.3).

### 1.3 Residual Stream dan Dimensi Model $d_{\text{model}}$

Transformer mempertahankan representasi setiap token dalam vektor berdimensi tetap $d_{\text{model}}$ (mis. 512 pada Transformer dasar, 768 pada BERT-base, 12288 pada GPT-3 175B). Aliran representasi ini disebut **residual stream**. Setiap sublayer (attention atau feed-forward) membaca dari dan menulis kembali ke residual stream melalui **residual connection**:

$$
\text{output} = X + \text{Sublayer}(X)
$$

Konsekuensi penting: **keluaran sublayer wajib berdimensi $n \times d_{\text{model}}$** agar penjumlahan residual terdefinisi. Ini adalah salah satu alasan struktural keberadaan output projection (lihat §2). Terkait: [[Residual Connection]], [[Layer Normalization]].

### 1.4 Scaled Dot-Product Attention (Ringkas)

Mekanisme attention menghitung, untuk setiap posisi token, rata-rata berbobot dari vektor **value**:

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

dengan **query** $Q$, **key** $K$, **value** $V$. Bobot attention menentukan *dari mana* informasi diambil. Detail lengkap dibahas pada dokumen terpisah [[Scaled Dot-Product Attention]].

### 1.5 Multi-Head Attention (Ringkas)

Alih-alih satu attention besar, **Multi-Head Attention (MHA)** menjalankan $h$ attention (**head**) secara paralel pada subruang yang diproyeksikan berbeda. Setiap head $i$ memiliki matriks proyeksi input sendiri: $W_i^Q, W_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$ dan $W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$. Umumnya $d_k = d_v = d_{\text{model}}/h$, sehingga total lebar keluaran seluruh head adalah $h \cdot d_v = d_{\text{model}}$ (Vaswani et al., 2017). Keluaran antar-head kemudian **digabung (concatenate)** — dan di titik inilah topik kita, **output projection**, masuk sebagai langkah terakhir.

### 1.6 Istilah Kunci

| Istilah | Arti singkat |
|---|---|
| **Head** | Satu unit attention independen dengan proyeksi $Q, K, V$ sendiri |
| **Concatenation** | Penggabungan vektor/matriks sepanjang dimensi fitur |
| $d_{\text{model}}$ | Dimensi representasi utama (lebar residual stream) |
| $d_v$ | Dimensi value (dan keluaran) per head |
| **Output projection** | Transformasi linear $W^O$ setelah concatenation |
| **Position-wise** | Operasi yang sama diterapkan independen di tiap posisi token |

---

## 2. Pernyataan Masalah dan Motivasi (Problem Statement and Motivation)

### 2.1 Masalah yang Ingin Diselesaikan

Setelah $h$ head selesai menghitung, kita memiliki $h$ matriks $\mathrm{head}_i \in \mathbb{R}^{n \times d_v}$ — masing-masing hidup dalam **subruang representasi yang berbeda dan independen**. Pertanyaan desainnya: *bagaimana menggabungkan hasil-hasil ini menjadi satu keluaran berdimensi $d_{\text{model}}$ yang koheren dan siap ditulis ke residual stream?*

Jawaban naif — concatenation saja — memiliki keterbatasan mendasar:

1. **Concatenation bukan komputasi.** Ia hanya operasi penataan ulang (bookkeeping): nol parameter, nol interaksi. Blok milik head 1 tidak dapat memengaruhi blok milik head 2 pada saat penulisan hasil.
2. **Tidak ada pencampuran antar-head (cross-head mixing).** Setiap dimensi keluaran hanya berasal dari tepat satu head. Padahal kekuatan MHA justru terletak pada *kombinasi* berbagai pola attention (sintaksis, semantik, posisi, coreference, dsb.).
3. **Alokasi slot yang kaku.** Tanpa proyeksi keluaran, head $i$ selamanya "terkurung" menulis ke slot dimensi $[(i-1)d_v + 1, \, i\,d_v]$ pada residual stream. Basis keluaran tiap head bersifat arbitrer; tidak ada mekanisme yang mempelajari *arah* mana dalam ruang representasi yang sebaiknya ditulis oleh tiap head.
4. **Kebutuhan penyelarasan dimensi.** Jika $h \cdot d_v \neq d_{\text{model}}$ (konfigurasi yang sah secara arsitektural), concatenation bahkan tidak menghasilkan dimensi yang benar untuk residual connection. Diperlukan pemetaan eksplisit kembali ke $d_{\text{model}}$.

### 2.2 Mengapa Pendekatan Konvensional Tidak Memadai

- **Tanpa proyeksi (ekuivalen $W^O = I$)**: pencampuran baru bisa terjadi di layer berikutnya, sehingga model "membuang" kedalaman untuk pekerjaan yang bisa diselesaikan satu perkalian matriks; jalur identitas residual juga terus membawa struktur blok yang tak tercampur.
- **Menjumlahkan head tanpa proyeksi per-head**: menuntut $d_v = d_{\text{model}}$ (mahal) dan memaksa semua head menulis ke arah yang sama persis — menghilangkan kebebasan tiap head memilih arah tulisannya sendiri.
- **Mengandalkan Feed-Forward Network (FFN) untuk mencampur**: FFN adalah sublayer terpisah dengan residual sendiri; sublayer attention tetap harus mengembalikan hasilnya dalam "koordinat bersama" residual stream terlebih dahulu.

### 2.3 Signifikansi Praktis

Output projection hadir di **setiap blok setiap Transformer**: BERT, GPT, T5, Vision Transformer, hingga LLM modern. Ia menyumbang $\pm 25\%$ parameter sublayer attention, menjadi target umum **pruning** (Michel et al., 2019), **adapter LoRA** (Hu et al., 2021), dan analisis **interpretability** — dekomposisi per-head dari $W^O$ adalah fondasi kerangka "transformer circuits" (Elhage et al., 2021).

> [!tip] Analogi
> Bayangkan $h$ analis, masing-masing menulis laporan pendek dalam format dan satuan sendiri (head outputs). **Concatenation** hanya menjilid laporan-laporan itu berdampingan. **Output projection** adalah editor yang menerjemahkan setiap laporan ke bahasa bersama dan merangkumnya menjadi satu memo terpadu — hanya memo inilah yang dibaca semua pihak (residual stream).

---

## 3. Definisi dan Konsep Inti (Definitions and Core Concepts)

### 3.1 Definisi Formal

> **Output Projection** adalah transformasi linear yang dapat dipelajari, direpresentasikan oleh matriks $W^O \in \mathbb{R}^{(h \cdot d_v) \times d_{\text{model}}}$, yang diterapkan pada hasil concatenation seluruh head Multi-Head Attention untuk (a) mencampurkan informasi antar-head dan (b) memetakan hasilnya kembali ke dimensi residual stream $d_{\text{model}}$.

Formulasi kanonik dari paper asli (Vaswani et al., 2017):

$$
\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}(\mathrm{head}_1, \ldots, \mathrm{head}_h)\, W^O
$$

### 3.2 Terminologi dan Konsep Terkait

| Konsep | Definisi | Hubungan dengan output projection |
|---|---|---|
| **Input projection** ($W_i^Q, W_i^K, W_i^V$) | Proyeksi per-head *sebelum* attention | Berbeda tahap & arah: memetakan $d_{\text{model}} \to d_k/d_v$; $W^O$ memetakan $h d_v \to d_{\text{model}}$ |
| **Concatenation** | Penggabungan keluaran head sepanjang dimensi fitur | Operand (input) dari $W^O$ |
| **Output matrix per-head** ($W_i^O$) | Blok baris ke-$i$ dari $W^O$, berukuran $d_v \times d_{\text{model}}$ | Pandangan ekuivalen: kontribusi aditif tiap head (§4.4) |
| **OV circuit** ($W_i^V W_i^O$) | Komposisi proyeksi value dan output per head | Menentukan *informasi apa* yang ditulis head ke residual stream |
| **Residual stream** | Representasi bersama berdimensi $d_{\text{model}}$ | Tujuan penulisan hasil $W^O$ |

Nama implementasi di berbagai pustaka (praktis, sering muncul di kode): PyTorch `out_proj`, Hugging Face Llama `o_proj`, BERT `attention.output.dense`, GPT-2 `c_proj` (lihat tabel §4.8).

### 3.3 Konsep yang Sering Disalahpahami

> [!warning] Miskonsepsi Umum
> 1. **"Projection" di sini bukan proyeksi idempoten dalam aljabar linear.** Proyeksi matematis sejati memenuhi $P^2 = P$ (mis. proyeksi ortogonal). $W^O$ adalah *general linear map* — istilah "projection" dipakai dalam pengertian machine learning (pemetaan linear antar-ruang), tanpa sifat idempoten maupun ortogonalitas.
> 2. **$W^O \neq W_i^V$.** Keduanya berbeda tahap, bentuk, dan fungsi: $W_i^V$ menyiapkan value *sebelum* attention; $W^O$ memproses hasil attention *setelah* concatenation.
> 3. **Bukan sekadar reshape/permute.** Concat memang tanpa parameter, tetapi $W^O$ punya $h d_v \cdot d_{\text{model}}$ parameter yang dilatih.
> 4. **Bukan normalisasi atau softmax.** Tidak ada fungsi aktivasi; transformasinya murni linear (bias opsional).
> 5. **Dibagikan antar-posisi, bukan antar-layer.** Satu $W^O$ yang sama diterapkan pada semua token dalam satu layer; setiap layer memiliki $W^O$ sendiri.

---

## 4. Penjelasan Teknis Mendalam (Detailed Technical Explanation)

### 4.1 Posisi dalam Pipeline Multi-Head Attention

Urutan komputasi lengkap untuk input $X \in \mathbb{R}^{n \times d_{\text{model}}}$:

| Langkah | Operasi | Bentuk keluaran |
|---|---|---|
| 1. Proyeksi input per head $i$ | $Q_i = XW_i^Q$, $K_i = XW_i^K$, $V_i = XW_i^V$ | $n \times d_k$, $n \times d_k$, $n \times d_v$ |
| 2. Attention per head | $A_i = \mathrm{softmax}(Q_i K_i^\top / \sqrt{d_k})$; $\mathrm{head}_i = A_i V_i$ | $n \times n$; $n \times d_v$ |
| 3. Concatenation | $C = \mathrm{Concat}(\mathrm{head}_1, \ldots, \mathrm{head}_h)$ | $n \times (h \cdot d_v)$ |
| **4. Output projection** | $Y = C\,W^O$ | $n \times d_{\text{model}}$ |
| 5. Residual + normalisasi | $X + Y$, lalu LayerNorm (post-LN) atau varian pre-LN | $n \times d_{\text{model}}$ |

Langkah 4 adalah satu-satunya titik dalam sublayer attention di mana informasi **antar-head berinteraksi**.

### 4.2 Mekanika Concatenation

Concatenation menyusun keluaran head berdampingan sepanjang dimensi fitur. Untuk satu token:

$$
c = [\,\underbrace{c_1, \ldots, c_{d_v}}_{\text{head } 1}, \underbrace{c_{d_v+1}, \ldots, c_{2d_v}}_{\text{head } 2}, \ldots, \underbrace{c_{(h-1)d_v+1}, \ldots, c_{h d_v}}_{\text{head } h}\,]
$$

Urutan blok ini bersifat konvensional namun **harus konsisten** dengan urutan blok baris $W^O$ — model mempelajari korespondensi tersebut selama training.

### 4.3 Pandangan Kolom: Pencampuran Antar-Head

Tinjau satu dimensi keluaran $y_j$ (elemen ke-$j$ dari $y = cW^O$):

$$
y_j = \sum_{k=1}^{h d_v} c_k \, W^O_{k j}
$$

Karena indeks $k$ menjelajahi **seluruh blok semua head**, setiap dimensi keluaran adalah kombinasi linear berbobot dari *seluruh* head. Kolom ke-$j$ dari $W^O$ menentukan "resep pencampuran" untuk dimensi residual ke-$j$. Inilah esensi peran $W^O$: mengubah $h$ laporan terpisah menjadi satu representasi terintegrasi, dengan bobot yang dipelajari dari data.

### 4.4 Pandangan Blok-Baris: Penulisan Aditif per Head

Partisi $W^O$ menjadi $h$ blok baris, $W_i^O \in \mathbb{R}^{d_v \times d_{\text{model}}}$. Dari sifat perkalian matriks blok:

$$
\mathrm{Concat}(\mathrm{head}_1, \ldots, \mathrm{head}_h)\, W^O = \sum_{i=1}^{h} \mathrm{head}_i \, W_i^O
$$

Interpretasi (Elhage et al., 2021): **setiap head secara independen menulis kontribusinya ke residual stream**, dan kontribusi itu dijumlahkan. Konsekuensi penting:

- Head tidak "berkomunikasi" secara eksplisit saat menulis; interaksi terjadi karena semua kontribusi hidup di ruang bersama yang sama.
- **Pruning head $i$ ekuivalen dengan menolkan blok $W_i^O$** — dasar formal dari riset head pruning (Michel et al., 2019).
- Arah tulis head $i$ adalah span kolom-kolom $W_i^O$; head bebas mempelajari *ke arah mana* ia menulis, tidak terikat slot tertentu.

### 4.5 OV Circuit: Apa yang Sebenarnya Ditulis Head

Substitusi $\mathrm{head}_i = A_i X W_i^V$ ke dekomposisi di atas menghasilkan, per posisi token $t$:

$$
y_t = \sum_{i=1}^{h} \sum_{s=1}^{n} \alpha^{(i)}_{t,s}\; x_s \, \underbrace{W_i^V W_i^O}_{\text{OV circuit}}
$$

Dua "sirkuit" head menjadi terpisah secara konseptual:

- **QK circuit** ($W_i^Q (W_i^K)^\top$, melalui pola $A_i$): menentukan *dari posisi mana* informasi diambil.
- **OV circuit** ($M_i = W_i^V W_i^O \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$): menentukan *informasi apa* yang dipindahkan dan *ke arah mana* ia ditulis.

Karena $\mathrm{rank}(M_i) \le d_v$, setiap head hanya dapat menulis melalui pemetaan **low-rank**; namun jumlah $h$ kontribusi dapat mencapai rank total hingga $h \cdot d_v = d_{\text{model}}$. Ini menjelaskan pembagian kerja: banyak head kecil yang terspesialisasi, dijumlahkan menjadi tulisan ber-rank penuh.

### 4.6 Pembelajaran: Aliran Gradien

Dengan $\mathcal{L}$ loss skalar dan $G = \partial \mathcal{L} / \partial Y \in \mathbb{R}^{n \times d_{\text{model}}}$:

$$
\frac{\partial \mathcal{L}}{\partial W^O} = C^\top G, \qquad \frac{\partial \mathcal{L}}{\partial\, \mathrm{head}_i} = G\, (W_i^O)^\top
$$

Gradien ke setiap head "dibagikan" melalui blok $W_i^O$ masing-masing — sehingga $W^O$ juga berperan sebagai jalur pembelajaran yang membentuk spesialisasi head selama training.

### 4.7 Parameter dan Biaya Komputasi

- **Parameter**: $h d_v \cdot d_{\text{model}}$; dengan konfigurasi standar $d_v = d_{\text{model}}/h$ menjadi $d_{\text{model}}^2$ (tambah $d_{\text{model}}$ jika memakai bias). Karena $W^Q, W^K, W^V$ gabungan juga masing-masing $d_{\text{model}}^2$, output projection menyumbang **25% parameter proyeksi attention**.
- **Komputasi**: $n \cdot (h d_v) \cdot d_{\text{model}}$ multiply-accumulate (MACs) per layer; $\pm 2 n\, d_{\text{model}}^2$ FLOPs. Karena position-wise, biayanya linear terhadap panjang sekuens $n$ (tidak seperti skor attention yang kuadratik).

### 4.8 Detail Implementasi Praktis

| Pustaka / model | Nama modul atau bobot |
|---|---|
| PyTorch `nn.MultiheadAttention` | `out_proj` |
| Hugging Face — Llama/Mistral/Qwen | `self_attn.o_proj` |
| Hugging Face — BERT | `attention.output.dense` |
| GPT-2 / GPT-NeoX | `attn.c_proj` |

- **Bias**: formulasi paper asli tanpa bias. PyTorch `nn.MultiheadAttention` memakai bias secara default (`bias=True`); banyak LLM modern (mis. Llama) memakai `bias=False`. Keduanya sah; dampaknya kecil.
- **Konvensi penyimpanan bobot**: `nn.Linear(in, out)` menyimpan `weight` berbentuk $(\text{out} \times \text{in})$ dan menghitung $x W^\top$. Jadi $W^O$ matematis $=$ `out_proj.weight`$^\top$. Penting saat memetakan rumus ke kode (terutama untuk interpretability).
- **Inisialisasi**: GPT-2 menskala inisialisasi proyeksi pada jalur residual (termasuk `c_proj`) dengan faktor $1/\sqrt{N}$ terhadap jumlah layer residual, untuk menjaga variance residual stream (Radford et al., 2019).
- **Varian arsitektur**: Multi-Query Attention (Shazeer, 2019) dan Grouped-Query Attention (Ainslie et al., 2023) mengubah pembagian $K/V$, **bukan** output projection — bentuk $W^O$ tetap $(h d_v) \times d_{\text{model}}$.
- **Efisiensi & adaptasi**: blok $W_i^O$ adalah unit alami untuk head pruning; $W^O$ umum dijadikan target adapter LoRA dalam fine-tuning (Hu et al., 2021).

### 4.9 Asumsi, Kelebihan, dan Keterbatasan

**Asumsi**: row-vector convention; urutan concat konsisten dengan partisi blok; konfigurasi umum $h d_v = d_{\text{model}}$ (tidak wajib); operasi identik di semua posisi.

**Kelebihan**:
- Pencampuran antar-head yang dipelajari dari data; kebebasan arah tulis per head.
- Menjamin kompatibilitas dimensi residual stream secara umum.
- Murah dan sangat paralel (satu GEMM); dapat dianalisis per-blok untuk interpretability dan pruning.

**Keterbatasan**:
- $d_{\text{model}}^2$ parameter per layer — signifikan pada model besar.
- Murni linear: tidak menambah non-linearitas (itu peran FFN); kapasitas ekspresinya terbatas pada kombinasi linear keluaran head.
- Sebagian head (dan blok $W_i^O$-nya) terbukti redundan pada model terlatih — indikasi over-parameterisasi yang menjadi peluang efisiensi.

---

## 5. Formulasi Matematis dan Persamaan (Mathematical Formulations and Equations)

### 5.1 Tabel Simbol Global

| Simbol | Makna | Bentuk / domain |
|---|---|---|
| $n$ | Panjang sekuens (jumlah token) | skalar |
| $d_{\text{model}}$ | Dimensi residual stream | skalar |
| $h$ | Jumlah head | skalar |
| $d_k, d_v$ | Dimensi key/query dan value per head (umumnya $= d_{\text{model}}/h$) | skalar |
| $X$ | Input sublayer | $n \times d_{\text{model}}$ |
| $W_i^Q, W_i^K$ | Proyeksi query/key head $i$ | $d_{\text{model}} \times d_k$ |
| $W_i^V$ | Proyeksi value head $i$ | $d_{\text{model}} \times d_v$ |
| $A_i$ | Pola attention head $i$ (row-stochastic) | $n \times n$ |
| $\alpha^{(i)}_{t,s}$ | Bobot attention head $i$ dari posisi $t$ ke $s$ | skalar $\in [0,1]$ |
| $\mathrm{head}_i$ | Keluaran attention head $i$ | $n \times d_v$ |
| $C$ | Hasil concatenation seluruh head | $n \times (h d_v)$ |
| $W^O$ | **Matriks output projection** | $(h d_v) \times d_{\text{model}}$ |
| $W_i^O$ | Blok baris ke-$i$ dari $W^O$ | $d_v \times d_{\text{model}}$ |
| $Y$ | Keluaran Multi-Head Attention | $n \times d_{\text{model}}$ |
| $b^O$ | Bias opsional output projection | $1 \times d_{\text{model}}$ |

### 5.2 Persamaan (1) — Keluaran per Head

$$
\mathrm{head}_i = \mathrm{Attention}\!\left(X W_i^Q,\; X W_i^K,\; X W_i^V\right) \tag{1}
$$

- **Cara membaca**: "head ke-$i$ adalah attention atas query, key, dan value hasil proyeksi input $X$ dengan matriks proyeksi milik head $i$."
- **Hubungan antar-variabel**: $X$ yang sama diproyeksikan tiga kali per head; tiap head bekerja pada subruang berdimensi kecil.
- **Intuisi**: setiap head "bertanya dengan bahasanya sendiri" ($Q$), "mencocokkan dengan bahasanya sendiri" ($K$), dan "membawa isi versinya sendiri" ($V$).
- **Asumsi**: proyeksi tanpa bias (formulasi asli); masker (causal/padding) boleh diterapkan di dalam attention.
- **Peran**: menyediakan operand bagi concatenation dan $W^O$.

### 5.3 Persamaan (2) — Scaled Dot-Product Attention

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V \tag{2}
$$

- **Cara membaca**: "attention atas $Q, K, V$ sama dengan softmax dari $Q$ kali $K$ transpose dibagi akar $d_k$, dikalikan $V$."
- **Intuisi**: skor kesesuaian query–key dinormalisasi menjadi distribusi probabilitas per baris; keluarannya rata-rata berbobot value. Faktor $1/\sqrt{d_k}$ menstabilkan variance skor saat $d_k$ besar agar softmax tidak jenuh.
- **Asumsi**: softmax per baris; skala mengasumsikan komponen dot product tumbuh $\propto d_k$; dengan causal mask, bobot ke posisi masa depan dinolkan.
- **Peran**: menghasilkan $\mathrm{head}_i$ dan pola $A_i$ yang dipakai Persamaan (5).

### 5.4 Persamaan (3) — Definisi Output Projection (Inti Topik)

$$
\mathrm{MultiHead}(X) = \underbrace{\mathrm{Concat}(\mathrm{head}_1, \ldots, \mathrm{head}_h)}_{C \;\in\; \mathbb{R}^{n \times h d_v}} \; W^O, \qquad W^O \in \mathbb{R}^{h d_v \times d_{\text{model}}} \tag{3}
$$

- **Simbol baru**: $C$ (hasil concat), $W^O$ (matriks output projection) — lihat tabel §5.1.
- **Cara membaca**: "keluaran multi-head sama dengan concatenation head satu sampai head $h$, dikalikan matriks $W$ pangkat $O$."
- **Hubungan antar-variabel**: setiap elemen $Y_{tj} = \sum_{k=1}^{h d_v} C_{tk} W^O_{kj}$ — kombinasi linear seluruh fitur seluruh head untuk token $t$.
- **Intuisi**: tahap integrasi; mengubah $h$ representasi parsial menjadi satu representasi dalam koordinat residual stream.
- **Asumsi/keberlakuan**: bentuk $(h d_v) \times d_{\text{model}}$ selalu berlaku, bahkan bila $h d_v \neq d_{\text{model}}$; tanpa bias pada formulasi asli (bias opsional: $Y = CW^O + \mathbf{1}b^O$).
- **Peran**: persamaan definisi topik ini; penutup pipeline MHA sebelum residual connection.

### 5.5 Persamaan (4) — Dekomposisi Blok-Baris (Ekuivalensi Aditif)

$$
W^O = \begin{bmatrix} W_1^O \\ W_2^O \\ \vdots \\ W_h^O \end{bmatrix}, \qquad \mathrm{MultiHead}(X) = \sum_{i=1}^{h} \mathrm{head}_i \, W_i^O \tag{4}
$$

- **Simbol baru**: $W_i^O \in \mathbb{R}^{d_v \times d_{\text{model}}}$ — blok baris ke-$i$, yaitu baris $[(i-1)d_v+1, \ldots, i\,d_v]$ dari $W^O$.
- **Cara membaca**: "keluaran multi-head sama dengan jumlah, atas semua head, dari keluaran head ke-$i$ dikalikan blok output matriksnya sendiri."
- **Hubungan antar-variabel**: identitas aljabar eksak (perkalian matriks blok), **bukan aproksimasi**; berlaku karena concat menyusun kolom $C$ dalam urutan blok yang sama.
- **Intuisi**: tiap head menulis kontribusi aditif ke residual stream melalui "pena"-nya sendiri $W_i^O$.
- **Asumsi**: partisi blok konsisten dengan urutan concatenation; tanpa bias (bias dapat dianggap kontribusi konstan tambahan).
- **Peran**: fondasi interpretability (OV circuit), head pruning, dan analisis per-head.

### 5.6 Persamaan (5) — Ekspansi per Token dan OV Circuit

$$
y_t = \sum_{i=1}^{h} \sum_{s=1}^{n} \alpha^{(i)}_{t,s}\; x_s\, W_i^V W_i^O, \qquad M_i \triangleq W_i^V W_i^O, \quad \mathrm{rank}(M_i) \le d_v \tag{5}
$$

- **Simbol baru**: $y_t$ (baris ke-$t$ dari $Y$), $x_s$ (baris ke-$s$ dari $X$), $\alpha^{(i)}_{t,s}$ (bobot attention), $M_i$ (OV circuit).
- **Cara membaca**: "representasi keluaran posisi $t$ adalah jumlah atas semua head dan semua posisi sumber $s$, dari bobot attention kali vektor sumber $x_s$ yang dipetakan oleh $W_i^V$ lalu $W_i^O$."
- **Hubungan antar-variabel**:attention ($\alpha$) mengatur *dari mana*; komposisi $M_i$ mengatur *apa dan ke arah mana*. $\sum_s \alpha^{(i)}_{t,s} = 1$ (row-stochastic).
- **Intuisi**: head adalah operator "pindah-informasi" ber-rank rendah: membaca lewat subruang $W_i^V$, menulis lewat subruang $W_i^O$.
- **Asumsi**: satu layer, tanpa bias; dengan causal mask, jumlahan $s$ dibatasi $s \le t$; mengabaikan masker padding.
- **Peran**: jembatan antara mekanika attention dan pandangan residual stream; menjelaskan pembagian kapasitas antar-head.

### 5.7 Persamaan (6) — Jumlah Parameter

$$
P_{W^O} = (h \cdot d_v)\, d_{\text{model}} \;\overset{d_v = d_{\text{model}}/h}{=}\; d_{\text{model}}^2 \quad (+\, d_{\text{model}} \text{ jika bias}) \tag{6}
$$

- **Cara membaca**: "jumlah parameter output projection adalah hasil kali lebar concat dengan dimensi model; pada konfigurasi standar, kuadrat dimensi model."
- **Intuisi**: biaya integrasi sebanding dengan satu proyeksi penuh; seperempat dari total parameter proyeksi attention ($4 d_{\text{model}}^2$ tanpa bias).
- **Asumsi**: bentuk standar $d_v = d_{\text{model}}/h$ untuk kesamaan kedua.
- **Peran**: dasar perencanaan memori/parameter dan analisis efisiensi (pruning, LoRA).

### 5.8 Persamaan (7) — Biaya Komputasi

$$
\mathrm{MACs} = n \cdot (h d_v) \cdot d_{\text{model}}, \qquad \mathrm{FLOPs} \approx 2\, n\, d_{\text{model}}^2 \tag{7}
$$

- **Cara membaca**: "jumlah operasi multiply-accumulate sama dengan panjang sekuens kali lebar concat kali dimensi model; FLOPs kira-kira dua kali lipatnya."
- **Intuisi**: satu perkalian matriks padat (GEMM), position-wise; linear terhadap $n$.
- **Asumsi**: konfigurasi standar; konvensi 1 MAC $= 2$ FLOP; mengabaikan biaya bias.
- **Peran**: estimasi anggaran komputasi per layer.

### 5.9 Persamaan (8) — Gradien (Backpropagation)

$$
\frac{\partial \mathcal{L}}{\partial W^O} = C^\top G, \qquad \frac{\partial \mathcal{L}}{\partial\, \mathrm{head}_i} = G\, (W_i^O)^\top, \qquad G \triangleq \frac{\partial \mathcal{L}}{\partial Y} \tag{8}
$$

- **Simbol baru**: $\mathcal{L}$ (loss skalar), $G$ (gradien terhadap keluaran, $n \times d_{\text{model}}$).
- **Cara membaca**: "gradien terhadap $W^O$ adalah transpose $C$ kali $G$; gradien terhadap head ke-$i$ adalah $G$ kali transpose blok $W_i^O$."
- **Intuisi**: error dari residual stream "dialokasikan" kembali ke tiap head melalui blok outputnya — $W^O$ mengatur kredit pembelajaran antar-head.
- **Asumsi**: aturan rantai standar, row-vector convention, $Y = CW^O$ tanpa bias.
- **Peran**: menjelaskan bagaimana $W^O$ ikut membentuk spesialisasi head selama training.

---

## 6. Diagram dan Penjelasan Visual (Diagrams and Visual Explanations)

### 6.1 Diagram 1 — Pipeline Lengkap Multi-Head Attention

```mermaid
flowchart TD
    X["Input X (n × d_model)"]
    subgraph HEADS["Berjalan paralel untuk i = 1..h"]
        PQ["Q_i = X W_i^Q (n × d_k)"]
        PK["K_i = X W_i^K (n × d_k)"]
        PV["V_i = X W_i^V (n × d_v)"]
        ATT["Scaled Dot-Product Attention<br/>head_i = softmax(Q_i K_i^T / akar d_k) V_i<br/>(n × d_v)"]
        PQ --> ATT
        PK --> ATT
        PV --> ATT
    end
    X --> PQ
    X --> PK
    X --> PV
    ATT --> C["Concat(head_1, ..., head_h)<br/>(n × h·d_v)"]
    C --> WO["OUTPUT PROJECTION<br/>Y = C W^O<br/>W^O: (h·d_v × d_model) → hasil (n × d_model)"]
    WO --> ADD["Residual Add: X + Y"]
    X -.-> ADD
    ADD --> LN["Layer Normalization"]
```

**Penjelasan**: kotak `HEADS` berisi komputasi yang diduplikasi $h$ kali dengan bobot berbeda. Semua keluaran head bertemu di node `C` (concat, tanpa parameter), lalu **satu-satunya node yang mencampur informasi antar-head adalah `WO`**. Garis putus-putus `X -.-> ADD` adalah jalur identitas residual — perhatikan bahwa dimensi $Y$ harus kembali ke $d_{\text{model}}$ agar penjumlahan ini sah; itulah jaminan yang diberikan $W^O$.

### 6.2 Diagram 2 — Dekomposisi Blok-Baris: Penulisan Aditif per Head

```mermaid
flowchart LR
    subgraph CONCAT["Vektor concat c (1 × h·d_v), satu token"]
        H1["head_1 (1 × d_v)"]
        H2["head_2 (1 × d_v)"]
        HH["head_h (1 × d_v)"]
    end
    H1 --> B1["head_1 × W_1^O<br/>blok baris 1..d_v dari W^O"]
    H2 --> B2["head_2 × W_2^O<br/>blok baris d_v+1..2d_v"]
    HH --> BH["head_h × W_h^O<br/>blok baris terakhir"]
    B1 --> S["Penjumlahan semua kontribusi<br/>(1 × d_model)"]
    B2 --> S
    BH --> S
    S --> Y["y: kontribusi MHA<br/>ditulis ke residual stream"]
```

**Penjelasan**: diagram ini memvisualkan Persamaan (4). Jalur kiri-ke-kanan yang terpisah menunjukkan bahwa tiap head hanya menyentuh **blok barisnya sendiri** dari $W^O$; interaksi antar-head terjadi melalui **penjumlahan di ruang bersama** (node `S`), bukan melalui pertukaran langsung. Meniadakan satu head = memutus satu jalur = menolkan satu blok $W_i^O$.

### 6.3 Diagram 3 — OV Circuit: "Dari Mana" vs "Apa"

```mermaid
flowchart LR
    XS["Token sumber x_s (1 × d_model)"] --> WV["W_i^V (d_model × d_v)"]
    WV --> V["value v_s (1 × d_v)"]
    A["Pola attention A_i<br/>bobot alpha_ts: DARI MANA"] -.-> MIX
    V --> MIX["Rata-rata berbobot<br/>sum_s alpha_ts · v_s"]
    MIX --> WO["W_i^O (d_v × d_model)"]
    WO --> RS["Kontribusi head i ke residual stream<br/>posisi t (1 × d_model)"]
```

**Penjelasan**: dua peran terpisah dalam satu head. Jalur atas–tengah (value → rata-rata berbobot → $W_i^O$) adalah **OV circuit**: komposisi $W_i^V W_i^O$ menentukan *informasi apa* yang dipindahkan dan ke arah residual mana ia ditulis. Garis putus-putus dari $A_i$ (hasil QK circuit) hanya mengatur *bobot campuran antar-posisi* — bukan isi informasi. Pemisahan ini adalah alat analisis utama dalam interpretability mekanistik (Elhage et al., 2021).

---

## 7. Examples — Contoh Numerik dan Ilustrasi Praktis

### 7.1 Setup Contoh Mini

Konfigurasi kecil yang dapat dihitung tangan: $d_{\text{model}} = 4$, $h = 2$, $d_k = d_v = 2$. Tinjau **satu token**; misalkan langkah attention (Persamaan 1–2) telah selesai dan menghasilkan:

$$
\mathrm{head}_1 = \begin{bmatrix} 0.50 & -0.20 \end{bmatrix}, \qquad \mathrm{head}_2 = \begin{bmatrix} 0.10 & 0.70 \end{bmatrix}
$$

Matriks output projection (bobot terlatih, tanpa bias):

$$
W^O = \begin{bmatrix}
1.0 & 0.0 & 0.5 & -0.5 \\
0.0 & 1.0 & -1.0 & 0.5 \\
0.5 & 0.5 & 1.0 & 0.0 \\
-0.5 & 1.0 & 0.0 & 1.0
\end{bmatrix}
\begin{matrix} \leftarrow \text{blok } W_1^O \text{ (baris 1–2)} \\ \leftarrow \\ \leftarrow \text{blok } W_2^O \text{ (baris 3–4)} \\ \leftarrow \end{matrix}
$$

### 7.2 Langkah 1 — Concatenation

$$
c = \mathrm{Concat}(\mathrm{head}_1, \mathrm{head}_2) = \begin{bmatrix} 0.50 & -0.20 & 0.10 & 0.70 \end{bmatrix} \in \mathbb{R}^{1 \times 4}
$$

Dua elemen pertama milik head 1; dua berikutnya milik head 2.

### 7.3 Langkah 2 — Perkalian $y = cW^O$ (Per Komponen)

Setiap elemen keluaran adalah dot product $c$ dengan kolom $W^O$ terkait:

$$
\begin{aligned}
y_1 &= (0.50)(1.0) + (-0.20)(0.0) + (0.10)(0.5) + (0.70)(-0.5) \\
    &= 0.50 + 0.00 + 0.05 - 0.35 = \mathbf{0.20} \\[4pt]
y_2 &= (0.50)(0.0) + (-0.20)(1.0) + (0.10)(0.5) + (0.70)(1.0) \\
    &= 0.00 - 0.20 + 0.05 + 0.70 = \mathbf{0.55} \\[4pt]
y_3 &= (0.50)(0.5) + (-0.20)(-1.0) + (0.10)(1.0) + (0.70)(0.0) \\
    &= 0.25 + 0.20 + 0.10 + 0.00 = \mathbf{0.55} \\[4pt]
y_4 &= (0.50)(-0.5) + (-0.20)(0.5) + (0.10)(0.0) + (0.70)(1.0) \\
    &= -0.25 - 0.10 + 0.00 + 0.70 = \mathbf{0.35}
\end{aligned}
$$

$$
\boxed{\,y = \begin{bmatrix} 0.20 & 0.55 & 0.55 & 0.35 \end{bmatrix}\,}
$$

**Interpretasi**: perhatikan $y_1 = 0.20$ — ia menerima kontribusi dari **kedua head** ($0.50$ dari head 1 dan $-0.30$ dari head 2). Tidak ada dimensi keluaran yang "milik" satu head saja; inilah pencampuran antar-head yang tidak mungkin dihasilkan concat sendirian.

### 7.4 Langkah 3 — Verifikasi via Dekomposisi Blok (Persamaan 4)

Kontribusi head 1 (hanya blok baris 1–2):

$$
\mathrm{head}_1 W_1^O = 0.50 \begin{bmatrix} 1.0 & 0.0 & 0.5 & -0.5 \end{bmatrix} + (-0.20)\begin{bmatrix} 0.0 & 1.0 & -1.0 & 0.5 \end{bmatrix} = \begin{bmatrix} 0.50 & -0.20 & 0.45 & -0.35 \end{bmatrix}
$$

Kontribusi head 2 (hanya blok baris 3–4):

$$
\mathrm{head}_2 W_2^O = 0.10 \begin{bmatrix} 0.5 & 0.5 & 1.0 & 0.0 \end{bmatrix} + 0.70 \begin{bmatrix} -0.5 & 1.0 & 0.0 & 1.0 \end{bmatrix} = \begin{bmatrix} -0.30 & 0.75 & 0.10 & 0.70 \end{bmatrix}
$$

Penjumlahan:

$$
\begin{bmatrix} 0.50 & -0.20 & 0.45 & -0.35 \end{bmatrix} + \begin{bmatrix} -0.30 & 0.75 & 0.10 & 0.70 \end{bmatrix} = \begin{bmatrix} 0.20 & 0.55 & 0.55 & 0.35 \end{bmatrix} \checkmark
$$

Hasilnya **identik** dengan §7.3 — konfirmasi numerik ekuivalensi $\mathrm{Concat}(\cdot)W^O = \sum_i \mathrm{head}_i W_i^O$.

### 7.5 Langkah 4 — Penulisan ke Residual Stream

Misalkan representasi token sebelum sublayer adalah $x = \begin{bmatrix} 1.00 & 0.00 & -0.50 & 0.25 \end{bmatrix}$. Residual connection:

$$
x + y = \begin{bmatrix} 1.20 & 0.55 & 0.05 & 0.60 \end{bmatrix}
$$

Dimensi tetap $4 = d_{\text{model}}$: keluaran siap dinormalisasi dan diteruskan ke sublayer berikutnya.

### 7.6 Kontrafaktual: Apa Jika $W^O = I_4$?

Dengan $W^O$ identitas, $y = c = \begin{bmatrix} 0.50 & -0.20 & 0.10 & 0.70 \end{bmatrix}$: dimensi 1–2 **hanya** ditentukan head 1, dimensi 3–4 **hanya** head 2 — selamanya. Bandingkan dengan $W^O$ terlatih di atas, di mana setiap dimensi menggabungkan kedua head. Inilah perbedaan antara "menjilid laporan" dan "mengeditnya menjadi satu memo".

### 7.7 Skala Realistis: Jumlah Parameter dan Komputasi

| Model | $d_{\text{model}}$ | Parameter $W^O$ per layer | Catatan |
|---|---|---|---|
| Transformer base | 512 | $512^2 = 262{,}144$ | 25% dari $4 \times 262{,}144 \approx 1.05$ juta parameter proyeksi attention |
| BERT-base | 768 | $768^2 = 589{,}824$ | Total proyeksi attention per layer (tanpa bias): $2{,}359{,}296$ |
| GPT-3 175B | 12288 | $12288^2 = 150{,}994{,}944 \approx 151$ juta | 96 layer $\Rightarrow \approx 14.5$ miliar parameter hanya untuk output projection (Brown et al., 2020) |

Contoh komputasi (Persamaan 7): $n = 1000$ token, $d_{\text{model}} = 768$ → MACs $= 1000 \times 768 \times 768 = 589{,}824{,}000 \approx 5.9 \times 10^8$, atau $\approx 1.18$ GFLOPs per layer — hanya untuk output projection.

### 7.8 Reproduksi dengan PyTorch

```python
import torch
import torch.nn as nn

# --- Contoh mini §7.3 (W^O matematis: (h*d_v) x d_model) ---
c  = torch.tensor([[0.5, -0.2, 0.1, 0.7]])          # hasil concat, 1 x 4
WO = torch.tensor([[ 1.0, 0.0,  0.5, -0.5],
                   [ 0.0, 1.0, -1.0,  0.5],
                   [ 0.5, 0.5,  1.0,  0.0],
                   [-0.5, 1.0,  0.0,  1.0]])         # 4 x 4
y = c @ WO
print(y)   # tensor([[0.2000, 0.5500, 0.5500, 0.3500]])

# --- Verifikasi dekomposisi blok §7.4 ---
print(c[:, :2] @ WO[:2] + c[:, 2:] @ WO[2:])          # hasil identik

# --- Modul nyata: output projection pada nn.MultiheadAttention ---
mha = nn.MultiheadAttention(embed_dim=768, num_heads=12, batch_first=True)
print(mha.out_proj)
# NonDynamicallyQuantizableLinear(in_features=768, out_features=768, bias=True)
# Catatan: nn.Linear menyimpan weight berbentuk (out, in);
# W^O matematis = mha.out_proj.weight.T
```

---

## 8. Ringkasan dan Poin Kunci (Summary and Key Takeaways)

1. **Definisi**: output projection adalah transformasi linear terlatih $W^O \in \mathbb{R}^{(h d_v) \times d_{\text{model}}}$ yang diterapkan pada hasil concatenation head: $\mathrm{MultiHead}(X) = \mathrm{Concat}(\mathrm{head}_1,\ldots,\mathrm{head}_h) W^O$.
2. **Dua peran utama**: (a) **mencampur informasi antar-head** — satu-satunya titik interaksi antar-head dalam sublayer attention; (b) **mengembalikan dimensi ke $d_{\text{model}}$** agar residual connection terdefinisi.
3. **Dua pandangan ekuivalen**: pandangan kolom (setiap dimensi keluaran = kombinasi semua head) dan pandangan blok-baris (setiap head menulis kontribusi aditif $\mathrm{head}_i W_i^O$ ke residual stream).
4. **OV circuit**: komposisi $W_i^V W_i^O$ menentukan *apa* yang ditulis head; QK circuit menentukan *dari mana*. Tiap head menulis melalui peta ber-rank $\le d_v$; ensemble head mencapai kapasitas penuh.
5. **Biaya**: $d_{\text{model}}^2$ parameter (25% proyeksi attention) dan $\pm 2 n d_{\text{model}}^2$ FLOPs per layer; position-wise dan sangat paralel.
6. **Relevansi praktis**: hadir di semua Transformer; unit alami untuk head pruning, target umum LoRA, dan objek analisis interpretability; nama kode: `out_proj` / `o_proj` / `c_proj` / `dense`.

**Keterhubungan konsep**: splitting head (§1.5) menciptakan kebutuhan integrasi (§2) → concat menyusun, $W^O$ mengintegrasikan (§4.3) → dekomposisi blok mengungkap struktur aditif (§4.4) → OV circuit menghubungkan mekanika ini ke residual stream dan interpretabilitas (§4.5) → biaya dan struktur blok menjelaskan praktik efisiensi modern (§4.7–4.8).

---

## 9. Quick Reference Card (Cheatsheet)

> [!summary] Cheatsheet — Output Projection $W^O$

**Rumus inti**

| Rumus | Persamaan |
|---|---|
| Multi-Head Attention | $\mathrm{MultiHead}(X) = \mathrm{Concat}(\mathrm{head}_1,\ldots,\mathrm{head}_h)\,W^O$ |
| Ekuivalensi aditif | $\mathrm{Concat}(\cdot)\,W^O = \sum_{i=1}^{h}\mathrm{head}_i W_i^O$ |
| Per token (OV) | $y_t = \sum_i \sum_s \alpha^{(i)}_{t,s}\, x_s W_i^V W_i^O$ |
| Parameter | $P = (h d_v)\,d_{\text{model}} = d_{\text{model}}^2$ (+$d_{\text{model}}$ jika bias) |
| Komputasi | $\mathrm{MACs} = n (h d_v) d_{\text{model}}$; FLOPs $\approx 2 n d_{\text{model}}^2$ |

**Simbol & bentuk**

| Simbol | Arti | Bentuk |
|---|---|---|
| $W^O$ | Matriks output projection | $(h d_v) \times d_{\text{model}}$ |
| $W_i^O$ | Blok baris head $i$ | $d_v \times d_{\text{model}}$ |
| $C$ | Hasil concat | $n \times (h d_v)$ |
| $Y$ | Keluaran MHA | $n \times d_{\text{model}}$ |
| $M_i = W_i^V W_i^O$ | OV circuit, $\mathrm{rank} \le d_v$ | $d_{\text{model}} \times d_{\text{model}}$ |

**Proses (5 langkah)**: proyeksi $Q,K,V$ per head → attention per head → concat → **$C W^O$** → residual add + LayerNorm.

**Nama di kode**: PyTorch `out_proj` · Llama `o_proj` · BERT `attention.output.dense` · GPT-2 `c_proj`.

**Fakta kunci**
- Murni linear, tanpa aktivasi; bias opsional (PyTorch default `True`, Llama `False`).
- Position-wise: bobot sama untuk semua token; berbeda antar-layer.
- Concat = 0 parameter; seluruh pencampuran antar-head ada di $W^O$.
- $W^O = I$ → head terkunci di slot masing-masing, tanpa pencampuran.
- Pruning head $i$ ≡ menolkan blok $W_i^O$; $W^O$ = 25% parameter proyeksi attention.
- `nn.Linear` menyimpan bobot $(\text{out} \times \text{in})$: $W^O$ matematis $=$ `weight`$^\top$.

---

## 10. Evaluasi Pemahaman (Knowledge Assessment)

> [!question] Soal 1 — Konseptual
> Concatenation sudah menghasilkan vektor berdimensi $h \cdot d_v = d_{\text{model}}$ pada konfigurasi standar, sehingga residual connection secara teknis tetap valid tanpa $W^O$. Jelaskan **dua alasan mendasar** mengapa output projection tetap diperlukan, dan kaitkan alasan pertama dengan pandangan kolom $y_j = \sum_k c_k W^O_{kj}$.

> [!question] Soal 2 — Analitis
> Turunkan identitas $\mathrm{Concat}(\mathrm{head}_1,\ldots,\mathrm{head}_h)\,W^O = \sum_{i=1}^h \mathrm{head}_i W_i^O$ menggunakan partisi blok-baris $W^O$. Jelaskan dua konsekuensi praktisnya: satu untuk **head pruning**, satu untuk **interpretability**.

> [!question] Soal 3 — Numerik
> Sebuah layer attention memiliki $d_{\text{model}} = 1024$, $h = 16$, $d_v = 64$. Hitung: (a) bentuk $W^O$; (b) jumlah parameter $W^O$ tanpa bias dan dengan bias; (c) persentase parameter $W^O$ terhadap total parameter empat proyeksi attention ($W^Q, W^K, W^V, W^O$ gabungan, tanpa bias); (d) MACs output projection untuk sekuens $n = 512$ token.

> [!question] Soal 4 — Numerik
> Diketahui $\mathrm{head}_1 = \begin{bmatrix} 1 & 2 \end{bmatrix}$, $\mathrm{head}_2 = \begin{bmatrix} -1 & 0.5 \end{bmatrix}$, dan
> $W^O = \begin{bmatrix} 1 & 0 & 0 & 1 \\ 0 & 1 & 1 & 0 \\ 2 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \end{bmatrix}$.
> Hitung keluaran $y$ melalui concat, lalu **verifikasi** dengan dekomposisi blok $\mathrm{head}_1 W_1^O + \mathrm{head}_2 W_2^O$.

> [!question] Soal 5 — Konseptual-Analitis
> (a) Apa yang berubah secara fungsional jika $W^O$ dibekukan menjadi matriks identitas (dengan $h d_v = d_{\text{model}}$)? (b) Mengapa komposisi $W_i^V W_i^O$ ber-rank $\le d_v$, dan apa implikasinya terhadap kapasitas tulis satu head dibandingkan gabungan seluruh head?

---

## 11. Kunci Jawaban dan Pembahasan (Assessment Answers and Explanations)

### Jawaban Soal 1

**Dua alasan mendasar:**

1. **Pencampuran antar-head yang dipelajari.** Concat hanya menjajarkan blok; tanpa $W^O$, setiap dimensi keluaran ditentukan oleh tepat satu head. Dari pandangan kolom $y_j = \sum_{k=1}^{h d_v} c_k W^O_{kj}$: indeks $k$ menjelajahi blok **semua** head, sehingga setiap dimensi keluaran menjadi kombinasi linear terlatih dari seluruh head. Inilah satu-satunya titik interaksi antar-head dalam sublayer attention; tanpanya, informasi antar-head baru dapat bertemu di layer berikutnya (membuang kedalaman), dan jalur identitas residual terus membawa struktur blok yang tak tercampur.
2. **Penyelarasan dimensi dan kebebasan arah tulis.** $W^O$ menjamin keluaran berdimensi $d_{\text{model}}$ bahkan bila $h d_v \neq d_{\text{model}}$, dan membebaskan tiap head dari "slot tetap" — melalui blok $W_i^O$, head mempelajari *arah mana* dalam residual stream yang harus ia tulisi.

*Mengapa benar*: keduanya mengikuti langsung dari definisi Persamaan (3) dan analisis kolom §4.3; validitas dimensi residual saja tidak menjamin integrasi informasi.

### Jawaban Soal 2

**Penurunan.** Partisi $W^O$ menjadi blok baris $W_i^O \in \mathbb{R}^{d_v \times d_{\text{model}}}$ sesuai urutan concat. Untuk satu token, $c = [c^{(1)}, \ldots, c^{(h)}]$ dengan $c^{(i)} = \mathrm{head}_i$ (vektor baris $1 \times d_v$). Menurut definisi perkalian matriks, elemen keluaran ke-$j$:

$$
y_j = \sum_{k=1}^{h d_v} c_k W^O_{kj} = \sum_{i=1}^{h} \sum_{r=1}^{d_v} c^{(i)}_r \, (W_i^O)_{rj}
$$

Suku dalam $\sum_r$ tepat elemen ke-$j$ dari $c^{(i)} W_i^O$; menjumlahkan atas $i$ memberi $y = \sum_i \mathrm{head}_i W_i^O$. Berlaku identik untuk semua baris (token), sehingga identitas matriks terbukti. Ini **identitas aljabar eksak**, bukan aproksimasi.

**Konsekuensi praktis:**
- **Head pruning**: menghapus head $i$ ekuivalen menolkan blok $W_i^O$ — kontribusi head lenyap dari jumlahan tanpa mengubah head lain (dasar Michel et al., 2019).
- **Interpretability**: tiap head dapat dianalisis sendiri sebagai operator tulis $\mathrm{head}_i W_i^O$; arah tulisnya adalah span kolom $W_i^O$, dan isi tulisannya ditentukan OV circuit $W_i^V W_i^O$ (Elhage et al., 2021).

### Jawaban Soal 3

**(a) Bentuk**: $h \cdot d_v = 16 \times 64 = 1024$, jadi $W^O \in \mathbb{R}^{1024 \times 1024}$.

**(b) Parameter**:
- Tanpa bias: $1024 \times 1024 = 1{,}048{,}576$.
- Dengan bias: $1{,}048{,}576 + 1024 = 1{,}049{,}600$.

**(c) Persentase**: proyeksi $Q, K, V$ gabungan masing-masing $d_{\text{model}} \times (h d_k) = 1024^2$ (dengan $d_k = 64$), sehingga total $4 \times 1{,}048{,}576 = 4{,}194{,}304$. Maka $1{,}048{,}576 / 4{,}194{,}304 = \mathbf{25\%}$.

**(d) MACs**: $n \cdot (h d_v) \cdot d_{\text{model}} = 512 \times 1024 \times 1024 = 536{,}870{,}912 \approx 5.37 \times 10^8$ MACs ($\approx 1.07 \times 10^9$ FLOPs).

### Jawaban Soal 4

**Via concat**: $c = \begin{bmatrix} 1 & 2 & -1 & 0.5 \end{bmatrix}$.

$$
\begin{aligned}
y_1 &= (1)(1) + (2)(0) + (-1)(2) + (0.5)(0) = 1 - 2 = -1 \\
y_2 &= (1)(0) + (2)(1) + (-1)(0) + (0.5)(1) = 2 + 0.5 = 2.5 \\
y_3 &= (1)(0) + (2)(1) + (-1)(1) + (0.5)(0) = 2 - 1 = 1 \\
y_4 &= (1)(1) + (2)(0) + (-1)(0) + (0.5)(1) = 1 + 0.5 = 1.5
\end{aligned}
$$

$$
y = \begin{bmatrix} -1 & 2.5 & 1 & 1.5 \end{bmatrix}
$$

**Verifikasi blok**: $W_1^O$ = baris 1–2, $W_2^O$ = baris 3–4.

$$
\mathrm{head}_1 W_1^O = 1\begin{bmatrix}1&0&0&1\end{bmatrix} + 2\begin{bmatrix}0&1&1&0\end{bmatrix} = \begin{bmatrix}1&2&2&1\end{bmatrix}
$$

$$
\mathrm{head}_2 W_2^O = -1\begin{bmatrix}2&0&1&0\end{bmatrix} + 0.5\begin{bmatrix}0&1&0&1\end{bmatrix} = \begin{bmatrix}-2&0.5&-1&0.5\end{bmatrix}
$$

$$
\begin{bmatrix}1&2&2&1\end{bmatrix} + \begin{bmatrix}-2&0.5&-1&0.5\end{bmatrix} = \begin{bmatrix}-1&2.5&1&1.5\end{bmatrix} \checkmark
$$

Kedua metode identik — konsisten dengan Persamaan (4). Interpretasi: misalnya $y_1 = -1$ lahir dari kontribusi $+1$ (head 1) dan $-2$ (head 2): pencampuran antar-head nyata terjadi.

### Jawaban Soal 5

**(a) $W^O = I$**: keluaran MHA menjadi concat mentah. Setiap head terkunci menulis ke slot dimensi tetapnya sendiri ($d_v$ dimensi per head); tidak ada pencampuran antar-head terlatih saat penulisan, dan head tidak dapat memilih arah tulisannya dalam residual stream. Pencampuran harus menunggu layer berikutnya, sementara jalur identitas residual terus membawa representasi yang tersegregasi. Secara ekspresif, sublayer attention kehilangan derajat kebebasan $d_{\text{model}}^2$ parameter integrasi (fungsinya menjadi jauh lebih kaku, meski model masih dapat belajar kompensasi di tempat lain).

**(b) Rank OV circuit**: untuk perkalian matriks, $\mathrm{rank}(AB) \le \min(\mathrm{rank}(A), \mathrm{rank}(B))$. Karena $W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$ ber-rank $\le d_v$, maka $M_i = W_i^V W_i^O$ ber-rank $\le d_v$. **Implikasi**: satu head hanya dapat membaca lalu menulis informasi melalui "koridor" berdimensi $\le d_v$ — kapasitas tulisnya terbatas pada subruang berdimensi kecil (span kolom $W_i^O$). Namun karena kontribusi head dijumlahkan, $\sum_i \mathrm{head}_i W_i^O$ dapat mencapai rank total hingga $h \cdot d_v = d_{\text{model}}$: banyak operator kecil terspesialisasi bergabung menjadi transformasi berkapasitas penuh. Inilah rasionalitas desain multi-head + output projection.

---

## Citations (Referensi)

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS 2017. — Sumber definisi kanonik $\mathrm{MultiHead}$ dan $W^O \in \mathbb{R}^{h d_v \times d_{\text{model}}}$ (§3.1–3.2 paper). https://arxiv.org/abs/1706.03762
2. Elhage, N., Nanda, N., Olsson, C., et al. (2021). *A Mathematical Framework for Transformer Circuits*. Anthropic. — Dekomposisi blok-baris $W_i^O$, penulisan aditif ke residual stream, OV/QK circuits. https://transformer-circuits.pub/2021/framework/index.html
3. PyTorch Documentation. *torch.nn.MultiheadAttention* — `out_proj`, default `bias=True`, konvensi bentuk bobot `nn.Linear`. https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html
4. Hugging Face Transformers (source code & docs). — Penamaan `o_proj` (Llama), `attention.output.dense` (BERT). https://github.com/huggingface/transformers
5. Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2). — Inisialisasi proyeksi residual terskala $1/\sqrt{N}$; penamaan `c_proj`. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
6. Michel, P., Levy, O., & Neubig, G. (2019). *Are Sixteen Heads Really Better than One?* NeurIPS 2019. — Redundansi dan pruning head. https://arxiv.org/abs/1905.10650
7. Hu, E. J., Shen, Y., Wallis, P., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. — Adaptasi low-rank pada matriks proyeksi attention. https://arxiv.org/abs/2106.09685
8. Shazeer, N. (2019). *Fast Transformer Decoding: One Write-Head is All You Need* (Multi-Query Attention). https://arxiv.org/abs/1911.02150
9. Ainslie, J., Lee-Thorp, J., de Jong, M., et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. https://arxiv.org/abs/2305.13245
10. Brown, T. B., Mann, B., Ryder, N., et al. (2020). *Language Models are Few-Shot Learners* (GPT-3). — Konfigurasi $d_{\text{model}} = 12288$, 96 layer (contoh skala §7.7). https://arxiv.org/abs/2005.14165
11. Rush, A. M. (2018). *The Annotated Transformer*. Harvard NLP. — Implementasi teranotasi paper asli. https://nlp.seas.harvard.edu/annotated-transformer/
12. Open Knowledge Format (OKF) — Spesifikasi dokumen: repositori resmi https://github.com/open-knowledge-format/open-knowledge-format (SPEC.md) dan panduan beranotasi v0.3 https://okf.md/spec/ (diverifikasi 1 Januari 2027; aturan konformitas inti: frontmatter YAML parseable + `type` non-kosong).