---
id: okf:concept:transformer-llm:transformer-architecture:multi-head-attention:hubungan-jumlah-head-dan-embedding-dimension
type: reference
title: Hubungan Jumlah Head dan Embedding Dimension
description: Analisis hubungan antara jumlah attention head (h) dan embedding dimension (d_model) pada Multi-Head Attention, mencakup aturan partisi d_head = d_model/h, invariansi parameter dan komputasi, serta trade-off kapasitas representasi.
tags:
  - deep-learning
  - transformer
  - multi-head-attention
  - attention-heads
  - embedding-dimension
chapter: Multi-Head Attention
generated:
  by: "qwen/qwen-max"
  at: 2027-01-01T00:00:00Z
sources:
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Attention Is All You Need"
  - id: bhojanapalli2020
    resource: https://arxiv.org/abs/2002.07028
    title: "Low-Rank Bottleneck in Multi-head Attention Models"
  - id: pytorch-mha
    resource: https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html
    title: "torch.nn.MultiheadAttention — PyTorch documentation"
  - id: okf-spec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: "Open Knowledge Format (OKF) Specification v0.3"
status: stable
---

# Hubungan Jumlah Head dan Embedding Dimension

> [!info] Konteks dan Navigasi
> Materi ini merupakan bagian dari bab **[[Multi-Head Attention]]**.
> Prasyarat: [[Scaled Dot-Product Attention]] dan [[Transformer]].
> Materi terkait: [[Grouped-Query Attention]], [[KV Cache]], [[Embedding]].

> [!note] Status Kepatuhan OKF (Open Knowledge Format)
> Konvensi dokumen ini diverifikasi terhadap **OKF v0.3** (`SPEC.md` repositori resmi, diakses 1 Januari 2027) [13](#Referensi):
> - Satu-satunya kunci frontmatter yang **wajib** adalah `type` (§4.1); dokumen ini memenuhinya. Kunci `title`, `description`, `tags`, `sources` (dengan subkunci wajib `resource`), dan `status` mengikuti §4–§5.
> - `chapter` adalah **extension key** yang diizinkan secara eksplisit (§4.1: konsumen tidak boleh menolak kunci yang tidak dikenal).
>
> **Batasan yang dinyatakan secara eksplisit (bukan klaim kepatuhan penuh):**
> 1. OKF dirancang untuk *knowledge bundle* berupa pohon direktori dengan file tercadang `index.md`/`log.md`; dokumen ini adalah **satu file konsep tunggal**, sehingga konvensi tingkat bundle (mis. `okf_version` pada `index.md` root) tidak diterapkan di sini dan tidak direkayasa.
> 2. OKF §6 mendefinisikan tautan antar-konsep sebagai **tautan Markdown standar**. Fitur Obsidian seperti `[[WikiLinks]]`, callout, dan Mermaid adalah ekstensi di luar spesifikasi inti OKF; WikiLinks di sini hanya alat navigasi Obsidian, sedangkan sitasi dan referensi menggunakan tautan Markdown standar agar tetap selaras dengan OKF.
> 3. Validasi formal dengan `scripts/validate.py` resmi tidak dijalankan dalam sesi penyusunan ini.

---

## 1. Pengetahuan Prasyarat dan Fondasi

Bagian ini membekali pembaca yang memiliki pengetahuan teknis dasar, tetapi belum mendalami Transformer.

### 1.1 Embedding dan *Embedding Dimension* ($d_{\text{model}}$)

Setiap token (kata/subword) dalam Transformer direpresentasikan sebagai vektor berdimensi tetap yang disebut *embedding*. Dimensi vektor ini disebut **embedding dimension** atau *model dimension*, dilambangkan $d_{\text{model}}$. Sebuah kalimat dengan $n$ token direpresentasikan sebagai matriks:

$$
X \in \mathbb{R}^{n \times d_{\text{model}}}
$$

- $n$: panjang sekuens (jumlah token).
- $d_{\text{model}}$: lebar representasi setiap token; pada paper asli Transformer bernilai 512 (*base*) dan 1024 (*big*) [1](#Referensi).
- $d_{\text{model}}$ bersifat **konstan di seluruh lapisan** arsitektur Transformer standar, karena setiap sublayer menghasilkan output yang dijumlahkan kembali ke *residual stream* berdimensi sama.

### 1.2 Aljabar Linear yang Diperlukan

1. **Aturan dimensi perkalian matriks**: $A \in \mathbb{R}^{a \times b}$ dan $B \in \mathbb{R}^{b \times c}$ menghasilkan $AB \in \mathbb{R}^{a \times c}$. Proyeksi linear $XW$ dengan $W \in \mathbb{R}^{d_{\text{model}} \times d_k}$ memetakan setiap vektor token dari ruang $d_{\text{model}}$ ke ruang $d_k$.
2. **Matriks blok**: perkalian $X \,[\,W_1 \mid W_2\,] = [\,XW_1 \mid XW_2\,]$. Sifat ini adalah kunci untuk memahami mengapa "membagi ke banyak head" ekuivalen dengan satu proyeksi besar yang dipecah (Subbagian 4.2).
3. **Concatenation**: menggabungkan vektor-vektor berdimensi $d_v$ dari $h$ buah head menghasilkan vektor berdimensi $h \cdot d_v$.
4. **Rank matriks**: $\operatorname{rank}(AB) \le \min(\operatorname{rank}(A), \operatorname{rank}(B))$. Konsep ini mendasari *low-rank bottleneck* (Subbagian 4.5).

### 1.3 Scaled Dot-Product Attention (Satu Head)

Mekanisme attention menghitung rata-rata berbobot dari *value* berdasarkan kecocokan *query*–*key*:

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right) V
$$

dengan $Q \in \mathbb{R}^{n \times d_k}$, $K \in \mathbb{R}^{m \times d_k}$, $V \in \mathbb{R}^{m \times d_v}$. Faktor $1/\sqrt{d_k}$ menstabilkan gradien: jika komponen $q$ dan $k$ independen dengan mean 0 dan varians 1, maka dot product $q \cdot k$ memiliki varians $d_k$, sehingga skalanya tumbuh bersama dimensi [1](#Referensi). **Perhatikan**: besar $d_k$ (dimensi per head) memengaruhi perilaku numerik attention — ini menghubungkan langsung topik kita dengan pemilihan jumlah head.

### 1.4 Parameter vs Hyperparameter, dan Notasi Kompleksitas

- **Parameter**: bobot yang dipelajari lewat training (mis. matriks proyeksi $W$).
- **Hyperparameter**: pilihan desain yang ditetapkan sebelum training — $d_{\text{model}}$ dan jumlah head $h$ adalah hyperparameter arsitektur.
- **Kompleksitas**: $O(\cdot)$ menyatakan pertumbuhan biaya komputasi/memori terhadap ukuran input; kita akan menghitung biaya attention terhadap $n$ dan $d_{\text{model}}$.

| Prasyarat | Relevansi terhadap topik |
|---|---|
| Dimensi embedding $d_{\text{model}}$ | "Anggaran" representasi yang harus dibagi ke head |
| Aturan dimensi & matriks blok | Menjelaskan partisi $d_{\text{head}} = d_{\text{model}}/h$ dan ekuivalensi implementasi |
| Scaled dot-product attention | Fungsi yang dijalankan setiap head; skala $\sqrt{d_k}$ bergantung pada ukuran head |
| Rank matriks | Menjelaskan batas ekspresivitas saat head terlalu kecil |
| Parameter vs hyperparameter | $h$ memilih *cara membagi* kapasitas, bukan *menambah* kapasitas |

---

## 2. Rumusan Masalah dan Motivasi

### 2.1 Masalah yang Ingin Diselesaikan

Satu head attention menghasilkan **satu distribusi perhatian** per token: satu set bobot yang merata-ratakan seluruh *value*. Vaswani et al. menyatakan bahwa multi-head attention memungkinkan model "*jointly attend to information from different representation subspaces at different positions*", sedangkan pada single-head, proses perataan (*averaging*) menghambat kemampuan tersebut [1](#Referensi). Contoh intuitif: pada kalimat "The animal didn't cross the street because it was too tired", model secara simultan perlu menautkan "it" ke "animal" (coreference), melacak urutan kata (posisional), dan menangkap struktur sintaksis — pola-pola relasi yang berbeda dan sulit digabung dalam satu distribusi perhatian tunggal.

Solusinya: jalankan $h$ mekanisme attention **paralel**, masing-masing pada proyeksi linear yang dipelajari secara terpisah. Namun ini memunculkan pertanyaan desain yang menjadi topik kita:

> **Dengan anggaran representasi $d_{\text{model}}$ yang tetap, bagaimana dimensi tersebut dibagi ke $h$ head? Apa konsekuensi matematis, komputasional, dan statistis dari pilihan $h$?**

### 2.2 Mengapa Masalah Ini Ada

1. **Anggaran dimensi bersifat tetap.** *Residual stream* Transformer mengharuskan output setiap sublayer kembali berdimensi $d_{\text{model}}$. Menambah head tanpa mengecilkan dimensi per head akan membengkakkan biaya.
2. **Trade-off kapasitas.** Semakin banyak head, semakin banyak "sudut pandang" paralel, tetapi semakin sempit subruang tiap head ($d_{\text{head}} = d_{\text{model}}/h$). Head yang terlalu kecil kehilangan daya ekspresi (*low-rank bottleneck*, Subbagian 4.5).
3. **Kendala implementasi.** Kernel dan library (mis. PyTorch) mensyaratkan pembagian yang rapi: `embed_dim` harus habis dibagi `num_heads` [10](#Referensi).

### 2.3 Keterbatasan Pendekatan Sebelumnya

- **Single-head berdimensi penuh** ($h=1$, $d_k = d_{\text{model}}$): seluruh informasi relasi dipaksa melalui satu distribusi perhatian; eksperimen ablation Vaswani et al. menunjukkan penurunan 0,9 BLEU dibanding konfigurasi terbaik [1](#Referensi).
- **RNN/attention tunggal era pra-Transformer**: representasi relasi bersifat sekuensial dan tunggal, tidak menyediakan subruang paralel.
- **Menambah head secara naif tanpa mengecilkan $d_{\text{head}}$**: melipatgandakan parameter dan komputasi tanpa kendali anggaran.

### 2.4 Signifikansi Praktis

Pemahaman hubungan $h$ dan $d_{\text{model}}$ dipakai langsung dalam: (a) merancang konfigurasi model (BERT, GPT, T5, Llama semuanya menentukan $h$ dari aturan ini); (b) *scaling* model secara efisien; (c) optimasi inferensi — jumlah head menentukan ukuran *KV cache* dan strategi MQA/GQA [8](#Referensi), [9](#Referensi); (d) *head pruning* untuk kompresi model [3](#Referensi), [4](#Referensi).

---

## 3. Definisi dan Konsep Inti

### 3.1 Definisi Presisi

| Istilah | Definisi |
|---|---|
| **Embedding dimension** ($d_{\text{model}}$) | Dimensi vektor representasi token yang mengalir di seluruh lapisan model; lebar *residual stream*. |
| **Attention head** | Satu unit attention lengkap (proyeksi $Q$, $K$, $V$ + scaled dot-product attention) yang berjalan paralel dengan head lain. |
| **Jumlah head** ($h$) | Banyaknya unit attention paralel dalam satu lapisan Multi-Head Attention (MHA). |
| **Head dimension** ($d_{\text{head}}$) | Dimensi subruang proyeksi satu head. Dalam konvensi standar, $d_k = d_v = d_{\text{head}} = d_{\text{model}}/h$. |
| **$d_k$, $d_v$** | Dimensi vektor *key/query* dan *value* per head secara umum (boleh berbeda; konvensi standar menyamakannya). |
| **Subruang representasi** (*representation subspace*) | Ruang $d_{\text{head}}$-dimensi hasil proyeksi linear yang dipelajari; tempat satu head menghitung kesamaan query–key. |
| **Proyeksi keluaran** ($W^O$) | Matriks $\mathbb{R}^{h d_v \times d_{\text{model}}}$ yang memetakan hasil concatenation seluruh head kembali ke $d_{\text{model}}$. |

### 3.2 Hubungan Fundamental

**Bentuk umum (tanpa asumsi apa pun):**

$$
d_{\text{model}} \;\text{dan}\; h \;\text{independen};\qquad W^O \in \mathbb{R}^{h d_v \times d_{\text{model}}}
$$

**Konvensi standar (Vaswani et al. dan mayoritas model):**

$$
d_k = d_v = d_{\text{head}} = \frac{d_{\text{model}}}{h}
\quad\Longleftrightarrow\quad
d_{\text{model}} = h \cdot d_{\text{head}}
$$

Konvensi ini dipilih agar **total biaya komputasi MHA mirip dengan single-head attention berdimensi penuh** [1](#Referensi) — bukan karena alasan matematis yang mewajibkannya.

### 3.3 Miskonsepsi yang Umum

| Miskonsepsi | Koreksi |
|---|---|
| "Menambah head menambah parameter model." | **Salah** di bawah konvensi standar: total parameter MHA $= 4 d_{\text{model}}^2$, **independen terhadap $h$** (Subbagian 4.3). |
| "$d_{\text{head}}$ wajib sama dengan $d_{\text{model}}/h$." | Itu **konvensi desain**, bukan hukum matematis. T5-11B memakai $h \cdot d_{kv} = 16384 \ne d_{\text{model}} = 1024$ [7](#Referensi), [11](#Referensi). |
| "Setiap head memproses potongan berbeda dari vektor input." | Setiap proyeksi head **membaca seluruh** vektor input $d_{\text{model}}$; yang dibagi adalah **dimensi output proyeksi** (saluran), bukan input. |
| "$h$ harus membagi habis $d_{\text{model}}$ secara matematis." | Secara matematis tidak wajib; ini **kendala implementasi** (mis. `assert head_dim * num_heads == embed_dim` di PyTorch) agar reshape rapi [10](#Referensi). |
| "Head越多 selalu lebih baik." | Kualitas menurun jika head terlalu banyak/kecil: $h=32$ pada $d_{\text{model}}=512$ lebih buruk daripada $h=8$ [1](#Referensi); banyak head juga terbukti redundan [3](#Referensi), [4](#Referensi). |

---

## 4. Penjelasan Teknis Mendalam

### 4.1 Mekanisme MHA Langkah demi Langkah (dengan Bentuk Tensor)

Misalkan $d_{\text{model}} = 512$, $h = 8$, sehingga $d_{\text{head}} = 64$, dan panjang sekuens $n$:

1. **Proyeksi**: setiap head $i$ memiliki $W_i^Q, W_i^K \in \mathbb{R}^{512 \times 64}$ dan $W_i^V \in \mathbb{R}^{512 \times 64}$. Hitung $Q_i = XW_i^Q$, $K_i = XW_i^K$, $V_i = XW_i^V$, masing-masing $\in \mathbb{R}^{n \times 64}$.
2. **Attention per head**: $A_i = \operatorname{softmax}(Q_i K_i^{\top} / \sqrt{64}) \in \mathbb{R}^{n \times n}$; lalu $\text{head}_i = A_i V_i \in \mathbb{R}^{n \times 64}$.
3. **Concatenation**: $[\text{head}_1 \mid \cdots \mid \text{head}_8] \in \mathbb{R}^{n \times 512}$.
4. **Proyeksi keluaran**: kalikan $W^O \in \mathbb{R}^{512 \times 512}$ untuk kembali ke $\mathbb{R}^{n \times 512}$.

Perhatikan bahwa $h$ dan $d_{\text{head}}$ muncul di **setiap langkah**: mereka menentukan lebar proyeksi (langkah 1), skala $\sqrt{d_k}$ dan ukuran matriks skor (langkah 2), serta lebar concatenation (langkah 3).

### 4.2 Ekuivalensi Proyeksi Blok: "Split" Sebenarnya Adalah Reshape

Definisikan matriks besar $W^Q = [\,W_1^Q \mid W_2^Q \mid \cdots \mid W_h^Q\,] \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$. Berdasarkan sifat matriks blok:

$$
X W^Q = \big[\, XW_1^Q \mid XW_2^Q \mid \cdots \mid XW_h^Q \,\big] = [\,Q_1 \mid Q_2 \mid \cdots \mid Q_h\,]
$$

Artinya, **$h$ proyeksi kecil yang independen ekuivalen persis dengan satu proyeksi besar yang hasilnya dipecah**. Inilah sebabnya implementasi praktis (termasuk PyTorch) melakukan satu perkalian matriks besar lalu `reshape` + `transpose`, bukan $h$ perkalian terpisah — lebih efisien di GPU tanpa mengubah matematika. Setiap head tetap "melihat" seluruh input; pembagian terjadi pada **saluran output** proyeksi.

### 4.3 Invariansi Parameter dan Komputasi terhadap $h$

Di bawah konvensi $d_k = d_v = d_{\text{model}}/h$ (tanpa bias):

- Parameter QKV per head: $3 \cdot d_{\text{model}} \cdot \frac{d_{\text{model}}}{h}$; dikali $h$ head $\Rightarrow 3 d_{\text{model}}^2$.
- Parameter $W^O$: $(h \cdot d_v) \cdot d_{\text{model}} = d_{\text{model}}^2$.
- **Total: $4 d_{\text{model}}^2$, tidak bergantung $h$.**

Komputasi attention juga invarian: skor per head berbiaya $n^2 d_{\text{head}}$; dijumlahkan atas $h$ head menjadi $n^2 d_{\text{model}}$. Inilah makna pernyataan Vaswani et al. bahwa biaya total MHA mirip single-head berdimensi penuh [1](#Referensi). **Konsekuensi kunci: $h$ adalah knob *alokasi* kapasitas, bukan knob *jumlah* kapasitas.**

### 4.4 Trade-off: Keberagaman Subruang vs Kapasitas per Head

Dengan $d_{\text{model}}$ tetap, menaikkan $h$:

- **Keuntungan**: lebih banyak distribusi perhatian paralel; head dapat terspesialisasi (posisional, sintaksis, token langka) sebagaimana dianalisis Voita et al. [4](#Referensi).
- **Kerugian**: (a) $d_{\text{head}}$ mengecil $\Rightarrow$ dot product dihitung di subruang sempit, daya diskriminasi query–key menurun; (b) skala $1/\sqrt{d_{\text{head}}}$ berubah; (c) *low-rank bottleneck* (4.5); (d) redundansi antar head meningkat.

**Bukti empiris** — ablation Table 3(A) paper asli ($d_{\text{model}}=512$, komputasi dijaga konstan) [1](#Referensi):

| $h$ | $d_k = d_v$ | PPL (dev) | BLEU (dev) |
|---|---|---|---|
| 1 | 512 | 5,29 | 24,9 |
| 4 | 128 | 5,00 | 25,5 |
| 8 | 64 | 4,92 | 25,8 |
| 16 | 32 | 4,91 | 25,8 |
| 32 | 16 | 5,01 | 25,4 |

Kualitas berbentuk kurva "U terbalik": optimum di sekitar $h=8$–$16$. Penulis menyimpulkan single-head 0,9 BLEU lebih buruk dari setelan terbaik, dan kualitas juga menurun dengan terlalu banyak head [1](#Referensi).

**Redundansi head**: Michel et al. menunjukkan sebagian besar head dapat dihapus saat *test time* tanpa penurunan berarti, bahkan beberapa lapisan cukup satu head [3](#Referensi); Voita et al. memangkas 38 dari 48 head encoder (WMT English–Russian) tanpa memengaruhi performa secara serius [4](#Referensi). Ini menegaskan bahwa $h$ efektif optimum sering lebih kecil daripada intuisi "makin banyak makin baik".

### 4.5 Low-Rank Bottleneck

Matriks logit attention head $i$ adalah $Q_i K_i^{\top} = X W_i^Q (W_i^K)^{\top} X^{\top}$, sehingga:

$$
\operatorname{rank}\!\left(Q_i K_i^{\top}\right) \le d_{\text{head}}
$$

Bhojanapalli et al. menunjukkan bahwa ketika $d_{\text{head}} < n$ (panjang sekuens), terdapat *bottleneck* ber-rank rendah: head tidak mampu mengekspresikan distribusi konteks yang arbitrer. Mereka mengusulkan **ukuran head ditetapkan terhadap panjang sekuens dan independen terhadap jumlah head**, bukan sekadar $d_{\text{model}}/h$ [2](#Referensi). (Catatan presisi: softmax elementwise dapat menaikkan rank matriks probabilitas, namun analisis paper menunjukkan keterbatasan ekspresivitas tetap muncul dari bottleneck logit tersebut.)

### 4.6 Kendala Keterbagian dan Cara Memilih $h$

Implementasi standar mensyaratkan $d_{\text{model}} \bmod h = 0$; PyTorch menegakkannya melalui assert `head_dim * num_heads == embed_dim` [10](#Referensi). Praktik desain yang umum:

1. Tetapkan $d_{\text{model}}$ dari anggaran parameter/komputasi.
2. Pilih $d_{\text{head}}$ pada rentang empiris yang umum: **64–128** (Transformer/BERT/T5: 64; GPT-3/Llama: 128) — lihat tabel Subbagian 7.8.
3. Hitung $h = d_{\text{model}} / d_{\text{head}}$; pastikan bulat (dan idealnya ramah hardware, mis. kelipatan pangkat dua).

### 4.7 Melampaui Konvensi: $h \cdot d_{\text{head}} \ne d_{\text{model}}$ dan Head KV yang Lebih Sedikit

- **T5** mendefinisikan `inner_dim = num_heads × d_kv` yang boleh berbeda dari `d_model`. T5-11B: $d_{\text{model}}=1024$, $h=128$, $d_{kv}=128 \Rightarrow h \cdot d_{kv} = 16384 \ne 1024$; $W^O$ memetakan $16384 \to 1024$ [7](#Referensi), [11](#Referensi). Konsekuensinya parameter MHA membengkak 16 kali lipat dibanding konvensi (Contoh 7.6 dan Soal 5).
- **Multi-Query Attention (MQA)**: seluruh query head berbagi **satu** pasang proyeksi K/V — memangkas ukuran KV cache dan mempercepat decoding [8](#Referensi).
- **Grouped-Query Attention (GQA)**: $h_q$ query head dikelompokkan ke $h_{kv}$ pasang K/V ($1 < h_{kv} < h_q$), interpolasi antara MHA dan MQA [9](#Referensi). Llama-3 8B: $h_q = 32$, $h_{kv} = 8$, $d_{\text{head}} = 128$ [12](#Referensi).
- Implikasi konseptual: hubungan yang **wajib** hanyalah $W^O: h \cdot d_v \to d_{\text{model}}$; hubungan $d_{\text{head}} = d_{\text{model}}/h$ dan $h_{kv} = h_q$ adalah pilihan desain yang bisa dilonggarkan.

### 4.8 Asumsi, Kelebihan, Kekurangan, dan Use Case

- **Asumsi konvensi standar**: $d_k = d_v$; $h$ membagi habis $d_{\text{model}}$; tanpa bias pada proyeksi (bias menambah $4 d_{\text{model}}$ parameter, dapat diabaikan untuk analisis skala).
- **Kelebihan**: biaya terkontrol dan invarian terhadap $h$; subruang paralel yang terspesialisasi; kompatibel dengan kernel efisien.
- **Kekurangan**: head kecil rentan low-rank bottleneck untuk konteks panjang; redundansi head; $h$ optimum bergantung tugas dan tidak ada rumusClosed-form universal.
- **Use case**: desain konfigurasi model baru; analisis scaling; kompresi via head pruning [3](#Referensi), [4](#Referensi); optimasi memori inferensi via MQA/GQA [8](#Referensi), [9](#Referensi).

---

## 5. Formulasi Matematis dan Persamaan

**Tabel simbol master** (berlaku untuk seluruh persamaan):

| Simbol | Makna | Satuan/tipe |
|---|---|---|
| $n$ | Panjang sekuens (jumlah token) | integer positif |
| $d_{\text{model}}$ | Embedding dimension / lebar residual stream | integer positif |
| $h$ | Jumlah attention head | integer positif |
| $d_{\text{head}}$ | Dimensi per head (konvensi: $= d_k = d_v$) | integer positif |
| $d_k, d_v$ | Dimensi key/query dan value per head (umum) | integer positif |
| $X$ | Matriks representasi input, $\mathbb{R}^{n \times d_{\text{model}}}$ | matriks |
| $W_i^Q, W_i^K, W_i^V$ | Matriks proyeksi head ke-$i$ | matriks parameter |
| $W^O$ | Proyeksi keluaran, $\mathbb{R}^{h d_v \times d_{\text{model}}}$ | matriks parameter |
| $h_{kv}$ | Jumlah head key/value (GQA/MQA) | integer positif |
| $L$ | Jumlah lapisan Transformer | integer positif |
| $b$ | Byte per elemen numerik (fp16: $b=2$) | byte |

### 5.1 Persamaan Partisi (hubungan inti topik)

$$
d_{\text{head}} = \frac{d_{\text{model}}}{h}
\qquad\text{atau ekuivalen}\qquad
d_{\text{model}} = h \cdot d_{\text{head}} \tag{P1}
$$

- **Dibaca**: "dimensi per head sama dengan embedding dimension dibagi jumlah head".
- **Hubungan antarvariabel**: berbanding terbalik antara $h$ dan $d_{\text{head}}$ pada $d_{\text{model}}$ tetap; produk keduanya invarian.
- **Intuisi**: $d_{\text{model}}$ adalah kue berkapasitas tetap; $h$ menentukan berapa potong, $d_{\text{head}}$ ukuran tiap potong.
- **Asumsi berlaku**: konvensi Vaswani ($d_k = d_v$) dan implementasi yang membagi rata; agar $d_{\text{head}}$ bulat, $h \mid d_{\text{model}}$. Tidak berlaku untuk arsitektur yang sengaja melonggarkannya (T5, Subbagian 4.7).
- **Peran**: persamaan induk seluruh topik; semua konsekuensi parameter, komputasi, dan rank diturunkan darinya.

### 5.2 Multi-Head Attention

$$
\operatorname{MultiHead}(Q,K,V) = \operatorname{Concat}(\text{head}_1, \ldots, \text{head}_h)\, W^O,
\qquad
\text{head}_i = \operatorname{Attention}(Q W_i^Q,\; K W_i^K,\; V W_i^V) \tag{P2}
$$

dengan $W_i^Q, W_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$, $W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$, $W^O \in \mathbb{R}^{h d_v \times d_{\text{model}}}$ [1](#Referensi).

$$
\operatorname{Attention}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right) V \tag{P3}
$$

- **Dibaca**: "multi-head dari Q, K, V adalah concatenation dari head satu sampai head h, dikalikan W-O; tiap head adalah attention dari Q, K, V yang diproyeksikan oleh matriks miliknya sendiri".
- **Intuisi**: (P2) adalah pola *map–combine*: petakan input ke $h$ subruang (map), jalankan attention, gabungkan dan aduk kembali dengan $W^O$ (combine). (P3) adalah rata-rata berbobot berbasis kesamaan, dengan suhu $\sqrt{d_k}$.
- **Asumsi**: softmax per baris; $Q$ dan $K$ berdimensi $d_k$ sama; (P3) mengasumsikan komponen ber-varians 1 untuk justifikasi skala (asumsi heuristik penulis, bukan syarat keras).
- **Peran**: menunjukkan **di mana** $h$ dan $d_{\text{head}}$ masuk ke arsitektur: jumlah blok proyeksi, lebar tiap blok, dan bentuk $W^O$. Perhatikan $h \cdot d_v$ (bukan $d_{\text{model}}$) adalah dimensi input $W^O$ — inilah自由度 yang dipakai T5.

### 5.3 Jumlah Parameter MHA

$$
P_{\text{MHA}} = \underbrace{h\,(2\, d_{\text{model}} d_k + d_{\text{model}} d_v)}_{\text{proyeksi } Q,K,V} + \underbrace{h\, d_v\, d_{\text{model}}}_{W^O}
\;\;\xrightarrow{\;d_k = d_v = d_{\text{model}}/h\;}\;\;
P_{\text{MHA}} = 4\, d_{\text{model}}^2 \tag{P4}
$$

- **Dibaca**: "total parameter MHA adalah h kali jumlah parameter proyeksi Q, K, V per head, ditambah parameter proyeksi keluaran; di bawah konvensi standar nilainya empat kali kuadrat embedding dimension".
- **Penurunan**: substitusi $d_k = d_v = d_{\text{model}}/h$ memberi $h \cdot 3 d_{\text{model}} \cdot \frac{d_{\text{model}}}{h} + \frac{h \cdot d_{\text{model}}}{h} \cdot d_{\text{model}} = 3d_{\text{model}}^2 + d_{\text{model}}^2$.
- **Intuisi**: menambah head hanya *memecah* matriks proyeksi yang sama menjadi blok-blok lebih kecil — luas total bobot tidak berubah.
- **Asumsi**: tanpa bias; konvensi partisi. Dengan bias: $+4 d_{\text{model}}$.
- **Peran**: membuktikan invariansi parameter terhadap $h$ — fondasi jawaban "mengapa menambah head itu gratis secara parameter".

### 5.4 Biaya Komputasi (operasi multiply–accumulate, MAC)

$$
C_{\text{MHA}} \approx \underbrace{4\, n\, d_{\text{model}}^2}_{\text{proyeksi } Q,K,V,O} \;+\; \underbrace{2\, n^2\, d_{\text{model}}}_{\text{skor } QK^\top \text{ dan bobot } AV} \tag{P5}
$$

- **Dibaca**: "biaya MHA kira-kira empat kali n kali kuadrat d-model untuk proyeksi, ditambah dua kali kuadrat n kali d-model untuk attention".
- **Hubungan**: suku pertama linear terhadap $n$, suku kedua kuadratik; rasio attention/proyeksi $= n / (2 d_{\text{model}})$. Jumlah atas head: $h \cdot n^2 d_{\text{head}} = n^2 d_{\text{model}}$ — **independen $h$**.
- **Intuisi**: konteks pendek $\Rightarrow$ proyeksi mendominasi; konteks panjang $\Rightarrow$ attention kuadratik mendominasi. Pilihan $h$ tidak menggeser total ini (di bawah konvensi).
- **Asumsi**: self-attention ($m=n$), konvensi partisi, mengabaikan softmax/elementwise yang berorde lebih rendah.
- **Peran**: melengkapi (P4): bukan hanya parameter, komputasi pun invarian terhadap $h$.

### 5.5 Batas Rank (Low-Rank Bottleneck)

$$
\operatorname{rank}\!\big(Q_i K_i^{\top}\big) = \operatorname{rank}\!\big(X W_i^Q (W_i^K)^{\top} X^{\top}\big) \le \min(n,\, d_{\text{head}}) \tag{P6}
$$

- **Dibaca**: "rank matriks logit attention head ke-i tidak melebihi minimum dari panjang sekuens dan dimensi head".
- **Intuisi**: seluruh pasangan skor $n \times n$ diproduksi melalui "leher botol" berdimensi $d_{\text{head}}$; jika $d_{\text{head}} < n$, ada pola perhatian yang tidak dapat direpresentasikan secara eksak. Bhojanapalli et al. menyarankan ukuran head mengikuti panjang sekuens dan lepas dari jumlah head [2](#Referensi).
- **Asumsi**: proyeksi linear tanpa bias (bias menambah rank $\le 1$, tidak mengubah kesimpulan asimtotik).
- **Peran**: menjelaskan **harga** dari $h$ yang terlalu besar: $d_{\text{head}} = d_{\text{model}}/h$ yang terlalu kecil membatasi ekspresivitas, khususnya untuk konteks panjang.

### 5.6 Ukuran KV Cache (konsekuensi inferensi dari pilihan head)

$$
M_{\text{KV}} = 2 \cdot L \cdot n \cdot h_{kv} \cdot d_{\text{head}} \cdot b \;\; \text{byte} \tag{P7}
$$

- **Simbol baru**: faktor 2 = tensor K dan V; $L$ = jumlah lapisan; $h_{kv}$ = jumlah head K/V ($=h$ untuk MHA; $<h$ untuk GQA; $=1$ untuk MQA); $b$ = byte per elemen.
- **Dibaca**: "memori KV cache sama dengan dua kali jumlah lapisan, kali panjang konteks, kali jumlah head KV, kali dimensi head, kali byte per elemen".
- **Intuisi**: setiap token masa lalu menyimpan sepasang vektor K, V per head per lapisan; memori tumbuh linear terhadap $n$ dan $h_{kv}$.
- **Asumsi**: decoding autoregresif, cache disimpan penuh untuk semua lapisan, tanpa kuantisasi.
- **Peran**: menunjukkan bahwa keputusan $h$ dan $d_{\text{head}}$ berdampak langsung pada biaya serving; GQA/MQA menyerang faktor $h_{kv}$ [8](#Referensi), [9](#Referensi).

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Aliran Dimensi pada MHA ($d_{\text{model}}=512$, $h=8$)

```mermaid
flowchart TD
    X["Input X: n x 512"] --> PQ["Proyeksi W_Q: 512 x 512"]
    X --> PK["Proyeksi W_K: 512 x 512"]
    X --> PV["Proyeksi W_V: 512 x 512"]
    PQ --> S["Split channel menjadi 8 head, masing-masing n x 64"]
    PK --> S
    PV --> S
    S --> H1["Head 1: attention, output n x 64"]
    S --> H2["Head 2: attention, output n x 64"]
    S -.-> HD["head 3 sampai 7"]
    HD -.-> C
    H1 --> C["Concat: n x 512"]
    H2 --> C
    C --> O["Proyeksi W_O: 512 x 512"]
    O --> Y["Output: n x 512"]
```

**Penjelasan**: input berdimensi penuh diproyeksikan, lalu *saluran output* proyeksi dipecah menjadi 8 subruang berdimensi 64 (ekuivalensi matriks blok, Subbagian 4.2). Setiap head menghasilkan $n \times 64$; concatenation mengembalikan $8 \times 64 = 512$; $W^O$ mengaduk kembali informasi antar head. Dimensi masuk = dimensi keluar = $d_{\text{model}}$: inilah alasan anggaran bersifat tetap.

### 6.2 Ilustrasi Reshape Tensor (implementasi)

```text
Q = X W_Q                : (n, 512)
reshape                  : (n, 512)  -> (n, 8, 64)
transpose                : (n, 8, 64) -> (8, n, 64)   # 8 head diproses batch
attention per head       : skor (8, n, n) ; output (8, n, 64)
transpose + reshape balik: (8, n, 64) -> (n, 8, 64) -> (n, 512)
kalikan W_O              : (n, 512)
```

**Penjelasan**: tidak ada penyalinan/pembelahan bobot saat runtime — hanya reinterpretasi bentuk tensor. Ini menegaskan bahwa "head" adalah **struktur logis pada saluran proyeksi**, bukan modul fisik terpisah.

### 6.3 Peta Trade-off $h$ vs $d_{\text{head}}$

```mermaid
flowchart LR
    D["d_model tetap"] --> H["h dinaikkan"]
    H --> B["Jumlah subruang paralel bertambah"]
    H --> A["d_head = d_model / h mengecil"]
    B --> B1["Lebih banyak pola relasi terspesialisasi"]
    A --> A1["Kapasitas per head menurun"]
    A1 --> A2["Low-rank bottleneck: rank skor <= d_head"]
    A1 --> A3["Redundansi antar head meningkat"]
    B1 --> K["Optimum empiris di tengah, misal h = 8 pada d_model = 512"]
    A2 --> K
    A3 --> K
```

**Penjelasan**: dua cabang consequences bertemu pada satu kesimpulan: kualitas optimum berada di tengah (bandingkan Table 3(A), Subbagian 4.4). Parameter dan FLOPs **tidak** muncul di diagram ini karena invarian terhadap $h$ — yang berubah hanyalah *distribusi* kapasitas.

### 6.4 Spektrum MHA → GQA → MQA (jumlah head KV)

```mermaid
flowchart TD
    subgraph MHA["MHA: h_q = 8, h_kv = 8"]
        direction LR
        mq1["Q1"] --- mk1["KV1"]
        mq2["Q2"] --- mk2["KV2"]
        mq8["Q8"] --- mk8["KV8"]
    end
    subgraph GQA["GQA: h_q = 8, h_kv = 2"]
        direction LR
        gq1["Q1 sampai Q4"] --- gk1["KV1"]
        gq2["Q5 sampai Q8"] --- gk2["KV2"]
    end
    subgraph MQA["MQA: h_q = 8, h_kv = 1"]
        direction LR
        aq["Q1 sampai Q8"] --- ak["KV1"]
    end
    MHA --> GQA
    GQA --> MQA
```

**Penjelasan**: panah antar-blok menyatakan arah pengurangan $h_{kv}$ (bukan aliran data). Jumlah *query head* tetap 8; yang disharing adalah proyeksi K/V. Ukuran KV cache menyusut proporsional terhadap $h_{kv}$ sesuai (P7), sementara $d_{\text{head}}$ dan $h_q$ tidak berubah [8](#Referensi), [9](#Referensi).

---

## 7. Contoh Numerik dan Ilustrasi Praktis

### 7.1 Contoh 1 — Konfigurasi dan Bentuk Tensor (Transformer *base*, $n=10$)

Diberikan $d_{\text{model}}=512$, $h=8$, $n=10$. Langkah: $d_{\text{head}} = 512/8 = 64$.

| Tensor | Bentuk | Keterangan |
|---|---|---|
| $X$ | $10 \times 512$ | 10 token, tiap token 512-dim |
| $W_i^Q, W_i^K, W_i^V$ (per head) | $512 \times 64$ | 3 matriks × 8 head |
| $Q_i, K_i, V_i$ | $10 \times 64$ | hasil proyeksi head $i$ |
| Skor $Q_iK_i^\top$ | $10 \times 10$ | skala $1/\sqrt{64} = 1/8$ |
| $\text{head}_i$ | $10 \times 64$ | setelah softmax·V |
| Concat | $10 \times 512$ | $8 \times 64 = 512$ |
| $W^O$ | $512 \times 512$ | kembali ke residual stream |
| Output | $10 \times 512$ | sama dengan input |

**Interpretasi**: seluruh aliran dimensi konsisten; mengubah $h$ menjadi 16 akan mengubah 64 menjadi 32 di semua baris per-head, tanpa mengubah baris input/output.

### 7.2 Contoh 2 — Ekuivalensi Proyeksi Blok (dapat dihitung tangan)

Ambil $d_{\text{model}}=4$, $h=2 \Rightarrow d_{\text{head}}=2$, dua token:

$$
X = \begin{bmatrix} 1&0&1&0 \\ 0&1&0&1 \end{bmatrix}, \qquad
W^Q = \begin{bmatrix} 1&2&3&4 \\ 5&6&7&8 \\ 9&10&11&12 \\ 13&14&15&16 \end{bmatrix}
$$

**Langkah 1** — proyeksi besar: baris 1 $X$ = baris1 + baris3 dari $W^Q$ = $[10,12,14,16]$; baris 2 = baris2 + baris4 = $[18,20,22,24]$:

$$
Q = XW^Q = \begin{bmatrix} 10&12&14&16 \\ 18&20&22&24 \end{bmatrix}
$$

**Langkah 2** — proyeksi per head: $W_1^Q$ = 2 kolom pertama, $W_2^Q$ = 2 kolom terakhir:

$$
Q_1 = XW_1^Q = \begin{bmatrix} 10&12 \\ 18&20 \end{bmatrix}, \qquad
Q_2 = XW_2^Q = \begin{bmatrix} 14&16 \\ 22&24 \end{bmatrix}
$$

**Langkah 3** — verifikasi: $[\,Q_1 \mid Q_2\,] = Q$. ✔

**Interpretasi**: memecah kolom $W^Q$ persis mereproduksi proyeksi per head; kedua head membaca **seluruh** 4 dimensi input. Ini bukti konkret klaim Subbagian 4.2 dan koreksi miskonsepsi "head memproses potongan input".

### 7.3 Contoh 3 — Invariansi Parameter ($d_{\text{model}}=512$, tanpa bias)

Perhitungan bertahap untuk $h=8$: QKV per head $= 3 \times 512 \times 64 = 98.304$; total QKV $= 8 \times 98.304 = 786.432$; $W^O = 512 \times 512 = 262.144$; **total $= 1.048.576$**.

| $h$ | $d_{\text{head}}$ | QKV per head | Total QKV | $W^O$ | **Total** |
|---|---|---|---|---|---|
| 1 | 512 | 786.432 | 786.432 | 262.144 | **1.048.576** |
| 2 | 256 | 393.216 | 786.432 | 262.144 | **1.048.576** |
| 4 | 128 | 196.608 | 786.432 | 262.144 | **1.048.576** |
| 8 | 64 | 98.304 | 786.432 | 262.144 | **1.048.576** |
| 16 | 32 | 49.152 | 786.432 | 262.144 | **1.048.576** |
| 32 | 16 | 24.576 | 786.432 | 262.144 | **1.048.576** |
| 64 | 8 | 12.288 | 786.432 | 262.144 | **1.048.576** |

Verifikasi: $4 d_{\text{model}}^2 = 4 \times 512^2 = 1.048.576$. ✔ **Interpretasi**: kolom total konstan — $h$ hanya memindahkan parameter antar blok, sesuai (P4).

### 7.4 Contoh 4 — Biaya Komputasi dan Titik Silang ($n=1024$, $d_{\text{model}}=512$)

- Proyeksi: $4 n d_{\text{model}}^2 = 4 \times 1024 \times 512^2 = 1.073.741.824$ MAC.
- Attention: skor $= h \cdot n^2 d_{\text{head}} = 8 \times 1024^2 \times 64 = 536.870.912$ MAC; konteks $AV$ sama besar; total $= 1.073.741.824$ MAC — **identik untuk $h=1, 8,$ atau $32$** (hitung ulang: $32 \times 1024^2 \times 16$ menghasilkan angka yang sama).
- Total $\approx 2{,}15 \times 10^9$ MAC $\approx 4{,}3$ GFLOP (1 MAC = 2 FLOP).

Rasio attention/proyeksi $= n/(2 d_{\text{model}})$: untuk $n=128 \Rightarrow 0{,}125$; $n=1024 \Rightarrow 1$ (kedua suku seimbang); $n=8192 \Rightarrow 8$ (attention mendominasi). **Interpretasi**: pilihan $h$ tidak mengubah anggaran compute; panjang konteks-lah yang mengubah titik berat biaya.

### 7.5 Contoh 5 — Keterbagian: Memilih $h$ untuk $d_{\text{model}}=768$

Pembagi bulat 768: 1, 2, 3, 4, 6, 8, **12**, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 768.

- BERT-base/GPT-2-class memilih $h=12 \Rightarrow d_{\text{head}} = 768/12 = 64$ ✔ (konfigurasi BERT: L=12, H=768, A=12 [5](#Referensi)).
- $h=10 \Rightarrow 768/10 = 76{,}8$ ✘ — bukan integer; `nn.MultiheadAttention` akan gagal pada assert keterbagian [10](#Referensi).

**Interpretasi**: $h$ yang sah adalah pembagi $d_{\text{model}}$; praktik umum mengunci $d_{\text{head}} \in \{64, 128\}$ lalu menurunkan $h$.

### 7.6 Contoh 6 — Low-Rank Bottleneck dan Konvensi yang Dilonggarkan

1. **Bottleneck**: $n=100$, $d_{\text{model}}=512$, $h=32 \Rightarrow d_{\text{head}}=16$. Rank logit $\le 16 < 100$: head tidak dapat mengekspresikan distribusi perhatian arbitrer atas 100 token [2](#Referensi). Menaikkan $h$ lagi memperburuk; solusi Bhojanapalli et al. adalah memperbesar ukuran head mengikuti $n$, lepas dari $h$.
2. **T5-11B**: $d_{\text{model}}=1024$, $h=128$, $d_{kv}=128 \Rightarrow h \cdot d_{kv} = 16.384$. Parameter MHA $= 3 \cdot 1024 \cdot 16384 + 16384 \cdot 1024 = 67.108.864$, yaitu **16×** dari $4 d_{\text{model}}^2 = 4.194.304$ [7](#Referensi), [11](#Referensi). **Interpretasi**: melonggarkan konvensi partisi membeli kapasitas attention ekstra dengan harga parameter — bukti bahwa (P1) adalah pilihan desain.

### 7.7 Contoh 7 — KV Cache: MHA vs GQA (gaya Llama-3 8B)

Parameter: $L=32$, $h_q=32$, $h_{kv}=8$, $d_{\text{head}}=128$, fp16 ($b=2$) [12](#Referensi).

- Per token per lapisan (GQA): $2 \times 8 \times 128 \times 2 = 4.096$ B $= 4$ KiB.
- Per token seluruh lapisan: $32 \times 4.096 = 131.072$ B $= \mathbf{128}$ **KiB/token**.
- Konteks $n=8192$: $131.072 \times 8192 = 1.073.741.824$ B $= \mathbf{1}$ **GiB**.
- Jika MHA murni ($h_{kv}=32$): $512$ KiB/token $\Rightarrow \mathbf{4}$ **GiB** untuk $n=8192$ — **4× lebih besar**, persis rasio $h_q/h_{kv} = 32/8$.

**Interpretasi**: pada model modern, keputusan tentang head bukan hanya soal kualitas — ia menentukan biaya memori serving secara linear melalui (P7).

### 7.8 Tabel Konfigurasi Model Nyata (verifikasi hubungan $h \cdot d_{\text{head}}$ vs $d_{\text{model}}$)

| Model | $d_{\text{model}}$ | $h$ (query) | $d_{\text{head}}$ | $h \cdot d_{\text{head}}$ | $= d_{\text{model}}$? | Sumber |
|---|---|---|---|---|---|---|
| Transformer base | 512 | 8 | 64 | 512 | ✔ | [1](#Referensi) |
| Transformer big | 1024 | 16 | 64 | 1024 | ✔ | [1](#Referensi) |
| BERT-base | 768 | 12 | 64 | 768 | ✔ | [5](#Referensi) |
| BERT-large | 1024 | 16 | 64 | 1024 | ✔ | [5](#Referensi) |
| GPT-3 175B | 12288 | 96 | 128 | 12288 | ✔ | [6](#Referensi) |
| T5-base | 768 | 12 | 64 | 768 | ✔ | [11](#Referensi) |
| T5-11B | 1024 | 128 | 128 | 16384 | ✘ (sengaja) | [7](#Referensi), [11](#Referensi) |
| Llama-2 7B | 4096 | 32 | 128 | 4096 | ✔ ($h_{kv}=32$) | [14](#Referensi) |
| Llama-3 8B | 4096 | 32 | 128 | 4096 | ✔ ($h_{kv}=8$, GQA) | [12](#Referensi) |

**Interpretasi**: konvensi (P1) sangat konsisten lintas generasi model ($d_{\text{head}}$ praktis selalu 64 atau 128), namun bukan keharusan universal (T5-11B), dan jumlah head KV dapat berbeda dari head query (Llama-3).

---

## 8. Ringkasan dan Poin Kunci

1. **Hubungan inti**: di bawah konvensi standar, $d_{\text{head}} = d_{\text{model}}/h$; produk $h \cdot d_{\text{head}}$ adalah anggaran representasi yang tetap. $h$ dan $d_{\text{head}}$ berbanding terbalik.
2. **Invariansi**: parameter MHA $= 4 d_{\text{model}}^2$ dan biaya komputasi $\approx 4nd_{\text{model}}^2 + 2n^2 d_{\text{model}}$ — keduanya **tidak bergantung pada $h$**. Menambah head = mengalokasikan ulang kapasitas, bukan menambahnya.
3. **Ekuivalensi blok**: $h$ proyeksi kecil ≡ satu proyeksi besar + reshape; setiap head membaca seluruh input, pembagian terjadi di saluran output.
4. **Trade-off**: $h$ besar → banyak subruang terspesialisasi, tetapi $d_{\text{head}}$ kecil → low-rank bottleneck ($\operatorname{rank} \le d_{\text{head}}$) dan redundansi. Optimum empiris di tengah (Table 3(A): $h=8$–16 untuk $d_{\text{model}}=512$).
5. **Konvensi ≠ hukum**: yang wajib hanyalah $W^O: h \cdot d_v \to d_{\text{model}}$; T5 melonggarkan partisi, MQA/GQA melonggarkan $h_{kv} = h_q$.
6. **Keterbagian** $h \mid d_{\text{model}}$ adalah kendala implementasi (PyTorch), bukan kendala matematis.
7. **Dampak serving**: jumlah head KV dan $d_{\text{head}}$ menentukan ukuran KV cache secara linear: $M_{\text{KV}} = 2 L n h_{kv} d_{\text{head}} b$.
8. **Resep desain praktis**: pilih $d_{\text{model}}$ dari anggaran → pilih $d_{\text{head}} \in [64, 128]$ → $h = d_{\text{model}}/d_{\text{head}}$ (bulat) → pertimbangkan GQA untuk inferensi.

---

## 9. Kartu Referensi Cepat (Cheatsheet)

**Definisi kilat**

| Istilah | Arti |
|---|---|
| $d_{\text{model}}$ | lebar embedding / residual stream |
| $h$ | jumlah head paralel |
| $d_{\text{head}}$ ($=d_k=d_v$) | dimensi subruang per head |
| $W^O$ | pencampur antar head, $h d_v \to d_{\text{model}}$ |
| $h_{kv}$ | jumlah head K/V (GQA/MQA) |

**Persamaan esensial**

| Persamaan | Rumus | Kondisi |
|---|---|---|
| Partisi | $d_{\text{head}} = d_{\text{model}}/h$ | konvensi standar |
| Bentuk umum | $W^O \in \mathbb{R}^{h d_v \times d_{\text{model}}}$ | selalu |
| Parameter | $P = 4 d_{\text{model}}^2$ | konvensi, tanpa bias |
| Komputasi | $4 n d_{\text{model}}^2 + 2 n^2 d_{\text{model}}$ MAC | self-attention |
| Rasio biaya | attention/proyeksi $= n/(2 d_{\text{model}})$ | — |
| Batas rank | $\operatorname{rank}(Q_iK_i^\top) \le d_{\text{head}}$ | proyeksi linear |
| KV cache | $2 L n h_{kv} d_{\text{head}} b$ byte | decoding autoregresif |
| Skala attention | $1/\sqrt{d_k}$ | per head |

**Aturan praktis**

- $h$ sah ⇔ $d_{\text{model}} \bmod h = 0$ (implementasi standar, mis. PyTorch).
- $d_{\text{head}}$ umum: **64** (Transformer/BERT/T5-base) atau **128** (GPT-3/Llama).
- Contoh hafalan: $512/8=64$; $768/12=64$; $1024/16=64$; $4096/32=128$; $12288/96=128$.
- $h$ naik ⇒ parameter/FLOPs **tetap**, kapasitas per head **turun**.
- Konteks panjang ($n \gg d_{\text{head}}$): waspadai low-rank bottleneck.
- Inferensi hemat memori: kurangi $h_{kv}$ (GQA/MQA), bukan $d_{\text{head}}$.

---

## 10. Evaluasi Pemahaman

> [!question] Soal 1 (Konseptual)
> Sebuah tim mengubah konfigurasi dari ($d_{\text{model}}=512$, $h=8$) menjadi ($d_{\text{model}}=512$, $h=16$) dan mengklaim "model kami sekarang punya dua kali kapasitas attention karena head-nya dua kali lipat". Evaluasi klaim tersebut secara matematis dan jelaskan apa yang sebenarnya berubah.

> [!question] Soal 2 (Numerik)
> Anda merancang lapisan MHA dengan $d_{\text{model}}=1024$ dan menginginkan $d_{\text{head}}=128$. (a) Berapa $h$? (b) Hitung total parameter MHA tanpa bias. (c) Rekan Anda mengusulkan $h=12$ untuk $d_{\text{model}}$ yang sama — apakah dapat dijalankan pada implementasi standar? Jelaskan.

> [!question] Soal 3 (Analitis)
> Model dengan $d_{\text{model}}=512$, $h=8$ dipakai untuk dokumen sepanjang $n=4096$ token. (a) Hitung batas rank matriks logit per head dan bandingkan dengan $n$. (b) Jelaskan mengapaSimply menambah $h$ tidak menyelesaikan masalah ekspresivitas ini. (c) Apa solusi yang diusulkan Bhojanapalli et al., dan apa harganya?

> [!question] Soal 4 (Numerik)
> Model decoder: $L=32$, $h_q=32$, $h_{kv}=8$, $d_{\text{head}}=128$, fp16, konteks $n=4096$. (a) Hitung ukuran KV cache dalam MiB. (b) Berapa ukurannya jika model memakai MHA penuh ($h_{kv}=32$)? (c) Jelaskan mengapa rasionya persis sebesar itu.

> [!question] Soal 5 (Analitis)
> T5-11B memiliki $d_{\text{model}}=1024$, $h=128$, $d_{kv}=128$, sehingga $h \cdot d_{kv} = 16384 \ne d_{\text{model}}$. (a) Apakah ini melanggar persamaan (P2)? Jelaskan bentuk $W^O$-nya. (b) Hitung parameter MHA-nya dan bandingkan dengan nilai konvensi $4 d_{\text{model}}^2$. (c) Pelajaran apa yang diambil tentang status persamaan $d_{\text{head}} = d_{\text{model}}/h$?

---

## 11. Jawaban dan Pembahasan Evaluasi

### Jawaban 1

**Klaim tersebut salah.** Di bawah konvensi $d_k=d_v=d_{\text{model}}/h$, total parameter MHA $= 4 d_{\text{model}}^2 = 4 \times 512^2 = 1.048.576$ untuk **kedua** konfigurasi (P4). Yang berubah: $d_{\text{head}}$ turun dari $512/8=64$ menjadi $512/16=32$ — setiap head bekerja di subruang dua kali lebih sempit. Komputasi attention juga tetap: $h \cdot n^2 d_{\text{head}} = n^2 d_{\text{model}}$. Jadi $h$ menggandakan **jumlah sudut pandang paralel**, bukan kapasitas; bahkan kapasitas *per head* justru berkurang (rank logit turun dari ≤64 menjadi ≤32), dan kualitas bisa menurun sebagaimana pada Table 3(A) ($h=32$: BLEU 25,4 vs $h=8$: 25,8) [1](#Referensi).

### Jawaban 2

(a) $h = d_{\text{model}}/d_{\text{head}} = 1024/128 = \mathbf{8}$.
(b) $P = 4 d_{\text{model}}^2 = 4 \times 1024^2 = 4 \times 1.048.576 = \mathbf{4.194.304}$ parameter. Cek komponen: QKV $= 3 \times 1024^2 = 3.145.728$; $W^O = 1024^2 = 1.048.576$; jumlah $= 4.194.304$ ✔.
(c) $1024/12 = 85{,}33\ldots$ bukan integer, sehingga $d_{\text{head}}$ tidak bulat. Implementasi standar menolak konfigurasi ini — PyTorch menegakkan `head_dim * num_heads == embed_dim` [10](#Referensi). Secara matematis MHA dengan $d_k$ non-integer memang tidak terdefinisi untuk pembagian rata; $h$ harus pembagi $d_{\text{model}}$.

### Jawaban 3

(a) $d_{\text{head}} = 512/8 = 64$, sehingga $\operatorname{rank}(Q_iK_i^\top) \le \min(4096, 64) = 64 \ll n = 4096$. Logit perhatian diproduksi melalui leher botol berdimensi 64 untuk matriks berukuran $4096 \times 4096$.
(b) Menambah $h$ pada $d_{\text{model}}$ tetap justru **mengecilkan** $d_{\text{head}}$ (mis. $h=16 \Rightarrow 32$), memperparah bottleneck; parameter dan komputasi tidak bertambah (invariansi), jadi tidak ada kapasitas baru yang dibeli.
(c) Bhojanapalli et al. mengusulkan **menetapkan ukuran head terhadap panjang sekuens dan independen terhadap jumlah head** (yaitu melonggarkan $d_{\text{head}} = d_{\text{model}}/h$, memperbesar $h \cdot d_{\text{head}}$ melebihi $d_{\text{model}}$) [2](#Referensi). Harganya: parameter dan komputasi proyeksi naik proporsional terhadap $h \cdot d_{\text{head}}$ — seperti terlihat pada T5-11B (Soal 5).

### Jawaban 4

(a) $M_{\text{KV}} = 2 L n h_{kv} d_{\text{head}} b = 2 \times 32 \times 4096 \times 8 \times 128 \times 2 = 536.870.912$ byte $= 536.870.912 / 2^{20} = \mathbf{512}$ **MiB**.
(b) MHA penuh: ganti $h_{kv}=32$: $2 \times 32 \times 4096 \times 32 \times 128 \times 2 = 2.147.483.648$ byte $= \mathbf{2048}$ **MiB** $= 2$ GiB.
(c) Rasio $= 2048/512 = 4 = h_q/h_{kv} = 32/8$, karena dalam (P7) semua faktor lain identik dan $M_{\text{KV}}$ linear terhadap $h_{kv}$ — setiap kelompok 4 query head berbagi satu pasang K/V, sehingga hanya seperempat tensor K/V yang perlu disimpan [9](#Referensi), [12](#Referensi).

### Jawaban 5

(a) **Tidak melanggar (P2).** Bentuk umum MHA hanya mensyaratkan $W^O \in \mathbb{R}^{h d_v \times d_{\text{model}}}$; di sini $W^O \in \mathbb{R}^{16384 \times 1024}$, memetakan hasil concatenation 16384-dim kembali ke residual stream 1024-dim. Yang dilanggar hanyalah **konvensi** $d_k = d_v = d_{\text{model}}/h$, bukan definisi arsitektur [7](#Referensi), [11](#Referensi).
(b) $P = h(2 d_{\text{model}} d_k + d_{\text{model}} d_v) + h d_v d_{\text{model}} = 3 \times 1024 \times 16384 + 16384 \times 1024 = 50.331.648 + 16.777.216 = \mathbf{67.108.864}$. Konvensi memberi $4 \times 1024^2 = 4.194.304$; rasio $= 67.108.864 / 4.194.304 = \mathbf{16}$ — sesuai faktor $h \cdot d_{kv} / d_{\text{model}} = 16384/1024 = 16$.
(c) Pelajaran: $d_{\text{head}} = d_{\text{model}}/h$ adalah **konvensi desain untuk menjaga anggaran biaya tetap konstan terhadap $h$**, bukan hukum matematis. Arsitekturnya bebas membeli kapasitas attention ekstra dengan memperbesar $h \cdot d_{\text{head}}$ — konsekuensinya parameter tidak lagi invarian terhadap $h$.

---

## Referensi

1. Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS 2017. https://arxiv.org/abs/1706.03762 — §3.2.2 (definisi MHA, $h=8$, $d_k=d_v=d_{\text{model}}/h=64$, invariansi biaya), Table 3(A) (ablation jumlah head), base/big config.
2. Bhojanapalli, S., Yun, C., Rawat, A. S., Reddi, S. J., & Kumar, S. (2020). *Low-Rank Bottleneck in Multi-head Attention Models*. ICML 2020. https://arxiv.org/abs/2002.07028
3. Michel, P., Levy, O., & Neubig, G. (2019). *Are Sixteen Heads Really Better than One?* NeurIPS 2019. https://arxiv.org/abs/1905.10650
4. Voita, E., Talbot, D., Moiseev, F., Sennrich, R., & Titov, I. (2019). *Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned*. ACL 2019. https://aclanthology.org/P19-1580/
5. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL 2019. https://arxiv.org/abs/1810.04805 — konfigurasi L=12/H=768/A=12 dan L=24/H=1024/A=16; lihat juga https://github.com/google-research/bert
6. Brown, T. B., et al. (2020). *Language Models are Few-Shot Learners* (GPT-3). NeurIPS 2020. https://arxiv.org/abs/2005.14165 — Table 2.1: 175B, $d_{\text{model}}=12288$, 96 head, $d_{\text{head}}=128$.
7. Raffel, C., et al. (2020). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (T5). JMLR 21. https://arxiv.org/abs/1910.10683 — $d_{kv}$ dan jumlah head per ukuran model.
8. Shazeer, N. (2019). *Fast Transformer Decoding: One Write-Head is All You Need*. https://arxiv.org/abs/1911.02150 — Multi-Query Attention.
9. Ainslie, J., et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. EMNLP 2023. https://arxiv.org/abs/2305.13245
10. PyTorch Documentation. *torch.nn.MultiheadAttention*. https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html — `embed_dim` dibagi ke `num_heads`; kendala keterbagian.
11. Hugging Face. *T5 — transformers documentation*. https://huggingface.co/docs/transformers/model_doc/t5 — `d_kv` (default 64), `inner_dim = num_heads × d_kv`.
12. Meta. *Meta-Llama-3-8B model card*. https://huggingface.co/meta-llama/Meta-Llama-3-8B — GQA pada 8B/70B; konfigurasi 4096/32 head/8 KV head.
13. Open Knowledge Format. *OKF Specification v0.3 (SPEC.md)*. https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md (diakses 1 Januari 2027).
14. Touvron, H., et al. (2023). *Llama 2: Open Foundation and Fine-Tuned Chat Models*. https://arxiv.org/abs/2307.09288 — 7B: $d_{\text{model}}=4096$, 32 head.