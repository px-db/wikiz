---
id: okf:concept:transformer-llm:transformer-architecture:multi-head-attention:multiple-attention-heads
type: Learning Material
title: Multiple Attention Heads
description: Materi pembelajaran tentang mekanisme multiple attention heads pada Multi-Head Attention dalam arsitektur Transformer, dari konsep prasyarat hingga formulasi matematis, diagram, dan contoh numerik terverifikasi.
tags: [ai, deep-learning, transformer, attention, multi-head-attention, nlp]
status: draft
generated: { by: "assistant/claude", at: "2026-12-30T00:00:00Z" }
sources:
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Attention Is All You Need"
    author: "team:vaswani-et-al"
  - id: bahdanau2015
    resource: https://arxiv.org/abs/1409.0473
    title: "Neural Machine Translation by Jointly Learning to Align and Translate"
    author: "team:bahdanau-et-al"
  - id: michel2019
    resource: https://arxiv.org/abs/1905.10650
    title: "Are Sixteen Heads Really Better than One?"
    author: "team:michel-levy-neubig"
  - id: voita2019
    resource: https://arxiv.org/abs/1905.09418
    title: "Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned"
    author: "team:voita-et-al"
  - id: shazeer2019
    resource: https://arxiv.org/abs/1911.02150
    title: "Fast Transformer Decoding: One Write-Head is All You Need"
    author: "human:shazeer"
  - id: ainslie2023
    resource: https://arxiv.org/abs/2305.13245
    title: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"
    author: "team:ainslie-et-al"
  - id: devlin2018
    resource: https://arxiv.org/abs/1810.04805
    title: "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
    author: "team:devlin-et-al"
  - id: dosovitskiy2020
    resource: https://arxiv.org/abs/2010.11929
    title: "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"
    author: "team:dosovitskiy-et-al"
  - id: pytorch-mha
    resource: https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html
    title: "torch.nn.MultiheadAttention — PyTorch documentation"
    author: "team:pytorch"
  - id: alammar2018
    resource: https://jalammar.github.io/illustrated-transformer/
    title: "The Illustrated Transformer"
    author: "human:jalammar"
  - id: okf-spec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: "Open Knowledge Format (OKF) Specification v0.3"
    author: "team:okf-maintainers"
x-claude-chapter: "Multi-Head Attention"
x-claude-language: "id"
---

# Multiple Attention Heads

> [!info] Konteks Materi
> Materi ini adalah subbab dari bab [Multi-Head Attention](multi-head-attention.md) dalam bundle pengetahuan Transformer. Fokus pembahasan: **mengapa dan bagaimana beberapa attention head dijalankan secara paralel**, proyeksi per-head, penggabungan (*concatenation*), proyeksi output, serta konsekuensi matematis dan komputasionalnya. Mekanisme inti per-head dibahas sebagai prasyarat dan ditautkan ke [Scaled Dot-Product Attention](scaled-dot-product-attention.md). Tautan ke konsep sibling yang belum ditulis adalah wajar dan ditoleransi oleh OKF v0.3 §6.1.[^okf-spec]

> [!note] Catatan Kepatuhan OKF (Open Knowledge Format)
> Dokumen ini disusun mengikuti **OKF v0.3** yang diverifikasi langsung dari `SPEC.md` repositori resmi pada 30 Desember 2026.[^okf-spec]
> - **Terpenuhi:** frontmatter YAML dengan satu-satunya kunci wajib `type` (§4.1); body CommonMark + tabel GFM + footnote `[^label]` (§4.2); provenance melalui `sources` dengan atribusi per klaim memakai footnote berlabel `id` sumber (§5.1), **tanpa daftar sitasi di body** (§4.2); `generated` dengan konvensi actor `<producer>/<version>` (§5.2, §7); timestamp RFC 3339 (§5); `status: draft` karena belum direviu (§5.4).
> - **Trust tier:** tidak ada peristiwa `verified`, sehingga menurut §5.3 dokumen ini berstatus **unverified** — konten dihasilkan AI dan sebaiknya direviu manusia sebelum dijadikan rujukan produksi. `stale_after` sengaja tidak diisi karena tanggal reviu tidak diketahui (§5.5: jangan mengarang tanggal).
> - **Limitasi yang diidentifikasi secara eksplisit:**
>   1. Notasi matematika `$...$` / `$$...$$` adalah ekstensi MathJax **Obsidian**, di luar dialek CommonMark+GFM yang direkomendasikan OKF §4.2 (anjuran *SHOULD*, bukan larangan mutlak). Pada konsumen OKF non-Obsidian, rumus terdegradasi menjadi teks LaTeX mentah yang tetap terbaca.
>   2. Diagram **Mermaid** ditulis sebagai *fenced code block* standar CommonMark (compliant); rendering menjadi diagram bergantung konsumen (Obsidian mendukung secara native).
>   3. Callout `> [!note]` adalah ekstensi Obsidian; pada konsumen CommonMark murni tampil sebagai *blockquote* biasa (degradasi mulus).
>   4. `[[WikiLinks]]` **bukan link dalam OKF** (§6.1). Karena itu, seluruh tautan antar-konsep memakai Markdown link standar (yang juga berfungsi di Obsidian); wikilink hanya disediakan pada catatan navigasi Obsidian terpisah di akhir dokumen.
>   5. Heading konvensional `# Schema` dan `# Computation` (§4.2) tidak diterapkan karena konsep ini bersifat abstrak (bukan aset berskema atau komputasi teratestasi); heading konvensional `# Examples` diwujudkan sebagai Bagian 7 dalam Bahasa Indonesia.

---

## 1. Pengetahuan Prasyarat dan Fondasi

Bagian ini membekali pembaca yang memiliki pengetahuan teknis dasar, tetapi belum mendalami attention.

### 1.1 Aljabar Linear: Vektor, Matriks, dan Dot Product

- **Vektor** $x \in \mathbb{R}^{d}$ adalah daftar $d$ bilangan; dalam deep learning, satu token direpresentasikan sebagai vektor berdimensi $d_{\text{model}}$.
- **Dot product** antara dua vektor $q, k \in \mathbb{R}^{d_k}$:

$$
q \cdot k = \sum_{i=1}^{d_k} q_i k_i
$$

  Dibaca: "q dot k sama dengan jumlah dari perkalian komponen-komponen yang bersesuaian." Dot product mengukur **kemiripan arah**: makin selaras dua vektor, makin besar nilainya. Inilah dasar skor attention.
- **Perkalian matriks** $C = AB$ dengan $A \in \mathbb{R}^{n \times d}$, $B \in \mathbb{R}^{d \times m}$ menghasilkan $C \in \mathbb{R}^{n \times m}$; setiap elemen $C_{ij}$ adalah dot product baris ke-$i$ dari $A$ dengan kolom ke-$j$ dari $B$. Seluruh skor attention untuk semua pasangan token dihitung sekaligus dengan satu perkalian matriks $QK^{\top}$.
- **Transpose** $K^{\top}$ menukar baris dan kolom, sehingga $(n \times d_k)(d_k \times m) = (n \times m)$.

### 1.2 Softmax

Softmax mengubah vektor skor riil menjadi **distribusi probabilitas** (semua positif, berjumlah 1). Intuisi: skor besar mendapat probabilitas besar secara eksponensial. Formula formal dibahas di Bagian 5. Dalam attention, softmax dilakukan **per baris**: setiap query memiliki distribusinya sendiri atas seluruh key.

### 1.3 Embedding dan Ruang Representasi Terdistribusi

Token (kata/subkata) dipetakan ke vektor kontinu (*embedding*). Informasi tidak disimpan pada satu dimensi tunggal, melainkan **terdistribusi** across banyak dimensi: sebagian dimensi dapat mengodekan aspek sintaksis, semantik, posisi, dan sebagainya. Subhimpunan/arah tertentu dalam ruang ini disebut **representation subspace** — konsep kunci untuk memahami mengapa head yang berbeda dapat "melihat" hal yang berbeda.

### 1.4 Proyeksi Linear Terlatih (Learned Linear Projection)

Proyeksi linear adalah perkalian dengan matriks bobot yang **dipelajari melalui gradient descent**: $q = x W^{Q}$. Proyeksi dapat menyeleksi, mencampur, dan mentransformasi fitur — ia mendefinisikan "kacamata" yang dipakai model untuk membaca representasi. Setiap attention head memiliki tiga matriks proyeksinya sendiri ($W_i^Q, W_i^K, W_i^V$).

### 1.5 Mekanisme Attention Dasar: Query, Key, Value

Attention pertama kali populer pada neural machine translation berbasis RNN melalui mekanisme *align-and-translate*.[^bahdanau2015] Analogi sistem pencarian (*information retrieval*):

| Istilah | Analogi | Peran teknis |
|---|---|---|
| **Query (Q)** | Kata kunci pencarian | "Apa yang sedang saya cari?" — milik token yang sedang diproses |
| **Key (K)** | Judul/label dokumen | "Apa yang saya tawarkan untuk dicocokkan?" — milik setiap token sumber |
| **Value (V)** | Isi dokumen | "Informasi apa yang saya berikan jika dipilih?" |

Output attention = **rata-rata berbobot value**, dengan bobot dari kecocokan query–key. Transformer mengganti seluruh rekurensi dengan mekanisme ini (*self-attention*).[^vaswani2017]

### 1.6 Varians dari Jumlah Variabel Acak Independen

Jika $Z_1, \dots, Z_{d_k}$ independen, maka $\mathrm{Var}\left(\sum_i Z_i\right) = \sum_i \mathrm{Var}(Z_i)$. Fakta statistik elementer ini menjelaskan mengapa dot product berdimensi tinggi membesar, dan mengapa faktor skala $\sqrt{d_k}$ diperlukan (Bagian 5.6).

### 1.7 Kompleksitas Komputasi dan Operasi Tensor

Notasi $\mathcal{O}(\cdot)$ menyatakan pertumbuhan biaya terhadap ukuran input. Perkalian matriks $(n \times d)(d \times m)$ membutuhkan $\mathcal{O}(ndm)$ operasi *multiply–accumulate* (MAC). Operasi tensor modern (reshape, transpose, batched matmul) memungkinkan banyak perhitungan kecil dijalankan **paralel** di GPU — kunci efisiensi multiple heads.

### 1.8 Peta Prasyarat → Topik

| Prasyarat | Relevansi langsung terhadap Multiple Attention Heads |
|---|---|
| Dot product & perkalian matriks | Skor kompatibilitas $QK^{\top}$ dan seluruh proyeksi per-head |
| Softmax | Distribusi perhatian per query, per head |
| Embedding & subspace | Setiap head bekerja pada subruang representasi berbeda |
| Proyeksi linear terlatih | $W_i^Q, W_i^K, W_i^V$ mendefinisikan identitas tiap head |
| Varians jumlah independen | Justifikasi penskalaan $1/\sqrt{d_k}$ |
| Kompleksitas & operasi tensor | Paritas biaya multi-head vs single-head; paralelisme $h$ head |
| Konsep Q–K–V | Bahan baku yang diproyeksikan dan diproses tiap head |

---

## 2. Rumusan Masalah dan Motivasi

### 2.1 Masalah yang Ingin Diselesaikan

Bahasa (dan data sekuensial umumnya) mengandung **banyak jenis relasi secara simultan**: ketergantungan sintaksis, koreferensi, hubungan semantik, kedekatan posisi, dan sebagainya. Sebuah mekanisme perhatian harus memutuskan, untuk setiap token, informasi mana dari token lain yang relevan — dan relevansi itu **multidimensi**.

### 2.2 Mengapa Masalah Ini Muncul: Keterbatasan Single-Head Attention

Dengan **satu** attention head, setiap query menghasilkan **satu** distribusi softmax atas seluruh key, lalu outputnya adalah **satu rata-rata berbobot** value. Konsekuensinya:

1. **Kompetisi antar-relasi.** Semua jenis relasi harus berbagi satu "anggaran" probabilitas yang berjumlah 1. Jika token perlu memperhatikan subjek (sintaksis) *dan* anteseden pronomina (koreferensi) *dan* tetangga posisi secara bersamaan, satu distribusi harus mengompromikan semuanya.
2. **Averaging menghambat resolusi.** Mencampur value dari berbagai peran ke dalam satu rata-rata mengaburkan informasi. Penulis Transformer menyatakan bahwa multi-head attention memungkinkan model "*jointly attend to information from different representation subspaces at different positions*", dan bahwa "*with a single attention head, averaging inhibits this*".[^vaswani2017]

> [!example] Ilustrasi konseptual (bukan hasil eksperimen)
> Pada kalimat "*The animal didn't cross the street because **it** was too tired*", token *it* idealnya одновременно memperhatikan: (a) *animal* (koreferensi), (b) *was* (struktur predikat), (c) posisi terdekat (konteks lokal). Satu distribusi perhatian harus merata-ratakan ketiganya; beberapa head dapat mengalokasikan masing-masing relasi ke head terpisah.

### 2.3 Keterbatasan Pendekatan Sebelumnya

| Pendekatan | Keterbatasan |
|---|---|
| RNN/LSTM encoder–decoder | Komputasi sekuensial $\mathcal{O}(n)$ langkah; jalur informasi antar-token jauh berpanjang $\mathcal{O}(n)$; sulit paralel.[^vaswani2017] |
| Attention aditif single-context (Bahdanau) | Satu distribusi konteks per langkah; tetap terikat rekurensi.[^bahdanau2015] |
| Single-head scaled dot-product penuh ($d_{\text{model}}$) | Paralel, tetapi hanya satu distribusi per query — masalah averaging di atas tetap ada |
| $h$ head berdimensi penuh $d_{\text{model}}$ | Mengatasi averaging, tetapi biaya komputasi dan parameter membengkak $\approx h$ kali lipat |

### 2.4 Mengapa Multiple Heads dengan Dimensi Tereduksi Adalah Solusinya

Solusi Transformer: jalankan $h$ head paralel, tetapi **proyeksikan** Q, K, V ke dimensi $d_k = d_v = d_{\text{model}}/h$ per head. Karena setiap head berbiaya $1/h$, total biaya $\approx$ sama dengan single-head berdimensi penuh — model memperoleh **keragaman perspektif secara "gratis"** dalam anggaran komputasi yang sama.[^vaswani2017]

### 2.5 Signifikansi Praktis

Multi-head attention adalah blok fundamental di balik machine translation modern,[^vaswani2017] model bahasa pra-latih seperti BERT,[^devlin2018] dan Vision Transformer untuk citra.[^dosovitskiy2020] Memahami mekanisme multiple heads berarti memahami komponen inti hampir seluruh arsitektur AI modern berbasis Transformer.

---

## 3. Definisi dan Konsep Inti

> [!abstract] Definisi formal
> **Definisi 1 — Attention function.** Fungsi yang memetakan sebuah query dan himpunan pasangan key–value menjadi output, dihitung sebagai *weighted sum* dari value, dengan bobot dari fungsi kompatibilitas antara query dan setiap key.[^vaswani2017]
>
> **Definisi 2 — Scaled dot-product attention.** Attention function dengan kompatibilitas berupa dot product yang diskalakan $1/\sqrt{d_k}$, dinormalisasi softmax (Persamaan 2, Bagian 5).
>
> **Definisi 3 — Attention head.** Satu instance attention yang bekerja pada triple $(Q, K, V)$ hasil **proyeksi linear terlatih miliknya sendiri** $(W_i^Q, W_i^K, W_i^V)$, sehingga head ke-$i$ beroperasi dalam subruang representasi berdimensi $d_k$ (query/key) dan $d_v$ (value).
>
> **Definisi 4 — Multiple attention heads / Multi-Head Attention (MHA).** Mekanisme yang menjalankan $h$ attention head **secara paralel** pada input yang sama, menggabungkan output tiap head dengan *concatenation*, lalu memproyeksikannya kembali ke dimensi $d_{\text{model}}$ dengan matriks $W^O$.[^vaswani2017]

### 3.1 Terminologi Kunci

| Istilah | Makna presisi |
|---|---|
| $d_{\text{model}}$ | Dimensi representasi utama model (lebar *residual stream*); seluruh sublayer menghasilkan output berdimensi ini |
| $h$ | Jumlah head paralel (Transformer base: $h=8$)[^vaswani2017] |
| $d_k$ | Dimensi query/key per head; standar: $d_k = d_{\text{model}}/h$ |
| $d_v$ | Dimensi value per head; standar: $d_v = d_{\text{model}}/h$ |
| *Representation subspace* | Subruang/arah dalam ruang fitur yang "dibaca" oleh suatu head melalui proyeksinya |
| *Concatenation* | Penyambungan vektor output head sepanjang dimensi fitur: $h$ vektor $d_v$ menjadi satu vektor $h \cdot d_v$ |
| $W^O$ | Matriks proyeksi output $\in \mathbb{R}^{h d_v \times d_{\text{model}}}$ yang mencampur kontribusi antar-head |
| *Self-attention* | Q, K, V berasal dari sequence yang sama |
| *Cross-attention* | Q dari satu sequence (decoder), K dan V dari sequence lain (encoder) |
| *Causal/masked attention* | Self-attention dengan larangan memperhatikan posisi masa depan |

### 3.2 Konsep yang Sering Tertukar

| Pasangan | Pembeda tegas |
|---|---|
| **Multi-head vs multi-layer** | Multi-head = paralel **di dalam satu** sublayer attention; multi-layer = penumpukan **kedalaman** blok secara berurutan |
| **MHA vs ensemble model** | Head dilatih *jointly* end-to-end dengan gradien yang mengalir melalui $W^O$ dan input bersama; bukan model independen yang dirata-rata |
| **$h$ head ber-$d_k$ vs $h$ head ber-$d_{\text{model}}$** | Standar MHA memakai $d_k = d_{\text{model}}/h$ (paritas biaya); head berdimensi penuh menggandakan biaya $\approx h$ kali |
| **Attention head vs KV head** | Pada MHA standar tiap head punya K/V sendiri; varian MQA/GQA membagikan K/V antar-head (Bagian 4.10)[^shazeer2019][^ainslie2023] |
| **Bobot attention vs penjelasan (explanation)** | Spesialisasi head (posisional, sintaksis, kata langka) adalah temuan **empiris** pada model terlatih,[^voita2019] bukan jaminan mekanistik bahwa bobot attention merupakan penjelasan kausal yang faithful |
| **$d_k$ vs $d_v$** | Secara formal boleh berbeda (skor vs isi); konfigurasi standar menyamakannya |

---

## 4. Penjelasan Teknis Terperinci

### 4.1 Intuisi: Tim Spesialis dengan Koordinator

Bayangkan sebuah komite yang membaca kalimat yang sama. Setiap anggota (*head*) memakai "kacamata" berbeda — satu fokus pada struktur gramatikal, satu pada rujukan entitas, satu pada kedekatan posisi. Tiap anggota menulis ringkasan singkat berdimensi $d_v$. Seorang koordinator ($W^O$) kemudian **mencampur** seluruh ringkasan menjadi satu laporan berdimensi $d_{\text{model}}$.

> [!warning] Status epistemik analogi
> Analogi "spesialis" adalah alat pedagogis. Secara mekanistik, head hanyalah proyeksi terlatih; tidak ada mekanisme yang *memaksa* spesialisasi. Bukti bahwa sebagian head memang terspesialisasi (posisional, sintaksis, kata langka) bersifat empiris dan terbatas pada model yang diteliti.[^voita2019]

### 4.2 Pipeline Langkah demi Langkah

Misalkan input $X \in \mathbb{R}^{n \times d_{\text{model}}}$ ($n$ token, kasus self-attention):

1. **Proyeksi per-head.** Untuk setiap $i = 1, \dots, h$: hitung $Q_i = XW_i^Q$, $K_i = XW_i^K$, $V_i = XW_i^V$ dengan $Q_i, K_i \in \mathbb{R}^{n \times d_k}$, $V_i \in \mathbb{R}^{n \times d_v}$. Setiap head membaca input yang sama melalui subruang berbeda.
2. **Attention per-head (paralel).** $\mathrm{head}_i = \mathrm{Attention}(Q_i, K_i, V_i)$: skor $Q_iK_i^{\top}$, skala $1/\sqrt{d_k}$, (mask opsional), softmax per baris, lalu rata-rata berbobot $V_i$. Output: $n \times d_v$.
3. **Concatenation.** Sambungkan $\mathrm{head}_1, \dots, \mathrm{head}_h$ sepanjang dimensi fitur → $n \times (h \cdot d_v)$.
4. **Proyeksi output.** Kalikan dengan $W^O \in \mathbb{R}^{h d_v \times d_{\text{model}}}$ → $n \times d_{\text{model}}$.
5. **Integrasi residual.** Di Transformer, output ini masuk ke koneksi residual + layer normalization, lalu feed-forward network.[^vaswani2017]

**Interaksi antar-komponen:** langkah 1 menentukan *apa yang bisa dilihat* tiap head; langkah 2 menentukan *ke mana tiap head melihat*; langkah 3–4 menentukan *bagaimana pandangan-pandangan itu digabung*. Gradien mengalir melalui $W^O$ kembali ke semua head, sehingga pembagian peran antar-head muncul dari pelatihan, bukan dirancang manual.

### 4.3 Mengapa Proyeksi Terlatih, Bukan Sekadar Memotong Dimensi?

Memotong $X$ menjadi $h$ blok berdimensi $d_{\text{model}}/h$ adalah kasus khusus dari proyeksi (matriks seleksi 0/1). Proyeksi umum $W_i$ yang *dense* dan terlatih jauh lebih ekspresif: head dapat membentuk **kombinasi linear arbitrer** dari seluruh fitur, termasuk subruang yang saling tumpang tindih. Contoh numerik di Bagian 7 memakai matriks seleksi demi keterbacaan; bobot nyata tidak demikian.

### 4.4 Pandangan Implementasi: Tensor dan Paralelisme

Implementasi praktis tidak melakukan loop per head. Seluruh proyeksi digabung menjadi satu perkalian matriks besar, lalu tensor di-*reshape* agar dimensi head menjadi dimensi *batch*:

```text
(B, n, d_model) --Linear--> (B, n, d_model) --reshape--> (B, n, h, d_k)
--transpose--> (B, h, n, d_k) --batched attention--> (B, h, n, d_v)
--transpose+reshape--> (B, n, h*d_v) --Linear W_O--> (B, n, d_model)
```

dengan $B$ = ukuran batch. Semua head dihitung dalam **satu batched matmul** — inilah alasan multi-head nyaris tanpa overhead waktu dibanding single-head berdimensi penuh.

Pseudocode referensial (gaya NumPy, dapat dijalankan):

```python
import numpy as np

def multihead_attention(X, WQ, WK, WV, WO, mask=None):
    # X: (n, d_model); WQ[i], WK[i]: (d_model, d_k); WV[i]: (d_model, d_v)
    # WO: (h*d_v, d_model); mask: (n, n) berisi 0 atau -inf (opsional)
    heads = []
    for i in range(len(WQ)):                      # di GPU: paralel, bukan loop
        Q, K, V = X @ WQ[i], X @ WK[i], X @ WV[i]
        scores = Q @ K.T / np.sqrt(Q.shape[-1])
        if mask is not None:
            scores = scores + mask
        A = np.exp(scores - scores.max(axis=-1, keepdims=True))  # stabil secara numerik
        A = A / A.sum(axis=-1, keepdims=True)
        heads.append(A @ V)
    return np.concatenate(heads, axis=-1) @ WO
```

> [!info] Catatan implementasi resmi
> `torch.nn.MultiheadAttention` mensyaratkan `embed_dim` habis dibagi `num_heads`, menggabungkan ketiga proyeksi menjadi satu parameter `in_proj_weight` berukuran $(3d_{\text{model}} \times d_{\text{model}})$, dan secara default menambahkan **bias** pada proyeksi input dan output.[^pytorch-mha] Formulasi asli.paper tidak menuliskan bias; hitungan parameter tanpa bias adalah $4d_{\text{model}}^2$, dengan bias menjadi $4d_{\text{model}}^2 + 4d_{\text{model}}$.

### 4.5 Masking: Padding dan Causal

Dua jenis mask umum (keduanya diterapkan **sebelum softmax**, dengan menambahkan $-\infty$ pada skor terlarang):

- **Padding mask:** posisi token padding tidak boleh menerima bobot perhatian.
- **Causal mask:** pada decoder auto-regressive, posisi $i$ hanya boleh memperhatikan posisi $j \le i$, menjaga properti auto-regresif.[^vaswani2017]

Karena $\exp(-\infty) = 0$, softmax otomatis **menormalisasi ulang hanya atas posisi yang diizinkan** (lihat Persamaan 5 dan soal evaluasi Q2).

### 4.6 Tiga Penggunaan MHA dalam Transformer

| Lokasi | Sumber Q | Sumber K, V | Mask |
|---|---|---|---|
| Encoder self-attention | Output layer encoder sebelumnya | Sama dengan Q | Padding saja |
| Decoder masked self-attention | Output layer decoder sebelumnya | Sama dengan Q | Causal + padding |
| Encoder–decoder cross-attention | Layer decoder sebelumnya | Output akhir encoder | Padding sisi encoder |

Ketiganya memakai **mekanisme multiple heads yang identik**; yang berbeda hanya asal tensor dan mask.[^vaswani2017]

### 4.7 Mengapa Skala $1/\sqrt{d_k}$?

Untuk $d_k$ besar, dot product cenderung bermagnitude besar (varians bertumbuh linear terhadap $d_k$; Bagian 5.6). Skor besar mendorong softmax ke wilayah **saturasi** dengan gradien sangat kecil, sehingga pelatihan terhambat. Membagi dengan $\sqrt{d_k}$ menormalkan varians skor kembali ke $\approx 1$ tanpa mengubah urutan peringkat skor.[^vaswani2017] Ilustrasi numerik kuantitatif ada di Bagian 7.3.

### 4.8 Analisis Biaya: Paritas Multi-Head vs Single-Head

Dengan $d_k = d_v = d_{\text{model}}/h$ (tanpa bias):

| Aspek | Single-head penuh ($d_{\text{model}}$) | Multi-head ($h$ head, $d_{\text{model}}/h$) |
|---|---|---|
| Parameter proyeksi | $3d_{\text{model}}^2 + d_{\text{model}}^2 = 4d_{\text{model}}^2$ | $h \cdot 3d_{\text{model}}\tfrac{d_{\text{model}}}{h} + d_{\text{model}}^2 = 4d_{\text{model}}^2$ |
| MAC skor + agregasi | $2n^2 d_{\text{model}}$ | $h \cdot 2n^2 \tfrac{d_{\text{model}}}{h} = 2n^2 d_{\text{model}}$ |
| Distribusi perhatian per query | 1 | $h$ (dalam subruang berbeda) |
| Operasi sekuensial | $\mathcal{O}(1)$ | $\mathcal{O}(1)$ |

Kesimpulan: **keragaman $h$ distribusi diperoleh tanpa menambah parameter maupun FLOPs signifikan** — hanya overhead memori aktivasi dan operasi reshape. Kompleksitas per layer self-attention tetap $\mathcal{O}(n^2 \cdot d)$ dengan panjang jalur antar-token $\mathcal{O}(1)$.[^vaswani2017]

### 4.9 Asumsi, Kelebihan, dan Kekurangan

**Asumsi desain:**
- Fitur terdistribusi sehingga subruang berdimensi $d_{\text{model}}/h$ masih cukup informatif per head.
- $d_{\text{model}}$ habis dibagi $h$ (konfigurasi standar; syarat implementasi PyTorch).[^pytorch-mha]
- Argumen varians $\sqrt{d_k}$ mengasumsikan komponen q, k idealisasi (independen, mean 0, varians 1) — pendekatan yang masuk akal di sekitar inisialisasi/normalisasi, bukan identitas eksak sepanjang pelatihan.

**Kelebihan:**
- Banyak distribusi perhatian simultan → menangkap relasi heterogen tanpa averaging destruktif.
- Paralelisme penuh antar-head dan antar-posisi; jalur dependensi pendek.
- Paritas biaya dengan single-head penuh; skalabel ke $h$ besar.

**Kekurangan dan temuan empiris:**
- Kompleksitas kuadratik $\mathcal{O}(n^2)$ terhadap panjang sequence tetap ada.
- **Redundansi head:** banyak head dapat dipangkas setelah pelatihan tanpa penurunan berarti; sebagian layer bahkan dapat direduksi menjadi satu head.[^michel2019] Hanya sebagian head yang terspesialisasi dan penting; sisanya dapat dipangkas.[^voita2019]
- Tidak ada jaminan setiap head interpretable; pembagian peran bisa tidak merata.
- Pada inferensi auto-regresif, cache K/V per head membengkak — motivasi varian MQA/GQA.

### 4.10 Varian Modern: MQA dan GQA (Konteks Lanjutan)

- **Multi-Query Attention (MQA):** seluruh query head berbagi **satu** head K/V; memangkas memori cache dan mempercepat decoding secara drastis dengan sedikit penurunan kualitas.[^shazeer2019]
- **Grouped-Query Attention (GQA):** interpolasi MHA–MQA; query head dikelompokkan dan tiap kelompok berbagi satu K/V head; kualitas mendekati MHA dengan kecepatan mendekati MQA.[^ainslie2023]

Keduanya mengubah **jumlah head K/V**, bukan prinsip "multiple query perspectives" — menegaskan bahwa multiplicity pada sisi query adalah inti ekspresivitas, sedangkan K/V dapat dikompresi.

### 4.11 Aplikasi Praktis

- **Machine translation:** Transformer encoder–decoder.[^vaswani2017]
- **Model bahasa pra-latih:** BERT-base memakai $d_{\text{model}}=768$, $h=12$.[^devlin2018]
- **Visi komputer:** Vision Transformer memproses patch citra sebagai token dengan MHA yang sama.[^dosovitskiy2020]
- **Analisis & efisiensi riset:** studi spesialisasi/pruning head untuk kompresi dan interpretabilitas model.[^voita2019][^michel2019]

---

## 5. Formulasi Matematis dan Persamaan

### 5.0 Tabel Notasi Master

| Simbol | Tipe/Dimensi | Makna |
|---|---|---|
| $n$ | skalar | Jumlah token query |
| $m$ | skalar | Jumlah token key/value (self-attention: $m=n$) |
| $d_{\text{model}}$ | skalar | Dimensi representasi utama model |
| $h$ | skalar | Jumlah attention head |
| $d_k, d_v$ | skalar | Dimensi query/key dan value per head; standar $= d_{\text{model}}/h$ |
| $X$ | $n \times d_{\text{model}}$ | Matriks input (baris = vektor token) |
| $Q, K, V$ | $n \times d_k$; $m \times d_k$; $m \times d_v$ | Query, key, value (sudah terproyeksi) |
| $W_i^Q, W_i^K$ | $d_{\text{model}} \times d_k$ | Matriks proyeksi query/key head ke-$i$ |
| $W_i^V$ | $d_{\text{model}} \times d_v$ | Matriks proyeksi value head ke-$i$ |
| $W^O$ | $h d_v \times d_{\text{model}}$ | Matriks proyeksi output (pencampur antar-head) |
| $S$ | $n \times m$ | Matriks skor kompatibilitas |
| $A$ | $n \times m$ | Matriks bobot attention (hasil softmax per baris) |
| $M$ | $n \times m$ | Matriks mask aditif ($0$ atau $-\infty$) |
| $\mathrm{Concat}(\cdot)$ | — | Penyambungan sepanjang dimensi fitur |
| $(\cdot)^{\top}$ | — | Transpose matriks |
| $z_j$ | skalar | Komponen ke-$j$ vektor input softmax |

### 5.1 Persamaan (1) — Softmax

$$
\mathrm{softmax}(z)_j = \frac{e^{z_j}}{\sum_{l=1}^{m} e^{z_l}}, \qquad j = 1, \dots, m
$$

- **Cara membaca:** "softmax dari z pada komponen j sama dengan e pangkat z-j dibagi jumlah e pangkat z-l untuk seluruh l."
- **Simbol:** $z \in \mathbb{R}^m$ vektor skor; $m$ jumlah elemen; $e \approx 2{,}71828$ basis logaritma natural.
- **Intuisi:** eksponensiasi memperbesar perbedaan skor secara multiplikatif, lalu normalisasi menjadikannya distribusi probabilitas: $\mathrm{softmax}(z)_j > 0$ dan $\sum_j \mathrm{softmax}(z)_j = 1$.
- **Asumsi/berlaku ketika:** semua $z_j$ berhingga (nilai $-\infty$ diperlakukan sebagai limit dengan $e^{-\infty}=0$, dasar masking). Invarian terhadap pergeseran konstanta: $\mathrm{softmax}(z + c) = \mathrm{softmax}(z)$ — dipakai untuk stabilitas numerik (kurangi dengan maksimum).
- **Peran:** mengubah skor mentah tiap head menjadi bobot perhatian yang sah secara probabilistik.

### 5.2 Persamaan (2) — Scaled Dot-Product Attention

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right) V
$$

- **Cara membaca:** "Attention dari Q, K, V sama dengan softmax dari Q kali K-transpose dibagi akar d-k, dikalikan V."
- **Hubungan antar-variabel:** $QK^{\top} \in \mathbb{R}^{n \times m}$ berisi dot product setiap query dengan setiap key; pembagian $\sqrt{d_k}$ menormalkan skala; softmax **per baris** menghasilkan $A$ (setiap baris berjumlah 1); perkalian $AV$ menghasilkan $n \times d_v$, tiap barisnya kombinasi konveks baris-baris $V$.
- **Intuisi:** "cari yang cocok (skor), putuskan seberapa banyak memperhatikan (softmax), ambil informasinya (rata-rata berbobot value)."
- **Asumsi/syarat:** baris $K$ dan $V$ sejajar satu-satu (token yang sama); $d_k > 0$; masking (bila ada) ditambahkan pada skor sebelum softmax.
- **Peran:** komputasi inti **di dalam setiap head**; multiplicity terjadi di luar fungsi ini.[^vaswani2017]

### 5.3 Persamaan (3) — Definisi Head ke-$i$

$$
\mathrm{head}_i = \mathrm{Attention}\!\left(QW_i^Q,\; KW_i^K,\; VW_i^V\right)
$$

- **Cara membaca:** "head ke-i sama dengan Attention dari Q kali W-i-Q, K kali W-i-K, dan V kali W-i-V."
- **Simbol baru:** $W_i^Q, W_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$ dan $W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$ — parameter **terlatih dan berbeda untuk tiap head**; pada self-attention $Q = K = V = X$.
- **Intuisi:** tiga "kacamata" per head: $W_i^Q$ menentukan *apa yang dicari*, $W_i^K$ *apa yang dicocokkan*, $W_i^V$ *informasi apa yang diambil*. Head berbeda karena matriksnya berbeda, bukan karena inputnya berbeda.
- **Asumsi/syarat:** input $Q, K, V$ berdimensi $d_{\text{model}}$; proyeksi menurunkan dimensi ke $d_k, d_v$.
- **Peran:** formalisasi *representation subspace* per head — jantung konsep "multiple".

### 5.4 Persamaan (4) — Multi-Head Attention

$$
\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}\!\left(\mathrm{head}_1, \dots, \mathrm{head}_h\right) W^O
$$

- **Cara membaca:** "MultiHead dari Q, K, V sama dengan konkatenasi head-1 sampai head-h, dikalikan W-O."
- **Hubungan dimensi:** $\mathrm{Concat} \in \mathbb{R}^{n \times h d_v}$; $W^O \in \mathbb{R}^{h d_v \times d_{\text{model}}}$; hasil $\in \mathbb{R}^{n \times d_{\text{model}}}$.
- **Intuisi:** concatenation **mempertahankan** pandangan tiap head secara terpisah (tidak merata-rata!); $W^O$ lalu **mencampur dan merutekan** informasi antar-head ke ruang residual. Tanpa $W^O$, blok fitur antar-head tetap ter segregasi pada output sublayer.
- **Asumsi/syarat:** konfigurasi standar menetapkan $h \cdot d_v = d_{\text{model}}$ demi paritas biaya; secara matematis $W^O$ dapat memetakan lebar lain ke $d_{\text{model}}$ — yang **wajib** adalah output berdimensi $d_{\text{model}}$ agar kompatibel dengan koneksi residual $x + \mathrm{Sublayer}(x)$.
- **Peran:** definisi lengkap mekanisme yang menjadi judul materi ini.[^vaswani2017]

### 5.5 Persamaan (5) — Masking Aditif

$$
A = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}} + M\right), \qquad
M_{ij} = \begin{cases} 0 & \text{jika posisi } j \text{ boleh diperhatikan oleh } i \\ -\infty & \text{jika dilarang} \end{cases}
$$

- **Cara membaca:** "A sama dengan softmax dari skor terskala ditambah M; M bernilai nol untuk koneksi yang diizinkan dan minus tak hingga untuk yang dilarang."
- **Intuisi:** $e^{-\infty} = 0$ membuat posisi terlarang berbobot nol, dan normalisasi softmax **otomatis hanya atas posisi yang diizinkan** — distribusi tetap berjumlah 1.
- **Asumsi/syarat:** mask diterapkan **sebelum** softmax; untuk causal mask, $M_{ij} = -\infty$ bila $j > i$.
- **Peran:** menjaga properti auto-regresif decoder dan mengabaikan padding.[^vaswani2017]

### 5.6 Persamaan (6) — Varians Dot Product dan Justifikasi $\sqrt{d_k}$

Asumsi idealisasi (sesuai penjelasan asli paper): komponen $q_i, k_i$ adalah variabel acak **independen** dengan $\mathbb{E}[q_i] = \mathbb{E}[k_i] = 0$ dan $\mathrm{Var}(q_i) = \mathrm{Var}(k_i) = 1$. Maka:

$$
\mathrm{Var}(q \cdot k) = \mathrm{Var}\!\left(\sum_{i=1}^{d_k} q_i k_i\right) = \sum_{i=1}^{d_k} \mathrm{Var}(q_i k_i) = d_k
$$

karena $\mathrm{Var}(q_i k_i) = \mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = 1$. Akibatnya, standar deviasi skor $= \sqrt{d_k}$, sehingga:

$$
\mathrm{Var}\!\left(\frac{q \cdot k}{\sqrt{d_k}}\right) = \frac{d_k}{d_k} = 1
$$

- **Cara membaca:** "varians dari q dot k sama dengan d-k; setelah dibagi akar d-k, variansnya menjadi satu."
- **Intuisi:** tanpa penskalaan, semakin lebar head, semakin ekstrem skor → softmax saturasi → gradien lenyap. Skala $\sqrt{d_k}$ menjaga "suhu" distribusi attention stabil terhadap pilihan $d_k$.
- **Asumsi/syarat:** independensi dan momen nol/satu adalah **idealisisasi teoretis** untuk memotivasi desain (paper menyajikannya sebagai ilustrasi), bukan sifat eksak aktivasi sepanjang pelatihan.[^vaswani2017]
- **Peran:** menjelaskan *mengapa* bentuk Persamaan 2 memuat $\sqrt{d_k}$ — bukan konstanta arbitrer.

### 5.7 Persamaan (7) — Jumlah Parameter MHA (Tanpa Bias)

$$
P_{\mathrm{MHA}} = \underbrace{h \, d_{\text{model}} (2 d_k + d_v)}_{\text{proyeksi } Q, K, V \text{ semua head}} + \underbrace{h \, d_v \, d_{\text{model}}}_{W^O}
\;\;\xrightarrow{\; d_k = d_v = d_{\text{model}}/h \;}\;\; 4 \, d_{\text{model}}^2
$$

- **Cara membaca:** "jumlah parameter MHA adalah h kali d-model kali (dua d-k plus d-v), plus h kali d-v kali d-model; dengan konfigurasi standar, hasilnya empat kali d-model kuadrat."
- **Intuisi:** total parameter **tidak bergantung pada $h$** dalam konfigurasi standar — menambah head hanya memecah anggaran parameter yang sama menjadi lebih banyak perspektif.
- **Asumsi/syarat:** tanpa bias; implementasi dengan bias (mis. PyTorch default) menambah $4 d_{\text{model}}$ parameter.[^pytorch-mha]
- **Peran:** dasar analisis biaya dan soal evaluasi numerik.

### 5.8 Persamaan (8) — Kompleksitas Komputasi

$$
\underbrace{\mathcal{O}\!\left(n^2 d_k\right)}_{\text{per head}} \times h
= \mathcal{O}\!\left(n^2 d_{\text{model}}\right),
\qquad
\text{proyeksi: } \mathcal{O}\!\left(n \, d_{\text{model}}^2\right)
$$

- **Cara membaca:** "biaya attention per head tumbuh kuadratik terhadap n dan linear terhadap d-k; dikali h head menjadi n-kuadrat kali d-model; biaya proyeksi tumbuh linear terhadap n dan kuadratik terhadap d-model."
- **Intuisi:** suku $n^2$ adalah harga "semua token melihat semua token"; suku proyeksi mendominasi untuk sequence pendek, suku attention mendominasi untuk sequence panjang (titik silang saat $n \approx 2 d_{\text{model}}$; lihat 7.2).
- **Asumsi/syarat:** self-attention penuh tanpa sparsity; $m = n$.
- **Peran:** menunjukkan multiplicity tidak mengubah kelas kompleksitas; konsisten dengan Tabel 1 paper asli ($\mathcal{O}(n^2 \cdot d)$ per layer, $\mathcal{O}(1)$ operasi sekuensial).[^vaswani2017]

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Arsitektur Lengkap Multiple Attention Heads

```mermaid
flowchart TD
    X["Input X<br/>(n x d_model)"] --> H1P["Head 1: proyeksi<br/>W1Q, W1K, W1V"]
    X --> H2P["Head 2: proyeksi<br/>W2Q, W2K, W2V"]
    X --> HhP["Head h: proyeksi<br/>WhQ, WhK, WhV"]
    H1P --> H1A["Scaled Dot-Product<br/>Attention head 1<br/>(n x d_v)"]
    H2P --> H2A["Scaled Dot-Product<br/>Attention head 2<br/>(n x d_v)"]
    HhP --> HhA["Scaled Dot-Product<br/>Attention head h<br/>(n x d_v)"]
    H1A --> CAT["Concat<br/>(n x h*d_v)"]
    H2A --> CAT
    HhA --> CAT
    CAT --> WO["Proyeksi output W_O<br/>(h*d_v x d_model)"]
    WO --> Y["Output MultiHead<br/>(n x d_model)"]
```

**Penjelasan:** input yang **sama** bercabang ke $h$ jalur proyeksi berbeda (kiri–tengah). Setiap jalur menghitung attention secara independen dan paralel. Concat menyatukan hasil tanpa mencampur; pencampuran antar-head terjadi **hanya** di $W^O$. Perhatikan simetri diagram: tidak ada panah antar-head — interaksi antar-head terjadi melalui gradien pelatihan dan $W^O$, bukan pada forward pass antar jalur.

### 6.2 Anatomi Satu Head: Scaled Dot-Product Attention

```mermaid
flowchart LR
    Q["Q_i (n x d_k)"] --> M1["MatMul: Q_i * K_i^T"]
    K["K_i (m x d_k)"] --> M1
    M1 --> S["Scale: bagi sqrt(d_k)"]
    S --> MK["Mask opsional:<br/>tambah -inf pada posisi terlarang"]
    MK --> SM["Softmax per baris<br/>(n x m)"]
    SM --> M2["MatMul: A_i * V_i"]
    V["V_i (m x d_v)"] --> M2
    M2 --> O["head_i (n x d_v)"]
```

**Penjelasan:** urutan operasi di dalam setiap kotak head pada diagram 6.1. Dua titik masuk matriks (Q–K untuk skor; V untuk isi). Mask berada **sebelum** softmax agar normalisasi probabilitas hanya mencakup posisi yang diizinkan (Persamaan 5).

### 6.3 Alur Bentuk Tensor pada Implementasi Nyata

```mermaid
flowchart LR
    T0["X: (B, n, d_model)"] -->|"Linear W_Q, W_K, W_V"| T1["Q, K, V: (B, n, d_model)"]
    T1 -->|"reshape"| T2["(B, n, h, d_k)"]
    T2 -->|"transpose"| T3["(B, h, n, d_k)"]
    T3 -->|"batched scaled dot-product attention"| T4["(B, h, n, d_v)"]
    T4 -->|"transpose + reshape"| T5["(B, n, h*d_v)"]
    T5 -->|"Linear W_O"| T6["(B, n, d_model)"]
```

**Penjelasan:** pandangan "satu perkalian besar + reshape" yang dipakai pustaka produksi. Dimensi $h$ dipindah ke posisi batch sehingga GPU memproses seluruh head dalam satu operasi terbatch — explains mengapa diagram 6.1 yang tampak bercabang secara fisik dieksekusi sebagai satu aliran tensor.

### 6.4 Tiga Penempatan MHA dalam Transformer

```mermaid
flowchart TD
    subgraph ENC["Encoder (diulang N kali)"]
        ESA["Encoder Self-Attention<br/>Q, K, V dari layer encoder sebelumnya"]
        EFF["Feed-Forward Network"]
        ESA --> EFF
    end
    subgraph DEC["Decoder (diulang N kali)"]
        DSA["Masked Self-Attention<br/>Q, K, V dari decoder + causal mask"]
        CA["Cross-Attention<br/>Q dari decoder; K, V dari encoder"]
        DFF["Feed-Forward Network"]
        DSA --> CA --> DFF
    end
    EFF -->|"memori encoder (K, V)"| CA
```

**Penjelasan:** mekanisme multiple heads yang sama muncul tiga kali dengan konfigurasi sumber tensor berbeda (tabel 4.6). Panah horizontal antar-subgraph adalah aliran *memori encoder*: decoder "bertanya" (Q) ke representasi sumber (K, V).[^vaswani2017]

---

## 7. Contoh Numerik dan Ilustrasi Praktis

> [!tip] Reproduktibilitas
> Semua angka di bawah dihitung dengan presisi penuh lalu dibulatkan untuk tampilan (4 desimal pada tabel). Anda dapat mereproduksi seluruh contoh dengan pseudocode Bagian 4.4. Matriks proyeksi sengaja berupa **matriks seleksi 0/1** agar dapat dihitung manual; bobot nyata bersifat *dense* dan terlatih (lihat 4.3).

### 7.1 Contoh Lengkap: Dua Head, Tiga Token

**Setup.** $n = 3$, $d_{\text{model}} = 4$, $h = 2$, $d_k = d_v = 2$.

$$
X = \begin{pmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 1 & 1 & 0 & 0 \end{pmatrix}
\quad
\begin{array}{l} \leftarrow x_1 \\ \leftarrow x_2 \\ \leftarrow x_3 \end{array}
$$

Proyeksi Head 1 (seleksi & penukaran dimensi):

$$
W_1^Q = \begin{pmatrix} 1&0\\0&1\\0&0\\0&0 \end{pmatrix},\;
W_1^K = \begin{pmatrix} 0&0\\0&0\\1&0\\0&1 \end{pmatrix},\;
W_1^V = \begin{pmatrix} 0&1\\1&0\\0&0\\0&0 \end{pmatrix}
$$

Proyeksi Head 2:

$$
W_2^Q = \begin{pmatrix} 0&0\\0&0\\1&0\\0&1 \end{pmatrix},\;
W_2^K = \begin{pmatrix} 1&0\\0&1\\0&0\\0&0 \end{pmatrix},\;
W_2^V = \begin{pmatrix} 0&0\\0&0\\1&0\\0&1 \end{pmatrix}
$$

Interpretasi setup: Head 1 "bertanya" dengan fitur dimensi 1–2 dan "mencocokkan" fitur dimensi 3–4; Head 2 melakukan **kebalikannya** — dua perspektif berbeda atas input yang sama.

#### Langkah 1 — Proyeksi Head 1

$$
Q_1 = XW_1^Q = \begin{pmatrix} 1&0\\0&1\\1&1 \end{pmatrix},\quad
K_1 = XW_1^K = \begin{pmatrix} 1&0\\0&1\\0&0 \end{pmatrix},\quad
V_1 = XW_1^V = \begin{pmatrix} 0&1\\1&0\\1&1 \end{pmatrix}
$$

Contoh perhitungan manual satu baris: baris ke-3 $Q_1$ = $x_3 W_1^Q = (1,1,0,0)$ mengambil dimensi 1–2 → $(1,1)$. ✓

#### Langkah 2 — Skor $S_1 = Q_1 K_1^{\top}$

$$
S_1 = \begin{pmatrix} 1&0&0\\0&1&0\\1&1&0 \end{pmatrix}
$$

Contoh elemen: $S_{11} = (1,0)\cdot(1,0) = 1$; $S_{13} = (1,0)\cdot(0,0) = 0$.

#### Langkah 3 — Skala $1/\sqrt{d_k} = 1/\sqrt{2} \approx 0{,}707107$

$$
\frac{S_1}{\sqrt{2}} = \begin{pmatrix} 0{,}707107&0&0\\0&0{,}707107&0\\0{,}707107&0{,}707107&0 \end{pmatrix}
$$

#### Langkah 4 — Softmax per baris

Baris 1: $e^{0{,}707107} = 2{,}028115$; $e^{0} = 1$; jumlah $= 4{,}028115$.

$$
A_1[\text{baris }1] = \left(\tfrac{2{,}028115}{4{,}028115},\; \tfrac{1}{4{,}028115},\; \tfrac{1}{4{,}028115}\right) = (0{,}503490,\; 0{,}248255,\; 0{,}248255)
$$

Baris 3: jumlah $= 2 \times 2{,}028115 + 1 = 5{,}056230$ → $(0{,}401112,\; 0{,}401112,\; 0{,}197776)$.

| Bobot $A_1$ | ke $x_1$ | ke $x_2$ | ke $x_3$ |
|---|---|---|---|
| dari $x_1$ | 0,5035 | 0,2483 | 0,2483 |
| dari $x_2$ | 0,2483 | 0,5035 | 0,2483 |
| dari $x_3$ | 0,4011 | 0,4011 | 0,1978 |

Cek: setiap baris berjumlah 1. ✓

#### Langkah 5 — Agregasi $\mathrm{head}_1 = A_1 V_1$

Baris 1: $0{,}503490 \cdot (0,1) + 0{,}248255 \cdot (1,0) + 0{,}248255 \cdot (1,1) = (0{,}496510,\; 0{,}751745)$.

| $\mathrm{head}_1$ | dim 1 | dim 2 |
|---|---|---|
| $x_1$ | 0,4965 | 0,7517 |
| $x_2$ | 0,7517 | 0,4965 |
| $x_3$ | 0,5989 | 0,5989 |

#### Head 2 — Ringkas namun lengkap

$$
Q_2 = \begin{pmatrix} 1&0\\0&1\\0&0 \end{pmatrix},\;
K_2 = \begin{pmatrix} 1&0\\0&1\\1&1 \end{pmatrix},\;
V_2 = \begin{pmatrix} 1&0\\0&1\\0&0 \end{pmatrix},\;
S_2 = \begin{pmatrix} 1&0&1\\0&1&1\\0&0&0 \end{pmatrix}
$$

Setelah skala dan softmax:

| Bobot $A_2$ | ke $x_1$ | ke $x_2$ | ke $x_3$ |
|---|---|---|---|
| dari $x_1$ | 0,4011 | 0,1978 | 0,4011 |
| dari $x_2$ | 0,1978 | 0,4011 | 0,4011 |
| dari $x_3$ | 0,3333 | 0,3333 | 0,3333 |

| $\mathrm{head}_2$ | dim 1 | dim 2 |
|---|---|---|
| $x_1$ | 0,4011 | 0,1978 |
| $x_2$ | 0,1978 | 0,4011 |
| $x_3$ | 0,3333 | 0,3333 |

**Observasi kunci:** untuk token $x_3$, Head 1 terkonsentrasi pada $x_1, x_2$ (masing-masing 0,4011), sedangkan Head 2 **seragam** (karena $q_3^{(2)} = (0,0)$ menghasilkan semua skor nol). Dua head pada input yang sama menghasilkan **pola perhatian yang berbeda** — inilah multiplicity bekerja.

#### Langkah 6 — Concatenation ($n \times h d_v = 3 \times 4$)

| Concat | $h_1$ dim 1 | $h_1$ dim 2 | $h_2$ dim 1 | $h_2$ dim 2 |
|---|---|---|---|---|
| $x_1$ | 0,4965 | 0,7517 | 0,4011 | 0,1978 |
| $x_2$ | 0,7517 | 0,4965 | 0,1978 | 0,4011 |
| $x_3$ | 0,5989 | 0,5989 | 0,3333 | 0,3333 |

#### Langkah 7 — Proyeksi Output

$$
W^O = \begin{pmatrix} 1&0&0&0\\0&1&0&0\\1&0&1&0\\0&1&0&1 \end{pmatrix}
\;\Rightarrow\;
Y = \mathrm{Concat} \cdot W^O =
\begin{pmatrix}
0{,}8976 & 0{,}9495 & 0{,}4011 & 0{,}1978 \\
0{,}9495 & 0{,}8976 & 0{,}1978 & 0{,}4011 \\
0{,}9322 & 0{,}9322 & 0{,}3333 & 0{,}3333
\end{pmatrix}
$$

Contoh elemen: $Y_{11} = 0{,}496510 + 0{,}401112 = 0{,}897622$ — **jumlah kontribusi Head 1 dan Head 2**. Dua kolom pertama $W^O$ mencampur antar-head; dua kolom terakhir meneruskan Head 2. Ini mendemonstrasikan peran $W^O$ sebagai pencampur terlatih.

**Interpretasi akhir:** output setiap token kembali berdimensi $d_{\text{model}} = 4$ (siap untuk koneksi residual), namun kini memuat informasi dari **dua pola perhatian berbeda** yang telah digabung secara linear. Sanity check: setiap elemen $\mathrm{head}_i$ berada dalam rentang minimum–maksimum kolom $V_i$ terkait (sifat kombinasi konveks). ✓

### 7.2 Contoh Skala Nyata: Parameter dan Komputasi

Konfigurasi Transformer base: $d_{\text{model}} = 512$, $h = 8$, $d_k = d_v = 64$.[^vaswani2017]

| Komponen | Perhitungan | Hasil |
|---|---|---|
| Satu matriks proyeksi ($W_i^Q$ / $W_i^K$ / $W_i^V$) | $512 \times 64$ | 32.768 parameter |
| Total proyeksi Q, K, V (3 × 8 matriks) | $24 \times 32.768$ | 786.432 parameter |
| $W^O$ | $(8 \times 64) \times 512 = 512 \times 512$ | 262.144 parameter |
| **Total tanpa bias** | $4 \times 512^2$ | **1.048.576 parameter** |
| Total dengan bias (gaya PyTorch) | $+\,4 \times 512$ | 1.050.624 parameter |

Komputasi untuk $n = 100$ token (operasi MAC):

- Skor + agregasi seluruh head: $2 n^2 d_{\text{model}} = 2 \times 100^2 \times 512 = 10.240.000$ — **identik** dengan single-head berdimensi penuh.
- Proyeksi (Q, K, V, output): $4 n d_{\text{model}}^2 = 4 \times 100 \times 512^2 = 104.857.600$.
- Titik silang: suku attention melampaui suku proyeksi ketika $2n^2 d > 4 n d^2 \Leftrightarrow n > 2 d_{\text{model}} = 1024$. Untuk sequence pendek, proyeksilah yang dominan; untuk sequence panjang, kuadratik attention yang dominan.

### 7.3 Contoh Kuantitatif: Mengapa $\sqrt{d_k}$ Menyelamatkan Gradien

Misalkan $d_k = 64$ ($\sqrt{d_k} = 8$) dan skor dot product mentah suatu query terhadap tiga key adalah $(16, 8, 0)$ — magnitude yang wajar karena standar deviasi skor $\approx 8$.

| Kuantitas | Tanpa skala | Dengan skala $\div 8$ |
|---|---|---|
| Logit efektif | $(16,\; 8,\; 0)$ | $(2,\; 1,\; 0)$ |
| Bobot softmax | $(0{,}999665,\; 0{,}000335,\; \approx 1{,}1 \times 10^{-7})$ | $(0{,}6652,\; 0{,}2447,\; 0{,}0900)$ |
| Sensitivitas gradien $p(1-p)$ elemen teratas | $3{,}35 \times 10^{-4}$ | $0{,}2227$ |

Sensitivitas diagonal Jacobian softmax, $p_j(1-p_j)$, mengecil $\approx 664\times$ tanpa penskalaan: distribusi nyaris one-hot dan **hampir tidak bisa belajar mengubah preferensinya**. Dengan skala, distribusi tetap "lunak" dan gradien sehat.这就是 inti argumen penskalaan (Persamaan 6).[^vaswani2017]

---

## 8. Ringkasan dan Poin Kunci

1. **Masalah inti:** satu head = satu distribusi perhatian per query = satu rata-rata berbobot; merata-ratakan relasi heterogen menghambat model menangkap banyak hubungan simultan.[^vaswani2017]
2. **Solusi:** $h$ head paralel, masing-masing dengan proyeksi terlatih $W_i^Q, W_i^K, W_i^V$ ke subruang $d_k = d_v = d_{\text{model}}/h$ — perspektif berbeda atas input yang sama.
3. **Mekanisme:** $\mathrm{head}_i = \mathrm{Attention}(QW_i^Q, KW_i^K, VW_i^V)$; output digabung dengan **concat** (bukan averaging), lalu dicampur oleh $W^O$ kembali ke $d_{\text{model}}$.
4. **Paritas biaya:** parameter $4 d_{\text{model}}^2$ dan MAC attention $2n^2 d_{\text{model}}$ tidak bergantung $h$ dalam konfigurasi standar — keragaman perspektif diperoleh "gratis".
5. **Skala $\sqrt{d_k}$:** menormalkan varians dot product (yang tumbuh sebesar $d_k$) agar softmax tidak saturasi dan gradien tetap sehat.
6. **Koneksi antar-konsep:** proyeksi (prasyarat aljabar linear) → subruang (embedding terdistribusi) → distribusi (softmax) → agregasi (kombinasi konveks) → pencampuran ($W^O$) → residual stream Transformer.
7. **Realitas empiris:** head bisa redundan dan sebagian terspesialisasi; multiplicity adalah kapasitas, bukan jaminan — dasar riset pruning dan varian MQA/GQA.[^michel2019][^voita2019][^shazeer2019][^ainslie2023]
8. **Yang wajib diingat:** masking sebelum softmax; concat mempertahankan pemisahan head; $W^O$ satu-satunya pencampur antar-head pada forward pass; output harus $d_{\text{model}}$ demi residual.

---

## 9. Quick Reference Card (Cheatsheet)

### Definisi Kilat

| Istilah | Definisi satu baris |
|---|---|
| Attention head | Attention atas $(QW_i^Q, KW_i^K, VW_i^V)$ — subruang terlatih milik sendiri |
| Multi-Head Attention | $h$ head paralel → concat → proyeksi $W^O$ |
| $d_k, d_v$ | Dimensi per head; standar $d_{\text{model}}/h$ |
| $W^O$ | Pencampur antar-head, $\in \mathbb{R}^{h d_v \times d_{\text{model}}}$ |
| Causal mask | $-\infty$ untuk $j > i$, sebelum softmax |

### Persamaan Esensial

$$
\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
$$

$$
\mathrm{head}_i = \mathrm{Attention}(QW_i^Q, KW_i^K, VW_i^V)
$$

$$
\mathrm{MultiHead}(Q,K,V) = \mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)\,W^O
$$

$$
P_{\mathrm{MHA}} = 4 d_{\text{model}}^2 \;(\text{tanpa bias}), \qquad
\text{MAC attention} = 2 n^2 d_{\text{model}}
$$

### Simbol Kunci

| Simbol | Makna | Simbol | Makna |
|---|---|---|---|
| $n, m$ | panjang query, key/value | $h$ | jumlah head |
| $d_{\text{model}}$ | lebar residual stream | $d_k, d_v$ | lebar per head |
| $W_i^{Q,K,V}$ | proyeksi head ke-$i$ | $W^O$ | proyeksi output |
| $A$ | bobot attention (baris Σ = 1) | $M$ | mask aditif $0 / {-\infty}$ |

### Konfigurasi Umum

| Model | $d_{\text{model}}$ | $h$ | $d_k = d_v$ |
|---|---|---|---|
| Transformer base[^vaswani2017] | 512 | 8 | 64 |
| Transformer big[^vaswani2017] | 1024 | 16 | 64 |
| BERT-base[^devlin2018] | 768 | 12 | 64 |

### Algoritma (5 Langkah)

1. Proyeksikan: $Q_i, K_i, V_i \leftarrow XW_i^Q, XW_i^K, XW_i^V$ untuk semua $i$ (paralel).
2. Skor: $S_i = Q_iK_i^{\top}/\sqrt{d_k}$; tambah mask $M$ bila ada.
3. Bobot: $A_i = \mathrm{softmax}(S_i)$ per baris.
4. Agregasi: $\mathrm{head}_i = A_iV_i$; concat semua head.
5. Campur: $\mathrm{Output} = \mathrm{Concat} \cdot W^O$.

### Prinsip & Jebakan Umum

- Skala **$\sqrt{d_k}$**, bukan $d_k$ (normalisasi varians, bukan mean).
- Mask **sebelum** softmax; menolkan bobot setelah softmax merusak normalisasi.
- Concat ≠ averaging; pemisahan head dipertahankan sampai $W^O$.
- Multi-head ≠ ensemble; semua head dilatih jointly.
- $h$ harus membagi $d_{\text{model}}$ (implementasi standar).
- Biaya attention kuadratik $\mathcal{O}(n^2 d)$; dominan saat $n > 2 d_{\text{model}}$.

---

## 10. Evaluasi Pemahaman

> [!question] Instruksi
> Kerjakan kelima soal berikut tanpa melihat kunci jawaban. Soal menguji pemahaman konseptual, analitis, dan numerik — bukan hafalan.

**Q1 (Konseptual).** Jelaskan mengapa single-head attention berdimensi penuh $d_{\text{model}}$ tidak dapat menggantikan multi-head attention meskipun jumlah parameter dan biaya komputasinya sama. Apa peran spesifik $W^O$, dan apa yang hilang jika $W^O$ diganti matriks identitas?

**Q2 (Analitis).** Masking dilakukan dengan menambahkan $-\infty$ pada skor **sebelum** softmax. Analisis apa yang rusak jika alternatifnya adalah "hitung softmax atas semua posisi, lalu nolkan bobot posisi terlarang **sesudahnya**". Tinjau dari sisi (a) normalisasi probabilitas dan (b) aliran gradien saat pelatihan.

**Q3 (Numerik).** Sebuah model Transformer memiliki $d_{\text{model}} = 768$ dan $h = 12$ (konfigurasi attention BERT-base). Hitung: (a) $d_k = d_v$; (b) jumlah parameter satu blok MHA **tanpa bias** (rinci per komponen); (c) totalnya **dengan bias** gaya PyTorch default.

**Q4 (Numerik).** Satu head dengan $d_k = 4$ menghasilkan skor dot product mentah $(2, 2, 0)$ untuk sebuah query terhadap tiga key. Value ketiga key tersebut adalah $v_1 = (1, 0)$, $v_2 = (0, 1)$, $v_3 = (1, 1)$. Hitung bobot attention dan output head tersebut (4 desimal). Gunakan $e \approx 2{,}718282$.

**Q5 (Analitis).** Seorang insinyur mengusulkan mengganti penskalaan $1/\sqrt{d_k}$ dengan $1/d_k$ agar "skor lebih aman". Dengan asumsi komponen $q, k$ independen bermean 0 dan bervarians 1, evaluasi usulan tersebut secara matematis: apa yang terjadi pada varians skor dan pada perilaku softmax saat $d_k$ membesar? Mengapa $\sqrt{d_k}$ adalah pilihan yang tepat?

---

## 11. Jawaban dan Pembahasan Evaluasi

### Jawaban Q1

Single-head penuh menghasilkan **satu** distribusi softmax per query, sehingga seluruh jenis relasi (sintaksis, koreferensi, posisional, ...) harus berbagi satu anggaran probabilitas dan outputnya adalah **satu rata-rata berbobot** — averaging ini menghambat perhatian simultan ke subruang representasi berbeda pada posisi berbeda, sebagaimana dinyatakan penulis Transformer.[^vaswani2017] Multi-head memberi $h$ distribusi independen dalam $h$ subruang terlatih, dengan biaya sama karena $d_k = d_{\text{model}}/h$.

Peran $W^O$: **mencampur dan merutekan** kontribusi antar-head secara terlatih ke ruang $d_{\text{model}}$; ia satu-satunya titik interaksi antar-head pada forward pass dan jalur bagi gradien untuk mengoordinasikan pembagian peran antar-head. Jika diganti identitas (mungkin secara dimensi karena $h d_v = d_{\text{model}}$), blok fitur tiap head tetap tersegresi pada output sublayer — tidak ada kombinasi lintas-head yang dipelajari di dalam sublayer attention itu sendiri (pencampuran baru terjadi belakangan melalui FFN), sehingga fleksibilitas dan kapasitas ekspresi berkurang.

### Jawaban Q2

**(a) Normalisasi.** Softmax atas semua posisi memberi baris berjumlah 1 *termasuk* massa probabilitas posisi terlarang. Menolkan sebagian bobot sesudahnya membuat jumlah baris $< 1$; output bukan lagi kombinasi konveks yang benar dan distribusi harus dinormalisasi ulang — yang secara efektif setara dengan softmax ulang atas posisi yang diizinkan. Dengan $-\infty$ sebelum softmax, $e^{-\infty} = 0$ dan penyebut softmax **hanya menjumlahkan posisi yang diizinkan**: normalisasi benar sejak awal, tanpa langkah tambahan.

**(b) Gradien.** Bila softmax dihitung atas semua posisi, logit posisi terlarang tetap terlibat dalam penyebut dan menerima gradien melalui suku-suku Jacobian softmax — model dapat "belajar" mengubah logit terlarang dan memengaruhi bobot posisi legal secara tidak sah (kebocoran informasi masa depan pada decoder). Dengan $-\infty$ sebelum softmax, posisi terlarang keluar dari komputasi probabilitas sepenuhnya, menjaga properti auto-regresif.[^vaswani2017]

### Jawaban Q3

**(a)** $d_k = d_v = 768/12 = \mathbf{64}$.

**(b)** Tanpa bias:
- Satu matriks proyeksi: $768 \times 64 = 49.152$.
- Proyeksi Q, K, V: $3 \times 12 = 36$ matriks → $36 \times 49.152 = 1.769.472$.
- $W^O$: $(12 \times 64) \times 768 = 768 \times 768 = 589.824$.
- Total: $1.769.472 + 589.824 = \mathbf{2.359.296}$. Cek cepat: $4 d_{\text{model}}^2 = 4 \times 768^2 = 4 \times 589.824 = 2.359.296$. ✓

**(c)** Bias PyTorch default: `in_proj_bias` $3 \times 768 = 2.304$ + bias `out_proj` $768$ → total bias $4 \times 768 = 3.072$.[^pytorch-mha] Total: $2.359.296 + 3.072 = \mathbf{2.362.368}$.

**Makna hasil:** jumlah parameter tidak bergantung pada $h$ (12 head maupun 1 head penuh sama-sama $4d^2$) — menegaskan paritas biaya multi-head.

### Jawaban Q4

Skala: $\sqrt{d_k} = \sqrt{4} = 2$ → logit efektif $(2/2,\; 2/2,\; 0/2) = (1, 1, 0)$.

Eksponensiasi: $e^1 = 2{,}718282$ (dua kali), $e^0 = 1$. Penyebut: $2{,}718282 + 2{,}718282 + 1 = 6{,}436564$.

$$
A = \left(\tfrac{2{,}718282}{6{,}436564},\; \tfrac{2{,}718282}{6{,}436564},\; \tfrac{1}{6{,}436564}\right) = (0{,}4223,\; 0{,}4223,\; 0{,}1554)
$$

Cek: $0{,}4223 + 0{,}4223 + 0{,}1554 = 1{,}0000$. ✓

Output:

$$
\mathrm{head} = 0{,}422319 \cdot (1,0) + 0{,}422319 \cdot (0,1) + 0{,}155362 \cdot (1,1) = (\mathbf{0{,}5777},\; \mathbf{0{,}5777})
$$

**Interpretasi:** dua key dengan skor sama berbagi bobot yang sama; output berada di dalam *convex hull* value (semua komponen di $[0,1]$). Kesalahan umum: lupa membagi $\sqrt{d_k}$ (akan menghasilkan bobot $\approx (0{,}4223 \to 0{,}4223$? tidak — tanpa skala: $e^2 = 7{,}389$, penyebut $15{,}778$, bobot $(0{,}4683, 0{,}4683, 0{,}0634)$, output $(0{,}5317, 0{,}5317)$ — berbeda!). Penskalaan mengubah hasil secara material, bukan kosmetik.

### Jawaban Q5

Dengan asumsi tersebut, $\mathrm{Var}(q \cdot k) = d_k$ (Persamaan 6). Maka:

- Skala $1/\sqrt{d_k}$: $\mathrm{Var} = d_k / d_k = 1$ — **konstan terhadap $d_k$**. Distribusi logit menjaga "suhu" yang sama berapapun lebar head; softmax tidak saturasi dan tetap selektif.
- Skala $1/d_k$: $\mathrm{Var} = d_k / d_k^2 = 1/d_k$ — **menyusut** seiring $d_k$ membesar. Logit makin seragam mendekati nol → softmax mendekati distribusi uniform → attention kehilangan selektivitas dan sinyal pembeda antar-key melemah justru ketika dimensi (kapasitas) bertambah; gradien terhadap perbedaan skor ikut mengecil.

Kesimpulan: $\sqrt{d_k}$ adalah **satu-satunya** penskalaan pangkat yang menormalkan varians ke konstanta (karena standar deviasi dot product $= \sqrt{d_k}$); $1/d_k$ over-koreksi. Usulan insinyur tersebut ditolak.[^vaswani2017] Catatan kejujuran ilmiah: argumen varians memakai idealisasi independensi mean-0 variance-1 sebagaimana disajikan paper; ia memotivasi desain, bukan identitas eksak sepanjang pelatihan.

---

## Penempatan dalam Bundle OKF

Berkas ini adalah satu **concept** dengan ID `multi-head-attention/multiple-attention-heads` dalam bundle bertema Transformer. Struktur bundle minimal yang disarankan (OKF v0.3 §3, §8):[^okf-spec]

```text
bundles/transformer/
  index.md                                  # metadata bundle + daftar isi (reserved)
  log.md                                    # opsional: riwayat perubahan (reserved)
  multi-head-attention/
    index.md                                # daftar isi subbab, tanpa frontmatter
    multi-head-attention.md                 # konsep induk bab
    multiple-attention-heads.md             # dokumen ini
    scaled-dot-product-attention.md         # konsep sibling (boleh belum ditulis)
```

Contoh `index.md` root bundle minimal (perhatikan `okf_version` **dikutip** sesuai §4/§8.1):

```yaml
---
okf_version: "0.3"
title: Transformer Knowledge Bundle
description: Konsep-konsep arsitektur Transformer untuk pembelajaran dan rujukan teknis.
---
```

Body `index.md` kemudian berisi daftar ber-heading, misalnya `# Multi-Head Attention` dengan entri bertautan ke konsep beserta deskripsi satu kalimatnya.

> [!tip] Navigasi Obsidian (ekstensi non-OKF)
> Untuk kenyamanan pengguna Obsidian: [[Multi-Head Attention]] · [[Scaled Dot-Product Attention]] · [[Self-Attention]] · [[Transformer]] · [[Positional Encoding]]
> Sesuai OKF v0.3 §6.1, `[[wikilinks]]` **tidak** diperlakukan sebagai link graf OKF; tautan resmi antar-konsep dalam dokumen ini menggunakan Markdown link standar (yang juga berfungsi penuh di Obsidian).

---

*Seluruh sumber tercantum pada field `sources` di frontmatter (dengan tautan); atribusi per klaim menggunakan footnote berlabel `id` sumber sesuai OKF v0.3 §5.1 dan §4.2. Definisi footnote di bawah ini berfungsi sebagai daftar referensi bertautan di akhir materi.*

[^vaswani2017]: Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS 2017. https://arxiv.org/abs/1706.03762
[^bahdanau2015]: Bahdanau, D., Cho, K., & Bengio, Y. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR 2015. https://arxiv.org/abs/1409.0473
[^michel2019]: Michel, P., Levy, O., & Neubig, G. (2019). *Are Sixteen Heads Really Better than One?* NeurIPS 2019. https://arxiv.org/abs/1905.10650
[^voita2019]: Voita, E., Talbot, D., Moiseev, F., Sennrich, R., & Titov, I. (2019). *Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned*. ACL 2019. https://arxiv.org/abs/1905.09418
[^shazeer2019]: Shazeer, N. (2019). *Fast Transformer Decoding: One Write-Head is All You Need*. https://arxiv.org/abs/1911.02150
[^ainslie2023]: Ainslie, J., et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. EMNLP 2023. https://arxiv.org/abs/2305.13245
[^devlin2018]: Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2018). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. https://arxiv.org/abs/1810.04805
[^dosovitskiy2020]: Dosovitskiy, A., et al. (2020). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. https://arxiv.org/abs/2010.11929
[^pytorch-mha]: PyTorch Documentation. *torch.nn.MultiheadAttention*. https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html
[^alammar2018]: Alammar, J. *The Illustrated Transformer* (sumber pedagogis sekunder). https://jalammar.github.io/illustrated-transformer/
[^okf-spec]: Open Knowledge Format (OKF) Specification v0.3, repositori resmi `open-knowledge-format/open-knowledge-format` (diakses 30 Desember 2026). https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md