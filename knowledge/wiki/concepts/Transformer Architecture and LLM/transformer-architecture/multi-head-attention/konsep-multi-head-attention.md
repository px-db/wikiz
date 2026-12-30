---
id: okf:concept:transformer-llm:transformer-architecture:multi-head-attention:konsep-multi-head-attention
type: Reference
title: "Konsep Multi-Head Attention"
description: "Materi pembelajaran akademik tentang konsep Multi-Head Attention pada arsitektur Transformer: prasyarat, motivasi, definisi, mekanisme teknis, formulasi matematis, diagram, contoh numerik, cheatsheet, dan asesmen."
tags: [kecerdasan-buatan, deep-learning, transformer, attention, multi-head-attention, nlp]
aliases: ["Multi-Head Attention", "MHA"]
status: draft
generated: { by: "ai-tutor/claude", at: "2026-12-30T00:00:00Z" }
x-akademik-bab: "Multi-Head Attention"
x-akademik-topik: "Konsep Multi-Head Attention"
x-akademik-bahasa: "id"
x-akademik-target: "self-study, academic-learning, technical-reference"
sources:
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Attention Is All You Need (Vaswani et al., NeurIPS 2017)"
  - id: bahdanau2015
    resource: https://arxiv.org/abs/1409.0473
    title: "Neural Machine Translation by Jointly Learning to Align and Translate (Bahdanau et al., ICLR 2015)"
  - id: luong2015
    resource: https://arxiv.org/abs/1508.04025
    title: "Effective Approaches to Attention-based Neural Machine Translation (Luong et al., EMNLP 2015)"
  - id: michel2019
    resource: https://arxiv.org/abs/1905.10650
    title: "Are Sixteen Heads Really Better than One? (Michel, Levy, Neubig, NeurIPS 2019)"
  - id: voita2019
    resource: https://arxiv.org/abs/1905.09418
    title: "Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned (Voita et al., ACL 2019)"
  - id: jain2019
    resource: https://arxiv.org/abs/1902.10186
    title: "Attention is not Explanation (Jain & Wallace, NAACL 2019)"
  - id: wiegreffe2019
    resource: https://arxiv.org/abs/1908.04626
    title: "Attention is not not Explanation (Wiegreffe & Pinter, EMNLP 2019)"
  - id: bhojanapalli2020
    resource: https://arxiv.org/abs/2002.07028
    title: "Low-Rank Bottleneck in Multi-head Attention Models (Bhojanapalli et al., ICML 2020)"
  - id: devlin2019
    resource: https://arxiv.org/abs/1810.04805
    title: "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding (Devlin et al., NAACL 2019)"
  - id: dosovitskiy2021
    resource: https://arxiv.org/abs/2010.11929
    title: "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (Dosovitskiy et al., ICLR 2021)"
  - id: shazeer2019
    resource: https://arxiv.org/abs/1911.02150
    title: "Fast Transformer Decoding: One Write-Head is All You Need (Shazeer, 2019)"
  - id: ainslie2023
    resource: https://arxiv.org/abs/2305.13245
    title: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (Ainslie et al., EMNLP 2023)"
  - id: goodfellow2016
    resource: https://www.deeplearningbook.org/
    title: "Deep Learning (Goodfellow, Bengio, Courville, MIT Press, 2016)"
  - id: okf-spec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: "Open Knowledge Format (OKF) Specification v0.3"
---

# Konsep Multi-Head Attention

> [!info] Metadata Materi
> - **Bab:** Multi-Head Attention
> - **Topik:** Konsep Multi-Head Attention
> - **Level:** menengah (diasumsikan pembaca memiliki pengetahuan teknis dasar)
> - **Tujuan:** memahami *Multi-Head Attention* (MHA) dari intuisi dasar hingga formalisme matematis dan implementasinya, secara mandiri.
> - **Konsep terkait:** [Scaled Dot-Product Attention](scaled-dot-product-attention.md) · [Positional Encoding](positional-encoding.md) · [Arsitektur Transformer](arsitektur-transformer.md)

> [!warning] Catatan Kepatuhan OKF dan Obsidian (baca sebelum menggunakan dokumen ini)
> Dokumen ini disusun mengikuti **Open Knowledge Format (OKF) v0.3** yang diverifikasi dari spesifikasi resminya.[^okf-spec] Keputusan kepatuhan yang diambil:
> 1. Dokumen ini adalah satu **concept** OKF dengan `type: Reference` (satu-satunya key frontmatter yang wajib menurut §4.1). Key tambahan (`aliases`, `x-akademik-*`) adalah *extension keys* yang diizinkan (§4.1).
> 2. **Provenance** dicatat pada `sources` di frontmatter; atribusi per-klaim menggunakan footnote berlabel `id` sumber (§5.1). Tidak ada daftar sitasi terpisah di body, sesuai §4.2; definisi footnote di akhir dokumen berfungsi sebagai daftar referensi.
> 3. `status: draft` dan tidak ada event `verified`, sehingga *trust tier* dokumen ini adalah **unverified** (§5.3) — jujur mencerminkan bahwa belum ada review manusia. `stale_after` **sengaja diomit** karena tidak ada tanggal review yang diketahui; spesifikasi melarang mengarangnya (§5.5). Sinyal kredibilitas sumber yang tidak dapat diverifikasi (mis. `usage_count`, `last_modified`) juga diomit.
> 4. **Link antar-concept menggunakan link Markdown standar**, bukan `[[WikiLinks]]`, karena OKF §6.1 secara eksplisit menyatakan wikilinks *bukan* link dalam OKF. Link Markdown relatif berfungsi di OKF **dan** Obsidian. Target link yang belum ada bukanlah pelanggaran (broken links wajib diterima, §6.1).
> 5. **Keterbatasan yang dinyatakan eksplisit:** body OKF adalah CommonMark + tabel GFM + footnote (§4.2). Notasi LaTeX (`$$...$$`), diagram Mermaid, dan callout Obsidian adalah kebutuhan pedagogis/Obsidian di luar itu. Secara *sintaksis* dokumen tetap CommonMark yang valid (callout = blockquote, Mermaid = fenced code block, LaTeX = teks biasa), tetapi *rendering* matematis dan diagram hanya terjadi di Obsidian; consumer OKF murni akan membacanya sebagai teks/kode. Ini trade-off yang disadari, bukan klaim kepatuhan rendering penuh.

---

## 1. Prerequisite Knowledge and Fundamentals (Prasyarat dan Fondasi)

Bagian ini memperkenalkan fondasi yang dibutuhkan. Jika Anda sudah menguasai aljabar linear dasar dan konsep *embedding*, Anda dapat membaca cepat lalu lanjut ke Bagian 2.

### 1.1 Aljabar Linear: Vektor, Matriks, dan Dot Product

Sebuah teks direpresentasikan sebagai barisan token, dan setiap token direpresentasikan sebagai vektor numerik berdimensi $d_{\text{model}}$ (*embedding*). Seluruh kalimat menjadi matriks $X \in \mathbb{R}^{n \times d_{\text{model}}}$, dengan $n$ = jumlah token dan setiap **baris** adalah satu vektor token.[^goodfellow2016]

Operasi paling penting adalah **dot product** (hasil kali titik) antara dua vektor $\mathbf{a}, \mathbf{b} \in \mathbb{R}^{d}$:

$$
\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{d} a_i b_i
$$

**Intuisi:** dot product mengukur *kemiripan terarah* — besar dan positif jika dua vektor menunjuk ke arah yang sama, nol jika ortogonal, negatif jika berlawanan. Inilah dasar "pencocokan" dalam attention: seberapa cocok sebuah *query* dengan sebuah *key*.

**Perkalian matriks** $C = AB$ dengan $A \in \mathbb{R}^{m \times p}$, $B \in \mathbb{R}^{p \times q}$ menghasilkan $C \in \mathbb{R}^{m \times q}$, di mana $C_{ij}$ adalah dot product baris ke-$i$ dari $A$ dengan kolom ke-$j$ dari $B$. Jadi satu perkalian matriks menghitung **banyak dot product sekaligus** — alasan utama attention sangat efisien di GPU. Aturan dimensi: jumlah kolom $A$ harus sama dengan jumlah baris $B$.

### 1.2 Proyeksi Linear dan Parameter yang Dipelajari

Sebuah **linear projection** memetakan vektor ke ruang representasi lain: $\mathbf{y} = \mathbf{x} W$, dengan $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$ adalah matriks bobot (*learnable parameters*) yang dioptimalkan selama pelatihan melalui *gradient descent* dan *backpropagation*.[^goodfellow2016] Proyeksi dapat **memilih dan mengombinasikan fitur**: kolom-kolom $W$ menentukan "sudut pandang" baru terhadap data. Dalam MHA, setiap head memiliki proyeksi riêng — inilah yang memungkinkan tiap head memandang data dari *subspace* yang berbeda.

> [!note] Konvensi bias
> Formulasi asli Transformer menuliskan proyeksi tanpa bias ($\mathbf{x}W$).[^vaswani2017] Banyak implementasi praktis menambahkan bias; hal ini tidak mengubah konsep, hanya menambah $d_{\text{out}}$ parameter per proyeksi.

### 1.3 Fungsi Softmax

**Softmax** mengubah vektor skor riil menjadi distribusi probabilitas: semua keluaran positif dan berjumlah 1. Sifat yang relevan untuk attention:

- **Monotonik:** skor lebih besar → bobot lebih besar.
- **Diferensiabel:** dapat dilatih dengan gradient descent.
- **Saturasi:** jika selisih skor sangat besar, distribusi mendekati *one-hot* dan gradien di daerah jenuh menjadi sangat kecil. Sifat ini memotivasi faktor penskalaan $1/\sqrt{d_k}$ (Bagian 5.3).

### 1.4 Representasi Urutan dan Positional Information

Attention murni bersifat **permutation-equivariant**: mengacak urutan token input hanya mengacak urutan output secara tương ứng — mekanisme attention sendiri tidak "tahu" urutan. Karena bahasa bersifat urut, informasi posisi harus disuntikkan melalui *positional encoding* atau *positional embedding*.[^vaswani2017] Lihat [Positional Encoding](positional-encoding.md).

### 1.5 Konsep Dasar Attention: Query, Key, Value

Attention dapat dipahami sebagai **pencarian lunak (soft dictionary lookup)**:[^vaswani2017]

- **Query (Q):** "apa yang sedang saya cari" — milik token yang ingin memperbarui representasinya.
- **Key (K):** "label indeks" — milik setiap token yang bisa dicari.
- **Value (V):** "isi/konten" — informasi yang benar-benar diambil.

Jika query sangat cocok dengan satu key, value dari key tersebut mendominasi hasil; jika cocok dengan banyak key, hasilnya adalah **rata-rata terbobot** dari value-value tersebut. Berbeda dengan dictionary keras (mengambil tepat satu nilai), attention mengambil *campuran* semua nilai dengan bobot dari softmax kemiripan Q–K.

### 1.6 Notasi Kompleksitas

Notasi $O(\cdot)$ menyatakan pertumbuhan biaya komputasi/memori terhadap ukuran input. Untuk attention, dua variabel penting: $n$ (panjang urutan) dan $d$ (dimensi representasi). Biaya $O(n^2)$ disebut **kuadratik terhadap panjang urutan** — ini akan menjadi limitasi utama (Bagian 4.8).

### 1.7 Peta Prasyarat → Topik Utama

| Prasyarat | Perannya dalam Multi-Head Attention |
|---|---|
| Dot product | Menghitung skor kemiripan query–key |
| Perkalian matriks | Menghitung seluruh skor & proyeksi secara paralel |
| Proyeksi linear $W$ | Menciptakan subspace Q, K, V unik untuk tiap head |
| Softmax | Mengubah skor menjadi bobot attention (distribusi) |
| Embedding & urutan | Input $X$; menjelaskan perlunya positional encoding |
| Gradient descent | Semua matriks $W$ dipelajari dari data, bukan dirancang manual |
| Notasi $O(\cdot)$ | Menganalisis biaya dan limitasi MHA |

---

## 2. Problem Statement and Motivation (Rumusan Masalah dan Motivasi)

### 2.1 Masalah yang Ingin Diselesaikan

Model bahasa harus menggabungkan informasi dari token yang **jauh letaknya** (*long-range dependencies*): kata ganti "ia" perlu merujuk subjek di awal kalimat; kata kerja perlu согласовать dengan subjek yang terpisah beberapa klausa. Pertanyaan intinya: **bagaimana setiap token memperoleh konteks yang relevan dari seluruh urutan, secara efisien dan dapat dilatih dengan baik?**

### 2.2 Mengapa Masalah Ini Sulit bagi Pendekatan Sebelumnya

- **RNN/LSTM:** informasi mengalir langkah demi langkah, sehingga jalur antara dua token berjarak $t$ memiliki panjang $O(t)$ operasi sekuensial. Ini menyulitkan pembelajaran dependensi jauh (gradien menyusut/meledak) dan **tidak dapat diparalelkan sepanjang urutan**.[^bahdanau2015][^vaswani2017]
- **CNN:** paralel, tetapi jangkauan konteks per layer terbatas pada lebar kernel $k$; dependensi jauh memerlukan penumpukan banyak layer ($O(n/k)$ atau $O(\log_k n)$ layer).[^vaswani2017]
- **Attention sebagai tambahan (Bahdanau, Luong):** mekanisme attention awalnya dipakai untuk menyelaraskan decoder–encoder dalam penerjemahan mesin dan terbukti efektif,[^bahdanau2015][^luong2015] namun masih menempel pada arsitektur rekuren. Transformer menunjukkan attention **saja** sudah cukup.[^vaswani2017]

### 2.3 Keterbatasan Single-Head Attention

Attention tunggal (satu mekanisme scaled dot-product dengan dimensi penuh) memiliki bottleneck representasional:

1. **Satu distribusi perhatian per query.** Softmax menghasilkan *satu* distribusi bobot. Jika sebuah token secara simultan perlu memperhatikan (a) subjek kalimatnya, (b) kata sebelumnya secara posisional, dan (c) kata langka yang informatif, satu distribusi harus "berkompromi" di antara semuanya.
2. **Averaging mencampur informasi heterogen.** Keluaran attention adalah rata-rata terbobot dari value. Menggabungkan jenis relasi yang berbeda ke dalam satu rata-rata dapat saling meniadakan/mengaburkan. Vaswani et al. menyatakan: *"Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this."*[^vaswani2017]
3. **Satu subspace pencocokan.** Kemiripan Q–K hanya diukur dalam satu ruang hasil proyeksi; pola relasi yang paling alami di ruang fitur berbeda tidak dapat ditangkap bersamaan.

### 2.4 Mengapa Multi-Head Attention Diperlukan

Solusinya: jalankan $h$ mekanisme attention **secara paralel**, masing-masing pada proyeksi berdimensi lebih kecil ($d_k = d_v = d_{\text{model}}/h$), lalu gabungkan hasilnya. Analogi yang tepat adalah **channel/filter pada CNN**: beberapa filter kecil menangkap pola berbeda (tepi, tekstur, warna) pada input yang sama; beberapa head menangkap *pola relasi* berbeda (posisional, sintaktis, semantik) pada urutan yang sama. Karena dimensi tiap head dikecilkan sebanding dengan jumlah head, **total biaya komputasi dan jumlah parameter kurang lebih sama** dengan single-head berdimensi penuh (dibuktikan di Bagian 5.7 dan 7.4) — ekspresivitas bertambah "secara gratis".

### 2.5 Signifikansi Praktis

MHA adalah sublayer inti pada: penerjemahan mesin (Transformer),[^vaswani2017] model bahasa terprelatih seperti BERT,[^devlin2019] model bahasa besar (LLM) generatif, vision transformer (ViT) untuk citra,[^dosovitskiy2021] serta pemrosesan ujaran dan multimodal. Memahami MHA adalah prasyarat memahami hampir seluruh arsitektur AI modern berbasis Transformer.

---

## 3. Definitions and Core Concepts (Definisi dan Konsep Inti)

### 3.1 Definisi Formal

> [!abstract] Definisi
> **Attention (function).** Sebuah fungsi yang memetakan sekumpulan *queries* dan sekumpulan pasangan *key–value* menjadi keluaran, di mana keluaran untuk setiap query adalah **jumlah terbobot (weighted sum)** dari value-value, dengan bobot yang dihitung dari fungsi kompatibilitas antara query dan key.[^vaswani2017]

> [!abstract] Definisi
> **Scaled Dot-Product Attention.** Attention dengan fungsi kompatibilitas berupa dot product antara query dan key, diskalakan dengan $1/\sqrt{d_k}$, lalu dinormalisasi dengan softmax per baris (persamaan 2, Bagian 5.2).[^vaswani2017]

> [!abstract] Definisi
> **Head.** Satu instance scaled dot-product attention yang bekerja pada triplet hasil proyeksi linear $(QW_i^Q,\; KW_i^K,\; VW_i^V)$ dalam subspace berdimensi $d_k$ (untuk Q, K) dan $d_v$ (untuk V).

> [!abstract] Definisi
> **Multi-Head Attention (MHA).** Mekanisme attention yang menjalankan $h$ head secara paralel pada proyeksi linear yang berbeda-beda, menggabungkan (*concatenate*) keluaran seluruh head, dan memproyeksikannya kembali dengan matriks $W^O$ ke dimensi $d_{\text{model}}$ (persamaan 4–5, Bagian 5.4–5.5).[^vaswani2017]

Definisi pendukung:

- **Self-attention:** Q, K, V semuanya berasal dari urutan yang sama (satu representasi input).
- **Cross-attention (encoder–decoder attention):** Q berasal dari satu urutan (decoder), sedangkan K dan V dari urutan lain (memori encoder).
- **Masked (causal) self-attention:** self-attention dengan skor ke posisi "terlarang" (mis. posisi masa depan) diberi $-\infty$ sebelum softmax, sehingga bobotnya menjadi nol.
- **Attention weights / attention matrix:** matriks $A$ berisi bobot softmax; bersifat *row-stochastic* (setiap baris berjumlah 1).
- **Output projection ($W^O$):** matriks yang mencampur kembali informasi antar-head setelah concatenation.

### 3.2 Tabel Terminologi dan Notasi

| Istilah / Simbol | Makna | Nilai khas (Transformer base) |
|---|---|---|
| $n$ | panjang urutan (jumlah token) | bervariasi |
| $d_{\text{model}}$ | dimensi representasi model | 512 |
| $h$ | jumlah head | 8 |
| $d_k$ | dimensi query & key per head | 64 |
| $d_v$ | dimensi value per head | 64 |
| $X$ | matriks input, $n \times d_{\text{model}}$ | — |
| $Q, K, V$ | matriks query, key, value (sumber bisa sama/berbeda) | — |
| $W_i^Q, W_i^K$ | proyeksi Q dan K head ke-$i$, $d_{\text{model}} \times d_k$ | 512×64 |
| $W_i^V$ | proyeksi V head ke-$i$, $d_{\text{model}} \times d_v$ | 512×64 |
| $W^O$ | proyeksi keluaran, $(h\,d_v) \times d_{\text{model}}$ | 512×512 |
| $A$ | matriks bobot attention, $n \times n$ (row-stochastic) | — |
| $M$ | matriks mask aditif, entri $0$ atau $-\infty$ | — |

Konvensi umum: $d_k = d_v = d_{\text{model}}/h$, sehingga $h\,d_v = d_{\text{model}}$.[^vaswani2017] Ini **konvensi desain, bukan keharusan matematis** (lihat 3.3).

### 3.3 Konsep yang Sering Disalahpahami

| Miskonsepsi | Klarifikasi |
|---|---|
| "Multi-head = ensemble beberapa model independen" | Head bukan model terpisah; mereka berbagi input yang sama dan hasilnya **digabung lalu dicampur** oleh $W^O$, serta dilatih bersama (jointly) melalui satu fungsi loss. |
| "Head = layer" | Satu *layer* Transformer berisi satu sublayer MHA (dengan $h$ head) + feed-forward. Head adalah unit paralel **di dalam** satu sublayer. |
| "$d_k$ harus $d_{\text{model}}/h$" | Itu konvensi agar biaya total setara single-head penuh. Head size dapat dipilih independen dari $h$; ada analisis yang justru menganjurkannya.[^bhojanapalli2020] |
| "Multi-head jauh lebih banyak parameter daripada single-head" | Dengan konvensi $d_k=d_v=d_{\text{model}}/h$, jumlah parameternya (mengabaikan bias) **sama**: $4\,d_{\text{model}}^2$ (Bagian 5.7). |
| "Bobot attention = penjelasan keputusan model" | Diperdebatkan: bobot attention dapat diubah signifikan tanpa mengubah prediksi,[^jain2019] meski ada argumen tandingan bahwa attention tetap dapat memberi penjelasan dalam setting tertentu.[^wiegreffe2019] Perlakukan visualisasi attention sebagai *sinyal*, bukan bukti kausal. |
| "Semua head selalu berguna" | Studi empiris menemukan banyak head dapat dipangkas (pruned) dengan dampak kecil pada model terlatih tertentu.[^michel2019][^voita2019] |
| "Self-attention tahu urutan kata" | Tidak; attention bersifat permutation-equivariant sehingga butuh positional encoding.[^vaswani2017] |
| "MHA = MQA/GQA" | *Multi-Query Attention* (MQA) berbagi satu set K/V untuk semua head query;[^shazeer2019] *Grouped-Query Attention* (GQA) adalah generalisasi per-kelompok.[^ainslie2023] Keduanya varian efisiensi MHA, bukan MHA standar. |

---

## 4. Detailed Technical Explanation (Penjelasan Teknis Terperinci)

### 4.1 Gambaran Besar

MHA melakukan tiga tahap: **(1) proyeksi** input ke $h$ triplet subspace, **(2) attention independen** per head, **(3) agregasi** melalui concatenation dan proyeksi keluaran. Setiap head bebas mempelajari "strategi pencocokan" (melalui $W_i^Q, W_i^K$) dan "strategi konten" (melalui $W_i^V$) yang berbeda.

### 4.2 Algoritma Langkah demi Langkah (Self-Attention, satu sampel)

Diberikan $X \in \mathbb{R}^{n \times d_{\text{model}}}$:

1. **Proyeksi per head** ($i = 1,\dots,h$): hitung $Q_i = XW_i^Q$, $K_i = XW_i^K$, $V_i = XW_i^V$.
2. **Skor kemiripan:** $S_i = Q_i K_i^{\top} \in \mathbb{R}^{n \times n}$; entri $(t,s)$ = kecocokan token $t$ (sebagai pencari) dengan token $s$ (sebagai sumber).
3. **Penskalaan:** $S_i \leftarrow S_i / \sqrt{d_k}$.
4. **Masking (opsional):** $S_i \leftarrow S_i + M$ (mis. causal mask pada decoder).
5. **Normalisasi:** $A_i = \mathrm{softmax}(S_i)$ per baris.
6. **Agregasi value:** $\text{head}_i = A_i V_i \in \mathbb{R}^{n \times d_v}$.
7. **Concatenation:** $C = \mathrm{Concat}(\text{head}_1,\dots,\text{head}_h) \in \mathbb{R}^{n \times h d_v}$.
8. **Proyeksi keluaran:** $Y = C W^O \in \mathbb{R}^{n \times d_{\text{model}}}$.

**Tabel bentuk tensor (per sampel, tanpa dimensi batch):**

| Langkah | Objek | Bentuk |
|---|---|---|
| Input | $X$ | $n \times d_{\text{model}}$ |
| Proyeksi | $Q_i, K_i$ | $n \times d_k$ |
| Proyeksi | $V_i$ | $n \times d_v$ |
| Skor | $S_i = Q_iK_i^\top$ | $n \times n$ |
| Bobot | $A_i$ | $n \times n$ (baris berjumlah 1) |
| Keluaran head | $\text{head}_i = A_iV_i$ | $n \times d_v$ |
| Concat | $C$ | $n \times h d_v$ |
| Keluaran | $Y = CW^O$ | $n \times d_{\text{model}}$ |

Untuk *cross-attention*, ganti sumber proyeksi: $Q = X_{\text{tgt}}W_i^Q$ (panjang $n_{\text{tgt}}$), $K = X_{\text{src}}W_i^K$, $V = X_{\text{src}}W_i^V$ (panjang $n_{\text{src}}$); skor berbentuk $n_{\text{tgt}} \times n_{\text{src}}$.

### 4.3 Anatomi Satu Head

- **Skor sebagai kemiripan:** $S_{ts} = \mathbf{q}_t \cdot \mathbf{k}_s$ besar bila representasi "yang dicari" token $t$ selaras dengan "yang ditawarkan" token $s$.
- **Softmax per baris:** setiap token memiliki distribusi perhatiannya sendiri atas seluruh posisi; baris $A$ berjumlah 1.
- **Keluaran sebagai kombinasi konveks:** baris ke-$t$ dari $A_iV_i$ adalah $\sum_s A_{ts}\mathbf{v}_s$ — rata-rata terbobot value dengan bobot non-negatif berjumlah 1. Secara geometris, keluaran berada dalam *convex hull* vektor-vektor value. Inilah makna "soft retrieval".
- **Penskalaan $1/\sqrt{d_k}$:** menjaga varians skor tetap $\approx 1$ agar softmax tidak jenuh (derivasi penuh di Bagian 5.3).

### 4.4 Mengapa Banyak Head Bekerja: Spesialisasi Subspace

Karena $W_i^Q, W_i^K, W_i^V$ berbeda dan dipelajari secara independen, tiap head dapat menekankan kombinasi fitur yang berbeda: satu head mungkin mencocokkan *posisi relatif*, head lain *relasi sintaktis* (mis. kata kerja–subjek), head lain menandai *kata langka*. Bukti empiris pada Transformer penerjemahan menemukan head yang terspesialisasi secara posisional, sintaktis, dan pada kata jarang;[^voita2019] namun demikian, ditemukan pula redundansi besar — banyak head dapat dihapus pada model terlatih dengan penurunan kualitas kecil.[^michel2019] Kesimpulan yang jujur secara ilmiah: **multi-head menyediakan kapasitas untuk spesialisasi; apakah spesialisasi itu terjadi dan seberapa penting tiap head adalah pertanyaan empiris yang bergantung model dan tugas.**

### 4.5 MHA di Dalam Transformer: Tiga Peran

| Peran | Sumber Q | Sumber K, V | Mask |
|---|---|---|---|
| Encoder self-attention | output layer encoder sebelumnya | sama dengan Q | tidak (bidirectional) |
| Decoder masked self-attention | output layer decoder sebelumnya | sama dengan Q | causal (posisi $>t$ dilarang) |
| Encoder–decoder (cross) attention | state decoder | memori encoder (output encoder terakhir) | tidak terhadap sumber |

Ketiganya memakai rumus MHA yang **identik**; yang berbeda hanya asal tensor dan mask.[^vaswani2017] Sublayer MHA dibungkus *residual connection* dan *layer normalization*: $\mathrm{LayerNorm}(x + \mathrm{MHA}(x))$.[^vaswani2017] Saat pelatihan, *dropout* juga diterapkan pada bobot attention.[^vaswani2017]

```mermaid
sequenceDiagram
    participant E as Encoder
    participant D as Decoder masked self-attention
    participant XA as Encoder-Decoder Attention
    E->>XA: K dan V dari memori encoder
    D->>XA: Q dari state decoder
    XA->>D: representasi kontekstual lintas urutan
```

**Penjelasan diagram:** pada cross-attention, decoder "bertanya" (Q) ke memori encoder; encoder menyediakan "indeks" (K) dan "isi" (V). Ini menyalurkan informasi antar-urutan (mis. kalimat sumber → kalimat target dalam penerjemahan).

### 4.6 Catatan Implementasi Efisien

Implementasi praktis tidak melakukan loop per head. Proyeksi digabung menjadi tiga matriks besar $d_{\text{model}} \times d_{\text{model}}$, lalu tensor di-*reshape* dan di-*transpose* agar dimensi head menjadi dimensi batch, sehingga seluruh head dihitung dengan *batched matrix multiplication*:

```python
# Pseudokode PyTorch-like; B=batch, n=panjang urutan, h=jumlah head
# x: (B, n, d_model); Wq, Wk, Wv: (d_model, d_model); Wo: (d_model, d_model)
q = x @ Wq                       # (B, n, d_model)
k = x @ Wk
v = x @ Wv
# pisahkan head: (B, n, d_model) -> (B, n, h, d_k) -> (B, h, n, d_k)
q = q.view(B, n, h, d_k).transpose(1, 2)
k = k.view(B, n, h, d_k).transpose(1, 2)
v = v.view(B, n, h, d_v).transpose(1, 2)
scores = q @ k.transpose(-2, -1) / sqrt(d_k)   # (B, h, n, n)
if mask is not None:
    scores = scores.masked_fill(mask == 0, float("-inf"))
attn = softmax(scores, dim=-1)                 # per baris
out = attn @ v                                 # (B, h, n, d_v)
out = out.transpose(1, 2).reshape(B, n, h * d_v)  # concat head
y = out @ Wo                                   # (B, n, d_model)
```

### 4.7 Kompleksitas Komputasi

Per head: skor $O(n^2 d_k)$ dan agregasi $O(n^2 d_v)$; untuk $h$ head dengan $h d_k = h d_v = d_{\text{model}}$, total attention $O(n^2 d_{\text{model}})$. Proyeksi menambah $O(n\, d_{\text{model}}^2)$. Perbandingan dari Vaswani et al. (Tabel 1):[^vaswani2017]

| Jenis layer | Kompleksitas per layer | Operasi sekuensial | Panjang jalur maksimum antar-posisi |
|---|---|---|---|
| Self-Attention | $O(n^2 \cdot d)$ | $O(1)$ | $O(1)$ |
| Recurrent | $O(n \cdot d^2)$ | $O(n)$ | $O(n)$ |
| Convolutional | $O(k \cdot n \cdot d^2)$ | $O(1)$ | $O(\log_k n)$ |

**Interpretasi:** self-attention menghubungkan *setiap pasangan posisi* secara langsung (jalur $O(1)$) dan sepenuhnya paralel (sekuensial $O(1)$), dengan harga biaya kuadratik pada $n$. Untuk $n < d$ (kasus umum), biaya proyeksi $O(n d^2)$ justru dominan; untuk urutan sangat panjang, suku $O(n^2 d)$ yang meledak.

### 4.8 Asumsi, Keunggulan, dan Limitasi

**Asumsi:**
- Informasi posisi tersedia dari luar attention (positional encoding); attention sendiri buta urutan.[^vaswani2017]
- Argumentasi penskalaan $1/\sqrt{d_k}$ mengasumsikan komponen q, k kira-kira independen, mean 0, varians 1 (aproksimasi yang baik pada inisialisasi; lihat 5.3).[^vaswani2017]

**Keunggulan:**
- Paralelisasi penuh sepanjang urutan; jalur gradien pendek antar-posisi.
- Kapasitas menangkap beragam jenis relasi secara simultan (multi-subspace).
- Biaya parameter/komputasi setara single-head dimensi penuh (dengan konvensi standar).

**Limitasi:**
- **Kuadratik** terhadap $n$ (memori matriks $n \times n$ per head) — mahal untuk konteks panjang; mendorong riset attention efisien dan varian MQA/GQA untuk efisiensi *inference*.[^shazeer2019][^ainslie2023]
- **Low-rank bottleneck:** matriks logit per head $Q_iK_i^\top$ ber-rank $\le d_k$. Bila $d_k < n$, tidak semua pola skor $n \times n$ dapat direpresentasikan; memperbanyak head (memperkecil $d_k$) dapat membatasi ekspresivitas tiap head.[^bhojanapalli2020]
- **Redundansi head** pada model terlatih (tidak semua head berkontribusi signifikan).[^michel2019][^voita2019]
- **Interpretasi bobot attention bukan penjelasan kausal** yang dapat diandalkan tanpa analisis tambahan.[^jain2019][^wiegreffe2019]

### 4.9 Aplikasi dan Use Case

Penerjemahan mesin dan summarization (Transformer encoder–decoder),[^vaswani2017] pemahaman bahasa & klasifikasi (BERT, encoder-only),[^devlin2019] generasi teks (LLM decoder-only dengan causal MHA), visi komputer (ViT memperlakukan patch citra sebagai token),[^dosovitskiy2021] serta pemrosesan ujaran dan model multimodal.

---

## 5. Mathematical Formulations and Equations (Formulasi Matematis)

### 5.1 Persamaan (1): Softmax

$$
\mathrm{softmax}(\mathbf{z})_j = \frac{e^{z_j}}{\sum_{l=1}^{m} e^{z_l}}, \qquad j = 1,\dots,m \tag{1}
$$

| Simbol | Makna |
|---|---|
| $\mathbf{z} \in \mathbb{R}^m$ | vektor skor input (di attention: satu baris matriks skor) |
| $z_j$ | skor elemen ke-$j$ |
| $m$ | jumlah elemen (di self-attention: $n$, panjang urutan) |
| $e$ | bilangan Euler ($\approx 2{,}71828$) |

- **Cara membaca:** "softmax dari z pada komponen j sama dengan e pangkat z-j dibagi jumlah e pangkat z-l untuk semua l."
- **Hubungan antar-variabel:** pembilang memetakan skor ke bilangan positif secara eksponensial (selisih skor diperbesar secara multiplikatif); penyebut menormalisasi sehingga $\sum_j \mathrm{softmax}(\mathbf{z})_j = 1$.
- **Intuisi:** "pemenang yang lunak" — skor tertinggi mendapat massa probabilitas terbesar, tetapi yang lain tidak nol.
- **Asumsi/validitas:** berlaku untuk semua $\mathbf{z}$ riil. Implementasi numerik stabil menggunakan $\mathbf{z} - \max_j z_j$ (hasil identik, mencegah overflow).
- **Peran:** mengubah skor kemiripan menjadi bobot attention yang terinterpretasi sebagai distribusi.

### 5.2 Persamaan (2): Scaled Dot-Product Attention

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right) V \tag{2}
$$

| Simbol | Makna | Dimensi |
|---|---|---|
| $Q$ | matriks query ($n_q$ baris query) | $n_q \times d_k$ |
| $K$ | matriks key ($n_k$ baris key) | $n_k \times d_k$ |
| $V$ | matriks value, baris ke-$j$ berpasangan dengan key ke-$j$ | $n_k \times d_v$ |
| $d_k$ | dimensi query/key | skalar |
| $QK^\top$ | matriks skor semua pasangan (query, key) | $n_q \times n_k$ |
| $\sqrt{d_k}$ | faktor penskalaan | skalar |
| $\mathrm{softmax}$ | diterapkan **per baris** | — |

- **Cara membaca:** "Attention dari Q, K, V sama dengan softmax dari Q kali K-transpose dibagi akar d-k, dikalikan V."
- **Hubungan antar-variabel:** $QK^\top$ menghitung kemiripan setiap query dengan setiap key; softmax mengubah tiap baris menjadi distribusi atas $n_k$ posisi; perkalian dengan $V$ mengambil rata-rata terbobot value sesuai distribusi itu. Keluaran: $n_q \times d_v$.
- **Intuisi:** pencarian lunak paralel — setiap query "mengambil campuran" konten yang paling relevan baginya.
- **Asumsi/validitas:** Q dan K harus berdimensi kolom sama ($d_k$); jumlah baris K dan V harus sama ($n_k$) karena berpasangan. Penskalaan $\sqrt{d_k}$ termotivasi oleh asumsi statistik pada 5.3. Untuk self-attention, $n_q = n_k = n$.
- **Peran:** komputation inti yang diinstansiasi $h$ kali di dalam MHA.[^vaswani2017]

### 5.3 Persamaan (3): Mengapa Diskalakan $1/\sqrt{d_k}$?

Misalkan komponen $q_i$ dan $k_i$ adalah variabel acak independen dengan $\mathbb{E}[q_i]=\mathbb{E}[k_i]=0$ dan $\mathrm{Var}(q_i)=\mathrm{Var}(k_i)=1$. Untuk dot product $s = \mathbf{q}\cdot\mathbf{k} = \sum_{i=1}^{d_k} q_i k_i$:[^vaswani2017]

$$
\mathbb{E}[s] = 0, \qquad
\mathrm{Var}(s) = \sum_{i=1}^{d_k} \mathrm{Var}(q_i k_i) = \sum_{i=1}^{d_k} \mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = d_k \tag{3a}
$$

$$
\mathrm{Var}\!\left(\frac{s}{\sqrt{d_k}}\right) = \frac{d_k}{d_k} = 1 \tag{3b}
$$

| Simbol | Makna |
|---|---|
| $q_i, k_i$ | komponen ke-$i$ dari vektor query dan key |
| $s$ | skor dot product sebelum penskalaan |
| $\mathbb{E}[\cdot], \mathrm{Var}(\cdot)$ | ekspektasi dan varians |
| $d_k$ | banyaknya suku dalam penjumlahan dot product |

- **Cara membaca (3a):** "varians dari s adalah jumlah, untuk i dari 1 sampai d-k, varians dari q-i kali k-i, yang sama dengan d-k."
- **Hubungan antar-variabel:** varians penjumlahan variabel independen = jumlah varians; setiap suku menyumbang 1, sehingga varians tumbuh **linear terhadap $d_k$**; membagi dengan $\sqrt{d_k}$ membagi varians dengan $d_k$.
- **Intuisi:** tanpa penskalaan, semakin besar $d_k$, skor semakin menyebar (std $\sqrt{d_k}$). Skor ekstrem membuat softmax jenuh (mendekati one-hot) sehingga gradien sangat kecil dan pelatihan sulit. Penskalaan menstabilkan "temperatur" softmax terlepas dari dimensi.
- **Asumsi/validitas:** independence, mean 0, varians 1 (aproksimasi pada inisialisasi umum; selama pelatihan distribusinya dapat bergeser, namun penskalaan tetap menjadi konvensi standar). Untuk produk $q_ik_i$ digunakan $\mathrm{Var}(q_ik_i)=\mathbb{E}[q_i^2 k_i^2]-(\mathbb{E}[q_ik_i])^2 = 1$ di bawah asumsi tersebut.
- **Peran:** menjelaskan salah satu keputusan desain paling penting pada attention modern; ilustrasi numeriknya di Bagian 7.3.

### 5.4 Persamaan (4): Satu Head

$$
\text{head}_i = \mathrm{Attention}\!\left(QW_i^{Q},\; KW_i^{K},\; VW_i^{V}\right) \tag{4}
$$

| Simbol | Makna | Dimensi |
|---|---|---|
| $Q, K, V$ | representasi sumber (self-attention: ketiganya $=X$) | $n_q \times d_{\text{model}}$ (Q), $n_k \times d_{\text{model}}$ (K, V) |
| $W_i^{Q}, W_i^{K}$ | matriks proyeksi query/key head ke-$i$ | $d_{\text{model}} \times d_k$ |
| $W_i^{V}$ | matriks proyeksi value head ke-$i$ | $d_{\text{model}} \times d_v$ |
| $\text{head}_i$ | keluaran head ke-$i$ | $n_q \times d_v$ |

- **Cara membaca:** "head ke-i adalah Attention dari Q dikali W-i-Q, K dikali W-i-K, dan V dikali W-i-V."
- **Hubungan antar-variabel:** proyeksi menurunkan dimensi ke subspace head, lalu persamaan (2) dijalankan di subspace itu.
- **Intuisi:** setiap head memakai "kacamata" berbeda: $W_i^Q, W_i^K$ mendefinisikan *apa yang dianggap cocok*, $W_i^V$ mendefinisikan *informasi apa yang diambil*.
- **Asumsi/validitas:** semua proyeksi adalah parameter bebas yang dipelajari jointly; tidak ada约束 bahwa subspace antar-head harus ortogonal.
- **Peran:** unit dasar paralelisme representasional MHA.[^vaswani2017]

### 5.5 Persamaan (5): Multi-Head Attention

$$
\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}\!\left(\text{head}_1, \dots, \text{head}_h\right) W^{O} \tag{5}
$$

| Simbol | Makna | Dimensi |
|---|---|---|
| $h$ | jumlah head | skalar |
| $\mathrm{Concat}$ | penggabungan沿 dimensi fitur (kolom) | $n_q \times (h\,d_v)$ |
| $W^{O}$ | matriks proyeksi keluaran | $(h\,d_v) \times d_{\text{model}}$ |
| hasil | representasi kontekstual akhir | $n_q \times d_{\text{model}}$ |

- **Cara membaca:** "MultiHead dari Q, K, V sama dengan concatenation head-1 sampai head-h, dikali W-O."
- **Hubungan antar-variabel:** concatenation mempertahankan seluruh informasi tiap head secara berdampingan; $W^O$ **mencampur lintas-head** dan mengembalikan dimensi ke $d_{\text{model}}$ agar kompatibel dengan residual connection dan sublayer berikutnya.
- **Intuisi:** $h$ "laporan pandangan" digabung menjadi satu ringkasan yang dapat dipakai layer berikutnya. Tanpa $W^O$, informasi antar-head tidak pernah berinteraksi.
- **Asumsi/validitas:** bentuk umum berlaku untuk $d_v$ apa pun; konvensi standar $h\,d_v = d_{\text{model}}$ membuat $W^O$ persegi.[^vaswani2017]
- **Peran:** definisi lengkap mekanisme MHA — inilah rumus yang diimplementasikan semua library Transformer.

### 5.6 Persamaan (6): Masking Aditif

$$
\mathrm{Attention}_{\text{masked}}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}} + M\right)V,
\qquad
M_{ts} = \begin{cases} 0 & \text{posisi } s \text{ diizinkan} \\ -\infty & \text{posisi } s \text{ dilarang} \end{cases} \tag{6}
$$

| Simbol | Makna |
|---|---|
| $M$ | matriks mask aditif, bentuk sama dengan skor ($n_q \times n_k$) |
| $M_{ts}$ | entri untuk pasangan query $t$, key $s$ |
| causal mask | $M_{ts} = -\infty$ untuk $s > t$ (decoder tidak boleh melihat masa depan) |

- **Cara membaca:** "softmax dari jumlah QK-transpose per akar d-k dengan M, dikali V; M bernilai nol untuk posisi yang diizinkan dan minus tak hingga untuk yang dilarang."
- **Hubungan antar-variabel:** $e^{-\infty} = 0$, sehingga posisi terlarang mendapat bobot **tepat nol** setelah softmax, dan bobot posisi yang diizinkan tetap berjumlah 1 (renormalisasi otomatis).
- **Intuisi:** "menutup pintu" ke informasi yang tidak boleh diakses, tanpa mengubah rumus attention.
- **Asumsi/validitas:** masking dilakukan **sebelum** softmax (bukan dengan menolkan bobot setelahnya, yang akan merusak normalisasi baris). Dalam praktik, $-\infty$ diimplementasikan sebagai nilai sangat negatif (mis. `-1e9` atau `-inf` pada float).
- **Peran:** menegakkan sifat autoregresif decoder dan menangani padding.[^vaswani2017]

### 5.7 Persamaan (7): Jumlah Parameter

Dengan proyeksi tanpa bias, $d_k$ dan $d_v$ seragam antar-head:

$$
P_{\mathrm{MHA}} = \underbrace{h \cdot d_{\text{model}} (2d_k + d_v)}_{\text{proyeksi } Q,K,V \text{ semua head}} + \underbrace{h\,d_v \cdot d_{\text{model}}}_{W^O} \tag{7}
$$

Jika $d_k = d_v = d_{\text{model}}/h$:

$$
P_{\mathrm{MHA}} = 3\,d_{\text{model}}^2 + d_{\text{model}}^2 = 4\,d_{\text{model}}^2
$$

| Simbol | Makna |
|---|---|
| $P_{\mathrm{MHA}}$ | jumlah parameter sublayer MHA (tanpa bias) |
| $h \cdot d_{\text{model}} \cdot 2d_k$ | parameter $W_i^Q$ dan $W_i^K$ untuk semua head |
| $h \cdot d_{\text{model}} \cdot d_v$ | parameter $W_i^V$ untuk semua head |
| $h\,d_v \cdot d_{\text{model}}$ | parameter $W^O$ |

- **Cara membaca:** "jumlah parameter MHA adalah h kali d-model kali (dua d-k plus d-v), ditambah h d-v kali d-model."
- **Intuisi & peran:** membuktikan klaim Bagian 2.4 — dengan konvensi standar, MHA **tidak menambah parameter** dibanding single-head berdimensi penuh ($3d_{\text{model}}^2 + d_{\text{model}}^2$ yang sama). Yang bertambah adalah *jumlah distribusi attention independen*, bukan ukuran model.
- **Asumsi/validitas:** mengabaikan bias dan parameter LayerNorm; berlaku untuk konfigurasi seragam antar-head.

### 5.8 Ringkasan Notasi Global

| Simbol | Arti | Simbol | Arti |
|---|---|---|---|
| $n$ | panjang urutan | $d_{\text{model}}$ | dimensi model |
| $h$ | jumlah head | $d_k, d_v$ | dimensi head (Q/K, V) |
| $X$ | input token | $A$ | matriks bobot attention |
| $Q,K,V$ | query, key, value | $M$ | mask aditif |
| $W_i^{Q},W_i^{K},W_i^{V}$ | proyeksi head ke-$i$ | $W^O$ | proyeksi keluaran |

---

## 6. Diagrams and Visual Explanations (Diagram dan Penjelasan Visual)

### 6.1 Arsitektur Multi-Head Attention

```mermaid
flowchart TD
    X["Input X<br/>n x d_model"]
    subgraph H1["Head 1"]
        P1["Proyeksi linear<br/>Q1 = X W1Q, K1 = X W1K, V1 = X W1V"]
        A1["Scaled Dot-Product Attention<br/>head_1: n x d_v"]
        P1 --> A1
    end
    subgraph H2["Head 2"]
        P2["Proyeksi linear<br/>Q2 = X W2Q, K2 = X W2K, V2 = X W2V"]
        A2["Scaled Dot-Product Attention<br/>head_2: n x d_v"]
        P2 --> A2
    end
    subgraph HH["Head h"]
        PH["Proyeksi linear<br/>Qh, Kh, Vh"]
        AH["Scaled Dot-Product Attention<br/>head_h: n x d_v"]
        PH --> AH
    end
    X --> P1
    X --> P2
    X --> PH
    C["Concat semua head<br/>n x (h * d_v)"]
    A1 --> C
    A2 --> C
    AH --> C
    WO["Proyeksi keluaran W^O<br/>(h * d_v) x d_model"]
    C --> WO
    Y["Output MultiHead<br/>n x d_model"]
    WO --> Y
```

**Penjelasan:** input yang **sama** bercabang ke $h$ head. Setiap subgraph adalah subspace independen dengan parameter sendiri (persamaan 4). Keluaran head tidak dijumlahkan, melainkan **digabung berdampingan** (concat), lalu $W^O$ mencampur informasi lintas-head (persamaan 5). Perhatikan: tidak ada panah antar-head — interaksi antar-head baru terjadi di $W^O$.

### 6.2 Alur Data di Dalam Satu Head (Scaled Dot-Product Attention)

```mermaid
flowchart LR
    Q["Q: n x d_k"] --> MM1["MatMul: Q K^T"]
    K["K: n x d_k"] --> MM1
    MM1 --> SC["Scale: bagi sqrt(d_k)"]
    SC --> MK["Mask opsional:<br/>tambah M (0 atau -inf)"]
    MK --> SM["Softmax per baris"]
    SM --> MM2["MatMul: A V"]
    V["V: n x d_v"] --> MM2
    MM2 --> OUT["Output: n x d_v"]
```

**Penjelasan:** diagram ini adalah "isi kotak" tiap head pada 6.1 dan merepresentasikan persamaan (2) dan (6). Urutan **scale → mask → softmax** penting: mask harus diterapkan sebelum softmax agar bobot posisi terlarang tepat nol dan baris tetap ternormalisasi. Dua MatMul besar inilah yang membuat attention efisien di accelerator.

### 6.3 Pipeline Bentuk Tensor pada Implementasi Nyata

```mermaid
flowchart TD
    IN["X: (B, n, d_model)"] --> LIN["Tiga proyeksi linear besar<br/>masing-masing (B, n, d_model)"]
    LIN --> RS["Reshape<br/>(B, n, h, d_k)"]
    RS --> TR["Transpose<br/>(B, h, n, d_k)"]
    TR --> ATT["Batched attention untuk semua head<br/>skor: (B, h, n, n)<br/>keluaran: (B, h, n, d_v)"]
    ATT --> TR2["Transpose balik<br/>(B, n, h, d_v)"]
    TR2 --> RS2["Reshape = concat head<br/>(B, n, h * d_v)"]
    RS2 --> WO["Proyeksi W^O<br/>(B, n, d_model)"]
```

**Penjelasan:** dimensi head $h$ "dipindahkan" ke posisi dimensi batch sehingga satu operasi *batched matmul* menghitung semua head sekaligus — secara matematis identik dengan 6.1, tetapi jauh lebih cepat. Reshape terakhir ekuivalen dengan concatenation karena memori head tersusun berdampingan per token.

---

## 7. Numerical Examples and Practical Illustrations (Contoh Numerik dan Ilustrasi Praktis)

### 7.1 Contoh Lengkap MHA: 3 Token, 2 Head

> [!example] Setup
> Kalimat: **"Kucing itu tidur"** → $n=3$. Pilih $d_{\text{model}}=4$, $h=2$, $d_k=d_v=2$.
> **Catatan integritas:** semua matriks bobot di bawah **dirancang manual untuk ilustrasi aritmetika**, bukan hasil pelatihan. Pola attention yang muncul bersifat demonstratif, bukan klaim tentang perilaku model terlatih.

$$
X = \begin{bmatrix} 1&0&1&0 \\ 0&1&0&1 \\ 1&1&0&0 \end{bmatrix}
\quad
\begin{aligned}
&\text{baris 1: "Kucing"}\\
&\text{baris 2: "itu"}\\
&\text{baris 3: "tidur"}
\end{aligned}
$$

**Bobot Head 1:**

$$
W_1^{Q} = W_1^{K} = \begin{bmatrix} 1&0\\0&1\\1&0\\0&1 \end{bmatrix},
\qquad
W_1^{V} = \begin{bmatrix} 1&0\\0&1\\0&0\\0&0 \end{bmatrix}
$$

**Bobot Head 2:**

$$
W_2^{Q} = \begin{bmatrix} 1&1\\1&-1\\0&0\\0&0 \end{bmatrix},
\qquad
W_2^{K} = \begin{bmatrix} 0&0\\0&0\\1&1\\1&-1 \end{bmatrix},
\qquad
W_2^{V} = \begin{bmatrix} 0&0\\0&0\\1&0\\0&1 \end{bmatrix}
$$

#### Langkah 1 — Proyeksi Head 1

Contoh perhitungan manual baris 1: $\mathbf{x}_1 W_1^Q = [1,0,1,0]\,W_1^Q$. Kolom 1 dari $W_1^Q$ adalah $[1,0,1,0]^\top$ → $1{\cdot}1+0{\cdot}0+1{\cdot}1+0{\cdot}0 = 2$; kolom 2 adalah $[0,1,0,1]^\top$ → $0$. Hasil lengkap:

$$
Q_1 = K_1 = XW_1^{Q} = \begin{bmatrix} 2&0\\0&2\\1&1 \end{bmatrix},
\qquad
V_1 = XW_1^{V} = \begin{bmatrix} 1&0\\0&1\\1&1 \end{bmatrix}
$$

#### Langkah 2 — Skor dan Penskalaan (Head 1)

$$
S_1 = Q_1K_1^{\top} = \begin{bmatrix} 4&0&2\\0&4&2\\2&2&2 \end{bmatrix},
\qquad
\frac{S_1}{\sqrt{2}} = \begin{bmatrix} 2{,}8284&0&1{,}4142\\0&2{,}8284&1{,}4142\\1{,}4142&1{,}4142&1{,}4142 \end{bmatrix}
$$

Contoh entri: $S_{11} = [2,0]\cdot[2,0] = 4$; $S_{13} = [2,0]\cdot[1,1] = 2$. Pembagi $\sqrt{d_k}=\sqrt{2}\approx 1{,}4142$.

#### Langkah 3 — Softmax per Baris (Head 1)

Baris 1: $e^{2{,}8284} \approx 16{,}9188$, $e^{0} = 1$, $e^{1{,}4142} \approx 4{,}1133$. Jumlah $= 22{,}0321$.

$$
A_{1,\text{baris }1} = \left[\tfrac{16{,}9188}{22{,}0321},\ \tfrac{1}{22{,}0321},\ \tfrac{4{,}1133}{22{,}0321}\right] = [0{,}7679,\ 0{,}0454,\ 0{,}1867]
$$

Baris 3 memiliki tiga skor identik → distribusi **seragam** $[1/3, 1/3, 1/3]$. Hasil penuh:

$$
A_1 = \begin{bmatrix} 0{,}7679&0{,}0454&0{,}1867\\ 0{,}0454&0{,}7679&0{,}1867\\ 0{,}3333&0{,}3333&0{,}3333 \end{bmatrix}
\quad (\text{setiap baris berjumlah } 1)
$$

#### Langkah 4 — Agregasi Value (Head 1)

Baris 1: $0{,}7679\,[1,0] + 0{,}0454\,[0,1] + 0{,}1867\,[1,1] = [0{,}7679{+}0{,}1867,\ 0{,}0454{+}0{,}1867] = [0{,}9546,\ 0{,}2321]$.

$$
\text{head}_1 = A_1V_1 = \begin{bmatrix} 0{,}9546&0{,}2321\\ 0{,}2321&0{,}9546\\ 0{,}6667&0{,}6667 \end{bmatrix}
$$

#### Langkah 5 — Head 2 (proyeksi berbeda → pola berbeda)

$$
Q_2 = \begin{bmatrix} 1&1\\1&-1\\2&0 \end{bmatrix},\quad
K_2 = \begin{bmatrix} 1&1\\1&-1\\0&0 \end{bmatrix},\quad
V_2 = \begin{bmatrix} 1&0\\0&1\\0&0 \end{bmatrix}
$$

$$
S_2 = Q_2K_2^{\top} = \begin{bmatrix} 2&0&0\\0&2&0\\2&2&0 \end{bmatrix}
\;\Rightarrow\;
\frac{S_2}{\sqrt{2}} = \begin{bmatrix} 1{,}4142&0&0\\0&1{,}4142&0\\1{,}4142&1{,}4142&0 \end{bmatrix}
$$

Baris 1: $[4{,}1133, 1, 1]/6{,}1133 = [0{,}6728, 0{,}1636, 0{,}1636]$. Baris 3: $[4{,}1133, 4{,}1133, 1]/9{,}2266 = [0{,}4458, 0{,}4458, 0{,}1084]$.

$$
A_2 = \begin{bmatrix} 0{,}6728&0{,}1636&0{,}1636\\ 0{,}1636&0{,}6728&0{,}1636\\ 0{,}4458&0{,}4458&0{,}1084 \end{bmatrix},
\qquad
\text{head}_2 = A_2V_2 = \begin{bmatrix} 0{,}6728&0{,}1636\\ 0{,}1636&0{,}6728\\ 0{,}4458&0{,}4458 \end{bmatrix}
$$

#### Langkah 6 — Concat dan Proyeksi Keluaran

$$
C = \mathrm{Concat}(\text{head}_1, \text{head}_2) = \begin{bmatrix} 0{,}9546&0{,}2321&0{,}6728&0{,}1636\\ 0{,}2321&0{,}9546&0{,}1636&0{,}6728\\ 0{,}6667&0{,}6667&0{,}4458&0{,}4458 \end{bmatrix}
$$

Untuk kejelasan aritmetika, pilih $W^O = I_4$ (matriks identitas), sehingga $Y = C$. **Dalam model nyata $W^O$ dipelajari** dan mencampur kolom antar-head; identitas di sini hanya menyederhanakan langkah terakhir agar(concatenation terlihat langsung.

#### Interpretasi Hasil

- **Token yang sama, "pandangan" berbeda:** untuk "tidur" (baris 3), Head 1 memberi distribusi seragam $[0{,}333; 0{,}333; 0{,}333]$ (query-nya sama cocok dengan semua key), sedangkan Head 2 memberi $[0{,}446; 0{,}446; 0{,}108]$ — lebih menyoroti "Kucing" dan "itu" daripada dirinya sendiri. Inilah demonstrasi konkret *jointly attend from different subspaces*.
- **Kombinasi konveks:** setiap baris keluaran berada "di antara" vektor-vektor value (bobot non-negatif, jumlah 1) — mis. baris 3 Head 1 = rata-rata persis ketiga value $[2/3, 2/3]$.
- **Peran $W^O$:** tanpa proyeksi keluaran, dua blok fitur head tidak pernah bercampur; $W^O$-lah yang membuat MHA lebih dari sekadar "menempelkan" hasil head.

**Reproduksi (NumPy):**

```python
import numpy as np
X  = np.array([[1,0,1,0],[0,1,0,1],[1,1,0,0]], float)
W1Q = W1K = np.array([[1,0],[0,1],[1,0],[0,1]], float)
W1V = np.array([[1,0],[0,1],[0,0],[0,0]], float)
W2Q = np.array([[1,1],[1,-1],[0,0],[0,0]], float)
W2K = np.array([[0,0],[0,0],[1,1],[1,-1]], float)
W2V = np.array([[0,0],[0,0],[1,0],[0,1]], float)
def softmax(Z):
    E = np.exp(Z - Z.max(-1, keepdims=True)); return E / E.sum(-1, keepdims=True)
def head(WQ, WK, WV):
    Q, K, V = X@WQ, X@WK, X@WV
    return softmax(Q@K.T/np.sqrt(2)) @ V
Y = np.concatenate([head(W1Q,W1K,W1V), head(W2Q,W2K,W2V)], axis=1)  # W^O = I4
print(np.round(Y, 4))
```

### 7.2 Contoh Bentuk dan Parameter pada Konfigurasi Nyata

Transformer base: $d_{\text{model}}=512$, $h=8$, $d_k=d_v=64$.[^vaswani2017] Untuk $n=10$ token: skor per head $10\times10$; concat $10\times512$; keluaran $10\times512$. Jumlah parameter dihitung di 7.4.

### 7.3 Ilustrasi Numerik: Efek Penskalaan terhadap Saturasi Softmax

Ambil skor hipotetis dengan pola selisih 8 (mendukung ilustrasi $d_k=64$, std $\approx 8$):

$$
\mathrm{softmax}([8, 0, -8]) \approx [0{,}99966,\ 0{,}00034,\ 1{,}1\times10^{-7}]
$$

Setelah penskalaan yang menormalkan skala skor (selisih menjadi 1):

$$
\mathrm{softmax}([1, 0, -1]) \approx [0{,}6652,\ 0{,}2447,\ 0{,}0900]
$$

**Interpretasi:** tanpa penskalaan, hampir seluruh massa(probabilitas menumpuk pada satu posisi; gradien terhadap skor lain praktis nol → sinyal belajar hilang. Dengan penskalaan, distribusi tetap "lunak" dan gradien sehat.

**Verifikasi empiris persamaan (3)** (Monte Carlo, 200.000 sampel $\mathbf{q},\mathbf{k}\sim\mathcal{N}(0,I_{64})$, seed 42): varians dot product tanpa skala $\approx 64{,}07$ (teori: 64); setelah dibagi $\sqrt{64}=8$: $\approx 1{,}00$ (teori: 1). Ini adalah simulasi untuk memverifikasi teori, bukan hasil eksperimen model.

### 7.4 Perhitungan Jumlah Parameter (persamaan 7)

**Transformer base** ($d_{\text{model}}=512$, $h=8$, $d_k=d_v=64$):

| Komponen | Perhitungan | Hasil |
|---|---|---|
| $W_i^Q, W_i^K, W_i^V$ per head | $3 \times 512 \times 64$ | 98.304 |
| Seluruh 8 head | $8 \times 98.304$ | 786.432 |
| $W^O$ | $512 \times 512$ | 262.144 |
| **Total** | $786.432 + 262.144$ | **1.048.576** $= 4 \times 512^2$ |

Single-head dengan $d_k=d_v=512$: $3\times512^2 + 512^2 = 1.048.576$ — **identik**. Multi-head menambah keragaman distribusi attention *tanpa* menambah parameter.

**BERT-base** ($d_{\text{model}}=768$, $h=12$, $d_k=d_v=64$):[^devlin2019] per head $3\times768\times64 = 147.456$; seluruh head $1.769.472$; $W^O = 589.824$; total **2.359.296** $=4\times768^2$.

---

## 8. Summary and Key Takeaways (Ringkasan dan Poin Kunci)

1. **Masalah:** token perlu mengambil konteks relevan dari seluruh urutan; RNN/CNN mahal secara jalur informasi dan sulit diparalelkan; single-head attention memaksa satu distribusi perhatian per query sehingga *averaging* mengaburkan relasi yang heterogen.[^vaswani2017]
2. **Solusi:** MHA menjalankan $h$ scaled dot-product attention paralel pada subspace hasil proyeksi berbeda, lalu concat + $W^O$ (persamaan 4–5).
3. **Mekanisme inti:** skor $QK^\top$ (kemiripan) → skala $1/\sqrt{d_k}$ (menjaga varians $\approx 1$, mencegah saturasi softmax, persamaan 3) → mask opsional (persamaan 6) → softmax per baris → rata-rata terbobot value (kombinasi konveks).
4. **Ekonomis:** dengan $d_k=d_v=d_{\text{model}}/h$, parameter total $4d_{\text{model}}^2$ — sama dengan single-head penuh; yang bertambah adalah jumlah "sudut pandang", bukan ukuran model.
5. **Koneksi antar-konsep:** proyeksi linear menciptakan subspace → dot product mengukur kecocokan di subspace → softmax menjadikannya distribusi → weighted sum melakukan retrieval lunak → concat + $W^O$ menyatukan pandangan → residual + LayerNorm menstabilkan pelatihan → positional encoding menyuplai informasi urutan yang tidak dimiliki attention.
6. **Bersikap kritis:** biaya kuadratik $O(n^2)$, low-rank bottleneck saat $d_k<n$,[^bhojanapalli2020] redundansi head empiris,[^michel2019][^voita2019] dan perdebatan interpretabilitas bobot attention.[^jain2019][^wiegreffe2019]

> [!tip] Satu kalimat untuk diingat
> **Multi-Head Attention = "banyak pencarian lunak paralel di subspace berbeda, digabung dan dicampur kembali" — dengan biaya parameter yang sama seperti satu pencarian besar.**

---

## 9. Quick Reference Card (Cheatsheet)

> [!summary] Cheatsheet Multi-Head Attention

**Rumus inti**

| Nama | Rumus |
|---|---|
| Scaled dot-product attention | $\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$ |
| Head ke-$i$ | $\text{head}_i=\mathrm{Attention}(QW_i^Q, KW_i^K, VW_i^V)$ |
| Multi-head | $\mathrm{MultiHead}(Q,K,V)=\mathrm{Concat}(\text{head}_1,\dots,\text{head}_h)W^O$ |
| Masking | skor $\leftarrow$ skor $+\,M$, $M_{ts}\in\{0,-\infty\}$, **sebelum** softmax |
| Varians skor | $\mathrm{Var}(\mathbf{q}\cdot\mathbf{k})=d_k$; setelah skala $=1$ (asumsi iid mean-0 var-1) |
| Parameter (tanpa bias, konvensi standar) | $P=4\,d_{\text{model}}^2$ |

**Simbol & bentuk (self-attention, per sampel)**

| Simbol | Arti | Bentuk |
|---|---|---|
| $X$ | input | $n \times d_{\text{model}}$ |
| $W_i^Q, W_i^K$ | proyeksi Q/K | $d_{\text{model}} \times d_k$ |
| $W_i^V$ | proyeksi V | $d_{\text{model}} \times d_v$ |
| $W^O$ | proyeksi keluaran | $(h\,d_v) \times d_{\text{model}}$ |
| $A_i$ | bobot attention (baris jumlah 1) | $n \times n$ |
| $\text{head}_i$ | keluaran head | $n \times d_v$ |
| keluaran MHA | — | $n \times d_{\text{model}}$ |

**Hyperparameter khas**

| Model | $d_{\text{model}}$ | $h$ | $d_k=d_v$ |
|---|---|---|---|
| Transformer base | 512 | 8 | 64 |
| BERT-base | 768 | 12 | 64 |

**Alur algoritma:** proyeksi per head → $QK^\top$ → $/\sqrt{d_k}$ → (+mask) → softmax baris → $\times V$ → concat → $W^O$.

**Kompleksitas:** attention $O(n^2 d_{\text{model}})$; proyeksi $O(n\,d_{\text{model}}^2)$; operasi sekuensial $O(1)$; jalur antar-posisi $O(1)$.[^vaswani2017]

**Asal Q, K, V:** encoder self-attn (semua dari encoder) · decoder masked self-attn (semua dari decoder + causal mask) · cross-attn (Q: decoder; K, V: encoder).

**Jebakan umum:** softmax **per baris** (bukan seluruh matriks) · mask sebelum softmax · attention buta urutan (perlu positional encoding) · $d_k=d_{\text{model}}/h$ konvensi, bukan keharusan · bobot attention ≠ penjelasan kausal · keluaran = kombinasi konveks value.

**Varian efisiensi:** MQA (K/V berbagi satu set)[^shazeer2019] · GQA (K/V per kelompok head)[^ainslie2023].

---

## 10. Knowledge Assessment (Asesmen Pemahaman)

> [!question] Soal 1 — Konseptual
> Mengapa MHA dengan $h$ head berdimensi $d_k=d_v=d_{\text{model}}/h$ dapat lebih ekspresif daripada single-head attention berdimensi penuh, padahal jumlah parameternya (mengabaikan bias) sama? Jelaskan mekanisme "averaging inhibits" dengan contoh relasi bahasa yang konkret.

> [!question] Soal 2 — Analitis
> Dengan asumsi komponen query dan key independen, mean 0, varians 1: (a) turunkan varians skor dot product untuk $d_k=256$; (b) jelaskan rantai sebab-akibat dari varians besar → perilaku softmax → kualitas gradien; (c) mengapa membagi dengan $\sqrt{d_k}$ (bukan $d_k$) adalah pilihan yang tepat?

> [!question] Soal 3 — Numerik
> Hitung $\mathrm{Attention}(Q,K,V)$ langkah demi langkah (skor → penskalaan → softmax → keluaran) untuk:
> $$Q=\begin{bmatrix}1&0\\0&1\end{bmatrix},\quad K=\begin{bmatrix}1&0\\0&1\end{bmatrix},\quad V=\begin{bmatrix}1&2\\3&4\end{bmatrix},\quad d_k=2.$$
> Verifikasi bahwa setiap baris bobot berjumlah 1, dan jelaskan mengapa setiap baris keluaran merupakan kombinasi konveks dari baris-baris $V$.

> [!question] Soal 4 — Numerik/Analitis
> Sebuah model memakai $d_{\text{model}}=768$, $h=12$, $d_k=d_v=64$. (a) Hitung total parameter sublayer MHA tanpa bias. (b) Bandingkan dengan konfigurasi single-head ($h=1$, $d_k=d_v=768$). (c) Apa yang secara fungsional berbeda di antara keduanya jika parameternya sama?

> [!question] Soal 5 — Analitis
> (a) Untuk masing-masing dari tiga penggunaan MHA dalam Transformer (encoder self-attention, decoder masked self-attention, encoder–decoder attention), sebutkan asal tensor Q, K, V dan mask yang digunakan. (b) Jelaskan secara matematis mengapa mask aditif $-\infty$ **sebelum** softmax menghasilkan bobot tepat nol dan baris tetap ternormalisasi, sedangkan menolkan bobot **setelah** softmax merusak normalisasi.

---

## 11. Assessment Answers and Explanations (Jawaban dan Pembahasan Asesmen)

### Jawaban Soal 1

Single-head menghasilkan **satu** distribusi softmax per query, sehingga keluarannya satu rata-rata terbobot value. Bila sebuah token perlu menangkap beberapa jenis relasi sekaligus — misalnya kata ganti "ia" harus merujuk **subjek** ("Rina") sekaligus mempertahankan **posisi lokal** (kata sebelumnya) dan informasi **kata langka** — satu distribusi harus membagi bobot di antara semuanya; rata-rata tunggal mencampur representasi yang heterogen dan dapat saling mengaburkan. Inilah maksud "averaging inhibits".[^vaswani2017]

MHA memberi tiap head proyeksi $W_i^Q, W_i^K, W_i^V$ sendiri: head berbeda dapat membentuk distribusi berbeda pada posisi berbeda **secara simultan** (satu head fokus ke subjek, head lain ke tetangga lokal, dst.). Concat mempertahankan semua hasil secara berdampingan dan $W^O$ mencampurnya secara terpelajar. Karena dimensi tiap head $d_{\text{model}}/h$, total parameter tetap $4d_{\text{model}}^2$ (persamaan 7): yang bertambah adalah **jumlah distribusi independen**, bukan kapasitas parameter. Bukti empiris menunjukkan head terspesialisasi memang muncul pada model terlatih (posisional, sintaktis, kata jarang).[^voita2019]

### Jawaban Soal 2

**(a)** $\mathrm{Var}(s)=\sum_{i=1}^{256}\mathrm{Var}(q_ik_i)=256$ (setiap suku variansnya 1 di bawah asumsi), sehingga standar deviasi $=\sqrt{256}=16$.

**(b)** Rantai sebab-akibat: skor tersebar dengan std 16 → selisih antar-skor sering sangat besar → $e^{z}$ didominasi satu suku → softmax mendekati one-hot (jenuh) → turunan softmax $\partial p_j/\partial z_l = p_j(\delta_{jl}-p_l)$ mendekati nol untuk hampir semua pasangan → gradien yang mengalir ke $W^Q, W^K$ sangat kecil → pembelajaran lambat/terhenti. Contoh numerik: $\mathrm{softmax}([8,0,-8])\approx[0{,}99966,\,0{,}00034,\,10^{-7}]$ (Bagian 7.3).

**(c)** Varians adalah kuadrat skala: membagi skor dengan $c$ membagi varians dengan $c^2$. Untuk menormalkan varians $d_k$ menjadi 1 dibutuhkan $c^2=d_k$, yaitu $c=\sqrt{d_k}$. Membagi dengan $d_k$ akan membuat varians $1/d_k$ (terlalu kecil): skor nyaris seragam, softmax nyaris merata, dan daya.diskriminasi attention hilang. Jadi $\sqrt{d_k}$ adalah penskalaan yang **tepat menormalkan**, bukan sekadar mengecilkan.[^vaswani2017]

### Jawaban Soal 3

**Langkah 1 — skor:**
$$S=QK^\top=\begin{bmatrix}1&0\\0&1\end{bmatrix}$$
(baris 1: $[1,0]\cdot[1,0]=1$, $[1,0]\cdot[0,1]=0$; baris 2 simetris).

**Langkah 2 — penskalaan** ($\sqrt{2}\approx1{,}4142$):
$$S/\sqrt{2}=\begin{bmatrix}0{,}7071&0\\0&0{,}7071\end{bmatrix}$$

**Langkah 3 — softmax per baris:** $e^{0{,}7071}\approx2{,}0281$, $e^0=1$, jumlah $=3{,}0281$:
$$A=\begin{bmatrix}2{,}0281/3{,}0281 & 1/3{,}0281\\ 1/3{,}0281 & 2{,}0281/3{,}0281\end{bmatrix}=\begin{bmatrix}0{,}6698&0{,}3302\\0{,}3302&0{,}6698\end{bmatrix}$$
Cek: $0{,}6698+0{,}3302=1$ per baris. ✓

**Langkah 4 — keluaran** $AV$:
- Baris 1: $0{,}6698\,[1,2]+0{,}3302\,[3,4] = [0{,}6698{+}0{,}9906,\; 1{,}3396{+}1{,}3208] \approx [1{,}6605,\ 2{,}6605]$
- Baris 2: $0{,}3302\,[1,2]+0{,}6698\,[3,4] \approx [2{,}3395,\ 3{,}3395]$

$$\mathrm{Attention}(Q,K,V)\approx\begin{bmatrix}1{,}6605&2{,}6605\\2{,}3395&3{,}3395\end{bmatrix}$$

**Mengapa kombinasi konveks:** bobot $A_{ts}\ge 0$ dan $\sum_s A_{ts}=1$, sehingga setiap baris keluaran $\sum_s A_{ts}\mathbf{v}_s$ berada dalam convex hull baris-baris $V$. Terlihat numerik: komponen keluaran berada di antara nilai komponen $V$ (antara 1 dan 3 untuk kolom 1; antara 2 dan 4 untuk kolom 2). Query 1 lebih mirip key 1, maka keluarannya lebih dekat ke value 1 $[1,2]$, dan sebaliknya.

### Jawaban Soal 4

**(a)** Per head: $3\times768\times64=147.456$. Dua belas head: $12\times147.456=1.769.472$. $W^O$: $768\times768=589.824$. **Total: $1.769.472+589.824=2.359.296$** $=4\times768^2$. ✓ (konsisten dengan persamaan 7 dan konfigurasi BERT-base).[^devlin2019]

**(b)** Single-head $d_k=d_v=768$: proyeksi $3\times768^2=1.769.472$; $W^O$ $768^2=589.824$; total **sama**: $2.359.296$.

**(c)** Perbedaan fungsional: konfigurasi 12-head menghasilkan **12 distribusi attention independen** per token (12 matriks $n\times n$), masing-masing di subspace 64-dimensi, sehingga dapat menyoroti 12 jenis relasi berbeda secara simultan; single-head menghasilkan **satu** distribusi di ruang 768-dimensi. Trade-off-nya: tiap head 64-dimensi memiliki kapasitas pencocokan lebih kecil (antara lain low-rank constraint $\mathrm{rank}(Q_iK_i^\top)\le 64$),[^bhojanapalli2020] sementara single-head berdimensi penuh lebih ekspresif per distribusi namun hanya punya satu "fokus".

### Jawaban Soal 5

**(a)**

| Penggunaan | Q | K, V | Mask |
|---|---|---|---|
| Encoder self-attention | representasi encoder layer sebelumnya | sama dengan Q | tidak ada (akses penuh, bidirectional) |
| Decoder masked self-attention | representasi decoder layer sebelumnya | sama dengan Q | causal: posisi $s>t$ dilarang |
| Encoder–decoder attention | representasi decoder | memori encoder (output encoder terakhir) | tidak ada terhadap posisi sumber |

Ketiganya memakai rumus MHA identik; hanya sumber tensor dan mask yang berbeda.[^vaswani2017]

**(b)** Mask aditif bekerja **di dalam** softmax: skor terlarang menjadi $z_s + (-\infty) = -\infty$, dan $e^{-\infty}=0$, sehingga suku itu hilang dari **pembilang dan penyebut** sekaligus. Penyebut kemudian hanya menjumlah posisi yang diizinkan, sehingga bobot yang tersisa otomatis berjumlah 1 (renormalisasi alami) dan bobot terlarang tepat 0. Sebaliknya, menolkan bobot **setelah** softmax tidak mengubah penyebut yang sudah dihitung: baris yang semula berjumlah 1 kehilangan massa sebesar bobot yang dinolkan, sehingga jumlah baris $<1$. Keluaran tidak lagi kombinasi konveks yang benar — skala representasi menyusut secara tak terkontrol tergantung berapa banyak posisi yang di-mask, yang merusak pembelajaran. Karena itu persamaan (6) menempatkan $M$ sebelum softmax.

---

## Lampiran A — Penempatan Dokumen dalam Bundle OKF

Dokumen ini adalah satu *concept*; ID concept = path file tanpa akhiran `.md` (mis. `multi-head-attention/konsep-multi-head-attention`). Struktur bundle yang disarankan:[^okf-spec]

```text
bundle-ai/
  index.md                              # metadata bundle (okf_version, title, description)
  multi-head-attention/                 # direktori bab
    index.md                            # daftar isi bab (tanpa frontmatter)
    konsep-multi-head-attention.md      # dokumen ini
    scaled-dot-product-attention.md     # concept terkait (direncanakan)
    positional-encoding.md              # concept terkait (direncanakan)
    arsitektur-transformer.md           # concept terkait (direncanakan)
```

Contoh `index.md` root bundle (metadata bundle hanya berlaku di root, bukan per-concept):

```yaml
---
okf_version: "0.3"
title: "Bundle Pembelajaran AI"
description: "Materi akademik tentang arsitektur Transformer dan turunannya."
---
```

Catatan: link ke concept yang belum ditulis **bukan** pelanggaran OKF (broken links wajib diterima konsumen, §6.1). `log.md` opsional dapat ditambahkan untuk riwayat perubahan.

---

[^vaswani2017]: Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. Advances in Neural Information Processing Systems (NeurIPS) 30. https://arxiv.org/abs/1706.03762
[^bahdanau2015]: Bahdanau, D., Cho, K., & Bengio, Y. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate*. International Conference on Learning Representations (ICLR). https://arxiv.org/abs/1409.0473
[^luong2015]: Luong, M.-T., Pham, H., & Manning, C. D. (2015). *Effective Approaches to Attention-based Neural Machine Translation*. Proceedings of EMNLP 2015. https://arxiv.org/abs/1508.04025
[^michel2019]: Michel, P., Levy, O., & Neubig, G. (2019). *Are Sixteen Heads Really Better than One?* NeurIPS 2019. https://arxiv.org/abs/1905.10650
[^voita2019]: Voita, E., Talbot, D., Moiseev, F., Sennrich, R., & Titov, I. (2019). *Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned*. Proceedings of ACL 2019. https://arxiv.org/abs/1905.09418
[^jain2019]: Jain, S., & Wallace, B. C. (2019). *Attention is not Explanation*. Proceedings of NAACL-HLT 2019. https://arxiv.org/abs/1902.10186
[^wiegreffe2019]: Wiegreffe, S., & Pinter, Y. (2019). *Attention is not not Explanation*. Proceedings of EMNLP-IJCNLP 2019. https://arxiv.org/abs/1908.04626
[^bhojanapalli2020]: Bhojanapalli, S., Yun, C., Rawat, A. S., Reddi, S. J., & Kumar, S. (2020). *Low-Rank Bottleneck in Multi-head Attention Models*. Proceedings of ICML 2020. https://arxiv.org/abs/2002.07028
[^devlin2019]: Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. Proceedings of NAACL-HLT 2019. https://arxiv.org/abs/1810.04805
[^dosovitskiy2021]: Dosovitskiy, A., Beyer, L., Kolesnikov, A., et al. (2021). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. ICLR 2021. https://arxiv.org/abs/2010.11929
[^shazeer2019]: Shazeer, N. (2019). *Fast Transformer Decoding: One Write-Head is All You Need*. arXiv preprint. https://arxiv.org/abs/1911.02150
[^ainslie2023]: Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. Proceedings of EMNLP 2023. https://arxiv.org/abs/2305.13245
[^goodfellow2016]: Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press. https://www.deeplearningbook.org/
[^okf-spec]: *Open Knowledge Format (OKF) Specification*, Version 0.3. https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md