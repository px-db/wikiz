---
id: okf:concept:transformer-llm:transformer-architecture:complete-transformer-architecture:softmax-output-distribution
title: "Softmax Output Distribution"
description: Modul pembelajaran mandiri tentang fungsi softmax dan distribusi probabilitas keluarannya pada arsitektur Transformer lengkap, dari fundamental hingga gradien, stabilitas numerik, dan strategi decoding.
type: Learning Module
status: draft
confidence: 0.5
tags: [ai, deep-learning, transformer, softmax, machine-learning, nlp, probability]
status: draft
generated: { by: sme-agent/claude, at: "2026-12-20T00:00:00Z" }
x-sme-language: id
x-sme-context: "Complete Transformer Architecture"
x-sme-level: "menengah hingga lanjut"
sources:
  - id: okf-spec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: "Open Knowledge Format (OKF) v0.3 Specification"
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Attention Is All You Need (Vaswani et al., 2017)"
  - id: bridle1990
    resource: https://doi.org/10.1007/978-3-642-76153-9_28
    title: "Probabilistic Interpretation of Feedforward Classification Network Outputs, with Relationships to Statistical Pattern Recognition (Bridle, 1990)"
  - id: goodfellow2016
    resource: https://www.deeplearningbook.org/
    title: "Deep Learning (Goodfellow, Bengio, Courville; MIT Press, 2016)"
  - id: bishop2006
    resource: https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/
    title: "Pattern Recognition and Machine Learning (Bishop, 2006)"
  - id: luce1959
    resource: "Buku cetak (tanpa URL stabil): Luce, R. D. (1959). Individual Choice Behavior: A Theoretical Analysis. New York: Wiley."
    title: "Individual Choice Behavior: A Theoretical Analysis (Luce, 1959)"
  - id: yang2018
    resource: https://arxiv.org/abs/1711.03953
    title: "Breaking the Softmax Bottleneck: A High-Rank RNN Language Model (Yang et al., 2018)"
  - id: holtzman2020
    resource: https://arxiv.org/abs/1904.09751
    title: "The Curious Case of Neural Text Degeneration (Holtzman et al., 2020)"
  - id: guo2017
    resource: https://arxiv.org/abs/1706.04599
    title: "On Calibration of Modern Neural Networks (Guo et al., 2017)"
  - id: presswolf2017
    resource: https://arxiv.org/abs/1608.05859
    title: "Using the Output Embedding to Improve Language Models (Press & Wolf, 2017)"
  - id: morin2005
    resource: https://proceedings.mlr.press/r5/morin05a.html
    title: "Hierarchical Probabilistic Neural Network Language Model (Morin & Bengio, AISTATS 2005)"
  - id: grave2017
    resource: https://arxiv.org/abs/1609.04309
    title: "Efficient softmax approximation for GPUs (Grave et al., 2017)"
  - id: milakov2018
    resource: https://arxiv.org/abs/1805.02867
    title: "Online normalizer calculation for softmax (Milakov & Gimelshein, 2018)"
  - id: dao2022
    resource: https://arxiv.org/abs/2205.14135
    title: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (Dao et al., 2022)"
  - id: szegedy2016
    resource: https://arxiv.org/abs/1512.00567
    title: "Rethinking the Inception Architecture for Computer Vision (Szegedy et al., 2016)"
  - id: hinton2015
    resource: https://arxiv.org/abs/1503.02531
    title: "Distilling the Knowledge in a Neural Network (Hinton et al., 2015)"
created_at: "2026-12-13T00:00:00Z"
updated_at: "2026-12-13T00:00:00Z"
relations: []
---


# Softmax Output Distribution dalam Arsitektur Transformer Lengkap

> [!info] Catatan Kepatuhan OKF dan Obsidian (baca terlebih dahulu)
> **Status verifikasi spesifikasi.** Dokumen ini mengikuti **Open Knowledge Format (OKF) v0.3** yang diverifikasi langsung dari [SPEC.md repositori resmi](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md) pada 20 Desember 2026.[^okf-spec] Penerapan konkretnya:
> - Dokumen ini adalah satu **concept** OKF: berkas Markdown UTF-8 dengan YAML frontmatter yang memuat kunci wajib `type` (§4.1). Kunci khusus penulis menggunakan prefiks ekstensi `x-sme-*` (§4.1).
> - **Provenance dan sitasi** ditempatkan pada frontmatter `sources` dengan `id` stabil; klaim di body dirujuk melalui footnote berlabel `id` tersebut (§5.1). OKF v0.3 **menggantikan daftar sitasi di body** (`# Citations` gaya v0.1); karena itu bagian "Referensi" di akhir dokumen berupa *footnote definitions* yang menjadi kunci penghubung ke `sources`, bukan daftar pustaka bergaya bebas.
> - **Trust dan lifecycle jujur**: `status: draft` dan tidak ada peristiwa `verified`, sehingga trust tier dokumen ini adalah **unverified** (§5.3–5.4). Tidak ada verifikasi manusia yang diklaim. `stale_after` sengaja dihilangkan karena tidak ada tanggal review yang diketahui — spesifikasi melarang mengarangnya (§5.5).
> - **Batas dialek body**: OKF menetapkan body sebagai CommonMark + tabel GFM + footnote, dan produsen *sebaiknya tidak bergantung* pada ekstensi lain (§4.2). Fitur Obsidian yang diminta (LaTeX `$...$`, diagram Mermaid, callout) adalah **ekstensi presentasi**: Mermaid tetap berupa fenced code block yang valid CommonMark, callout terdegradasi menjadi blockquote biasa, dan LaTeX tetap terbaca sebagai teks. Semantik inti dokumen tidak bergantung pada ekstensi tersebut.
> - **WikiLinks**: menurut §6.1 OKF, `[[wikilink]]` **bukan** link dalam graf OKF. Tautan antar-konsep/eksternal di dokumen ini memakai link Markdown standar; WikiLinks hanya disediakan dalam satu callout khusus Obsidian di bawah dan ditandai sebagai kenyamanan vault, bukan bagian graf pengetahuan OKF.
> - **Angka numerik** pada contoh diverifikasi dengan komputasi Python/NumPy, tetapi dokumen ini bukan konsep `Attested Computation` (tanpa `runtime`/`attester`), sehingga angka tersebut berstatus ilustratif, bukan *attested* (§10).
>
> **Pengemasan sebagai bundle** (opsional, sesuai §3 dan §8): letakkan berkas ini sebagai `concepts/softmax-output-distribution.md` dengan `index.md` di root bundle:
>
> ```markdown
> ---
> okf_version: "0.3"
> title: Materi Pembelajaran Transformer
> description: Kumpulan konsep arsitektur Transformer untuk pembelajaran mandiri dan referensi teknis.
> ---
>
> # Concepts
>
> * [Softmax Output Distribution](concepts/softmax-output-distribution.md) - Distribusi probabilitas keluaran softmax pada Transformer lengkap.
> ```

> [!note] Tautan Vault Obsidian (opsional, non-OKF)
> Jika materi ini disimpan dalam vault Obsidian, catatan terkait yang disarankan: [[Transformer]], [[Attention Mechanism]], [[Cross-Entropy Loss]], [[Logit]], [[Backpropagation]], [[Nucleus Sampling]]. Tautan ini adalah kenyamanan navigasi Obsidian dan **tidak dihitung sebagai edge graf OKF** (§6.1 spesifikasi).

**Peta dokumen.** (1) Prasyarat → (2) Motivasi → (3) Definisi → (4) Penjelasan teknis → (5) Formulasi matematika → (6) Diagram → (7) Contoh numerik → (8) Ringkasan → (9) Cheatsheet → (10) Asesmen → (11) Kunci jawaban → Referensi.

---

## 1. Prasyarat dan Fundamental (Prerequisite Knowledge and Fundamentals)

Bagian ini membekali pembaca dengan konsep minimum untuk memahami *softmax output distribution* secara utuh. Pembaca diasumsikan familier dengan matematika dasar teknik, tetapi tidak harus pernah mempelajari Transformer.

### 1.1 Fungsi eksponensial dan logaritma natural

Dua sifat fungsi eksponensial $\exp(x) = e^x$ menjadi alasan utama softmax memakai fungsi ini:

1. **Positif murni**: $e^x > 0$ untuk setiap $x \in \mathbb{R}$. Ini mengubah skor apa pun (termasuk negatif) menjadi kandidat probabilitas yang sah.
2. **Monoton naik dan mengubah selisih menjadi rasio**: jika $z_i > z_j$ maka $e^{z_i} > e^{z_j}$, dan $e^{z_i}/e^{z_j} = e^{z_i - z_j}$. Artinya, *selisih* dua skor menentukan *rasio* dua probabilitas — inilah "jiwa" softmax.

Logaritma natural $\log$ (konvensi dokumen ini: $\log \equiv \ln$, basis $e$) adalah inversnya, dan digunakan untuk bekerja di domain log-probabilitas demi stabilitas numerik.

### 1.2 Vektor, matriks, dan dot product

- Vektor kolom $h \in \mathbb{R}^{d}$ menyatakan *hidden state* (representasi internal) satu posisi token dengan dimensi model $d_{\text{model}}$.
- Matriks $W_U \in \mathbb{R}^{V \times d_{\text{model}}}$ memetakan hidden state menjadi $V$ skor melalui perkalian matriks–vektor; baris ke-$i$ dari $W_U$ dapat dibaca sebagai "vektor arah" token ke-$i$.
- *Dot product* $q^\top k$ mengukur keselarasan (alignment) dua vektor; inilah bahan baku skor attention.

### 1.3 Probabilitas, distribusi kategorik, dan simplex

Sebuah **distribusi probabilitas diskret** atas $V$ kelas harus memenuhi aksioma: $p_i \ge 0$ dan $\sum_{i=1}^{V} p_i = 1$. Himpunan semua vektor yang memenuhi kedua syarat ini disebut **probability simplex** $\Delta^{V-1}$. Untuk $V=3$, simplex adalah segitiga di ruang 3 dimensi (diilustrasikan pada Bagian 6).

**Distribusi kategorik (categorical distribution)** adalah distribusi atas tepat satu hasil dari $V$ kategori yang saling lepas — misalnya "token berikutnya adalah salah satu dari $V$ token vocabulary". Target pelatihan biasanya direpresentasikan sebagai vektor **one-hot** $y$: bernilai 1 pada indeks kelas benar $c$, dan 0 di tempat lain.

### 1.4 Logit

**Logit** adalah skor mentah (raw score) keluaran lapisan linear sebelum dinormalisasi. Pada kasus biner, logit secara historis berarti $\log \frac{p}{1-p}$ (log-odds). Pada kasus multikelas dalam deep learning, istilah "logits" merujuk pada vektor $z \in \mathbb{R}^V$ yang belum dinormalisasi: nilainya boleh negatif, boleh lebih besar dari 1, dan tidak berjumlah 1. Setelah softmax, berlaku $\log p_i = z_i - \text{konstanta}$ (konstanta sama untuk semua $i$), sehingga **selisih logit sama persis dengan selisih log-probabilitas**. Sifat ini akan dibuktikan dan dipakai berulang kali.

### 1.5 Kalkulus untuk pelatihan: gradien, Jacobian, chain rule

Pelatihan jaringan saraf memakai **backpropagation**, yaitu penerapan *chain rule* untuk menghitung gradien loss terhadap parameter. Untuk fungsi vektor $p(z)$, matriks turunan parsialnya disebut **Jacobian** $J_{ij} = \partial p_i / \partial z_j$. Kita akan melihat bahwa kombinasi softmax + cross-entropy menghasilkan gradien yang sangat sederhana, $p - y$, dan inilah salah satu alasan engineering terpenting popularitasnya.[^goodfellow2016]

### 1.6 Teori informasi minimum

- **Entropi** $H(p)$: ukuran ketidakpastian distribusi; maksimum untuk distribusi seragam, nol untuk distribusi one-hot.
- **Cross-entropy** $H(y, p)$: rata-rata "kejutan" (surprisal) bila distribusi model $p$ dipakai untuk mengodekan data berdistribusi $y$; menjadi loss standar klasifikasi.
- **Perplexity**: eksponensial dari rata-rata negative log-likelihood per token; ukuran kualitas language model yang dapat dibaca sebagai "jumlah pilihan efektif yang membingungkan model".

Formulasi lengkapnya ada di Bagian 5 (Persamaan 11–12).

### 1.7 Aritmetika floating-point

Komputer merepresentasikan bilangan real dengan presisi terbatas. Pada `float32`, nilai maksimum $\approx 3{,}4 \times 10^{38}$, sehingga $\exp(x)$ **overflow** menjadi `inf` untuk $x \gtrsim 88{,}72$; pada `float64` ambangnya $\approx 709{,}78$. Sebaliknya, $\exp(x)$ untuk $x$ sangat negatif **underflow** menjadi 0. Karena logit model besar bisa jauh melampaui 88, implementasi softmax wajib memakai trik stabilitas numerik (Bagian 4.4).

### 1.8 Ikhtisar arsitektur Transformer

Transformer adalah arsitektur jaringan saraf berbasis **self-attention** tanpa rekurensi.[^vaswani2017] Varian yang dominan untuk language modeling adalah **decoder-only** (gaya GPT): tumpukan blok identik, masing-masing berisi *masked multi-head self-attention* dan *feed-forward network* (FFN), dengan *residual connection* dan *layer normalization*. Model bersifat **autoregressive**: memodelkan rantai probabilitas teks melalui faktorisasi $p(x_{1:N}) = \prod_t p(x_t \mid x_{<t})$ (Persamaan 14). Pada varian encoder–decoder asli, terdapat tiga jenis attention (encoder self-attention, decoder masked self-attention, cross-attention), tetapi peran softmax tetap sama.

**Dua lokasi softmax** dalam Transformer — dan keduanya dibahas modul ini:

1. **Di dalam attention**: softmax atas skor keselarasan query–key, menghasilkan bobot per baris.
2. **Di kepala keluaran (LM head)**: softmax atas logit vocabulary, menghasilkan **softmax output distribution** — topik utama modul ini.

### 1.9 Peta relevansi prasyarat

| Prasyarat | Dipakai untuk memahami |
|---|---|
| Eksponensial & log | Definisi softmax, log-softmax, rasio probabilitas |
| Aljabar linear | LM head $z = W_U h$, attention $QK^\top$ |
| Simplex & distribusi kategorik | Makna "output distribution", sampling |
| Logit | Batas antara representasi internal dan probabilitas |
| Gradien & Jacobian | Pelatihan, Persamaan 7–8 |
| Teori informasi | Loss cross-entropy, perplexity, entropi decoding |
| Floating-point | Stabilitas numerik (Persamaan 3, 5) |
| Ikhtisar Transformer | Konteks dua lokasi softmax |

---

## 2. Pernyataan Masalah dan Motivasi (Problem Statement and Motivation)

### 2.1 Masalah inti

Seluruh komputasi internal Transformer — embedding, attention, FFN — adalah aljabar linear dan nonlinearitas yang menghasilkan **bilangan real tak terbatas**, bukan probabilitas. Namun tugas akhirnya menuntut probabilitas:

- **Pelatihan** dengan maximum likelihood memerlukan $p(x_t \mid x_{<t})$ yang sah untuk dihitung log-likelihood-nya.
- **Pembangkitan teks** memerlukan sampling dari distribusi atas vocabulary.
- **Attention** memerlukan bobot non-negatif yang berjumlah 1 agar keluarannya merupakan kombinasi konveks dari value vectors (alamat memori yang "lunak"/differentiable).
- **Aplikasi hilir** (klasifikasi,置信 skor, distilasi, reinforcement learning dari kebijakan stokastik) memerlukan distribusi yang dapat diinterpretasi.

Masalahnya: bagaimana memetakan vektor skor $z \in \mathbb{R}^V$ menjadi $p \in \Delta^{V-1}$ **secara differentiable, stabil, dan bermakna secara statistik**? Masalah ini ada karena kendala $p_i \ge 0$ dan $\sum_i p_i = 1$ tidak dipenuhi secara otomatis oleh lapisan linear mana pun.

### 2.2 Keterbatasan pendekatan alternatif

| Alternatif | Mekanisme | Kegagalan |
|---|---|---|
| Normalisasi jumlah: $p_i = z_i / \sum_j z_j$ | membagi total | Logit negatif menghasilkan "probabilitas" negatif; total bisa nol; tidak terdefinisi secara aman |
| Sigmoid per elemen: $p_i = \sigma(z_i)$ | memetakan tiap skor ke $(0,1)$ | Tidak ada normalisasi antar-kelas: $\sum_i p_i \ne 1$; kelas tidak "bersaing"; bukan distribusi kategorik |
| Argmax / hardmax | memilih skor terbesar | Tidak differentiable (gradien nol di mana-mana kecuali tak terdefinisi di titik ikat); tidak menyisakan ketidakpastian untuk eksplorasi/sampling |
| Kuadrat ternormalisasi: $p_i = z_i^2 / \sum_j z_j^2$ | memaksa non-negatif | Tidak monoton (skor $-5$ mengalahkan $2$); destroys informasi tanda; gradien buruk di sekitar nol |
| **Softmax** | $e^{z_i}$ lalu normalisasi | Memenuhi semua kendala; halus (smooth); relaksasi argmax yang differentiable |

Softmax diperkenalkan ke komunitas jaringan saraf oleh Bridle (1990) sebagai interpretasi probabilistik keluaran jaringan klasifikasi,[^bridle1990] dan bentuknya lebih tua: ia identik dengan **distribusi Gibbs–Boltzmann** dalam fisika statistik dan **model pilihan Luce** dalam teori keputusan matematis.[^luce1959] Dari sudut pandang prinsip *maximum entropy*, softmax adalah distribusi dengan entropi tertinggi di antara semua distribusi yang memenuhi kendala ekspektasi skor tertentu — justifikasi teoretis mengapa bentuk eksponensial ini "alamiah", bukan sekadar trik engineering.[^goodfellow2016]

### 2.3 Mengapa krusial khusus pada Transformer

1. **Skala vocabulary.** Language model modern memakai vocabulary subword berukuran puluhan ribu hingga ratusan ribu. Setiap langkah generasi harus menghitung distribusi atas seluruh $V$ token; biaya dan stabilitas softmax keluaran menjadi persoalan engineering nyata yang melahirkan hierarchical softmax,[^morin2005] adaptive softmax,[^grave2017] dan kernel ter-fusi.
2. **Attention sebagai soft addressing.** Tanpa softmax, attention tidak menghasilkan bobot konveks; dengan softmax, setiap posisi "mengambil rata-rata tertimbang" informasi posisi lain secara differentiable, sehingga dapat dilatih dengan gradien.[^vaswani2017]
3. **Kualitas generasi.** Bentuk distribusi keluaran (terlalu tajam/terlalu datar) menentukan kualitas teks; strategi decoding seperti temperature dan nucleus sampling bekerja langsung pada distribusi ini.[^holtzman2020]
4. **Kepercayaan dan keamanan.** Probabilitas softmax dipakai sebagai skor keyakinan, padahal jaringan modern sering *overconfident*; pemahaman kalibrasi penting untuk sistem berisiko tinggi.[^guo2017]

### 2.4 Signifikansi praktis

Softmax output distribution adalah antarmuka probabilistik pada: chatbot dan asisten LLM, penerjemahan mesin, pembangkitan kode, transkripsi ucapan, klasifikasi teks/gambar, gating pada Mixture-of-Experts, kebijakan stokastik pada RL, dan distilasi pengetahuan antar-model.[^hinton2015] Memahaminya berarti memahami bagaimana "pikiran" kontinu sebuah jaringan diubah menjadi keputusan diskret yang dapat diaudit.

---

## 3. Definisi dan Konsep Inti (Definitions and Core Concepts)

### 3.1 Definisi formal

> **Definisi 3.1 (Fungsi softmax).** Untuk vektor logit $z \in \mathbb{R}^V$, softmax adalah pemetaan $\mathrm{softmax}: \mathbb{R}^V \to \Delta^{V-1}$ dengan komponen ke-$i$ diberikan oleh Persamaan (1): $\mathrm{softmax}(z)_i = e^{z_i} / \sum_{j=1}^{V} e^{z_j}$.

> **Definisi 3.2 (Softmax output distribution).** Dalam konteks Transformer lengkap, *softmax output distribution* adalah **distribusi kategorik atas vocabulary** yang parameter-parameternya dihasilkan oleh softmax atas logit LM head pada suatu posisi: $p(\cdot \mid x_{\le t}) = \mathrm{softmax}(W_U h_t)$, dengan $h_t$ hidden state akhir posisi ke-$t$. Istilah ini merujuk pada *distribusinya*, bukan sekadar fungsinya.

> **Definisi 3.3 (Temperature softmax).** Keluarga distribusi $p(T) = \mathrm{softmax}(z/T)$ dengan $T > 0$; $T<1$ menajamkan, $T>1$ meratakan distribusi (Persamaan 4).

### 3.2 Terminologi kunci

| Istilah (English) | Definisi ringkas |
|---|---|
| Logits | Skor mentah $\in \mathbb{R}$ sebelum normalisasi; keluaran LM head |
| LM head / unembedding | Lapisan linear $W_U$ yang memetakan $h_t \in \mathbb{R}^{d_{\text{model}}}$ ke $z \in \mathbb{R}^V$ |
| Probability simplex $\Delta^{V-1}$ | Himpunan vektor non-negatif berjumlah 1 |
| One-hot | Vektor target dengan 1 di kelas benar, 0 lainnya |
| Log-softmax | $\log \mathrm{softmax}(z)$, dihitung stabil via logsumexp |
| Logsumexp (LSE) | $\log \sum_j e^{z_j}$; "penjumlahan dalam domain log" |
| Hardmax / greedy decoding | Memilih $\arg\max_i p_i$; limit $T \to 0^+$ |
| Top-$k$ sampling | Membatasi kandidat pada $k$ probabilitas tertinggi, renormalisasi |
| Top-$p$ (nucleus) sampling | Kandidat terkecil yang probabilitas kumulatifnya $\ge p$, renormalisasi[^holtzman2020] |
| Weight tying | Berbagi bobot embedding input dan LM head ($W_U = E$)[^presswolf2017] |
| Causal mask | Matriks $M$ yang menutup posisi masa depan dengan $-\infty$ sebelum softmax |
| NLL / cross-entropy | Loss $-\log p_c$ untuk target one-hot |
| Perplexity | $\exp(\text{rata-rata NLL per token})$ |
| Calibration | Kesesuaian probabilitas prediksi dengan frekuensi benar empiris[^guo2017] |
| Label smoothing | Melunakkan target one-hot dengan $\varepsilon$ (Persamaan 13)[^szegedy2016] |

### 3.3 Membedakan konsep yang sering tertukar

**Softmax vs sigmoid vs argmax:**

| Aspek | Softmax | Sigmoid | Argmax |
|---|---|---|---|
| Keluaran | Distribusi kategorik ($\sum p_i = 1$) | $V$ probabilitas Bernoulli independen | Indeks tunggal |
| Kompetisi antar-kelas | Ya (normalisasi bersama) | Tidak | Pemenang mengambil semua |
| Differentiable | Ya | Ya | Tidak |
| Kasus biner | Setara sigmoid atas selisih logit | Bentuk standar biner | Keputusan keras |
| Penggunaan tepat | Kelas saling lepas (token berikutnya) | Label ganda (multi-label) | Inferensi deterministik |

Catatan formal: untuk $V=2$, $\mathrm{softmax}([z_1, z_2])_1 = \sigma(z_1 - z_2)$; softmax biner ekuivalen dengan sigmoid atas selisih logit, sehingga softmax memiliki satu derajat redundansi (konsisten dengan shift invariance, Bagian 5).

**Dua softmax dalam Transformer — sama fungsinya, berbeda perannya:**

| Aspek | Softmax attention | Softmax output (topik utama) |
|---|---|---|
| Domain | Panjang konteks $n$ (per baris, per head) | Vocabulary $V$ |
| Input | $QK^\top/\sqrt{d_k} + M$ | $W_U h_t$ |
| Makna keluaran | Bobot pembacaan memori (konveks) | Probabilitas token berikutnya |
| Mask | Causal/padding mask lazim | Umumnya tanpa mask (kecuali constrained decoding) |
| Skala | $1/\sqrt{d_k}$ bawaan arsitektur | Temperature $T$ pilihan decoding |

> [!warning] Miskonsepsi yang umum
> 1. **"Probabilitas softmax = keyakinan yang terkalibrasi."** Salah. Jaringan modern dapat sangat yakin namun salah; kalibrasi adalah properti empiris terpisah.[^guo2017]
> 2. **"Softmax attention menjelaskan keputusan model."** Bobot attention adalah mekanisme komputasi, bukan penjelasan faithful yang dijamin; literatur interpretabilitas memperlakukan klaim ini dengan hati-hati.
> 3. **"Softmax itu 'max yang lembut' saja."** Ia juga *relaksasi argmax* ($T\to 0$) **dan** *model pilihan probabilistik* (Luce/Gibbs); dua sudut pandang ini sama pentingnya.
> 4. **"Softmax kebal terhadap apa pun."** Ia invarian terhadap *pergeseran* logit, tetapi **tidak** terhadap *penskalaan* — justru penskalaanlah yang menjadi tombol temperature.
> 5. **"Probabilitas softmax tidak pernah nol."** Secara matematis benar untuk logit berhingga; dalam floating-point, underflow dapat menghasilkan 0 persis.

---

## 4. Penjelasan Teknis Terperinci (Detailed Technical Explanation)

### 4.1 Posisi softmax dalam pipeline Transformer lengkap

Alur satu langkah prediksi pada model decoder-only:

1. Token input $x_1,\dots,x_t$ → **embedding** + informasi posisi → matriks representasi.
2. $N$ blok decoder: *masked multi-head self-attention* (memakai **softmax attention**) → FFN, dengan residual + normalization.
3. **LayerNorm akhir** → hidden state $h_t \in \mathbb{R}^{d_{\text{model}}}$ untuk posisi terakhir.
4. **LM head**: $z = W_U h_t$ (bias opsional) → logits $\in \mathbb{R}^V$.
5. **Softmax** → $p \in \Delta^{V-1}$: inilah *softmax output distribution*.
6. **Decoding** (greedy / temperature / top-$k$ / top-$p$) → token $x_{t+1}$; proses diulang secara autoregressive (Persamaan 14).

Pada varian encoder–decoder, langkah 4–6 terjadi di decoder untuk setiap posisi target; encoder tidak memiliki softmax keluaran vocabulary, tetapi tetap memakai softmax attention (tanpa causal mask).

### 4.2 LM head dan biaya komputasi

$W_U \in \mathbb{R}^{V \times d_{\text{model}}}$ adalah matriks terbesar tunggal pada banyak model: dengan $V = 128.000$ dan $d_{\text{model}} = 4096$, ia memiliki $\approx 5{,}2 \times 10^8$ parameter. Setiap posisi memerlukan $O(V \cdot d_{\text{model}})$ operasi untuk logits dan $O(V)$ untuk softmax. Dua konsekuensi:

- **Weight tying** ($W_U = E$, transpose embedding input) menghemat parameter dan sering meningkatkan kualitas.[^presswolf2017]
- Untuk pelatihan dengan vocabulary sangat besar, pendekatan aproksimasi dikembangkan: **hierarchical softmax** (dekomposisi pohon biner, biaya $O(\log V)$),[^morin2005] **sampled/importance-based softmax**, dan **adaptive softmax** (cluster berdasarkan frekuensi token, dioptimalkan untuk GPU).[^grave2017] Pendekatan ini mengubah distribusi efektif selama pelatihan; inferensi umumnya tetap memakai softmax penuh.

### 4.3 Softmax di dalam attention

Skor attention $S = QK^\top / \sqrt{d_k}$ mengukur keselarasan setiap query dengan setiap key. **Mengapa dibagi $\sqrt{d_k}$?** Jika komponen $q$ dan $k$ independen dengan mean 0 dan varians 1, maka dot product berdimensi $d_k$ memiliki varians $d_k$; membagi dengan $\sqrt{d_k}$ mengembalikan varians ke 1. Tanpa penskalaan, skor besar mendorong softmax ke wilayah sangat tajam yang gradiennya nyaris nol — pelatihan melambat.[^vaswani2017]

Softmax diterapkan **per baris** (setiap query menormalisasi bobotnya sendiri atas semua key). **Causal mask** $M$ (Persamaan 10) menambah $-\infty$ pada posisi masa depan sehingga $e^{-\infty} = 0$: bobot posisi terlarang menjadi tepat nol dan baris tetap berjumlah 1 atas posisi yang diizinkan. Keluaran $AV$ adalah **kombinasi konveks** baris-baris $V$ — inilah makna geometris "soft addressing". Pada *multi-head attention*, proses ini berjalan paralel di beberapa subruang, lalu digabung.

### 4.4 Stabilitas numerik: max-subtraction, log-softmax, dan online softmax

Implementasi naif $e^{z_i}$ overflow untuk logit besar. Solusi standar memanfaatkan **shift invariance** (Persamaan 2): kurangi semua logit dengan $m = \max_j z_j$ sebelum eksponensiasi (Persamaan 3). Hasilnya identik secara matematis, tetapi semua eksponen $\le 0$ sehingga tidak ada overflow; underflow hanya menghasilkan 0 pada suku yang memang dapat diabaikan.

Untuk pelatihan, jangan pernah menghitung $p$ lalu $\log p$ secara terpisah: gunakan **log-softmax** langsung, $\log p_i = (z_i - m) - \log\sum_j e^{z_j - m}$ (Persamaan 5). Ini menghindari $\log(0)$ ketika $p_c$ underflow. Framework modern menyediakan kernel **fused softmax + cross-entropy** yang menghitung loss dan gradien tanpa mematerialisasi distribusi penuh secara eksplisit.

Di sisi attention, **online softmax** menghitung maksimum dan normalizer secara streaming dalam satu lintasan,[^milakov2018] dan **FlashAttention** memakai prinsip ini untuk menghitung attention eksak tanpa mematerialisasi matriks $n \times n$ di memori utama.[^dao2022] Keduanya menegaskan satu pelajaran: softmax adalah operasi *global* (butuh normalizer seluruh baris), dan engineering modern berfokus pada cara memperoleh normalizer itu seefisien mungkin.

### 4.5 Pelatihan: cross-entropy dan gradien

Dengan target one-hot $y$, loss adalah $\mathcal{L} = -\log p_c$ (Persamaan 6). Hasil turunannya yang elegan (Persamaan 7): $\partial \mathcal{L}/\partial z_i = p_i - y_i$. Implikasi:

- Gradien terhadap logit **linier dalam error probabilitas** — tidak ada faktor turunan aktivasi yang mengecil. Bandingkan sigmoid + MSE yang gradiennya memuat faktor $\sigma'(z)$ dan dapat *vanish* saat prediksi sangat salah; pasangan softmax + cross-entropy避免了 masalah saturasi tersebut.[^goodfellow2016][^bishop2006]
- Jika model yakin dan benar ($p_c \to 1$), gradien $\to 0$: pembelajaran alami melambat. Jika model yakin dan salah ($p_c \to 0$), gradien tetap berbatas (maksimum 1 per komponen) dan mendorong koreksi kuat — perilaku yang diinginkan.
- Jacobian softmax (Persamaan 8), $J = \mathrm{diag}(p) - pp^\top$, bersifat simetris dan **singular** ($J\mathbf{1} = 0$) — cerminan langsung shift invariance: menggeser semua logit tidak mengubah keluaran.

### 4.6 Decoding: membentuk ulang distribusi saat inferensi

Distribusi keluaran dapat dibentuk ulang tanpa melatih ulang model:

- **Greedy/argmax**: ambil token berprobabilitas tertinggi; deterministik, tetapi rentan teks repetitif dan tidak optimal secara urutan.
- **Temperature** $T$: bagi logit sebelum softmax (Persamaan 4). $T \to 0^+$ menuju one-hot di argmax; $T \to \infty$ menuju seragam. Entropi naik monoton terhadap $T$.
- **Top-$k$**: potong semua kecuali $k$ kandidat teratas, lalu renormalisasi.
- **Top-$p$ (nucleus)**: ambil himpunan terkecil dengan probabilitas kumulatif $\ge p$, lalu renormalisasi; ukuran kandidat beradaptasi dengan ketajaman distribusi. Motivasi: teks alami tidak memaksimalkan probabilitas setiap langkah, sehingga decoding murni greedy/temperatur rendah menghasilkan degenerasi.[^holtzman2020]
- **Distilasi**: temperature tinggi pada model guru memperlihatkan "dark knowledge" — struktur probabilitas antar-kelas salah yang informatif bagi model murid.[^hinton2015]

Urutan operasi penting: temperature diterapkan pada **logit sebelum softmax**; top-$k$/top-$p diterapkan pada **probabilitas setelah softmax** (lalu renormalisasi).

### 4.7 Sifat, asumsi, dan keterbatasan

**Sifat yang terbukti (lihat Bagian 5):** (i) keluaran selalu di interior simplex untuk logit berhingga; (ii) invarian pergeseran, tidak invarian skala; (iii) monoton terhadap urutan logit; (iv) rasio probabilitas hanya bergantung pada selisih logit; (v) relaksasi argmax yang mulus.

**Keterbatasan penting:**

1. **Softmax bottleneck.** Karena $\log p = z - \mathrm{LSE}(z)$ dan $z = W_U h$, matriks log-probabilitas seluruh konteks dikumpulkan memiliki rank $\le d_{\text{model}} + 1$. Yang et al. (2018) berargumen bahwa matriks log-probabilitas bahasa alami ber-rank jauh lebih tinggi, sehingga softmax tunggal dengan $d_{\text{model}}$ terbatas secara fundamental kurang ekspresif; solusinya antara lain *Mixture of Softmaxes* (MoS).[^yang2018] Ini adalah batas *ekspresivitas*, bukan bug implementasi.
2. **Biaya $O(V)$** per posisi (Bagian 4.2).
3. **Kalibrasi buruk**: probabilitas tinggi tidak menjamin akurasi sebanding; *temperature scaling* pada validation set adalah perbaikan pasca-pelatihan yang sederhana dan efektif.[^guo2017]
4. **Full support**: semua token selalu mendapat massa $> 0$ (secara matematis), termasuk token yang tidak diinginkan; karena itu sistem produksi memakai masking/constrained decoding di atas softmax.
5. **Sensitivitas outlier logit**: satu logit sangat besar mematikan gradien bagi yang lain (saturasi); penskalaan $\sqrt{d_k}$ dan normalisasi arsitektur memitigasinya.

**Asumsi yang mendasari seluruh pembahasan:** vocabulary berhingga ($V \ge 2$); logit real berhingga (mask $-\infty$ diperlakukan sebagai limit); $\log$ natural; tidak ada asumsi independensi antar-token (justru autoregressive memodelkan dependensi).

### 4.8 Ringkasan keunggulan dan kekurangan

| Keunggulan | Kekurangan / mitigasi |
|---|---|
| Distribusi sah & differentiable | Biaya $O(V)$ → adaptive/hierarchical/sampled softmax |
| Gradien $p-y$ bersih, tanpa saturasi MSE-sigmoid | Bottleneck rank $d+1$ → MoS, dimensi lebih besar |
| Dasar statistik kuat (Gibbs/Luce/max-entropy) | Kalibrasi buruk → temperature scaling, label smoothing |
| Stabil dengan max-subtraction & log-softmax | Full support → masking/constrained decoding |
| Satu mekanisme untuk attention & keluaran | Sensitif skala logit → penskalaan $\sqrt{d_k}$, temperature |

---

## 5. Formulasi Matematika dan Persamaan (Mathematical Formulations and Equations)

**Tabel simbol master** (dipakai konsisten di seluruh dokumen):

| Simbol | Makna | Domain / catatan |
|---|---|---|
| $V$ | Ukuran vocabulary / jumlah kelas | Integer $\ge 2$ (skalar) |
| $z \in \mathbb{R}^V$; $z_i$ | Vektor logits; logit kelas ke-$i$ | Skor mentah, tak terbatas |
| $p$; $p_i$ | Distribusi softmax; probabilitas kelas $i$ | $p \in \Delta^{V-1}$ |
| $T$ | Temperature | $T > 0$ |
| $m$ | $\max_j z_j$ | Skalar |
| $y$; $c$ | Target one-hot; indeks kelas benar | $y_c = 1$ |
| $\varepsilon$ | Parameter label smoothing | $0 \le \varepsilon < 1$ |
| $h_t$ | Hidden state akhir posisi $t$ | $\mathbb{R}^{d_{\text{model}}}$ |
| $W_U$; $E$ | Matriks LM head (unembedding); embedding input | $\mathbb{R}^{V \times d_{\text{model}}}$ |
| $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ | Matriks query, key, value (tebal ≠ skalar $V$) | $\mathbb{R}^{n \times d_k}$, $\mathbb{R}^{n \times d_k}$, $\mathbb{R}^{n \times d_v}$ |
| $d_k$, $d_v$ | Dimensi key/query, value | Per head |
| $n$; $N$ | Panjang konteks; panjang urutan | Integer |
| $\mathbf{M}$; $M_{ij}$ | Matriks causal mask | $0$ atau $-\infty$ |
| $\mathbf{A}$; $a_{ij}$ | Matriks bobot attention | Baris di $\Delta^{n-1}$ |
| $\mathcal{L}$ | Loss cross-entropy / NLL | Skalar $\ge 0$ |
| $H(p)$ | Entropi (nats) | $\ge 0$ |
| $\delta_{ij}$ | Kronecker delta | 1 jika $i=j$, else 0 |
| $\mathbf{1}$ | Vektor semua-satu | Panjang sesuai konteks |
| $\mathrm{PP}$ | Perplexity | $\ge 1$ |

### Persamaan (1) — Definisi softmax

$$
p_i = \mathrm{softmax}(z)_i = \frac{\exp(z_i)}{\sum_{j=1}^{V} \exp(z_j)}, \qquad i = 1, \dots, V. \tag{1}
$$

- **Simbol**: $z_i$ logit kelas $i$; penyebut $Z = \sum_j e^{z_j}$ adalah *partition function* (normalizer); $p_i$ probabilitas kelas $i$.
- **Dibaca**: "p sub-i sama dengan e pangkat z sub-i, dibagi jumlah e pangkat z sub-j untuk j dari satu sampai V."
- **Hubungan & intuisi**: eksponensiasi menjamin positif dan memperkuat selisih; pembagian memaksa total 1. Rasio $p_i/p_j = e^{z_i - z_j}$: selisih logit 1 berarti rasio probabilitas $e \approx 2{,}718$. Inilah bentuk distribusi Gibbs/Boltzmann dengan "energi" $-z_i$.[^bridle1990][^luce1959]
- **Asumsi berlaku**: $z_i$ real berhingga; $V$ berhingga; penyebut $> 0$ selalu (karena $e^x > 0$), sehingga definisi tidak pernah gagal secara matematis.
- **Peran**: definisi pusat seluruh modul; semua persamaan lain adalah sifat, varian, atau konsekuensinya.

### Persamaan (2) — Shift invariance

$$
\mathrm{softmax}(z + c\,\mathbf{1}) = \mathrm{softmax}(z), \qquad \forall c \in \mathbb{R}. \tag{2}
$$

- **Simbol**: $c$ konstanta pergeseran; $\mathbf{1}$ vektor semua-satu.
- **Dibaca**: "softmax dari z ditambah c kali vektor satu sama dengan softmax dari z, untuk setiap c real."
- **Intuisi & bukti singkat**: $e^{z_i + c} = e^c e^{z_i}$; faktor $e^c$ yang sama muncul di pembilang dan penyebut lalu tercoret. Hanya *selisih* logit yang bermakna — softmax memiliki satu derajat redundansi.
- **Asumsi**: $c$ berhingga (bukan $\pm\infty$).
- **Peran**: fondasi trik stabilitas numerik (3), penjelasan singularitas Jacobian (8), dan alasan softmax biner ekuivalen sigmoid selisih.

### Persamaan (3) — Softmax stabil secara numerik

$$
p_i = \frac{\exp(z_i - m)}{\sum_{j=1}^{V} \exp(z_j - m)}, \qquad m = \max_j z_j. \tag{3}
$$

- **Simbol**: $m$ logit maksimum; suku terbesar menjadi $e^0 = 1$.
- **Dibaca**: "p sub-i sama dengan e pangkat (z sub-i dikurangi m), dibagi jumlah e pangkat (z sub-j dikurangi m), dengan m maksimum dari z."
- **Intuisi**: ini Persamaan (1) setelah pergeseran $c = -m$; identik secara matematis menurut (2), tetapi semua eksponen $\le 0$ sehingga mustahil overflow. Underflow hanya mengenolkan suku yang kontribusinya memang abai.
- **Asumsi**: aritmetika floating-point; setidaknya satu logit berhingga. Jika semua entri $-\infty$ (baris ter-mask penuh), hasil tak terdefinisi — implementasi harus menjaganya.
- **Peran**: bentuk yang **wajib** dipakai dalam kode produksi; dipakai di semua contoh numerik modul ini.

### Persamaan (4) — Temperature softmax

$$
p_i(T) = \frac{\exp(z_i / T)}{\sum_{j=1}^{V} \exp(z_j / T)}, \qquad T > 0. \tag{4}
$$

- **Simbol**: $T$ temperature; $z_i/T$ logit terskala.
- **Dibaca**: "p sub-i pada temperatur T sama dengan e pangkat (z sub-i dibagi T), dibagi jumlah e pangkat (z sub-j dibagi T)."
- **Hubungan & intuisi**: membagi logit dengan $T$ memperkecil/memperbesar *selisih efektif*: $p_i/p_j = e^{(z_i - z_j)/T}$. $T < 1$ memperlebar selisih (distribusi menajam, entropi turun); $T > 1$ menyempitkannya (mendatar). Limit: $T \to 0^+$ → one-hot di argmax (jika maksimum unik); $T \to \infty$ → seragam $1/V$.
- **Asumsi**: $T$ strictly positive; $T = 0$ hanya bermakna sebagai limit (greedy).
- **Peran**: tombol utama pengendali keragaman generasi,[^holtzman2020] distilasi,[^hinton2015] dan kalibrasi pasca-pelatihan.[^guo2017] Menegaskan bahwa softmax **tidak** scale-invariant.

### Persamaan (5) — Log-softmax dan logsumexp

$$
\log p_i = z_i - \mathrm{LSE}(z), \qquad
\mathrm{LSE}(z) = \log \sum_{j=1}^{V} e^{z_j} = m + \log \sum_{j=1}^{V} e^{z_j - m}. \tag{5}
$$

- **Simbol**: $\mathrm{LSE}(z)$ fungsi logsumexp; $m$ seperti (3).
- **Dibaca**: "log p sub-i sama dengan z sub-i dikurangi logsumexp dari z; logsumexp dari z sama dengan m ditambah log dari jumlah e pangkat (z sub-j dikurangi m)."
- **Intuisi**: LSE adalah "penjumlahan dalam domain log" — versi halus dari fungsi maksimum ($\max_j z_j \le \mathrm{LSE}(z) \le \max_j z_j + \log V$). Menghitung $\log p$ langsung menghindari $\log(0)$ ketika $p_c$ underflow. Perhatikan: $\log p_i - \log p_j = z_i - z_j$ persis.
- **Asumsi**: logit berhingga; bentuk kanan adalah identitas eksak, bukan aproksimasi.
- **Peran**: jalur standar pelatihan (loss NLL dihitung dari log-softmax), dan jembatan formal ke argumen rank pada softmax bottleneck.[^yang2018]

### Persamaan (6) — Cross-entropy / negative log-likelihood

$$
\mathcal{L} = -\sum_{i=1}^{V} y_i \log p_i = -\log p_c. \tag{6}
$$

- **Simbol**: $y$ target one-hot; $c$ indeks kelas benar; $p_c$ probabilitas yang model berikan pada kelas benar.
- **Dibaca**: "Loss sama dengan negatif jumlah y sub-i kali log p sub-i, yang untuk target one-hot sama dengan negatif log p sub-c."
- **Hubungan & intuisi**: cross-entropy $H(y,p)$ mengukur surprisal kelas benar; meminimumkannya ekuivalen dengan maximum likelihood dan dengan meminimumkan $\mathrm{KL}(y \,\|\, p)$ (karena $H(y)$ konstan). $\mathcal{L} = 0$ hanya jika $p_c = 1$; $\mathcal{L} \to \infty$ jika $p_c \to 0$.
- **Asumsi**: $p_c > 0$ (dijamin softmax secara matematis; dijamin implementasi via log-softmax). Untuk target lunak (label smoothing, distilasi), bentuk umum $-\sum_i y_i \log p_i$ tetap berlaku.
- **Peran**: pasangan alami softmax; kombinasi keduanya menghasilkan gradien (7) yang bersih.[^goodfellow2016][^bishop2006]

### Persamaan (7) — Gradien loss terhadap logits

$$
\frac{\partial \mathcal{L}}{\partial z_i} = p_i - y_i,
\qquad \text{atau vektor: } \nabla_z \mathcal{L} = p - y. \tag{7}
$$

- **Simbol**: semua sesuai tabel master.
- **Dibaca**: "turunan parsial loss terhadap z sub-i sama dengan p sub-i dikurangi y sub-i."
- **Intuisi**: sinyal error adalah *selisih probabilitas prediksi dan target* — persis "seberapa banyak massa probabilitas yang harus dipindahkan". Komponen kelas benar negatif (logitnya harus naik), kelas lain positif (logitnya harus turun). Turunan singkat: $\partial \mathcal{L}/\partial z_i = -\tfrac{1}{p_c}\, \partial p_c/\partial z_i = -\tfrac{1}{p_c}\, p_c(\delta_{ci} - p_i) = p_i - \delta_{ci}$, memakai (8).
- **Asumsi**: $p = \mathrm{softmax}(z)$ dan target one-hot (untuk target lunak yang berjumlah 1, bentuk $p - y$ tetap berlaku).
- **Peran**: alasan engineering utama pasangan softmax + cross-entropy; inti backpropagation pada LM head.

### Persamaan (8) — Jacobian softmax

$$
\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j),
\qquad J = \mathrm{diag}(p) - p\,p^\top. \tag{8}
$$

- **Simbol**: $\delta_{ij}$ Kronecker delta; $\mathrm{diag}(p)$ matriks diagonal berisi $p$.
- **Dibaca**: "turunan p sub-i terhadap z sub-j sama dengan p sub-i kali (delta i-j dikurangi p sub-j)."
- **Hubungan & intuisi**: diagonal $p_i(1-p_i) \ge 0$ (menaikkan logit sendiri menaikkan probabilitasnya); off-diagonal $-p_i p_j \le 0$ (menaikkan logit lain menurunkan probabilitas kita — kompetisi). $J$ simetris dan singular: $J\mathbf{1} = p - p(\mathbf{1}^\top p) = 0$, cerminan (2). Saat $p$ mendekati one-hot, $J \to 0$: saturasi.
- **Asumsi**: logit berhingga; berlaku untuk setiap titik di interior simplex.
- **Peran**: bahan penurunan (7), analisis saturasi, dan pemahaman mengapa penskalaan $\sqrt{d_k}$ penting di attention.

### Persamaan (9) — Scaled dot-product attention dengan softmax

$$
\mathrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\!\left( \frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M} \right) \mathbf{V}, \tag{9}
$$

dengan softmax diterapkan **per baris**.

- **Simbol**: $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ matriks query/key/value (huruf tebal; skalar $V$ = ukuran vocabulary adalah objek berbeda); $d_k$ dimensi key per head; $\mathbf{M}$ mask; hasil berdimensi $n \times d_v$.
- **Dibaca**: "Attention dari Q, K, V sama dengan softmax per baris dari (Q K transpose dibagi akar d-k, ditambah M), dikalikan V."
- **Hubungan & intuisi**: $\mathbf{Q}\mathbf{K}^\top$ berisi dot product keselarasan; $1/\sqrt{d_k}$ menstabilkan varians skor (jika komponen $q,k$ iid mean 0 varians 1, varians dot product $= d_k$); softmax mengubah skor menjadi bobot konveks $\mathbf{A}$; $\mathbf{A}\mathbf{V}$ adalah rata-rata tertimbang value — pembacaan memori yang differentiable.[^vaswani2017]
- **Asumsi**: argumen varians memerlukan asumsi statistik komponen tersebut (dinyatakan eksplisit oleh penulis asli); baris $\mathbf{A}$ berjumlah 1 atas posisi tak-ter-mask.
- **Peran**: lokasi softmax pertama dalam Transformer; menunjukkan bahwa "output distribution" attention hidup di domain posisi, bukan vocabulary.

### Persamaan (10) — Causal mask

$$
M_{ij} = \begin{cases} 0, & j \le i, \\ -\infty, & j > i. \end{cases} \tag{10}
$$

- **Simbol**: $i$ indeks posisi query; $j$ indeks posisi key.
- **Dibaca**: "M sub-i-j sama dengan nol jika j tidak lebih besar dari i, dan minus tak hingga jika j lebih besar dari i."
- **Intuisi**: $e^{-\infty} = 0$ (limit), sehingga posisi masa depan mendapat bobot tepat nol setelah softmax; baris tetap ternormalisasi atas posisi yang diizinkan. Inilah yang membuat pelatihan paralel tetap konsisten dengan faktorisasi autoregressive (14).
- **Asumsi**: diperlakukan sebagai limit; implementasi memakai $-\infty$ float atau negatif sangat besar. Baris yang seluruhnya ter-mask harus dihindari (menghasilkan NaN).
- **Peran**: menjaga kausalitas informasi pada decoder.

### Persamaan (11) — Entropi distribusi keluaran

$$
H(p) = -\sum_{i=1}^{V} p_i \log p_i, \qquad \text{konvensi } 0 \log 0 = 0. \tag{11}
$$

- **Dibaca**: "H dari p sama dengan negatif jumlah p sub-i kali log p sub-i."
- **Intuisi**: rata-rata surprisal; ukuran ketajaman distribusi. $0 \le H(p) \le \log V$; nol untuk one-hot, maksimum untuk seragam. Temperature menaikkan/menurunkan $H$ secara monoton.
- **Asumsi**: $p$ distribusi valid; konvensi limit $0\log 0 = 0$ diperlukan untuk komponen nol (floating-point).
- **Peran**: метрик diagnostik decoding (Contoh C) dan penghubung ke prinsip maximum entropy.

### Persamaan (12) — Perplexity

$$
\mathrm{PP} = \exp\!\left( -\frac{1}{N} \sum_{t=1}^{N} \log p(x_t \mid x_{<t}) \right). \tag{12}
$$

- **Simbol**: $N$ jumlah token yang dievaluasi; $p(x_t \mid x_{<t})$ probabilitas softmax yang model berikan pada token aktual.
- **Dibaca**: "Perplexity sama dengan e pangkat (negatif satu per N kali jumlah, untuk t dari satu sampai N, dari log p dari x-t diberikan x sebelum t)."
- **Intuisi**: eksponensial dari rata-rata NLL per token; dapat dibaca sebagai "jumlah cabang efektif" yang dihadapi model. $\mathrm{PP} = 1$ sempurna; $\mathrm{PP} = V$ setara menebak seragam.
- **Asumsi**: probabilitas dari model yang sama untuk semua token; basis log natural (jika basis 2, gunakan $2^{(\cdot)}$).
- **Peran**: метрик standar evaluasi language model; menghubungkan distribusi softmax per-langkah ke kualitas urutan.

### Persamaan (13) — Label smoothing

$$
y'_i = (1 - \varepsilon)\, y_i + \frac{\varepsilon}{V}. \tag{13}
$$

- **Simbol**: $y'$ target lunak; $\varepsilon$ massa yang disebar merata.
- **Dibaca**: "y aksen sub-i sama dengan (satu dikurangi epsilon) kali y sub-i, ditambah epsilon dibagi V."
- **Intuisi**: kelas benar mendapat $1 - \varepsilon + \varepsilon/V$, kelas lain $\varepsilon/V$. Loss (6) dengan $y'$ tidak lagi mendorong $p_c \to 1$ tanpa batas, sehingga logit tidak tumbuh liar; berdampak pada kalibrasi dan generalisasi.[^szegedy2016]
- **Asumsi**: $0 \le \varepsilon < 1$; distribusi uniform atas $V$ kelas adalah pilihan konvensional.
- **Peran**: regularisasi sisi-target yang berinteraksi langsung dengan bentuk distribusi softmax.

### Persamaan (14) — Faktorisasi autoregressive

$$
p(x_{1:N}) = \prod_{t=1}^{N} p(x_t \mid x_{<t}), \qquad p(x_t \mid x_{<t}) = \mathrm{softmax}(W_U h_t)_{x_t}. \tag{14}
$$

- **Simbol**: $x_{1:N}$ urutan token; $x_{<t}$ seluruh token sebelum $t$; $h_t$ hidden state akhir posisi $t$; indeks $x_t$ memilih komponen distribusi untuk token aktual.
- **Dibaca**: "probabilitas urutan x satu sampai N sama dengan hasil kali, untuk t dari satu sampai N, dari probabilitas x-t diberikan token-token sebelumnya; suku kondisionalnya adalah komponen ke-x-t dari softmax W-U h-t."
- **Intuisi**: chain rule probabilitas — eksak, tanpa asumsi independensi. Setiap faktor adalah **satu softmax output distribution**; di sinilah topik ini menjadi jantung language modeling Transformer.
- **Asumsi**: urutan terurut kausal; causal mask (10) menjamin $h_t$ hanya melihat $x_{\le t}$ (konsistensi pelatihan paralel).
- **Peran**: menyatukan seluruh modul: pelatihan (6–7), evaluasi (12), dan generasi (4) semuanya beroperasi pada faktor-faktor persamaan ini.

---

## 6. Diagram dan Penjelasan Visual (Diagrams and Visual Explanations)

### 6.1 Peta arsitektur: dua lokasi softmax

```mermaid
flowchart TD
    A["Token input x1 ... xt"] --> B["Token Embedding + informasi posisi"]
    B --> C
    subgraph C["Blok Decoder (diulang N kali)"]
        D["Masked Multi-Head Self-Attention<br/>SOFTMAX 1: bobot atensi per baris"] --> E["Add and Norm"]
        E --> F["Feed-Forward Network"]
        F --> G["Add and Norm"]
    end
    C --> H["LayerNorm akhir"]
    H --> I["LM Head: z = W_U h_t"]
    I --> J["SOFTMAX 2: p = softmax(z)"]
    J --> K["Distribusi kategorik atas V token"]
    K --> L["Decoding: greedy / temperature / top-k / top-p"]
    L --> M["Token berikutnya x(t+1)"]
    M -.->|"loop autoregressive"| A
    style D fill:#ffe8cc,stroke:#e8590c
    style J fill:#ffe8cc,stroke:#e8590c
```

**Penjelasan.** Dua node oranye adalah dua penggunaan softmax. **SOFTMAX 1** hidup di dalam setiap blok, menormalisasi skor attention atas *posisi* (domain panjang konteks $n$). **SOFTMAX 2** hidup di ujung jaringan, menormalisasi logit atas *vocabulary* (domain $V$) — inilah *softmax output distribution*. Garis putus-putus adalah loop autoregressive: token hasil decoding menjadi input langkah berikutnya, sesuai Persamaan (14). Semua komponen lain (embedding, FFN, normalisasi) bekerja di domain bilangan real tanpa kendala probabilitas.

### 6.2 Alur data softmax di dalam attention

```mermaid
flowchart LR
    Q["Q (query)"] --> S["Skor: S = Q K-transpose / akar d_k"]
    K["K (key)"] --> S
    S --> Msk["Tambah causal mask M<br/>(posisi masa depan diberi minus tak hingga)"]
    Msk --> SM["Softmax per baris (stabil: kurangi max)"]
    SM --> A["Bobot atensi A<br/>(setiap baris berjumlah 1)"]
    A --> O["Output = A V"]
    Vv["V (value)"] --> O
    style SM fill:#ffe8cc,stroke:#e8590c
```

**Penjelasan.** Skor keselarasan $QK^\top$ diskalakan $1/\sqrt{d_k}$ (menjaga varians, mencegah saturasi softmax), lalu mask menutup masa depan dengan $-\infty$ yang menjadi bobot tepat 0 setelah eksponensiasi. Keluaran softmax adalah baris-baris distribusi atas posisi; mengalikannya dengan $V$ menghasilkan kombinasi konveks — "pembacaan memori lunak". Perhatikan bahwa tanpa softmax, tidak ada jaminan bobot non-negatif berjumlah 1, dan makna geometris ini hilang.

### 6.3 Algoritma softmax stabil dan jalur pelatihan

```mermaid
flowchart TD
    Z["Logits z (panjang V)"] --> Mx["m = max(z)"]
    Mx --> E["e_i = exp(z_i - m)"]
    E --> S["Zsum = jumlah semua e_j"]
    S --> P["p_i = e_i / Zsum (jalur inferensi)"]
    S --> L["log p_i = (z_i - m) - log(Zsum) (jalur pelatihan)"]
    P --> DEC["Decoding: temperature / top-k / top-p / greedy"]
    L --> LOSS["Loss NLL = minus log p_c"]
    LOSS --> GRAD["Gradien terhadap logits: p - y"]
```

**Penjelasan.** Satu perhitungan inti (maksimum → eksponen tergeser → normalizer) melayani dua jalur: **inferensi** membutuhkan $p$ untuk decoding; **pelatihan** membutuhkan $\log p$ langsung (log-softmax) demi menghindari $\log(0)$, lalu gradien $p-y$ mengalir balik. Diagram ini merangkum Persamaan (3), (5), (6), (7) sebagai satu pipeline komputasi.

### 6.4 Dinamika generasi autoregressive

```mermaid
sequenceDiagram
    participant P as Pengguna
    participant T as Transformer
    participant S as Sampler
    P->>T: Prompt "Ibu pergi ke"
    T->>T: Forward pass menghasilkan logits z
    T->>S: z (panjang V)
    S->>S: p = softmax(z / T)
    S->>S: Terapkan top-p lalu sampling
    S-->>T: Token "pasar" ditambahkan ke konteks
    T->>T: Forward pass berikutnya
    T->>S: Logits langkah berikutnya
    S-->>P: Teks lengkap "Ibu pergi ke pasar ..."
```

**Penjelasan.** Setiap langkah generasi adalah satu evaluasi Persamaan (14): Transformer menghasilkan distribusi, sampler memilih satu token, token itu kembali menjadi input. Temperature dan top-$p$ bekerja di sisi sampler — model tidak berubah; yang dibentuk ulang adalah distribusinya.

### 6.5 Ilustrasi teks: simplex untuk V = 3

```text
            e1 = (1, 0, 0)   <- one-hot "pasar"
                  /\
                 /  \
                /    \
               / •p   \      p = (0.659, 0.242, 0.099)
              /        \     (dekat vertex e1: model cukup yakin)
             /    u     \    u = (1/3, 1/3, 1/3) = seragam
            /____________\
      e2 = (0,1,0)     e3 = (0,0,1)
      "sekolah"          "rumah"
```

**Penjelasan.** Setiap titik di segitiga adalah satu distribusi kategorik valid. Vertex = one-hot (limit $T \to 0$); titik pusat = seragam (limit $T \to \infty$); softmax dengan logit berhingga selalu menghasilkan titik di **interior** segitiga, tidak pernah tepat di vertex. Titik $p$ adalah hasil Contoh A di Bagian 7.

---

## 7. Contoh Numerik dan Ilustrasi Praktis (Numerical Examples and Practical Illustrations)

> [!note] Konvensi
> Tanda desimal memakai **titik** (konvensi pemrograman). Semua angka dibulatkan 6 desimal untuk tampilan; perhitungan dilakukan presisi penuh. Seluruh hasil telah diverifikasi dengan NumPy dan dapat direproduksi dengan cuplikan kode di akhir bagian ini.

### Contoh A — Softmax dasar atas tiga token

Skenario: setelah prompt "Ibu pergi ke", LM head menghasilkan logit untuk tiga kandidat token: $z = [2.0,\ 1.0,\ 0.1]$ untuk ["pasar", "sekolah", "rumah"].

**Langkah 1 — eksponensiasi:**

| Token | $z_i$ | $e^{z_i}$ |
|---|---|---|
| pasar | 2.0 | 7.389056 |
| sekolah | 1.0 | 2.718282 |
| rumah | 0.1 | 1.105171 |

**Langkah 2 — normalizer:** $Z = 7.389056 + 2.718282 + 1.105171 = 11.212509$.

**Langkah 3 — normalisasi:**

$$
p = \left[ \frac{7.389056}{11.212509},\ \frac{2.718282}{11.212509},\ \frac{1.105171}{11.212509} \right] = [0.659001,\ 0.242433,\ 0.098566].
$$

Verifikasi: $\sum p_i = 1.000000$. **Interpretasi:** model memberi 65.9% massa pada "pasar". Perhatikan $p_1/p_2 = 2.718282 = e^{1}$ — persis $e$ raised to selisih logit $2.0 - 1.0 = 1$. Bandingkan log-probabilitas: $\log p = [-0.417030,\ -1.417030,\ -2.317030]$; selisihnya $[1.0,\ 1.9]$ = selisih logit, sesuai Persamaan (5). Entropi $H(p) = 0.846738$ nats ($1.221585$ bits) — cukup yakin, tetapi belum ekstrem.

### Contoh B — Kegagalan naif dan penyelamatan max-subtraction

Logit besar dari model nyata: $z = [1000,\ 1001,\ 1002]$.

- **Naif**: $e^{1000}, e^{1001}, e^{1002}$ semuanya **overflow** menjadi `inf` (ambang float64 $\approx 709.78$); hasilnya `inf/inf = NaN`. Pelatihan gagal total.
- **Stabil (Persamaan 3)**: $m = 1002$; logit tergeser $[-2, -1, 0]$; eksponen $[0.135335,\ 0.367879,\ 1.000000]$; $Z = 1.503215$; hasil:

$$
p = [0.090031,\ 0.244728,\ 0.665241].
$$

**Interpretasi:** hasil identik dengan softmax $[1,2,3]$ maupun $[-2,-1,0]$ — demonstrasi hidup shift invariance (Persamaan 2). Tidak ada informasi yang hilang; hanya representasi yang digeser.

### Contoh C — Efek temperature pada logit Contoh A

$z = [2.0, 1.0, 0.1]$, Persamaan (4):

| $T$ | $z/T$ | $p$ (pasar, sekolah, rumah) | $H(p)$ (nats) |
|---|---|---|---|
| 0.5 | [4.0, 2.0, 0.2] | [0.863777, 0.116900, 0.019323] | 0.453668 |
| 1.0 | [2.0, 1.0, 0.1] | [0.659001, 0.242433, 0.098566] | 0.846738 |
| 2.0 | [1.0, 0.5, 0.05] | [0.501688, 0.304289, 0.194023] | 1.026244 |

Contoh perhitungan $T=0.5$: eksponen $[54.598150,\ 7.389056,\ 1.221403]$, $Z = 63.208609$, bagi masing-masing. **Interpretasi:** menurunkan $T$ menajamkan distribusi (entropy turun 0.847 → 0.454) — teks lebih deterministik dan konservatif; menaikkan $T$ meratakan (entropy naik → 1.026) — lebih beragam tetapi berisiko ngawur. Inilah trade-off yang diatur pengguna API LLM melalui parameter `temperature`.

### Contoh D — Softmax attention dengan causal mask

Ambil satu head, $d_k = 2$, satu query pada posisi $t=2$: $q = [1, 0]$; key $k_1 = [1,0]$, $k_2 = [0,1]$, $k_3 = [1,1]$; value $v_1 = [1,2]$, $v_2 = [3,4]$, $v_3 = [5,6]$.

1. **Skor mentah**: $q^\top k_1 = 1$, $q^\top k_2 = 0$, $q^\top k_3 = 1$.
2. **Penskalaan** $1/\sqrt{2} = 0.707107$: skor $= [0.707107,\ 0,\ 0.707107]$.
3. **Causal mask** (query posisi 2 hanya boleh melihat key 1–2): skor menjadi $[0.707107,\ 0,\ -\infty]$.
4. **Eksponensiasi**: $[2.028115,\ 1.000000,\ 0]$; $Z = 3.028115$.
5. **Bobot**: $a = [0.669762,\ 0.330238,\ 0]$ — berjumlah 1; posisi masa depan tepat 0.
6. **Output**: $0.669762\,[1,2] + 0.330238\,[3,4] + 0\,[5,6] = [1.660477,\ 2.660477]$.

**Interpretasi:** output adalah kombinasi konveks $v_1$ dan $v_2$ — ia terletak "di antara" kedua value, tidak pernah melampaui keduanya. Tanpa mask, $v_3$ (masa depan) akan mencemari representasi dan merusak kausalitas pelatihan.

### Contoh E — Pelatihan: loss, gradien, perplexity, label smoothing

Pakai $p$ dari Contoh A; target sebenarnya "pasar" ($c=1$, $y = [1,0,0]$).

- **Loss (6)**: $\mathcal{L} = -\log(0.659001) = 0.417030$.
- **Perplexity satu token (12)**: $e^{0.417030} = 1.517448$ — model "hanya" menghadapi $\approx 1.5$ pilihan efektif.
- **Gradien (7)**: $\nabla_z \mathcal{L} = p - y = [-0.340999,\ 0.242433,\ 0.098566]$. Gradient descent menaikkan logit "pasar" dan menurunkan dua logit lain — proporsional terhadap kesalahan massa probabilitas.
- **Jacobian (8)** pada titik ini: $J_{11} = p_1(1-p_1) = 0.224719$; $J_{12} = -p_1 p_2 = -0.159764$ (kompetisi antar-kelas).
- **Label smoothing (13)** dengan $\varepsilon = 0.1$: $y' = [0.933333,\ 0.033333,\ 0.033333]$; loss menjadi $0.933333(0.417030) + 0.033333(1.417030) + 0.033333(2.317030) = 0.513697$. Loss naik karena target tidak lagi menuntut $p_1 = 1$ secara mutlak; sebagai gantinya, logit tidak didorong tumbuh tanpa batas.

**Cuplikan reproduksi (Python/NumPy):**

```python
import numpy as np

def softmax(z, T=1.0):
    z = np.asarray(z, dtype=float) / T
    e = np.exp(z - z.max())          # max-subtraction (Persamaan 3)
    return e / e.sum()

p = softmax([2.0, 1.0, 0.1])          # [0.659001 0.242433 0.098566]
loss = -np.log(p[0])                  # 0.417030
grad = p - np.array([1., 0., 0.])     # [-0.340999 0.242433 0.098566]
print(softmax([1000., 1001., 1002.])) # [0.090031 0.244728 0.665241]
```

---

## 8. Ringkasan dan Poin Kunci (Summary and Key Takeaways)

1. **Softmax adalah jembatan** dari dunia aljabar real Transformer ($\mathbb{R}^V$) ke dunia probabilitas ($\Delta^{V-1}$): eksponensiasi menjamin positif, normalisasi menjamin total 1, dan semuanya differentiable.
2. **Dua lokasi, satu mekanisme**: softmax attention menormalisasi atas *posisi* (bobot pembacaan memori konveks, dengan causal mask); softmax keluaran menormalisasi atas *vocabulary* (distribusi token berikutnya). Fungsi identik, peran berbeda.
3. **Selisih logit adalah segalanya**: $p_i/p_j = e^{z_i - z_j}$. Konsekuensinya: shift invariance (fondasi stabilitas numerik), tidak scale-invariant (fondasi temperature), dan Jacobian singular.
4. **Pasangan emas pelatihan**: softmax + cross-entropy menghasilkan gradien $p - y$ — bersih, tanpa saturasi ala sigmoid+MSE, dan bermakna sebagai "massa probabilitas yang harus dipindahkan".
5. **Implementasi wajib stabil**: max-subtraction untuk inferensi; log-softmax/logsumexp untuk pelatihan; online softmax/FlashAttention untuk attention efisien.
6. **Bentuk distribusi dapat dikendalikan saat inferensi** (temperature, top-$k$, top-$p$) tanpa melatih ulang — inti kendali kualitas generasi.
7. **Keterbatasan nyata**: softmax bottleneck (rank $\le d_{\text{model}}+1$), biaya $O(V)$, dan kalibrasi buruk. Ketiganya adalah area riset aktif, bukan detail sepele.
8. **Seluruh language modeling Transformer** adalah rantai distribusi softmax (Persamaan 14): pelatihan meminimumkan NLL-nya, evaluasi mengukur perplexity-nya, generasi melakukan sampling darinya.

> [!tip] Cara menghubungkan konsep
> Bacalah ulang dengan alur: *logit* (1.4) → *softmax* (5.1) → *sifat* (5.2–5.4) → *stabilitas* (5.3, 5.5) → *pelatihan* (5.6–5.8) → *attention* (5.9–5.10) → *evaluasi & kendali* (5.11–5.13) → *faktorisasi autoregressive* (5.14). Setiap panah adalah ketergantungan konseptual, bukan sekadar urutan baca.

---

## 9. Kartu Referensi Cepat (Quick Reference Card / Cheatsheet)

**Definisi inti**

| Konsep | Satu kalimat |
|---|---|
| Softmax | Pemetaan $\mathbb{R}^V \to \Delta^{V-1}$ via eksponensiasi + normalisasi |
| Softmax output distribution | Distribusi kategorik atas vocabulary dari $\mathrm{softmax}(W_U h_t)$ |
| Logit | Skor mentah; selisihnya = selisih log-probabilitas |
| Temperature | Pembagi logit sebelum softmax; pengendali entropi |
| Log-softmax | $\log p$ dihitung langsung via logsumexp; jalur pelatihan |

**Persamaan esensial**

| No | Persamaan | Fungsi |
|---|---|---|
| 1 | $p_i = e^{z_i} / \sum_j e^{z_j}$ | Definisi |
| 3 | $p_i = e^{z_i - m} / \sum_j e^{z_j - m},\ m = \max z$ | Implementasi stabil |
| 4 | $p(T) = \mathrm{softmax}(z/T)$ | Decoding & kalibrasi |
| 5 | $\log p_i = z_i - \mathrm{LSE}(z)$ | Pelatihan stabil |
| 6 | $\mathcal{L} = -\log p_c$ | Loss NLL |
| 7 | $\nabla_z \mathcal{L} = p - y$ | Gradien |
| 8 | $J = \mathrm{diag}(p) - pp^\top$ | Jacobian (singular) |
| 9 | $\mathrm{softmax}(QK^\top / \sqrt{d_k} + M)\,V$ | Attention |
| 12 | $\mathrm{PP} = \exp(\text{rata-rata NLL})$ | Evaluasi LM |
| 13 | $y' = (1-\varepsilon) y + \varepsilon / V$ | Label smoothing |

**Simbol kunci**: $z$ logits; $V$ ukuran vocabulary; $p$ distribusi; $T$ temperature; $m$ max logit; $y$ one-hot; $c$ kelas benar; $\varepsilon$ smoothing; $W_U$ LM head; $d_k$ dimensi key; $M$ mask; $\mathcal{L}$ loss; $H$ entropi.

**Parameter decoding yang umum**

| Parameter | Rentang tipikal | Efek |
|---|---|---|
| `temperature` $T$ | 0–2 (0 = greedy) | $T\downarrow$: tajam/deterministik; $T\uparrow$: datar/beragam |
| `top_k` | 1–100+ | Potong ke $k$ kandidat teratas, renormalisasi |
| `top_p` | 0.8–0.99 | Nucleus: kandidat kumulatif $\ge p$, adaptif |
| $\varepsilon$ (pelatihan) | 0.0–0.1 | Cegah $p_c \to 1$, bantu kalibrasi |

**Sifat & jebakan**

- Invarian geser ✔; invarian skala ✘; $p_i \in (0,1)$ untuk logit berhingga ✔.
- $p_i/p_j = e^{z_i - z_j}$; softmax biner = sigmoid selisih logit.
- Wajib max-subtraction; jangan $\log(\mathrm{softmax})$ naif; waspadai baris ter-mask penuh (NaN).
- Overflow $\exp$: $z \gtrsim 88.7$ (float32), $\gtrsim 709.8$ (float64).
- Probabilitas tinggi $\ne$ terkalibrasi; attention weights $\ne$ penjelasan faithful.
- Bottleneck: rank matriks log-prob $\le d_{\text{model}} + 1$.

---

## 10. Asesmen Pengetahuan (Knowledge Assessment)

> [!question] Soal 1 — Konseptual
> Jelaskan mengapa sigmoid per-elemen tidak dapat menggantikan softmax pada LM head, dan mengapa argmax tidak dapat digunakan selama pelatihan. Bagaimana softmax menyelesaikan kedua masalah sekaligus? Sebutkan dua lokasi softmax dalam Transformer dan perbedaan peran distribusinya.

> [!question] Soal 2 — Analitis
> (a) Buktikan bahwa $\mathrm{softmax}(z + c\mathbf{1}) = \mathrm{softmax}(z)$ untuk setiap $c \in \mathbb{R}$. (b) Tunjukkan dengan counterexample numerik bahwa softmax **tidak** invarian terhadap penskalaan $z \mapsto \alpha z$. (c) Jelaskan konsekuensi (a) bagi stabilitas numerik dan konsekuensi (b) bagi temperature.

> [!question] Soal 3 — Numerik
> Diberikan logits $z = [1, 2, 3]$. Hitung distribusi softmax secara stabil (tampilkan langkah max-subtraction, eksponen, normalizer, hasil) untuk (a) $T = 1$ dan (b) $T = 0.5$. Interpretasikan perubahan distribusinya.

> [!question] Soal 4 — Numerik/Analitis
> Satu baris skor attention (setelah penskalaan $1/\sqrt{d_k}$) adalah $s = [1.0,\ 0.5,\ 2.0]$ untuk query pada posisi $t = 2$ dengan causal mask. Value: $v_1 = [2, 0]$, $v_2 = [0, 2]$, $v_3 = [7, 7]$. Hitung bobot attention dan vektor output. Jelaskan mengapa bobot ketiga tepat nol dan mengapa dua bobot sisanya tetap berjumlah 1.

> [!question] Soal 5 — Analitis + Numerik
> (a) Turunkan $\partial \mathcal{L}/\partial z_i = p_i - y_i$ dari $\mathcal{L} = -\log p_c$ dengan menggunakan Jacobian softmax. (b) Untuk $p$ hasil Soal 3(a) dan target kelas ke-2, hitung $\mathcal{L}$ dan $\nabla_z \mathcal{L}$. (c) Jelaskan arah pembaruan logit oleh gradient descent dan apa yang terjadi pada gradien ketika model sangat yakin dan benar.

---

## 11. Kunci Jawaban dan Pembahasan (Assessment Answers and Explanations)

### Jawaban 1

Sigmoid memetakan setiap logit secara **independen** ke $(0,1)$; tidak ada mekanisme yang memaksa $\sum_i p_i = 1$, sehingga hasilnya adalah $V$ probabilitas Bernoulli terpisah, bukan satu distribusi kategorik atas vocabulary yang saling lepas. Ia juga tidak menciptakan kompetisi antar-kelas: menaikkan satu logit tidak menurunkan probabilitas kelas lain. Argmax menghasilkan keputusan keras yang **tidak differentiable** (gradien nol hampir di mana-mana, tak terdefinisi di titik ikat), sehingga tidak ada sinyal belajar; ia juga membuang seluruh informasi ketidakpastian yang diperlukan untuk maximum likelihood dan sampling. Softmax menyelesaikan keduanya: eksponensiasi + normalisasi bersama menghasilkan distribusi valid yang **mulus** terhadap logit, dengan kompetisi antar-kelas bawaan (Jacobian off-diagonal negatif) dan gradien bersih $p-y$ terhadap cross-entropy. Dua lokasi: (i) **softmax attention** — distribusi atas *posisi konteks* per baris per head, berfungsi sebagai bobot pembacaan memori konveks; (ii) **softmax keluaran (LM head)** — distribusi atas *vocabulary*, berfungsi sebagai prediksi token berikutnya. Fungsi matematisnya identik; domain dan perannya berbeda.

### Jawaban 2

**(a)** Komponen ke-$i$:

$$
\frac{e^{z_i + c}}{\sum_j e^{z_j + c}} = \frac{e^c\, e^{z_i}}{e^c \sum_j e^{z_j}} = \frac{e^{z_i}}{\sum_j e^{z_j}}.
$$

Faktor $e^c$ tercoret karena muncul identik di pembilang dan penyebut. $\blacksquare$

**(b)** Ambil $z = [1, 0]$: $\mathrm{softmax}(z) = [0.731059,\ 0.268941]$. Skala $\alpha = 2$: $\mathrm{softmax}([2, 0]) = [0.880797,\ 0.119203] \ne \mathrm{softmax}(z)$. Jadi penskalaan mengubah distribusi — masuk akal karena rasio $p_1/p_2 = e^{z_1 - z_2}$ berubah dari $e^1$ menjadi $e^2$.

**(c)** Konsekuensi (a): mengurangi semua logit dengan $m = \max z$ **tidak mengubah hasil** tetapi mencegah overflow — inilah legitimasi matematis trik max-subtraction. Konsekuensi (b): karena skala *berpengaruh*, membagi logit dengan $T$ adalah tombol yang bermakna: ia memperbesar/memperkecil selisih efektif $(z_i - z_j)/T$, sehingga menajamkan atau meratakan distribusi. Jika softmax scale-invariant, temperature tidak akan berfungsi.

### Jawaban 3

**(a) $T = 1$:** $m = 3$; logit tergeser $[-2, -1, 0]$; eksponen $[0.135335,\ 0.367879,\ 1.000000]$; $Z = 1.503215$;

$$
p = [0.090031,\ 0.244728,\ 0.665241].
$$

**(b) $T = 0.5$:** $z/T = [2, 4, 6]$; $m = 6$; tergeser $[-4, -2, 0]$; eksponen $[0.018316,\ 0.135335,\ 1.000000]$; $Z = 1.153651$;

$$
p(0.5) = [0.015876,\ 0.117310,\ 0.866813].
$$

**Interpretasi:** menurunkan temperature dari 1 ke 0.5 melipatgandakan selisih logit efektif; massa kelas teratas naik dari 0.665 menjadi 0.867 dan dua kelas lain menyusut — distribusi menajam (entropi turun). Kedua hasil berjumlah 1 dan konsisten dengan shift invariance: $p$ pada (a) identik dengan softmax $[1000, 1001, 1002]$ pada Contoh B.

### Jawaban 4

Causal mask untuk query posisi 2 menutup key posisi 3: skor efektif $[1.0,\ 0.5,\ -\infty]$. Eksponen: $[e^{1.0},\ e^{0.5},\ e^{-\infty}] = [2.718282,\ 1.648721,\ 0]$; $Z = 4.367003$. Bobot:

$$
a = \left[ \frac{2.718282}{4.367003},\ \frac{1.648721}{4.367003},\ 0 \right] = [0.622459,\ 0.377541,\ 0].
$$

Output: $0.622459\,[2,0] + 0.377541\,[0,2] + 0\,[7,7] = [1.244919,\ 0.755081]$.

Bobot ketiga **tepat nol** karena $e^{-\infty} = 0$ (limit) — bukan "sangat kecil", melainkan nol eksak, sehingga value masa depan $[7,7]$ tidak berkontribusi sama sekali. Dua bobot sisanya berjumlah 1 karena normalizer $Z$ hanya menjumlah suku tak-ter-mask (suku ter-mask berkontribusi 0 ke $Z$); dengan demikian softmax tetap menghasilkan distribusi valid atas posisi yang diizinkan. Inilah mekanisme yang menjaga kausalitas pelatihan paralel Transformer.

### Jawaban 5

**(a)** Dengan $\mathcal{L} = -\log p_c$ dan Jacobian $\partial p_c/\partial z_i = p_c(\delta_{ci} - p_i)$:

$$
\frac{\partial \mathcal{L}}{\partial z_i}
= -\frac{1}{p_c}\,\frac{\partial p_c}{\partial z_i}
= -\frac{1}{p_c}\, p_c(\delta_{ci} - p_i)
= p_i - \delta_{ci} = p_i - y_i,
$$

karena $y_i = \delta_{ci}$ untuk target one-hot. $\blacksquare$

**(b)** Target kelas ke-2: $\mathcal{L} = -\log(0.244728) = 1.407606$. Gradien:

$$
\nabla_z \mathcal{L} = p - y = [0.090031,\ 0.244728 - 1,\ 0.665241] = [0.090031,\ -0.755272,\ 0.665241].
$$

**(c)** Gradient descent memperbarui $z \leftarrow z - \eta \nabla_z \mathcal{L}$: logit kelas benar (gradien negatif $-0.755$) **naik**, logit kelas lain (gradien positif) **turun** — massa probabilitas dipindahkan menuju target, dengan kekuatan proporsional terhadap error. Ketika model sangat yakin dan benar ($p_c \to 1$), seluruh komponen $p - y \to 0$: pembelajaran melambat secara alami (konvergen). Sebaliknya, saat yakin dan salah, gradien tetap berbatas (tiap komponen $\le 1$ secara magnitudo) tanpa faktor pengali yang mengecil — keunggulan pasangan softmax + cross-entropy dibanding sigmoid + MSE yang dapat mengalami vanishing gradient precisely ketika paling dibutuhkan.

---

## Referensi

Sesuai OKF v0.3 §5.1, provenance kanonik berada di frontmatter `sources`; entri di bawah adalah *footnote definitions* yang labelnya menjadi kunci penghubung (`sources[].id`) — bukan daftar sitasi body bergaya bebas. Semua tautan telah diperiksa atau berasal dari identifier publikasi yang mapan.

[^okf-spec]: Open Knowledge Format (OKF) v0.3 Specification — repositori resmi: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md (diakses 20 Desember 2026).
[^vaswani2017]: Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS 2017. https://arxiv.org/abs/1706.03762
[^bridle1990]: Bridle, J. S. (1990). *Probabilistic Interpretation of Feedforward Classification Network Outputs, with Relationships to Statistical Pattern Recognition*. Dalam F. Fogelman Soulié & J. Hérault (Eds.), Neurocomputing: Algorithms, Architectures and Applications, hlm. 227–236. Springer. https://doi.org/10.1007/978-3-642-76153-9_28
[^goodfellow2016]: Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press. https://www.deeplearningbook.org/ (khususnya Bab 6.2.2 tentang softmax dan maximum likelihood).
[^bishop2006]: Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer. https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/
[^luce1959]: Luce, R. D. (1959). *Individual Choice Behavior: A Theoretical Analysis*. New York: Wiley. (Buku cetak; tanpa URL stabil — lihat entri `sources`.)
[^yang2018]: Yang, Z., Dai, Z., Salakhutdinov, R., & Cohen, W. W. (2018). *Breaking the Softmax Bottleneck: A High-Rank RNN Language Model*. ICLR 2018. https://arxiv.org/abs/1711.03953
[^holtzman2020]: Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020). *The Curious Case of Neural Text Degeneration*. ICLR 2020. https://arxiv.org/abs/1904.09751
[^guo2017]: Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. ICML 2017. https://arxiv.org/abs/1706.04599
[^presswolf2017]: Press, O., & Wolf, L. (2017). *Using the Output Embedding to Improve Language Models*. EACL 2017. https://arxiv.org/abs/1608.05859
[^morin2005]: Morin, F., & Bengio, Y. (2005). *Hierarchical Probabilistic Neural Network Language Model*. AISTATS 2005, PMLR R5. https://proceedings.mlr.press/r5/morin05a.html
[^grave2017]: Grave, É., Joulin, A., Cissé, M., Grangier, D., & Jégou, H. (2017). *Efficient softmax approximation for GPUs*. ICML 2017. https://arxiv.org/abs/1609.04309
[^milakov2018]: Milakov, M., & Gimelshein, N. (2018). *Online normalizer calculation for softmax*. arXiv:1805.02867. https://arxiv.org/abs/1805.02867
[^dao2022]: Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. NeurIPS 2022. https://arxiv.org/abs/2205.14135
[^szegedy2016]: Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2016). *Rethinking the Inception Architecture for Computer Vision*. CVPR 2016. https://arxiv.org/abs/1512.00567
[^hinton2015]: Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the Knowledge in a Neural Network*. arXiv:1503.02531. https://arxiv.org/abs/1503.02531