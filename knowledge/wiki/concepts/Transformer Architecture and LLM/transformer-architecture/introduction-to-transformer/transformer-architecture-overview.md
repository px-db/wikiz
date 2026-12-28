---
id: okf:concept:transformer-llm:transformer-architecture:introduction-to-transformer:transformer-architecture-overview
type: "Learning Material"
title: "Transformer Architecture Overview"
description: "Gambaran menyeluruh arsitektur Transformer (encoder-decoder, scaled dot-product attention, multi-head attention, positional encoding, residual connection, layer normalization) sebagai materi pengantar dalam bab Introduction to Transformer."
tags:
  - artificial-intelligence
  - deep-learning
  - transformer
  - attention
  - natural-language-processing
aliases:
  - "Overview Arsitektur Transformer"
  - "Gambaran Umum Arsitektur Transformer"
status: draft
generated:
  by: "agent:claude"
  at: "2026-12-28T00:00:00Z"
sources:
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Attention Is All You Need (Vaswani et al., NeurIPS 2017)"
  - id: sutskever2014
    resource: https://arxiv.org/abs/1409.3215
    title: "Sequence to Sequence Learning with Neural Networks (Sutskever et al., NeurIPS 2014)"
  - id: bahdanau2015
    resource: https://arxiv.org/abs/1409.0473
    title: "Neural Machine Translation by Jointly Learning to Align and Translate (Bahdanau et al., ICLR 2015)"
  - id: hochreiter1997
    resource: https://doi.org/10.1162/neco.1997.9.8.1735
    title: "Long Short-Term Memory (Hochreiter & Schmidhuber, Neural Computation 1997)"
  - id: he2016
    resource: https://arxiv.org/abs/1512.03385
    title: "Deep Residual Learning for Image Recognition (He et al., CVPR 2016)"
  - id: ba2016
    resource: https://arxiv.org/abs/1607.06450
    title: "Layer Normalization (Ba, Kiros & Hinton, 2016)"
  - id: xiong2020
    resource: https://arxiv.org/abs/2002.04745
    title: "On Layer Normalization in the Transformer Architecture (Xiong et al., ICML 2020)"
  - id: press2017
    resource: https://arxiv.org/abs/1608.05859
    title: "Using the Output Embedding to Improve Language Models (Press & Wolf, EACL 2017)"
  - id: devlin2019
    resource: https://arxiv.org/abs/1810.04805
    title: "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding (Devlin et al., NAACL 2019)"
  - id: brown2020
    resource: https://arxiv.org/abs/2005.14165
    title: "Language Models are Few-Shot Learners (Brown et al., NeurIPS 2020)"
  - id: raffel2020
    resource: https://arxiv.org/abs/1910.10683
    title: "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (Raffel et al., JMLR 2020)"
  - id: dosovitskiy2021
    resource: https://arxiv.org/abs/2010.11929
    title: "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (Dosovitskiy et al., ICLR 2021)"
  - id: jumper2021
    resource: https://doi.org/10.1038/s41586-021-03819-2
    title: "Highly accurate protein structure prediction with AlphaFold (Jumper et al., Nature 2021)"
  - id: radford2023
    resource: https://arxiv.org/abs/2212.04356
    title: "Robust Speech Recognition via Large-Scale Weak Supervision (Radford et al., ICML 2023)"
  - id: su2021
    resource: https://arxiv.org/abs/2104.09864
    title: "RoFormer: Enhanced Transformer with Rotary Position Embedding (Su et al., 2021)"
  - id: dao2022
    resource: https://arxiv.org/abs/2205.14135
    title: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (Dao et al., NeurIPS 2022)"
  - id: geva2021
    resource: https://arxiv.org/abs/2012.14913
    title: "Transformer Feed-Forward Layers Are Key-Value Memories (Geva et al., EMNLP 2021)"
  - id: alammar2018
    resource: https://jalammar.github.io/illustrated-transformer/
    title: "The Illustrated Transformer (Jay Alammar)"
  - id: rush2022
    resource: https://nlp.seas.harvard.edu/annotated-transformer/
    title: "The Annotated Transformer (Rush et al., Harvard NLP)"
  - id: okfspec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: "Open Knowledge Format (OKF) Specification v0.3"
x-tutor-chapter: "Introduction to Transformer"
x-tutor-language: "id"
x-tutor-level: "pengantar hingga menengah"
x-tutor-prerequisites:
  - "aljabar linear dasar"
  - "probabilitas dasar"
  - "dasar neural network"
---

# Transformer Architecture Overview

> [!info] Posisi Materi dan Tujuan Pembelajaran
> Materi ini adalah bagian dari bab [Introduction to Transformer](index.md) dan berfungsi sebagai **peta arsitektur menyeluruh** sebelum setiap komponen dibahas secara mendalam pada materi terpisah: [Scaled Dot-Product Attention](scaled-dot-product-attention.md), [Multi-Head Attention](multi-head-attention.md), [Positional Encoding](positional-encoding.md), dan [Masking dan Autoregressive Decoding](masking-dan-autoregressive-decoding.md).
>
> Setelah mempelajari materi ini, pembaca diharapkan mampu:
> 1. Menjelaskan mengapa arsitektur Transformer menggantikan recurrence dengan attention.
> 2. Mengidentifikasi seluruh komponen blok encoder dan decoder beserta fungsinya.
> 3. Menurunkan dan menghitung scaled dot-product attention secara manual.
> 4. Menjelaskan peran positional encoding, residual connection, dan layer normalization.
> 5. Menganalisis kompleksitas komputasi dan membedakan varian encoder-only, decoder-only, dan encoder-decoder.
>
> **Prasyarat ringkas:** aljabar linear dasar, probabilitas dasar, dan konsep dasar neural network. **Estimasi waktu belajar:** 90–120 menit.

> [!warning] Catatan Kepatuhan OKF dan Obsidian (Dinyatakan Eksplisit)
> Spesifikasi **Open Knowledge Format (OKF) v0.3** pada repositori yang dirujuk telah diverifikasi keberadaannya dan dibaca langsung (SPEC.md), sehingga konvensi berikut diterapkan secara nyata, bukan diasumsikan:
> - **Frontmatter:** `type` adalah satu-satunya kunci wajib (§4.1); `title`, `description`, `tags` bersifat opsional. `resource` **sengaja dihilangkan** karena konsep ini adalah ide abstrak, bukan aset ber-URI (§4.1).
> - **Provenans:** seluruh sumber dicatat pada `sources` dengan `id` stabil; atribusi klaim di badan dokumen memakai footnote berlabel `id` tersebut (§5.1), bukan daftar sitasi terpisah di badan dokumen (§4.2).
> - **Trust:** `generated.by` memakai aktor non-`human:` (konvensi aktor §7). Tidak ada peristiwa `verified` yang dicatat karena belum ada review manusia atau proses independen; menurut §5.3, trust tier dokumen ini adalah **unverified**, dan `status: draft` dipilih secara jujur (§5.4).
> - **Freshness:** `stale_after` **dihilangkan** karena §5.5 melarang mengarang tanggal review.
> - **Tautan:** tautan antarkonsep memakai Markdown standar (§6.1); `[[WikiLink]]` bukan link OKF, sehingga hanya dipakai untuk navigasi *internal dokumen* (Daftar Isi). Tautan ke konsep yang belum ditulis diperbolehkan (§6.1: broken links valid).
> - **Ekstensi yang dinyatakan:** matematika LaTeX, diagram Mermaid, dan callout Obsidian melampaui dialek badan dokumen yang direkomendasikan OKF (CommonMark + tabel GFM + footnote, §4.2 "SHOULD NOT depend on other extensions"). Hal ini **tidak melanggar konformansi bundle** (§11.1 hanya mengatur frontmatter dan berkas tereservasi), tetapi mengurangi portabilitas ke konsumen CommonMark murni; pilihan ini diambil demi kebutuhan pedagogis dan kompatibilitas Obsidian. Kunci `aliases` adalah konvensi Obsidian (kunci ekstensi yang diizinkan §4.1); kunci milik produser diberi awalan `x-tutor-` sesuai anjuran §4.1.
> - **Penempatan bundle:** dokumen ini adalah satu *concept* dengan saran path `introduction-to-transformer/transformer-architecture-overview.md`; daftar bab ditempatkan pada `index.md` (berkas tereservasi, §8).

Spesifikasi yang dirujuk: OKF v0.3, diverifikasi pada 28 Desember 2026.[^okfspec]

**Daftar Isi**

1. [[#1. Pengetahuan Prasyarat dan Fondasi]]
2. [[#2. Pernyataan Masalah dan Motivasi]]
3. [[#3. Definisi dan Konsep Inti]]
4. [[#4. Penjelasan Teknis Terperinci]]
5. [[#5. Formulasi Matematis dan Persamaan]]
6. [[#6. Diagram dan Penjelasan Visual]]
7. [[#7. Contoh Numerik dan Ilustrasi Praktis]]
8. [[#8. Ringkasan dan Poin Kunci]]
9. [[#9. Quick Reference Card (Cheatsheet)]]
10. [[#10. Evaluasi Pemahaman]]
11. [[#11. Kunci Jawaban dan Pembahasan]]
12. [[#Referensi dan Provenans]]

> [!note] Konvensi Notasi
> Dokumen ini memakai **titik** sebagai pemisah desimal agar konsisten dengan notasi komputasi. Semua vektor diperlakukan sebagai **vektor baris**, sehingga lapisan linear ditulis $y = xW + b$. Dimensi *batch* dihilangkan dari seluruh pembahasan bentuk tensor demi kejelasan. Simbol digunakan secara konsisten di seluruh dokumen dan dirangkum pada [[#5.8 Tabel Simbol Konsolidasi|Tabel Simbol]].

---

## 1. Pengetahuan Prasyarat dan Fondasi

### 1.1 Representasi Teks: Token, Vocabulary, dan Embedding

Komputer tidak memproses kata secara langsung. Teks pertama-tama dipecah menjadi **token** (unit terkecil: kata, subword, atau karakter) melalui **tokenization**. Metode modern seperti *byte-pair encoding* (BPE) memecah kata langka menjadi subword, sehingga ukuran **vocabulary** $|V|$ tetap terkendali (Transformer asli memakai vocabulary BPE bersama sekitar 37.000 entri).[^vaswani2017]

Setiap token dipetakan ke vektor padat berdimensi $d_{\mathrm{model}}$ melalui **embedding**, yaitu matriks yang dapat dilatih $E \in \mathbb{R}^{|V| \times d_{\mathrm{model}}}$. Berbeda dengan representasi *one-hot* yang saling tegak lurus dan berdimensi sangat besar, embedding menempatkan token yang mirip secara semantik pada posisi yang berdekatan di ruang vektor. Kalimat dengan $n$ token menjadi matriks $X \in \mathbb{R}^{n \times d_{\mathrm{model}}}$ — inilah objek yang diproses Transformer.

### 1.2 Aljabar Linear yang Dipakai

Tiga operasi menjadi tulang punggung Transformer:

1. **Dot product** $q \cdot k = \sum_{i} q_i k_i$. Karena $q \cdot k = \lVert q \rVert \, \lVert k \rVert \cos\theta$, dot product mengukur *kemiripan arah*: makin searah dua vektor, makin besar nilainya. Attention memakai ini sebagai skor "seberapa relevan token A terhadap token B".
2. **Perkalian matriks** dengan aturan bentuk $(n \times a)(a \times b) \to (n \times b)$. Seluruh proyeksi dan attention adalah perkalian matriks, sehingga dapat dijalankan sangat efisien pada GPU/TPU.
3. **Proyeksi linear** $y = xW + b$ dengan $W \in \mathbb{R}^{d_{\mathrm{in}} \times d_{\mathrm{out}}}$ — cara jaringan "mengganti sudut pandang" terhadap representasi.

### 1.3 Probabilitas: Distribusi Kategorikal, Softmax, dan Varians

**Softmax** mengubah vektor skor riil $z \in \mathbb{R}^{K}$ menjadi distribusi probabilitas:

$$
\mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}
$$

Setiap keluaran berada pada $(0,1)$ dan berjumlah tepat 1. Skor yang lebih besar mendominasi secara eksponensial. Konsep **varians** juga penting: untuk variabel independen, $\mathrm{Var}\left(\sum_i X_i\right) = \sum_i \mathrm{Var}(X_i)$. Sifat sederhana ini adalah alasan matematis di balik faktor penskalaan $1/\sqrt{d_k}$ pada attention (dibahas di [[#5.2 Scaled Dot-Product Attention|§5.2]]).

### 1.4 Dasar Neural Network

- **Lapisan linear dan aktivasi nonlinier.** Tanpa nonlinieritas (mis. ReLU, $\mathrm{ReLU}(u)=\max(0,u)$), tumpukan lapisan linear hanya setara satu transformasi linear.
- **Backpropagation dan gradien.** Pelatihan menurunkan *loss* terhadap parameter melalui aturan rantai. Semakin panjang jalur yang harus dilalui gradien, semakin rentan ia mengecil (*vanishing gradient*) — masalah utama model sekuens lama.
- **Residual connection.** Menambahkan input sublayer ke outputnya, $x + f(x)$, menciptakan "jalan tol" gradien dan memungkinkan jaringan sangat dalam dilatih stabil.[^he2016]
- **Normalisasi.** Menstandarkan statistik aktivasi agar pelatihan stabil; Transformer memakai *layer normalization*.[^ba2016]

### 1.5 Pemodelan Sekuens dan Kerangka Encoder–Decoder

Tugas *sequence-to-sequence* (seq2seq) memetakan sekuens sumber $x=(x_1,\dots,x_n)$ ke sekuens target $y=(y_1,\dots,y_T)$, misalnya terjemahan. Kerangka klasik memakai **encoder** yang meringkas sumber dan **decoder** yang menghasilkan target secara **autoregressive**: satu token per langkah, dengan token sebelumnya sebagai konteks. Saat pelatihan, seluruh posisi target dapat dilatih paralel dengan *teacher forcing* (decoder menerima target benar yang digeser satu posisi); saat inferensi, decoder berjalan langkah demi langkah.

### 1.6 Relevansi Prasyarat terhadap Topik Utama

| Prasyarat | Konsep kunci | Dipakai langsung pada |
|---|---|---|
| Representasi teks | token, vocabulary, embedding | jalur input encoder/decoder (§4.2) |
| Aljabar linear | dot product, perkalian matriks, proyeksi | skor $QK^\top$, proyeksi $W^Q, W^K, W^V, W^O$ (§4.4–4.5) |
| Probabilitas | softmax, varians | bobot attention, penskalaan $1/\sqrt{d_k}$, kepala output (§5) |
| Neural network | ReLU, backprop, residual, normalisasi | FFN, Add & Norm, kedalaman 6+ blok (§4.6, §4.10) |
| Seq2seq | encoder–decoder, autoregressive, teacher forcing | struktur keseluruhan dan masking kausal (§4.8–4.9) |

---

## 2. Pernyataan Masalah dan Motivasi

### 2.1 Masalah Inti: Dependensi Jarak Jauh dengan Komputasi Paralel

Bahasa dan banyak data sekuens lain mengandung **dependensi jarak jauh**: kata di awal kalimat dapat menentukan interpretasi kata di akhir kalimat ("Kunci yang tadi saya letakkan di atas meja **hilang**"). Model yang baik harus memenuhi dua tuntutan sekaligus:

1. **Menghubungkan posisi yang berjauhan** melalui jalur komputasi yang pendek, agar informasi dan gradien mengalir tanpa degradasi.
2. **Memproses seluruh sekuens secara paralel** saat pelatihan, agar mampu memanfaatkan akselerator modern dan skala data yang masif.

Arsitektur sebelum Transformer gagal memenuhi keduanya sekaligus.

### 2.2 Keterbatasan RNN, LSTM, dan GRU

*Recurrent Neural Network* (RNN) dan variannya LSTM/GRU memproses token **satu per satu** sambil membawa *hidden state* $h_t = f(h_{t-1}, x_t)$.[^hochreiter1997] Konsekuensinya:

- **Operasi sekuensial $O(n)$**: posisi $t$ tidak dapat dihitung sebelum posisi $t-1$ selesai; paralelisasi sepanjang dimensi waktu mustahil.
- **Panjang jalur $O(n)$**: interaksi antara posisi berjarak $k$ harus melewati $k$ langkah rekuren; gradien rentan *vanishing/exploding*, sehingga dependensi jauh sulit dipelajari meskipun LSTM memitigasinya.
- Pelatihan pada korpus besar menjadi lambat dan mahal.

### 2.3 Bottleneck Vektor Konteks pada Seq2Seq Klasik

Seq2Seq awal memampatkan seluruh kalimat sumber menjadi **satu vektor konteks berukuran tetap** yang menjadi input awal decoder.[^sutskever2014] Kalimat panjang harus "muat" dalam satu vektor — sebuah *information bottleneck* yang menurunkan kualitas secara tajam seiring bertambahnya panjang kalimat.

### 2.4 Keterbatasan CNN untuk Sekuens

Konvolusi 1D memang paralel, tetapi *receptive field*-nya lokal selebar kernel $k$. Menghubungkan posisi berjarak $n$ memerlukan penumpukan banyak lapisan; panjang jalur interaksi tumbuh sekitar $O(n/k)$ untuk konvolusi biasa atau $O(\log_k n)$ untuk konvolusi *dilated* bertumpuk.[^vaswani2017] Dependensi jauh tetap lebih mahal daripada interaksi lokal.

### 2.5 Attention Sebelum Transformer: Solusi Parsial

Bahdanau et al. memperkenalkan **attention** pada NMT: decoder, pada setiap langkah, membaca *seluruh* hidden state encoder dengan bobot yang dipelajari — menghapus bottleneck vektor tetap dan memperpendek jalur informasi.[^bahdanau2015] Namun attention ini masih **menempel di atas RNN**: komputasi sekuensial $O(n)$ tetap ada. Pertanyaan yang tersisa: *apakah recurrence itu sendiri masih diperlukan?*

### 2.6 Gagasan Transformer dan Signifikansi Praktisnya

Vaswani et al. menjawab dengan prinsip *"Attention is all you need"*: buang recurrence dan konvolusi entirely; bangun model hanya dari attention, FFN per-posisi, residual, dan normalisasi.[^vaswani2017] Hasilnya:

- **Self-attention** menghubungkan sepasang posisi mana pun dalam **satu langkah** ($O(1)$ panjang jalur) dan menghitung seluruh posisi **secara paralel** ($O(1)$ operasi sekuensial per lapisan).
- Pada WMT 2014, model besar mencapai **28.4 BLEU** (Inggris–Jerman, melampaui seluruh ensemble sebelumnya) dan **41.8 BLEU** (Inggris–Prancis, state of the art model tunggal), dengan biaya pelatihan hanya **3.5 hari pada 8 GPU P100** — jauh lebih murah daripada pesaing berbasis RNN/CNN.[^vaswani2017]
- Sifat paralel dan jalur gradien pendek inilah yang kemudian memungkinkan penskalaan ke model bahasa besar seperti GPT-3 (175 miliar parameter)[^brown2020], BERT[^devlin2019], serta lintas domain: visi (ViT)[^dosovitskiy2021], ucapan (Whisper)[^radford2023], dan biologi struktural (AlphaFold2)[^jumper2021].

> [!tip] Inti Motivasi
> Transformer bukan sekadar "attention yang lebih baik", melainkan **penggantian paradigma komputasi sekuensial dengan komputasi berbasis interaksi pasangan yang paralel**. Kualitas dan efisiensi keduanya meningkat sekaligus.

---

## 3. Definisi dan Konsep Inti

### 3.1 Definisi Formal

- **Transformer**: arsitektur neural network untuk pemodelan sekuens yang komponen utamanya sepenuhnya berbasis mekanisme attention — tanpa recurrence dan tanpa konvolusi — disusun sebagai tumpukan blok dengan residual connection dan layer normalization.[^vaswani2017]
- **Attention**: mekanisme yang menghitung representasi sebuah *query* sebagai rata-rata terbobot dari sekumpulan *value*, dengan bobot ditentukan oleh kompatibilitas query terhadap *key* yang bersesuaian.
- **Self-attention**: attention yang query, key, dan value-nya berasal dari **sekuens yang sama**; setiap posisi "melihat" seluruh posisi lain dalam sekuens itu.
- **Scaled dot-product attention**: fungsi attention spesifik dengan skor kompatibilitas $q \cdot k$ yang diskalakan $1/\sqrt{d_k}$ sebelum softmax (formal di §5.2).
- **Multi-head attention (MHA)**: menjalankan $h$ fungsi attention secara paralel pada subruang proyeksi yang berbeda, lalu menggabungkan hasilnya (formal di §5.3).
- **Positional encoding (pengodean posisi)**: sinyal yang diinjeksikan ke embedding untuk memberikan informasi urutan, karena attention sendiri tidak mengenal urutan (§4.7).
- **Position-wise feed-forward network (FFN)**: MLP dua lapis yang diterapkan secara identik dan independen pada setiap posisi (§4.6).
- **Residual connection**: penjumlahan input sublayer ke outputnya; **layer normalization (LN)**: standarisasi aktivasi per posisi sepanjang dimensi fitur (§4.10).
- **Causal masking (masking kausal)**: pembatasan agar posisi $t$ pada decoder hanya boleh memperhatikan posisi $\le t$, mencegah kebocoran informasi masa depan saat pelatihan paralel (§4.8).
- **Cross-attention**: attention dengan query dari decoder, tetapi key dan value dari keluaran encoder (*encoder memory*).
- **Logits**: skor mentah (belum dinormalisasi) pada kepala output sebelum softmax; **autoregressive**: pembangkitan token demi token dengan token sebelumnya sebagai konteks.

### 3.2 Hubungan Antarkomponen

Attention melakukan **pencampuran informasi antarposisi** (komunikasi horizontal); FFN melakukan **transformasi nonlinier per posisi** (komputasi vertikal); residual dan LN menjaga keduanya dapat dilatih secara mendalam; positional encoding memberi "koordinat" agar pencampuran sadar-urutan. Empat peran ini saling melengkapi — menghilangkan salah satunya merusak keseluruhan (§8).

### 3.3 Konsep yang Sering Tertukar

| Sering tertukar | Klarifikasi |
|---|---|
| Attention vs self-attention | Attention adalah mekanisme umum (Q boleh dari sekuens lain); self-attention adalah kasus khusus Q, K, V dari sekuens yang sama. |
| Self-attention vs cross-attention | Self: K, V dari sekuens yang sama dengan Q. Cross: Q dari decoder, K, V dari encoder. |
| Transformer vs LLM | Transformer adalah arsitektur; LLM adalah kelas model besar yang umumnya memakai varian decoder-only dari arsitektur ini. |
| Positional encoding vs embedding token | Embedding token mengkodekan *identitas* ("apa"); positional encoding mengkodekan *urutan* ("di mana"). Keduanya dijumlahkan. |
| $d_{\mathrm{model}}$ vs $d_k$ vs $d_{ff}$ | $d_{\mathrm{model}}$: lebar representasi utama (512). $d_k = d_v = d_{\mathrm{model}}/h$: lebar per head (64). $d_{ff}$: lebar lapisan tengah FFN (2048). |
| Causal mask vs padding mask | Causal: mencegah melihat masa depan (decoder). Padding: mengabaikan token pengisi agar tidak berkontribusi (encoder & decoder). |
| Blok encoder vs blok decoder | Encoder: 2 sublayer (self-attn, FFN). Decoder: 3 sublayer (masked self-attn, cross-attn, FFN). |
| Pelatihan paralel vs inferensi autoregresif | Pelatihan decoder memakai teacher forcing + causal mask (paralel); inferensi tetap langkah-demi-langkah. |
| Post-LN vs Pre-LN | Post-LN (asli): $\mathrm{LN}(x+f(x))$. Pre-LN (modern): $x+f(\mathrm{LN}(x))$; lebih stabil untuk model dalam.[^xiong2020] |

---

## 4. Penjelasan Teknis Terperinci

Bagian ini menelusuri arsitektur dari tingkat sistem hingga komponen. Diagram lengkap tersedia di [[#6. Diagram dan Penjelasan Visual|§6]] (Diagram 6.1–6.5) dan dirujuk sepanjang teks.

### 4.1 Peta Besar: Dua Menara dan "Residual Stream"

Transformer asli adalah model **encoder–decoder** untuk seq2seq[^vaswani2017] (Diagram 6.1):

- **Encoder**: tumpukan $N=6$ blok identik. Setiap blok: *multi-head self-attention* → Add & Norm → *position-wise FFN* → Add & Norm. Keluaran encoder akhir disebut **encoder memory**.
- **Decoder**: tumpukan $N=6$ blok identik. Setiap blok: *masked multi-head self-attention* → Add & Norm → *multi-head cross-attention* (membaca encoder memory) → Add & Norm → *FFN* → Add & Norm.
- **Kepala output**: lapisan linear ke vocabulary followed softmax menghasilkan distribusi token berikutnya.

Prinsip desain kunci: dimensi $d_{\mathrm{model}}$ **konstan di seluruh jalur residual**. Setiap sublayer membaca dari dan menulis kembali ke "aliran" representasi berdimensi sama, sehingga blok dapat ditumpuk sedalam apa pun tanpa perubahan bentuk.

### 4.2 Jalur Input: Embedding, Penskalaan, dan Posisi

Pada kedua sisi: token → embedding ($\times \sqrt{d_{\mathrm{model}}}$) → **penjumlahan dengan positional encoding** → dropout ($P_{drop}=0.1$). Penskalaan $\sqrt{d_{\mathrm{model}}}$ menyamakan orde magnitudo embedding dengan sinyal posisi yang bernilai orde 1. Sisi decoder menerima target yang **digeser ke kanan** (*shifted right*) dan diawali token awal (BOS), sehingga posisi $t$ memprediksi token ke-$t$ dengan hanya melihat token $< t$.[^vaswani2017]

### 4.3 Blok Encoder dan Pelacakan Bentuk Tensor

Untuk kalimat $n=10$ token dengan konfigurasi dasar ($d_{\mathrm{model}}=512$, $h=8$, $d_k=d_v=64$, $d_{ff}=2048$):

| Tahap | Bentuk tensor | Keterangan |
|---|---|---|
| Embedding + positional encoding | $(10, 512)$ | satu baris per token |
| Proyeksi $Q, K, V$ per head | $(10, 64)$, sebanyak 8 head | subruang per head |
| Skor $QK^\top$ per head | $(10, 10)$ | interaksi semua pasangan posisi |
| Bobot softmax per head | $(10, 10)$ | tiap baris berjumlah 1 |
| Keluaran per head | $(10, 64)$ | rata-rata terbobot value |
| Concat 8 head | $(10, 512)$ | kembali ke $d_{\mathrm{model}}$ |
| Proyeksi $W^O$ | $(10, 512)$ | pencampuran antar-head |
| FFN lapisan tengah | $(10, 2048)$ | ekspansi $4\times$ |
| Keluaran blok | $(10, 512)$ | siap untuk blok berikutnya |

### 4.4 Anatomi Scaled Dot-Product Attention

Attention dapat dibaca sebagai **pencarian kamus yang dilunakkan** (*soft dictionary lookup*): query "bertanya", key "menjawab seberapa cocok", value "memberi isi". Alih-alih mengambil satu entri, attention mengambil *campuran seluruh entri* sesuai kecocokan. Mekanismenya lima langkah (Diagram 6.2):

1. **Skor**: $S = QK^\top$ — kemiripan setiap query terhadap setiap key.
2. **Penskalaan**: $S/\sqrt{d_k}$ — menjaga varians skor tetap $\approx 1$ agar softmax tidak jenuh (derivasi di §5.2, demonstrasi numerik di §7.2).
3. **Masking (opsional)**: menambahkan $-\infty$ pada posisi terlarang (kausal/padding) sehingga bobotnya menjadi 0 setelah softmax. Implementasi praktis memakai bilangan negatif sangat besar (mis. $-10^9$).
4. **Softmax per baris**: mengubah skor menjadi distribusi bobot; setiap baris berjumlah 1.
5. **Agregasi**: $\text{bobot} \times V$ — keluaran adalah kombinasi konveks dari value.

Seluruh langkah adalah perkalian matriks dan operasi elementwise → **sangat paralel**. Self-attention tanpa positional encoding bersifat *permutation-equivariant*: mengubah urutan token hanya mengubah urutan keluaran secara bersesuaian; model "buta urutan" tanpa injeksi posisi (§4.7).

### 4.5 Multi-Head Attention: Mengapa Banyak "Mata"?

Satu fungsi attention hanya dapat membentuk satu pola pembobotan per query. MHA memproyeksikan $Q,K,V$ ke $h=8$ subruang berdimensi $d_k=d_v=64$, menjalankan attention di tiap subruang secara paralel, lalu menggabungkan (concat + $W^O$) (Diagram 6.3). Motivasi yang dinyatakan penulis: model dapat memperhatikan informasi dari **subruang representasi yang berbeda pada posisi yang berbeda** secara simultan.[^vaswani2017]

Fakta penting: karena $h \cdot d_k = d_{\mathrm{model}}$, **jumlah parameter proyeksi tidak berubah terhadap $h$** (dengan $d_{\mathrm{model}}$ tetap) — menggandakan head hanya membagi subruang lebih halus (lihat Soal 5). Total biaya komputasi MHA juga kurang lebih sama dengan satu attention berdimensi penuh.

### 4.6 Position-wise Feed-Forward Network

Setelah attention "mengumpulkan konteks", FFN "mengolahnya" per token: dua lapisan linear dengan ReLU di tengah, $d_{\mathrm{model}} \to d_{ff}=2048 \to d_{\mathrm{model}}$ (ekspansi $4\times$). Bobotnya **identik untuk semua posisi** (setara dua konvolusi kernel-1), tetapi diterapkan independen per token.[^vaswani2017] Peran konseptual: attention mencampur antar-token secara (hampir) linier terhadap value; FFN menyuntikkan **nonlinieritas dan kapasitas komputasi per-token**. Analisis lanjutan menginterpretasikan baris $W_1$ sebagai "key" dan kolom $W_2$ sebagai "value" dari memori pengetahuan yang dapat diaktifkan — sebuah interpretasi riset, bukan bagian definisi asli.[^geva2021] Varian modern mengganti ReLU dengan GELU atau SwiGLU.

### 4.7 Positional Encoding: Menyuntikkan Urutan

Karena self-attention buta urutan (§4.4), informasi posisi harus diinjeksikan. Transformer asli memakai fungsi sinusoidal deterministik (Persamaan 6–7): dimensi genap memakai $\sin$, dimensi ganjil memakai $\cos$, dengan panjang gelombang membentuk progresi geometrik dari $2\pi$ hingga $\approx 10000 \cdot 2\pi$.[^vaswani2017] Properti kunci:

- **Dimensi rendah berosilasi cepat** (kode posisi halus), **dimensi tinggi berosilasi lambat** (kode posisi kasar) — seperti bit低位/tinggi pada penghitung biner.
- Untuk offset tetap $k$, $\mathrm{PE}(pos+k)$ adalah **transformasi linier** (rotasi per pasangan sin–cos) dari $\mathrm{PE}(pos)$; penulis berhipotesis ini memudahkan model mempelajari attention relatif.
- Penulis juga berhipotesis fungsi ini dapat **mengextrapolasi** ke panjang sekuens yang lebih panjang daripada saat pelatihan; ini hipotesis desain, bukan jaminan empiris universal.

Alternatif: *learned position embedding* (kinerja hampir identik pada eksperimen penulis), dan pendekatan modern seperti **RoPE** (rotary) yang merotasi $Q,K$ langsung di dalam attention.[^su2021]

### 4.8 Blok Decoder: Masked Self-Attention dan Cross-Attention

Decoder memiliki tiga sublayer (Diagram 6.1):

1. **Masked multi-head self-attention** atas target yang sudah dihasilkan. **Causal mask** berbentuk segitiga bawah: posisi $t$ hanya boleh melihat posisi $\le t$. Tanpa mask, saat pelatihan paralel model dapat "mencontek" token target masa depan — pelatihan runtuh dan tidak konsisten dengan inferensi autoregresif (§7.3).
2. **Multi-head cross-attention**: $Q$ dari keluaran sublayer sebelumnya (decoder), $K$ dan $V$ dari **encoder memory** (keluaran encoder lapisan terakhir, dipakai oleh *semua* lapisan decoder). Di sinilah informasi sumber masuk ke pembangkitan target; tidak ada batasan kausal karena seluruh sumber sudah diketahui (hanya padding yang di-mask).
3. **FFN**, identik dengan sisi encoder.

Setiap sublayer dibungkus Add & Norm. Alur inferensi lengkap ditampilkan pada Diagram 6.4.

### 4.9 Kepala Output dan Dua Mode Operasi

Keluaran decoder terakhir $h_t$ diproyeksikan ke vocabulary: $p(y_t \mid y_{<t}, x) = \mathrm{softmax}(h_t W_o + b_o)$. Praktik pengikatan bobot (*weight tying*) — membagi matriks embedding target dengan $W_o$ — menghemat parameter dan meningkatkan kualitas.[^press2017][^vaswani2017]

- **Pelatihan**: *teacher forcing* — seluruh posisi target diproses dalam satu lintasan paralel berkat causal mask; loss cross-entropy dengan *label smoothing* 0.1.
- **Inferensi**: autoregresif — token dihasilkan satu per satu (Transformer asli memakai *beam search* lebar 4, penalti panjang $\alpha=0.6$); implementasi modern menyimpan **KV-cache** agar key/value token lampau tidak dihitung ulang.

> [!note] Catatan Pelatihan Transformer Asli
> Optimizer Adam ($\beta_1=0.9$, $\beta_2=0.98$), *learning rate* naik linear selama 4000 langkah pertama (*warmup*) lalu turun proporsional terhadap invers akar nomor langkah; dropout 0.1 pada keluaran sublayer (sebelum Add & Norm) dan pada penjumlahan embedding+PE. Model dasar: 100 ribu langkah ($\approx$12 jam, 8 GPU P100); model besar: 300 ribu langkah ($\approx$3.5 hari).[^vaswani2017]

### 4.10 Residual Connection dan Layer Normalization

**Residual** $x + f(x)$ menyediakan jalur identitas bagi gradien — prasyarat melatih tumpukan dalam.[^he2016] **LayerNorm** menstandarkan aktivasi *per token* sepanjang dimensi fitur (bukan antar-batch seperti BatchNorm), sehingga tidak bergantung pada ukuran batch maupun panjang sekuens — cocok untuk data sekuens.[^ba2016]

Transformer asli memakai **Post-LN**: $\mathrm{LN}(x + f(x))$. Praktik modern umumnya memakai **Pre-LN**: $x + f(\mathrm{LN}(x))$, yang menstabilkan gradien sejak awal pelatihan dan meniadakan kebutuhan *warmup* yang rumit (Diagram 6.5).[^xiong2020]

### 4.11 Kompleksitas Komputasi

Perbandingan dari makalah asli ($n$ = panjang sekuens, $d$ = dimensi representasi, $k$ = lebar kernel konvolusi):[^vaswani2017]

| Jenis lapisan | Kompleksitas per lapisan | Operasi sekuensial | Panjang jalur maksimum |
|---|---|---|---|
| Self-Attention | $O(n^2 \cdot d)$ | $O(1)$ | $O(1)$ |
| Recurrent | $O(n \cdot d^2)$ | $O(n)$ | $O(n)$ |
| Convolutional | $O(k \cdot n \cdot d^2)$ | $O(1)$ | $O(\log_k n)$ (dilated, bertumpuk) |

Implikasi kuantitatif (dengan $d=512$): untuk $n=100$, self-attention $\approx 5.12$ juta operasi vs recurrent $\approx 26.21$ juta; keduanya setara saat $n=d=512$; untuk $n=1000$, self-attention menjadi lebih mahal ($512$ juta vs $262$ juta). **Titik silang terjadi di $n \approx d$**: attention menang untuk sekuens pendek–sedang, tetapi biaya **kuadratik** $n^2$ (komputasi dan memori matriks skor per head) menjadi kendala konteks sangat panjang. Riset efisiensi seperti FlashAttention mengurangi biaya memori/IO tanpa mengubah hasil matematis attention.[^dao2022]

### 4.12 Varian Arsitektur

| Varian | Blok yang dipakai | Contoh | Ciri khas |
|---|---|---|---|
| Encoder-only | encoder (self-attn dua arah) | BERT: 12 lapis, $d=768$, $h=12$[^devlin2019] | pemahaman teks, klasifikasi; pra-latih *masked language modeling* |
| Decoder-only | decoder tanpa cross-attention | GPT-3: 96 lapis, $d=12288$, $h=96$, 175B parameter[^brown2020] | pembangkitan autoregresif; LLM modern |
| Encoder–decoder | keduanya | Transformer asli; T5[^raffel2020] | pemetaan sekuens-ke-sekuens (terjemahan, peringkasan) |

Decoder-only menghapus cross-attention karena tidak ada encoder; self-attention-nya tetap masked-kausal.

### 4.13 Asumsi, Kelebihan, dan Keterbatasan

> [!summary] Neraca Desain Transformer
> **Asumsi:** (i) relevansi antarposisi dapat dimodelkan lewat kemiripan pasangan query–key; (ii) urutan diinjeksikan secara eksternal; (iii) tersedia data dan komputasi memadai.
> **Kelebihan:** paralelisme penuh saat pelatihan; jalur gradien $O(1)$; skalabilitas terbukti hingga ratusan miliar parameter; modular dan lintas-domain.
> **Keterbatasan:** biaya dan memori kuadratik terhadap $n$; tanpa bias urutan bawaan; inferensi autoregresif tetap sekuensial per token; kebutuhan data/komputasi besar; bobot attention tidak otomatis merupakan penjelasan kausal perilaku model.

### 4.14 Aplikasi Praktis

Terjemahan mesin (pencetus awal)[^vaswani2017]; model bahasa besar dan asisten percakapan[^brown2020]; pemahaman teks dan pencarian semantik[^devlin2019]; kerangka teks-ke-teks terpadu[^raffel2020]; visi komputer — ViT memotong citra $224\times224$ menjadi $14\times14=196$ patch berukuran $16\times16$ dan memperlakukannya sebagai sekuens token[^dosovitskiy2021]; pengenalan ucapan (Whisper: encoder atas log-Mel spectrogram, decoder teks autoregresif)[^radford2023]; prediksi struktur protein (Evoformer pada AlphaFold2)[^jumper2021].

---

## 5. Formulasi Matematis dan Persamaan

Setiap persamaan disajikan dengan: makna simbol, cara membaca verbal, intuisi, syarat keberlakuan, dan perannya. Tabel simbol konsolidasi tersedia di §5.8.

### 5.1 Softmax

$$
\mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}} \tag{1}
$$

- **Simbol:** $z \in \mathbb{R}^K$ vektor skor; $K$ jumlah elemen; $i$ indeks elemen.
- **Cara membaca:** "softmax elemen ke-$i$ sama dengan $e$ pangkat $z_i$ dibagi jumlah $e$ pangkat $z_j$ untuk semua $j$."
- **Intuisi:** kompetisi eksponensial — selisih skor diterjemahkan menjadi rasio probabilitas; skor tertinggi mendominasi, tetapi semua elemen tetap mendapat massa positif.
- **Syarat berlaku:** $z$ riil berhingga; untuk stabilitas numerik dihitung sebagai $e^{z_i - \max_j z_j}$ (hasil identik).
- **Peran:** menormalisasi skor attention menjadi bobot (§5.2) dan logits menjadi distribusi token (§5.7).

### 5.2 Scaled Dot-Product Attention

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V \tag{2}
$$

- **Simbol:** $Q \in \mathbb{R}^{n \times d_k}$ (query), $K \in \mathbb{R}^{m \times d_k}$ (key), $V \in \mathbb{R}^{m \times d_v}$ (value); $n$ jumlah query, $m$ jumlah pasangan key–value; $d_k, d_v$ dimensi key dan value; softmax diterapkan **per baris**; keluaran $\in \mathbb{R}^{n \times d_v}$.
- **Cara membaca:** "Attention dari Q, K, V sama dengan softmax dari Q kali K-transpose dibagi akar $d_k$, dikalikan V."
- **Intuisi:** baris ke-$i$ dari $QK^\top$ mengukur kecocokan query $i$ terhadap semua key; softmax mengubahnya menjadi distribusi; perkalian dengan $V$ mengambil rata-rata terbobot value — *soft lookup*.
- **Mengapa $\sqrt{d_k}$?** Jika komponen $q$ dan $k$ independen dengan mean 0 dan varians 1, maka $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ memiliki mean 0 dan $\mathrm{Var}(q \cdot k) = d_k$. Untuk $d_k=64$, standar deviasi skor $\approx 8$: softmax terdorong ke daerah jenuh yang gradiennya sangat kecil. Membagi dengan $\sqrt{d_k}$ mengembalikan varians ke 1.[^vaswani2017] (Asumsi idealisasi ini dihampiri dalam praktik berkat normalisasi aktivasi.)
- **Syarat berlaku:** dimensi key pada $Q$ dan $K$ harus sama ($d_k$); jumlah baris $K$ dan $V$ harus sama ($m$); masking (bila ada) diterapkan pada skor sebelum softmax.
- **Peran:** satu-satunya mekanisme pertukaran informasi antarposisi di seluruh arsitektur.

### 5.3 Multi-Head Attention

$$
\mathrm{head}_i = \mathrm{Attention}\!\left(QW_i^Q,\; KW_i^K,\; VW_i^V\right) \tag{3}
$$

$$
\mathrm{MultiHead}(Q,K,V) = \mathrm{Concat}(\mathrm{head}_1, \dots, \mathrm{head}_h)\, W^O \tag{4}
$$

- **Simbol:** $W_i^Q, W_i^K \in \mathbb{R}^{d_{\mathrm{model}} \times d_k}$, $W_i^V \in \mathbb{R}^{d_{\mathrm{model}} \times d_v}$, $W^O \in \mathbb{R}^{h d_v \times d_{\mathrm{model}}}$; $h$ jumlah head. Konfigurasi dasar: $h=8$, $d_k=d_v=d_{\mathrm{model}}/h=64$.
- **Cara membaca:** "head ke-$i$ adalah attention dari Q, K, V yang masing-masing diproyeksikan oleh matriks milik head itu; MultiHead adalah concatenation seluruh head dikalikan W-O."
- **Intuisi:** setiap head memiliki "kacamata" (proyeksi) sendiri sehingga dapat menangkap jenis relasi berbeda secara simultan; $W^O$ mencampur kembali temuan antar-head.
- **Syarat berlaku:** $h d_v$ harus cocok dengan lebar concat; praktik standar menetapkan $d_k=d_v=d_{\mathrm{model}}/h$ agar jumlah parameter dan biaya komputasi $\approx$ setara attention tunggal berdimensi penuh.
- **Peran:** dipakai tiga kali per langkah decoder (masked self, cross) dan sekali per blok encoder (self), dengan sumber $Q,K,V$ berbeda (§4.8).

### 5.4 Position-wise Feed-Forward Network

$$
\mathrm{FFN}(x) = \max(0,\; xW_1 + b_1)\, W_2 + b_2 \tag{5}
$$

- **Simbol:** $x \in \mathbb{R}^{d_{\mathrm{model}}}$ representasi satu posisi; $W_1 \in \mathbb{R}^{d_{\mathrm{model}} \times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff} \times d_{\mathrm{model}}}$; $b_1, b_2$ bias; $\max(0,\cdot)$ adalah ReLU elementwise; $d_{ff}=2048$.
- **Cara membaca:** "FFN dari x sama dengan ReLU dari x W-satu plus b-satu, dikalikan W-dua lalu ditambah b-dua."
- **Intuisi:** "berpikir sendiri" per token setelah "berdiskusi" lewat attention; ekspansi $4\times$ memberi ruang komputasi, proyeksi balik menjaga lebar residual stream.
- **Syarat berlaku:** diterapkan identik dan independen per posisi; nonlinieritas wajib ada agar tumpukan tidak terdegenerasi menjadi transformasi linier.
- **Peran:** sumber utama nonlinieritas dan kapasitas per-token; interpretasi memori key–value dibahas di §4.6.[^geva2021]

### 5.5 Positional Encoding Sinusoidal

$$
\mathrm{PE}(pos, 2i) = \sin\!\left(\frac{pos}{10000^{2i/d_{\mathrm{model}}}}\right) \tag{6}
$$

$$
\mathrm{PE}(pos, 2i+1) = \cos\!\left(\frac{pos}{10000^{2i/d_{\mathrm{model}}}}\right) \tag{7}
$$

- **Simbol:** $pos \in \{0, 1, \dots, n-1\}$ indeks posisi; $i \in \{0, \dots, d_{\mathrm{model}}/2 - 1\}$ indeks pasangan dimensi; $10000$ konstanta basis yang menentukan rentang panjang gelombang $\lambda_i = 2\pi \cdot 10000^{2i/d_{\mathrm{model}}}$ (dari $2\pi$ hingga $\approx 10000 \cdot 2\pi$).
- **Cara membaca:** "PE pada posisi pos dan dimensi genap $2i$ adalah sinus dari pos dibagi sepuluh ribu pangkat dua-i per d-model; dimensi ganjilnya memakai kosinus dengan argumen yang sama."
- **Intuisi:** jam dengan banyak jarum berkecepatan berbeda — jarum cepat (dimensi rendah) membedakan posisi berdekatan, jarum lambat (dimensi tinggi) membedakan wilayah posisi. Pasangan sin–cos membuat pergeseran posisi menjadi rotasi linier (§4.7).
- **Syarat berlaku:** $d_{\mathrm{model}}$ genap; nilai PE dijumlahkan ke embedding (setelah penskalaan $\sqrt{d_{\mathrm{model}}}$); deterministik, tanpa parameter yang dilatih.
- **Peran:** satu-satunya sumber informasi urutan pada arsitektur asli; tanpanya model permutation-equivariant.

### 5.6 Layer Normalization dan Pembungkus Residual

$$
\mathrm{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta, \qquad \mu = \frac{1}{d}\sum_{i=1}^{d} x_i, \qquad \sigma^2 = \frac{1}{d}\sum_{i=1}^{d} (x_i - \mu)^2 \tag{8}
$$

- **Simbol:** $x \in \mathbb{R}^{d}$ aktivasi satu token ($d=d_{\mathrm{model}}$); $\mu, \sigma^2$ mean dan varians **sepanjang fitur token itu**; $\gamma, \beta \in \mathbb{R}^{d}$ parameter affine yang dilatih; $\odot$ perkalian elementwise; $\varepsilon$ konstanta kecil (umumnya $10^{-5}$) pencegah pembagian nol.
- **Cara membaca:** "LN dari x adalah gamma kali (x minus mu) dibagi akar (sigma kuadrat plus epsilon), ditambah beta."
- **Intuisi:** mengembalikan setiap token ke skala standar tanpa mencampur statistik antar-sampel — stabil untuk sekuens panjang variabel dan batch kecil.[^ba2016]
- **Syarat berlaku:** statistik dihitung per posisi, bukan per batch; $\gamma, \beta$ memungkinkan jaringan memulihkan skala bila diperlukan.

Pembungkus sublayer — **Post-LN** (asli) dan **Pre-LN** (modern):

$$
\mathrm{PostLN}(x) = \mathrm{LN}\big(x + \mathrm{Dropout}(\mathrm{Sublayer}(x))\big) \tag{9}
$$

$$
\mathrm{PreLN}(x) = x + \mathrm{Dropout}\big(\mathrm{Sublayer}(\mathrm{LN}(x))\big) \tag{10}
$$

- **Cara membaca:** (9) "normalisasi lapisan dari x plus dropout keluaran sublayer"; (10) "x plus dropout keluaran sublayer yang inputnya sudah dinormalisasi".
- **Intuisi & peran:** residual menjaga jalur gradien tetap pendek dan identitas; LN mengontrol skala aktivasi. Pre-LN menaruh normalisasi *di dalam* cabang sehingga jalur residual benar-benar bersih — gradien lebih stabil pada model dalam.[^xiong2020] Dropout ($P=0.1$) diterapkan pada keluaran sublayer sebelum penjumlahan.[^vaswani2017]
- **Syarat berlaku:** dimensi keluaran sublayer harus sama dengan $x$ (invarian $d_{\mathrm{model}}$).

### 5.7 Kepala Output dan Loss Pelatihan

$$
p(y_t \mid y_{<t}, x) = \mathrm{softmax}(h_t W_o + b_o) \tag{11}
$$

$$
\mathcal{L} = -\sum_{t=1}^{T} \log p\!\left(y_t^{*} \mid y_{<t}^{*},\, x\right) \tag{12}
$$

- **Simbol:** $h_t \in \mathbb{R}^{d_{\mathrm{model}}}$ keluaran decoder posisi $t$; $W_o \in \mathbb{R}^{d_{\mathrm{model}} \times |V|}$, $b_o \in \mathbb{R}^{|V|}$; $y_t^{*}$ token target benar; $T$ panjang target; $y_{<t}^{*}$ prefix target benar (teacher forcing).
- **Cara membaca:** (11) "probabilitas token ke-t diberikan token-token sebelumnya dan sumber, adalah softmax dari h-t kali W-o plus b-o"; (12) "loss adalah minus jumlah log-probabilitas token target benar di semua posisi".
- **Intuisi:** (11) mengubah representasi menjadi distribusi atas vocabulary; (12) menghukum kecilnya probabilitas yang diberikan pada token benar (*maximum likelihood*).
- **Syarat berlaku:** (12) adalah cross-entropy murni; Transformer asli menambahkan *label smoothing* 0.1 yang mengganti target one-hot dengan distribusi yang dilunakkan.[^vaswani2017] Inferensi tidak memakai teacher forcing — prefix adalah keluaran model sendiri.
- **Peran:** antarmuka probabilistik antara arsitektur dan tugas pembangkitan.

### 5.8 Tabel Simbol Konsolidasi

| Simbol | Makna | Nilai dasar (base model) |
|---|---|---|
| $n$ ($m$) | panjang sekuens query (key/value) | variabel |
| $d_{\mathrm{model}}$ | lebar representasi utama / residual stream | 512 |
| $h$ | jumlah attention head | 8 |
| $d_k, d_v$ | dimensi key/query dan value per head | 64, 64 |
| $d_{ff}$ | lebar lapisan tengah FFN | 2048 |
| $N$ | jumlah blok encoder dan decoder | 6, 6 |
| $Q, K, V$ | matriks query, key, value | — |
| $W_i^Q, W_i^K, W_i^V$ | proyeksi per head | $512 \times 64$ |
| $W^O$ | proyeksi keluaran MHA | $512 \times 512$ |
| $W_1, b_1, W_2, b_2$ | parameter FFN | $512\times2048$, $2048\times512$ |
| $pos, i$ | indeks posisi; indeks pasangan dimensi PE | — |
| $\gamma, \beta, \varepsilon$ | parameter LN; konstanta stabilitas | $\varepsilon = 10^{-5}$ (umum) |
| $P_{drop}$ | probabilitas dropout | 0.1 |
| $h_t$ | keluaran decoder posisi $t$ | $\in \mathbb{R}^{512}$ |
| $W_o, b_o$ | proyeksi ke vocabulary | $512 \times \lvert V \rvert$ |
| $\lvert V \rvert$ | ukuran vocabulary | $\approx 37000$ (BPE bersama) |
| $T, y_t^{*}$ | panjang target; token target benar | — |

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Diagram Arsitektur Lengkap

Rekonstruksi Figure 1 makalah asli[^vaswani2017] dalam Mermaid:

```mermaid
flowchart TB
    subgraph SIN["Sisi Encoder - Input"]
        A1["Token sumber (ID)"] --> A2["Input Embedding"]
        A2 --> A3["Skalasi x sqrt(d_model)"]
        A3 --> A4(("+"))
        A5["Positional Encoding"] --> A4
    end
    subgraph ENC["Encoder - N = 6 blok identik"]
        B1["Multi-Head Self-Attention"] --> B2["Add & Norm"]
        B2 --> B3["Position-wise Feed-Forward"]
        B3 --> B4["Add & Norm"]
    end
    subgraph DIN["Sisi Decoder - Input"]
        C1["Token target (shifted right)"] --> C2["Output Embedding"]
        C2 --> C3["Skalasi x sqrt(d_model)"]
        C3 --> C4(("+"))
        C5["Positional Encoding"] --> C4
    end
    subgraph DEC["Decoder - N = 6 blok identik"]
        D1["Masked Multi-Head Self-Attention"] --> D2["Add & Norm"]
        D2 --> D3["Multi-Head Cross-Attention"]
        D3 --> D4["Add & Norm"]
        D4 --> D5["Position-wise Feed-Forward"]
        D5 --> D6["Add & Norm"]
    end
    A4 --> B1
    B4 -->|"Encoder memory: K dan V"| D3
    C4 --> D1
    D6 --> E1["Linear: proyeksi ke vocabulary"]
    E1 --> E2["Softmax"]
    E2 --> E3["Probabilitas token berikutnya"]
```

**Penjelasan.** Dua menara berdiri sejajar. Sisi kiri (encoder) membaca seluruh sumber secara paralel dan menghasilkan *encoder memory*; satu-satunya jembatan antar-menara adalah panah menuju **cross-attention** decoder — di sanalah $K$ dan $V$ lintas-menara dipakai, sementara $Q$ tetap dari dalam decoder. Setiap kotak "Add & Norm" menyembunyikan koneksi residual dari input sublayer ke outputnya (detail di Diagram 6.5). Perhatikan simetri: kedua sisi memakai embedding + positional encoding yang identik strukturnya.

### 6.2 Diagram Alur Scaled Dot-Product Attention

```mermaid
flowchart LR
    Q["Q (queries)"] --> M1["MatMul: Q K-transpose"]
    K["K (keys)"] --> M1
    M1 --> S["Scale: bagi sqrt(d_k)"]
    S --> MK["Mask (opsional): isi -inf"]
    MK --> SM["Softmax per baris"]
    SM --> M2["MatMul: bobot x V"]
    V["V (values)"] --> M2
    M2 --> O["Keluaran attention"]
```

**Penjelasan.** Pipeline lima tahap sesuai §4.4. Dua MatMul adalah pusat biaya komputasi: yang pertama menghasilkan matriks skor $n \times m$ (sumber biaya kuadratik), yang kedua mengagregasi value. Kotak "Mask" bersifat opsional — aktif pada decoder self-attention (kausal) dan pada padding; nonaktif pada encoder self-attention penuh dan cross-attention.

### 6.3 Diagram Multi-Head Attention

```mermaid
flowchart TB
    X["Input (n x d_model)"] --> P1["Proyeksi linear head 1"]
    X --> P2["Proyeksi linear head 2"]
    X --> Ph["Proyeksi linear head h"]
    P1 --> H1["Scaled Dot-Product Attention head 1"]
    P2 --> H2["Scaled Dot-Product Attention head 2"]
    Ph --> Hh["Scaled Dot-Product Attention head h"]
    H1 --> C["Concat (n x h*d_v)"]
    H2 --> C
    Hh --> C
    C --> WO["Proyeksi linear W-O"]
    WO --> Y["Keluaran (n x d_model)"]
```

**Penjelasan.** Setiap head menerima proyeksi $Q, K, V$ versinya sendiri (tiga matriks per head, digabung dalam satu kotak demi keringkasan) dan menjalankan Diagram 6.2 secara independen — inilah sumber paralelisme antar-head. Concat menyambung keluaran $h$ head sepanjang dimensi fitur; $W^O$ mencampurkannya kembali ke $d_{\mathrm{model}}$. Dengan $h d_v = d_{\mathrm{model}}$, bentuk keluaran sama dengan bentuk input (invarian residual stream).

### 6.4 Diagram Urutan Inferensi Autoregresif

```mermaid
sequenceDiagram
    autonumber
    participant U as Pengguna
    participant E as Encoder
    participant D as Decoder
    participant H as Linear + Softmax
    U->>E: Teks sumber (token)
    E->>E: Proses semua token paralel (N lapis)
    E->>D: Encoder memory untuk K dan V cross-attention
    U->>D: Token awal (BOS)
    loop Berulang hingga token EOS
        D->>H: Hidden state posisi terakhir
        H-->>D: Distribusi probabilitas dan token terpilih
        D->>D: Token baru ditambahkan ke input decoder
    end
    D-->>U: Teks target lengkap
```

**Penjelasan.** Encoder berjalan **sekali** untuk seluruh sumber; decoder berjalan **berulang**, satu token per iterasi. Kontras ini menegaskan poin §4.13: paralelisme Transformer berlaku penuh saat pelatihan (teacher forcing), sedangkan inferensi pembangkitan tetap sekuensial per token — KV-cache memitigasi komputasi ulang, bukan menghapus sifat sekuensialnya.

### 6.5 Diagram Post-LN vs Pre-LN

```mermaid
flowchart LR
    subgraph POST["Post-LN (Transformer asli, 2017)"]
        X1["x"] --> SL1["Sublayer"]
        SL1 --> ADD1(("+"))
        X1 --> ADD1
        ADD1 --> LN1["LayerNorm"]
        LN1 --> O1["Keluaran"]
    end
    subgraph PRE["Pre-LN (praktik modern)"]
        X2["x"] --> LN2["LayerNorm"]
        LN2 --> SL2["Sublayer"]
        SL2 --> ADD2(("+"))
        X2 --> ADD2
        ADD2 --> O2["Keluaran"]
    end
```

**Penjelasan.** Panah dari $x$ langsung ke simpul "+" adalah **koneksi residual**. Pada Post-LN, normalisasi berada *di jalur utama* sehingga gradien harus melewatinya di setiap blok; pada Pre-LN, jalur utama adalah penjumlahan murni dan normalisasi hanya memengaruhi cabang sublayer — gradien mengalir lebih bersih, pelatihan model dalam lebih stabil.[^xiong2020] Dropout pada keluaran sublayer (Persamaan 9–10) dihilangkan dari diagram demi keterbacaan.

---

## 7. Contoh Numerik dan Ilustrasi Praktis

> [!example] Konvensi Contoh
> Semua angka dapat direproduksi dengan kalkulator/NumPy; pembulatan 4–5 desimal. Contoh memakai proyeksi identitas ($Q=K=V=X$) agar aritmetika dapat diikuti manual — model nyata memakai proyeksi terlatih. Dimensi batch diabaikan.

### 7.1 Scaled Dot-Product Attention Langkah demi Langkah

Misalkan tiga token dengan representasi (sekaligus $Q=K=V$):

$$
X = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}, \qquad d_k = 2
$$

**Langkah 1 — Skor $S = QK^\top$.** Elemen $S_{ij}$ adalah dot product token $i$ dengan token $j$:

| | ke token 1 | ke token 2 | ke token 3 |
|---|---|---|---|
| **token 1** | 1 | 0 | 1 |
| **token 2** | 0 | 1 | 1 |
| **token 3** | 1 | 1 | 2 |

**Langkah 2 — Penskalaan** dengan $\sqrt{d_k} = \sqrt{2} \approx 1.41421$:

$$
S/\sqrt{2} = \begin{bmatrix} 0.70711 & 0 & 0.70711 \\ 0 & 0.70711 & 0.70711 \\ 0.70711 & 0.70711 & 1.41421 \end{bmatrix}
$$

**Langkah 3 — Softmax per baris.** Eksponensialkan, lalu normalisasi. Untuk baris 1: $e^{0.70711}=2.02811$, $e^{0}=1$, $e^{0.70711}=2.02811$; jumlah $=5.05622$; bobot $=(2.02811/5.05622,\; 1/5.05622,\; 2.02811/5.05622)$. Hasil seluruh baris:

$$
A = \begin{bmatrix} 0.40111 & 0.19778 & 0.40111 \\ 0.19778 & 0.40111 & 0.40111 \\ 0.24826 & 0.24826 & 0.50349 \end{bmatrix}
$$

(Verifikasi: setiap baris berjumlah 1.)

**Langkah 4 — Agregasi $O = AV$.** Baris 1: $0.40111\,[1,0] + 0.19778\,[0,1] + 0.40111\,[1,1] = [0.80222,\; 0.59889]$. Seluruh keluaran:

$$
O = \begin{bmatrix} 0.80222 & 0.59889 \\ 0.59889 & 0.80222 \\ 0.75174 & 0.75174 \end{bmatrix}
$$

**Interpretasi.** Token 3 ($[1,1]$) paling mirip dengan dirinya sendiri (skor 2), sehingga bobot self-attention-nya tertinggi (0.50349). Token 1 dan 2 simetris: masing-masing memberi bobot sama pada dirinya dan token 3 (0.40111) karena dot product-nya sama. Setiap keluaran adalah **kombinasi konveks** value — representasi baru yang "sadar konteks".

### 7.2 Mengapa Penskalaan $1/\sqrt{d_k}$ Penting

Dengan $d_k=64$, standar deviasi skor mentah $\approx \sqrt{64}=8$. Ambil skor yang realistis secara statistik, $z=[8, 0, -8]$:

| | $z_1=8$ | $z_2=0$ | $z_3=-8$ |
|---|---|---|---|
| Tanpa penskalaan | **0.99966** | 0.00034 | $\approx 1.1\times10^{-7}$ |
| Setelah dibagi $\sqrt{64}=8$ (menjadi $[1,0,-1]$) | 0.66524 | 0.24473 | 0.09003 |

Tanpa penskalaan, distribusi nyaris one-hot: gradien softmax (orde $p(1-p)$) untuk elemen dominan $\approx 0.00034$, versus $\approx 0.2227$ setelah penskalaan — **ratusan kali lebih besar**. Penskalaan mencegah softmax masuk daerah jenuh dan menjaga gradien tetap hidup.[^vaswani2017]

### 7.3 Causal Masking pada Contoh yang Sama

Terapkan mask segitiga atas ($-\infty$) pada matriks skor terskala §7.1:

$$
S_{\text{masked}} = \begin{bmatrix} 0.70711 & -\infty & -\infty \\ 0 & 0.70711 & -\infty \\ 0.70711 & 0.70711 & 1.41421 \end{bmatrix}
\;\Rightarrow\;
A_{\text{masked}} = \begin{bmatrix} 1 & 0 & 0 \\ 0.33024 & 0.66976 & 0 \\ 0.24826 & 0.24826 & 0.50349 \end{bmatrix}
$$

Baris 1: hanya posisi 1 terlihat → bobot $[1,0,0]$, keluaran $[1,0]$. Baris 2: softmax atas dua elemen ($e^0=1$, $e^{0.70711}=2.02811$, jumlah 3.02811) → $[0.33024, 0.66976, 0]$, keluaran $[0.33024, 0.66976]$. Baris 3 tidak berubah. **Interpretasi:** posisi $t$ hanya merangkum informasi $\le t$ — persis kondisi inferensi autoregresif, sehingga pelatihan paralel tetap konsisten dengan pemakaian nyata.

### 7.4 Positional Encoding untuk $d_{\mathrm{model}}=4$

Dengan $d_{\mathrm{model}}=4$: pasangan $i=0$ berargumen $pos/10000^{0}=pos$; pasangan $i=1$ berargumen $pos/10000^{2/4}=pos/100$:

| $pos$ | $\sin(pos)$ | $\cos(pos)$ | $\sin(pos/100)$ | $\cos(pos/100)$ |
|---|---|---|---|---|
| 0 | 0.00000 | 1.00000 | 0.00000 | 1.00000 |
| 1 | 0.84147 | 0.54030 | 0.01000 | 0.99995 |
| 2 | 0.90930 | −0.41615 | 0.02000 | 0.99980 |
| 3 | 0.14112 | −0.98999 | 0.03000 | 0.99955 |

**Interpretasi.** Dua dimensi pertama berubah cepat antar posisi (kode halus); dua dimensi terakhir nyaris konstan untuk posisi berdekatan (kode kasar yang baru berubah pada skala ratusan token). Setiap posisi mendapat "sidik jari" unik; jarak antar-PE merefleksikan kedekatan posisi.

### 7.5 Layer Normalization Numerik

Ambil aktivasi satu token $x=[1,2,3,4]$, $\gamma=1$, $\beta=0$, $\varepsilon=10^{-5}$:

1. $\mu = (1+2+3+4)/4 = 2.5$
2. $\sigma^2 = \big((1{-}2.5)^2+(2{-}2.5)^2+(3{-}2.5)^2+(4{-}2.5)^2\big)/4 = (2.25+0.25+0.25+2.25)/4 = 1.25$
3. $\sqrt{\sigma^2+\varepsilon} = \sqrt{1.25001} \approx 1.11804$
4. $\mathrm{LN}(x) = (x-2.5)/1.11804 = [-1.34164,\; -0.44721,\; 0.44721,\; 1.34164]$

Keluaran ber-mean $\approx 0$ dan ber-varians $\approx 1$ — skala aktivasi distandarkan **per token**, tanpa menyentuh token lain.

### 7.6 Dimensi dan Jumlah Parameter Model Dasar

Dengan $d_{\mathrm{model}}=512$, $h=8$, $d_{ff}=2048$ (bias dihitung terpisah):

| Komponen | Perhitungan | Parameter |
|---|---|---|
| Proyeksi MHA ($W^Q, W^K, W^V, W^O$) | $4 \times 512 \times 512$ | 1,048,576 (+2,048 bias → 1,050,624) |
| FFN | $512{\times}2048 + 2048{\times}512$ | 2,097,152 (+2,560 bias → 2,099,712) |
| Satu LayerNorm ($\gamma, \beta$) | $2 \times 512$ | 1,024 |
| **Satu blok encoder** | MHA + FFN + 2 LN | **3,152,384** |
| **Satu blok decoder** | 2 MHA + FFN + 3 LN | **4,204,032** |
| 6 encoder + 6 decoder | $6(3{,}152{,}384) + 6(4{,}204{,}032)$ | 44,138,496 |
| Embedding bersama (vocab 37k) | $37000 \times 512$ | 18,944,000 |

Estimasi total kita $\approx 63.1$ juta; makalah melaporkan $\approx 65$ juta parameter untuk model dasar — selisih kecil wajar karena penyederhanaan asumsi (ukuran vocabulary persis, rincian bias, dan konfigurasi ikat-bobot).[^vaswani2017] Pelajaran penting: **FFN menyumbang $\approx 2/3$ parameter tiap blok**, dan attention decoder ganda (self + cross) membuat sisi decoder lebih berat.

---

## 8. Ringkasan dan Poin Kunci

Transformer menyelesaikan dilema lama pemodelan sekuens — **dependensi jarak jauh vs paralelisme** — dengan mengganti recurrence oleh self-attention: setiap pasangan posisi berinteraksi langsung ($O(1)$ panjang jalur) dan seluruh posisi dihitung serentak ($O(1)$ operasi sekuensial per lapisan). Konsekuensi desainnya berantai: attention buta urutan → perlu **positional encoding**; softmax rentan jenuh → perlu **penskalaan $1/\sqrt{d_k}$**; satu pola pembobotan tidak cukup → **multi-head**; pencampuran antar-token perlu diimbangi komputasi per-token → **FFN**; tumpukan dalam perlu gradien bersih dan skala stabil → **residual + LayerNorm**; pelatihan paralel decoder tidak boleh mencontek masa depan → **causal mask**; informasi sumber masuk ke decoder → **cross-attention**.

**Poin kunci yang wajib diingat:**

1. Attention = *soft dictionary lookup*: $\mathrm{softmax}(QK^\top/\sqrt{d_k})V$; setiap baris bobot adalah distribusi probabilitas.
2. Self-attention: Q, K, V dari sekuens sama; cross-attention: Q dari decoder, K/V dari encoder memory.
3. Multi-head = $h$ attention paralel pada subruang $d_k=d_{\mathrm{model}}/h$; jumlah parameter tidak bergantung pada $h$.
4. FFN bekerja identik-independen per posisi, ekspansi $4\times$, sumber nonlinieritas utama.
5. Positional encoding menyuntikkan urutan; dimensi rendah = kode halus, dimensi tinggi = kode kasar.
6. Causal mask membuat pelatihan paralel konsisten dengan inferensi autoregresif.
7. Residual stream berdimensi konstan $d_{\mathrm{model}}$ adalah "tulang punggung" yang memungkinkan penumpukan blok.
8. Biaya attention kuadratik terhadap panjang sekuens; unggul saat $n \lesssim d$, menantang saat konteks sangat panjang.
9. Tiga varian: encoder-only (pemahaman), decoder-only (pembangkitan), encoder–decoder (seq2seq).
10. Konfigurasi dasar: $N=6$, $d_{\mathrm{model}}=512$, $h=8$, $d_k=d_v=64$, $d_{ff}=2048$, $P_{drop}=0.1$.

**Uji pemahaman struktural — apa yang terjadi bila satu komponen dihilangkan?**

| Komponen dihilangkan | Akibat |
|---|---|
| Positional encoding | model buta urutan (permutation-equivariant) |
| Penskalaan $1/\sqrt{d_k}$ | softmax jenuh, gradien sangat kecil (§7.2) |
| Causal mask | kebocoran token masa depan saat pelatihan; inferensi rusak |
| Residual connection | gradien sulit mengalir; tumpukan dalam tidak stabil |
| FFN | blok kehilangan transformasi nonlinier per-token |

Materi lanjutan dalam bab ini: [Scaled Dot-Product Attention](scaled-dot-product-attention.md), [Multi-Head Attention](multi-head-attention.md), [Positional Encoding](positional-encoding.md), [Masking dan Autoregressive Decoding](masking-dan-autoregressive-decoding.md).

---

## 9. Quick Reference Card (Cheatsheet)

**Defisi inti** — Transformer: arsitektur sekuens berbasis attention tanpa recurrence/konvolusi. Self-attention: Q, K, V dari sekuens sama. Cross-attention: Q decoder, K/V encoder. MHA: $h$ attention paralel + concat + $W^O$. PE: injeksi urutan. FFN: MLP per-posisi. Add & Norm: residual + LayerNorm.

**Persamaan kunci**

| Nama | Rumus |
|---|---|
| Attention | $\mathrm{softmax}(QK^\top/\sqrt{d_k})\,V$ |
| Multi-head | $\mathrm{Concat}(\mathrm{head}_1..\mathrm{head}_h)W^O$; $\mathrm{head}_i=\mathrm{Attention}(QW_i^Q, KW_i^K, VW_i^V)$ |
| FFN | $\max(0, xW_1+b_1)W_2+b_2$ |
| PE | $\sin/\cos\big(pos/10000^{2i/d_{\mathrm{model}}}\big)$ |
| LayerNorm | $\gamma \odot (x-\mu)/\sqrt{\sigma^2+\varepsilon} + \beta$ |
| Sublayer | Post-LN: $\mathrm{LN}(x+f(x))$; Pre-LN: $x+f(\mathrm{LN}(x))$ |
| Output | $\mathrm{softmax}(h_t W_o + b_o)$ |

**Simbol & hyperparameter dasar**

| Simbol | Makna | Base |
|---|---|---|
| $N$ | blok encoder/decoder | 6 / 6 |
| $d_{\mathrm{model}}$ | lebar residual stream | 512 |
| $h$ | head | 8 |
| $d_k=d_v$ | dimensi per head | 64 |
| $d_{ff}$ | lebar tengah FFN | 2048 |
| $P_{drop}$ | dropout | 0.1 |
| $\varepsilon$ (LN) | stabilitas numerik | $10^{-5}$ |
| $n$ | panjang sekuens | variabel |

**Alur proses (encoder–decoder):** (1) tokenize → (2) embedding $\times\sqrt{d_{\mathrm{model}}}$ + PE → (3) encoder: [self-attn → Add&Norm → FFN → Add&Norm] $\times N$ → (4) decoder: [masked self-attn → Add&Norm → cross-attn(K,V memory) → Add&Norm → FFN → Add&Norm] $\times N$ → (5) linear + softmax → (6) pelatihan: teacher forcing paralel; inferensi: autoregresif.

**Prinsip fundamental:** attention = komunikasi antarposisi; FFN = komputasi per posisi; residual+LN = keterlatihan mendalam; PE = kesadaran urutan; mask = konsistensi kausal; skala $1/\sqrt{d_k}$ = gradien sehat.

**Kompleksitas:** self-attn $O(n^2 d)$, seq-ops $O(1)$, path $O(1)$; RNN $O(nd^2)$, seq-ops $O(n)$, path $O(n)$; titik silang biaya $n \approx d$.

**Parameter umum & fungsinya:** $h$ ↑ → subruang lebih banyak/lebih sempit (parameter tetap); $d_{ff}$ ↑ → kapasitas per-token ↑; $N$ ↑ → kedalaman relasi ↑; warmup (4000 langkah) → stabilitas awal Post-LN; label smoothing 0.1 → regularisasi target.

---

## 10. Evaluasi Pemahaman

> [!question] Soal 1 — Konseptual
> Jelaskan mengapa self-attention mencapai *maximum path length* $O(1)$ dan *sequential operations* $O(1)$ per lapisan, sedangkan RNN keduanya $O(n)$. Kaitkan jawaban Anda dengan aliran gradien dan paralelisme pelatihan, lalu sebutkan trade-off biayanya.

> [!question] Soal 2 — Analitis
> Untuk tiga jenis attention dalam Transformer (encoder self-attention, decoder masked self-attention, decoder cross-attention), tentukan asal $Q$, $K$, dan $V$ serta fungsi masing-masing. Kemudian analisis: apa yang terjadi jika causal mask dihapus saat pelatihan decoder (dengan teacher forcing)?

> [!question] Soal 3 — Numerik
> Diberikan satu query $q=[2, 0]$ dan $K = V = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}$ dengan $d_k=2$. Hitung secara bertahap: (a) skor, (b) skor terskala, (c) bobot attention, (d) vektor keluaran. Gunakan $\sqrt{2}\approx 1.41421$, $e^{1.41421}\approx 4.11325$.

> [!question] Soal 4 — Numerik dan Interpretasi
> Hitung $\mathrm{PE}(pos=3)$ untuk $d_{\mathrm{model}}=4$ (keempat dimensinya; gunakan radian). Jelaskan mengapa dua dimensi terakhir hampir tidak berubah antara $pos=2$ dan $pos=3$, sedangkan dua dimensi pertama berubah signifikan.

> [!question] Soal 5 — Analitis dan Numerik
> Untuk MHA dengan $d_{\mathrm{model}}=512$ dan $h=8$ (abaikan bias): (a) hitung total parameter proyeksi ($W^Q, W^K, W^V$ seluruh head, dan $W^O$); (b) jelaskan mengapa menggandakan $h$ menjadi 16 dengan $d_{\mathrm{model}}$ tetap **tidak** mengubah jumlah parameter; (c) sebutkan konsekuensinya terhadap $d_k$ dan kapasitas tiap head.

---

## 11. Kunci Jawaban dan Pembahasan

### Jawaban 1

Pada self-attention, skor $QK^\top$ menghitung **semua pasangan posisi sekaligus** dalam satu perkalian matriks: informasi dari posisi mana pun mencapai posisi mana pun dalam **satu operasi lapisan** → panjang jalur $O(1)$. Karena tidak ada ketergantungan antar-langkah waktu, seluruh posisi diproses paralel → operasi sekuensial $O(1)$. RNN harus membawa $h_{t-1}$ ke langkah $t$: informasi/gradien antar posisi berjarak $k$ melewati $k$ transformasi berurutan (jalur $O(n)$, rentan vanishing gradient), dan langkah $t$ tidak dapat dimulai sebelum $t-1$ selesai (sekuensial $O(n)$, paralelisasi waktu mustahil). **Trade-off:** self-attention membayar $O(n^2 \cdot d)$ komputasi dan memori matriks skor per lapisan — murah untuk $n \lesssim d$, mahal untuk sekuens sangat panjang (§4.11). Jawaban benar karena menghubungkan *struktur komputasi* (pasangan langsung vs rantai rekuren) dengan *konsekuensi pelatihan*, bukan sekadar menyebut angka.

### Jawaban 2

| Jenis | Asal $Q$ | Asal $K, V$ | Fungsi |
|---|---|---|---|
| Encoder self-attention | keluaran sublayer sebelumnya di encoder (lapis 1: embedding+PE) | sama dengan $Q$ | membangun representasi sumber yang sadar konteks penuh (dua arah) |
| Decoder masked self-attention | keluaran sublayer sebelumnya di decoder (lapis 1: embedding target+PE) | sama dengan $Q$ | merangkum prefix target yang sudah ada, dengan batasan kausal |
| Decoder cross-attention | keluaran masked self-attention (setelah Add & Norm) | **encoder memory** (keluaran encoder terakhir) | menyuntikkan informasi sumber ke pembangkitan target |

Jika causal mask dihapus saat pelatihan dengan teacher forcing: posisi $t$ dapat memperhatikan token target $t+1, t+2, \dots$ yang justru harus diprediksi. Model belajar "menyalin jawaban dari masa depan" — loss turun drastis tetapi **tidak bermakna**; saat inferensi, token masa depan tidak tersedia sehingga distribusi input berbeda total dari kondisi pelatihan (*train–inference mismatch*) dan pembangkitan rusak. Mask adalah syarat agar pelatihan paralel ekuivalen dengan inferensi autoregresif (§7.3).

### Jawaban 3

**(a) Skor:** $s = qK^\top = [2\cdot1+0\cdot0,\; 2\cdot0+0\cdot1,\; 2\cdot1+0\cdot1] = [2, 0, 2]$.

**(b) Terskala:** $s/\sqrt{2} = [1.41421,\; 0,\; 1.41421]$.

**(c) Bobot:** eksponensial $= [4.11325,\; 1,\; 4.11325]$; jumlah $= 9.22650$;

$$
a = [4.11325/9.22650,\; 1/9.22650,\; 4.11325/9.22650] = [0.44581,\; 0.10838,\; 0.44581]
$$

(Jumlah $=1$ ✓.)

**(d) Keluaran:** $o = aV = 0.44581[1,0] + 0.10838[0,1] + 0.44581[1,1] = [0.89162,\; 0.55419]$.

**Interpretasi:** query $[2,0]$ searah dengan token 1 dan 3 (skor sama 2), sehingga keduanya mendapat bobot dominan sama besar; token 2 (tegak lurus, skor 0) mendapat bobot kecil namun tetap positif — sifat "soft" dari attention. Keluaran condong ke arah $[1,0]$ sesuai arah query.

### Jawaban 4

Pasangan $i=0$: argumen $= pos/10000^{0} = 3$; pasangan $i=1$: argumen $= 3/10000^{2/4} = 3/100 = 0.03$.

$$
\mathrm{PE}(3) = [\sin 3,\; \cos 3,\; \sin 0.03,\; \cos 0.03] = [0.14112,\; -0.98999,\; 0.03000,\; 0.99955]
$$

Dua dimensi pertama berosilasi dengan panjang gelombang $2\pi \approx 6.28$ posisi: perubahan 1 posisi menggeser fase $\approx 1$ radian → perubahan besar. Dua dimensi terakhir berosilasi dengan panjang gelombang $2\pi \cdot 100 \approx 628$ posisi: perubahan 1 posisi hanya $\approx 0.01$ radian → nyaris konstan ($\sin$: 0.02→0.03; $\cos$: 0.99980→0.99955). Inilah skema multi-skala: dimensi rendah membedakan posisi berdekatan, dimensi tinggi membedakan wilayah posisi yang jauh (§7.4).

### Jawaban 5

**(a)** Tiap head: $W_i^Q, W_i^K, W_i^V \in \mathbb{R}^{512 \times 64}$ → $3 \times 512 \times 64 = 98{,}304$ parameter; 8 head → $8 \times 98{,}304 = 786{,}432$. Ditambah $W^O \in \mathbb{R}^{512 \times 512} = 262{,}144$. Total $= 1{,}048{,}576 = 4 \times 512^2$.

**(b)** Karena $d_k = d_{\mathrm{model}}/h$, hasil kali $h \cdot d_k = d_{\mathrm{model}}$ **invarian**: total parameter proyeksi $= 3 \, d_{\mathrm{model}} (h\, d_k) + (h\, d_v) d_{\mathrm{model}} = 4\, d_{\mathrm{model}}^2$, tidak memuat $h$ secara terpisah. Dengan $h=16$: tiap head $3 \times 512 \times 32 = 49{,}152$; $16 \times 49{,}152 = 786{,}432$ — identik.

**(c)** $d_k$ turun $64 \to 32$: lebih banyak subruang paralel (lebih banyak "pola relasi" yang dapat ditangkap serentak), tetapi tiap subruang lebih sempit sehingga kapasitas ekspresi per head berkurang. Ini trade-off granularitas vs kapasitas, bukan trade-off jumlah parameter.

---

## Referensi dan Provenans

Sesuai konvensi OKF §4.2 dan §5.1, atribusi klaim dilakukan melalui **footnote berlabel `id`** yang menjadi kunci penghubung ke entri `sources` pada frontmatter (provenans lengkap tercatat di sana). Sumber utama materi ini adalah makalah asli Transformer[^vaswani2017]; bacaan pelengkap pedagogis yang sangat disarankan adalah *The Illustrated Transformer*[^alammar2018] dan *The Annotated Transformer*[^rush2022]. Definisi footnote berikut dirender Obsidian sebagai daftar referensi di akhir dokumen:

[^vaswani2017]: Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. Advances in Neural Information Processing Systems 30 (NeurIPS 2017). https://arxiv.org/abs/1706.03762
[^sutskever2014]: Sutskever, I., Vinyals, O., & Le, Q. V. (2014). *Sequence to Sequence Learning with Neural Networks*. NeurIPS 27. https://arxiv.org/abs/1409.3215
[^bahdanau2015]: Bahdanau, D., Cho, K., & Bengio, Y. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR 2015. https://arxiv.org/abs/1409.0473
[^hochreiter1997]: Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation, 9(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735
[^he2016]: He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR 2016. https://arxiv.org/abs/1512.03385
[^ba2016]: Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). *Layer Normalization*. arXiv:1607.06450. https://arxiv.org/abs/1607.06450
[^xiong2020]: Xiong, R., Yang, Y., He, D., Zheng, K., Zheng, S., Xing, C., Zhang, H., Lan, Y., Wang, L., & Liu, T.-Y. (2020). *On Layer Normalization in the Transformer Architecture*. ICML 2020. https://arxiv.org/abs/2002.04745
[^press2017]: Press, O., & Wolf, L. (2017). *Using the Output Embedding to Improve Language Models*. EACL 2017. https://arxiv.org/abs/1608.05859
[^devlin2019]: Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL-HLT 2019. https://arxiv.org/abs/1810.04805
[^brown2020]: Brown, T. B., et al. (2020). *Language Models are Few-Shot Learners*. NeurIPS 33. https://arxiv.org/abs/2005.14165
[^raffel2020]: Raffel, C., et al. (2020). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*. Journal of Machine Learning Research, 21(140), 1–67. https://arxiv.org/abs/1910.10683
[^dosovitskiy2021]: Dosovitskiy, A., et al. (2021). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. ICLR 2021. https://arxiv.org/abs/2010.11929
[^jumper2021]: Jumper, J., et al. (2021). *Highly Accurate Protein Structure Prediction with AlphaFold*. Nature, 596, 583–589. https://doi.org/10.1038/s41586-021-03819-2
[^radford2023]: Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2023). *Robust Speech Recognition via Large-Scale Weak Supervision*. ICML 2023. https://arxiv.org/abs/2212.04356
[^su2021]: Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. arXiv:2104.09864. https://arxiv.org/abs/2104.09864
[^dao2022]: Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. NeurIPS 35. https://arxiv.org/abs/2205.14135
[^geva2021]: Geva, M., Schuster, R., Berant, J., & Levy, O. (2021). *Transformer Feed-Forward Layers Are Key-Value Memories*. EMNLP 2021. https://arxiv.org/abs/2012.14913
[^alammar2018]: Alammar, J. *The Illustrated Transformer*. https://jalammar.github.io/illustrated-transformer/
[^rush2022]: Rush, A., et al. *The Annotated Transformer*. Harvard NLP. https://nlp.seas.harvard.edu/annotated-transformer/
[^okfspec]: *Open Knowledge Format (OKF) Specification*, v0.3. https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md (diakses 28 Desember 2026).