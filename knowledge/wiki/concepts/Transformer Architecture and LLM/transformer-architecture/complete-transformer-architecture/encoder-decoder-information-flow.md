---
id: okf:concept:transformer-llm:transformer-architecture:complete-transformer-architecture:encoder-decoder-information-flow
title: "Encoder-Decoder Information Flow"
description: "Materi pembelajaran tentang bagaimana informasi mengalir dari encoder ke decoder (cross-attention) pada Transformer sequence-to-sequence, dari prasyarat hingga formulasi matematis, contoh numerik, dan asesmen."
type: Learning Material
status: draft
confidence: 0.5
tags: [transformer, encoder-decoder, cross-attention, attention, deep-learning, nlp]
aliases: ["Encoder-Decoder Information Flow", "Alur Informasi Encoder-Decoder"]
language: id
sources:
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Attention Is All You Need (Vaswani et al., 2017)"
  - id: sutskever2014
    resource: https://arxiv.org/abs/1409.3215
    title: "Sequence to Sequence Learning with Neural Networks (Sutskever et al., 2014)"
  - id: cho2014
    resource: https://arxiv.org/abs/1406.1078
    title: "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation (Cho et al., 2014)"
  - id: bahdanau2014
    resource: https://arxiv.org/abs/1409.0473
    title: "Neural Machine Translation by Jointly Learning to Align and Translate (Bahdanau et al., 2014)"
  - id: luong2015
    resource: https://arxiv.org/abs/1508.04025
    title: "Effective Approaches to Attention-based Neural Machine Translation (Luong et al., 2015)"
  - id: ba2016
    resource: https://arxiv.org/abs/1607.06450
    title: "Layer Normalization (Ba et al., 2016)"
  - id: he2016
    resource: https://arxiv.org/abs/1512.03385
    title: "Deep Residual Learning for Image Recognition (He et al., 2015)"
  - id: press2017
    resource: https://arxiv.org/abs/1608.05859
    title: "Using the Output Embedding to Improve Language Models (Press and Wolf, 2016)"
  - id: szegedy2016
    resource: https://arxiv.org/abs/1512.00567
    title: "Rethinking the Inception Architecture for Computer Vision (Szegedy et al., 2015)"
  - id: xiong2020
    resource: https://arxiv.org/abs/2002.04745
    title: "On Layer Normalization in the Transformer Architecture (Xiong et al., 2020)"
  - id: raffel2020
    resource: https://arxiv.org/abs/1910.10683
    title: "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (Raffel et al., 2019)"
  - id: lewis2020
    resource: https://arxiv.org/abs/1910.13461
    title: "BART: Denoising Sequence-to-Sequence Pre-training (Lewis et al., 2019)"
  - id: jain2019
    resource: https://arxiv.org/abs/1902.10186
    title: "Attention is not Explanation (Jain and Wallace, 2019)"
  - id: okf-datahub
    resource: https://docs.datahub.com/docs/standards/okf
    title: "What is OKF (Open Knowledge Format)? - DataHub documentation (ringkasan sekunder spesifikasi OKF 0.3)"
  - id: okf-repo
    resource: https://github.com/open-knowledge-format/open-knowledge-format
    title: "Open Knowledge Format - repositori resmi"
generated:
  by: "claude/sonnet-5.5"
  at: "2026-12-20T00:00:00Z"
relations: []
---

# Encoder-Decoder Information Flow pada Arsitektur Transformer Lengkap

> [!abstract] Ringkasan eksekutif
> Pada Transformer sequence-to-sequence, **encoder** mengubah kalimat sumber menjadi sebuah urutan vektor kontekstual $\mathbf{H}$ (disebut *memory*). **Decoder** menghasilkan kalimat target token demi token, dan pada setiap lapisan ia "membaca" $\mathbf{H}$ melalui sub-lapisan **cross-attention** (*encoder-decoder attention*): *query* berasal dari decoder, sedangkan *key* dan *value* berasal dari encoder. Itulah satu-satunya jembatan langsung antara sisi sumber dan sisi target. Seluruh materi ini membahas jembatan tersebut secara menyeluruh.[^vaswani2017]

> [!info] Legenda label epistemik
> - **[Fakta]**: dinyatakan dalam publikasi asli atau dokumentasi resmi yang dirujuk.
> - **[Asumsi]**: anggapan pemodelan atau kondisi berlakunya sebuah persamaan.
> - **[Interpretasi]**: penjelasan intuitif untuk membantu pemahaman, bukan klaim formal.
> - **[Ilustrasi]**: contoh buatan dengan angka rekaan, bukan hasil eksperimen.

> [!warning] Catatan kepatuhan OKF dan batasan verifikasi
> - **Struktur bundle.** Berkas ini adalah *concept* OKF (memiliki field `type`) dalam bundle yang berisi `index.md` dengan `okf_version: "0.3"`. Menurut ringkasan spesifikasi 0.3, `type` adalah satu-satunya field wajib pada sebuah concept, dan `type` bersifat bebas (tidak ada taksonomi tetap).[^okf-datahub]
> - **Sumber dan sitasi.** Field `sources` di frontmatter memakai `id` yang cocok dengan label catatan kaki (`[^id]`) di badan dokumen, sesuai konvensi yang dijelaskan pada ringkasan tersebut.[^okf-datahub]
> - **Tautan.** Panduan OKF menyebut penggunaan `[[WikiLinks]]` sebagai kesalahan umum; tautan antar-concept harus berupa tautan Markdown standar ke berkas concept.[^okf-datahub] Karena itu, dokumen ini **sengaja tidak memakai WikiLinks** untuk tautan concept, meskipun Obsidian mendukungnya. Tautan Markdown relatif tetap berfungsi di Obsidian.
> - **Field ekstensi.** `title`, `aliases`, `tags`, dan `language` adalah field tambahan untuk kenyamanan Obsidian. OKF menyatakan bahwa field yang tidak dikenal harus dipertahankan, tetapi saya tidak dapat memastikan bahwa semuanya terdefinisi sebagai field baku. `tags` ditulis sebagai daftar YAML, sesuai anjuran.
> - **Status verifikasi.** Tidak ada field `verified`: dokumen ini dibuat oleh model AI dan **belum ditinjau manusia**, sehingga berstatus *unverified* menurut konvensi OKF.
> - **Batasan.** Saat penyusunan, teks primer `SPEC.md` dan halaman repositori tidak dapat dibuka langsung. Kepatuhan di atas didasarkan pada ringkasan sekunder (DataHub, diperiksa terhadap spesifikasi pada 2026-12-07). Jalankan validator referensi (`skills/okf-generate/scripts/validate.py`, lihat repositori resmi[^okf-repo]) sebelum menganggap bundle ini konformant. Validasi hanya memeriksa struktur, bukan kebenaran isi.
> - **Obsidian.** Sub-field bersarang (`sources`, `generated`) tetap YAML valid, tetapi panel *Properties* Obsidian dapat tidak menampilkannya secara penuh.

---

## 1. Prasyarat dan Fundamental

Bagian ini membangun fondasi. Pembaca diasumsikan memahami aljabar linear dasar dan konsep jaringan saraf, tetapi belum tentu mengenal Transformer.

### 1.1 Konsep prasyarat

| Konsep | Ringkasan | Relevansi bagi topik ini |
|---|---|---|
| Matriks, vektor, dimensi | Matriks $\mathbf{A}\in\mathbb{R}^{p\times q}$ punya $p$ baris, $q$ kolom. Perkalian $\mathbf{A}\mathbf{B}$ hanya valid jika dimensi dalamnya sama. | Seluruh aliran informasi adalah rangkaian perkalian matriks; memeriksa *shape* adalah alat debugging utama. |
| Dot product | $\mathbf{a}\cdot\mathbf{b}=\sum_k a_k b_k$; semakin searah dua vektor, semakin besar nilainya. | Dipakai sebagai ukuran kecocokan antara *query* dan *key*. |
| Softmax | $\mathrm{softmax}(\mathbf{z})_j=e^{z_j}/\sum_k e^{z_k}$; mengubah skor menjadi distribusi probabilitas (non-negatif, jumlah 1). | Mengubah skor kecocokan menjadi bobot perhatian. |
| Token dan embedding | Token (potongan kata/subword) dipetakan ke vektor berdimensi $d_{\text{model}}$ lewat tabel embedding. | Masukan encoder dan decoder berupa urutan embedding. |
| Positional encoding | Vektor tambahan yang menyandikan posisi token, karena attention sendiri tidak peka urutan. | Tanpanya, "anjing menggigit manusia" dan "manusia menggigit anjing" tak terbedakan. |
| Residual connection | Keluaran sub-lapisan dijumlahkan dengan masukannya: $\mathbf{x}+F(\mathbf{x})$.[^he2016] | Memudahkan aliran gradien dan informasi pada tumpukan lapisan dalam. |
| Layer normalization | Menormalkan tiap vektor posisi terhadap rerata dan variansinya sendiri.[^ba2016] | Menstabilkan pelatihan; hadir setelah setiap sub-lapisan. |
| Feed-forward network (FFN) | MLP dua lapis yang diterapkan identik pada setiap posisi. | Menambah kapasitas transformasi non-linear per posisi. |
| Peluang bersyarat dan chain rule | $p(y_1,\dots,y_n)=\prod_t p(y_t\mid y_{<t})$. | Dasar pembangkitan *autoregressive* pada decoder. |
| Cross-entropy | Mengukur selisih distribusi prediksi dengan label sebenarnya. | Fungsi loss pelatihan. |
| Sequence-to-sequence (seq2seq) | Memetakan urutan masukan ke urutan keluaran dengan panjang berbeda. | Kerangka tugas: terjemahan, ringkasan, dll. |

### 1.2 Intuisi attention: pencarian lunak (*soft lookup*)

**[Interpretasi]** Bayangkan basis data berisi pasangan *key → value*. Pada pencarian biasa, sebuah *query* hanya cocok dengan satu *key* dan menghasilkan satu *value*. Pada attention, query dibandingkan dengan **semua** key, setiap kecocokan diberi bobot lewat softmax, dan hasilnya adalah **rata-rata berbobot** seluruh value. Pencarian ini bersifat "lunak" (*soft*) dan *differentiable*, sehingga dapat dilatih dengan gradient descent.

Dalam konteks encoder-decoder: decoder yang sedang menulis kata ke-$t$ bertanya, "bagian kalimat sumber mana yang relevan sekarang?" (query). Setiap posisi sumber mengiklankan "aku tentang apa" (key) dan "ini isiku" (value). Jawabannya adalah campuran isi sumber, dominan pada posisi yang paling relevan.

### 1.3 Seq2seq dan faktorisasi autoregressive

**[Fakta]** Model seq2seq memodelkan peluang urutan target $\mathbf{y}=(y_1,\dots,y_n)$ bersyarat pada urutan sumber $\mathbf{x}=(x_1,\dots,x_m)$:

$$p_\theta(\mathbf{y}\mid\mathbf{x})=\prod_{t=1}^{n}p_\theta\big(y_t\mid y_{<t},\mathbf{x}\big)$$

Setiap faktor bergantung pada dua hal: **apa yang sudah ditulis** ($y_{<t}$) dan **sumber** ($\mathbf{x}$). Topik kita, *encoder-decoder information flow*, adalah mekanisme yang menyalurkan $\mathbf{x}$ ke dalam perhitungan tiap faktor.

---

## 2. Problem Statement dan Motivasi

### 2.1 Masalah yang diselesaikan

Banyak tugas membutuhkan pembangkitan teks yang **dikondisikan** pada teks lain: menerjemahkan kalimat, meringkas dokumen, menjawab pertanyaan secara generatif, atau mentranskripsikan ucapan. Pertanyaannya: bagaimana informasi dari sumber yang panjangnya berubah-ubah dapat disalurkan secara efektif dan efisien ke proses pembangkitan target?

### 2.2 Mengapa masalah ini sulit dan keterbatasan pendekatan sebelumnya

1. **Encoder-decoder berbasis RNN dengan vektor tetap.** Model awal memadatkan seluruh kalimat sumber menjadi satu vektor berdimensi tetap yang kemudian dibaca decoder.[^sutskever2014][^cho2014] Vektor tunggal ini menjadi *bottleneck* informasi; kinerja cenderung menurun pada kalimat panjang.[^bahdanau2014]
2. **Attention pada RNN.** Bahdanau et al. mengganti vektor tunggal dengan *urutan* keadaan encoder yang dapat dilihat decoder secara selektif pada tiap langkah, sehingga model dapat "menyelaraskan" (*align*) kata target dengan kata sumber.[^bahdanau2014] Luong et al. mengeksplorasi varian skor attention yang lebih sederhana.[^luong2015] Namun encoder dan decoder tetap rekuren: komputasi bersifat sekuensial sepanjang waktu, sehingga sulit diparalelkan dan jarak jalur antar-posisi jauh bisa panjang.
3. **Transformer.** Vaswani et al. menghapus rekurensi sepenuhnya dan hanya mengandalkan attention. Informasi sumber disalurkan ke decoder lewat cross-attention, dan semua posisi dalam satu urutan dapat diproses paralel saat pelatihan.[^vaswani2017]

### 2.3 Mengapa cross-attention diperlukan

Tanpa cross-attention, decoder hanyalah *language model* tak bersyarat $p(\mathbf{y})$ yang tidak mengetahui $\mathbf{x}$. Cross-attention memberi setiap posisi target akses langsung dan terarah ke setiap posisi sumber dalam **satu** operasi, sehingga jalur informasi antar-posisi sumber dan target berpanjang konstan (O(1)).[^vaswani2017]

### 2.4 Signifikansi praktis

**[Fakta]** Arsitektur encoder-decoder dipakai pada terjemahan mesin (tugas asli publikasi Transformer)[^vaswani2017] dan pada model pra-latih *text-to-text* seperti T5[^raffel2020] serta BART[^lewis2020] untuk ringkasan, penjawaban pertanyaan, dan penyuntingan teks. **[Interpretasi]** Banyak LLM percakapan modern memakai arsitektur *decoder-only*; memahami aliran encoder-decoder tetap penting karena ia adalah bentuk paling eksplisit dari "pengondisian pada masukan terpisah" dan menjadi dasar banyak model multimodal dan *speech*.

---

## 3. Definisi dan Konsep Inti

### 3.1 Definisi presisi

| Istilah | Definisi |
|---|---|
| **Encoder** | Tumpukan $N$ lapisan identik (tiap lapisan: *self-attention* lalu FFN) yang memetakan urutan embedding sumber $\mathbf{X}\in\mathbb{R}^{m\times d_{\text{model}}}$ ke urutan representasi kontekstual $\mathbf{H}\in\mathbb{R}^{m\times d_{\text{model}}}$.[^vaswani2017] |
| **Decoder** | Tumpukan $N$ lapisan identik (tiap lapisan: *masked self-attention*, *cross-attention*, lalu FFN) yang menghasilkan distribusi token target berikutnya, dikondisikan pada target yang sudah dihasilkan dan pada $\mathbf{H}$.[^vaswani2017] |
| **Memory** ($\mathbf{H}$) | Keluaran lapisan encoder **teratas**; dibaca oleh cross-attention di setiap lapisan decoder. Panjangnya tetap $m$ vektor (bukan satu vektor). |
| **Self-attention** | Attention di mana Q, K, V semuanya berasal dari urutan yang sama. |
| **Masked self-attention** | Self-attention dengan *causal mask* sehingga posisi $i$ hanya melihat posisi $\le i$. |
| **Cross-attention** (*encoder-decoder attention*) | Attention di mana Q berasal dari decoder, sedangkan K dan V berasal dari $\mathbf{H}$. |
| **Teacher forcing** | Saat pelatihan, masukan decoder adalah target sebenarnya (digeser satu posisi), bukan prediksi model sendiri. |
| **Autoregressive decoding** | Saat inferensi, token yang baru dihasilkan dimasukkan kembali sebagai masukan untuk langkah berikutnya. |
| **KV cache** | Praktik implementasi menyimpan K dan V yang sudah dihitung agar tidak dihitung ulang pada langkah dekoding berikutnya. |

### 3.2 Hubungan antar-konsep

Encoder menghasilkan $\mathbf{H}$ **sekali** per kalimat sumber. Decoder dijalankan berulang (satu kali per token target saat inferensi) dan di setiap lapisannya melakukan cross-attention ke $\mathbf{H}$ yang sama. Masked self-attention mengatur aliran informasi **di dalam target**; cross-attention mengatur aliran informasi **dari sumber ke target**.

| Sub-lapisan | Q dari | K, V dari | Mask | Arah aliran informasi |
|---|---|---|---|---|
| Self-attention encoder | $\mathbf{X}$ / keluaran lapisan encoder sebelumnya | idem | hanya *padding* sumber | sumber ↔ sumber (dua arah) |
| Masked self-attention decoder | keadaan decoder $\mathbf{S}$ | $\mathbf{S}$ | *causal* (+ padding target) | target kiri → target kanan |
| Cross-attention | keadaan decoder $\mathbf{S}$ | $\mathbf{H}$ (encoder) | hanya padding sumber, **tanpa** causal mask | sumber → target |

### 3.3 Kesalahpahaman umum

> [!warning] Kesalahpahaman 1: "Setiap lapisan decoder melihat lapisan encoder yang bersesuaian."
> **[Fakta]** Pada Transformer asli, K dan V cross-attention berasal dari keluaran encoder **teratas**; semua lapisan decoder membaca memory yang sama.[^vaswani2017] Setiap lapisan decoder memiliki matriks proyeksi $\mathbf{W}^K,\mathbf{W}^V$ **sendiri**, sehingga "pandangan" tiap lapisan berbeda meskipun $\mathbf{H}$ sama.

> [!warning] Kesalahpahaman 2: "Cross-attention memakai causal mask."
> Tidak. Seluruh sumber sudah diketahui, jadi decoder boleh melihat semua posisi sumber. Yang di-*mask* hanya token *padding*. Causal mask hanya berlaku pada self-attention decoder.

> [!warning] Kesalahpahaman 3: "Memory adalah hidden state seperti pada RNN."
> Memory adalah **matriks** $m\times d_{\text{model}}$ (satu vektor per token sumber), bukan satu vektor ringkasan. Karena itu tidak ada bottleneck vektor tunggal.

> [!warning] Kesalahpahaman 4: "Bobot attention menjelaskan alasan keputusan model."
> **[Fakta]** Hubungan antara bobot attention dan atribusi penting-tidaknya fitur tidak selalu kuat; bobot attention tidak otomatis merupakan penjelasan.[^jain2019] Perlakukan peta attention sebagai alat diagnostik, bukan bukti kausal.

> [!warning] Kesalahpahaman 5: "Input decoder sama dengan target."
> Saat pelatihan, masukan decoder adalah target yang **digeser ke kanan** (diawali token BOS), sedangkan label yang diprediksi adalah target tanpa pergeseran.

---

## 4. Penjelasan Teknis Terperinci

### 4.1 Gambaran besar aliran informasi

Ada empat "arus" informasi dalam model lengkap:

1. **Arus encoder (sumber → memory).** Embedding sumber + positional encoding melewati $N$ lapisan; setiap token saling bertukar informasi lewat self-attention dua arah. Hasil akhir: $\mathbf{H}$.
2. **Arus decoder internal (target kiri → target kanan).** Masked self-attention membuat tiap posisi target merangkum target sebelumnya.
3. **Arus lintas (memory → target).** Cross-attention di setiap lapisan decoder membaca $\mathbf{H}$.
4. **Arus keluaran (keadaan decoder → vocabulary).** Keadaan decoder teratas diproyeksikan ke logit seluruh vocabulary, lalu softmax.

Jalur residual (*skip connection*) di setiap sub-lapisan memastikan informasi dari sub-lapisan sebelumnya tetap mengalir langsung, sementara sub-lapisan hanya menambahkan "koreksi".[^he2016]

### 4.2 Encoder

Tiap lapisan encoder memiliki dua sub-lapisan: (1) multi-head self-attention, dan (2) FFN, masing-masing dibungkus residual + layer normalization.[^vaswani2017] Karena tidak ada causal mask, token ke-$i$ dapat melihat token ke-$j$ untuk semua $j$ (kecuali padding). Setelah $N$ lapisan, setiap vektor $\mathbf{h}_i$ memuat makna token $x_i$ **dalam konteks seluruh kalimat**.

**[Interpretasi]** Encoder bertugas "memahami"; ia mengubah representasi token yang awalnya kurang konteks (embedding) menjadi representasi kaya konteks yang nantinya dicari oleh decoder.

### 4.3 Decoder

Tiap lapisan decoder memiliki **tiga** sub-lapisan:[^vaswani2017]

1. **Masked multi-head self-attention** atas keadaan decoder; mencegah posisi $t$ melihat posisi $>t$.
2. **Multi-head cross-attention** ke $\mathbf{H}$ (jembatan encoder-decoder).
3. **FFN** posisi-per-posisi.

Masing-masing diikuti residual + layer normalization. Urutan ini bermakna: decoder lebih dulu menyusun konteks bahasa target yang sudah ada (1), baru kemudian mengambil informasi sumber yang relevan dengan konteks itu (2), lalu mengolahnya (3).

### 4.4 Cross-attention: jembatan inti

Misalkan keadaan decoder setelah sub-lapisan pertama adalah $\mathbf{S}\in\mathbb{R}^{n\times d_{\text{model}}}$ dan memory adalah $\mathbf{H}\in\mathbb{R}^{m\times d_{\text{model}}}$. Maka:

- **Query** dihitung dari decoder: $\mathbf{Q}=\mathbf{S}\mathbf{W}^Q$ (ukuran $n\times d_k$).
- **Key** dan **value** dihitung dari encoder: $\mathbf{K}=\mathbf{H}\mathbf{W}^K$, $\mathbf{V}=\mathbf{H}\mathbf{W}^V$ (ukuran $m\times d_k$ dan $m\times d_v$).
- Matriks skor $\mathbf{Q}\mathbf{K}^\top$ berukuran $n\times m$: **baris = posisi target, kolom = posisi sumber**. Baris ke-$t$ setelah softmax adalah distribusi "perhatian posisi target $t$ ke seluruh sumber".
- Keluaran $n\times d_v$: untuk tiap posisi target, rata-rata berbobot nilai sumber.

**Dua fakta penting.** (a) Panjang keluaran mengikuti **target** ($n$), bukan sumber ($m$), karena Q berasal dari decoder. (b) Jumlah posisi sumber hanya memengaruhi jumlah kolom skor sehingga sumber dapat berpanjang berapa pun tanpa mengubah parameter.

### 4.5 Pelatihan versus inferensi

**Pelatihan (teacher forcing, paralel).** Masukan decoder: $(\text{BOS},y_1,\dots,y_{n-1})$; label: $(y_1,\dots,y_n)$. Semua $n$ posisi dihitung **sekaligus** dalam satu *forward pass*. Hal ini aman karena causal mask menjamin posisi $t$ tidak "mengintip" $y_t,\dots,y_n$. Cross-attention memakai $\mathbf{H}$ yang sama untuk semua posisi.

**Inferensi (autoregressive, sekuensial).** Encoder dijalankan **sekali**. Lalu decoder dijalankan berulang: pada langkah $t$ ia menerima token yang sudah dihasilkan, menghitung distribusi untuk $y_t$, memilih token (greedy atau *beam search*), dan mengulang sampai token EOS. Publikasi asli memakai beam search untuk dekoding.[^vaswani2017]

**[Interpretasi/praktik implementasi]** Karena $\mathbf{H}$ tidak berubah selama dekoding, K dan V cross-attention tiap lapisan decoder cukup dihitung sekali dan di-*cache*. Pada tiap langkah, hanya query token baru yang dihitung dan dibandingkan dengan K yang tersimpan. Hal serupa berlaku untuk K dan V self-attention decoder (yang bertambah satu baris per langkah).

### 4.6 Aliran gradien

**[Fakta matematis, dari struktur model]** Parameter encoder hanya menerima sinyal dari loss melalui cross-attention, yaitu lewat $\mathbf{K}=\mathbf{H}\mathbf{W}^K$ dan $\mathbf{V}=\mathbf{H}\mathbf{W}^V$ di setiap lapisan decoder (jalur Q berakhir di decoder). Jika embedding diikat (*weight tying*), ada jalur tambahan lewat tabel embedding bersama.[^press2017] Konsekuensi: encoder dilatih agar $\mathbf{H}$ **berguna bagi decoder**, bukan untuk tujuan terpisah.

### 4.7 Dimensi dan kompleksitas

**[Fakta]** Tabel 1 publikasi asli membandingkan self-attention dengan lapisan rekuren: self-attention berkompleksitas $O(n^2\cdot d)$ per lapisan, dengan jumlah operasi sekuensial $O(1)$ dan panjang jalur maksimum $O(1)$.[^vaswani2017] Untuk sub-lapisan di topik ini (turunan langsung dari rumus attention):

| Sub-lapisan | Matriks skor | Kompleksitas waktu (order) | Memori skor |
|---|---|---|---|
| Self-attention encoder | $m\times m$ | $O(m^2 d)$ | $O(m^2)$ per head |
| Masked self-attention decoder | $n\times n$ | $O(n^2 d)$ | $O(n^2)$ per head |
| Cross-attention | $n\times m$ | $O(n\,m\,d)$ | $O(nm)$ per head |

Konfigurasi *base* publikasi asli: $N=6$, $d_{\text{model}}=512$, $h=8$, $d_k=d_v=64$, $d_{\text{ff}}=2048$, dropout $0.1$, *label smoothing* $\epsilon_{ls}=0.1$.[^vaswani2017]

### 4.8 Asumsi, kelebihan, dan keterbatasan

| Aspek | Penjelasan |
|---|---|
| **Kelebihan** | Paralelisme tinggi saat pelatihan; jalur O(1) antara token sumber dan target apa pun; tidak ada bottleneck vektor tunggal; panjang sumber fleksibel.[^vaswani2017] |
| **Keterbatasan** | Memori dan waktu kuadratik terhadap panjang urutan; inferensi tetap sekuensial per token; memory bersifat *read-only* selama dekoding (sumber tidak diperbarui oleh decoder). |
| **Asumsi [Asumsi]** | Urutan sumber tersedia lengkap sebelum dekoding; posisi dikodekan eksplisit (positional encoding); target dimodelkan autoregressive dari kiri ke kanan. |
| **Variasi** | Posisi layer normalization: publikasi asli memakai *post-LN* ($\mathrm{LN}(x+\text{Sublayer}(x))$). Varian *pre-LN* dilaporkan membuat pelatihan lebih stabil.[^xiong2020] |

### 4.9 Contoh penggunaan

- **Terjemahan mesin:** Q = kata Indonesia yang sedang ditulis, K/V = kalimat Inggris sumber; peta cross-attention sering menyerupai penyelarasan kata (**[Interpretasi]**, lihat peringatan pada 3.3).
- **Ringkasan dokumen:** encoder membaca dokumen, decoder menulis ringkasan sambil merujuk bagian dokumen.[^raffel2020][^lewis2020]
- **Pengenalan ucapan / multimodal:** encoder memproses sinyal non-teks, decoder menulis teks dengan cross-attention yang sama secara struktural.

---

## 5. Formulasi Matematis dan Persamaan

### 5.0 Tabel notasi

| Simbol | Arti | Ukuran / domain |
|---|---|---|
| $m$ | panjang urutan sumber | bilangan bulat |
| $n$ | panjang urutan target (masukan decoder) | bilangan bulat |
| $d_{\text{model}}$ | dimensi representasi utama | mis. 512 |
| $h$ | jumlah head | mis. 8 |
| $d_k, d_v$ | dimensi key/query dan value per head | $d_k=d_v=d_{\text{model}}/h$ |
| $d_{\text{ff}}$ | dimensi tersembunyi FFN | mis. 2048 |
| $N$ | jumlah lapisan encoder = decoder | mis. 6 |
| $\lvert V\rvert$ | ukuran vocabulary | bilangan bulat |
| $\mathbf{X}$ | embedding sumber + positional encoding | $m\times d_{\text{model}}$ |
| $\mathbf{H}$ | memory (keluaran encoder teratas) | $m\times d_{\text{model}}$ |
| $\mathbf{S}$ | keadaan decoder | $n\times d_{\text{model}}$ |
| $\mathbf{Q},\mathbf{K},\mathbf{V}$ | query, key, value | $n\times d_k$ atau $m\times d_k$, dst. |
| $\mathbf{W}^Q,\mathbf{W}^K,\mathbf{W}^V,\mathbf{W}^O$ | matriks proyeksi yang dipelajari | lihat 5.3 |
| $\mathbf{M}$ | mask aditif (0 atau $-\infty$) | $n\times n$ atau $n\times m$ |
| $\mathbf{A}$ | bobot attention | baris berjumlah 1 |
| $\theta$ | seluruh parameter model | - |

### 5.1 Positional encoding sinusoidal

$$PE_{(pos,\,2i)}=\sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right),\qquad PE_{(pos,\,2i+1)}=\cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

- **Simbol:** $pos$ = indeks posisi token (0, 1, 2, ...); $i$ = indeks pasangan dimensi, $0\le i<d_{\text{model}}/2$; $d_{\text{model}}$ = dimensi embedding.[^vaswani2017]
- **Hubungan:** dimensi genap memakai sinus, dimensi ganjil memakai kosinus; frekuensi menurun secara geometris sepanjang indeks dimensi (dari periode $2\pi$ hingga $10000\cdot 2\pi$).
- **Cara membaca:** "Komponen ke-$2i$ posisi $pos$ adalah sinus dari $pos$ dibagi $10000$ pangkat $2i/d_{\text{model}}$."
- **Intuisi [Interpretasi]:** seperti jam dengan banyak jarum berkecepatan berbeda; kombinasinya menandai posisi secara unik. Penulis asli menduga bentuk ini memudahkan model mempelajari atensi berdasarkan posisi relatif.[^vaswani2017]
- **Asumsi:** panjang urutan tidak melebihi rentang yang bermakna; ia ditambahkan (bukan dikonkatenasi) ke embedding.
- **Peran:** memberi informasi urutan pada encoder **dan** decoder, karena attention murni tidak peka urutan. Embedding dikalikan $\sqrt{d_{\text{model}}}$ sebelum dijumlahkan.[^vaswani2017]

### 5.2 Scaled dot-product attention

$$\mathrm{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V},\mathbf{M})=\mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^{\top}}{\sqrt{d_k}}+\mathbf{M}\right)\mathbf{V}$$

- **Simbol:** $\mathbf{Q}\in\mathbb{R}^{n\times d_k}$, $\mathbf{K}\in\mathbb{R}^{m\times d_k}$, $\mathbf{V}\in\mathbb{R}^{m\times d_v}$; $\mathbf{M}\in\mathbb{R}^{n\times m}$ berisi $0$ (diizinkan) atau $-\infty$ (dilarang); softmax diterapkan **per baris**.
- **Hubungan:** $\mathbf{Q}\mathbf{K}^\top$ menghitung kecocokan setiap pasangan (query, key); pembagi $\sqrt{d_k}$ menormalkan skala; hasil softmax $\mathbf{A}\in\mathbb{R}^{n\times m}$ mengalikan $\mathbf{V}$ menghasilkan keluaran $n\times d_v$.
- **Cara membaca:** "Untuk tiap query, hitung dot product dengan semua key, bagi dengan akar $d_k$, tambahkan mask, softmax-kan menjadi bobot, lalu ambil rata-rata berbobot dari value."
- **Intuisi [Interpretasi]:** jika komponen $\mathbf{q}$ dan $\mathbf{k}$ independen dengan rerata 0 dan variansi 1, dot product berdeviasi baku $\sqrt{d_k}$; tanpa pembagian, nilai besar mendorong softmax ke wilayah jenuh dengan gradien sangat kecil.[^vaswani2017] Contoh numerik pada 7.2 memperlihatkan efeknya.
- **Asumsi:** argumen rasional di atas bersifat heuristik (komponen independen, variansi satuan); kondisi ini hanya pendekatan terhadap vektor sungguhan.
- **Peran:** inti dari ketiga jenis attention. Perbedaan encoder self-attn, decoder masked self-attn, dan cross-attn hanyalah **dari mana** $\mathbf{Q},\mathbf{K},\mathbf{V}$ berasal dan **apa** $\mathbf{M}$-nya.

### 5.3 Proyeksi dan multi-head attention

$$\text{head}_i=\mathrm{Attention}\big(\mathbf{Z}_q\mathbf{W}_i^{Q},\;\mathbf{Z}_{kv}\mathbf{W}_i^{K},\;\mathbf{Z}_{kv}\mathbf{W}_i^{V},\;\mathbf{M}\big)$$

$$\mathrm{MHA}(\mathbf{Z}_q,\mathbf{Z}_{kv},\mathbf{M})=\mathrm{Concat}(\text{head}_1,\dots,\text{head}_h)\,\mathbf{W}^{O}$$

- **Simbol:** $\mathbf{Z}_q\in\mathbb{R}^{n\times d_{\text{model}}}$ sumber query; $\mathbf{Z}_{kv}\in\mathbb{R}^{m\times d_{\text{model}}}$ sumber key dan value; $\mathbf{W}_i^Q,\mathbf{W}_i^K\in\mathbb{R}^{d_{\text{model}}\times d_k}$, $\mathbf{W}_i^V\in\mathbb{R}^{d_{\text{model}}\times d_v}$, $\mathbf{W}^O\in\mathbb{R}^{hd_v\times d_{\text{model}}}$.[^vaswani2017]
- **Hubungan:** tiap head memproyeksikan ke subruang berdimensi lebih kecil, menjalankan attention sendiri, lalu hasil $h$ head disambung (*concatenate*) dan dicampur oleh $\mathbf{W}^O$. Dengan $d_k=d_v=d_{\text{model}}/h$, biaya total mirip satu head berdimensi penuh.
- **Cara membaca:** "Tiap head melihat versi terproyeksi dari masukan; gabungkan semua head, lalu proyeksikan kembali ke $d_{\text{model}}$."
- **Intuisi [Interpretasi]:** head berbeda memungkinkan model memperhatikan beberapa jenis hubungan sekaligus (mis. kecocokan leksikal dan struktural).
- **Asumsi:** $d_{\text{model}}$ habis dibagi $h$ pada konfigurasi baku.
- **Peran dalam topik ini:**
  - Encoder self-attn: $\mathbf{Z}_q=\mathbf{Z}_{kv}=$ keluaran lapisan sebelumnya.
  - Decoder masked self-attn: $\mathbf{Z}_q=\mathbf{Z}_{kv}=\mathbf{S}$.
  - **Cross-attention: $\mathbf{Z}_q=\mathbf{S}_a$ (decoder), $\mathbf{Z}_{kv}=\mathbf{H}$ (encoder).**

### 5.4 Mask: causal dan padding

$$M^{\text{causal}}_{ij}=\begin{cases}0 & j\le i\\ -\infty & j>i\end{cases}\qquad\qquad M^{\text{src}}_{tj}=\begin{cases}0 & \text{token sumber } j \text{ bukan padding}\\ -\infty & \text{token sumber } j \text{ padding}\end{cases}$$

- **Simbol:** $i,t$ = indeks baris (posisi query); $j$ = indeks kolom (posisi key).
- **Hubungan:** $-\infty$ yang ditambahkan pada skor menghasilkan $e^{-\infty}=0$ setelah softmax, sehingga bobot posisi terlarang tepat nol dan sisa bobot dinormalkan ulang di antara posisi yang diizinkan.
- **Cara membaca:** "Posisi $i$ boleh melihat posisi $j$ hanya jika $j$ tidak lebih besar dari $i$." / "Posisi sumber padding tidak boleh dilihat siapa pun."
- **Intuisi:** causal mask menegakkan sifat autoregressive saat paralel; mask padding mencegah model memperhatikan token pengisi batch.
- **Asumsi:** pada implementasi nyata $-\infty$ diganti angka negatif sangat besar (mis. $-10^9$) agar stabil secara numerik; setiap baris harus menyisakan minimal satu posisi yang diizinkan.
- **Peran:** $M^{\text{causal}}$ dipakai di masked self-attn decoder; $M^{\text{src}}$ dipakai di self-attn encoder dan **cross-attention** (kolom = posisi sumber). Cross-attention tidak memakai causal mask.

### 5.5 Feed-forward network dan Add & Norm

$$\mathrm{FFN}(\mathbf{x})=\max(0,\;\mathbf{x}\mathbf{W}_1+\mathbf{b}_1)\,\mathbf{W}_2+\mathbf{b}_2$$

$$\mathrm{LN}(\mathbf{x})=\boldsymbol{\gamma}\odot\frac{\mathbf{x}-\mu}{\sqrt{\sigma^2+\varepsilon}}+\boldsymbol{\beta},\qquad \mu=\frac{1}{d}\sum_{k=1}^{d}x_k,\quad \sigma^2=\frac{1}{d}\sum_{k=1}^{d}(x_k-\mu)^2$$

$$\mathbf{y}=\mathrm{LN}\big(\mathbf{x}+\mathrm{Sublayer}(\mathbf{x})\big)$$

- **Simbol:** $\mathbf{W}_1\in\mathbb{R}^{d_{\text{model}}\times d_{\text{ff}}}$, $\mathbf{W}_2\in\mathbb{R}^{d_{\text{ff}}\times d_{\text{model}}}$; $\mu,\sigma^2$ = rerata dan variansi **per vektor posisi** (di sepanjang $d=d_{\text{model}}$ dimensi); $\boldsymbol{\gamma},\boldsymbol{\beta}$ = skala dan geser yang dipelajari; $\varepsilon$ = konstanta kecil penstabil; $\odot$ = perkalian elemen.[^vaswani2017][^ba2016]
- **Hubungan:** $\mathrm{FFN}$ memperluas ke $d_{\text{ff}}$, menerapkan ReLU, lalu menyempitkan lagi; $\mathrm{LN}$ menormalkan satu vektor posisi; Add & Norm menjumlahkan masukan dan keluaran sub-lapisan lalu menormalkan.
- **Cara membaca:** "Jumlahkan masukan dengan keluaran sub-lapisan, lalu normalkan hasilnya."
- **Intuisi [Interpretasi]:** residual menjaga jalur identitas sehingga informasi dari lapisan bawah (termasuk hasil cross-attention) tidak hilang; normalisasi menjaga skala aktivasi.
- **Asumsi:** bentuk *post-LN* seperti publikasi asli; varian pre-LN menggeser posisi LN ke sebelum sub-lapisan.[^xiong2020] Dimensi keluaran sub-lapisan harus sama dengan masukan.
- **Peran:** dipakai setelah **setiap** sub-lapisan di encoder (2) dan decoder (3).

### 5.6 Komposisi lapisan encoder dan decoder (aliran informasi formal)

**Encoder** (untuk $l=1,\dots,N$, dengan $\mathbf{H}^{(0)}=\mathbf{X}$):

$$\mathbf{U}^{(l)}=\mathrm{LN}\Big(\mathbf{H}^{(l-1)}+\mathrm{MHA}\big(\mathbf{H}^{(l-1)},\mathbf{H}^{(l-1)},\mathbf{M}^{\text{src}}\big)\Big),\qquad \mathbf{H}^{(l)}=\mathrm{LN}\Big(\mathbf{U}^{(l)}+\mathrm{FFN}\big(\mathbf{U}^{(l)}\big)\Big)$$

**Memory:** $\mathbf{H}\equiv\mathbf{H}^{(N)}$.

**Decoder** (untuk $l=1,\dots,N$, dengan $\mathbf{S}^{(0)}=$ embedding target tergeser + positional encoding):

$$\begin{aligned}
\mathbf{S}_a^{(l)}&=\mathrm{LN}\Big(\mathbf{S}^{(l-1)}+\mathrm{MHA}\big(\mathbf{S}^{(l-1)},\mathbf{S}^{(l-1)},\mathbf{M}^{\text{causal}}\big)\Big)\\
\mathbf{S}_b^{(l)}&=\mathrm{LN}\Big(\mathbf{S}_a^{(l)}+\mathrm{MHA}\big(\mathbf{S}_a^{(l)},\;\mathbf{H},\;\mathbf{M}^{\text{src}}\big)\Big)\\
\mathbf{S}^{(l)}&=\mathrm{LN}\Big(\mathbf{S}_b^{(l)}+\mathrm{FFN}\big(\mathbf{S}_b^{(l)}\big)\Big)
\end{aligned}$$

- **Simbol:** superskrip $(l)$ = indeks lapisan; $\mathbf{U}^{(l)}$ = keadaan antara di encoder; $\mathbf{S}_a^{(l)},\mathbf{S}_b^{(l)}$ = keadaan antara setelah sub-lapisan ke-1 dan ke-2 decoder.
- **Hubungan kunci:** pada baris kedua decoder, argumen kedua dan ketiga MHA adalah $\mathbf{H}$ **yang sama untuk semua $l$**, sedangkan argumen pertama (query) berubah per lapisan. Parameter MHA tiap lapisan berbeda, sehingga proyeksi $\mathbf{H}\mathbf{W}^K_{(l)}$ dan $\mathbf{H}\mathbf{W}^V_{(l)}$ berbeda per lapisan.[^vaswani2017]
- **Cara membaca:** "Decoder lapisan $l$: (1) rangkum target dengan memandang ke kiri; (2) tanya ke memory encoder; (3) olah dengan FFN. Setiap langkah dibungkus residual dan normalisasi."
- **Intuisi [Interpretasi]:** $\mathbf{H}$ adalah "buku rujukan" tetap; setiap lapisan decoder memiliki "pertanyaan" yang makin matang karena $\mathbf{S}$ makin kaya.
- **Asumsi:** $\mathbf{M}^{\text{src}}$ pada cross-attention berdimensi $n\times m$ (kolom = sumber).
- **Peran:** inilah definisi formal *encoder-decoder information flow* pada Transformer lengkap.

### 5.7 Distribusi keluaran dan fungsi loss

$$\mathbf{p}_t=\mathrm{softmax}\big(\mathbf{s}_t^{(N)}\mathbf{W}_{\text{out}}+\mathbf{b}\big)\in\mathbb{R}^{|V|},\qquad \mathcal{L}(\theta)=-\frac{1}{\lvert\mathcal{T}\rvert}\sum_{(\mathbf{x},\mathbf{y}^\ast)}\sum_{t=1}^{n}\log p_\theta\big(y^\ast_t\mid y^\ast_{<t},\mathbf{x}\big)$$

- **Simbol:** $\mathbf{s}_t^{(N)}$ = baris ke-$t$ keluaran decoder teratas; $\mathbf{W}_{\text{out}}\in\mathbb{R}^{d_{\text{model}}\times|V|}$; $y_t^\ast$ = token target sebenarnya; $\lvert\mathcal{T}\rvert$ = jumlah token target non-padding dalam batch; $p_\theta(y^\ast_t\mid\cdot)$ = komponen $\mathbf{p}_t$ pada indeks $y^\ast_t$.
- **Hubungan:** Loss adalah *negative log-likelihood* dari faktorisasi autoregressive pada 1.3. Publikasi asli mengikat $\mathbf{W}_{\text{out}}$ dengan matriks embedding (*weight tying*)[^press2017] dan memakai *label smoothing* $\epsilon_{ls}=0.1$.[^vaswani2017][^szegedy2016]
- **Cara membaca:** "Loss adalah rata-rata negatif log peluang yang diberikan model pada token yang benar, di setiap posisi target."
- **Intuisi:** model dihukum tinggi bila memberi peluang kecil pada token yang benar.
- **Asumsi:** teacher forcing (histori target benar); padding target di-*mask* dari penjumlahan.
- **Peran:** satu-satunya sinyal pelatihan; gradiennya mengalir ke encoder lewat cross-attention (lihat 4.6 dan diagram 6.5).

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Arsitektur lengkap

```mermaid
flowchart TB
    subgraph ENC["ENCODER - diulang N kali"]
        direction TB
        X["Token sumber x1 sampai xm"] --> E1["Embedding + Positional Encoding"]
        E1 --> EA["Self-Attention tanpa causal mask"]
        EA --> EN1["Add dan LayerNorm"]
        EN1 --> EF["Feed-Forward Network"]
        EF --> EN2["Add dan LayerNorm"]
    end
    EN2 --> H["Memory H - keluaran encoder teratas, m x d_model"]
    subgraph DEC["DECODER - diulang N kali"]
        direction TB
        Y["Token target tergeser BOS, y1 sampai y(n-1)"] --> D1["Embedding + Positional Encoding"]
        D1 --> DA["Masked Self-Attention"]
        DA --> DN1["Add dan LayerNorm"]
        DN1 --> CA["Cross-Attention"]
        CA --> DN2["Add dan LayerNorm"]
        DN2 --> DF["Feed-Forward Network"]
        DF --> DN3["Add dan LayerNorm"]
    end
    H -- "K dan V" --> CA
    DN3 --> L["Linear + Softmax"]
    L --> P["Distribusi peluang token berikutnya atas vocabulary"]
```

**Penjelasan.** Blok kiri-atas adalah satu lapisan encoder, blok bawah satu lapisan decoder (keduanya diulang $N$ kali). Panah berlabel "K dan V" adalah jembatan encoder-decoder: memory $\mathbf{H}$ masuk ke cross-attention. Query tidak digambar sebagai panah terpisah karena berasal dari alur decoder (`DN1` ke `CA`). Pada model sebenarnya, panah dari `H` masuk ke cross-attention di **setiap** lapisan decoder, bukan hanya satu kali.

### 6.2 Anatomi cross-attention

```mermaid
flowchart LR
    S["S - keadaan decoder, n x d_model"] -->|"kali W_Q"| Q["Q: n x d_k"]
    H["H - memory encoder, m x d_model"] -->|"kali W_K"| K["K: m x d_k"]
    H -->|"kali W_V"| V["V: m x d_v"]
    Q --> SC["Skor QK^T dibagi sqrt d_k, ukuran n x m"]
    K --> SC
    SC --> MK["Tambahkan mask padding sumber"]
    MK --> SM["Softmax per baris menjadi A, n x m"]
    SM --> CTX["A kali V: n x d_v"]
    V --> CTX
    CTX --> OUT["Proyeksi W_O lalu Add dan LayerNorm"]
```

**Penjelasan.** Perhatikan asal tiap matriks: Q dari $\mathbf{S}$ (target), K dan V dari $\mathbf{H}$ (sumber). Matriks skor berukuran $n\times m$ menghubungkan setiap posisi target dengan setiap posisi sumber. Softmax per baris menghasilkan distribusi atensi; mengalikannya dengan V mengembalikan konteks sumber berukuran $n\times d_v$ (panjang mengikuti target).

### 6.3 Urutan interaksi saat inferensi

```mermaid
sequenceDiagram
    autonumber
    participant U as Pengguna
    participant ENC as Encoder
    participant MEM as Memory K dan V
    participant DEC as Decoder
    U->>ENC: kalimat sumber x1 sampai xm
    ENC->>MEM: H dihitung sekali lalu K dan V tiap lapisan disimpan
    loop langkah t = 1 sampai EOS
        DEC->>DEC: masked self-attention atas token yang sudah dihasilkan
        DEC->>MEM: query cross-attention
        MEM-->>DEC: konteks sumber
        DEC->>U: token y_t
    end
```

**Penjelasan.** Encoder hanya bekerja satu kali. Di dalam loop, decoder berulang kali berinteraksi dengan memory yang tidak berubah. Setiap token baru menjadi masukan langkah berikutnya, sehingga dekoding bersifat sekuensial.

### 6.4 Siklus dekoding (diagram keadaan)

```mermaid
stateDiagram-v2
    [*] --> Encode
    Encode --> Langkah: H tersedia
    Langkah --> SelfAttn
    SelfAttn --> CrossAttn
    CrossAttn --> FFN
    FFN --> Prediksi
    Prediksi --> Langkah: token bukan EOS
    Prediksi --> [*]: token EOS
```

**Penjelasan.** Keadaan `SelfAttn`, `CrossAttn`, dan `FFN` mewakili ketiga sub-lapisan decoder (diulang untuk tiap lapisan). `Encode` hanya dilewati sekali di awal.

### 6.5 Jalur gradien saat pelatihan

```mermaid
flowchart RL
    LOSS["Loss"] --> OUT["Linear + Softmax"]
    OUT --> DECT["Decoder lapisan teratas"]
    DECT --> CA["Cross-Attention di tiap lapisan decoder"]
    CA -->|"gradien lewat K dan V"| H["Memory H"]
    H --> ENCT["Encoder lapisan N sampai 1"]
```

**Penjelasan.** Gradien mencapai parameter encoder hanya melalui K dan V cross-attention (jalur Q berakhir di decoder).

### 6.6 Ilustrasi teks: peta atensi dan causal mask

Causal mask untuk $n=4$ (✓ = diizinkan):

```text
            kunci j=1  j=2  j=3  j=4
query i=1      ✓    ✗    ✗    ✗
query i=2      ✓    ✓    ✗    ✗
query i=3      ✓    ✓    ✓    ✗
query i=4      ✓    ✓    ✓    ✓
```

Peta cross-attention $n\times m$ (ilustrasi; bobot rekaan, baris berjumlah 1):

```text
                  "I"   "love"  "cats"
y1 "Saya"        0.80    0.10    0.10
y2 "suka"        0.10    0.75    0.15
y3 "kucing"      0.05    0.15    0.80
```

---

## 7. Contoh Numerik dan Ilustrasi Praktis

> [!example] Semua angka di bagian ini adalah **[Ilustrasi]** buatan. Dimensi sengaja dikecilkan ($d_{\text{model}}=4$, $d_k=d_v=2$, satu head) agar dapat dihitung manual.

### 7.1 Efek causal mask pada softmax

Misalkan skor terskala $\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k}$ pada masked self-attention dengan $n=3$ adalah:

$$\mathbf{E}=\begin{bmatrix}1.0&3.0&2.0\\2.0&1.0&0.5\\0.0&1.0&2.0\end{bmatrix}$$

Setelah menambahkan $\mathbf{M}^{\text{causal}}$, entri $j>i$ menjadi $-\infty$:

- **Baris 1:** hanya kolom 1 yang diizinkan, softmax satu elemen sama dengan $[1,0,0]$. (Skor 3.0 pada kolom 2 diabaikan karena itu masa depan.)
- **Baris 2:** softmax$(2.0,1.0)$: $e^{2}=7.389$, $e^{1}=2.718$, jumlah $=10.107$, sehingga bobot $=[0.7311,\;0.2689,\;0]$.
- **Baris 3:** softmax$(0,1,2)$: $1,\,2.718,\,7.389$; jumlah $=11.107$, sehingga bobot $=[0.0900,\;0.2447,\;0.6652]$.

**Interpretasi.** Setiap baris tetap berjumlah 1, tetapi bobot untuk posisi masa depan tepat 0. Baris 1 tidak bisa "memilih" kolom 2 walaupun skornya tertinggi: inilah yang mencegah kebocoran jawaban saat teacher forcing.

### 7.2 Cross-attention langkah demi langkah

**Data.** Sumber punya $m=3$ token. Memory (keluaran encoder) dan keadaan decoder untuk satu posisi target:

$$\mathbf{H}=\begin{bmatrix}1&0&1&0\\0&1&0&1\\1&1&0&0\end{bmatrix},\qquad \mathbf{s}=[1,\;0,\;1,\;0]$$

Matriks proyeksi (nilai rekaan):

$$\mathbf{W}^Q=\mathbf{W}^K=\begin{bmatrix}1&0\\0&1\\1&0\\0&1\end{bmatrix},\quad \mathbf{W}^V=\begin{bmatrix}1&0\\0&1\\1&1\\0&0\end{bmatrix},\quad \mathbf{W}^O=\begin{bmatrix}1&0&1&0\\0&1&0&1\end{bmatrix}$$

**Langkah 1: proyeksi K dan V dari encoder.** Perkalian baris-vektor dengan matriks sama dengan menjumlahkan baris-baris matriks yang sesuai dengan komponen bernilai 1.

- $\mathbf{k}_1=\mathbf{h}_1\mathbf{W}^K=[1,0]+[1,0]=[2,0]$; $\mathbf{k}_2=[0,1]+[0,1]=[0,2]$; $\mathbf{k}_3=[1,0]+[0,1]=[1,1]$.
- $\mathbf{v}_1=\mathbf{h}_1\mathbf{W}^V=[1,0]+[1,1]=[2,1]$; $\mathbf{v}_2=[0,1]+[0,0]=[0,1]$; $\mathbf{v}_3=[1,0]+[0,1]=[1,1]$.

$$\mathbf{K}=\begin{bmatrix}2&0\\0&2\\1&1\end{bmatrix},\qquad \mathbf{V}=\begin{bmatrix}2&1\\0&1\\1&1\end{bmatrix}$$

**Langkah 2: query dari decoder.** $\mathbf{q}=\mathbf{s}\mathbf{W}^Q=[1,0]+[1,0]=[2,0]$.

**Langkah 3: skor dan penskalaan.** $\mathbf{q}\mathbf{K}^\top=[2\cdot2+0,\;0+0,\;2\cdot1+0]=[4,\;0,\;2]$. Dibagi $\sqrt{d_k}=\sqrt2\approx1.4142$: $[2.8284,\;0,\;1.4142]$. (Tidak ada token padding, jadi $\mathbf{M}^{\text{src}}=\mathbf{0}$.)

**Langkah 4: softmax.** $e^{2.8284}\approx16.918$, $e^{0}=1$, $e^{1.4142}\approx4.113$; jumlah $\approx22.031$:

$$\boldsymbol{\alpha}\approx[0.7679,\;0.0454,\;0.1867]\quad(\text{jumlah}=1)$$

**Langkah 5: konteks.** $\mathbf{c}=\sum_j\alpha_j\mathbf{v}_j$:

- Komponen 1: $0.7679(2)+0.0454(0)+0.1867(1)\approx1.7225$
- Komponen 2: $0.7679(1)+0.0454(1)+0.1867(1)=1.0000$

$\mathbf{c}\approx[1.7225,\;1.0000]$. (Komponen 2 pasti 1 karena semua value punya komponen kedua 1 dan bobot berjumlah 1: *sanity check* yang berguna.)

**Langkah 6: proyeksi keluaran.** $\mathbf{o}=\mathbf{c}\mathbf{W}^O=[1.7225,\;1.0,\;1.7225,\;1.0]$.

**Langkah 7: Add & Norm.** $\mathbf{s}+\mathbf{o}=[2.7225,\;1.0,\;2.7225,\;1.0]$. Rerata $\mu=7.445/4=1.86125$; deviasi $=[+0.86125,\,-0.86125,\,+0.86125,\,-0.86125]$; $\sigma^2=0.86125^2\approx0.7418$, $\sigma\approx0.86125$. Dengan $\boldsymbol{\gamma}=\mathbf{1}$, $\boldsymbol{\beta}=\mathbf{0}$, dan $\varepsilon$ diabaikan (efeknya sekitar $10^{-5}$ pada contoh ini):

$$\mathrm{LN}(\mathbf{s}+\mathbf{o})\approx[1,\;-1,\;1,\;-1]$$

**Interpretasi.**

- Query $[2,0]$ paling selaras dengan key 1 ($[2,0]$), sehingga token sumber 1 mendapat 76,8% perhatian; token sumber 3 (skor sedang) 18,7%; token 2 (tegak lurus) hanya 4,5%.
- Konteks $\mathbf{c}$ lebih dekat ke $\mathbf{v}_1=[2,1]$ daripada ke value lain: informasi dari token sumber 1 dominan "mengalir" ke posisi target ini.
- **Mengapa penskalaan penting.** Tanpa pembagian $\sqrt{d_k}$, softmax$([4,0,2])\approx[0.8668,\;0.0159,\;0.1173]$: lebih tajam dan lebih jenuh. Dengan $d_k$ besar (mis. 64), efek ini jauh lebih ekstrem sehingga gradien menyusut.[^vaswani2017]

### 7.3 Bookkeeping dimensi dan parameter pada konfigurasi base

**Skenario [Ilustrasi]:** $m=10$ token sumber, $n=7$ token target, $d_{\text{model}}=512$, $h=8$, $d_k=d_v=64$, $d_{\text{ff}}=2048$, $N=6$.[^vaswani2017]

| Tensor (satu lapisan decoder, cross-attention) | Ukuran |
|---|---|
| $\mathbf{H}$ | $10\times512$ |
| $\mathbf{S}_a$ (query sumber) | $7\times512$ |
| $\mathbf{Q}$ (semua head) / per head | $7\times512$ / $7\times64$ |
| $\mathbf{K},\mathbf{V}$ (semua head) / per head | $10\times512$ / $10\times64$ |
| Skor $\mathbf{A}$ per head | $7\times10$ |
| Total bobot attention (8 head) | $8\times70=560$ |
| Konteks gabungan sebelum $\mathbf{W}^O$ | $7\times512$ |
| Keluaran setelah $\mathbf{W}^O$ | $7\times512$ |

**Jumlah parameter** (mengabaikan bias dan LayerNorm):

- Satu MHA: $4\times512\times512=1{,}048{,}576$ (proyeksi Q, K, V, O; setiap head $512\times64$, 8 head menyusun $512\times512$).
- FFN: $2\times512\times2048=2{,}097{,}152$.
- Lapisan encoder: $1{,}048{,}576+2{,}097{,}152=3{,}145{,}728$; tumpukan 6 lapisan: $18{,}874{,}368$.
- Lapisan decoder (2 MHA + FFN): $2\times1{,}048{,}576+2{,}097{,}152=4{,}194{,}304$; tumpukan 6 lapisan: $25{,}165{,}824$.
- Dari angka tersebut, seluruh cross-attention decoder: $6\times1{,}048{,}576=6{,}291{,}456$ parameter.

**Interpretasi.** Cross-attention menyumbang sekitar seperempat parameter tumpukan decoder per lapisan ($1{,}048{,}576/4{,}194{,}304=0.25$), dan ukuran skornya ($n\times m$) tidak bergantung pada jumlah parameter, hanya pada panjang masukan.

---

## 8. Ringkasan dan Poin Utama

- Transformer seq2seq terdiri dari **encoder** (memahami sumber, menghasilkan memory $\mathbf{H}$) dan **decoder** (menulis target autoregressive).
- **Satu-satunya jembatan langsung** sumber → target adalah **cross-attention**: $\mathbf{Q}=\mathbf{S}\mathbf{W}^Q$ dari decoder, $\mathbf{K}=\mathbf{H}\mathbf{W}^K$ dan $\mathbf{V}=\mathbf{H}\mathbf{W}^V$ dari encoder.
- $\mathbf{H}$ adalah keluaran encoder **teratas**, dibaca oleh **semua** lapisan decoder, masing-masing dengan proyeksi sendiri.
- Tiga jenis attention hanya berbeda pada asal Q/K/V dan mask: encoder self-attn (dua arah), decoder masked self-attn (causal), cross-attn (tanpa causal mask, hanya padding).
- Pelatihan paralel (teacher forcing + causal mask); inferensi sekuensial, dengan K/V cross-attention dapat di-cache.
- Gradien sampai ke encoder **melalui** K dan V cross-attention.
- Cross-attention berkompleksitas $O(nmd)$ dan menjaga panjang jalur $O(1)$ antar-posisi sumber-target.
- Bobot attention berguna untuk diagnosis tetapi bukan penjelasan kausal otomatis.[^jain2019]

---

## 9. Quick Reference Card (Cheatsheet)

**Definisi kunci**

| Istilah | Satu baris |
|---|---|
| Memory $\mathbf{H}$ | Keluaran encoder teratas, $m\times d_{\text{model}}$ |
| Cross-attention | Q dari decoder, K dan V dari $\mathbf{H}$ |
| Masked self-attn | Causal mask; posisi $i$ melihat $j\le i$ |
| Teacher forcing | Masukan decoder = target tergeser kanan (awal BOS) |
| KV cache | Simpan K dan V yang tidak berubah antar-langkah |

**Persamaan esensial**

$$\mathrm{Attn}(\mathbf{Q},\mathbf{K},\mathbf{V},\mathbf{M})=\mathrm{softmax}\!\Big(\tfrac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}+\mathbf{M}\Big)\mathbf{V}$$

$$\mathrm{MHA}=\mathrm{Concat}(\text{head}_1..\text{head}_h)\mathbf{W}^O,\qquad \mathrm{FFN}(\mathbf{x})=\max(0,\mathbf{x}\mathbf{W}_1+\mathbf{b}_1)\mathbf{W}_2+\mathbf{b}_2$$

$$\mathbf{S}_b=\mathrm{LN}\big(\mathbf{S}_a+\mathrm{MHA}(\mathbf{S}_a,\mathbf{H},\mathbf{H};\mathbf{M}^{\text{src}})\big)\quad\text{(cross-attention)}$$

$$p_\theta(\mathbf{y}\mid\mathbf{x})=\prod_t p_\theta(y_t\mid y_{<t},\mathbf{x})$$

**Ukuran (shape)**

| Objek | Shape |
|---|---|
| $\mathbf{H}$ | $m\times d_{\text{model}}$ |
| $\mathbf{S}$ | $n\times d_{\text{model}}$ |
| $\mathbf{Q},\mathbf{K},\mathbf{V}$ (per head, cross) | $n\times d_k,\;m\times d_k,\;m\times d_v$ |
| Skor cross-attn $\mathbf{A}$ | $n\times m$ (baris = target, kolom = sumber) |
| Keluaran cross-attn | $n\times d_{\text{model}}$ |

**Proses**

1. Encode sumber sekali, hasilkan $\mathbf{H}$ (cache K, V cross tiap lapisan).
2. Untuk tiap langkah $t$: masked self-attn, cross-attn, FFN, linear + softmax, pilih token.
3. Berhenti di EOS.

**Parameter baku (base)** [^vaswani2017]

| Parameter | Nilai | Fungsi |
|---|---|---|
| $N$ | 6 | jumlah lapisan encoder/decoder |
| $d_{\text{model}}$ | 512 | dimensi representasi |
| $h$ | 8 | jumlah head |
| $d_k=d_v$ | 64 | dimensi per head |
| $d_{\text{ff}}$ | 2048 | dimensi tersembunyi FFN |
| dropout | 0.1 | regularisasi |
| $\epsilon_{ls}$ | 0.1 | label smoothing |

**Prinsip fundamental:** sumber hanya memengaruhi target lewat $\mathbf{H}$ dan cross-attention; causal mask hanya pada sisi target; encoder dilatih lewat gradien dari K dan V.

---

## 10. Knowledge Assessment

**Soal 1 (Konseptual).** Lengkapi: untuk (a) self-attention encoder, (b) masked self-attention decoder, dan (c) cross-attention, sebutkan sumber Q, K, V serta mask yang dipakai. Lalu jelaskan mengapa cross-attention tidak memakai causal mask.

**Soal 2 (Numerik).** Pada model $d_{\text{model}}=512$, $h=8$, $N=6$, dengan $m=8$ token sumber dan $n=5$ token target: (a) berapa ukuran matriks skor cross-attention per head dan total jumlah bobot attention pada satu lapisan decoder? (b) berapa jumlah parameter satu blok cross-attention (tanpa bias)? (c) jika K dan V cross-attention semua lapisan decoder di-*cache*, berapa banyak bilangan yang disimpan?

**Soal 3 (Numerik).** Pada satu head cross-attention, $d_k=4$, dan skor mentah $\mathbf{q}\mathbf{K}^\top=[4,\,2,\,0]$ untuk tiga token sumber tanpa padding. Value: $\mathbf{v}_1=[1,0]$, $\mathbf{v}_2=[0,1]$, $\mathbf{v}_3=[1,1]$. Hitung bobot attention dan vektor konteks.

**Soal 4 (Analitis).** Mengapa causal mask diperlukan pada pelatihan padahal seluruh target sudah diketahui? Apa yang terjadi pada pelatihan dan inferensi jika mask dihapus?

**Soal 5 (Analitis).** (a) Tunjukkan semua jalur melalui mana gradien loss mencapai parameter encoder. (b) Apa yang terjadi pada model jika seluruh sub-lapisan cross-attention dihapus?

---

## 11. Jawaban dan Penjelasan Asesmen

**Jawaban Soal 1.**

| Sub-lapisan | Q | K | V | Mask |
|---|---|---|---|---|
| (a) Self-attn encoder | keluaran lapisan encoder sebelumnya | idem | idem | padding sumber |
| (b) Masked self-attn decoder | keadaan decoder $\mathbf{S}$ | $\mathbf{S}$ | $\mathbf{S}$ | causal (+ padding target) |
| (c) Cross-attention | $\mathbf{S}_a$ (decoder) | $\mathbf{H}$ | $\mathbf{H}$ | padding sumber saja |

Cross-attention tidak butuh causal mask karena seluruh kalimat sumber sudah tersedia sebelum dekoding dimulai; tidak ada "masa depan" sumber yang perlu disembunyikan. Posisi target $t$ boleh dan sebaiknya melihat seluruh sumber. Causal mask bertujuan menegakkan urutan autoregressive pada **target**, yang hanya relevan pada self-attention decoder.

**Jawaban Soal 2.**

(a) Skor per head berukuran $n\times m=5\times8$ (baris = target, kolom = sumber). Total pada 8 head: $8\times5\times8=320$ bobot.

(b) Empat proyeksi $d_{\text{model}}\times d_{\text{model}}$ (gabungan per head untuk Q, K, V, ditambah $\mathbf{W}^O$): $4\times512\times512=1{,}048{,}576$ parameter.

(c) Per lapisan: K dan V masing-masing $8\times512=4096$ bilangan, jadi $2\times4096=8192$. Untuk $N=6$ lapisan: $6\times8192=49{,}152$ bilangan.

**Jawaban Soal 3.**

Skala: $\sqrt{d_k}=2$, skor terskala $=[2,\,1,\,0]$. Softmax: $e^2=7.389$, $e^1=2.718$, $e^0=1$; jumlah $=11.107$. Bobot: $\alpha=[0.6652,\;0.2447,\;0.0900]$ (jumlah 1).

Konteks: komponen 1 $=0.6652(1)+0.2447(0)+0.0900(1)=0.7553$; komponen 2 $=0.6652(0)+0.2447(1)+0.0900(1)=0.3348$ (pembulatan). Jadi $\mathbf{c}\approx[0.7553,\;0.3348]$. Interpretasi: token sumber 1 paling relevan (66,5%), sehingga konteks paling dekat dengan $\mathbf{v}_1$ pada komponen pertama.

**Jawaban Soal 4.**

Saat pelatihan, seluruh $n$ posisi dihitung paralel dalam satu forward pass. Tanpa mask, query posisi $t$ dapat melihat key/value posisi $t+1,\dots,n$, termasuk token yang justru harus diprediksi; model dapat belajar menyalin token berikutnya dan loss turun mendekati nol tanpa benar-benar belajar memodelkan bahasa target. Pada inferensi, token masa depan tidak ada, sehingga model yang dilatih dengan kebocoran itu gagal (ketidaksesuaian distribusi pelatihan-inferensi). Causal mask membuat perhitungan paralel pada pelatihan setara dengan perhitungan sekuensial pada inferensi: prediksi posisi $t$ hanya bergantung pada $y_{<t}$ dan $\mathbf{x}$.[^vaswani2017]

**Jawaban Soal 5.**

(a) Jalur: loss $\to$ Linear+Softmax $\to$ decoder teratas $\to$ ... $\to$ cross-attention di tiap lapisan decoder $\to$ $\mathbf{K}=\mathbf{H}\mathbf{W}^K$ dan $\mathbf{V}=\mathbf{H}\mathbf{W}^V$ $\to$ $\mathbf{H}$ $\to$ encoder lapisan $N$ sampai 1 $\to$ embedding sumber. Jalur Q tidak mengalir ke encoder karena Q dihitung dari keadaan decoder. Jika embedding diikat (weight tying) antara sumber, target, dan keluaran, ada jalur tambahan melalui tabel embedding bersama.[^press2017]

(b) Tanpa cross-attention, keluaran decoder tidak bergantung pada $\mathbf{x}$: model menjadi *language model* tak bersyarat $p(\mathbf{y})$. Encoder terputus dari loss sehingga tidak menerima gradien dan tidak berkontribusi. Model tidak mampu melakukan terjemahan atau ringkasan, karena tidak ada jalur informasi dari sumber ke target.

---

## 12. Referensi

[^vaswani2017]: Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS 2017. https://arxiv.org/abs/1706.03762
[^sutskever2014]: Sutskever, I., Vinyals, O., Le, Q. V. (2014). *Sequence to Sequence Learning with Neural Networks*. https://arxiv.org/abs/1409.3215
[^cho2014]: Cho, K., et al. (2014). *Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation*. https://arxiv.org/abs/1406.1078
[^bahdanau2014]: Bahdanau, D., Cho, K., Bengio, Y. (2014). *Neural Machine Translation by Jointly Learning to Align and Translate*. https://arxiv.org/abs/1409.0473
[^luong2015]: Luong, M.-T., Pham, H., Manning, C. D. (2015). *Effective Approaches to Attention-based Neural Machine Translation*. https://arxiv.org/abs/1508.04025
[^ba2016]: Ba, J. L., Kiros, J. R., Hinton, G. E. (2016). *Layer Normalization*. https://arxiv.org/abs/1607.06450
[^he2016]: He, K., Zhang, X., Ren, S., Sun, J. (2015). *Deep Residual Learning for Image Recognition*. https://arxiv.org/abs/1512.03385
[^press2017]: Press, O., Wolf, L. (2016). *Using the Output Embedding to Improve Language Models*. https://arxiv.org/abs/1608.05859
[^szegedy2016]: Szegedy, C., et al. (2015). *Rethinking the Inception Architecture for Computer Vision* (label smoothing). https://arxiv.org/abs/1512.00567
[^xiong2020]: Xiong, R., et al. (2020). *On Layer Normalization in the Transformer Architecture*. https://arxiv.org/abs/2002.04745
[^raffel2020]: Raffel, C., et al. (2019). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (T5). https://arxiv.org/abs/1910.10683
[^lewis2020]: Lewis, M., et al. (2019). *BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension*. https://arxiv.org/abs/1910.13461
[^jain2019]: Jain, S., Wallace, B. C. (2019). *Attention is not Explanation*. https://arxiv.org/abs/1902.10186
[^okf-datahub]: DataHub documentation. *What is OKF (Open Knowledge Format)?* (ringkasan sekunder spesifikasi OKF 0.3, diperiksa terhadap spesifikasi pada 2026-12-07). https://docs.datahub.com/docs/standards/okf
[^okf-repo]: Open Knowledge Format project. Repositori resmi. https://github.com/open-knowledge-format/open-knowledge-format