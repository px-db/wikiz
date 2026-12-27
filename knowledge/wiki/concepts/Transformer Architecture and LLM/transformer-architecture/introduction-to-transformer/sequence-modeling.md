---
id: okf:concept:transformer-llm:transformer-architecture:introduction-to-transformer:sequence-modeling
title: Sequence Modeling
description: "Fondasi pemodelan sekuens: dari n-gram dan RNN/LSTM hingga attention, sebagai pengantar menuju arsitektur Transformer."
type: Learning Material
tags: [sequence-modeling, rnn, lstm, gru, attention, transformer, nlp, deep-learning]
status: draft
generated: { by: llm-assistant/unspecified, at: 2026-12-27T00:00:00Z }
x-material-chapter: "Introduction to Transformer"
x-material-language: id
sources:
  - id: okf-spec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: "Open Knowledge Format (OKF) Specification, v0.3"
  - id: elman1990
    resource: https://doi.org/10.1207/s15516709cog1402_1
    title: "Elman (1990), Finding Structure in Time"
  - id: rumelhart1986
    resource: https://doi.org/10.1038/323533a0
    title: "Rumelhart, Hinton & Williams (1986), Learning representations by back-propagating errors"
  - id: werbos1990
    resource: https://doi.org/10.1109/5.58337
    title: "Werbos (1990), Backpropagation through time: what it does and how to do it"
  - id: bengio1994
    resource: https://doi.org/10.1109/72.279181
    title: "Bengio, Simard & Frasconi (1994), Learning long-term dependencies with gradient descent is difficult"
  - id: hochreiter1997
    resource: https://doi.org/10.1162/neco.1997.9.8.1735
    title: "Hochreiter & Schmidhuber (1997), Long Short-Term Memory"
  - id: schuster1997
    resource: https://doi.org/10.1109/78.650093
    title: "Schuster & Paliwal (1997), Bidirectional recurrent neural networks"
  - id: bengio2003
    resource: https://www.jmlr.org/papers/v3/bengio03a.html
    title: "Bengio et al. (2003), A Neural Probabilistic Language Model"
  - id: pascanu2013
    resource: https://proceedings.mlr.press/v28/pascanu13.html
    title: "Pascanu, Mikolov & Bengio (2013), On the difficulty of training recurrent neural networks"
  - id: cho2014
    resource: https://arxiv.org/abs/1406.1078
    title: "Cho et al. (2014), Learning Phrase Representations using RNN Encoder-Decoder"
  - id: sutskever2014
    resource: https://arxiv.org/abs/1409.3215
    title: "Sutskever, Vinyals & Le (2014), Sequence to Sequence Learning with Neural Networks"
  - id: bahdanau2015
    resource: https://arxiv.org/abs/1409.0473
    title: "Bahdanau, Cho & Bengio (2015), Neural Machine Translation by Jointly Learning to Align and Translate"
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Vaswani et al. (2017), Attention Is All You Need"
  - id: goodfellow2016
    resource: https://www.deeplearningbook.org/
    title: "Goodfellow, Bengio & Courville (2016), Deep Learning, Ch. 10"
  - id: jurafsky-slp3
    resource: https://web.stanford.edu/~jurafsky/slp3/
    title: "Jurafsky & Martin, Speech and Language Processing, 3rd ed. draft"
  - id: bai2018
    resource: https://arxiv.org/abs/1803.01271
    title: "Bai, Kolter & Koltun (2018), An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling"
  - id: devlin2019
    resource: https://arxiv.org/abs/1810.04805
    title: "Devlin et al. (2019), BERT: Pre-training of Deep Bidirectional Transformers"
---


# Sequence Modeling

> [!abstract] Posisi materi dan tujuan pembelajaran
> Materi ini adalah topik **Sequence Modeling** dalam bab **Introduction to Transformer** (lihat [Introduction to Transformer](/introduction-to-transformer/index.md)). Setelah mempelajarinya, pembaca diharapkan mampu:
> 1. Menjelaskan mengapa data sekuens memerlukan perlakuan khusus dibandingkan data tabular biasa.
> 2. Memformalkan pemodelan sekuens secara probabilistik (*chain rule*, asumsi Markov, *autoregressive factorization*).
> 3. Menjelaskan mekanisme RNN, LSTM/GRU, dan encoder–decoder beserta keterbatasannya (*vanishing gradient*, *bottleneck*, komputasi sekuensial).
> 4. Menghitung probabilitas kalimat, *perplexity*, *forward pass* RNN, dan faktor penyusutan gradien secara numerik.
> 5. Menjelaskan mengapa keterbatasan tersebut memotivasi *attention* dan akhirnya arsitektur Transformer.[^vaswani2017]

> [!info] Catatan kepatuhan format (OKF v0.3 dan Obsidian)
> Spesifikasi **Open Knowledge Format (OKF)** telah diverifikasi terhadap repositori resmi `open-knowledge-format/open-knowledge-format` (v0.3, November 2026).[^okf-spec] Penerapannya pada dokumen ini:
> - Dokumen ini adalah satu **concept** OKF dengan *concept ID* `introduction-to-transformer/sequence-modeling`. Frontmatter YAML memuat `type` (satu-satunya kunci wajib, §4.1/§11), serta `title`, `description`, `tags` yang direkomendasikan.
> - Provenance menggunakan keluarga `sources` dan atribusi per-klaim melalui *footnote* berlabel `id` sumber (§5.1), bukan daftar `# Citations` gaya v0.1.
> - Trust/lifecycle: `generated` dicatat; **tanpa** `verified` sehingga *trust tier* dokumen adalah *unverified*; `status: draft` menandakan belum ada reviu manusia (§5.2–5.4). Ini deklarasi yang jujur, bukan kekurangan format.
> - *Cross-link* antar-concept memakai Markdown link standar berbentuk *bundle-relative* (`/introduction-to-transformer/...`, §6.1). Target yang belum ditulis diperbolehkan (*broken links tolerated*, §6.1).
> - `[[WikiLinks]]` dipakai **terbatas** sebagai ekstensi Obsidian di bagian navigasi; ini bukan konvensi inti OKF, tetapi tidak melanggar aturan conformance (§11) karena conformance hanya mengatur frontmatter dan berkas tereservasi.
> - **Keterbatasan yang diidentifikasi secara eksplisit**: (1) dokumen ini diserahkan sebagai berkas tunggal, sehingga struktur bundle fisik (`index.md`, `log.md`) tidak disertakan; (2) deklarasi `okf_version: "0.3"` menurut §8/§12 ditempatkan pada `index.md` root bundle, bukan pada dokumen konsep ini; (3) heading konvensional OKF `# Schema`/`# Computation` tidak relevan untuk materi ajar, sehingga body memakai struktur bebas yang diizinkan §4.2.

---

## 1. Pengetahuan Prasyarat dan Fondasi (Prerequisite Knowledge and Fundamentals)

### 1.1 Probabilitas: joint, conditional, dan chain rule

Pemodelan sekuens pada dasarnya adalah pemodelan **distribusi probabilitas atas urutan variabel**. Tiga konsep wajib:

- **Joint probability** $P(w_1, w_2, \dots, w_n)$: peluang seluruh urutan terjadi bersama-sama.
- **Conditional probability** $P(w_t \mid w_1, \dots, w_{t-1})$: peluang elemen ke-$t$ *diberikan* elemen-elemen sebelumnya.
- **Chain rule of probability**: identitas eksak yang memecah joint probability menjadi perkalian conditional probability (diformalkan di Bagian 5.1). Chain rule adalah "tulang punggung" semua *language model* autoregressive.

**Relevansi:** sebuah model sekuens dinyatakan "paham" terhadap data jika ia dapat memberikan probabilitas tinggi pada urutan yang masuk akal dan probabilitas rendah pada urutan yang tidak masuk akal.

### 1.2 Aljabar linear

- **Vektor dan matriks**: input dan keadaan tersembunyi (*hidden state*) direpresentasikan sebagai vektor; transformasi antar-ruang direpresentasikan sebagai matriks.
- **Perkalian matriks–vektor** $Wx$: kombinasi linear yang menjadi inti setiap lapisan jaringan saraf.
- **Norma vektor/matriks** $\lVert \cdot \rVert$ dan **nilai singular terbesar**: dipakai untuk menganalisis apakah gradien menyusut atau membesar saat mengalir melewati banyak langkah waktu (Bagian 5.5).
- **Operasi elemen-per-elemen (Hadamard product)** $\odot$: dipakai pada mekanisme *gating* LSTM/GRU.

### 1.3 Kalkulus dan optimisasi

- **Turunan parsial dan aturan rantai (chain rule of calculus)**: jangan tertukar dengan chain rule probabilitas. Aturan rantai kalkulus dipakai untuk menghitung gradien loss terhadap parameter melalui komposisi fungsi.
- **Backpropagation**: algoritma efisien untuk menerapkan aturan rantai pada jaringan saraf.[^rumelhart1986] Versinya untuk jaringan yang digelar sepanjang waktu disebut **Backpropagation Through Time (BPTT)**.[^werbos1990]
- **Gradient descent / SGD**: parameter diperbarui berlawanan arah gradien untuk meminimalkan loss.

### 1.4 Dasar jaringan saraf

Satu lapisan jaringan saraf = transformasi affine + fungsi aktivasi nonlinier:

$$
h = \phi(Wx + b)
$$

| Simbol | Makna |
|---|---|
| $x \in \mathbb{R}^{d_x}$ | vektor input |
| $W \in \mathbb{R}^{d_h \times d_x}$ | matriks bobot |
| $b \in \mathbb{R}^{d_h}$ | vektor bias |
| $\phi$ | aktivasi nonlinier, diterapkan elemen-per-elemen |
| $h \in \mathbb{R}^{d_h}$ | vektor aktivasi (output lapisan) |

Aktivasi yang relevan untuk materi ini:

| Aktivasi | Formula | Rentang | Maksimum turunan | Kegunaan tipikal |
|---|---|---|---|---|
| Sigmoid $\sigma$ | $\dfrac{1}{1+e^{-z}}$ | $(0,1)$ | $0{,}25$ (di $z=0$) | *gate* (bukaan 0–1) |
| Tanh | $\dfrac{e^{z}-e^{-z}}{e^{z}+e^{-z}}$ | $(-1,1)$ | $1$ (di $z=0$) | *hidden state* RNN |
| Softmax | $\dfrac{e^{z_i}}{\sum_j e^{z_j}}$ | $(0,1)$, total $=1$ | — | distribusi atas kosakata |

Fakta "maksimum turunan" ini tampak sepele, tetapi menjadi kunci matematis masalah *vanishing gradient* (Bagian 5.5).

### 1.5 Representasi teks: token, vocabulary, one-hot, embedding

- **Token**: unit diskret序列 — dapat berupa kata, subword, atau karakter. **Vocabulary** $V$ adalah himpunan semua token; $\lvert V \rvert$ adalah ukurannya.
- **One-hot vector**: vektor $\lvert V \rvert$ dimensi dengan satu elemen bernilai 1. Kelemahan: semua pasangan token berjarak sama (tidak ada notion kemiripan).
- **Embedding**: matriks $E \in \mathbb{R}^{\lvert V \rvert \times d_x}$ yang memetakan setiap token ke vektor padat berdimensi $d_x$; baris ke-$w$ dari $E$ adalah representasi token $w$. Embedding memungkinkan generalisasi antar-token yang mirip dan merupakan fondasi *neural language model*.[^bengio2003]

### 1.6 Notasi yang dipakai secara konsisten

| Simbol | Makna |
|---|---|
| $w_t$ | token pada posisi ke-$t$ |
| $w_{<t}$ | seluruh token sebelum posisi $t$ (yaitu $w_1,\dots,w_{t-1}$) |
| $n$ | panjang sekuens (jumlah langkah waktu) |
| $x_t \in \mathbb{R}^{d_x}$ | vektor input pada langkah $t$ (biasanya embedding $w_t$) |
| $h_t \in \mathbb{R}^{d_h}$ | *hidden state* RNN pada langkah $t$ |
| $c_t$ | *cell state* LSTM |
| $W_{xh}, W_{hh}, W_{hy}$ | matriks input→hidden, hidden→hidden, hidden→output |
| $\hat{y}_t$ | distribusi prediksi model pada langkah $t$ |
| $\mathcal{L}$ | fungsi loss (negative log-likelihood / cross-entropy) |
| $\theta$ | seluruh parameter model |
| $d$ | dimensi representasi model (di Transformer: $d_{\text{model}}$) |

> [!tip] Hubungan prasyarat dengan topik
> Probabilitas (1.1) mendefinisikan **apa yang dimodelkan**; aljabar linear (1.2) dan jaringan saraf (1.4) mendefinisikan **bagaimana memodelkannya**; kalkulus (1.3) mendefinisikan **bagaimana melatihnya**; representasi teks (1.5) mendefinisikan **apa inputnya**. Keempat pilar ini bertemu di persamaan RNN (Bagian 5.3).

---

## 2. Pernyataan Masalah dan Motivasi (Problem Statement and Motivation)

### 2.1 Masalah inti: urutan membawa makna

Sebagian besar metode machine learning klasik mengasumsikan data bersifat **i.i.d.** (*independent and identically distributed*) dan berdimensi tetap. Data sekuens melanggar kedua asumsi tersebut:

1. **Urutan menentukan makna.** "Kucing mengejar tikus" dan "Tikus mengejar kucing" berisi token identik, tetapi maknanya berlawanan. Model *bag-of-words* yang mengabaikan urutan tidak dapat membedakan keduanya.
2. **Panjang bervariasi.** Kalimat, rekaman suara, dan deret waktu tidak memiliki panjang tetap; model harus menerima input sepanjang apa pun.
3. **Dependensi antar-elemen, termasuk jarak jauh.** Contoh: *"Kunci yang saya letakkan di atas meja di ruang tamu kemarin sore akhirnya **hilang**."* — kata "hilang" bergantung pada "kunci" yang berjarak belasan token. Fenomena ini disebut **long-range dependency**.
4. **Elemen tidak independen.** Nilai saham hari ini berkorelasi dengan hari-hari sebelumnya; kata berikutnya bergantung pada kata-kata sebelumnya.

**Rumusan masalah:** bagaimana membangun model yang (a) menerima input panjang variabel, (b) menangkap dependensi antar-posisi termasuk jarak jauh, dan (c) dapat dilatih secara efisien pada data besar?

### 2.2 Keterbatasan pendekatan konvensional

| Pendekatan | Keterbatasan utama |
|---|---|
| **Model berbasis aturan / finite-state** | Tidak skalabel terhadap keragaman bahasa alami; rapuh terhadap variasi. |
| **n-gram (Markov orde $n{-}1$)** | Konteks terbatas pada $n{-}1$ token; jumlah konteks yang mungkin tumbuh $\lvert V \rvert^{n-1}$ sehingga estimasi menjadi sangat *sparse* (banyak konteks tak pernah terlihat); tidak ada generalisasi antar-kata yang mirip.[^jurafsky-slp3] |
| **MLP dengan jendela tetap** | Panjang konteks harus dipotong tetap; posisi berbeda memakai bobot berbeda (tidak ada *parameter sharing* antar-posisi); tetap tidak menangkap dependensi di luar jendela.[^bengio2003] |
| **Regresi deret waktu klasik (mis. ARIMA)** | Umumnya mengasumsikan linearitas dan (setelah differencing) stasioneritas; sulit menangkap pola nonlinier kompleks dan dependensi sangat panjang. |

### 2.3 Mengapa pendekatan neural sekuensial diperlukan — dan mengapa pada akhirnya tidak cukup

**Recurrent Neural Network (RNN)** menjawab masalah panjang variabel dan konteks tak terbatas secara *arsitektural*: sebuah *hidden state* merangkum seluruh masa lalu, dan bobot yang sama dipakai di setiap posisi.[^elman1990] Namun RNN membawa tiga masalah baru yang akan menjadi benang merah menuju Transformer:

1. **Vanishing/exploding gradient** — gradien yang mengalir mundur melewati banyak langkah waktu cenderung menyusut eksponensial (atau meledak), sehingga dependensi jauh sulit *dipelajari* meskipun secara arsitektural dapat *direpresentasikan*.[^bengio1994][^pascanu2013]
2. **Bottleneck encoder–decoder** — pada pemetaan sekuens-ke-sekuens, seluruh kalimat sumber dipaksa masuk ke satu vektor konteks berdimensi tetap; kualitas menurun untuk kalimat panjang.[^bahdanau2015]
3. **Komputasi sekuensial** — $h_t$ tidak dapat dihitung sebelum $h_{t-1}$ selesai, sehingga pelatihan tidak dapat diparalelkan sepanjang dimensi waktu; ini浪费了 kekuatan paralel GPU modern.[^vaswani2017]

### 2.4 Signifikansi praktis

Pemodelan sekuens adalah fondasi dari: *machine translation*, *speech recognition* dan *speech synthesis*, *language modeling* (inti chatbot/LLM), *text summarization*, *named entity recognition* dan POS tagging, prediksi deret waktu (keuangan, cuaca, permintaan energi), pemodelan musik, serta analisis sekuens biologis (DNA/protein).几乎 semua aplikasi NLP modern berdiri di atas konsep-konsep yang dibangun di bab ini.

---

## 3. Definisi dan Konsep Inti (Definitions and Core Concepts)

### 3.1 Definisi formal

> [!note] Definisi
> **Sequence (sekuens)** adalah tuple terurut $(w_1, w_2, \dots, w_n)$ dengan $w_t \in V$ dan panjang $n$ yang dapat bervariasi antar-contoh.
>
> **Sequence modeling** adalah pembangunan model probabilistik atau fungsional atas data terurut, yang menangkap dependensi antar-elemen untuk keperluan prediksi, klasifikasi, pembangkitan (*generation*), atau pemetaan antar-sekuens.
>
> **Language model (LM)** adalah distribusi probabilitas atas sekuens token, $P_\theta(w_1, \dots, w_n)$.
>
> **Autoregressive model** adalah LM yang memfaktorkan distribusi joint menjadi perkalian distribusi conditional satu-token-di-depan: $P_\theta(w_{1:n}) = \prod_{t=1}^{n} P_\theta(w_t \mid w_{<t})$. Faktorisasi ini **eksak** (chain rule); yang menjadi pilihan desain adalah bagaimana mengaproksimasi setiap faktor conditional-nya.
>
> **Hidden state** $h_t$ adalah vektor berdimensi tetap yang berfungsi sebagai ringkasan (memori) dari prefix $w_{1:t}$; secara formal $h_t = f_\theta(h_{t-1}, x_t)$.
>
> **Sequence-to-sequence (seq2seq)** adalah pemetaan sekuens sumber berpanjang $n$ ke sekuens target berpanjang $m$, dengan $n \neq m$ diperbolehkan, umumnya via arsitektur encoder–decoder.[^sutskever2014][^cho2014]
>
> **Causal (kausal)** describes model yang prediksi pada posisi $t$ hanya bergantung pada posisi $\le t$ (tidak "mengintip masa depan"). Syarat wajib untuk autoregressive generation.
>
> **Teacher forcing** adalah strategi pelatihan seq2seq/LM yang memberikan token *ground truth* (bukan prediksi model sendiri) sebagai input langkah berikutnya.[^goodfellow2016]

### 3.2 Taksonomi tugas sequence modeling

| Tugas | Pola input→output | Contoh |
|---|---|---|
| Sequence classification | many-to-one | analisis sentimen ulasan |
| Sequence labeling | many-to-many (selaras, $n=m$) | POS tagging, NER |
| Language modeling / generation | autoregressive next-token | chatbot, autocomplete |
| Sequence-to-sequence | many-to-many (tak selaras) | terjemahan, ringkasan |
| Forecasting | many-to-one / many-to-many | prediksi deret waktu |

(Diagram visual: Bagian 6.2.)

### 3.3 Konsep yang sering tertukar

> [!warning] Distingsi penting
> - **Chain rule (eksak) vs asumsi Markov (aproksimasi).** Chain rule selalu benar tanpa asumsi apa pun. Asumsi Markov *membuang* sebagian riwayat: $P(w_t \mid w_{<t}) \approx P(w_t \mid w_{t-n+1:t-1})$. RNN/Transformer berusaha mengaproksimasi conditional *penuh*, bukan versi terpotong.
> - **Sequence modeling vs time-series forecasting.** Forecasting adalah *subset* sequence modeling (biasanya nilai kontinu, sering dengan asumsi stasioneritas); sequence modeling mencakup data diskret (teks) dan tugas struktural (labeling, translation).
> - **Autoregressive (causal) vs masked language modeling (MLM).** LM autoregressive (gaya GPT) memprediksi token berikutnya dari prefix; MLM (gaya BERT) memprediksi token yang diacak dari konteks dua arah — bukan distribusi atas sekuens yang dapat di-generate secara langsung.[^devlin2019]
> - **Recurrent vs recursive neural network.** *Recurrent* beroperasi sepanjang rantai waktu (sekuens); *recursive* beroperasi sepanjang struktur pohon (mis. parse tree). Keduanya berbeda.[^goodfellow2016]
> - **Vanishing gradient vs bottleneck.** Vanishing gradient adalah masalah *pelatihan* dependensi jauh di dalam satu sekuens; bottleneck adalah masalah *kapasitas representasi* satu vektor konteks pada encoder–decoder. LSTM menyerang masalah pertama; attention menyerang masalah kedua. Keduanya independen dan keduanya penting.

---

## 4. Penjelasan Teknis Terperinci (Detailed Technical Explanation)

### 4.1 Baseline statistik: model n-gram

Model n-gram mengaproksimasi conditional penuh dengan **asumsi Markov orde $n{-}1$**: hanya $n{-}1$ token terakhir yang relevan (Persamaan 2). Probabilitas setiap konteks diestimasi dari **hitungan korpus** via *maximum likelihood estimation* (Persamaan 3).

Kelemahan struktural:
- **Sparsity:** untuk trigram dengan $\lvert V \rvert = 50.000$, ada $2{,}5 \times 10^9$ konteks yang mungkin; sebagian besar tidak pernah muncul di korpus → probabilitas nol palsu. Solusi klasik: *smoothing* (Laplace/add-k, Kneser–Ney), *backoff*, dan interpolasi.[^jurafsky-slp3]
- **Tanpa generalisasi semantik:** "kucing makan ikan" tidak membantu estimasi "anjing makan daging" karena token diperlakukan simbolik.
- **Konteks pendek:** memperbesar $n$ memperburuk sparsity secara eksponensial.

### 4.2 Langkah neural pertama: neural probabilistic LM

Bengio et al. (2003) mengganti tabel hitungan dengan jaringan saraf: token → *embedding* padat → MLP → softmax atas kosakata.[^bengio2003] Dua keuntungan: (a) *distributed representation* membuat kata mirip berbagi statistik; (b) tidak ada tabel konteks eksplisit yang meledak. Namun jendela konteksnya tetap tetap-panjang — motivasi bagi arsitektur rekuren.

### 4.3 Recurrent Neural Network (RNN)

RNN (jaringan Elman) mendefinisikan **sistem dinamis diskret**:[^elman1990]

- Pada setiap langkah $t$, model membaca input $x_t$ dan memori sebelumnya $h_{t-1}$, lalu menghasilkan memori baru $h_t$ (Persamaan 5) dan prediksi $\hat{y}_t$ (Persamaan 6).
- **Parameter sharing:** matriks $W_{xh}, W_{hh}, W_{hy}$ yang *sama* dipakai di semua posisi. Ini analogi temporal dari weight sharing pada CNN: model belajar "aturan transisi" yang berlaku di posisi mana pun, sehingga panjang input bebas.
- **Unrolling:** RNN dapat digelar menjadi jaringan feedforward sedalam $n$ langkah dengan bobot terikat (Diagram 6.3). Sudut pandang ini menjelaskan sekaligus kekuatan (memori tak terbatas secara arsitektural) dan kelemahan (kedalaman = panjang sekuens → masalah gradien, Bagian 4.4).
- **Kapasitas memori bersifat *lossy*:** $h_t$ berdimensi tetap; informasi lama terus "tertimpa" transformasi baru. Representasi dependensi jauh mungkin ada, tetapi sulit dipertahankan dan sulit dilatih.

### 4.4 Pelatihan RNN: BPTT dan patologi gradien

- **Loss:** cross-entropy dijumlahkan sepanjang posisi (Persamaan 7); prediksi next-token dilatih dengan teacher forcing.
- **BPTT:** gradien total adalah jumlah kontribusi tiap langkah; kontribusi dari loss di langkah $t$ ke state di langkah $k$ harus melewati **perkalian Jacobian** $\prod_{j=k+1}^{t} \partial h_j / \partial h_{j-1}$ (Persamaan 9–11).[^werbos1990]
- **Vanishing gradient:** jika norma setiap Jacobian $< 1$, hasil kali menyusut eksponensial terhadap jarak $t-k$ → sinyal belajar untuk dependensi jauh praktis nol.[^bengio1994] Kondisi cukup: nilai singular terbesar $W_{hh}$ kurang dari $1/\gamma_\phi$ (dengan $\gamma_\phi$ batas turunan aktivasi).
- **Exploding gradient:** jika norma Jacobian $> 1$, gradien dapat meledak → loss NaN. Kondisi perlu: nilai singular terbesar $W_{hh} > 1/\gamma_\phi$. Mitigasi standar: **gradient clipping** (Persamaan 13).[^pascanu2013]
- **Truncated BPTT:** demi efisiensi, gradien hanya dipropagasikan mundur sejumlah langkah tetap (mis. 35–200); konsekuensinya dependensi di luar jendela truncation tidak pernah mendapat sinyal gradien langsung.
- **Exposure bias:** teacher forcing membuat model hanya pernah melihat prefix yang benar saat latihan, tetapi saat inference ia mengonsumsi prediksinya sendiri yang bisa salah; kesalahan berakumulasi.

### 4.5 Gated recurrence: LSTM dan GRU

**LSTM** memperkenalkan *cell state* $c_t$ — jalur memori **aditif** yang terpisah dari $h_t$ — dan tiga *gate* sigmoid (forget $f_t$, input $i_t$, output $o_t$) plus kandidat $\tilde{c}_t$ (Persamaan 14).[^hochreiter1997] Inti gagasannya:

- Pembaruan $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$ bersifat **aditif**, bukan komposisi transformasi nonlinier berulang. Turunan parsialnya terhadap $c_{t-1}$ (dengan gate dianggap tetap) adalah $f_t$ — jika *forget gate* belajar mendekati 1, gradien mengalir hampir tanpa penyusutan. Inilah *constant error carousel*.
- Catatan kejujuran teknis: Jacobian penuh tetap memuat suku turunan gate terhadap $h_{t-1}$; klaim "gradien konstan" adalah aproksimasi yang menjelaskan perilaku dominan, bukan identitas eksak.[^goodfellow2016]
- LSTM **memitigasi**, bukan menghapus, vanishing gradient; jalur dependensi tetap $O(n)$.

**GRU** menyederhanakan: dua gate (update $z_t$, reset $r_t$), tanpa cell state terpisah (Persamaan 15).[^cho2014] Lebih sedikit parameter (±3 blok bobot vs 4 pada LSTM), kinerja empiris sering sebanding. Konvensi penulisan gate update bervariasi antar-pustaka (lihat catatan di 5.8).

Biaya: LSTM memiliki ±4× parameter RNN sederhana dengan $d_h, d_x$ sama; GRU ±3×.

### 4.6 Varian arsitektural

- **Stacked (deep) RNN:** beberapa lapisan rekuren ditumpuk; lapisan atas memproses representasi yang lebih abstrak.
- **Bidirectional RNN:** dua RNN membaca sekuens dari kiri dan kanan; representasi posisi $t$ adalah gabungan keduanya.[^schuster1997] Sangat kuat untuk labeling/classification, **tetapi tidak kausal** — tidak boleh dipakai untuk autoregressive LM karena mengakses masa depan.
- **CNN untuk sekuens (TCN):** konvolusi *causal* + *dilated* memberi jalur dependensi $O(\log_k n)$ dan komputasi paralel; merupakan alternatif non-rekuren yang layak sebelum Transformer.[^bai2018]

### 4.7 Encoder–decoder (seq2seq) dan bottleneck

Arsitektur dua-RNN: **encoder** membaca $x_{1:n}$ dan menghasilkan *context vector* $c = h_n$; **decoder** menghasilkan $y_{1:m}$ dengan $c$ sebagai kondisi awal/ringkasan sumber (Diagram 6.6).[^sutskever2014][^cho2014]

**Masalah bottleneck:** seluruh informasi kalimat sumber — berapa pun panjangnya — harus termampatkan ke satu vektor berdimensi tetap. Bahdanau et al. menunjukkan penurunan kualitas terjemahan yang tajam untuk kalimat panjang, dan mengidentifikasi pemampatan ini sebagai penyebabnya.[^bahdanau2015]

### 4.8 Attention: solusi bottleneck dan jembatan ke Transformer

**Attention (Bahdanau):** saat menghasilkan token target ke-$i$, decoder menghitung *alignment score* antara state decoder dan **setiap** state encoder $h_j$, menormalisasinya dengan softmax menjadi bobot $\alpha_{ij}$, lalu membentuk konteks **dinamis** $c_i = \sum_j \alpha_{ij} h_j$ (Persamaan 16, Diagram 6.7).[^bahdanau2015]

Dua konsekuensi fundamental:
1. Tidak ada lagi satu vektor pemampat; decoder "mengambil" informasi dari posisi sumber yang relevan *on demand*.
2. Jalur koneksi antara posisi sumber mana pun dan posisi target mana pun menjadi **pendek** — dependensi tidak lagi harus "bertahan hidup" melewati $n$ transformasi rekuren.

Vaswani et al. (2017) mengambil langkah radikal: jika attention sudah menyediakan jalur pendek antar-posisi, **buang rekurensi seluruhnya** dan bangun model hanya dari *self-attention* + feedforward — lahirlah **Transformer** (Persamaan 17 sebagai pratinjau).[^vaswani2017] Karena self-attention tidak memiliki notion urutan bawaan, informasi posisi harus disuntikkan terpisah — topik [Positional Encoding](/introduction-to-transformer/positional-encoding.md). Mekanisme detail dibahas di [Self-Attention](/introduction-to-transformer/self-attention.md).

### 4.9 Perbandingan komputasi: mengapa arsitektur penting

Tabel berikut mengikuti analisis Vaswani et al. (Tabel 1 makalah asli), dengan $n$ = panjang sekuens, $d$ = dimensi representasi, $k$ = lebar kernel:[^vaswani2017]

| Jenis lapisan | Kompleksitas per lapisan | Operasi sekuensial | Panjang jalur dependensi maksimum |
|---|---|---|---|
| Recurrent | $O(n \cdot d^2)$ | $O(n)$ | $O(n)$ |
| Convolutional (dilated) | $O(k \cdot n \cdot d^2)$ | $O(1)$ | $O(\log_k n)$ |
| Self-Attention | $O(n^2 \cdot d)$ | $O(1)$ | $O(1)$ |

Interpretasi:
- **Operasi sekuensial** menentukan paralelisasi *pelatihan*: RNN wajib $n$ langkah berurutan; self-attention memproses seluruh posisi sekaligus (satu perkalian matriks besar) → utilisasi GPU jauh lebih tinggi.
- **Panjang jalur** menentukan kemudahan belajar dependensi jauh: makin pendek jalur, makin sedikit "komposisi Jacobian" yang harus dilewati gradien.
- **Trade-off:** self-attention berbiaya $O(n^2 \cdot d)$ — lebih mahal dari recurrent ketika $n > d$ (lihat contoh numerik 7.4). Inilah alasan riset *efficient attention* untuk konteks sangat panjang.
- **Nuansa penting:** keuntungan paralel berlaku untuk *pelatihan*. *Inference* autoregressive (Transformer maupun RNN) tetap menghasilkan token satu per satu — $O(n)$ langkah sekuensial — karena token berikutnya belum ada sebelum di-generate.

### 4.10 Asumsi, kelebihan, dan kekurangan tiap keluarga model

| Model | Asumsi kunci | Kelebihan | Kekurangan |
|---|---|---|---|
| n-gram | Markov orde rendah | sederhana, cepat, interpretable | sparsity, konteks pendek, tanpa semantik |
| RNN (Elman) | transisi stasioner (bobot sama tiap posisi) | panjang bebas, parameter sharing | vanishing/exploding gradient, sekuensial |
| LSTM/GRU | sama + gate dapat belajar kapan mengingat/lupa | dependensi menengah-panjang lebih baik | 3–4× parameter, tetap $O(n)$ sekuensial, jalur $O(n)$ |
| BiRNN | akses seluruh sekuens tersedia | konteks dua arah | non-kausal; tidak untuk generation |
| Encoder–decoder | satu vektor cukup merangkum sumber | pemetaan $n \to m$ fleksibel | bottleneck kalimat panjang |
| + Attention | relevansi dapat dihitung sebagai skor terdiferensiasi | konteks dinamis, jalur pendek, interpretable ($\alpha$) | masih rekuren di encoder/decoder |
| Transformer (self-attention) | posisi diberi tahu eksplisit (positional encoding) | jalur $O(1)$, pelatihan paralel | memori/komputasi $O(n^2)$, inference tetap sekuensial |

---

## 5. Formulasi Matematis dan Persamaan (Mathematical Formulations and Equations)

### 5.1 Faktorisasi autoregressive (chain rule)

$$
P(w_1, w_2, \dots, w_n) \;=\; \prod_{t=1}^{n} P\!\left(w_t \mid w_1, \dots, w_{t-1}\right)
\tag{1}
$$

| Simbol | Makna |
|---|---|
| $w_t$ | token ke-$t$; $w_0$ didefinisikan sebagai token awal $\langle s \rangle$ |
| $n$ | panjang sekuens |
| $P(w_t \mid w_{<t})$ | distribusi conditional token berikutnya |

- **Dibaca:** "peluang joint dari $w_1$ sampai $w_n$ sama dengan hasil kali, untuk setiap $t$, peluang $w_t$ diberikan seluruh token sebelumnya."
- **Intuisi:** membangun kalimat = rangkaian keputusan berurutan; peluang total = perkalian peluang tiap keputusan.
- **Validitas:** identitas eksak dari definisi conditional probability; berlaku untuk distribusi apa pun (selama suku terdefinisi). Tidak ada asumsi independensi.
- **Peran:** mendefinisikan target pemodelan semua LM autoregressive; model neural hanya mengganti cara menghitung faktor $P_\theta(w_t \mid w_{<t})$.

### 5.2 Aproksimasi Markov (bigram) dan estimasi MLE

$$
P(w_t \mid w_{1:t-1}) \;\approx\; P(w_t \mid w_{t-1})
\tag{2}
$$

$$
\widehat{P}_{\text{MLE}}(w_t \mid w_{t-1}) \;=\; \frac{C(w_{t-1}, w_t)}{C(w_{t-1})}
\tag{3}
$$

| Simbol | Makna |
|---|---|
| $C(a,b)$ | frekuensi bigram $(a,b)$ dalam korpus |
| $C(a)$ | frekuensi token $a$ sebagai konteks (unigram) |

- **Dibaca (2):** "peluang token berikutnya diberikan seluruh riwayat *diaproksimasi* dengan peluangnya diberikan satu token terakhir saja." **(3):** "estimasi peluang bigram adalah jumlah kemunculan pasangan dibagi jumlah kemunculan konteksnya."
- **Intuisi:** memori dipangkas demi estimasi yang andal dari data terbatas; (3) adalah frekuensi relatif.
- **Validitas:** (2) adalah asumsi yang *umumnya salah* untuk bahasa alami (dipakai karena tractable); (3) sahih sebagai MLE multinomial, tetapi memberi nol pada bigram tak terlihat → perlu *smoothing* di praktik.[^jurafsky-slp3]
- **Peran:** baseline historis; memperjelas apa yang ingin diperbaiki RNN/Transformer (menguji conditional penuh tanpa indeed truncation).

### 5.3 Representasi input dan rekurensi RNN

$$
x_t = E_{w_t,:}
\tag{4}
$$

$$
h_t = \tanh\!\left(W_{xh}\, x_t + W_{hh}\, h_{t-1} + b_h\right), \qquad h_0 = \mathbf{0}
\tag{5}
$$

$$
\hat{y}_t = \mathrm{softmax}\!\left(W_{hy}\, h_t + b_y\right), \qquad
\mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{\lvert V \rvert} e^{z_j}}
\tag{6}
$$

| Simbol | Makna | Dimensi |
|---|---|---|
| $E$ | matriks embedding | $\lvert V \rvert \times d_x$ |
| $E_{w_t,:}$ | baris embedding token $w_t$ | $d_x$ |
| $W_{xh}$ | bobot input→hidden | $d_h \times d_x$ |
| $W_{hh}$ | bobot hidden→hidden (rekuren) | $d_h \times d_h$ |
| $W_{hy}$ | bobot hidden→output | $\lvert V \rvert \times d_h$ |
| $b_h, b_y$ | bias | $d_h$, $\lvert V \rvert$ |
| $h_0$ | state awal (umumnya vektor nol) | $d_h$ |
| $\hat{y}_t$ | distribusi prediksi token | $\lvert V \rvert$ |

- **Dibaca (5):** "$h_t$ adalah tanh dari hasil kali $W_{xh}$ dengan $x_t$, ditambah hasil kali $W_{hh}$ dengan $h_{t-1}$, ditambah bias."
- **Intuisi:** dua sumber informasi — "apa yang baru dibaca" ($W_{xh}x_t$) dan "apa yang masih diingat" ($W_{hh}h_{t-1}$) — digabung lalu dijenuhkan ke $(-1,1)$ oleh tanh. Softmax mengubah skor (*logits*) menjadi distribusi.
- **Validitas/assumsi:** bobot sama di semua $t$ (transisi stasioner); tanh dapat diganti aktivasi lain; $h_0=\mathbf{0}$ adalah konvensi, bisa juga dipelajari.
- **Peran:** persamaan inti yang mendefinisikan seluruh keluarga RNN; LSTM/GRU adalah modifikasi cara $h_t$ dihitung.

### 5.4 Loss pelatihan dan perplexity

$$
\mathcal{L}(\theta) \;=\; -\sum_{t=1}^{n} \log P_\theta\!\left(w_t \mid w_{<t}\right)
\tag{7}
$$

$$
\mathrm{PP}(w_{1:n}) \;=\; P_\theta(w_{1:n})^{-\frac{1}{n}}
\;=\; \exp\!\left(\frac{\mathcal{L}(\theta)}{n}\right)
\tag{8}
$$

| Simbol | Makna |
|---|---|
| $\mathcal{L}$ | total negative log-likelihood (= cross-entropy terhadap target one-hot), satuan nat jika $\log$ natural |
| $n$ | jumlah token yang diprediksi (konvensi: termasuk $\langle /s \rangle$, tanpa $\langle s \rangle$) |
| $\mathrm{PP}$ | perplexity |

- **Dibaca (7):** "loss adalah negatif jumlah log-probabilitas token yang benar di setiap posisi." **(8):** "perplexity adalah akar pangkat-$n$ dari kebalikan probabilitas sekuens, ekuivalen dengan eksponensial dari loss rata-rata per token."
- **Intuisi:** meminimalkan (7) = memaksimalkan peluang data latihan. Perplexity = *effective branching factor*: model dengan PP $= k$ "sebingung" memilih seragam di antara $k$ alternatif per token. PP lebih kecil = lebih baik; PP $=1$ berarti prediksi sempurna.
- **Validitas:** kesetaraan dua bentuk (8) memerlukan $\log$ natural dan $n$ yang konsisten; jika cross-entropy diukur dalam bit ($H$), maka $\mathrm{PP} = 2^{H}$.[^jurafsky-slp3] Perplexity hanya bermakna untuk model kausal atas kosakata yang sama.
- **Peran:** (7) adalah objektif yang dioptimasi BPTT; (8) adalah metrik evaluasi intrinsik standar LM.

### 5.5 BPTT: perkalian Jacobian dan kondisi vanishing/exploding

$$
\frac{\partial \mathcal{L}}{\partial \theta} = \sum_{t=1}^{n} \frac{\partial \mathcal{L}_t}{\partial \theta},
\qquad
\frac{\partial \mathcal{L}_t}{\partial h_k}
= \frac{\partial \mathcal{L}_t}{\partial h_t} \prod_{j=k+1}^{t} \frac{\partial h_j}{\partial h_{j-1}}
\tag{9,10}
$$

$$
\frac{\partial h_j}{\partial h_{j-1}} = \mathrm{diag}\!\left(\tanh'(a_j)\right) W_{hh},
\qquad a_j = W_{xh}x_j + W_{hh}h_{j-1} + b_h
\tag{11}
$$

$$
\left\lVert \prod_{j=k+1}^{t} \frac{\partial h_j}{\partial h_{j-1}} \right\rVert
\;\le\; \prod_{j=k+1}^{t} \left\lVert \mathrm{diag}(\tanh'(a_j)) \right\rVert \, \left\lVert W_{hh} \right\rVert
\;\le\; \left(\gamma_\phi \, \lVert W_{hh} \rVert_2\right)^{\,t-k}
\tag{12}
$$

| Simbol | Makna |
|---|---|
| $\mathcal{L}_t$ | kontribusi loss pada posisi $t$ |
| $a_j$ | pre-activation pada langkah $j$ |
| $\mathrm{diag}(\tanh'(a_j))$ | matriks diagonal turunan tanh; $\tanh'(a) = 1 - \tanh^2(a)$ |
| $\gamma_\phi$ | batas atas $\lvert \phi' \rvert$: $1$ untuk tanh, $0{,}25$ untuk sigmoid |
| $\lVert W_{hh} \rVert_2$ | norma spektral (nilai singular terbesar) |
| $t-k$ | jarak temporal dependensi |

- **Dibaca (10):** "gradien loss posisi $t$ terhadap state lama $h_k$ adalah gradien terhadap $h_t$ dikalikan hasil kali Jacobian transisi dari langkah $k{+}1$ sampai $t$."
- **Intuisi:** sinyal belajar harus "menyelam" mundur melalui rantai transformasi; setiap faktor dapat mengecilkan (atau membesarkan) sinyal secara multiplikatif → efek eksponensial terhadap jarak.
- **Validitas:** (12) adalah batas atas (submultiplikativitas norma), bukan kesamaan. Dari analisis ini: kondisi **cukup** untuk vanishing adalah $\lVert W_{hh}\rVert_2 < 1/\gamma_\phi$; kondisi **perlu** untuk exploding adalah $\lVert W_{hh}\rVert_2 > 1/\gamma_\phi$ (bukan kondisi cukup — dinamika nonlinier bisa menstabilkan).[^bengio1994][^pascanu2013]
- **Peran:** menjelaskan secara matematis mengapa RNN gagal pada long-range dependency dan mengapa LSTM (jalur aditif) serta attention (jalur $O(1)$) diperlukan.

### 5.6 Gradient clipping

$$
g \leftarrow
\begin{cases}
g \cdot \dfrac{\tau}{\lVert g \rVert}, & \text{jika } \lVert g \rVert > \tau \\[6pt]
g, & \text{selainnya}
\end{cases}
\tag{13}
$$

| Simbol | Makna |
|---|---|
| $g$ | vektor gradien seluruh parameter |
| $\tau$ | ambang norma (hyperparameter, mis. 1–5) |

- **Dibaca:** "jika norma gradien melebihi ambang, skalakan gradien sehingga normanya tepat sama dengan ambang; arah gradien dipertahankan."
- **Intuisi:** membatasi ukuran langkah saat loss landscape curam, tanpa mengubah arah.
- **Validitas:** menyembuhkan gejala exploding (stabilitas numerik), **tidak** menyembuhkan vanishing.
- **Peran:** praktik standar pelatihan RNN/LSTM sejak Pascanu et al. (2013).[^pascanu2013]

### 5.7 LSTM

$$
\begin{aligned}
f_t &= \sigma\!\left(W_f [h_{t-1}, x_t] + b_f\right) \\
i_t &= \sigma\!\left(W_i [h_{t-1}, x_t] + b_i\right) \\
o_t &= \sigma\!\left(W_o [h_{t-1}, x_t] + b_o\right) \\
\tilde{c}_t &= \tanh\!\left(W_c [h_{t-1}, x_t] + b_c\right) \\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t \\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}
\tag{14}
$$

| Simbol | Makna | Rentang |
|---|---|---|
| $[h_{t-1}, x_t]$ | konkatenasi vektor | $d_h + d_x$ |
| $f_t$ | forget gate: berapa bagian memori lama dipertahankan | $(0,1)^{d_h}$ |
| $i_t$ | input gate: berapa bagian kandidat baru ditulis | $(0,1)^{d_h}$ |
| $o_t$ | output gate: berapa bagian memori diekspos ke $h_t$ | $(0,1)^{d_h}$ |
| $\tilde{c}_t$ | kandidat isi memori | $(-1,1)^{d_h}$ |
| $c_t$ | cell state (jalur memori aditif) | $\mathbb{R}^{d_h}$ |
| $\odot$ | perkalian elemen-per-elemen | — |

- **Dibaca (baris 5):** "cell state baru adalah forget gate kali cell state lama, ditambah input gate kali kandidat."
- **Intuisi:** memori menjadi *read–write–erase* yang terkontrol: model **belajar kapan** menyimpan, melupakan, dan membaca — bukan memaksa setiap langkah menimpa seluruh state.
- **Validitas:** dengan gate dianggap konstan, $\partial c_t / \partial c_{t-1} = f_t$; $f_t \approx 1$ menjaga gradien (aproksimasi *constant error carousel*; Jacobian penuh punya suku tambahan via gate).[^hochreiter1997][^goodfellow2016]
- **Peran:** solusi historis utama vanishing gradient; still $O(n)$ jalur dependensi.

### 5.8 GRU

$$
\begin{aligned}
z_t &= \sigma\!\left(W_z [h_{t-1}, x_t]\right) \\
r_t &= \sigma\!\left(W_r [h_{t-1}, x_t]\right) \\
\tilde{h}_t &= \tanh\!\left(W [r_t \odot h_{t-1},\, x_t]\right) \\
h_t &= (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t
\end{aligned}
\tag{15}
$$

| Simbol | Makna |
|---|---|
| $z_t$ | update gate: interpolasi memori lama vs kandidat baru |
| $r_t$ | reset gate: berapa memori lama dipakai saat membentuk kandidat |
| $\tilde{h}_t$ | kandidat hidden state |

- **Dibaca (baris 4):** "hidden state baru adalah interpolasi convex antara memori lama dan kandidat, dengan koefisien gate $z_t$."
- **Intuisi:** sama seperti LSTM (jalur aditif + kontrol erase/write) tetapi lebih ramping; $z_t$ merangkap peran forget/input gate.
- **Validitas:** ini konvensi textbook yang umum; formulasi asli Cho et al. menukar posisi $z_t$ dan $(1-z_t)$ — ekuivalen secara kapasitas, berbeda penafsiran arah gate.[^cho2014] Selalu periksa konvensi pustaka yang dipakai.
- **Peran:** alternatif efisien LSTM; dasar banyak sistem seq2seq pra-Transformer.

### 5.9 Attention (Bahdanau) dan pratinjau self-attention

$$
e_{ij} = v_a^{\top} \tanh\!\left(W_a s_{i-1} + U_a h_j\right), \qquad
\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k=1}^{n} \exp(e_{ik})}, \qquad
c_i = \sum_{j=1}^{n} \alpha_{ij} h_j
\tag{16}
$$

| Simbol | Makna |
|---|---|
| $s_{i-1}$ | state decoder sebelum menghasilkan token target ke-$i$ |
| $h_j$ | state encoder pada posisi sumber ke-$j$ |
| $e_{ij}$ | skor alignment (relevansi) pasangan posisi $(i,j)$ |
| $W_a, U_a, v_a$ | parameter alignment model (MLP kecil, dilatih bersama) |
| $\alpha_{ij}$ | bobot attention; $\sum_j \alpha_{ij} = 1$ |
| $c_i$ | konteks dinamis untuk langkah decoder ke-$i$ |

- **Dibaca:** "konteks langkah ke-$i$ adalah rata-rata tertimbang seluruh state encoder, dengan bobot softmax dari skor relevansi terhadap state decoder."
- **Intuisi:** *soft, differentiable lookup* — decoder "menunjuk" posisi sumber yang relevan; seluruh mekanisme terdiferensiasi sehingga dapat dilatih end-to-end.
- **Validitas:** $\alpha$ membentuk distribusi (softmax); tidak ada asumsi alignment monoton — cocok untuk pasangan bahasa dengan urutan kata berbeda.[^bahdanau2015]
- **Peran:** menghapus bottleneck; menjadi konseptual langsung *cross-attention* Transformer.

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right) V
\tag{17}
$$

- **Dibaca:** "attention atas Query, Key, Value adalah softmax dari produk dot $QK^\top$ yang diskalakan $1/\sqrt{d_k}$, dikalikan $V$." $Q, K, V$ adalah proyeksi linear dari representasi; $d_k$ dimensi key; penskalaan mencegah logits terlalu besar yang membuat softmax jenuh (gradien kecil). Ini **pratinjau** — pembahasan lengkap: [Self-Attention](/introduction-to-transformer/self-attention.md).[^vaswani2017]
- **Peran:** mengganti "skor MLP per pasangan" (16) dengan produk dot yang dapat dihitung untuk *semua pasangan sekaligus* dalam satu perkalian matriks — kunci paralelisasi Transformer.

---

## 6. Diagram dan Penjelasan Visual (Diagrams and Visual Explanations)

### 6.1 Evolusi pendekatan sequence modeling

```mermaid
flowchart LR
    NG["n-gram / Markov<br/>statistik berbasis hitungan"] --> RNN["RNN<br/>Elman 1990"]
    RNN --> GATE["LSTM 1997<br/>GRU 2014"]
    GATE --> S2S["Encoder-Decoder<br/>2014"]
    S2S --> ATT["+ Attention<br/>2015"]
    ATT --> TF["Transformer<br/>2017"]
    RNN -.->|"vanishing gradient"| GATE
    S2S -.->|"bottleneck vektor tetap"| ATT
    ATT -.->|"buang rekurensi"| TF
```

**Penjelasan:** garis solid menunjukkan urutan perkembangan; garis putus-putus menunjukkan *masalah yang memotivasi* setiap lompatan. Perhatikan polanya: setiap inovasi menutup satu kelemahan spesifik pendahulunya — gating untuk gradien, attention untuk bottleneck, self-attention untuk sekuensialitas.[^elman1990][^hochreiter1997][^cho2014][^sutskever2014][^bahdanau2015][^vaswani2017]

### 6.2 Taksonomi tugas

```mermaid
flowchart TD
    SM["Sequence Modeling"] --> CLS["Sequence Classification<br/>many-to-one"]
    SM --> LAB["Sequence Labeling<br/>many-to-many selaras"]
    SM --> GEN["Generation / Language Modeling<br/>autoregressive"]
    SM --> S2S["Sequence-to-Sequence<br/>many-to-many tak selaras"]
    CLS --> C1["Analisis sentimen"]
    LAB --> L1["POS tagging, NER"]
    GEN --> G1["Chatbot, autocomplete"]
    S2S --> S1["Terjemahan, ringkasan"]
```

**Penjelasan:** keempat cabang berbeda pada *kardinalitas* dan *keselarasan* input–output; perbedaan inilah yang menentukan arsitektur (satu state akhir vs state per posisi vs encoder–decoder).

### 6.3 RNN: bentuk terlipat dan digelar (unrolled)

```mermaid
flowchart LR
    subgraph Rolled["Bentuk rekuren (rolled)"]
        XT["x_t"] --> HT["h_t"]
        HT --> YT["y_t"]
        HT -->|"W_hh, langkah berikutnya"| HT
    end
```

```mermaid
flowchart LR
    H0["h_0 = 0"] --> H1["h_1"]
    X1["x_1: saya"] --> H1
    H1 --> H2["h_2"]
    X2["x_2: suka"] --> H2
    H2 --> H3["h_3"]
    X3["x_3: makan"] --> H3
    H1 --> Y1["y_1: prediksi 'suka'"]
    H2 --> Y2["y_2: prediksi 'makan'"]
    H3 --> Y3["y_3: prediksi token berikutnya"]
```

**Penjelasan:** *self-loop* pada diagram pertama adalah notasi rekurensi; diagram kedua adalah hasil *unrolling* sepanjang waktu. Kotak $h_1, h_2, h_3$ sebenarnya adalah **satu sel yang sama dengan bobot yang sama** (parameter sharing). Setiap $h_t$ membawa dua tugas: menghasilkan prediksi lokal ($y_t$) dan meneruskan memori ke kanan. Contoh "saya suka makan" dipakai konsisten dengan perhitungan numerik 7.2.

### 6.4 Aliran gradien BPTT dan penyusutan

```mermaid
flowchart RL
    L["Loss L_5"] --> H5["h_5"]
    H5 -->|"J_5"| H4["h_4"]
    H4 -->|"J_4"| H3["h_3"]
    H3 -->|"J_3"| H2["h_2"]
    H2 -->|"J_2"| H1["h_1"]
```

**Penjelasan:** gradien dari loss posisi 5 menuju state awal harus melewati empat Jacobian $J_j = \partial h_j/\partial h_{j-1}$. Jika tiap $\lVert J_j \rVert \approx 0{,}5$, sinyal tersisa $0{,}5^4 \approx 6\%$ — dan untuk jarak 20 langkah tinggal $\approx 10^{-6}$ (tabel 7.3). Inilah visualisasi Persamaan (10)–(12).

### 6.5 Sel LSTM

```mermaid
flowchart LR
    HP["h_(t-1)"] --> G["Hitung gate dan kandidat:<br/>f_t, i_t, o_t, c~_t"]
    XT["x_t"] --> G
    CP["c_(t-1)"] --> F["f_t ⊙ c_(t-1)<br/>(pertahankan sebagian memori)"]
    G --> F
    G --> I["i_t ⊙ c~_t<br/>(tulis informasi baru)"]
    F --> PLUS(("+"))
    I --> PLUS
    PLUS --> C1["c_t (cell state)"]
    C1 --> TH["tanh(c_t)"]
    TH --> OM["o_t ⊙ tanh(c_t)"]
    G --> OM
    OM --> H1["h_t"]
    C1 --> NX["c_t diteruskan ke langkah t+1"]
    H1 --> NX
```

**Penjelasan:** perhatikan **dua jalur horizontal**: jalur bawah $c$ (memori, hanya operasi aditif dan skala gate) dan jalur atas $h$ (output kerja). Jalur $c$ adalah "jalan tol" gradien: selama $f_t \approx 1$, tidak ada komposisi tanh berulang yang menyusutkan sinyal — kontras dengan Diagram 6.4.

### 6.6 Encoder–decoder dengan bottleneck

```mermaid
flowchart LR
    X1["x_1"] --> A1["h_1"]
    X2["x_2"] --> A2["h_2"]
    XN["x_n"] --> AN["h_n"]
    A1 --> A2
    A2 --> AN
    AN --> C["c = h_n<br/>satu vektor konteks (bottleneck)"]
    C --> B1["s_1"]
    B1 --> B2["s_2"]
    B2 --> BM["s_m"]
    B1 --> Y1["y_1"]
    B2 --> Y2["y_2"]
    BM --> YM["y_m"]
```

**Penjelasan:** seluruh informasi $x_{1:n}$ harus melewati simpul tunggal $c$ sebelum decoder boleh mulai. Untuk $n$ besar, kapasitas $c$ (dimensi tetap) menjadi leher botol — kualitas menurun seiring panjang kalimat.[^bahdanau2015]

### 6.7 Attention: konteks dinamis per langkah decoder

```mermaid
flowchart TB
    subgraph ENC["State encoder (semua tetap tersedia)"]
        H1["h_1"]
        H2["h_2"]
        HN["h_n"]
    end
    S["s_(i-1): state decoder"] --> SC["Skor alignment e_ij"]
    H1 --> SC
    H2 --> SC
    HN --> SC
    SC --> SM["softmax menghasilkan bobot alpha_ij"]
    SM --> CT["c_i = jumlah tertimbang alpha_ij h_j"]
    CT --> OUT["Decoder menghasilkan y_i"]
```

**Penjelasan:** berbeda dengan 6.6, decoder pada langkah $i$ memiliki **akses langsung ke semua** $h_j$ melalui rata-rata tertimbang yang bobotnya dihitung *on demand*. Bandingkan dengan 6.6: simpul tunggal $c$ digantikan konteks $c_i$ yang berbeda untuk setiap $i$.

### 6.8 Pembangkitan autoregressive

```mermaid
sequenceDiagram
    participant P as Prompt
    participant LM as Model autoregressive
    participant S as Sampler
    P->>LM: "saya suka"
    LM->>S: distribusi P(w | saya suka)
    S-->>LM: token terpilih: "makan"
    LM->>S: distribusi P(w | saya suka makan)
    S-->>LM: token terpilih: "nasi"
    LM-->>P: hasil: "saya suka makan nasi"
```

**Penjelasan:** loop umpan-balik ini adalah esensi *autoregressive*: output langkah sebelumnya menjadi input langkah berikutnya. Diagram ini berlaku untuk RNN **maupun** Transformer — menjelaskan mengapa inference tetap sekuensial meski pelatihan Transformer paralel (4.9). Strategi pemilihan token (greedy, beam search, sampling) adalah topik decoding tersendiri.

---

## 7. Contoh Numerik dan Ilustrasi Praktis (Numerical Examples and Practical Illustrations)

### 7.1 Model bigram: probabilitas kalimat dan perplexity

**Korpus mainan (3 kalimat):**

1. `<s> saya suka makan nasi </s>`
2. `<s> saya suka makan ayam </s>`
3. `<s> saya suka nasi goreng </s>`

**Langkah 1 — hitung bigram dan konteksnya:**

| Bigram $(a,b)$ | $C(a,b)$ | $C(a)$ | $\widehat{P}(b \mid a)$ |
|---|---|---|---|
| (`<s>`, saya) | 3 | 3 | $1$ |
| (saya, suka) | 3 | 3 | $1$ |
| (suka, makan) | 2 | 3 | $2/3$ |
| (suka, nasi) | 1 | 3 | $1/3$ |
| (makan, nasi) | 1 | 2 | $1/2$ |
| (makan, ayam) | 1 | 2 | $1/2$ |
| (nasi, `</s>`) | 1 | 2 | $1/2$ |
| (nasi, goreng) | 1 | 2 | $1/2$ |
| (ayam, `</s>`) | 1 | 1 | $1$ |
| (goreng, `</s>`) | 1 | 1 | $1$ |

**Langkah 2 — probabilitas kalimat 1** dengan Persamaan (1)+(2)+(3):

$$
P(\text{saya suka makan nasi}) = \underbrace{1}_{\text{saya} \mid \langle s \rangle} \times \underbrace{1}_{\text{suka} \mid \text{saya}} \times \underbrace{\tfrac{2}{3}}_{\text{makan} \mid \text{suka}} \times \underbrace{\tfrac{1}{2}}_{\text{nasi} \mid \text{makan}} \times \underbrace{\tfrac{1}{2}}_{\langle /s \rangle \mid \text{nasi}} = \tfrac{1}{6} \approx 0{,}1667
$$

**Langkah 3 — perplexity** (Persamaan 8), dengan $n = 5$ (4 kata + `</s>`; `<s>` tidak dihitung):

$$
\mathrm{PP} = \left(\tfrac{1}{6}\right)^{-1/5} = 6^{1/5} = e^{\frac{\ln 6}{5}} = e^{0{,}35835} \approx 1{,}4310
$$

**Interpretasi:** model "sebingung" memilih seragam di antara ±1,43 alternatif per token — sangat rendah karena korpus mainan ini kecil dan teratur. Pada korpus nyata, PP puluhan hingga ratusan adalah hal biasa. Bandingkan kalimat 3, *"saya suka nasi goreng"*: $P = 1 \times 1 \times \tfrac{1}{3} \times \tfrac{1}{2} \times 1 = \tfrac{1}{6}$ — sama besarnya, karena "nasi" setelah "suka" lebih jarang tetapi akhiran "goreng `</s>`" lebih pasti. Perhatikan pula bahwa $\widehat{P}(\text{goreng} \mid \text{makan}) = 0$ (tak pernah terlihat): tanpa *smoothing*, kalimat masuk akal bisa mendapat probabilitas nol — kelemahan MLE yang disebut di 5.2.

### 7.2 Forward pass RNN lengkap (dua langkah)

**Setup:** kosakata input $\{\text{saya}, \text{suka}\}$ dengan embedding one-hot mainan; $d_x = d_h = 2$; kosakata prediksi langkah-2 $\{\text{makan}, \text{tidur}\}$.

$$
W_{xh} = \begin{bmatrix} 0{,}5 & -0{,}3 \\ 0{,}2 & 0{,}4 \end{bmatrix}, \quad
W_{hh} = \begin{bmatrix} 0{,}1 & 0{,}2 \\ -0{,}1 & 0{,}3 \end{bmatrix}, \quad
W_{hy} = \begin{bmatrix} 1{,}0 & 0{,}5 \\ -0{,}5 & 1{,}0 \end{bmatrix}, \quad
b_h = b_y = \mathbf{0}, \quad h_0 = \mathbf{0}
$$

**Langkah 1** — input $x_1 = [1, 0]^\top$ ("saya"), Persamaan (5):

$$
a_1 = W_{xh} x_1 = \begin{bmatrix} 0{,}5 \\ 0{,}2 \end{bmatrix}
\;\Rightarrow\;
h_1 = \tanh(a_1) = \begin{bmatrix} 0{,}462117 \\ 0{,}197375 \end{bmatrix}
$$

**Langkah 2** — input $x_2 = [0, 1]^\top$ ("suka"):

$$
W_{xh} x_2 = \begin{bmatrix} -0{,}3 \\ 0{,}4 \end{bmatrix}, \qquad
W_{hh} h_1 = \begin{bmatrix} 0{,}1(0{,}462117) + 0{,}2(0{,}197375) \\ -0{,}1(0{,}462117) + 0{,}3(0{,}197375) \end{bmatrix}
= \begin{bmatrix} 0{,}085687 \\ 0{,}013001 \end{bmatrix}
$$

$$
a_2 = \begin{bmatrix} -0{,}214313 \\ 0{,}413001 \end{bmatrix}
\;\Rightarrow\;
h_2 = \tanh(a_2) = \begin{bmatrix} -0{,}211091 \\ 0{,}391018 \end{bmatrix}
$$

**Prediksi next-token** (Persamaan 6):

$$
z = W_{hy} h_2 = \begin{bmatrix} -0{,}015582 \\ 0{,}496563 \end{bmatrix}, \qquad
e^{z} = \begin{bmatrix} 0{,}984538 \\ 1{,}643065 \end{bmatrix}, \qquad
\hat{y}_2 = \frac{e^z}{2{,}627603} = \begin{bmatrix} 0{,}3747 \\ 0{,}6253 \end{bmatrix}
$$

**Loss** jika target sebenarnya "makan" (indeks 0), Persamaan (7):

$$
\mathcal{L}_2 = -\ln(0{,}3747) \approx 0{,}9817 \text{ nat}
$$

**Interpretasi:** (a) $h_2 \neq \tanh(W_{xh}x_2)$ — kontribusi memori $W_{hh}h_1$ menggeser aktivasi: inilah "konteks" bekerja secara numerik. (b) Bobot acak ini justru memilih "tidur" (0,625) padahal target "makan"; loss 0,98 > $\ln 2 \approx 0{,}693$ (loss tebakan seragam) — pelatihan akan menggeser bobot hingga $P(\text{makan})$ naik. (c) Nilai $\tanh'(a) = 1 - h^2$ di sini: $1 - h_1^2 = [0{,}7864,\ 0{,}9610]$ dan $1 - h_2^2 = [0{,}9554,\ 0{,}8471]$ — semuanya $< 1$, bahan baku penyusutan gradien berikut.

### 7.3 Vanishing/exploding gradient secara numerik

**(a) Tabel faktor penyusutan $\gamma^{\,\text{jarak}}$** — batas atas (12) dengan $\gamma = \gamma_\phi \lVert W_{hh} \rVert_2$:

| $\gamma$ | jarak 2 | jarak 5 | jarak 10 | jarak 20 | jarak 50 |
|---|---|---|---|---|---|
| 0,5 | 0,250 | 0,0313 | $9{,}77\times10^{-4}$ | $9{,}54\times10^{-7}$ | $8{,}88\times10^{-16}$ |
| 0,9 | 0,810 | 0,590 | 0,349 | 0,122 | $5{,}15\times10^{-3}$ |
| 1,0 | 1 | 1 | 1 | 1 | 1 |
| 1,1 | 1,210 | 1,611 | 2,594 | 6,727 | 117,4 |
| 1,5 | 2,250 | 7,594 | 57,67 | 3325 | $6{,}38\times10^{8}$ |

**Interpretasi:** $\gamma = 0{,}5$ → sinyal belajar dependensi berjarak 20 praktis lenyap ($10^{-6}$); $\gamma = 1{,}5$ → gradien meledak dalam 20 langkah (ribuan kali). Zona aman sangat sempit di sekitar 1 — sulit dipertahankan selama pelatihan; karena itu diperlukan arsitektur (gating/attention), bukan sekadar penyetelan bobot.

**(b) Kontras jalur aditif LSTM.** Ambil skalar $c_t = f\,c_{t-1} + i\,\tilde{c}$ dengan $f = 0{,}9$, $i = 0{,}1$, $\tilde{c} = 1$, $c_0 = 0$. Maka $c_{10} = 1 - 0{,}9^{10} = 0{,}6513$, dan faktor gradiennya $\partial c_{10}/\partial c_0 = 0{,}9^{10} = 0{,}3487$ — bandingkan RNN dengan $\gamma = 0{,}5$ pada jarak sama: $0{,}00098$. Jika gate belajar $f \approx 1$, faktor $\to 1$: memori dan gradien bertahan. Ini demonstrasi mini *constant error carousel* (5.7).

**(c) Gradient clipping.** Gradien dengan $\lVert g \rVert = 250$ dan $\tau = 5$ diskalakan menjadi $g \cdot \tfrac{5}{250} = 0{,}02\,g$ — arah tetap, norma menjadi 5 (Persamaan 13).

### 7.4 Biaya komputasi: kapan self-attention lebih mahal?

Dengan $d = 512$, bandingkan suku dominan $n d^2$ (recurrent) vs $n^2 d$ (self-attention); rasio $= n/d$:

| $n$ | Recurrent $n d^2$ | Self-attention $n^2 d$ | Rasio SA/RNN |
|---|---|---|---|
| 64 | 16.777.216 | 2.097.152 | 0,125 (SA 8× lebih murah) |
| 512 | 134.217.728 | 134.217.728 | 1 (impas) |
| 1000 | 262.144.000 | 512.000.000 | ±1,95 (SA lebih mahal) |
| 4096 | 1.073.741.824 | 8.589.934.592 | 8 (SA jauh lebih mahal) |

**Interpretasi:** untuk sekuens pendek-menengah ($n < d$), self-attention justru lebih murah per lapisan **dan** paralel — kombinasi yang menjelaskan dominasi Transformer. Untuk konteks sangat panjang ($n \gg d$), biaya kuadratik menjadi hambatan; ini area riset *efficient/linear attention*. Angka ini mengabaikan konstanta dan biaya lapisan feedforward — gunakan sebagai perbandingan orde, bukan estimasi runtime.[^vaswani2017]

---

## 8. Ringkasan dan Poin Kunci (Summary and Key Takeaways)

1. **Masalah inti:** data sekuens melanggar asumsi i.i.d. dan berukuran variabel; urutan dan dependensi (termasuk jarak jauh) membawa informasi.
2. **Formulasi probabilistik:** chain rule (Persamaan 1) memfaktorkan distribusi sekuens secara eksak; n-gram memangkas konteks (aproksimasi Markov), sedangkan RNN/Transformer mengaproksimasi conditional penuh.
3. **RNN = sistem dinamis dengan parameter sharing:** $h_t$ merangkum masa lalu; unrolling sepanjang waktu menjelaskan sekaligus fleksibilitas panjang dan patologi gradiennya.
4. **Dua penyakit, dua obat:** *vanishing/exploding gradient* (produk Jacobian, Persamaan 10–12) diobati oleh **gating aditif** (LSTM/GRU) dan clipping; *bottleneck vektor konteks* diobati oleh **attention** (konteks dinamis, Persamaan 16).
5. **Menuju Transformer:** attention memperpendek jalur dependensi; Transformer membuang rekurensi sepenuhnya → jalur $O(1)$ dan pelatihan paralel, dengan harga $O(n^2)$ dan keharusan positional encoding. Inference autoregressive tetap sekuensial untuk semua arsitektur.
6. **Evaluasi:** cross-entropy/NLL untuk pelatihan; perplexity = eksponensial loss rata-rata per token, ditafsirkan sebagai *effective branching factor*.
7. **Benang merah konseptual:** *cara informasi mengalir maju* (memori → konteks dinamis → koneksi langsung semua-posisi) menentukan *cara gradien mengalir mundur* — dan itulah yang menentukan apa yang bisa dipelajari model.

---

## 9. Kartu Referensi Cepat (Cheatsheet)

**Definisi kilat**

| Istilah | Arti singkat |
|---|---|
| Sequence modeling | memodelkan data terurut dengan dependensi antar-elemen |
| Autoregressive | $P(w_{1:n}) = \prod_t P(w_t \mid w_{<t})$; generate kiri→kanan |
| Hidden state | ringkasan berdimensi tetap dari prefix |
| Teacher forcing | input latihan = ground truth, bukan prediksi sendiri |
| Causal | posisi $t$ hanya melihat posisi $\le t$ |
| Bottleneck | seluruh sumber dipampatkan ke satu vektor konteks |
| Attention | rata-rata tertimbang state sumber, bobot terdiferensiasi |
| Perplexity | $\exp(\text{NLL rata-rata/token})$; makin kecil makin baik |

**Persamaan esensial**

| # | Persamaan | Nama |
|---|---|---|
| 1 | $P(w_{1:n}) = \prod_{t} P(w_t \mid w_{<t})$ | chain rule / autoregressive |
| 2 | $\widehat{P}(b \mid a) = C(a,b)/C(a)$ | MLE bigram |
| 3 | $h_t = \tanh(W_{xh}x_t + W_{hh}h_{t-1} + b_h)$ | RNN (Elman) |
| 4 | $\hat{y}_t = \mathrm{softmax}(W_{hy}h_t + b_y)$ | output layer |
| 5 | $\mathcal{L} = -\sum_t \log P_\theta(w_t \mid w_{<t})$ | loss NLL/CE |
| 6 | $\mathrm{PP} = \exp(\mathcal{L}/n)$ | perplexity |
| 7 | $\partial h_j/\partial h_{j-1} = \mathrm{diag}(\tanh'(a_j))\,W_{hh}$ | Jacobian BPTT |
| 8 | $\lVert \text{produk} \rVert \le (\gamma_\phi \lVert W_{hh} \rVert_2)^{t-k}$ | batas vanishing/exploding |
| 9 | $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$ | LSTM cell update |
| 10 | $h_t = (1-z_t)\odot h_{t-1} + z_t \odot \tilde{h}_t$ | GRU update |
| 11 | $c_i = \sum_j \alpha_{ij} h_j,\; \alpha_{ij} = \mathrm{softmax}_j(e_{ij})$ | attention context |
| 12 | $\mathrm{softmax}(QK^\top/\sqrt{d_k})\,V$ | scaled dot-product attention |

**Simbol kunci:** $n$ panjang sekuens; $d_x, d_h, d$ dimensi input/hidden/model; $\lvert V \rvert$ ukuran kosakata; $\gamma_\phi$ maks turunan aktivasi (tanh 1; sigmoid 0,25); $\tau$ ambang clipping; $\odot$ Hadamard.

**Kompleksitas (per lapisan):** RNN $O(nd^2)$, sekuensial $O(n)$, jalur $O(n)$ • Self-attention $O(n^2 d)$, sekuensial $O(1)$, jalur $O(1)$ • Titik impas biaya: $n = d$.

**Hyperparameter umum:** $d_h$ (kapasitas memori), jumlah lapisan, panjang truncated BPTT, ambang clipping $\tau$ (1–5), rasio teacher forcing, arah (uni/bidirectional).

**Prinsip:** chain rule eksak, Markov aproksimasi • produk Jacobian → efek eksponensial • jalur aditif menjaga gradien • konteks dinamis menghapus bottleneck • paralel saat training ≠ paralel saat inference.

---

## 10. Asesmen Pemahaman (Knowledge Assessment)

> [!question] Soal 1 — Konseptual
> Tuliskan faktorisasi $P(\text{"saya suka makan nasi"})$ menurut chain rule penuh dan menurut asumsi bigram. Jelaskan secara presisi informasi apa yang dibuang oleh asumsi bigram, dan mengapa chain rule disebut *eksak* sedangkan bigram disebut *aproksimasi*. Berikan satu contoh dependensi dalam kalimat yang tidak dapat ditangkap bigram.

> [!question] Soal 2 — Numerik
> Gunakan tabel bigram pada Bagian 7.1. Hitung $P(\text{"}\langle s \rangle \text{ saya suka makan ayam } \langle /s \rangle\text{"})$ dan perplexity-nya ($n=5$). Bandingkan dengan perplexity kalimat "saya suka makan nasi" (1,4310): kalimat mana yang dianggap model lebih "mudah", dan faktor mana yang menyebabkan perbedaan?

> [!question] Soal 3 — Numerik + analitis
> Diberikan RNN skalar $h_t = \tanh(0{,}8\,h_{t-1} + 0{,}5\,x_t)$ dengan $h_0 = 0$ dan input $x_1 = 1, x_2 = 1, x_3 = 0$. (a) Hitung $h_1, h_2, h_3$ (4 desimal). (b) Hitung $\partial h_3 / \partial h_1$. (c) Jelaskan mengapa hasil (b) mengilustrasikan vanishing gradient, dan apa yang terjadi jika koefisien rekuren dinaikkan menjadi 2,0.

> [!question] Soal 4 — Analitis
> Bandingkan lapisan recurrent dan self-attention pada tiga sumbu: kompleksitas per lapisan, jumlah operasi sekuensial, dan panjang jalur dependensi maksimum. Jelaskan mengapa operasi sekuensial $O(n)$ merugikan pelatihan di GPU tetapi *tidak* dapat dihindari saat inference autoregressive. Untuk $d = 512$, tentukan apakah self-attention lebih murah atau lebih mahal per lapisan pada $n = 64$ dan $n = 1000$, dan sebutkan titik impasnya.

> [!question] Soal 5 — Konseptual
> Jelaskan masalah *bottleneck* pada encoder–decoder RNN dan bagaimana attention Bahdanau menyelesaikannya (rujuk mekanisme $\alpha_{ij}$ dan $c_i$). Mengapa LSTM yang lebih kuat *tidak* dengan sendirinya menyelesaikan bottleneck? Mengapa jawaban-jawaban ini menjadi argumen menuju arsitektur Transformer?

---

## 11. Jawaban dan Pembahasan Asesmen (Assessment Answers and Explanations)

> [!success] Jawaban 1
> **Chain rule penuh (eksak):**
> $P(\text{saya suka makan nasi}) = P(\text{saya} \mid \langle s \rangle)\, P(\text{suka} \mid \langle s \rangle, \text{saya})\, P(\text{makan} \mid \langle s \rangle, \text{saya}, \text{suka})\, P(\text{nasi} \mid \langle s \rangle, \text{saya}, \text{suka}, \text{makan})$.
> **Bigram (aproksimasi):** setiap kondisi dipangkas menjadi satu token terakhir: $P(\text{saya} \mid \langle s \rangle)\, P(\text{suka} \mid \text{saya})\, P(\text{makan} \mid \text{suka})\, P(\text{nasi} \mid \text{makan})$.
> Chain rule adalah identitas aljabar dari definisi conditional probability — benar tanpa asumsi apa pun. Bigram *mengasumsikan* $w_t$ independen bersyarat dari $w_{1:t-2}$ diberikan $w_{t-1}$; asumsi ini umumnya salah untuk bahasa. Contoh dependensi yang hilang: pada "saya suka makan **nasi**" vs "saya suka nasi **goreng**", pilihan token setelah "nasi" bergantung pada kata sebelumnya ("makan" vs "suka") — bigram dengan konteks "nasi" saja tidak dapat membedakan kedua riwayat. (Rujuk 5.1–5.2.)

> [!success] Jawaban 2
> Faktor: $P(\text{saya} \mid \langle s \rangle) = 1$; $P(\text{suka} \mid \text{saya}) = 1$; $P(\text{makan} \mid \text{suka}) = 2/3$; $P(\text{ayam} \mid \text{makan}) = 1/2$; $P(\langle /s \rangle \mid \text{ayam}) = 1$.
> $$P = 1 \times 1 \times \tfrac{2}{3} \times \tfrac{1}{2} \times 1 = \tfrac{1}{3} \approx 0{,}3333$$
> $$\mathrm{PP} = (1/3)^{-1/5} = 3^{1/5} = e^{\ln 3 / 5} = e^{0{,}21972} \approx 1{,}2457$$
> Karena $1{,}2457 < 1{,}4310$, model menganggap "…makan ayam" **lebih mudah**. Penyebabnya adalah faktor terakhir: $P(\langle /s \rangle \mid \text{ayam}) = 1$ (setiap "ayam" di korpus langsung mengakhiri kalimat), sedangkan jalur "nasi" harus membayar ketidakpastian tambahan $P(\langle /s \rangle \mid \text{nasi}) = 1/2$ karena "nasi" bisa berlanjut ke "goreng". Probabilitas lebih tinggi ⇔ perplexity lebih rendah — konsisten dengan Persamaan (8).

> [!success] Jawaban 3
> **(a)** $h_1 = \tanh(0{,}5 \cdot 1) = \tanh(0{,}5) = 0{,}4621$.
> $h_2 = \tanh(0{,}8 \cdot 0{,}4621 + 0{,}5) = \tanh(0{,}8697) = 0{,}7012$.
> $h_3 = \tanh(0{,}8 \cdot 0{,}7012 + 0) = \tanh(0{,}5610) = 0{,}5087$.
> **(b)** Dengan $\tanh'(a) = 1 - h^2$:
> $\dfrac{\partial h_2}{\partial h_1} = 0{,}8\,(1 - 0{,}7012^2) = 0{,}8 \times 0{,}5083 = 0{,}4066$;
> $\dfrac{\partial h_3}{\partial h_2} = 0{,}8\,(1 - 0{,}5087^2) = 0{,}8 \times 0{,}7412 = 0{,}5930$;
> $$\frac{\partial h_3}{\partial h_1} = 0{,}5930 \times 0{,}4066 \approx 0{,}2411$$
> **(c)** Hanya ±24% sinyal gradien tersisa setelah **dua** langkah — setiap faktor $< 1$ karena $0{,}8 < 1$ *dan* $\tanh' \le 1$; pada jarak 20 efeknya eksponensial (Tabel 7.3): pengaruh $h_1$ terhadap loss jauh nyaris tak terpelajari. Jika koefisien rekuren = 2,0, faktor per langkah dapat melebihi 1 (mis. saat $h$ kecil, $2(1-h^2) \approx 2$) → gradien **meledak** secara eksponensial; mitigasinya gradient clipping (Persamaan 13), yang menstabilkan ukuran langkah tetapi tidak memulihkan informasi dependensi jauh yang sudah hilang.

> [!success] Jawaban 4
> | Sumbu | Recurrent | Self-attention |
> |---|---|---|
> | Kompleksitas/lapisan | $O(n d^2)$ | $O(n^2 d)$ |
> | Operasi sekuensial | $O(n)$ | $O(1)$ |
> | Jalur dependensi maks | $O(n)$ | $O(1)$ |
>
> Saat **pelatihan**, seluruh sekuens sudah tersedia; self-attention menghitung semua posisi dalam satu perkalian matriks besar (sangat cocok GPU), sedangkan RNN harus menunggu $h_{t-1}$ sebelum menghitung $h_t$ → $n$ langkah kernel kecil yang under-utilize GPU. Saat **inference autoregressive**, token berikutnya *belum ada* sebelum di-generate, sehingga langkah sekuensial $O(n)$ tidak dapat dihindari oleh arsitektur mana pun (Diagram 6.8).
> Biaya: rasio SA/RNN $= n/d$. Untuk $d = 512$: $n = 64 \Rightarrow$ rasio $0{,}125$ (SA **8× lebih murah**: $2{,}10$ juta vs $16{,}78$ juta operasi orde-dominan); $n = 1000 \Rightarrow$ rasio $\approx 1{,}95$ (SA lebih mahal: $512$ juta vs $262$ juta). Titik impas: $n = d = 512$ (keduanya $134{,}2$ juta). (Rujuk 4.9 dan 7.4.)

> [!success] Jawaban 5
> **Bottleneck:** encoder memampatkan seluruh kalimat sumber menjadi satu vektor $c = h_n$ berdimensi tetap; kapasitasnya tidak bertambah ketika kalimat memanjang, sehingga informasi detail hilang dan kualitas terjemahan turun untuk kalimat panjang.[^bahdanau2015]
> **Solusi attention:** semua state encoder $h_{1:n}$ tetap tersedia; untuk setiap langkah decoder $i$, skor alignment $e_{ij}$ mengukur relevansi $h_j$ terhadap state decoder, softmax mengubahnya menjadi distribusi bobot $\alpha_{ij}$, dan konteks **dinamis** $c_i = \sum_j \alpha_{ij} h_j$ dibentuk khusus untuk langkah itu. Tidak ada lagi satu vektor pemampat; jalur dari posisi sumber mana pun ke posisi target mana pun menjadi langsung (Panjang jalur $O(1)$ antar sisi).
> **Mengapa LSTM tidak cukup:** LSTM memperbaiki *cara gradien dan memori bertahan di sepanjang rantai rekuren* (masalah pelatihan/memori intra-sekuens), tetapi arsitektur encoder–decoder tetap mewajibkan seluruh sumber melewati satu vektor sebelum decoder bekerja — masalah *kapasitas antarmuka* encoder→decoder tidak tersentuh oleh gating. Kedua masalah bersifat independen (lihat distingsi 3.3).
> **Menuju Transformer:** jika attention sudah menyediakan koneksi langsung antar-posisi dan jalur gradien pendek, rekurensi hanya menyisakan kerugian (sekuensialitas $O(n)$, jalur intra-sekuens $O(n)$). Vaswani et al. karena itu membuang rekurensi dan menyusun model murni dari self-attention — "Attention is all you need" — dengan konsekuensi keharusan positional encoding dan biaya $O(n^2)$.[^vaswani2017] Langkah selanjutnya: [Self-Attention](/introduction-to-transformer/self-attention.md) dan [Positional Encoding](/introduction-to-transformer/positional-encoding.md).

---

> [!note] Navigasi Obsidian (ekstensi non-OKF)
> Bab induk: [[Introduction to Transformer]] • Topik lanjutan: [[Self-Attention]] · [[Positional Encoding]] · [[Encoder-Decoder Architecture]]
> Tautan WikiLink di atas adalah kenyamanan navigasi Obsidian; tautan resmi antar-concept OKF menggunakan Markdown link bundle-relative sebagaimana di body dokumen.

## Referensi

Seluruh sumber terdaftar pada frontmatter `sources`; atribusi per-klaim menggunakan footnote berlabel `id` sesuai OKF §5.1.[^okf-spec]

[^okf-spec]: Open Knowledge Format (OKF) Specification, v0.3 (November 2026). https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
[^elman1990]: Elman, J. L. (1990). Finding Structure in Time. *Cognitive Science*, 14(2), 179–211. https://doi.org/10.1207/s15516709cog1402_1
[^rumelhart1986]: Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323, 533–536. https://doi.org/10.1038/323533a0
[^werbos1990]: Werbos, P. J. (1990). Backpropagation through time: what it does and how to do it. *Proceedings of the IEEE*, 78(10), 1550–1560. https://doi.org/10.1109/5.58337
[^bengio1994]: Bengio, Y., Simard, P., & Frasconi, P. (1994). Learning long-term dependencies with gradient descent is difficult. *IEEE Transactions on Neural Networks*, 5(2), 157–166. https://doi.org/10.1109/72.279181
[^hochreiter1997]: Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735
[^schuster1997]: Schuster, M., & Paliwal, K. K. (1997). Bidirectional recurrent neural networks. *IEEE Transactions on Signal Processing*, 45(11), 2673–2681. https://doi.org/10.1109/78.650093
[^bengio2003]: Bengio, Y., Ducharme, R., Vincent, P., & Jauvin, C. (2003). A Neural Probabilistic Language Model. *Journal of Machine Learning Research*, 3, 1137–1155. https://www.jmlr.org/papers/v3/bengio03a.html
[^pascanu2013]: Pascanu, R., Mikolov, T., & Bengio, Y. (2013). On the difficulty of training recurrent neural networks. *ICML 2013*, PMLR 28(3), 1310–1318. https://proceedings.mlr.press/v28/pascanu13.html
[^cho2014]: Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation. *EMNLP 2014*. https://arxiv.org/abs/1406.1078
[^sutskever2014]: Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to Sequence Learning with Neural Networks. *NeurIPS 2014*. https://arxiv.org/abs/1409.3215
[^bahdanau2015]: Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural Machine Translation by Jointly Learning to Align and Translate. *ICLR 2015*. https://arxiv.org/abs/1409.0473
[^vaswani2017]: Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *NeurIPS 2017*. https://arxiv.org/abs/1706.03762
[^goodfellow2016]: Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 10: Sequence Modeling — Recurrent and Recursive Nets. MIT Press. https://www.deeplearningbook.org/
[^jurafsky-slp3]: Jurafsky, D., & Martin, J. H. *Speech and Language Processing*, 3rd edition draft (diakses Desember 2026) — bab n-gram dan evaluasi language model. https://web.stanford.edu/~jurafsky/slp3/
[^bai2018]: Bai, S., Kolter, J. Z., & Koltun, V. (2018). An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling. https://arxiv.org/abs/1803.01271
[^devlin2019]: Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL 2019*. https://arxiv.org/abs/1810.04805