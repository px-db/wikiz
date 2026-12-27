---
id: okf:concept:transformer-llm:transformer-architecture:introduction-to-transformer:permasalahan-rnn-dan-lstm
title: Permasalahan RNN dan LSTM
description: Materi belajar tentang keterbatasan RNN dan LSTM yang memotivasi attention dan Transformer.
type: Learning Material
tags: [introduction-to-transformer, rnn, lstm, vanishing-gradient, deep-learning]
status: draft
generated: { by: claude/sonnet-5.6, at: "2026-12-27" }
sources:
  - id: bengio1994
    resource: https://doi.org/10.1109/72.279181
    title: "Bengio, Simard, Frasconi (1994). Learning long-term dependencies with gradient descent is difficult"
  - id: hochreiter1997
    resource: https://doi.org/10.1162/neco.1997.9.8.1735
    title: "Hochreiter, Schmidhuber (1997). Long Short-Term Memory"
  - id: gers2000
    resource: https://doi.org/10.1162/089976600300015015
    title: "Gers, Schmidhuber, Cummins (2000). Learning to Forget: Continual Prediction with LSTM"
  - id: pascanu2013
    resource: https://arxiv.org/abs/1211.5063
    title: "Pascanu, Mikolov, Bengio (2013). On the difficulty of training Recurrent Neural Networks"
  - id: cho2014
    resource: https://arxiv.org/abs/1406.1078
    title: "Cho et al. (2014). Learning Phrase Representations using RNN Encoder-Decoder"
  - id: cho2014b
    resource: https://arxiv.org/abs/1409.1259
    title: "Cho et al. (2014). On the Properties of Neural Machine Translation: Encoder-Decoder Approaches"
  - id: sutskever2014
    resource: https://arxiv.org/abs/1409.3215
    title: "Sutskever, Vinyals, Le (2014). Sequence to Sequence Learning with Neural Networks"
  - id: bahdanau2015
    resource: https://arxiv.org/abs/1409.0473
    title: "Bahdanau, Cho, Bengio (2015). Neural Machine Translation by Jointly Learning to Align and Translate"
  - id: jozefowicz2015
    resource: https://proceedings.mlr.press/v37/jozefowicz15.html
    title: "Jozefowicz, Zaremba, Sutskever (2015). An Empirical Exploration of Recurrent Network Architectures"
  - id: khandelwal2018
    resource: https://arxiv.org/abs/1805.04623
    title: "Khandelwal et al. (2018). Sharp Nearby, Fuzzy Far Away"
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Vaswani et al. (2017). Attention Is All You Need"
  - id: goodfellow2016
    resource: https://www.deeplearningbook.org/contents/rnn.html
    title: "Goodfellow, Bengio, Courville (2016). Deep Learning, Bab 10"
  - id: okf-spec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: "Open Knowledge Format Specification v0.3"
---


# Permasalahan RNN dan LSTM

**Bab:** Introduction to Transformer

> [!abstract] Tujuan Pembelajaran
> Setelah mempelajari materi ini, Anda mampu:
> 1. menjelaskan cara kerja RNN dan LSTM;
> 2. menurunkan penyebab *vanishing gradient* dan *exploding gradient*;
> 3. menjelaskan mengapa LSTM hanya **mengurangi**, bukan menghapus, masalah tersebut;
> 4. menjelaskan keterbatasan komputasi sekuensial dan *fixed-length context vector*;
> 5. menghubungkan semua keterbatasan itu dengan lahirnya *attention* dan Transformer.

**Navigasi:** [[#1. Prasyarat dan Fundamental]] · [[#2. Rumusan Masalah dan Motivasi]] · [[#3. Definisi dan Konsep Inti]] · [[#4. Penjelasan Teknis]] · [[#5. Formulasi Matematis]] · [[#6. Diagram dan Penjelasan Visual]] · [[#7. Contoh Numerik dan Ilustrasi]] · [[#8. Ringkasan]] · [[#9. Cheatsheet]] · [[#10. Asesmen]] · [[#11. Jawaban dan Pembahasan]]

> [!info] Catatan kepatuhan format
> Berkas ini mengikuti OKF v0.3.[^okf-spec] Dua fitur yang dipakai berada di luar cakupan OKF:
> - **LaTeX**: OKF menetapkan *body* berupa CommonMark dengan tabel GFM dan *footnotes*, serta menyarankan (SHOULD NOT) agar tidak bergantung pada ekstensi lain. Rumus di sini membutuhkan renderer matematika seperti Obsidian.
> - **WikiLinks dan callout**: `[[...]]` tidak dianggap *link* oleh OKF, sehingga hanya dipakai untuk navigasi dalam berkas. Callout tampil sebagai *blockquote* biasa di luar Obsidian.

---

## 1. Prasyarat dan Fundamental

### 1.1 Data sekuensial

**Data sekuensial** (*sequential data*) adalah data yang urutannya bermakna: teks, suara, sinyal sensor, atau deret harga. Kalimat "anjing menggigit orang" dan "orang menggigit anjing" berisi kata yang sama, tetapi maknanya berbeda.

Kita menuliskan sekuens sebagai $x_1, x_2, \ldots, x_T$, dengan $T$ sebagai panjang sekuens. Setiap $x_t$ adalah vektor, misalnya **word embedding** dari sebuah token.

### 1.2 Neural network dan training

Satu lapisan *neural network* menghitung $h = \phi(Wx + b)$: transformasi linear, lalu **activation function** nonlinear.

| Fungsi | Rumus | Rentang keluaran | Turunan maksimum |
|---|---|---|---|
| Sigmoid | $\sigma(z) = 1/(1+e^{-z})$ | $(0, 1)$ | $0{,}25$ |
| Tanh | $\tanh(z)$ | $(-1, 1)$ | $1$ |

Training dilakukan dengan **gradient descent**: $\theta \leftarrow \theta - \eta \nabla_\theta L$, dengan $\theta$ parameter, $\eta$ *learning rate*, dan $L$ *loss*. Gradien dihitung dengan **backpropagation**, yaitu penerapan *chain rule* dari keluaran ke masukan.

### 1.3 Aljabar linear yang diperlukan

- **Jacobian** $\partial h_t / \partial h_{t-1}$ adalah matriks berisi turunan setiap elemen $h_t$ terhadap setiap elemen $h_{t-1}$.
- **Norm** vektor $\lVert v \rVert$ mengukur panjang vektor.
- **Singular value** terbesar $\sigma_{\max}(W)$ adalah faktor regangan maksimum matriks $W$.
- **Eigenvalue** menunjukkan faktor skala pada arah tertentu. **Spectral radius** $\rho(W)$ adalah nilai mutlak eigenvalue terbesar.
- **Perkalian elemen demi elemen** ($\odot$) mengalikan dua vektor pada posisi yang sama.

**Kaitannya dengan topik:** pelatihan RNN mengalikan banyak Jacobian secara berantai. Ukuran matriks-matriks itu menentukan apakah gradien menyusut atau membesar.

---

## 2. Rumusan Masalah dan Motivasi

### 2.1 Masalah yang ingin diselesaikan

Model sekuens perlu (a) menerima panjang masukan yang bervariasi, (b) memperhatikan urutan, dan (c) menghubungkan informasi yang berjauhan (**long-term dependency**).

Contoh:

> "**Buku** yang dipinjam oleh teman-teman saya dari perpustakaan kota minggu lalu ternyata sudah **robek**."

Kata "robek" menerangkan "buku", bukan "perpustakaan" atau "teman-teman". Model harus mempertahankan informasi "buku" melewati banyak kata.

### 2.2 Keterbatasan pendekatan sebelum RNN

| Pendekatan | Cara kerja | Keterbatasan |
|---|---|---|
| Bag-of-Words | Menghitung frekuensi kata | Urutan hilang |
| n-gram | Memprediksi dari $n-1$ kata terakhir | Konteks pendek; data makin jarang (*sparsity*) saat $n$ membesar |
| Feedforward dengan *fixed window* | Masukan berupa jendela berukuran tetap | Tidak melihat di luar jendela; parameter bergantung pada ukuran jendela |

**RNN** menjawabnya dengan membawa **hidden state** dari satu langkah ke langkah berikutnya, memakai parameter yang sama di setiap langkah.[^goodfellow2016]

### 2.3 Masalah baru yang muncul

1. Gradien menghilang atau meledak pada sekuens panjang.[^bengio1994][^pascanu2013]
2. Komputasi antar-langkah tidak dapat diparalelkan.[^vaswani2017]
3. Pada arsitektur *encoder–decoder* awal, seluruh masukan dipadatkan ke satu vektor berukuran tetap.[^cho2014b][^bahdanau2015]

**Signifikansi praktis:** keterbatasan ini berdampak pada *machine translation*, peringkasan dokumen, *speech recognition*, pemodelan kode program, dan peramalan deret waktu yang panjang.

---

## 3. Definisi dan Konsep Inti

| Istilah | Definisi |
|---|---|
| **Recurrent Neural Network (RNN)** | Jaringan dengan koneksi berulang; keadaan saat ini merupakan fungsi masukan saat ini dan keadaan sebelumnya |
| **Hidden state** $h_t$ | Vektor ringkasan informasi dari $x_1$ sampai $x_t$ |
| **Backpropagation Through Time (BPTT)** | Backpropagation pada RNN yang dibentangkan (*unrolled*) sepanjang waktu |
| **Vanishing gradient** | Besar gradien menyusut mendekati nol, umumnya secara eksponensial terhadap jarak waktu |
| **Exploding gradient** | Besar gradien tumbuh sangat besar sehingga training tidak stabil |
| **Long-term dependency** | Ketergantungan keluaran pada masukan yang jauh di masa lalu |
| **LSTM** | RNN dengan *cell state* dan *gates* untuk mengatur penulisan, penyimpanan, dan pembacaan memori[^hochreiter1997][^gers2000] |
| **GRU** | Varian RNN bergerbang yang lebih ringkas, tanpa *cell state* terpisah[^cho2014] |
| **Information bottleneck** (konteks seq2seq) | Penyempitan informasi akibat representasi berukuran tetap |

> [!warning] Konsep yang sering tertukar
> - **Hidden state vs cell state:** pada LSTM, $c_t$ adalah memori internal; $h_t$ adalah bagian yang diekspos ke lapisan lain.
> - **Vanishing gradient vs forgetting:** *vanishing gradient* adalah masalah **training** (sinyal belajar melemah). *Forgetting* adalah hilangnya informasi pada **forward pass**. Keduanya berkaitan, tetapi tidak sama.
> - **Vanishing gradient vs gradien total nol:** gradien total bisa tetap besar karena kontribusi langkah dekat. Yang hilang adalah kontribusi **langkah jauh**, sehingga model bias ke pola jangka pendek.[^pascanu2013]
> - **Kedalaman waktu vs kedalaman lapisan:** RNN satu lapis pada 100 token memiliki jalur komputasi sepanjang 100 langkah.
> - **"Short-term memory" pada nama LSTM:** artinya memori jangka pendek (aktivasi, bukan bobot) yang dibuat bertahan **lama**.

---

## 4. Penjelasan Teknis

### 4.1 Cara kerja vanilla RNN

Pada setiap langkah $t$:

1. menerima $x_t$ dan $h_{t-1}$;
2. menggabungkannya dengan bobot $W_{xh}$ dan $W_{hh}$;
3. menerapkan $\tanh$ untuk menghasilkan $h_t$;
4. bila perlu, menghasilkan keluaran $y_t$ dari $h_t$.

Parameter dipakai bersama (*parameter sharing*) di semua langkah. Ini menghemat parameter, tetapi membuat matriks yang sama muncul berulang kali dalam perkalian gradien.

### 4.2 Masalah 1: Vanishing dan exploding gradient

Saat BPTT, sinyal error dari langkah $T$ harus melewati setiap langkah untuk mencapai langkah $k$. Di tiap langkah, sinyal dikalikan sebuah Jacobian. Ibarat permainan pesan berantai: bila tiap orang hanya meneruskan 90% isi pesan, setelah 50 orang tersisa sekitar 0,5%.

- Faktor per langkah cenderung $< 1$ → *vanishing*.
- Faktor per langkah cenderung $> 1$ → *exploding*.

**Penanganan exploding gradient:** *gradient clipping*, yaitu memperkecil gradien bila norm-nya melampaui ambang.[^pascanu2013] Clipping **tidak** memperbaiki *vanishing gradient*, karena tidak membangkitkan sinyal yang sudah hilang.

**Truncated BPTT:** gradien hanya dirambatkan sejauh $K$ langkah untuk menghemat memori dan waktu. Konsekuensinya, ketergantungan yang lebih panjang dari $K$ tidak mendapat sinyal gradien secara langsung.

### 4.3 Solusi parsial: LSTM

LSTM menambahkan jalur memori $c_t$ yang diperbarui secara **aditif**.

| Komponen | Pertanyaan yang dijawab |
|---|---|
| Forget gate $f_t$ | Seberapa banyak memori lama dipertahankan? |
| Input gate $i_t$ | Seberapa banyak informasi baru ditulis? |
| Candidate $\tilde{c}_t$ | Informasi baru apa yang diusulkan? |
| Cell state $c_t$ | Apa isi memori sekarang? |
| Output gate $o_t$ | Seberapa banyak memori diekspos? |

**Interaksinya:** gate membaca $h_{t-1}$ dan $x_t$; $f_t$ menyaring memori lama; $i_t$ menyaring kandidat; keduanya dijumlahkan menjadi $c_t$; lalu $o_t$ menghasilkan $h_t$.

Bila $f_t \approx 1$, informasi dan gradien dapat mengalir jauh. Desain awal 1997 memakai *Constant Error Carousel* dengan self-connection berbobot 1.[^hochreiter1997] *Forget gate* ditambahkan kemudian.[^gers2000] Inisialisasi *bias* forget gate dengan nilai positif (misalnya 1) membantu model mengingat sejak awal training.[^jozefowicz2015]

### 4.4 Mengapa LSTM belum cukup

1. **Vanishing gradient hanya dikurangi.** Nilai $f_t$ biasanya di bawah 1, sehingga perkaliannya tetap meluruh.
2. **Exploding gradient tetap mungkin**, sehingga clipping masih lazim dipakai.
3. **Kapasitas memori terbatas.** $c_t$ berukuran tetap, dan informasi baru bersaing dengan informasi lama. Sebuah studi pada LSTM *language model* menemukan model memakai sekitar 200 token konteks, dan hanya sekitar 50 token terdekat yang dibedakan secara tajam.[^khandelwal2018] Angka ini berlaku pada setup studi tersebut, bukan batas universal.
4. **Tetap sekuensial.** $h_t$ membutuhkan $h_{t-1}$. GPU dapat memparalelkan operasi matriks dan banyak sekuens dalam satu *batch*, tetapi tidak langkah waktu dalam satu sekuens.
5. **Lebih mahal.** Parameternya sekitar empat kali vanilla RNN pada ukuran yang sama.

### 4.5 Masalah 3: Fixed-length context vector

Pada *encoder–decoder* (seq2seq), encoder membaca kalimat sumber dan menyerahkan satu vektor $c = h_T$ kepada decoder.[^sutskever2014][^cho2014] Kalimat 5 kata dan 80 kata mendapat "wadah" yang sama besar. Kinerja model semacam ini dilaporkan turun saat kalimat memanjang.[^cho2014b]

**Attention** dari Bahdanau dkk. mengizinkan decoder melihat **semua** hidden state encoder dan memberi bobot berbeda pada tiap langkah keluaran.[^bahdanau2015] Bottleneck berkurang, tetapi encoder dan decoder masih RNN, sehingga tetap sekuensial.

### 4.6 Menuju Transformer

Transformer menghapus rekurensi dan mengandalkan **self-attention**.[^vaswani2017]

| Aspek | RNN/LSTM | Transformer |
|---|---|---|
| Jalur antara dua token berjarak $n$ | $O(n)$ langkah | $O(1)$ lapisan attention |
| Operasi sekuensial per lapisan (training) | $O(n)$ | $O(1)$ |
| Urutan | Tersirat dari rekurensi | Perlu *positional encoding* |
| Biaya terhadap panjang $n$ | Linear | Kuadratik (full self-attention) |

> [!note] Batasan klaim
> - Transformer tidak membuat masalah gradien mustahil terjadi. Stabilitasnya juga bergantung pada *residual connection*, *layer normalization*, dan inisialisasi.
> - Generasi teks *autoregressive* pada Transformer tetap menghasilkan token satu per satu.
> - Full self-attention mahal dalam komputasi dan memori untuk sekuens sangat panjang.

### 4.7 Kelebihan, keterbatasan, dan kapan dipakai

| Model | Kelebihan | Keterbatasan | Contoh penggunaan |
|---|---|---|---|
| Vanilla RNN | Sederhana, ringan | Sulit belajar dependensi panjang | Sekuens pendek, pembelajaran dasar |
| LSTM / GRU | Memori lebih baik; *state* berukuran tetap saat inferensi | Sekuensial; kapasitas terbatas | *Streaming* sensor, deret waktu, perangkat kecil |
| Transformer | Paralel saat training; akses langsung antar-token | Biaya kuadratik | NLP skala besar, translation, code |

RNN/LSTM masih masuk akal bila data tiba secara *streaming*, sumber daya terbatas, atau data latih sedikit.

---

## 5. Formulasi Matematis

### 5.1 Simbol

| Simbol | Arti | Dimensi |
|---|---|---|
| $t, k, T$ | Indeks waktu, langkah asal, panjang sekuens | skalar |
| $x_t$ | Masukan langkah $t$ | $d_x$ |
| $h_t$ | Hidden state | $d_h$ |
| $y_t$ | Keluaran | $d_y$ |
| $c_t, \tilde{c}_t$ | Cell state dan kandidatnya | $d_h$ |
| $f_t, i_t, o_t$ | Forget, input, output gate | $d_h$ |
| $W_{xh}$ | Bobot masukan ke hidden | $d_h \times d_x$ |
| $W_{hh}$ | Bobot rekuren | $d_h \times d_h$ |
| $W_{hy}$ | Bobot hidden ke keluaran | $d_y \times d_h$ |
| $W_f, W_i, W_c, W_o$ | Bobot gate dan kandidat | $d_h \times (d_h + d_x)$ |
| $b_\ast$ | Bias | sesuai keluaran |
| $L, L_t$ | Loss total dan loss langkah $t$ | skalar |
| $g, \tau$ | Vektor gradien dan ambang clipping | vektor, skalar |

### 5.2 Forward pass RNN

$$h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b_h), \qquad y_t = W_{hy} h_t + b_y$$

- **Dibaca:** "h-t sama dengan tanh dari W-h-h kali h-t-minus-satu, ditambah W-x-h kali x-t, ditambah bias."
- **Intuisi:** memori baru adalah campuran memori lama dan masukan baru.
- **Asumsi:** $h_0$ diinisialisasi (umumnya nol), parameter sama di semua langkah.
- **Peran:** rekurensi inilah sumber kemampuan sekaligus keterbatasan RNN.

### 5.3 Gradien melalui BPTT

Loss total adalah $L = \sum_{t=1}^{T} L_t$. Kontribusi loss di langkah $T$ melalui keadaan di langkah $k$ melibatkan:

$$\frac{\partial L_T}{\partial h_k} = \frac{\partial L_T}{\partial h_T} \prod_{t=T}^{k+1} \frac{\partial h_t}{\partial h_{t-1}}, \qquad \frac{\partial h_t}{\partial h_{t-1}} = \operatorname{diag}(1 - h_t^2)\, W_{hh}$$

- **Dibaca:** "turunan L-T terhadap h-k sama dengan turunan L-T terhadap h-T dikali rangkaian Jacobian dari langkah T turun ke k tambah satu."
- **Simbol:** $\operatorname{diag}(1-h_t^2)$ adalah matriks diagonal berisi turunan $\tanh$; urutan indeks $T$ ke $k+1$ penting karena perkalian matriks tidak komutatif.
- **Intuisi:** makin jauh jarak $T-k$, makin banyak matriks yang dikalikan.
- **Asumsi:** fungsi terdiferensialkan dan konvensi gradien sebagai vektor baris.

### 5.4 Batas norm

$$\left\lVert \frac{\partial h_T}{\partial h_k} \right\rVert \le \left( \gamma \, \sigma_{\max}(W_{hh}) \right)^{T-k}$$

- **Simbol:** $\gamma$ adalah batas atas turunan aktivasi ($1$ untuk tanh, $0{,}25$ untuk sigmoid).
- **Dibaca:** "norm Jacobian jarak jauh paling besar sama dengan gamma kali sigma-maks, dipangkatkan selisih waktu."
- **Intuisi dan syarat:** bila $\gamma\,\sigma_{\max} < 1$, gradien **pasti** menyusut eksponensial (syarat **cukup** untuk *vanishing*). Bila $\gamma\,\sigma_{\max} > 1$, ledakan **mungkin** terjadi tetapi tidak pasti (syarat **perlu** untuk *exploding*).[^pascanu2013]
- **Peran:** menjelaskan secara formal kesulitan dependensi panjang.

### 5.5 Gradient clipping

$$g \leftarrow \begin{cases} g \cdot \dfrac{\tau}{\lVert g \rVert} & \text{jika } \lVert g \rVert > \tau \\[4pt] g & \text{jika } \lVert g \rVert \le \tau \end{cases}$$

- **Dibaca:** "jika norm g melebihi tau, skalakan g agar norm-nya sama dengan tau."
- **Intuisi:** arah dipertahankan, panjang langkah dibatasi.
- **Asumsi:** $\tau > 0$ adalah *hyperparameter*.

### 5.6 Persamaan LSTM

Dengan $z_t = [h_{t-1}; x_t]$ (penggabungan dua vektor):

$$\begin{aligned}
f_t &= \sigma(W_f z_t + b_f) \\
i_t &= \sigma(W_i z_t + b_i) \\
\tilde{c}_t &= \tanh(W_c z_t + b_c) \\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t \\
o_t &= \sigma(W_o z_t + b_o) \\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}$$

- **Dibaca (baris keempat):** "c-t sama dengan f-t kali elemen c-t-minus-satu, ditambah i-t kali elemen c-tilde-t."
- **Intuisi:** memori = bagian lama yang dipertahankan + bagian baru yang diterima.
- **Asumsi:** varian dengan forget gate, tanpa *peephole connection*.
- **Peran:** pembaruan aditif menyediakan jalur gradien yang lebih stabil.

### 5.7 Aliran gradien pada cell state

Sepanjang **jalur langsung** cell state:

$$\left.\frac{\partial c_T}{\partial c_k}\right|_{\text{langsung}} = \prod_{t=k+1}^{T} \operatorname{diag}(f_t)$$

- **Dibaca:** "bagian langsung dari turunan c-T terhadap c-k adalah hasil kali diagonal forget gate."
- **Intuisi:** bila $f_t \approx 1$, sinyal hampir utuh; bila $f_t \approx 0$, sinyal sengaja diputus.
- **Syarat:** ini **bukan** turunan total. Turunan total juga memuat jalur tidak langsung melalui $h_{t-1}$ yang memengaruhi gate dan kandidat.

### 5.8 Jumlah parameter

$$N_{\text{RNN}} = d_h(d_h + d_x + 1), \qquad N_{\text{LSTM}} = 4\, d_h(d_h + d_x + 1)$$

- **Dibaca:** "parameter LSTM empat kali parameter lapisan rekuren RNN."
- **Intuisi:** ada empat transformasi: tiga gate dan satu kandidat.
- **Syarat:** tanpa lapisan keluaran, peephole, atau projection. Implementasi pustaka tertentu dapat memakai jumlah bias berbeda.

### 5.9 Attention sebagai jembatan

$$e_{ij} = v_a^{\top} \tanh(W_a s_{i-1} + U_a h_j), \quad \alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{m=1}^{T} \exp(e_{im})}, \quad c_i = \sum_{j=1}^{T} \alpha_{ij} h_j$$

| Simbol | Arti |
|---|---|
| $i, j, m$ | Indeks posisi keluaran dan posisi masukan |
| $s_{i-1}$ | State decoder sebelumnya |
| $h_j$ | Hidden state encoder posisi $j$ |
| $v_a, W_a, U_a$ | Parameter model *alignment* |
| $e_{ij}, \alpha_{ij}$ | Skor dan bobot attention |
| $c_i$ | Context vector untuk keluaran ke-$i$ (bukan cell state) |

- **Dibaca:** "c-i adalah jumlah berbobot semua hidden state encoder."
- **Intuisi:** decoder "menengok kembali" bagian sumber yang relevan.
- **Asumsi:** bobot non-negatif dan berjumlah 1.[^bahdanau2015]

Pada Transformer, bentuknya menjadi:[^vaswani2017]

$$\operatorname{Attention}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V$$

$Q$, $K$, $V$ adalah matriks *query*, *key*, *value*; $d_k$ adalah dimensi key. Dibaca: "softmax dari Q kali K-transpose dibagi akar d-k, lalu dikalikan V." Pembagian dengan $\sqrt{d_k}$ menjaga skala skor agar softmax tidak terlalu jenuh.

---

## 6. Diagram dan Penjelasan Visual

### 6.1 RNN yang dibentangkan

```mermaid
flowchart LR
    h0["h0"] --> h1["h1"]
    x1["x1"] --> h1
    h1 --> h2["h2"]
    x2["x2"] --> h2
    h2 --> h3["h3"]
    x3["x3"] --> h3
    h3 --> y["y3"]
```

Setiap kotak $h_t$ memakai bobot yang sama. Panah horizontal menunjukkan ketergantungan berantai: $h_3$ baru dapat dihitung setelah $h_2$.

### 6.2 Aliran gradien mundur

```mermaid
flowchart RL
    L["Loss pada t = 50"] -->|"sinyal 1,0"| A["h50"]
    A -->|"dikali 0,9 per langkah"| B["h40: sekitar 0,35"]
    B --> C["h20: sekitar 0,04"]
    C --> D["h1: sekitar 0,006"]
```

Diagram ini memakai faktor ilustratif 0,9. Sinyal yang sampai ke token awal sangat kecil, sehingga bobot sulit belajar dari token tersebut.

### 6.3 Sel LSTM

```mermaid
flowchart LR
    IN["h sebelumnya dan x sekarang"] --> F["Forget gate"]
    IN --> I["Input gate"]
    IN --> G["Candidate"]
    IN --> O["Output gate"]
    CP["c sebelumnya"] --> M1(("kali"))
    F --> M1
    I --> M2(("kali"))
    G --> M2
    M1 --> ADD(("tambah"))
    M2 --> ADD
    ADD --> CT["c sekarang"]
    CT --> T["tanh"]
    T --> M3(("kali"))
    O --> M3
    M3 --> HT["h sekarang"]
```

Jalur `c sebelumnya → kali → tambah → c sekarang` adalah "jalan tol" memori. Tiga gate mengatur apa yang dipertahankan, ditulis, dan dibaca.

### 6.4 Bottleneck versus attention

```mermaid
flowchart TB
    subgraph S1["Seq2seq klasik"]
        direction LR
        E1["h1"] --> E2["h2"] --> E3["h3"]
        E3 -->|"satu vektor"| D1["Decoder"]
    end
    subgraph S2["Seq2seq dengan attention"]
        direction LR
        K1["h1"] --> C["Jumlah berbobot"]
        K2["h2"] --> C
        K3["h3"] --> C
        C --> D2["Decoder"]
    end
```

Pada bagian atas, semua informasi harus lewat $h_3$. Pada bagian bawah, decoder mengakses setiap hidden state secara langsung. Panah rekurensi encoder di bagian bawah disederhanakan, tetapi encoder tersebut tetap RNN.

### 6.5 Peta sebab-akibat

```mermaid
flowchart TD
    R["Rekurensi"] --> G["Perkalian Jacobian berantai"]
    R --> S["Komputasi sekuensial"]
    R --> B["State berukuran tetap"]
    G --> VG["Vanishing atau exploding gradient"]
    VG --> LSTM["LSTM, GRU, clipping"]
    B --> ATT["Attention"]
    S --> TR["Transformer: self-attention tanpa rekurensi"]
    ATT --> TR
    LSTM -.->|"mengurangi, tidak menghapus"| VG
```

---

## 7. Contoh Numerik dan Ilustrasi

Semua angka bobot berikut adalah **ilustratif**, bukan hasil training.

### 7.1 Forward pass RNN: informasi memudar

Misalkan skalar, $W_{hh}=0{,}5$, $W_{xh}=1$, $b=0$, $h_0=0$, dan masukan $(1, 0, 0)$.

| $t$ | Perhitungan | $h_t$ |
|---|---|---|
| 1 | $\tanh(0{,}5 \cdot 0 + 1) = \tanh(1)$ | $0{,}7616$ |
| 2 | $\tanh(0{,}5 \cdot 0{,}7616) = \tanh(0{,}3808)$ | $0{,}3634$ |
| 3 | $\tanh(0{,}5 \cdot 0{,}3634) = \tanh(0{,}1817)$ | $0{,}1797$ |

Jejak masukan pertama memudar. Gradiennya:

1. $\partial h_2/\partial h_1 = 0{,}5\,(1 - 0{,}3634^2) = 0{,}4340$
2. $\partial h_3/\partial h_2 = 0{,}5\,(1 - 0{,}1797^2) = 0{,}4838$
3. $\partial h_3/\partial h_1 = 0{,}4340 \times 0{,}4838 = 0{,}2100$
4. $\partial h_1/\partial x_1 = 1 - 0{,}7616^2 = 0{,}4200$
5. $\partial h_3/\partial x_1 = 0{,}2100 \times 0{,}4200 = 0{,}0882$

**Interpretasi:** hanya dalam dua langkah, sensitivitas terhadap masukan pertama sudah kecil.

### 7.2 Vanishing dan exploding

Jika faktor per langkah konstan sebesar $r$, sinyal setelah $n$ langkah adalah $r^n$.

| $n$ | $r = 0{,}9$ | $r = 1{,}1$ |
|---|---|---|
| 10 | $0{,}349$ | $2{,}59$ |
| 20 | $0{,}122$ | $6{,}73$ |
| 50 | $0{,}00515$ | $117{,}4$ |
| 100 | $2{,}66 \times 10^{-5}$ | $13.781$ |

Dengan turunan tanh: bila $w = 0{,}9$ dan $h_t = 0{,}5$, maka $r = 0{,}9 \times (1 - 0{,}25) = 0{,}675$, dan $0{,}675^{20} \approx 3{,}9 \times 10^{-4}$. Saturasi aktivasi mempercepat peluruhan.

### 7.3 Gradient clipping

Diketahui $g = (3, 4, 12)$ dan $\tau = 5$.

1. $\lVert g \rVert = \sqrt{9 + 16 + 144} = 13$
2. $13 > 5$, sehingga faktor skala $= 5/13 = 0{,}3846$
3. $g_{\text{baru}} \approx (1{,}154;\ 1{,}538;\ 4{,}615)$

Norm baru tepat 5 (selisih kecil hanya akibat pembulatan), dan arahnya sama.

### 7.4 Satu langkah LSTM

Diketahui (skalar) $h_{t-1}=0{,}5$, $x_t=1$, $c_{t-1}=2$.

| Komponen | $w_h$ | $w_x$ | $b$ | $z = 0{,}5\,w_h + w_x + b$ | Hasil |
|---|---|---|---|---|---|
| $f_t$ | 0,5 | 1,0 | 1,0 | 2,25 | $\sigma(z) = 0{,}9047$ |
| $i_t$ | 0,2 | 0,6 | -0,5 | 0,20 | $\sigma(z) = 0{,}5498$ |
| $\tilde{c}_t$ | 0,4 | 0,8 | 0 | 1,00 | $\tanh(z) = 0{,}7616$ |
| $o_t$ | 0,3 | 0,5 | 0 | 0,65 | $\sigma(z) = 0{,}6570$ |

1. Memori lama yang dipertahankan: $0{,}9047 \times 2 = 1{,}8093$
2. Informasi baru: $0{,}5498 \times 0{,}7616 = 0{,}4188$
3. $c_t = 1{,}8093 + 0{,}4188 = 2{,}2281$
4. $h_t = 0{,}6570 \times \tanh(2{,}2281) = 0{,}6570 \times 0{,}9771 = 0{,}6419$

**Interpretasi:** sekitar 90% memori lama dipertahankan, dan sebagian informasi baru ditambahkan.

### 7.5 LSTM tetap dapat meluruh

| $f$ konstan | $f^{100}$ | Arti |
|---|---|---|
| 0,99 | $0{,}366$ | Sinyal masih berarti |
| 0,9 | $2{,}66 \times 10^{-5}$ | Hampir hilang |
| 0,5 | $7{,}9 \times 10^{-31}$ | Hilang secara praktis |

Untuk $f = 0{,}99$, sinyal tinggal separuh setelah $\ln 0{,}5 / \ln 0{,}99 \approx 69$ langkah.

### 7.6 Parameter dan biaya

**Parameter** dengan $d_x=300$, $d_h=512$:

- RNN: $512 \times (512 + 300 + 1) = 416.256$
- LSTM: $4 \times 416.256 = 1.665.024$

**Orde biaya** per lapisan[^vaswani2017] dengan $d=512$ (konstanta dan proyeksi diabaikan):

| $n$ | Recurrent $n d^2$ | Self-attention $n^2 d$ | Operasi sekuensial |
|---|---|---|---|
| 100 | $2{,}6 \times 10^7$ | $5{,}1 \times 10^6$ | 100 vs 1 |
| 2.000 | $5{,}2 \times 10^8$ | $2{,}0 \times 10^9$ | 2.000 vs 1 |

Transformer tidak selalu lebih murah. Untuk $n > d$, orde komputasi attention lebih besar; keunggulannya adalah paralelisme dan jalur pendek.

### 7.7 Attention

Skor $e = (2, 1, 0)$ untuk tiga posisi:

1. $\exp(e) = (7{,}389;\ 2{,}718;\ 1)$, jumlahnya $11{,}107$
2. $\alpha \approx (0{,}665;\ 0{,}245;\ 0{,}090)$
3. Dengan $h_1=10$, $h_2=4$, $h_3=-2$: $c = 6{,}652 + 0{,}979 - 0{,}180 = 7{,}451$

Posisi pertama paling berpengaruh, berapa pun jaraknya dari keluaran.

### 7.8 Analogi

- **RNN:** membaca novel sambil hanya boleh menyimpan satu kartu catatan yang terus ditimpa.
- **LSTM:** kartu yang sama, tetapi Anda punya aturan cerdas kapan menghapus, menulis, dan membaca.
- **Attention:** seluruh halaman tetap terbuka, dan Anda menandai bagian yang relevan.

---

## 8. Ringkasan

1. RNN memproses sekuens dengan hidden state dan parameter bersama.
2. BPTT mengalikan banyak Jacobian, sehingga gradien jarak jauh dapat menghilang atau meledak.
3. Clipping menangani ledakan, bukan penghilangan.
4. LSTM memakai gate dan pembaruan aditif untuk memperpanjang jangkauan memori.
5. LSTM tetap terbatas: peluruhan, kapasitas tetap, dan komputasi sekuensial.
6. Seq2seq klasik memiliki bottleneck; attention memberi akses langsung ke semua posisi.
7. Transformer menghapus rekurensi, dengan imbalan biaya kuadratik dan kebutuhan informasi posisi.

**Benang merah:** hampir semua keterbatasan berasal dari satu keputusan desain, yaitu informasi harus mengalir **berurutan melalui state berukuran tetap**.

---

## 9. Cheatsheet

| Topik | Inti |
|---|---|
| RNN | $h_t = \tanh(W_{hh}h_{t-1} + W_{xh}x_t + b_h)$ |
| Jacobian | $\operatorname{diag}(1-h_t^2)\,W_{hh}$ |
| Batas gradien | $(\gamma\,\sigma_{\max})^{T-k}$ |
| Clipping | $g \leftarrow g\,\tau/\lVert g\rVert$ bila $\lVert g\rVert > \tau$ |
| Memori LSTM | $c_t = f_t\odot c_{t-1} + i_t\odot\tilde{c}_t$ |
| Keluaran LSTM | $h_t = o_t \odot \tanh(c_t)$ |
| Gate | $\sigma(W[h_{t-1};x_t]+b)$ |
| Attention | $c_i = \sum_j \alpha_{ij}h_j$ |
| Self-attention | $\operatorname{softmax}(QK^\top/\sqrt{d_k})V$ |

| Simbol / parameter | Fungsi |
|---|---|
| $x_t, h_t, c_t$ | Masukan, hidden state, cell state |
| $f_t, i_t, o_t$ | Mengatur lupa, tulis, baca |
| $\eta$ | Learning rate |
| $\tau$ | Ambang clipping |
| $K$ | Panjang truncated BPTT |
| $d_h$ | Ukuran hidden state (kapasitas) |
| $\sigma_{\max}, \gamma$ | Regangan maksimum bobot, batas turunan aktivasi |

**Proses BPTT:** forward semua langkah → hitung loss → rambatkan gradien mundur → jumlahkan gradien parameter bersama → clip → update.

**Prinsip cepat:**

- Vanishing = sulit belajar dependensi jauh.
- Exploding = training tidak stabil.
- LSTM = mitigasi, bukan penghapusan.
- Bottleneck ≠ vanishing gradient.
- Transformer = paralel dan jalur pendek, tetapi kuadratik.

---

## 10. Asesmen

**Soal 1 (numerik).** Sebuah RNN skalar memiliki $W_{hh}=1{,}2$, dan di setiap langkah $1-h_t^2 = 0{,}7$. Hitung faktor gradien setelah 30 langkah. Mengapa bobot di atas 1 tidak menjamin *exploding gradient*?

**Soal 2 (analitis).** Seorang peneliti memasang gradient clipping, lalu heran model tetap gagal menghubungkan subjek di awal paragraf dengan predikat di akhir. Jelaskan penyebabnya.

**Soal 3 (numerik).** Untuk LSTM skalar: $c_{t-1}=1{,}5$, $f_t=0{,}98$, $i_t=0{,}1$, $\tilde{c}_t=-0{,}5$. Hitung $c_t$. Lalu bandingkan sinyal jalur langsung setelah 50 langkah untuk $f=0{,}98$ dan $f=0{,}6$.

**Soal 4 (konseptual).** Mengapa menambah GPU tidak menghilangkan ketergantungan antar-langkah pada LSTM? Jenis paralelisme apa yang tetap bisa dilakukan?

**Soal 5 (analitis).** Attention ditambahkan pada seq2seq berbasis LSTM. Masalah mana yang teratasi atau berkurang, mana yang tersisa, dan apa yang diubah Transformer?

---

## 11. Jawaban dan Pembahasan

### Jawaban 1

1. Faktor per langkah: $r = 1{,}2 \times 0{,}7 = 0{,}84$
2. Setelah 30 langkah: $0{,}84^{30} \approx 0{,}0054$

Gradien justru menghilang. Yang menentukan adalah hasil kali bobot **dan** turunan aktivasi. $\sigma_{\max}>1$ hanya syarat perlu untuk ledakan.

### Jawaban 2

Clipping hanya memperkecil gradien yang terlalu besar. Kegagalan menghubungkan token berjauhan lebih mungkin disebabkan *vanishing gradient*, keterbatasan kapasitas state, atau truncated BPTT yang lebih pendek daripada jarak dependensi. Solusi yang dapat dicoba: LSTM/GRU, memperpanjang $K$, attention, atau Transformer. Diagnosis pasti memerlukan pengukuran, misalnya norm gradien terhadap jarak.

### Jawaban 3

1. $c_t = 0{,}98(1{,}5) + 0{,}1(-0{,}5) = 1{,}47 - 0{,}05 = 1{,}42$
2. $0{,}98^{50} \approx 0{,}364$
3. $0{,}6^{50} \approx 8{,}1 \times 10^{-12}$

Forget gate yang dekat 1 mempertahankan sinyal. Keduanya tetap meluruh, dan angka ini hanya menggambarkan jalur langsung.

### Jawaban 4

$h_t$ memerlukan $h_{t-1}$, sehingga ada **ketergantungan data** yang memaksa urutan. Perangkat keras tambahan tetap dapat memparalelkan perkalian matriks di dalam satu langkah, banyak sekuens dalam satu batch, atau pembagian model dan data ke beberapa perangkat. Pada inferensi, urutan tetap harus dipatuhi.

### Jawaban 5

- **Berkurang:** bottleneck context vector, karena decoder mengakses semua hidden state encoder; jalur gradien ke token sumber juga menjadi lebih pendek.
- **Tersisa:** rekurensi di encoder dan decoder, sehingga tetap sekuensial dan representasi $h_j$ masih dibentuk secara berantai.
- **Perubahan Transformer:** rekurensi diganti self-attention, ditambah positional encoding, residual connection, dan layer normalization. Imbalannya biaya kuadratik terhadap panjang sekuens, dan generasi autoregressive tetap bertahap.

---

## Referensi

Daftar lengkap beserta tautan tercatat di `sources` pada frontmatter dan pada catatan kaki berikut.

[^bengio1994]: Bengio, Y., Simard, P., & Frasconi, P. (1994). *Learning long-term dependencies with gradient descent is difficult*. IEEE Transactions on Neural Networks, 5(2), 157–166. <https://doi.org/10.1109/72.279181>
[^hochreiter1997]: Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation, 9(8), 1735–1780. <https://doi.org/10.1162/neco.1997.9.8.1735>
[^gers2000]: Gers, F. A., Schmidhuber, J., & Cummins, F. (2000). *Learning to Forget: Continual Prediction with LSTM*. Neural Computation, 12(10), 2451–2471. <https://doi.org/10.1162/089976600300015015>
[^pascanu2013]: Pascanu, R., Mikolov, T., & Bengio, Y. (2013). *On the difficulty of training Recurrent Neural Networks*. ICML. <https://arxiv.org/abs/1211.5063>
[^cho2014]: Cho, K. et al. (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*. EMNLP. <https://arxiv.org/abs/1406.1078>
[^cho2014b]: Cho, K. et al. (2014). *On the Properties of Neural Machine Translation: Encoder–Decoder Approaches*. SSST-8. <https://arxiv.org/abs/1409.1259>
[^sutskever2014]: Sutskever, I., Vinyals, O., & Le, Q. V. (2014). *Sequence to Sequence Learning with Neural Networks*. NeurIPS. <https://arxiv.org/abs/1409.3215>
[^bahdanau2015]: Bahdanau, D., Cho, K., & Bengio, Y. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR. <https://arxiv.org/abs/1409.0473>
[^jozefowicz2015]: Jozefowicz, R., Zaremba, W., & Sutskever, I. (2015). *An Empirical Exploration of Recurrent Network Architectures*. ICML. <https://proceedings.mlr.press/v37/jozefowicz15.html>
[^khandelwal2018]: Khandelwal, U., He, H., Qi, P., & Jurafsky, D. (2018). *Sharp Nearby, Fuzzy Far Away: How Neural Language Models Use Context*. ACL. <https://arxiv.org/abs/1805.04623>
[^vaswani2017]: Vaswani, A. et al. (2017). *Attention Is All You Need*. NeurIPS. <https://arxiv.org/abs/1706.03762>
[^goodfellow2016]: Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Bab 10. MIT Press. <https://www.deeplearningbook.org/contents/rnn.html>
[^okf-spec]: *Open Knowledge Format Specification*, versi 0.3. <https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md>
