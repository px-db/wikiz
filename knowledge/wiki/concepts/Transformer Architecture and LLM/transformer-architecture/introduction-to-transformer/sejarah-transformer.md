---
id: okf:concept:transformer-llm:transformer-architecture:introduction-to-transformer:sejarah-transformer
title: "Sejarah Transformer"
description: Materi akademik tentang evolusi pemodelan sequence dari RNN hingga Transformer dan perkembangan sesudahnya.
type: Learning Material
status: draft
tags: [artificial-intelligence, deep-learning, nlp, transformer, sejarah]
status: draft
generated: { by: anthropic/claude-sonnet-5-6, at: "2026-12-27T02:56:33Z" }
sources:
  - { id: elman1990, resource: "https://doi.org/10.1207/s15516709cog1402_1", title: "Finding Structure in Time" }
  - { id: bengio1994, resource: "https://doi.org/10.1109/72.279181", title: "Learning Long-Term Dependencies with Gradient Descent is Difficult" }
  - { id: hochreiter1997, resource: "https://doi.org/10.1162/neco.1997.9.8.1735", title: "Long Short-Term Memory" }
  - { id: gers2000, resource: "https://doi.org/10.1162/089976600300015015", title: "Learning to Forget: Continual Prediction with LSTM" }
  - { id: pascanu2013, resource: "https://arxiv.org/abs/1211.5063", title: "On the Difficulty of Training Recurrent Neural Networks" }
  - { id: bengio2003, resource: "https://www.jmlr.org/papers/v3/bengio03a.html", title: "A Neural Probabilistic Language Model" }
  - { id: mikolov2013, resource: "https://arxiv.org/abs/1301.3781", title: "Efficient Estimation of Word Representations in Vector Space" }
  - { id: cho2014, resource: "https://arxiv.org/abs/1406.1078", title: "Learning Phrase Representations using RNN Encoder-Decoder" }
  - { id: sutskever2014, resource: "https://arxiv.org/abs/1409.3215", title: "Sequence to Sequence Learning with Neural Networks" }
  - { id: bahdanau2015, resource: "https://arxiv.org/abs/1409.0473", title: "Neural Machine Translation by Jointly Learning to Align and Translate" }
  - { id: luong2015, resource: "https://arxiv.org/abs/1508.04025", title: "Effective Approaches to Attention-based Neural Machine Translation" }
  - { id: wu2016, resource: "https://arxiv.org/abs/1609.08144", title: "Google's Neural Machine Translation System" }
  - { id: gehring2017, resource: "https://arxiv.org/abs/1705.03122", title: "Convolutional Sequence to Sequence Learning" }
  - { id: cheng2016, resource: "https://arxiv.org/abs/1601.06733", title: "Long Short-Term Memory-Networks for Machine Reading" }
  - { id: parikh2016, resource: "https://arxiv.org/abs/1606.01933", title: "A Decomposable Attention Model for Natural Language Inference" }
  - { id: lin2017, resource: "https://arxiv.org/abs/1703.03130", title: "A Structured Self-attentive Sentence Embedding" }
  - { id: he2016, resource: "https://arxiv.org/abs/1512.03385", title: "Deep Residual Learning for Image Recognition" }
  - { id: ba2016, resource: "https://arxiv.org/abs/1607.06450", title: "Layer Normalization" }
  - { id: vaswani2017, resource: "https://arxiv.org/abs/1706.03762", title: "Attention Is All You Need" }
  - { id: radford2018, resource: "https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf", title: "Improving Language Understanding by Generative Pre-Training" }
  - { id: devlin2019, resource: "https://arxiv.org/abs/1810.04805", title: "BERT: Pre-training of Deep Bidirectional Transformers" }
  - { id: radford2019, resource: "https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf", title: "Language Models are Unsupervised Multitask Learners" }
  - { id: raffel2020, resource: "https://arxiv.org/abs/1910.10683", title: "Exploring the Limits of Transfer Learning with T5" }
  - { id: brown2020, resource: "https://arxiv.org/abs/2005.14165", title: "Language Models are Few-Shot Learners" }
  - { id: kaplan2020, resource: "https://arxiv.org/abs/2001.08361", title: "Scaling Laws for Neural Language Models" }
  - { id: hoffmann2022, resource: "https://arxiv.org/abs/2203.15556", title: "Training Compute-Optimal Large Language Models" }
  - { id: dosovitskiy2021, resource: "https://arxiv.org/abs/2010.11929", title: "An Image is Worth 16x16 Words" }
  - { id: jumper2021, resource: "https://www.nature.com/articles/s41586-021-03819-2", title: "Highly Accurate Protein Structure Prediction with AlphaFold" }
  - { id: ouyang2022, resource: "https://arxiv.org/abs/2203.02155", title: "Training Language Models to Follow Instructions with Human Feedback" }
  - { id: openai2022, resource: "https://openai.com/index/chatgpt/", title: "Introducing ChatGPT" }
  - { id: xiong2020, resource: "https://arxiv.org/abs/2002.04745", title: "On Layer Normalization in the Transformer Architecture" }
  - { id: su2021, resource: "https://arxiv.org/abs/2104.09864", title: "RoFormer: Enhanced Transformer with Rotary Position Embedding" }
  - { id: dao2022, resource: "https://arxiv.org/abs/2205.14135", title: "FlashAttention" }
  - { id: fedus2022, resource: "https://arxiv.org/abs/2101.03961", title: "Switch Transformers" }
  - { id: gu2023, resource: "https://arxiv.org/abs/2312.00752", title: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces" }
  - { id: nvidia2025, resource: "https://arxiv.org/abs/2512.20856", title: "NVIDIA Nemotron 3: Efficient and Open Intelligence" }
  - { id: okfspec, resource: "https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md", title: "Open Knowledge Format Specification v0.3" }
  at: "2026-12-20T00:00:00+07:00"
---


# Sejarah Transformer

**Bab:** Introduction to Transformer

> [!abstract] Tujuan Pembelajaran
> Setelah mempelajari materi ini, pembaca diharapkan mampu:
> 1. Menjelaskan masalah pemodelan data berurutan (*sequence modeling*).
> 2. Menelusuri evolusi dari RNN, LSTM, Seq2Seq, dan attention hingga Transformer.
> 3. Menjelaskan secara matematis mengapa self-attention menjadi titik balik.
> 4. Memetakan perkembangan penting setelah 2017 beserta keterbatasannya.

**Navigasi:** [[#1. Pengetahuan Prasyarat dan Fundamental|Prasyarat]] · [[#4. Penjelasan Teknis Terperinci|Sejarah Teknis]] · [[#5. Formulasi Matematis|Matematika]] · [[#9. Quick Reference Card (Cheatsheet)|Cheatsheet]] · [[#10. Asesmen Pengetahuan|Asesmen]]

---

## 1. Pengetahuan Prasyarat dan Fundamental

### 1.1 Data berurutan (*sequential data*)

*Sequential data* adalah data yang maknanya bergantung pada urutan. Contohnya teks, audio, time-series, dan rangkaian protein. Kalimat "anjing menggigit orang" dan "orang menggigit anjing" memakai kata yang sama, tetapi maknanya berbeda.

### 1.2 Terminologi dasar

| Istilah | Penjelasan | Kaitan dengan topik |
|---|---|---|
| *Token* | Satuan masukan, misalnya kata atau potongan kata (*subword*) | Unit yang diproses model |
| *Embedding* | Representasi token sebagai vektor bilangan real | Masukan numerik bagi jaringan |
| *Language model* | Model probabilitas atas urutan token | Aplikasi utama Transformer modern |
| *Encoder* | Komponen yang mengubah masukan menjadi representasi | Separuh arsitektur asli |
| *Decoder* | Komponen yang menghasilkan keluaran token demi token | Separuh lainnya |
| *Hidden state* | Vektor memori internal pada RNN | Sumber keterbatasan yang diatasi Transformer |
| *Gradient descent* | Metode optimisasi yang memperbarui parameter berlawanan arah gradien | Cara semua model ini dilatih |
| *Backpropagation Through Time* (BPTT) | Backpropagation pada RNN yang "dibentangkan" sepanjang waktu | Tempat munculnya *vanishing gradient* |

### 1.3 Konsep matematika yang diperlukan

**Dot product** mengukur kesesuaian dua vektor:

$$a \cdot b = \sum_{i=1}^{d} a_i b_i$$

Dibaca: "a dot b sama dengan jumlah a indeks i dikali b indeks i, untuk i dari 1 sampai d." Simbol $a, b$ adalah vektor, $d$ dimensinya, dan $i$ indeks komponen. Nilai yang besar dan positif berarti arah kedua vektor cenderung searah (besarnya juga dipengaruhi panjang vektor). Rumus ini berlaku untuk dua vektor berdimensi sama, dan menjadi dasar skor attention.

**Softmax** mengubah skor menjadi distribusi bobot:

$$\operatorname{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{n} e^{z_j}}$$

Dibaca: "softmax z ke-i sama dengan eksponensial z-i dibagi jumlah eksponensial seluruh z-j." Simbol $z$ adalah vektor skor, $n$ banyaknya skor, $i$ elemen yang dihitung, dan $j$ indeks penjumlahan. Seluruh keluaran bernilai positif dan berjumlah 1, sehingga dapat dipakai sebagai bobot rata-rata. Syaratnya, semua skor berupa bilangan real berhingga.

Pembaca juga perlu memahami perkalian matriks, turunan berantai (*chain rule*), serta konsep dasar neural network (bobot, fungsi aktivasi, *loss*).

---

## 2. Rumusan Masalah dan Motivasi

### 2.1 Masalah inti

Bagaimana membangun model yang memahami **hubungan antar-elemen dalam sebuah urutan**, termasuk yang berjauhan, dan dapat dilatih secara efisien?

Contoh: *"Buku yang dipinjam mahasiswa itu dari perpustakaan minggu lalu ternyata **rusak**."* Kata "rusak" menerangkan "Buku", bukan "perpustakaan" atau "minggu", walaupun keduanya lebih dekat.

### 2.2 Mengapa masalah ini sulit

- Panjang urutan bervariasi.
- Ketergantungan dapat terjadi antar-posisi yang jauh (*long-range dependency*).
- Makna kata bergantung pada konteks. "Bisa" dapat berarti *mampu* atau *racun*.

### 2.3 Keterbatasan pendekatan sebelumnya

| Pendekatan | Ide | Keterbatasan utama |
|---|---|---|
| *n-gram* | Probabilitas token berdasarkan $n-1$ token sebelumnya | Jendela konteks pendek dan data *sparse* |
| Feed-forward neural language model[^bengio2003] | Embedding yang dipelajari dengan jendela tetap | Konteks tetap terbatas |
| RNN[^elman1990] | *Hidden state* diteruskan antar-langkah | Sekuensial dan rawan *vanishing/exploding gradient*[^bengio1994] |
| LSTM[^hochreiter1997] / GRU[^cho2014] | *Gating* untuk mengatur memori | Lebih baik, tetapi tetap sekuensial |
| CNN untuk sequence[^gehring2017] | Konvolusi paralel | Perlu banyak lapisan untuk menjangkau posisi jauh |

### 2.4 Mengapa Transformer diperlukan

Transformer menghapus rekurensi dan konvolusi, lalu mengandalkan attention untuk menghubungkan posisi-posisi dalam urutan.[^vaswani2017] Dampaknya:

1. Setiap posisi dapat berinteraksi langsung dengan posisi lain dalam satu lapisan.
2. Komputasi saat pelatihan dapat diparalelkan pada GPU/TPU.
3. Arsitekturnya terbukti dapat diperbesar (*scaling*) hingga miliaran parameter.

**Aplikasi nyata:** penerjemahan mesin, asisten percakapan, pencarian informasi, pembuatan kode, *speech recognition*, computer vision, dan prediksi struktur protein.

---

## 3. Definisi dan Konsep Inti

> [!note] Definisi: Transformer
> **Transformer** adalah arsitektur neural network yang memproses himpunan representasi token berposisi terutama melalui **self-attention** dan **position-wise feed-forward network**, dilengkapi *residual connection* dan *normalization*. Diperkenalkan oleh Vaswani dkk. pada 2017.[^vaswani2017]

| Konsep | Definisi |
|---|---|
| *Attention* | Mekanisme yang menghitung rata-rata berbobot atas sekumpulan *value* berdasarkan kesesuaian *query* dengan *key* |
| *Self-attention* | Attention dengan query, key, dan value berasal dari urutan yang sama |
| *Cross-attention* | Query berasal dari decoder, sedangkan key dan value dari encoder |
| *Masked (causal) self-attention* | Posisi hanya boleh memperhatikan dirinya dan posisi sebelumnya |
| *Multi-head attention* | Beberapa attention paralel dengan proyeksi berbeda |
| *Positional encoding* | Informasi urutan yang ditambahkan ke representasi token |
| *Pre-training* | Pelatihan awal pada data besar sebelum adaptasi ke tugas tertentu |

### 3.1 Miskonsepsi yang umum

> [!warning] Bedakan konsep berikut
> - **Attention ≠ Transformer.** Attention sudah dipakai pada model berbasis RNN sebelum 2017.[^bahdanau2015]
> - **Self-attention tidak pertama kali muncul di Transformer.** Ada karya sebelumnya, misalnya *intra-attention* pada LSTMN, decomposable attention, dan self-attentive sentence embedding.[^cheng2016][^parikh2016][^lin2017]
> - **Transformer ≠ LLM.** Transformer adalah arsitektur. LLM adalah model bahasa berskala besar, yang *umumnya* memakai arsitektur ini.
> - **BERT dan GPT bukan arsitektur yang identik.** BERT bersifat *encoder-only*, sedangkan GPT bersifat *decoder-only*.
> - **"Attention Is All You Need" tidak berarti hanya ada attention.** Model tetap memakai feed-forward network, residual connection, normalization, dan embedding.
> - **Paralel saat pelatihan ≠ paralel saat generasi.** Generasi teks *autoregressive* tetap menghasilkan token satu per satu.

---

## 4. Penjelasan Teknis Terperinci

### 4.1 Peta waktu

```mermaid
flowchart TD
    A["1990: Simple RNN (Elman)"] --> B["1994: Analisis vanishing gradient"]
    B --> C["1997: LSTM"]
    C --> D["2003 dan 2013: Neural language model, word2vec"]
    D --> E["2014: Encoder-Decoder / Seq2Seq"]
    E --> F["2014-2015: Additive dan multiplicative attention"]
    F --> G["2016-2017: GNMT, self-attention awal, ConvS2S"]
    G --> H["2017: Transformer"]
    H --> I["2018: GPT-1 dan BERT"]
    I --> J["2019-2020: GPT-2, T5, GPT-3, ViT"]
    J --> K["2021-2022: AlphaFold 2, InstructGPT, ChatGPT"]
    K --> L["2023 dan seterusnya: efisiensi, MoE, hybrid"]
```

**Cara membaca:** panah menunjukkan urutan waktu dan arus gagasan, bukan hubungan bahwa setiap karya diturunkan secara langsung dari karya sebelumnya.

### 4.2 Era rekuren (1990-2013)

**Simple RNN.** Elman memperkenalkan jaringan dengan *context units* yang menyimpan aktivasi sebelumnya.[^elman1990] Parameter yang sama dipakai di setiap langkah waktu, sehingga panjang masukan dapat bervariasi. Persamaannya ada pada [[#E1. Rekurensi RNN|E1]].

**Vanishing gradient.** Sinyal galat harus merambat mundur melalui banyak langkah. Karena melibatkan perkalian berulang, sinyal dapat menyusut mendekati nol atau membesar tak terkendali.[^bengio1994][^pascanu2013]

**LSTM.** Hochreiter dan Schmidhuber memperkenalkan *cell state* dengan jalur aliran galat yang lebih stabil serta *input gate* dan *output gate*.[^hochreiter1997] *Forget gate*, yang kini menjadi bagian standar, ditambahkan oleh Gers dkk.[^gers2000]

**Representasi kata.** Neural probabilistic language model mempelajari embedding bersama model bahasa.[^bengio2003] word2vec kemudian membuat pembelajaran embedding jauh lebih efisien.[^mikolov2013] Keterbatasannya, satu kata memiliki satu vektor statis, apa pun konteksnya.

### 4.3 Era Encoder-Decoder (2014)

Cho dkk. dan Sutskever dkk. memakai dua RNN: encoder membaca kalimat sumber, decoder menghasilkan kalimat target.[^cho2014][^sutskever2014]

```mermaid
flowchart LR
    x1["x1"] --> e1["Encoder h1"]
    x2["x2"] --> e2["Encoder h2"]
    x3["x3"] --> e3["Encoder h3"]
    e1 --> e2 --> e3
    e3 --> c["Context vector c (ukuran tetap)"]
    c --> d1["Decoder s1"] --> d2["Decoder s2"] --> d3["Decoder s3"]
    d1 --> y1["y1"]
    d2 --> y2["y2"]
    d3 --> y3["y3"]
```

**Penjelasan:** seluruh informasi kalimat sumber harus melewati satu vektor $c$ berukuran tetap. Inilah **information bottleneck**: makin panjang kalimat, makin berat informasi yang harus dipadatkan.

### 4.4 Lahirnya attention (2014-2015)

Bahdanau dkk. mengizinkan decoder melihat **seluruh** *hidden state* encoder dan memilih bagian yang relevan pada setiap langkah.[^bahdanau2015] Luong dkk. mengkaji variasi yang lebih sederhana, termasuk skor berbasis perkalian.[^luong2015]

```mermaid
flowchart TB
    s["Decoder state sebelumnya"] --> score["Skor kesesuaian"]
    H["Semua encoder states h1..hn"] --> score
    score --> sm["Softmax: bobot alpha"]
    sm --> sum["Jumlah berbobot"]
    H --> sum
    sum --> ctx["Context vector dinamis c_t"]
    ctx --> out["Prediksi token ke-t"]
```

**Penjelasan:** context vector tidak lagi tunggal. Setiap token keluaran memperoleh $c_t$ sendiri. Namun, encoder dan decoder masih rekuren.

### 4.5 Jembatan menuju Transformer (2016-2017)

- **GNMT** menunjukkan penerapan NMT berbasis LSTM dalam dan attention pada skala produksi.[^wu2016]
- **ConvS2S** menunjukkan bahwa Seq2Seq dapat dibangun dengan konvolusi yang lebih paralel.[^gehring2017]
- **Self-attention awal** menghubungkan posisi-posisi dalam satu kalimat.[^cheng2016][^parikh2016][^lin2017]
- **Residual connection**[^he2016] dan **layer normalization**[^ba2016] memudahkan pelatihan jaringan dalam.

### 4.6 Transformer (2017)

Paper *Attention Is All You Need* oleh delapan penulis (Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin) mengusulkan arsitektur encoder-decoder tanpa rekurensi dan konvolusi.[^vaswani2017]

```mermaid
flowchart TB
    subgraph ENC["Encoder (N = 6)"]
        E1["Multi-head self-attention"] --> E2["Add dan LayerNorm"]
        E2 --> E3["Feed-forward network"] --> E4["Add dan LayerNorm"]
    end
    subgraph DEC["Decoder (N = 6)"]
        D1["Masked multi-head self-attention"] --> D2["Add dan LayerNorm"]
        D2 --> D3["Cross-attention"] --> D4["Add dan LayerNorm"]
        D4 --> D5["Feed-forward network"] --> D6["Add dan LayerNorm"]
    end
    IN["Input embedding + positional encoding"] --> E1
    OUT["Output embedding (shifted right) + positional encoding"] --> D1
    E4 -->|"key dan value"| D3
    D6 --> LIN["Linear + Softmax"] --> P["Probabilitas token berikutnya"]
```

| Komponen | Cara kerja | Mengapa diperlukan |
|---|---|---|
| Self-attention | Tiap token menimbang token lain | Menangkap konteks dan relasi jauh |
| Multi-head | Beberapa proyeksi paralel | Memungkinkan berbagai jenis relasi |
| Feed-forward | MLP yang sama di setiap posisi | Transformasi nonlinear per token |
| Residual + LayerNorm | Menambahkan masukan lalu menormalisasi | Menstabilkan pelatihan |
| Positional encoding | Menambahkan sinyal posisi | Self-attention sendiri tidak mengenal urutan |
| Causal mask | Menutup posisi masa depan | Mencegah decoder "mencontek" jawaban |
| Cross-attention | Decoder membaca keluaran encoder | Menghubungkan sumber dan target |

**Hasil pada paper asli:** 28,4 BLEU pada WMT 2014 English-German dan 41,8 BLEU pada English-French. Model English-French dilatih selama 3,5 hari pada delapan GPU.[^vaswani2017] Angka ini spesifik terhadap konfigurasi eksperimen tersebut.

Proses inferensi (penerjemahan) berlangsung sebagai berikut:

```mermaid
sequenceDiagram
    participant U as Pengguna
    participant E as Encoder
    participant D as Decoder
    U->>E: Kalimat sumber
    E->>D: Representasi konteks (dihitung sekali)
    loop Hingga token akhir
        D->>D: Masked self-attention pada keluaran sejauh ini
        D->>D: Cross-attention dan feed-forward
        D->>D: Pilih token berikutnya
    end
    D->>U: Kalimat terjemahan
```

### 4.7 Setelah 2017

#### Tiga keluarga arsitektur

```mermaid
flowchart TD
    T["Transformer 2017"] --> EO["Encoder-only: BERT"]
    T --> DO["Decoder-only: GPT"]
    T --> ED["Encoder-decoder: T5"]
    T --> X["Di luar teks: ViT, AlphaFold 2 (Evoformer)"]
    DO --> IA["Instruction tuning dan RLHF: InstructGPT, ChatGPT"]
```

| Tahun | Tonggak | Kontribusi historis |
|---|---|---|
| 2018 | GPT-1[^radford2018] | *Generative pre-training* dilanjutkan *fine-tuning* |
| 2018/2019 | BERT[^devlin2019] | *Bidirectional* encoder dengan *masked language modeling* |
| 2019 | GPT-2[^radford2019] | Hingga 1,5 miliar parameter, kemampuan *zero-shot* |
| 2019/2020 | T5[^raffel2020] | Semua tugas NLP dirumuskan sebagai *text-to-text* |
| 2020 | Scaling laws[^kaplan2020] | Hubungan empiris antara loss, parameter, data, dan compute |
| 2020 | GPT-3[^brown2020] | 175 miliar parameter, *few-shot in-context learning* |
| 2020/2021 | ViT[^dosovitskiy2021] | Gambar diperlakukan sebagai urutan *patch* |
| 2021 | AlphaFold 2[^jumper2021] | Attention untuk prediksi struktur protein |
| 2022 | Chinchilla[^hoffmann2022] | Menekankan keseimbangan ukuran model dan jumlah data |
| 2022 | InstructGPT[^ouyang2022] dan ChatGPT[^openai2022] | Penyelarasan dengan instruksi dan umpan balik manusia, lalu adopsi publik (30 November 2022) |

#### Penyempurnaan arsitektur

- **Pre-LN:** normalization diletakkan sebelum sublayer sehingga pelatihan lebih stabil.[^xiong2020]
- **RoPE:** posisi dikodekan melalui rotasi query dan key.[^su2021]
- **FlashAttention:** attention eksak dengan penggunaan memori yang jauh lebih efisien. Jumlah operasi aritmetikanya tetap kuadratik.[^dao2022]
- **Mixture of Experts (MoE):** hanya sebagian parameter aktif untuk tiap token.[^fedus2022]
- **State space model dan hybrid:** Mamba menawarkan skala linear terhadap panjang urutan.[^gu2023] Sebagian model, misalnya NVIDIA Nemotron 3, memadukan lapisan Mamba dengan sedikit lapisan attention.[^nvidia2025]

> [!info] Catatan kemutakhiran
> Bidang ini berubah cepat. Daftar di atas adalah seleksi tonggak, bukan katalog lengkap. Arsitektur hybrid merupakan arah riset aktif, **bukan** bukti bahwa Transformer telah tergantikan.

### 4.8 Asumsi, kelebihan, dan keterbatasan

**Asumsi:** data dapat direpresentasikan sebagai token, relasi yang berguna dapat dipelajari dari data, dan informasi posisi disediakan secara eksplisit.

**Kelebihan:**
- Paralel saat pelatihan.
- Jalur interaksi antar-posisi yang pendek.
- Fleksibel untuk berbagai modalitas.

**Keterbatasan:**
- Biaya dan memori attention penuh tumbuh kuadratik terhadap panjang urutan.
- Umumnya memerlukan data dan compute besar.
- *Inductive bias* terhadap urutan atau lokalitas lebih lemah dibanding RNN/CNN.
- Model bahasa dapat menghasilkan informasi keliru yang terdengar meyakinkan (*hallucination*).
- Bobot attention tidak otomatis menjadi penjelasan kausal atas keputusan model.

---

## 5. Formulasi Matematis

### E1. Rekurensi RNN

$$h_t = \phi(W_{hh} h_{t-1} + W_{xh} x_t + b)$$

**Cara membaca:** "h-t sama dengan phi dari W-hh kali h-t-minus-satu, ditambah W-xh kali x-t, ditambah b."

| Simbol | Makna |
|---|---|
| $x_t$ | Vektor masukan pada waktu $t$ |
| $h_t, h_{t-1}$ | Hidden state saat ini dan sebelumnya |
| $W_{hh}$ | Bobot dari hidden ke hidden |
| $W_{xh}$ | Bobot dari masukan ke hidden |
| $b$ | Vektor bias |
| $\phi$ | Fungsi aktivasi, misalnya $\tanh$ |

- **Hubungan:** keadaan sekarang merupakan fungsi masukan sekarang dan ringkasan masa lalu.
- **Intuisi:** model membaca sambil memperbarui "catatan" berukuran tetap.
- **Asumsi:** urutan diproses berurutan, dimensi matriks sesuai, dan parameter sama di setiap langkah.
- **Peran:** menjelaskan asal keterbatasan sekuensial, karena $h_t$ tidak dapat dihitung sebelum $h_{t-1}$.

### E2. Batas gradien pada RNN

$$\left\lVert \frac{\partial h_T}{\partial h_k} \right\rVert = \left\lVert \prod_{t=T}^{k+1} \operatorname{diag}\big(\phi'(a_t)\big) W_{hh} \right\rVert \le (\gamma \, \sigma_{\max})^{T-k}$$

**Cara membaca:** "norma turunan h-T terhadap h-k sama dengan norma hasil kali Jacobian dari langkah T mundur sampai k-plus-satu, dan tidak melebihi gamma kali sigma-max, pangkat T dikurangi k."

| Simbol | Makna |
|---|---|
| $T, k$ | Langkah akhir dan langkah awal, $T > k$ |
| $t$ | Indeks langkah di antara keduanya |
| $a_t$ | Pra-aktivasi, yaitu argumen $\phi$ pada E1 |
| $\phi'$ | Turunan fungsi aktivasi |
| $\operatorname{diag}(\cdot)$ | Matriks diagonal dari sebuah vektor |
| $\gamma$ | Batas atas $\lvert \phi' \rvert$ (1 untuk $\tanh$) |
| $\sigma_{\max}$ | *Singular value* terbesar $W_{hh}$ |
| $\lVert \cdot \rVert$ | Norma spektral |

- **Intuisi:** pengaruh masa lalu dikalikan berulang kali.
- **Kondisi:** jika $\gamma\sigma_{\max} < 1$, gradien **pasti** meluruh secara eksponensial. Jika $> 1$, gradien **boleh jadi** meledak, tetapi tidak pasti, karena ini hanya batas atas.[^pascanu2013]
- **Peran:** dasar teoretis motivasi LSTM dan attention.

### E3. Pembaruan cell state LSTM

$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t, \qquad h_t = o_t \odot \tanh(c_t)$$

**Cara membaca:** "c-t sama dengan f-t dikali elemen demi elemen dengan c-t-minus-satu, ditambah i-t dikali c-tilde-t. h-t sama dengan o-t dikali tanh dari c-t."

| Simbol | Makna |
|---|---|
| $c_t, c_{t-1}$ | Cell state (memori) |
| $\tilde{c}_t$ | Kandidat memori baru |
| $f_t, i_t, o_t$ | Forget, input, dan output gate, bernilai $(0,1)$ |
| $h_t$ | Hidden state keluaran |
| $\odot$ | Perkalian elemen demi elemen |

Setiap gate dihitung dengan $g_t = \sigma(W_g x_t + U_g h_{t-1} + b_g)$, dengan $g \in \{f, i, o\}$, $\sigma$ fungsi sigmoid, serta $W_g, U_g, b_g$ parameter gate. Kandidat dihitung dengan $\tilde{c}_t = \tanh(W_c x_t + U_c h_{t-1} + b_c)$.

- **Intuisi:** model memutuskan apa yang dilupakan, ditulis, dan ditampilkan.
- **Kondisi:** ini varian standar dengan forget gate, bukan formulasi asli 1997.[^gers2000]
- **Peran:** jalur aditif pada $c_t$ mengurangi vanishing gradient, tetapi tidak menghilangkannya dalam semua kondisi.

### E4. Additive attention (Bahdanau)

$$e_{tj} = v^\top \tanh(W_s s_{t-1} + W_h h_j), \quad \alpha_{tj} = \frac{\exp(e_{tj})}{\sum_{k=1}^{n}\exp(e_{tk})}, \quad c_t = \sum_{j=1}^{n} \alpha_{tj} h_j$$

**Cara membaca:** "skor e-t-j dihitung dari v-transpose kali tanh dari kombinasi state decoder dan state encoder. Alpha-t-j adalah softmax skor tersebut. Context c-t adalah jumlah semua h-j berbobot alpha."

| Simbol | Makna |
|---|---|
| $s_{t-1}$ | State decoder sebelumnya |
| $h_j$ | State encoder posisi $j$ |
| $W_s, W_h, v$ | Parameter yang dipelajari |
| $e_{tj}$ | Skor kesesuaian |
| $\alpha_{tj}$ | Bobot attention, $\sum_j \alpha_{tj} = 1$ |
| $c_t$ | Context vector langkah $t$ |
| $n$ | Panjang urutan sumber |
| $k$ | Indeks penjumlahan |

- **Intuisi:** "untuk menghasilkan kata ini, seberapa banyak saya perlu melihat setiap kata sumber?"
- **Asumsi:** state encoder tersedia seluruhnya. Pada model asli, encoder bersifat *bidirectional*.[^bahdanau2015]
- **Peran:** menghapus keharusan memadatkan seluruh kalimat ke satu vektor.

### E5. Scaled dot-product attention

$$\operatorname{Attention}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

**Cara membaca:** "Attention dari Q, K, V sama dengan softmax dari Q kali K-transpose dibagi akar d-k, kemudian dikalikan V."

| Simbol | Dimensi | Makna |
|---|---|---|
| $Q$ | $m \times d_k$ | Matriks query: apa yang dicari |
| $K$ | $n \times d_k$ | Matriks key: indeks pencocokan |
| $V$ | $n \times d_v$ | Matriks value: isi yang diambil |
| $d_k, d_v$ | skalar | Dimensi key dan value |
| $m, n$ | skalar | Jumlah query dan key |

- **Hubungan:** $Q = XW^Q$, $K = XW^K$, $V = XW^V$ pada self-attention, dengan $X$ representasi masukan dan $W^Q, W^K, W^V$ matriks proyeksi.
- **Intuisi:** pencarian "lunak" pada kamus. Semua value diambil sesuai tingkat kecocokannya.
- **Kondisi:** softmax diterapkan per baris. Untuk *causal mask*, skor posisi terlarang diberi $-\infty$ sebelum softmax.
- **Peran:** operasi inti Transformer.[^vaswani2017]

### E6. Alasan pembagian dengan akar d-k

$$\operatorname{Var}(q \cdot k) = \operatorname{Var}\!\left(\sum_{i=1}^{d_k} q_i k_i\right) = d_k \;\Rightarrow\; \operatorname{Var}\!\left(\frac{q\cdot k}{\sqrt{d_k}}\right) = 1$$

**Cara membaca:** "variansi dot product q dan k sama dengan d-k, sehingga variansi setelah dibagi akar d-k sama dengan satu."

- **Simbol:** $q_i, k_i$ adalah komponen ke-$i$ dari query dan key, $d_k$ dimensinya, dan $\operatorname{Var}$ variansi.
- **Asumsi:** semua komponen saling independen, bermean 0, dan bervariansi 1. Pada model terlatih asumsi ini hanya pendekatan.
- **Intuisi dan peran:** tanpa penskalaan, skor cenderung besar saat $d_k$ besar, softmax menjadi jenuh, dan gradiennya sangat kecil.

### E7. Multi-head attention

$$\operatorname{MultiHead}(Q,K,V) = \operatorname{Concat}(\text{head}_1,\dots,\text{head}_h)\,W^O, \quad \text{head}_i = \operatorname{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

**Cara membaca:** "multi-head adalah gabungan h buah head, dikalikan matriks keluaran W-O."

| Simbol | Makna |
|---|---|
| $h$ | Jumlah head (8 pada model dasar) |
| $i$ | Indeks head |
| $W_i^Q, W_i^K, W_i^V$ | Proyeksi khusus head ke-$i$ |
| $W^O$ | Proyeksi keluaran |
| $\operatorname{Concat}$ | Penggabungan pada dimensi fitur |

- **Hubungan:** pada model dasar, $d_k = d_v = d_{\text{model}}/h = 512/8 = 64$.
- **Intuisi:** tiap head melihat hubungan dari "sudut pandang" berbeda.
- **Kondisi:** $d_{\text{model}}$ adalah dimensi representasi utama. Head tidak dijamin mempelajari peran linguistik yang dapat diberi nama.

### E8. Sinusoidal positional encoding

$$PE_{(p,2i)} = \sin\!\left(\frac{p}{10000^{2i/d_{\text{model}}}}\right), \qquad PE_{(p,2i+1)} = \cos\!\left(\frac{p}{10000^{2i/d_{\text{model}}}}\right)$$

**Cara membaca:** "PE posisi p dimensi genap adalah sinus, dan dimensi ganjil adalah kosinus, dari p dibagi sepuluh ribu pangkat dua-i per d-model."

- **Simbol:** $p$ posisi token (mulai 0), $i$ indeks pasangan dimensi, $d_{\text{model}}$ dimensi embedding, dan 10000 konstanta rancangan.
- **Intuisi:** tiap posisi memiliki pola gelombang dengan banyak frekuensi.
- **Kondisi:** $d_{\text{model}}$ genap. Vektor ini dijumlahkan ke embedding.
- **Peran:** memberi informasi urutan. Ini satu pilihan rancangan, bukan satu-satunya (ada *learned embedding* dan RoPE).

### E9. Perbandingan kompleksitas per lapisan

$$C_{\text{SA}} = O(n^2 d), \qquad C_{\text{RNN}} = O(n d^2), \qquad C_{\text{CNN}} = O(k\,n\,d^2)$$

**Cara membaca:** "kompleksitas self-attention berorde n kuadrat d, RNN berorde n d kuadrat, dan CNN berorde k n d kuadrat."

- **Simbol:** $n$ panjang urutan, $d$ dimensi representasi, $k$ lebar kernel, $O(\cdot)$ notasi Big-O, dan $C$ biaya komputasi.

| Lapisan | Operasi sekuensial | Panjang jalur maksimum |
|---|---|---|
| Self-attention | $O(1)$ | $O(1)$ |
| RNN | $O(n)$ | $O(n)$ |
| CNN (dilated/hierarkis) | $O(1)$ | $O(\log_k n)$ |

- **Intuisi:** self-attention membandingkan semua pasangan token, tetapi dapat melakukannya paralel.
- **Kondisi:** perbandingan teoretis yang mengabaikan konstanta, biaya proyeksi, dan perangkat keras.[^vaswani2017] Self-attention lebih murah daripada RNN pada orde ini hanya jika $n < d$.

### E10. Residual dan layer normalization

$$y_{\text{post}} = \operatorname{LN}\big(x + F(x)\big), \qquad y_{\text{pre}} = x + F\big(\operatorname{LN}(x)\big)$$

**Cara membaca:** "Post-LN menormalisasi setelah penjumlahan residual. Pre-LN menormalisasi sebelum sublayer."

- **Simbol:** $x$ masukan, $F$ sublayer (attention atau feed-forward), $\operatorname{LN}$ layer normalization, dan $y$ keluaran.
- **Hubungan dan intuisi:** sublayer cukup mempelajari "koreksi" terhadap masukan.
- **Kondisi:** dimensi $F(x)$ harus sama dengan $x$.
- **Peran:** Transformer 2017 memakai Post-LN. Banyak model sesudahnya memakai Pre-LN.[^xiong2020]

---

## 6. Diagram dan Penjelasan Visual Tambahan

Diagram utama berada di Bagian 4. Diagram berikut merangkum **hubungan sebab-akibat** dalam sejarahnya.

```mermaid
flowchart LR
    P1["Masalah: konteks tetap"] --> S1["Solusi: RNN"]
    S1 --> P2["Masalah: vanishing gradient"]
    P2 --> S2["Solusi: LSTM dan GRU"]
    S2 --> P3["Masalah: bottleneck Seq2Seq"]
    P3 --> S3["Solusi: attention"]
    S3 --> P4["Masalah: masih sekuensial"]
    P4 --> S4["Solusi: Transformer"]
    S4 --> P5["Masalah baru: biaya kuadratik"]
    P5 --> S5["Riset: kernel efisien, attention efisien, hybrid"]
```

**Penjelasan:** setiap solusi menyelesaikan sebagian masalah dan sering memunculkan tantangan baru. Pola ini lebih akurat daripada menganggap satu model "menggantikan" semua pendahulunya secara seketika.

Ilustrasi perbedaan alur informasi:

```text
RNN:            x1 → x2 → x3 → x4        (x1 mencapai x4 lewat 3 langkah)

Self-attention: x4 ──► x1, x2, x3, x4    (akses langsung dalam 1 lapisan)
```

---

## 7. Contoh Numerik dan Ilustrasi Praktis

> [!note]
> Seluruh angka pada contoh ini adalah **ilustratif**, bukan hasil model terlatih.

### Contoh 1: Vanishing dan exploding gradient

Gunakan faktor pengali per langkah $a$ pada kasus skalar, sehingga pengaruh setelah $T$ langkah adalah $a^T$.

| $a$ | $T=10$ | $T=50$ | $T=100$ |
|---|---|---|---|
| 0,9 | 0,3487 | 0,00515 | 0,0000266 |
| 1,1 | 2,594 | 117,39 | 13.780,6 |

Langkah untuk $a = 0{,}9$: $0{,}9^{10} \approx 0{,}3487$, lalu $0{,}9^{50} = (0{,}9^{10})^5 \approx 0{,}00515$, dan $0{,}9^{100} = (0{,}9^{50})^2 \approx 0{,}0000266$.

**Interpretasi:** selisih kecil dari 1 menjadi sangat besar setelah dikalikan berulang.

### Contoh 2: Attention Bahdanau

Misalkan skor sudah dihitung: $e = [1, 2, 0]$, dengan $h_1=[1,0]$, $h_2=[0,1]$, $h_3=[1,1]$.

1. Eksponensial: $[2{,}718;\ 7{,}389;\ 1{,}000]$, jumlahnya $11{,}107$.
2. Bobot: $\alpha = [0{,}245;\ 0{,}665;\ 0{,}090]$.
3. Context: $c = 0{,}245[1,0] + 0{,}665[0,1] + 0{,}090[1,1] = [0{,}335;\ 0{,}755]$.

**Interpretasi:** decoder paling banyak mengambil informasi dari posisi kedua.

### Contoh 3: Scaled dot-product attention

Satu query, tiga key, $d_k = 2$:

$$Q=[2,1], \quad K = V = \begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}$$

1. Dot product: $QK^\top = [2,\ 1,\ 3]$.
2. Skala dengan $\sqrt{2} \approx 1{,}4142$: $[1{,}414;\ 0{,}707;\ 2{,}121]$.
3. Eksponensial: $[4{,}113;\ 2{,}028;\ 8{,}342]$, jumlahnya $14{,}484$.
4. Bobot: $[0{,}284;\ 0{,}140;\ 0{,}576]$.
5. Keluaran: $[0{,}284+0{,}576;\ 0{,}140+0{,}576] = [0{,}860;\ 0{,}716]$.

**Pembanding tanpa penskalaan:** bobotnya $[0{,}245;\ 0{,}090;\ 0{,}665]$. Distribusinya lebih tajam. Penskalaan membuat distribusi lebih halus.

### Contoh 4: Positional encoding

Untuk $d_{\text{model}}=4$ dan posisi $p=1$, pembaginya $1$ (untuk $i=0$) dan $100$ (untuk $i=1$):

$$PE_1 = [\sin 1,\ \cos 1,\ \sin 0{,}01,\ \cos 0{,}01] \approx [0{,}8415;\ 0{,}5403;\ 0{,}0100;\ 1{,}0000]$$

Posisi 0 menghasilkan $[0, 1, 0, 1]$, sehingga kedua posisi dapat dibedakan.

### Contoh 5: Biaya komputasi, d = 512

| $n$ | $n^2 d$ (self-attention) | $n d^2$ (RNN) |
|---|---|---|
| 100 | 5.120.000 | 26.214.400 |
| 1.000 | 512.000.000 | 262.144.000 |
| 4.096 | 8.589.934.592 | 1.073.741.824 |

**Interpretasi:** untuk urutan pendek self-attention lebih murah pada orde ini. Untuk urutan panjang, suku kuadratik mendominasi. Ini bukan prediksi waktu eksekusi nyata.

### Contoh 6: Analogi praktis

Bayangkan menerjemahkan dokumen.

- **RNN:** membaca kata demi kata sambil hanya mengandalkan satu catatan ringkas.
- **RNN + attention:** tetap membaca berurutan, tetapi boleh membuka kembali halaman sumber.
- **Transformer:** meletakkan semua halaman di meja dan menghubungkan setiap kata dengan kata lain secara serentak.

---

## 8. Ringkasan dan Poin Penting

1. Sejarah Transformer adalah rangkaian upaya memodelkan konteks dalam urutan.
2. RNN memperkenalkan memori, tetapi sekuensial dan sulit mempelajari relasi jauh.
3. LSTM dan GRU meredakan masalah gradien melalui gating.
4. Encoder-decoder memungkinkan pemetaan urutan ke urutan, tetapi memiliki bottleneck.
5. Attention (2014-2015) membuka akses ke seluruh state sumber.
6. Transformer (2017) menjadikan attention mekanisme utama dan menghapus rekurensi.
7. Setelah 2017, *pre-training*, *scaling*, dan *alignment* mendorong lahirnya LLM modern.
8. Keterbatasan biaya mendorong riset efisiensi dan arsitektur hybrid.

**Benang merah:** konteks → memori → akses selektif → paralelisme → skala → efisiensi.

---

## 9. Quick Reference Card (Cheatsheet)

### Linimasa singkat

| Tahun | Tonggak |
|---|---|
| 1990 | Simple RNN |
| 1997 | LSTM |
| 2014 | Seq2Seq dan attention (preprint) |
| 2017 | Transformer |
| 2018 | GPT-1, BERT |
| 2020 | GPT-3, ViT, scaling laws |
| 2022 | InstructGPT, ChatGPT |
| 2023+ | Efisiensi, MoE, SSM, hybrid |

### Persamaan kunci

| Nama | Persamaan |
|---|---|
| RNN | $h_t=\phi(W_{hh}h_{t-1}+W_{xh}x_t+b)$ |
| LSTM | $c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t$ |
| Context | $c_t=\sum_j\alpha_{tj}h_j$ |
| Attention | $\operatorname{softmax}(QK^\top/\sqrt{d_k})V$ |
| Residual | $x+F(x)$ |

### Simbol dan parameter model dasar 2017[^vaswani2017]

| Simbol | Fungsi | Nilai dasar |
|---|---|---|
| $N$ | Jumlah lapisan encoder dan decoder | 6 |
| $d_{\text{model}}$ | Dimensi representasi | 512 |
| $h$ | Jumlah head | 8 |
| $d_k = d_v$ | Dimensi per head | 64 |
| $d_{ff}$ | Dimensi dalam feed-forward | 2048 |
| $P_{drop}$ | Dropout | 0,1 |
| $\epsilon_{ls}$ | Label smoothing | 0,1 |
| $n$ | Panjang urutan | Bergantung data |

### Proses self-attention

1. Ubah token menjadi embedding dan tambahkan informasi posisi.
2. Proyeksikan menjadi $Q$, $K$, $V$.
3. Hitung skor, skalakan, terapkan mask bila perlu.
4. Terapkan softmax.
5. Jumlahkan $V$ secara berbobot.
6. Gabungkan semua head, lalu proyeksikan.

### Prinsip dan istilah

- **Self-attention:** satu urutan memperhatikan dirinya sendiri.
- **Cross-attention:** decoder memperhatikan encoder.
- **Encoder-only:** BERT. **Decoder-only:** GPT. **Encoder-decoder:** T5.
- **Attention sudah ada sebelum Transformer.**

---

## 10. Asesmen Pengetahuan

**Soal 1 (konseptual).** Jelaskan perbedaan antara masalah *vanishing gradient* dan *information bottleneck*. Mekanisme apa yang secara historis ditujukan untuk masing-masing?

**Soal 2 (analitis).** Seorang mahasiswa menyatakan, "Transformer adalah model pertama yang memakai attention, sehingga attention dan Transformer sama." Evaluasi pernyataan tersebut.

**Soal 3 (numerik).** Sebuah RNN skalar memiliki faktor gradien 0,8 per langkah. Hitung pengaruh relatif setelah 20 langkah dan jelaskan artinya.

**Soal 4 (numerik).** Diberikan $d_k=4$, skor dot product mentah $[4, 2]$, serta $v_1=[10,0]$ dan $v_2=[0,10]$. Hitung keluaran scaled dot-product attention.

**Soal 5 (analitis-numerik).** Untuk $n=2000$ dan $d=256$, bandingkan $n^2d$ dengan $nd^2$. Mengapa Transformer tetap menarik meskipun nilai pertama lebih besar, dan apa konsekuensinya untuk dokumen panjang?

---

## 11. Jawaban Asesmen dan Pembahasan

### Jawaban 1

*Vanishing gradient* adalah masalah **pelatihan**: sinyal galat meluruh saat merambat melalui banyak langkah. *Information bottleneck* adalah masalah **representasi** pada Seq2Seq awal: seluruh sumber dipadatkan ke satu vektor tetap. LSTM dan gating ditujukan terutama untuk yang pertama. Attention Bahdanau ditujukan untuk yang kedua, dan secara tambahan juga memendekkan jalur gradien antara decoder dan encoder.

### Jawaban 2

Pernyataan tersebut **salah**. Attention telah dipakai pada NMT berbasis RNN sejak 2014, dan self-attention juga muncul sebelum 2017. Kontribusi Transformer adalah arsitektur encoder-decoder yang bertumpu pada attention **tanpa rekurensi dan konvolusi**. Selain attention, ia juga memerlukan feed-forward network, positional encoding, residual connection, dan layer normalization.

### Jawaban 3

$$0{,}8^{20} = (0{,}8^{10})^2 \approx (0{,}10737)^2 \approx 0{,}01153$$

Hanya sekitar **1,15%** pengaruh yang tersisa. Informasi dari 20 langkah sebelumnya sulit memengaruhi pembaruan parameter.

### Jawaban 4

1. Skala: $[4,2]/\sqrt{4} = [2,1]$.
2. Softmax: $\dfrac{[e^2, e^1]}{e^2+e^1} = \dfrac{[7{,}389;\ 2{,}718]}{10{,}107} \approx [0{,}731;\ 0{,}269]$.
3. Keluaran: $0{,}731[10,0] + 0{,}269[0,10] \approx$ **$[7{,}31;\ 2{,}69]$**.

Tanpa penskalaan, bobotnya sekitar $[0{,}881;\ 0{,}119]$, jadi penskalaan membuat distribusi lebih halus.

### Jawaban 5

- $n^2 d = 2000^2 \times 256 = 1.024.000.000$
- $n d^2 = 2000 \times 256^2 = 131.072.000$
- Rasio: $7{,}8125$ kali.

Transformer tetap menarik karena perhitungan antar-posisi dapat diparalelkan dan panjang jalurnya $O(1)$, sedangkan RNN memerlukan $O(n)$ langkah berurutan. Konsekuensinya, menggandakan panjang dokumen kira-kira melipatempatkan biaya attention penuh. Hal ini mendorong riset attention efisien dan arsitektur hybrid. Perlu diingat, Big-O tidak secara langsung memprediksi waktu nyata.

---

## Catatan Kepatuhan OKF, Obsidian, dan Verifikasi

> [!warning] Batasan yang perlu diketahui
> - Struktur mengikuti **OKF v0.3**: frontmatter dengan `type`, atribusi melalui `sources` dan footnote, serta `index.md` di root bundle.[^okfspec]
> - Body OKF didefinisikan sebagai CommonMark dengan tabel GFM dan footnote. **LaTeX, Mermaid, callout, dan WikiLinks adalah ekstensi** di luar itu. Semuanya didukung Obsidian, tetapi mungkin tidak dirender oleh consumer OKF lain.
> - OKF tidak menganggap `[[WikiLinks]]` sebagai link. Di dokumen ini WikiLinks hanya dipakai untuk navigasi internal. Relasi antar-concept memakai link Markdown standar.
> - Dokumen berstatus `draft` dan **belum diverifikasi manusia** (tanpa field `verified`).
> - Spesifikasi OKF dan paper Nemotron 3 diperiksa melalui pencarian web saat penyusunan. Referensi akademik lain ditulis dari pengetahuan model dan **tautannya belum dibuka satu per satu**. Periksa kembali sebelum dikutip secara formal.

---

## Referensi

[^elman1990]: Elman, J. L. (1990). *Finding Structure in Time*. Cognitive Science, 14(2). <https://doi.org/10.1207/s15516709cog1402_1>
[^bengio1994]: Bengio, Y., Simard, P., & Frasconi, P. (1994). *Learning Long-Term Dependencies with Gradient Descent is Difficult*. IEEE TNN, 5(2). <https://doi.org/10.1109/72.279181>
[^hochreiter1997]: Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation, 9(8). <https://doi.org/10.1162/neco.1997.9.8.1735>
[^gers2000]: Gers, F. A., Schmidhuber, J., & Cummins, F. (2000). *Learning to Forget*. Neural Computation, 12(10). <https://doi.org/10.1162/089976600300015015>
[^pascanu2013]: Pascanu, R., Mikolov, T., & Bengio, Y. (2013). *On the Difficulty of Training Recurrent Neural Networks*. ICML. <https://arxiv.org/abs/1211.5063>
[^bengio2003]: Bengio, Y., et al. (2003). *A Neural Probabilistic Language Model*. JMLR, 3. <https://www.jmlr.org/papers/v3/bengio03a.html>
[^mikolov2013]: Mikolov, T., et al. (2013). *Efficient Estimation of Word Representations in Vector Space*. <https://arxiv.org/abs/1301.3781>
[^cho2014]: Cho, K., et al. (2014). *Learning Phrase Representations using RNN Encoder-Decoder*. EMNLP. <https://arxiv.org/abs/1406.1078>
[^sutskever2014]: Sutskever, I., Vinyals, O., & Le, Q. V. (2014). *Sequence to Sequence Learning with Neural Networks*. NeurIPS. <https://arxiv.org/abs/1409.3215>
[^bahdanau2015]: Bahdanau, D., Cho, K., & Bengio, Y. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR. <https://arxiv.org/abs/1409.0473>
[^luong2015]: Luong, M.-T., Pham, H., & Manning, C. D. (2015). *Effective Approaches to Attention-based NMT*. EMNLP. <https://arxiv.org/abs/1508.04025>
[^wu2016]: Wu, Y., et al. (2016). *Google's Neural Machine Translation System*. <https://arxiv.org/abs/1609.08144>
[^gehring2017]: Gehring, J., et al. (2017). *Convolutional Sequence to Sequence Learning*. ICML. <https://arxiv.org/abs/1705.03122>
[^cheng2016]: Cheng, J., Dong, L., & Lapata, M. (2016). *Long Short-Term Memory-Networks for Machine Reading*. EMNLP. <https://arxiv.org/abs/1601.06733>
[^parikh2016]: Parikh, A. P., et al. (2016). *A Decomposable Attention Model for Natural Language Inference*. EMNLP. <https://arxiv.org/abs/1606.01933>
[^lin2017]: Lin, Z., et al. (2017). *A Structured Self-attentive Sentence Embedding*. ICLR. <https://arxiv.org/abs/1703.03130>
[^he2016]: He, K., et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR. <https://arxiv.org/abs/1512.03385>
[^ba2016]: Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). *Layer Normalization*. <https://arxiv.org/abs/1607.06450>
[^vaswani2017]: Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS. <https://arxiv.org/abs/1706.03762>
[^radford2018]: Radford, A., et al. (2018). *Improving Language Understanding by Generative Pre-Training*. <https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf>
[^devlin2019]: Devlin, J., et al. (2019). *BERT*. NAACL. <https://arxiv.org/abs/1810.04805>
[^radford2019]: Radford, A., et al. (2019). *Language Models are Unsupervised Multitask Learners*. <https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf>
[^raffel2020]: Raffel, C., et al. (2020). *Exploring the Limits of Transfer Learning*. JMLR. <https://arxiv.org/abs/1910.10683>
[^brown2020]: Brown, T. B., et al. (2020). *Language Models are Few-Shot Learners*. NeurIPS. <https://arxiv.org/abs/2005.14165>
[^kaplan2020]: Kaplan, J., et al. (2020). *Scaling Laws for Neural Language Models*. <https://arxiv.org/abs/2001.08361>
[^hoffmann2022]: Hoffmann, J., et al. (2022). *Training Compute-Optimal Large Language Models*. <https://arxiv.org/abs/2203.15556>
[^dosovitskiy2021]: Dosovitskiy, A., et al. (2021). *An Image is Worth 16x16 Words*. ICLR. <https://arxiv.org/abs/2010.11929>
[^jumper2021]: Jumper, J., et al. (2021). *Highly Accurate Protein Structure Prediction with AlphaFold*. Nature, 596. <https://www.nature.com/articles/s41586-021-03819-2>
[^ouyang2022]: Ouyang, L., et al. (2022). *Training Language Models to Follow Instructions with Human Feedback*. <https://arxiv.org/abs/2203.02155>
[^openai2022]: OpenAI. (2022). *Introducing ChatGPT*. <https://openai.com/index/chatgpt/>
[^xiong2020]: Xiong, R., et al. (2020). *On Layer Normalization in the Transformer Architecture*. ICML. <https://arxiv.org/abs/2002.04745>
[^su2021]: Su, J., et al. (2021). *RoFormer*. <https://arxiv.org/abs/2104.09864>
[^dao2022]: Dao, T., et al. (2022). *FlashAttention*. NeurIPS. <https://arxiv.org/abs/2205.14135>
[^fedus2022]: Fedus, W., Zoph, B., & Shazeer, N. (2022). *Switch Transformers*. JMLR. <https://arxiv.org/abs/2101.03961>
[^gu2023]: Gu, A., & Dao, T. (2023). *Mamba*. <https://arxiv.org/abs/2312.00752>
[^nvidia2025]: NVIDIA. (2025). *NVIDIA Nemotron 3: Efficient and Open Intelligence*. <https://arxiv.org/abs/2512.20856>
[^okfspec]: *Open Knowledge Format (OKF), Version 0.3*. <https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md>