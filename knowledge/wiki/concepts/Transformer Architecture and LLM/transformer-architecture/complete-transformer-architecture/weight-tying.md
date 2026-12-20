---
id: okf:concept:transformer-llm:transformer-architecture:complete-transformer-architecture:weight-tying
title: "Weight Tying"
description: Modul pembelajaran komprehensif tentang weight tying (berbagi bobot input embedding dan output projection) pada Transformer, dari prasyarat hingga gradien dua jalur dan contoh numerik.
type: Reference
status: draft
confidence: 0.5
tags: [ai, deep-learning, transformer, weight-tying, nlp]
generated: { by: "ai-assistant/claude", at: "2026-12-20T00:00:00Z" }
sources:
  - id: press-wolf-2017
    resource: https://arxiv.org/abs/1608.05859
    title: "Using the Output Embedding to Improve Language Models (EACL 2017)"
    author: "team:press-wolf"
    last_modified: "2017-02-21"
  - id: inan-2017
    resource: https://arxiv.org/abs/1611.01462
    title: "Tying Word Vectors and Word Classifiers: A Loss Framework for Language Modeling"
    author: "team:inan-khosravi-socher"
    last_modified: "2017-03-11"
  - id: vaswani-2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Attention Is All You Need (NeurIPS 2017)"
    author: "team:vaswani-et-al"
  - id: hf-gpt2
    resource: https://huggingface.co/docs/transformers/model_doc/gpt2
    title: "Hugging Face Transformers — dokumentasi GPT-2 (GPT2LMHeadModel, GPT2Config)"
    author: "team:huggingface"
  - id: hf-t5
    resource: https://github.com/huggingface/transformers/blob/main/src/transformers/models/t5/modeling_t5.py
    title: "Hugging Face Transformers — kode sumber modeling_t5.py"
    author: "team:huggingface"
  - id: hf-llama
    resource: https://huggingface.co/docs/transformers/model_doc/llama
    title: "Hugging Face Transformers — dokumentasi Llama (LlamaConfig)"
    author: "team:huggingface"
  - id: yang-2018
    resource: https://arxiv.org/abs/1711.03953
    title: "Breaking the Softmax Bottleneck: A High-Rank RNN Language Model (ICLR 2018)"
    author: "team:yang-et-al"
    last_modified: "2018-03-02"
  - id: lan-2019
    resource: https://arxiv.org/abs/1909.11942
    title: "ALBERT: A Lite BERT for Self-supervised Learning of Language Representations"
    author: "team:lan-et-al"
  - id: goodfellow-2016
    resource: https://www.deeplearningbook.org
    title: "Deep Learning (Goodfellow, Bengio, Courville, MIT Press, 2016)"
    author: "team:goodfellow-bengio-courville"
  - id: okf-spec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: "Open Knowledge Format (OKF) Specification v0.3"
    author: "team:google-cloud"
relations: []
---

# Weight Tying

> [!info] Tentang dokumen ini
> Modul ini disusun untuk belajar mandiri secara progresif: intuisi → definisi formal → mekanisme → matematika → contoh numerik terverifikasi. Seluruh angka pada contoh numerik dihitung ulang secara independen (termasuk verifikasi gradien dengan *finite difference*, galat maksimum $\approx 1.5 \times 10^{-10}$). Istilah teknis dipertahankan dalam bahasa Inggris. Status OKF `draft` menandakan belum ada verifikasi manusia (lihat *Catatan Format dan Kepatuhan* di akhir).

Konsep terkait untuk navigasi Obsidian (opsional, bukan link OKF): [[Transformer]] · [[Embedding]] · [[Softmax]] · [[Backpropagation]] · [[Cross-Entropy Loss]].

## 1. Prasyarat dan Fondasi (Prerequisite Knowledge and Fundamentals)

### 1.1 Token, vocabulary, dan one-hot vector

Model bahasa tidak memproses teks mentah, melainkan **token** — satuan diskret (kata, subword, atau karakter) hasil *tokenization*. Kumpulan seluruh token yang dikenal model disebut **vocabulary** $\mathcal{V}$ dengan ukuran $V = |\mathcal{V}|$. Setiap token dipetakan ke indeks integer $w \in \{1, \dots, V\}$.

Representasi paling dasar dari token adalah **one-hot vector** $u_w \in \mathbb{R}^{V}$: vektor berisi nol kecuali posisi ke-$w$ bernilai 1. One-hot tidak encode kemiripan apa pun antar token — semua token berjarak sama. Inilah alasan kita membutuhkan *embedding*.[^goodfellow-2016]

**Relevansi untuk weight tying:** ukuran $V$ menentukan dimensi salah satu sumbu matriks terbesar di model; weight tying persis bekerja pada dua matriks berukuran $V \times d$.

### 1.2 Embedding matrix dan operasi lookup

**Embedding matrix** $E \in \mathbb{R}^{V \times d}$ adalah tabel parameter yang dapat dilatih (*trainable*): baris ke-$i$, dinotasikan $e_i \in \mathbb{R}^{d}$, adalah representasi vektor (*dense vector*) token $i$. Mengambil embedding token $w$等价 dengan perkalian matriks one-hot:

$$
E^\top u_w = e_w
$$

Artinya, *embedding lookup* secara matematis adalah proyeksi linear dari one-hot; secara implementasi ia hanya penyalinan baris (jauh lebih murah). Karena berupa operasi linear terhadap $E$, gradien dapat mengalir kembali ke baris yang dipilih saat *backpropagation*.[^goodfellow-2016]

**Relevansi:** weight tying memakai matriks yang *sama* baik untuk lookup (peran input) maupun untuk proyeksi keluaran (peran output).

### 1.3 Gambaran arsitektur Transformer

Transformer (Vaswani et al., 2017) memproses urutan token tanpa recurrence, menggunakan *self-attention* dan *feed-forward network* (FFN).[^vaswani-2017] Dua varian utama:

| Varian | Struktur | Contoh |
|---|---|---|
| **Encoder–decoder** | Encoder memetakan urutan sumber; decoder menghasilkan urutan target secara *auto-regressive* dengan *cross-attention* | Transformer asli, T5 |
| **Decoder-only** | Satu tumpukan blok dengan *causal masking*; prediksi token berikutnya | GPT-2, Llama |

Komponen yang relevan untuk topik ini:

- **Input embedding layer**: mengubah token ID menjadi vektor $d$-dimensi ($d = d_{\text{model}}$; pada paper asli $d_{\text{model}} = 512$ untuk model *base*).[^vaswani-2017]
- **Positional encoding / positional embedding**: informasi posisi ditambahkan ke embedding (sinusoidal pada paper asli; *learned* pada GPT-2).
- **N × Transformer block**: multi-head attention + FFN + *residual connection* + *layer normalization*. Keluaran blok terakhir pada posisi $t$ adalah **hidden state** $h_t \in \mathbb{R}^{d}$.
- **Output head**: transformasi linear *pre-softmax* memetakan $h_t$ ke $V$ skor (**logits**), lalu **softmax** mengubahnya menjadi distribusi peluang token berikutnya.

**Relevansi:** weight tying menghubungkan komponen *pertama* (input embedding) dan *terakhir* (proyeksi pre-softmax) dari pipeline ini.

### 1.4 Softmax, cross-entropy, dan perplexity

**Softmax** menormalisasi vektor logits $z \in \mathbb{R}^V$ menjadi distribusi peluang. **Cross-entropy loss** untuk target one-hot $y$ adalah $-\log p_{\text{target}}$ — negatif log-peluang yang diberikan model pada token benar. **Perplexity** $\mathrm{PPL} = \exp(\mathcal{L})$ (dengan $\mathcal{L}$ rata-rata cross-entropy per token, log natural) adalah metrik standar language modeling: semakin rendah, semakin baik.[^goodfellow-2016]

**Relevansi:** perbaikan kualitas akibat weight tying dalam literatur diukur terutama lewat perplexity.[^press-wolf-2017]

### 1.5 Backpropagation dan akumulasi gradien pada node bercabang

Ini prasyarat **paling penting**. Jika satu parameter $\theta$ dipakai di *dua tempat berbeda* dalam computational graph, maka aturan rantai (*chain rule*) menjumlahkan kontribusi dari semua jalur:

$$
\frac{\partial \mathcal{L}}{\partial \theta}
= \left(\frac{\partial \mathcal{L}}{\partial \theta}\right)_{\text{jalur 1}}
+ \left(\frac{\partial \mathcal{L}}{\partial \theta}\right)_{\text{jalur 2}}
$$

Simbol: $\mathcal{L}$ = loss skalar; $\theta$ = parameter bersama; suku kanan = gradien parsial yang mengalir melalui masing-masing pemakaian. Dibaca: "gradien total terhadap theta adalah jumlah gradien dari setiap jalur pemakaian theta". Ini konsekuensi langsung dari diferensiasi multivariat (total differential), berlaku selama $\mathcal{L}$ terdiferensiasi terhadap keluaran tiap jalur.[^goodfellow-2016]

**Relevansi:** pada weight tying, matriks $E$ menerima gradien dari jalur input *dan* jalur output; seluruh analisis pelatihan weight tying bertumpu pada fakta ini.

### 1.6 Parameter, memori, dan optimizer state

Setiap parameter skalar disimpan dalam presisi tertentu (fp32 = 4 byte, fp16/bf16 = 2 byte). Optimizer adaptif seperti **Adam** menyimpan dua *state* tambahan per parameter (momen orde pertama $m$ dan kedua $v$), umumnya fp32. Jadi memori pelatihan per parameter $\approx$ bobot + 2 state (belum termasuk gradien).[^goodfellow-2016]

**Relevansi:** mengeliminasi satu matriks $V \times d$ menghemat bukan hanya $Vd$ angka bobot, tetapi juga state optimizer dan gradiennya — penghematan berlipat.


## 2. Rumusan Masalah dan Motivasi (Problem Statement and Motivation)

### 2.1 Masalah duplikasi parameter

Model bahasa neural konvensional memiliki **dua** matriks raksasa yang secara naive terpisah:

1. **Input embedding** $E_{\text{in}} \in \mathbb{R}^{V \times d}$ — mengubah token menjadi vektor.
2. **Output projection** $W_{\text{out}} \in \mathbb{R}^{V \times d}$ — mengubah hidden state menjadi logits atas vocabulary.

Keduanya berukuran identik. Dengan vocabulary modern (mis. $V = 50{,}257$ pada GPT-2[^hf-gpt2]), masing-masing matriks berisi puluhan juta parameter. Pada model kecil–menengah, dua matriks ini dapat mendominasi total parameter: pada GPT-2 small, satu matriks embedding saja mencakup $\approx 31\%$ dari seluruh model (perhitungan lengkap di Bagian 7). Pada arsitektur encoder–decoder dengan vocabulary terpisah, bahkan ada **tiga** matriks besar (encoder embedding, decoder embedding, output projection).

### 2.2 Masalah inefisiensi statistik: kata jarang

Pada model *untied* (tidak di-tie), baris $E_{\text{in}}$ untuk token $i$ hanya menerima gradien ketika $i$ **muncul di input** batch. Token jarang (nama, istilah teknis) jarang muncul, sehingga embedding input-nya jarang diperbarui dan tetap dekat inisialisasi acak. Sebaliknya, baris $W_{\text{out}}$ menerima gradien dari *setiap* posisi prediksi (karena softmax memberi peluang nonzero ke semua token). Akibatnya kualitas representasi input dan output untuk kata jarang berkembang sangat tidak seimbang. Inan et al. mengkritik kerangka klasifikasi one-hot konvensional justru karena memperlakukan setiap kata "secara terisolasi" baik sebagai input maupun output, sehingga informasi tidak dimanfaatkan efisien dan jumlah parameter membengkak.[^inan-2017]

### 2.3 Masalah inkonsistensi semantik

Secara intuitif, "makna" sebuah kata seharusnya tunggal: vektor yang merepresentasikan *kucing* saat dibaca model sepatutnya related dengan vektor yang dipakai model saat *memprediksi* kata kucing. Model untied mempelajari dua ruang semantik terpisah tanpa kendala apa pun yang menyelaraskannya. Press & Wolf menunjukkan bahwa matriks output sebenarnya **merupakan word embedding yang valid** — ia berperilaku seperti embedding (mis. menangkap kemiripan antar kata) — sehingga masuk akal menyatukannya dengan embedding input.[^press-wolf-2017]

### 2.4 Keterbatasan pendekatan konvensional

- **Untied default**: kapasitas maksimum, tetapi parameter ganda, kata jarang terlatih buruk, dan dua ruang semantik bisa saling menyimpang.
- **Mengurangi $d$ atau $V$**: menghemat parameter tetapi menurunkan kapasitas representasi dan cakupan vocabulary — trade-off yang kasar.
- **Regularisasi eksplisit saja** (dropout, weight decay): tidak mengurangi jumlah parameter maupun menyatukan geometri input–output.

### 2.5 Bukti empiris dan adopsi

- Press & Wolf (EACL 2017): tying menurunkan perplexity secara signifikan pada berbagai model bahasa neural, dan dapat menyusutkan model *neural machine translation* menjadi **kurang dari setengah** ukuran semula **tanpa merusak performa**.[^press-wolf-2017]
- Inan et al.: kerangka loss mereka secara alami menghasilkan tying input embedding dan output projection, mengurangi variabel terlatih secara drastis, dan mencapai performa *state of the art* pada Penn Treebank.[^inan-2017]
- Vaswani et al. mengadopsi tying pada Transformer asli, §3.4: *"we share the same weight matrix between the two embedding layers and the pre-softmax linear transformation"* — tiga peran, satu matriks.[^vaswani-2017]
- GPT-2 meneruskan praktik ini: `GPT2LMHeadModel` didokumentasikan sebagai model dengan *language modeling head* yang bobotnya **tied ke input embeddings**, dan `GPT2Config.tie_word_embeddings` bernilai default `True`.[^hf-gpt2]

### 2.6 Signifikansi praktis

1. **Deployment model kecil** (perangkat tepi, mobile): penghematan bobot langsung mengurangi ukuran checkpoint dan RAM.
2. **Pelatihan lebih hemat**: lebih sedikit state optimizer; gradien kata jarang lebih sering diperbarui.
3. **Regularisasi struktural**: mengurangi overfitting pada rezim data terbatas.
4. **NMT multibahasa / shared BPE**: satu vocabulary bersama memungkinkan tying tiga arah yang sangat menghemat parameter (Transformer asli memakai shared source–target BPE $\approx 37{,}000$ token untuk EN–DE[^vaswani-2017]).


## 3. Definisi dan Konsep Inti (Definitions and Core Concepts)

> [!important] Definisi formal
> **Weight tying** (dalam konteks language modeling) adalah teknik *parameter sharing* di mana **satu matriks parameter yang sama** $E \in \mathbb{R}^{V \times d}$ digunakan sekaligus sebagai (a) **input embedding** (lookup baris untuk token masukan) dan (b) **output embedding / pre-softmax linear transformation** (proyeksi hidden state menjadi logits atas vocabulary). Karena keduanya adalah tensor yang *identik secara fisik* (bukan salinan), setiap pembaruan gradien terhadap salah satu peran otomatis memengaruhi peran lainnya.[^press-wolf-2017][^inan-2017]

### 3.1 Terminologi kunci

| Istilah | Makna presisi |
|---|---|
| **Input embedding** | Matriks $E$ yang barisnya diambil (lookup) untuk token masukan |
| **Output embedding** | Istilah Press & Wolf untuk matriks proyeksi pre-softmax $W_{\text{out}}$; barisnya berfungsi sebagai "vektor kelas" tiap token[^press-wolf-2017] |
| **Pre-softmax linear transformation** | Lapisan linear penghasil logits $z_t = W_{\text{out}} h_t + b$; disebut juga *language modeling head* (`lm_head`) |
| **Logits** | Skor real tak-ternormalisasi per token, masukan softmax |
| **Tied / untied** | Status apakah $W_{\text{out}}$ dan $E_{\text{in}}$ adalah parameter yang sama atau berbeda |
| **Three-way tying** | Satu matriks untuk encoder embedding + decoder embedding + output projection (Transformer asli dengan shared vocabulary)[^vaswani-2017] |
| **Parameter sharing** | Istilah payung: satu parameter dipakai di beberapa posisi komputasi; weight tying adalah kasus spesifiknya |

### 3.2 Relasi antar konsep

- Weight tying adalah **kasus khusus parameter sharing** dalam *satu* model, lintas *peran fungsional* (input vs output), bukan lintas lapisan maupun lintas model.
- Tying hanya masuk akal bila kedua peran memetakan **ruang indeks yang sama** (vocabulary sama) ke **ruang vektor berdimensi sama** ($d$ sama).
- Tying menciptakan **satu geometri semantik bersama**: kedekatan hidden state dengan baris $e_i$ langsung menentukan peluang token $i$ (interpretasi *dot product*, Bagian 5, P10).

### 3.3 Konsep yang sering dikacaukan

| Konsep | Perbedaan dari weight tying |
|---|---|
| **Cross-layer parameter sharing** (ALBERT) | Berbagi bobot **antar lapisan** Transformer yang berbeda (blok yang sama dipakai berulang), bukan antara embedding input dan head output; ALBERT juga memakai *factorized embedding parameterization* — keduanya teknik reduksi parameter yang berbeda dari tying[^lan-2019] |
| **Siamese networks** | Berbagi bobot antara **dua cabang/model** yang memproses input berbeda untuk membandingkan kemiripan; tying terjadi *di dalam satu* jalur forward model yang sama |
| **Transfer learning / fine-tuning** | Memakai bobot terlatih sebagai **inisialisasi** model lain; setelah itu bobot berevolusi independen — tidak ada identitas parameter yang dipertahankan |
| **Knowledge distillation** | Melatih model murid meniru **keluaran** model guru; tidak ada parameter yang dibagi |
| **Weight decay** | Regularisasi L2 pada nilai bobot; sama sekali tidak terkait pembagian parameter (kemiripan nama menyesatkan) |
| **Tying bias** | Yang di-tie adalah **matriks** $V \times d$. Embedding tidak memiliki bias; head output boleh memiliki bias $b \in \mathbb{R}^V$ tersendiri (umumnya `bias=False`, seperti `lm_head` T5 dan GPT-2)[^hf-t5][^hf-gpt2] |

> [!warning] Kesalahpahaman umum
> Weight tying **bukan** "menyalin bobot embedding ke head output saat inisialisasi". Jika hanya disalin lalu dilatih terpisah, itu inisialisasi — bukan tying. Tying menuntut **identitas parameter sepanjang pelatihan**: satu tensor, dua peran, gradien terakumulasi.

## 4. Penjelasan Teknis Terperinci (Detailed Technical Explanation)

### 4.1 Letak weight tying dalam arsitektur lengkap

Pada decoder-only LM, alur forward adalah: token ID → lookup embedding → (skala opsional) → tambah posisi → $N$ blok Transformer → LayerNorm akhir → proyeksi pre-softmax → softmax. Weight tying berarti node "lookup" dan node "proyeksi" membaca **matriks yang sama**.

```mermaid
flowchart TB
    IDS["Token IDs w_1 ... w_T"] --> EMB["Input Embedding: lookup baris E"]
    E["SATU matriks parameter E, ukuran V x d"] --> EMB
    EMB --> SCL["Kalikan sqrt(d_model) - opsional, gaya Vaswani"]
    SCL --> POS["Tambah positional encoding"]
    POS --> BLK["N x Transformer Block: Self-Attention + FFN + residual + LayerNorm"]
    BLK --> LNF["LayerNorm akhir"]
    LNF --> OUT["Pre-softmax projection: z_t = E h_t"]
    E --> OUT
    OUT --> SM["Softmax"]
    SM --> PR["Distribusi peluang token berikutnya"]
    style E fill:#ffe9a8,stroke:#c9a227,stroke-width:2px
```

**Penjelasan diagram:** node kuning $E$ memiliki *dua sisi keluar* — ke operasi lookup di awal dan ke proyeksi logits di akhir. Inilah esensi tying secara grafis: bukan dua kotak dengan isi sama, melainkan **satu kotak dengan dua konsumen**. Semua komponen lain (attention, FFN, positional encoding) tidak berubah.

### 4.2 Mekanisme forward: dua cara membaca matriks yang sama

**Peran input — seleksi baris (sparse).** Untuk token $w_t$, ambil $x_t^{(0)} = e_{w_t}$. Biaya: penyalinan $d$ angka. Tidak ada perkalian matriks penuh.

**Peran output — perkalian matriks (dense).** Untuk hidden state $h_t$, hitung $z_t = E h_t$, yaitu $V$ *dot product* $z_{t,i} = e_i^\top h_t$. Biaya: $O(Vd)$ per posisi — bagian komputasi yang mahal, tetapi *tidak berkurang* akibat tying (tying menghemat parameter/memori, bukan FLOPs forward).

**Kecocokan bentuk (shape) di framework.** `nn.Embedding(V, d)` menyimpan bobot berbentuk $(V, d)$; `nn.Linear(d, V)` juga menyimpan bobot berbentuk $(V, d)$ dan menghitung $h W^\top$. Karena layout identik, tying dilakukan cukup dengan menetapkan satu `Parameter` ke kedua modul — tanpa transpose.

**Penskalaan $\sqrt{d_{\text{model}}}$.** Vaswani et al. menyatakan bahwa pada lapisan embedding, bobot dikalikan $\sqrt{d_{\text{model}}}$ sebelum dipakai.[^vaswani-2017] Penting: penskalaan ini diterapkan **hanya pada sisi input**; proyeksi pre-softmax memakai $E$ apa adanya. Rasionalisasi yang umum diberikan (interpretasi, bukan pernyataan eksplisit paper): jika elemen $E$ diinisialisasi dengan varians $\sim 1/d$, maka elemen $\sqrt{d}\,E$ bervarians $\sim 1$, sebanding amplitudonya dengan positional encoding sinusoidal yang bernilai di $[-1, 1]$, sehingga informasi token tidak "tenggelam" oleh informasi posisi. GPT-2 tidak memakai penskalaan ini ($s = 1$; inisialisasi standar deviasi 0.02).[^hf-gpt2] Implementasi T5 terbaru bahkan menyediakan opsi `scale_decoder_outputs` yang mengalikan keluaran decoder dengan $d_{\text{model}}^{-0.5}$ sebelum `lm_head` — memperlihatkan bahwa penskalaan adalah **keputusan desain terpisah** dari tying.[^hf-t5]

### 4.3 Mekanisme backward: dua jalur gradien

Karena $E$ dipakai dua kali, gradiennya dijumlahkan (prasyarat §1.5):

```mermaid
flowchart TB
    L["Loss cross-entropy"] --> DZ["Gradien logit: p_t - y_t"]
    DZ --> POUT["Jalur OUTPUT - dense: setiap baris i menerima (p_t,i - y_t,i) h_t"]
    DZ --> DH["Gradien hidden state: E transpose (p_t - y_t)"]
    DH --> BODY["Backprop melalui seluruh blok Transformer"]
    BODY --> PIN["Jalur INPUT - sparse: hanya baris token yang muncul di input, kontribusi s * delta_x"]
    POUT --> ACC["Akumulasi: dL/dE = kontribusi INPUT + kontribusi OUTPUT"]
    PIN --> ACC
    ACC --> UPD["Optimizer memperbarui SATU matriks E"]
    style ACC fill:#ffe9a8,stroke:#c9a227,stroke-width:2px
```

**Penjelasan diagram:** dari gradien logit $p_t - y_t$, aliran *bercabang*. Cabang langsung (jalur output) menyentuh **semua** $V$ baris karena $p_{t,i} > 0$ untuk setiap $i$ — bersifat *dense*. Cabang tidak langsung (jalur input) melewati seluruh badan Transformer dan hanya mendarat di baris token yang benar-benar muncul di input — bersifat *sparse*. Keduanya dijumlahkan sebelum satu langkah optimizer.

**Dinamika pelatihan yang dihasilkan:**

1. **Kata jarang terlatih lebih baik.** Token yang tidak pernah muncul di input tetap menerima sinyal dari jalur output: barisnya "didorong menjauh" dari hidden state konteks di mana ia bukan jawaban, dan "ditarik mendekati" hidden state saat ia menjadi target. Representasinya tidak lagi membeku di inisialisasi.
2. **Efek regularisasi.** Menyamakan $W_{\text{out}} = E$ memangkas ruang hipotesis secara struktural (dari $2Vd$ menjadi $Vd$ derajat kebebasan) — prior bahwa geometri input dan output harus sama.
3. **Karakter pembaruan.** Press & Wolf menganalisis aturan pembaruan dan menunjukkan embedding tied berevolusi **lebih mirip output embedding** daripada input embedding pada model untied — masuk akal karena jalur output memberi gradien dense ke semua baris setiap langkah.[^press-wolf-2017]

### 4.4 Implementasi praktis

**PyTorch murni (decoder-only mini):**

```python
import torch
import torch.nn as nn

class TinyTiedLM(nn.Module):
    def __init__(self, V: int, d: int, n_layers: int = 2, n_heads: int = 4):
        super().__init__()
        self.embed = nn.Embedding(V, d)
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=n_heads, batch_first=True)
        self.body = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.lm_head = nn.Linear(d, V, bias=False)
        self.lm_head.weight = self.embed.weight   # <-- WEIGHT TYING: satu Parameter

    def forward(self, ids):                        # ids: (B, T)
        x = self.embed(ids)                        # (B, T, d)
        # untuk LM autoregressive, berikan causal mask ke self.body
        h = self.body(x)                           # (B, T, d)
        return self.lm_head(h)                     # (B, T, V) = h @ E^T

# verifikasi identitas parameter:
# assert model.lm_head.weight is model.embed.weight
```

Baris kunci adalah `self.lm_head.weight = self.embed.weight`: kedua modul kini merujuk **objek `nn.Parameter` yang sama**, sehingga optimizer melihatnya sekali dan gradien dari kedua pemakaian terakumulasi otomatis oleh autograd.

**Hugging Face Transformers.** Framework menyediakan mekanisme deklaratif: flag konfigurasi `tie_word_embeddings` dan peta `_tied_weights_keys` yang menyatakan bobot mana diikat ke bobot mana; `tie_weights()` dipanggil saat inisialisasi/pemuatan dan setelah `resize_token_embeddings`.[^hf-gpt2] Contoh nyata:

| Model | Status tying | Detail terverifikasi |
|---|---|---|
| Transformer asli | Tied tiga arah | Satu matriks untuk dua embedding layer + pre-softmax transform; embedding dikali $\sqrt{d_{\text{model}}}$[^vaswani-2017] |
| GPT-2 | Tied | `GPT2Config.tie_word_embeddings = True` (default); head "tied to the input embeddings"[^hf-gpt2] |
| T5 | Tied tiga arah | `_tied_weights_keys` memetakan `encoder.embed_tokens.weight`, `decoder.embed_tokens.weight`, dan `lm_head.weight` ke `shared.weight`; `lm_head` berupa `nn.Linear(d_model, vocab, bias=False)`; opsi `scale_decoder_outputs` untuk penskalaan $d_{\text{model}}^{-0.5}$[^hf-t5] |
| Llama | **Untied** | `LlamaConfig.tie_word_embeddings = False` (default) — contoh keluarga model besar yang memilih kapasitas ekstra[^hf-llama] |

**Checkpoint.** Karena peta tying eksplisit, framework dapat memperlakukan bobot tied sebagai satu tensor saat menyimpan/memuat, menghindari duplikasi di checkpoint.[^hf-gpt2][^hf-t5]

### 4.5 Variasi desain dan batasan keras

- **Decoder-only tying**: $E_{\text{in}} \leftrightarrow W_{\text{out}}$ (GPT-2).
- **Three-way tying**: encoder embedding + decoder embedding + output (Transformer asli, T5) — *mensyaratkan vocabulary sumber dan target identik*, lazim dicapai dengan *shared byte-pair encoding*.[^vaswani-2017]
- **Partial tying**: pada encoder–decoder dengan vocabulary berbeda, encoder embedding **tidak dapat** di-tie ke output; yang masih bisa di-tie hanyalah decoder embedding ↔ output projection (keduanya di ruang target).
- **Batasan keras**: tying mustahil bila (a) ruang indeks berbeda (vocabulary beda, atau head klasifikasi label non-token), atau (b) dimensi berbeda ($d_{\text{encoder}} \neq d_{\text{decoder}}$ tanpa proyeksi). Varian berbasis proyeksi (menyisipkan transformasi kecil di antara kedua peran) dibahas sebagai kerangka loss oleh Inan et al.[^inan-2017]

### 4.6 Keunggulan, kerugian, dan asumsi

| Aspek | Uraian |
|---|---|
| **Asumsi inti** | Vocabulary dan dimensi sama untuk kedua peran; semantik "membaca token" dan "memprediksi token" dianggap kompatibel untuk diwakili satu geometri |
| **Keunggulan** | Parameter turun $Vd$; memori bobot + optimizer + gradien turun; regularisasi struktural; kata jarang terlatih dense; satu ruang semantik konsisten; checkpoint lebih kecil |
| **Kerugian** | Kapasitas berkurang (satu matriks harus memenuhi dua peran yang tekanannya bisa berbeda); konflik gradien antar peran; pada model sangat besar + data sangat banyak, fleksibilitas untied dapat lebih bernilai (mis. pilihan Llama)[^hf-llama] |
| **Tidak berubah** | FLOPs forward (proyeksi $V \times d$ tetap dilakukan); dimensi arsitektur lain |

**Pertimbangan teoretis (kapasitas head output).** Yang et al. memformulasikan language modeling sebagai faktorisasi matriks dan menunjukkan ekspresivitas model berbasis softmax dibatasi *softmax bottleneck*: matriks log-probabilitas yang dapat direalisasikan ber-rank rendah (terkait $d$), sehingga sulit merepresentasikan distribusi bahasa yang sangat kontekstual.[^yang-2018] Perlu presisi: bottleneck ini berlaku untuk proyeksi linear berdimensi $d$ **baik tied maupun untied**; tying menambahkan *kendala ekstra* (vektor kelas = vektor input), bukan penyebab bottleneck itu sendiri. Diskusi tying vs untied pada model besar sebaiknya ditempatkan dalam konteks trade-off kapasitas ini.

**Interaksi dengan teknik lain.** Dropout pada embedding, label smoothing, dan weight decay tetap berlaku normal; weight decay pada matriks tied diterapkan sekali (satu parameter). Press & Wolf juga mengusulkan metode regularisasi khusus untuk output embedding sebagai pelengkap tying.[^press-wolf-2017]

### 4.7_use cases

Model bahasa kecil untuk perangkat tepi; NMT dengan shared BPE (penghematan hingga model menyusut ke kurang dari setengah ukuran tanpa penurunan kualitas[^press-wolf-2017]); pretraining model menengah dengan data terbatas (efek regularisasi); dan fine-tuning domain spesifik di mana vocabulary jarang harus tetap terlatih.

## 5. Formulasi Matematika (Mathematical Formulations and Equations)

### Tabel simbol master

| Simbol | Makna | Bentuk/tipe |
|---|---|---|
| $V$ | Ukuran vocabulary | skalar integer |
| $d$ | Dimensi model ($d_{\text{model}}$) | skalar integer |
| $T$ | Jumlah posisi prediksi dalam urutan | skalar integer |
| $E$ | Matriks embedding bersama (tied) | $\mathbb{R}^{V \times d}$ |
| $e_i$ | Baris ke-$i$ dari $E$ (vektor token $i$) | $\mathbb{R}^{d}$ |
| $w_t$ | Indeks token input pada posisi $t$ | integer $\in \{1..V\}$ |
| $u_{w}$ | One-hot vector token $w$ | $\mathbb{R}^{V}$ |
| $x_t^{(0)}, x_t$ | Embedding input sebelum/sesudah penskalaan | $\mathbb{R}^{d}$ |
| $s$ | Faktor skala input ($\sqrt{d}$ gaya Vaswani, atau $1$) | skalar positif |
| $h_t$ | Hidden state akhir posisi $t$ | $\mathbb{R}^{d}$ |
| $W_{\text{out}}, b$ | Matriks proyeksi output dan bias (untied) | $\mathbb{R}^{V \times d}, \mathbb{R}^{V}$ |
| $z_t$ | Vektor logits posisi $t$ | $\mathbb{R}^{V}$ |
| $p_t$ | Distribusi softmax posisi $t$ | $\mathbb{R}^{V}$, $p_{t,i}>0$, $\sum_i p_{t,i}=1$ |
| $y_t$ | One-hot target posisi $t$ | $\mathbb{R}^{V}$ |
| $\mathcal{L}$ | Rata-rata cross-entropy per token | skalar |
| $\delta_{z_t}, \delta_{x_t}$ | Gradien $\partial \mathcal{L}/\partial z_t$, $\partial \mathcal{L}/\partial x_t$ | $\mathbb{R}^{V}, \mathbb{R}^{d}$ |
| $\eta$ | Learning rate | skalar positif |
| $P_{\text{body}}$ | Jumlah parameter di luar embedding/head | skalar integer |
| $b_w$ | Byte per parameter bobot (4 untuk fp32) | skalar |
| $n_{\text{opt}}$ | Jumlah state optimizer per parameter (Adam: 2) | skalar |


### P1 — Embedding lookup sebagai proyeksi one-hot

$$
x_t^{(0)} \;=\; E^\top u_{w_t} \;=\; e_{w_t} \tag{P1}
$$

- **Dibaca:** "x-t nol sama dengan E transpose kali u indeks w-t, yaitu baris ke-w-t dari E."
- **Simbol:** $E^\top$ = transpose matriks embedding ($d \times V$); $u_{w_t}$ = one-hot token input; $e_{w_t}$ = baris terpilih; $x_t^{(0)}$ = embedding mentah.
- **Relasi matematis:** perkalian dengan one-hot menyeleksi kolom $E^\top$ = baris $E$; identitas ini menjembatani implementasi lookup (indeks) dan matematika (proyeksi linear).
- **Intuisi:** "membaca token" = mengambil titik representasinya di ruang $\mathbb{R}^d$.
- **Asumsi:** $w_t \in \{1..V\}$; $E$ terdefinisi penuh.
- **Peran:** establishing bahwa peran input adalah operasi linear terhadap $E$ — dasar akumulasi gradien tying.

### P2 — Penskalaan input gaya Transformer asli

$$
x_t \;=\; s \cdot x_t^{(0)}, \qquad s = \sqrt{d_{\text{model}}} \;\; \text{(Vaswani et al.)} \;\; \text{atau} \;\; s = 1 \tag{P2}
$$

- **Dibaca:** "x-t sama dengan s kali embedding mentah; s adalah akar d-model atau satu."
- **Simbol:** $s$ = faktor skala; $d_{\text{model}}$ = dimensi model; sisanya per P1.
- **Relasi:** penskalaan linear hanya pada jalur input; jalur output (P3) memakai $E$ tanpa $s$.
- **Intuisi:** menyamakan orde amplitudo embedding token dengan positional encoding sebelum dijumlahkan (interpretasi umum; papernya hanya menyatakan pengaliannya).[^vaswani-2017]
- **Asumsi:** dipakai bila arsitektur menentukan demikian; bukan keharusan matematis tying.
- **Peran:** menunjukkan tying dan penskalaan adalah dua keputusan orthogonal; sumber banyak bug implementasi.

### P3 — Logits dengan bobot tied

$$
z_t \;=\; W_{\text{out}}\, h_t + b \;\;\xrightarrow{\;\text{tying: } W_{\text{out}} = E,\; b = 0\;}\;\; z_t = E\, h_t, \qquad z_{t,i} = e_i^\top h_t \tag{P3}
$$

- **Dibaca:** "z-t sama dengan W-out kali h-t plus b; dengan tying, W-out diganti E dan b nol, sehingga z-t sama dengan E kali h-t; komponen ke-i adalah dot product e-i dan h-t."
- **Simbol:** $W_{\text{out}}$ = matriks head untied; $b$ = bias head; $h_t$ = hidden state akhir; $z_{t,i}$ = logit token $i$.
- **Relasi:** tying adalah *kendala identitas* $W_{\text{out}} = E$ pada keluarga model untied — bukan arsitektur baru, melainkan pembatasan parameter.
- **Intuisi:** skor tiap kandidat token = seberapa "searah" hidden state dengan vektor token tersebut.
- **Asumsi:** vocabulary head = vocabulary input; $b=0$ adalah konvensi umum (GPT-2, T5), bukan syarat tying.
- **Peran:** persamaan sentral topik ini — mendefinisikan peran kedua dari $E$.

### P4 — Softmax

$$
p_{t,i} \;=\; \frac{\exp(z_{t,i})}{\sum_{j=1}^{V} \exp(z_{t,j})} \tag{P4}
$$

- **Dibaca:** "p-t-i sama dengan eksponensial logit token i dibagi jumlah eksponensial seluruh logit."
- **Simbol:** $\exp$ = fungsi eksponensial natural; $j$ = indeks penjumlahan atas seluruh vocabulary.
- **Relasi:** memetakan $\mathbb{R}^V \to$ simpleks probabilitas; monoton terhadap logit; invarian terhadap pergeseran konstanta semua logit.
- **Intuisi:** mengubah skor menjadi peluang yang saling berkompetisi; menaikkan satu peluang menurunkan yang lain.
- **Asumsi:** semua logit finit; $V \geq 2$.
- **Peran:** menghubungkan geometri (P3) ke distribusi prediksi; sumber gradien dense ke semua baris $E$.

### P5 — Cross-entropy loss dan perplexity

$$
\mathcal{L} \;=\; -\frac{1}{T} \sum_{t=1}^{T} \log p_{t,\,y_t}, \qquad \mathrm{PPL} = \exp(\mathcal{L}) \tag{P5}
$$

- **Dibaca:** "L sama dengan negatif rata-rata log peluang token target di setiap posisi; perplexity adalah eksponensial dari L."
- **Simbol:** $T$ = jumlah posisi; $p_{t,y_t}$ = peluang token benar pada posisi $t$ (indeks $y_t$ = ID target); $\log$ = natural.
- **Relasi:** $\mathcal{L}$ menurun ketika model memberi peluang besar ke token benar; PPL dapat dibaca sebagai "jumlah kandidat efektif yang membingungkan model".
- **Intuisi:** menghukum keyakinan yang salah secara logaritmik; peluang target mendekati 0 membuat loss meledak.
- **Asumsi:** target one-hot (tanpa label smoothing); $p_{t,y_t} > 0$ dijamin softmax.
- **Peran:** objektif yang diperbaiki tying dalam laporan empiris (perplexity turun signifikan).[^press-wolf-2017]

### P6 — Gradien softmax + cross-entropy terhadap logits

$$
\delta_{z_t} \;\equiv\; \frac{\partial \mathcal{L}}{\partial z_t} \;=\; \frac{1}{T}\left(p_t - y_t\right) \tag{P6}
$$

- **Dibaca:** "gradien loss terhadap logit posisi t adalah satu per T kali selisih distribusi prediksi dan one-hot target."
- **Simbol:** $p_t$ = vektor softmax; $y_t$ = one-hot target; $1/T$ berasal dari rata-rata P5.
- **Relasi:** hasil klasik komposisi softmax–CE; komponen target bernilai $\frac{1}{T}(p_{t,y_t}-1) < 0$, komponen lain $\frac{1}{T} p_{t,i} > 0$.
- **Intuisi:** "naikkan logit target, turunkan logit lainnya, sebanding kesalahan peluangnya." Inilah asal sinyal *push–pull* pada baris $E$.
- **Asumsi:** P4–P5 persis seperti ditulis (tanpa smoothing/temperature); diferensiabilitas penuh.
- **Peran:** titik cabang dua jalur gradien tying (lihat diagram 4.3).

### P7 — Gradien jalur output terhadap matriks tied

$$
\left(\frac{\partial \mathcal{L}}{\partial E}\right)_{\!\text{out}} \;=\; \sum_{t=1}^{T} \delta_{z_t}\, h_t^\top \;=\; \frac{1}{T}\sum_{t=1}^{T} \left(p_t - y_t\right) h_t^\top \tag{P7}
$$

- **Dibaca:** "kontribusi output pada gradien E adalah jumlah over posisi dari outer product gradien logit dan transpose hidden state."
- **Simbol:** outer product $\delta_{z_t} h_t^\top$ menghasilkan matriks $V \times d$; baris ke-$i$ adalah $\delta_{z_{t,i}} h_t$.
- **Relasi:** turunan langsung P3 ($z_t = E h_t$) terhadap $E$ dengan $h_t$ dianggap konstan pada jalur ini.
- **Intuisi:** baris token target bergerak **mendekati** $h_t$ (gradien negatif searah $h_t$), baris non-target **menjauh** — setiap posisi, semua baris tersentuh (*dense*).
- **Asumsi:** $h_t$ diperlakukan sebagai variabel antara; kontribusi melalui $h_t$ dihitung terpisah (jalur input).
- **Peran:** menjelaskan mengapa tying melatih kata jarang dan mengapa dinamika tied mirip output embedding.[^press-wolf-2017]

### P8 — Akumulasi gradien total (esensi matematis tying)

$$
\frac{\partial \mathcal{L}}{\partial E} \;=\; \underbrace{\left(\frac{\partial \mathcal{L}}{\partial E}\right)_{\!\text{in}}}_{\text{sparse}} + \underbrace{\left(\frac{\partial \mathcal{L}}{\partial E}\right)_{\!\text{out}}}_{\text{dense}}, \qquad \left(\frac{\partial \mathcal{L}}{\partial E}\right)_{\!\text{in}}\![i,:] \;=\; s \sum_{t:\, w_t = i} \delta_{x_t}^{\top} \tag{P8}
$$

- **Dibaca:** "gradien total terhadap E adalah kontribusi input plus kontribusi output; baris ke-i kontribusi input adalah s kali jumlah gradien embedding-x pada posisi tempat token i muncul."
- **Simbol:** $\delta_{x_t} = \partial\mathcal{L}/\partial x_t$ = gradien yang tiba dari backprop melalui badan Transformer; $[i,:]$ = baris ke-$i$; $s$ dari P2.
- **Relasi:** konsekuensi aturan rantai multivariat untuk parameter yang dipakai dua kali (§1.5); faktor $s$ muncul karena $x_t = s\,e_{w_t}$.
- **Intuisi:** satu matriks "mendengar" dua guru sekaligus: guru konteks (melalui badan model) dan guru klasifikasi (melalui softmax). Untuk three-way tying, jumlahkan tiga kontribusi (encoder-in, decoder-in, out).
- **Asumsi:** arsitektur terdiferensiasi (hampir di mana-mana); tying aktif selama backward.
- **Peran:** persamaan yang membedakan tying dari sekadar inisialisasi bersama; dasar seluruh analisis dinamika.

### P9 — Penghematan parameter dan memori

$$
P_{\text{untied}} = P_{\text{body}} + 2Vd, \quad P_{\text{tied}} = P_{\text{body}} + Vd, \quad \Delta P = Vd; \qquad \Delta M \;=\; Vd \cdot b_w \cdot (1 + n_{\text{opt}}) \tag{P9}
$$

- **Dibaca:** "parameter untied sama dengan parameter badan plus dua V-d; tied plus satu V-d; selisihnya V-d. Penghematan memori adalah V-d kali byte per bobot kali satu plus jumlah state optimizer."
- **Simbol:** $P_{\text{body}}$ = parameter selain dua matriks besar; $b_w$ = byte/bobot; $n_{\text{opt}}$ = state optimizer per bobot (Adam = 2). Gradien sementara dapat menambah 1 lagi.
- **Relasi:** linear terhadap $V$ dan $d$; fraksi penghematan membesar bila $Vd$ dominan atas $P_{\text{body}}$ (model kecil, vocabulary besar).
- **Intuisi:** tying menghapus satu matriks raksasa beserta "ekosistem" memorinya.
- **Asumsi:** head tanpa bias (atau bias diabaikan, $V \ll Vd$); tidak ada matriks tied tambahan; presisi seragam.
- **Peran:** kuantifikasi manfaat efisiensi; dipakai pada semua contoh numerik.

### P10 — Interpretasi geometris logits

$$
z_{t,i} \;=\; e_i^\top h_t \;=\; \lVert e_i \rVert \, \lVert h_t \rVert \cos\theta_{t,i} \tag{P10}
$$

- **Dibaca:** "logit token i adalah dot product e-i dan h-t, sama dengan hasil kali norma keduanya kali kosinus sudut di antaranya."
- **Simbol:** $\lVert \cdot \rVert$ = norma Euclidean; $\theta_{t,i}$ = sudut antara $e_i$ dan $h_t$.
- **Relasi:** identitas dot product; logit besar bila vektor token searah hidden state dan/atau normanya besar.
- **Intuisi:** tying memaksa satu ruang semantik: "makna saat membaca" dan "arah prediksi" adalah vektor yang sama; kemiripan kosinus menjadi bahasa bersama input–output.
- **Asumsi:** tied, $b=0$; tanpa temperature.
- **Peran:** menjelaskan manfaat konsistensi semantik dan sekaligus kendalanya (norma dan arah harus melayani dua peran).

---

## 6. Diagram dan Penjelasan Visual (Diagrams and Visual Explanations)

Diagram aliran forward (4.1) dan aliran gradien (4.3) telah disajikan beserta penjelasannya. Diagram berikut membandingkan struktur parameter kedua rezim:

```mermaid
flowchart LR
    subgraph U["TANPA tying - untied"]
        direction TB
        EI["E_in: V x d - parameter #1"] --> TU["Badan Transformer"]
        TU --> WO["W_out: V x d - parameter #2 (+ bias opsional)"]
    end
    subgraph T["DENGAN tying - tied"]
        direction TB
        ET["E: V x d - SATU parameter"] --> TT["Badan Transformer"]
        TT --> ZO["Proyeksi logits memakai E yang sama"]
        ET --> ZO
    end
```

**Penjelasan:** pada subgraph kiri, dua kotak parameter berbeda diisi dan dilatih independen. Pada subgraph kanan, hanya ada satu kotak parameter $E$ dengan dua anak panah keluar — identitas fisik yang sama. Perbedaan topologi graph inilah (bukan perbedaan nilai awal) yang menghasilkan akumulasi gradien P8.

Ilustrasi tekstual "satu matriks, dua cara baca":

```text
            E  (V baris × d kolom)
            ┌─────────────────────────┐
  token i → │ e_i  = ( ..., ..., ... )│ ── Peran INPUT : salin baris ke-i
            │ ...                     │     x = e_{w_t}          (sparse)
            │ e_j                     │ ── Peran OUTPUT: dot product SEMUA baris
            └─────────────────────────┘     z_i = e_i · h        (dense, V kali)
```

---

## 7. Contoh Numerik dan Ilustrasi Praktis (Numerical Examples and Practical Illustrations)

### 7.1 Setup: "Transformer mini" yang dapat dihitung tangan

Agar seluruh rantai dapat direproduksi, badan Transformer diganti **satu lapisan tanh** (surrogate). Struktur dua-jalur gradiennya identik dengan Transformer penuh; hanya $\delta_{x_t}$ yang di model nyata mengalir melalui attention/FFN.

- Vocabulary: `["kucing", "makan", "ikan", "tidur"]`, $V = 4$, $d = 2$, indeks 0-based.
- $E = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \\ 0 & -1 \end{pmatrix}$, $W = \begin{pmatrix} 0.5 & -0.2 \\ 0.3 & 0.8 \end{pmatrix}$ (bobot badan, tetap untuk contoh ini).
- Input: satu token "kucing" ($w=0$); target prediksi: "ikan" (indeks 2). Satu posisi prediksi ($T=1$, sehingga faktor $1/T = 1$). Skala $s = \sqrt{2} \approx 1.414214$ (gaya Vaswani). Badan surrogate: $h = \tanh(W x)$.

**Langkah forward:**

| Langkah | Perhitungan | Hasil (6 desimal) |
|---|---|---|
| 1. Lookup + skala (P1–P2) | $x = \sqrt{2}\,(1, 0)$ | $(1.414214,\; 0)$ |
| 2. Pra-aktivasi badan | $u = Wx = (0.5 \cdot 1.414214,\; 0.3 \cdot 1.414214)$ | $(0.707107,\; 0.424264)$ |
| 3. Hidden state | $h = \tanh(u)$ | $(0.608859,\; 0.400517)$ |
| 4. Logits tied (P3) | $z = Eh$: $z_1{=}0.608859$, $z_2{=}0.400517$, $z_3{=}0.608859{+}0.400517$, $z_4{=}{-}0.400517$ | $(0.608859,\; 0.400517,\; 1.009376,\; -0.400517)$ |
| 5. Eksponensial (P4) | $\exp(z)$ | $(1.838333,\; 1.492596,\; 2.743888,\; 0.669974)$ |
| 6. Normalisasi | $\sum \exp = 6.744791$; $p = \exp(z)/6.744791$ | $p = (0.272556,\; 0.221296,\; 0.406816,\; 0.099332)$ |
| 7. Loss (P5) | $\mathcal{L} = -\ln 0.406816$ | $0.899395$; $\mathrm{PPL} = e^{\mathcal{L}} = 2.458114$ |

**Interpretasi:** model memberi peluang $40.7\%$ pada "ikan" — benar sebagai kandidat teratas, tetapi masih ragu; $\mathrm{PPL} \approx 2.46$ berarti "kebingungan setara $\sim 2.5$ kandidat".

### 7.2 Backward dua jalur + satu langkah SGD

**Jalur OUTPUT (P6–P7):**

$$
\delta_z = p - y = (0.272556,\; 0.221296,\; -0.593184,\; 0.099332)
$$

Kontribusi ke $E$ adalah outer product $\delta_z h^\top$ (baris ke-$i$ = $\delta_{z,i}\, h$):

| Baris token | $\delta_{z,i}$ | $\delta_{z,i}\, h$ |
|---|---|---|
| kucing | $0.272556$ | $(0.165948,\; 0.109163)$ |
| makan | $0.221296$ | $(0.134738,\; 0.088633)$ |
| ikan (target) | $-0.593184$ | $(-0.361166,\; -0.237580)$ |
| tidur | $0.099332$ | $(0.060479,\; 0.039784)$ |

**Jalur INPUT (melalui badan surrogate):**

1. $\delta_h = E^\top \delta_z = (-0.320628,\; -0.471220)$
2. Turunan tanh: $\delta_u = (1 - h^2) \odot \delta_h = (-0.201768,\; -0.395630)$ — *perhatikan urutan: turunan tanh diterapkan sebelum $W^\top$*
3. $\delta_x = W^\top \delta_u = (-0.219573,\; -0.276150)$
4. Kontribusi ke baris "kucing" (P8): $s\,\delta_x = \sqrt{2}\,\delta_x = (-0.310523,\; -0.390536)$

**Akumulasi (P8) dan pembaruan SGD** $\;E \leftarrow E - \eta\, \partial\mathcal{L}/\partial E$, $\eta = 0.1$:

| Baris | Gradien INPUT | Gradien OUTPUT | Gradien total | $E$ baru |
|---|---|---|---|---|
| kucing | $(-0.310523, -0.390536)$ | $(0.165948, 0.109163)$ | $(-0.144575, -0.281372)$ | $(1.014457,\; 0.028137)$ |
| makan | $(0, 0)$ | $(0.134738, 0.088633)$ | $(0.134738, 0.088633)$ | $(-0.013474,\; 0.991137)$ |
| ikan | $(0, 0)$ | $(-0.361166, -0.237580)$ | $(-0.361166, -0.237580)$ | $(1.036117,\; 1.023758)$ |
| tidur | $(0, 0)$ | $(0.060479, 0.039784)$ | $(0.060479, 0.039784)$ | $(-0.006048,\; -1.003978)$ |

**Verifikasi independen.** Gradien analitik di atas dibandingkan dengan *finite difference* $\frac{\mathcal{L}(E_{ij}+\varepsilon) - \mathcal{L}(E_{ij}-\varepsilon)}{2\varepsilon}$, $\varepsilon = 10^{-6}$, untuk seluruh 8 elemen: galat maksimum $1.5 \times 10^{-10}$. Rumus P8 terkonfirmasi numerik.

**Interpretasi hasil:**

- Baris target "ikan" bergerak **mendekati** $h$: dengan $h$ dianggap tetap, logit "ikan" naik dari $1.009376 \to 1.040881$; kosinus $(e_{\text{ikan}}, h)$ naik $0.979355 \to 0.980550$.
- Baris "makan" dan "tidur" — **tidak muncul di input, bukan target** — tetap berubah (didorong menjauh dari $h$). Inilah pelatihan *dense* ala jalur output: kata yang tak terlihat hari ini pun belajar.
- Baris "kucing" menerima **kedua** sinyal; totalnya adalah kompromi dua peran — ilustrasi konkret potensi konflik gradien.

**Kode reproduksi (ringkas):**

```python
import numpy as np
E = np.array([[1.,0.],[0.,1.],[1.,1.],[0.,-1.]]); W = np.array([[.5,-.2],[.3,.8]])
s = np.sqrt(2.); w, tgt = 0, 2
def loss(E):
    h = np.tanh(W @ (s*E[w])); z = E @ h
    p = np.exp(z - z.max()); p /= p.sum()
    return -np.log(p[tgt]), p, h
L, p, h = loss(E); dz = p.copy(); dz[tgt] -= 1
dE = np.outer(dz, h)                      # jalur output
dh = E.T @ dz; dx = W.T @ ((1-h**2)*dh)   # jalur input (urutan benar!)
dE[w] += s*dx
eps = 1e-6
num = np.zeros_like(E)
for i in range(4):
    for j in range(2):
        A, B = E.copy(), E.copy(); A[i,j]+=eps; B[i,j]-=eps
        num[i,j] = (loss(A)[0]-loss(B)[0])/(2*eps)
print(np.abs(dE-num).max())               # ~1.5e-10
```

### 7.3 Penghematan parameter nyata: GPT-2 small

Konfigurasi terverifikasi: $V = 50{,}257$, $d = 768$, 12 blok, konteks 1024, `tie_word_embeddings=True`.[^hf-gpt2] Perhitungan transparan (setiap blok: attention $4d^2 + 4d$; MLP $8d^2 + 5d$; dua LayerNorm $4d$):

| Komponen | Rumus | Parameter |
|---|---|---|
| Token embedding `wte` (tied ke `lm_head`) | $50257 \times 768$ | $38{,}597{,}376$ |
| Position embedding `wpe` | $1024 \times 768$ | $786{,}432$ |
| 12 × blok Transformer | $12 \times 7{,}087{,}872$ | $85{,}054{,}464$ |
| LayerNorm akhir | $2 \times 768$ | $1{,}536$ |
| **Total (tied)** | | **$124{,}439{,}808$** |
| Tambahan bila untied (`lm_head.weight`) | $+\,50257 \times 768$ | $+\,38{,}597{,}376$ |
| **Total (untied)** | | **$163{,}037{,}184$** |

- Satu matriks embedding = $31.02\%$ dari model tied; tying memangkas $23.67\%$ parameter dibanding untied.
- Memori bobot fp32 yang dihemat: $38{,}597{,}376 \times 4 = 154{,}389{,}504$ byte $\approx 154.4$ MB ($147.2$ MiB).
- Dengan Adam ($m, v$ fp32), penghematan pelatihan (bobot + 2 state, P9): $\approx 463.2$ MB — belum termasuk gradien.

### 7.4 Dua skala pembanding

**Transformer base (tiga arah).** $V \approx 37{,}000$ (shared BPE), $d = 512$: satu matriks $= 18{,}944{,}000$ parameter. Tanpa tying, tiga matriks membutuhkan $56{,}832{,}000$; dengan tying hanya $18{,}944{,}000$ — hemat $37{,}888{,}000$ parameter, sangat besar dibanding total model base yang dilaporkan $\approx 65$ juta (Table 3 paper).[^vaswani-2017]

**Vocabulary modern besar.** $V = 128{,}000$, $d = 4096$: satu matriks $= 524{,}288{,}000$ parameter $\approx 1.05$ GB dalam fp16. Dua matriks untied $\approx 2.10$ GB; state Adam fp32 untuk satu matriks saja $\approx 4.19$ GB. Ini menjelaskan mengapa keputusan tied vs untied tetap relevan secara ekonomi pada LLM — dan mengapa sebagian keluarga model besar (mis. Llama, default untied[^hf-llama]) memilih menukar memori dengan kapasitas.

---

## 8. Ringkasan dan Poin Kunci (Summary and Key Takeaways)

1. **Definisi:** weight tying = satu matriks $E \in \mathbb{R}^{V \times d}$ berperan ganda sebagai input embedding (lookup baris) dan output projection (logits $z_t = E h_t$). Identitas parameter, bukan salinan inisialisasi.
2. **Masalah yang dipecahkan:** duplikasi $2Vd$ parameter, embedding kata jarang yang jarang terlatih, dan dua ruang semantik yang tidak tersinkron.
3. **Mekanisme inti:** gradien terakumulasi dari dua jalur — *dense* dari softmax (semua baris, setiap langkah, P7) dan *sparse* dari lookup input (P8). Ini sekaligus sumber regularisasi dan pelatihan kata jarang.
4. **Koneksi antar konsep:** P1 (lookup linear) + P3 (proyeksi) menciptakan node bercabang; §1.5 (chain rule) → P8 (akumulasi); P6 (push–pull) → dinamika "tied berevolusi seperti output embedding"[^press-wolf-2017]; P9 → efisiensi; P10 → konsistensi geometri.
5. **Penskalaan $\sqrt{d}$ adalah keputusan terpisah** dari tying (input saja pada Transformer asli; GPT-2 tanpa skala; T5 menyediakan opsi skala keluaran decoder).[^vaswani-2017][^hf-gpt2][^hf-t5]
6. **Syarat keras:** vocabulary dan dimensi sama. Encoder–decoder dengan vocabulary berbeda hanya dapat men-tie sisi decoder; shared BPE membuka tying tiga arah.
7. **Trade-off:** kapasitas berkurang; model besar berdata masif dapat memilih untied (Llama). Softmax bottleneck adalah batas kapasitas head output yang berlaku tied maupun untied — jangan dicampuradukkan sebagai "akibat tying".[^yang-2018][^hf-llama]
8. **Bukti:** perplexity turun signifikan; model NMT dapat menyusut ke kurang dari setengah ukuran tanpa penurunan performa[^press-wolf-2017]; diadopsi Transformer asli dan GPT-2.[^vaswani-2017][^hf-gpt2]

---

## 9. Kartu Referensi Cepat (Quick Reference Card / Cheatsheet)

> [!tip] Cheatsheet
> Dirancang dapat dipakai tanpa membaca ulang seluruh materi.

**Definisi kilat**

| Istilah | Inti |
|---|---|
| Weight tying | $W_{\text{out}} = E$: satu parameter, dua peran (input lookup & logits) |
| Output embedding | Nama lain matriks pre-softmax; valid sebagai word embedding |
| Three-way tying | Encoder emb = decoder emb = output (butuh shared vocabulary) |
| Dense vs sparse gradient | Jalur output menyentuh semua baris; jalur input hanya token yang muncul |

**Persamaan esensial**

| # | Persamaan | Fungsi |
|---|---|---|
| 1 | $x_t = s\,e_{w_t}$, $s \in \{1, \sqrt{d}\}$ | Input (lookup + skala opsional) |
| 2 | $z_t = E h_t$; $z_{t,i} = e_i^\top h_t = \lVert e_i\rVert \lVert h_t\rVert \cos\theta$ | Logits tied & geometri |
| 3 | $p_{t,i} = e^{z_{t,i}} / \sum_j e^{z_{t,j}}$; $\mathcal{L} = -\frac{1}{T}\sum_t \log p_{t,y_t}$ | Softmax & loss |
| 4 | $\partial\mathcal{L}/\partial z_t = \frac{1}{T}(p_t - y_t)$ | Gradien logit |
| 5 | $\partial\mathcal{L}/\partial E = \big[s\sum_{t:w_t=i}\delta_{x_t}\big]_{\text{baris }i} + \frac{1}{T}\sum_t (p_t - y_t) h_t^\top$ | Akumulasi dua jalur |
| 6 | $\Delta P = Vd$; $\Delta M = Vd \cdot b_w (1 + n_{\text{opt}})$ | Hemat parameter & memori |

**Simbol:** $V$ vocab; $d$ dimensi model; $E$ matriks bersama; $e_i$ baris token; $h_t$ hidden state; $z_t$ logits; $p_t$ peluang; $y_t$ one-hot target; $T$ panjang; $\eta$ learning rate; $s$ skala input; $b_w$ byte/bobot; $n_{\text{opt}}$ state Adam = 2.

**Resep implementasi (PyTorch)**

```python
lm_head = nn.Linear(d, V, bias=False)
lm_head.weight = embed.weight        # tying
assert lm_head.weight is embed.weight
# HF: config.tie_word_embeddings = True; framework memanggil tie_weights()
# setelah resize_token_embeddings, tying perlu diterapkan ulang (HF otomatis)
```

**Parameter konfigurasi yang umum**

| Parameter | Fungsi |
|---|---|
| `tie_word_embeddings` | Saklar tying (GPT-2 default `True`; Llama default `False`) |
| `_tied_weights_keys` / `tied_weights_keys` | Peta bobot mana diikat ke mana (mis. T5: tiga entri → `shared.weight`) |
| `vocab_size`, `d_model`/`n_embd`/`hidden_size` | Menentukan $V$, $d$ → besar penghematan $Vd$ |
| `initializer_range` | Std inisialisasi (GPT-2: 0.02) — relevan dengan skala logit awal |
| `scale_decoder_outputs` (T5) | Opsi mengalikan $h$ dengan $d^{-0.5}$ sebelum head |

**Aturan keputusan:** vocabulary & $d$ sama → tying layak; model kecil/data terbatas → hampir selalu untung; model sangat besar + data masif → evaluasi tied vs untied; vocabulary encoder ≠ decoder → tie sisi decoder saja; head klasifikasi non-token → tidak relevan.

**Jebakan umum:** menyalin bobot ≠ tying; skala $\sqrt{d}$ jangan diterapkan dua kali (input dan head); bias head tidak ikut di-tie; lupa re-tie setelah resize vocabulary; mengira tying mengurangi FLOPs forward (tidak).

---

## 10. Evaluasi Pemahaman (Knowledge Assessment)

> [!question] Kerjakan dahulu sebelum membuka Bagian 11.

**Q1 (Konseptual).** Jelaskan **dua mekanisme berbeda** yang membuat weight tying dapat menurunkan perplexity sekaligus menyusutkan model. Mengapa kedua mekanisme itu tidak saling menggantikan (mis. mengapa sekadar "mengurangi $d$" tidak menghasilkan efek yang sama)?

**Q2 (Analitis).** Pada model tied, sebuah token langka **tidak muncul di input** batch dan **bukan target** pada posisi mana pun. Apakah baris embedding-nya menerima gradien? Turunkan jawabannya dari P6–P8 dan sebutkan arah pergerakan baris tersebut relatif terhadap hidden state $h_t$.

**Q3 (Numerik).** Model decoder-only dengan $V = 32{,}000$, $d = 1024$, head tanpa bias. (a) Berapa parameter yang dihemat tying? (b) Berapa byte memori **bobot fp32** yang dihemat? (c) Berapa total penghematan memori pelatihan bila Adam menyimpan $m$ dan $v$ dalam fp32 (abaikan gradien)? Nyatakan dalam byte dan MiB ($1\,\text{MiB} = 2^{20}$ byte).

**Q4 (Numerik).** Diberikan $E = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{pmatrix}$, $h = (0.4,\; -0.2)$, target = token ke-1 (baris pertama), $T=1$, $s$ tidak relevan (h sudah diberikan). Hitung: (a) logits $z = Eh$; (b) distribusi softmax $p$; (c) loss $\mathcal{L}$; (d) gradien jalur output untuk **baris target**, dan jelaskan arah pembaruannya terhadap $h$.

**Q5 (Analisis desain).** Anda merancang Transformer encoder–decoder untuk terjemahan EN→DE. (a) Jika vocabulary sumber dan target **berbeda**, bagian mana yang boleh dan tidak boleh di-tie? (b) Bagaimana shared BPE mengubah jawaban (a)? (c) Mengapa penskalaan $\sqrt{d}$ pada embedding input perlu dipikirkan ulang ketika matriks yang sama dipakai untuk logits — dan sebutkan satu contoh mekanisme penskalaan nyata pada implementasi yang terverifikasi?

---

## 11. Jawaban dan Pembahasan Evaluasi (Assessment Answers and Explanations)

**A1.** Mekanisme pertama adalah **efisiensi/regularisasi struktural**: jumlah derajat kebebasan turun $Vd$ (P9), memangkas ruang hipotesis sehingga model lebih sulit overfit — inilah penurunan ukuran model. Mekanisme kedua adalah **perbaikan dinamika pelatihan**: jalur output memberi gradien dense ke semua baris setiap langkah (P7), sehingga token jarang tetap belajar dan geometri input–output menjadi konsisten (P10); Press & Wolf menunjukkan tied embedding berevolusi mirip output embedding dan perplexity turun signifikan.[^press-wolf-2017] Mengurangi $d$ hanya melakukan mekanisme pertama secara kasar — ia justru **menurunkan kapasitas** semua komponen dan tidak menciptakan aliran gradien dense ke embedding input, sehingga mekanisme kedua tidak muncul. Keduanya juga terukur berbeda: penghematan parameter bersifat aritmetika (P9), sedangkan perbaikan generalisasi bersifat statistik/dinamis.

**A2.** **Ya, tetap menerima gradien.** Dari P6, komponen logit token non-target adalah $\delta_{z_{t,i}} = \frac{1}{T} p_{t,i} > 0$ (softmax selalu memberi peluang positif). Dari P7, kontribusi baris ke-$i$ adalah $\frac{1}{T}\sum_t p_{t,i}\, h_t^\top \neq 0$. Jalur input (P8) memang nol untuk token ini, tetapi total = nol + kontribusi output $\neq 0$. Karena langkah SGD adalah $e_i \leftarrow e_i - \eta\, p_{t,i} h_t$, baris bergerak **menjauh dari $h_t$** (arah $-h_t$): model menurunkan logit token yang bukan jawaban pada konteks tersebut. Contoh numerik §7.2 memperlihatkan ini pada baris "makan": gradien $(0.134738, 0.088633)$ despite tidak muncul di input. Inilah alasan kata jarang tidak "membeku" pada model tied.

**A3.** (a) $\Delta P = Vd = 32{,}000 \times 1024 = 32{,}768{,}000$ parameter.
(b) Bobot fp32: $32{,}768{,}000 \times 4 = 131{,}072{,}000$ byte $= 131{,}072{,}000 / 2^{20} = \mathbf{125\ MiB}$ ($\approx 131.1$ MB).
(c) Adam menambah 2 state per bobot (P9, $n_{\text{opt}} = 2$): total $= 131{,}072{,}000 \times 3 = 393{,}216{,}000$ byte $= \mathbf{375\ MiB}$ ($\approx 393.2$ MB). Perhitungan: $32\text{e}3 \times 1024 = 3.2768\text{e}7$; $\times 4 = 1.31072\text{e}8$; $\times 3 = 3.93216\text{e}8$; dibagi $1{,}048{,}576$ menghasilkan tepat 125 dan 375 karena semua faktor adalah pangkat dua yang bersih. Interpretasi: bahkan sebelum menghitung gradien sementara, tying menghemat sepertiga gigabyte memori pelatihan untuk satu matriks.

**A4.** (a) $z = Eh = (1{\cdot}0.4 + 0{\cdot}(-0.2),\; 0{\cdot}0.4 + 1{\cdot}(-0.2),\; 1{\cdot}0.4 + 1{\cdot}(-0.2)) = (0.4,\; -0.2,\; 0.2)$.
(b) $\exp(z) = (1.491825,\; 0.818731,\; 1.221403)$; jumlah $= 3.531958$; $p = (0.422379,\; 0.231806,\; 0.345815)$.
(c) $\mathcal{L} = -\ln 0.422379 = 0.861852$.
(d) $\delta_z = p - y = (-0.577621,\; 0.231806,\; 0.345815)$. Gradien baris target $= \delta_{z,1}\, h = -0.577621 \times (0.4, -0.2) = (-0.231048,\; 0.115524)$. Pembaruan $e_1 \leftarrow e_1 - \eta(-0.231048, 0.115524) = e_1 + \eta\,(0.231048, -0.115524)$: baris target bergerak **searah $h$** (mendekati hidden state), sehingga logit target naik pada konteks yang sama — persis efek "pull" pada P7. Dengan $\eta = 0.1$: $e_1 = (1.023105,\; -0.011552)$.

**A5.** (a) Vocabulary berbeda berarti ruang indeks encoder $\neq$ ruang indeks head output; matriksnya bahkan tidak sebentuk secara semantik, sehingga **encoder embedding tidak boleh di-tie ke output**. Yang boleh: **decoder embedding ↔ output projection**, karena keduanya berada di vocabulary target dengan dimensi $d$ yang sama. (b) Shared BPE menyatukan vocabulary sumber–target menjadi satu ruang indeks; kini **three-way tying** (encoder emb = decoder emb = output) valid — persis konfigurasi Transformer asli dengan $\approx 37{,}000$ token BPE bersama.[^vaswani-2017] (c) Penskalaan $\sqrt{d}$ dirancang untuk sisi **input** (menyeimbangkan amplitudo dengan positional encoding). Bila matriks yang sama dipakai untuk logits **tanpa** kompensasi, skala logit ikut ditentukan oleh norma embedding yang sudah "dikalibrasi untuk input" — dua kebutuhan skala bisa bertabrakan; karena itu penskalaan harus diputuskan sadar, bukan diwariskan begitu saja. Contoh mekanisme nyata: implementasi T5 di Transformers menyediakan `scale_decoder_outputs`, yang mengalikan keluaran decoder dengan $d_{\text{model}}^{-0.5}$ sebelum `lm_head` — penskalaan sisi output yang terpisah dari tying itu sendiri.[^hf-t5]

---

## Catatan Format dan Kepatuhan (OKF × Obsidian)

Bagian ini menyatakan secara eksplisit apa yang terverifikasi, apa yang patuh, dan apa yang merupakan ekstensi — sesuai prinsip integritas yang diminta.

**Terverifikasi terhadap OKF v0.3 (SPEC.md repositori resmi):**[^okf-spec]

1. **Struktur bundle:** direktori dengan `index.md` di root (ber-frontmatter `okf_version: "0.3"`, `title`, `description`, `license`) + dokumen konsep. Dokumen ini adalah satu *concept* dengan `type: Reference` (satu-satunya kunci wajib; nilai type tidak diregistrasi terpusat).
2. **Frontmatter:** YAML 1.2, diawali/diakhiri `---`, tanpa kunci duplikat; nilai mirip angka/boolean dikutip (`"0.3"`, timestamp). Timestamp memakai bentuk RFC 3339 dengan offset (`Z`).
3. **Provenance & atribusi:** keluarga `sources` dengan `id` stabil; setiap klaim eksternal diatribusikan via footnote berlabel `id` sumber (mekanisme yang ditentukan OKF §5.1) — bukan daftar sitasi gaya bebas di body.
4. **Trust & lifecycle:** `generated.by` memakai konvensi actor `<producer>/<version>`; **tidak ada** peristiwa `verified` sehingga trust tier dokumen ini adalah *unverified* (jujur: belum ada review manusia); `status: draft` mencerminkan hal itu; `stale_after` **sengaja dihilangkan** karena spesifikasi melarang mengarang tanggal review.
5. **Body:** heading ATX, tabel GFM, dan footnote `[^label]` adalah dialek inti yang dijamin OKF (§4.2). Tidak ada bagian body yang diwajibkan OKF; struktur 11 bagian materi ini diizinkan sebagai bagian bebas.

**Ekstensi di luar dialek inti OKF (dinyatakan sebagai limitasi, bukan diklaim patuh):**

- **LaTeX (`$…$`, `$$…$$`), Mermaid, dan callout `> [!tipe]`** bukan bagian dari CommonMark+GFM yang dispesifikasikan OKF §4.2 ("Producers SHOULD NOT depend on other extensions"). Dokumen ini tidak *bergantung* padanya: setiap persamaan dijelaskan verbal, setiap diagram disertai narasi lengkap, dan callout terdegradasi menjadi blockquote biasa pada renderer CommonMark; blok Mermaid terdegradasi menjadi code block berlabel. Pada Obsidian, ketiganya dirender native.
- **`[[WikiLink]]` secara eksplisit bukan link OKF** (§6.1: hanya link Markdown standar yang membentuk graph bundle). Karena itu navigasi antar-konsep yang bernilai semantik OKF memakai link standar (mis. pada `index.md`), sedangkan WikiLink di awal dokumen hanya kenyamanan navigasi vault Obsidian dan boleh dihapus tanpa merusak kepatuhan.
- **Penyajian di chat:** frontmatter ditampilkan dalam fence `yaml` agar terbaca; saat disimpan sebagai file, ia harus menjadi blok `---` mentah di baris pertama (instruksi di awal materi). Kepatuhan penuh OKF mensyaratkan penempatan dalam struktur direktori bundle seperti ditunjukkan, bukan sebagai satu file lepas.

## Referensi

Provenance lengkap (URL, penulis, sinyal kredibilitas) tercatat terstruktur pada frontmatter `sources` di awal file — sesuai OKF, atribusi per klaim menggunakan footnote berlabel `id` sumber. Definisi footnote:

[^press-wolf-2017]: Press, O. & Wolf, L. (2017). *Using the Output Embedding to Improve Language Models*. EACL 2017. arXiv:1608.05859. https://arxiv.org/abs/1608.05859
[^inan-2017]: Inan, H., Khosravi, K., & Socher, R. (2016/2017). *Tying Word Vectors and Word Classifiers: A Loss Framework for Language Modeling*. arXiv:1611.01462. https://arxiv.org/abs/1611.01462
[^vaswani-2017]: Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS 2017. arXiv:1706.03762. https://arxiv.org/abs/1706.03762 — lihat §3.4 "Embeddings and Softmax", §5.1 (shared BPE ±37.000 token), Table 3 (base ≈65 juta parameter).
[^hf-gpt2]: Hugging Face. *Transformers — GPT-2 documentation* (`GPT2LMHeadModel`, `GPT2Config`: `vocab_size=50257`, `n_embd=768`, `n_layer=12`, `n_positions=1024`, `tie_word_embeddings=True`). https://huggingface.co/docs/transformers/model_doc/gpt2
[^hf-t5]: Hugging Face. *Transformers — `modeling_t5.py`* (`_tied_weights_keys` tiga entri → `shared.weight`; `lm_head = nn.Linear(d_model, vocab_size, bias=False)`; opsi `scale_decoder_outputs`). https://github.com/huggingface/transformers/blob/main/src/transformers/models/t5/modeling_t5.py
[^hf-llama]: Hugging Face. *Transformers — Llama documentation* (`LlamaConfig.tie_word_embeddings=False` sebagai default). https://huggingface.co/docs/transformers/model_doc/llama
[^yang-2018]: Yang, Z., Dai, Z., Salakhutdinov, R., & Cohen, W. W. (2018). *Breaking the Softmax Bottleneck: A High-Rank RNN Language Model*. ICLR 2018 (Oral). arXiv:1711.03953. https://arxiv.org/abs/1711.03953
[^lan-2019]: Lan, Z., Chen, M., Goodman, S., Gimpel, K., Sharma, P., & Soricut, R. (2019). *ALBERT: A Lite BERT for Self-supervised Learning of Language Representations*. arXiv:1909.11942. https://arxiv.org/abs/1909.11942
[^goodfellow-2016]: Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press. https://www.deeplearningbook.org — dasar embedding, softmax, cross-entropy, backpropagation, dan optimizer.
[^okf-spec]: Open Knowledge Format (OKF) Specification v0.3, repositori resmi. https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md