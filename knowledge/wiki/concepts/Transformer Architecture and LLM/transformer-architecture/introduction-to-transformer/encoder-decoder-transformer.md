---
id: okf:concept:transformer-llm:transformer-architecture:introduction-to-transformer:encoder-decoder-transformer
title: Encoder-Decoder Transformer
description: Materi belajar arsitektur Encoder-Decoder Transformer dari prasyarat, matematika, contoh numerik, hingga asesmen.
type: Learning Material
tags: [artificial-intelligence, deep-learning, nlp, transformer, introduction-to-transformer]
status: draft
generated: { by: "claude-sonnet/5.6", at: "2026-12-28T14:24:44Z" }
sources:
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Vaswani et al. (2017), Attention Is All You Need"
  - id: sutskever2014
    resource: https://arxiv.org/abs/1409.3215
    title: "Sutskever et al. (2014), Sequence to Sequence Learning with Neural Networks"
  - id: cho2014
    resource: https://arxiv.org/abs/1406.1078
    title: "Cho et al. (2014), Learning Phrase Representations using RNN Encoder-Decoder"
  - id: bahdanau2014
    resource: https://arxiv.org/abs/1409.0473
    title: "Bahdanau et al. (2014), Neural Machine Translation by Jointly Learning to Align and Translate"
  - id: he2015
    resource: https://arxiv.org/abs/1512.03385
    title: "He et al. (2015), Deep Residual Learning for Image Recognition"
  - id: ba2016
    resource: https://arxiv.org/abs/1607.06450
    title: "Ba et al. (2016), Layer Normalization"
  - id: xiong2020
    resource: https://arxiv.org/abs/2002.04745
    title: "Xiong et al. (2020), On Layer Normalization in the Transformer Architecture"
  - id: press2016
    resource: https://arxiv.org/abs/1608.05859
    title: "Press and Wolf (2016), Using the Output Embedding to Improve Language Models"
  - id: sennrich2015
    resource: https://arxiv.org/abs/1508.07909
    title: "Sennrich et al. (2015), Neural Machine Translation of Rare Words with Subword Units"
  - id: raffel2019
    resource: https://arxiv.org/abs/1910.10683
    title: "Raffel et al. (2019), Exploring the Limits of Transfer Learning (T5)"
  - id: lewis2019
    resource: https://arxiv.org/abs/1910.13461
    title: "Lewis et al. (2019), BART"
  - id: jain2019
    resource: https://arxiv.org/abs/1902.10186
    title: "Jain and Wallace (2019), Attention is not Explanation"
---


# Encoder-Decoder Transformer

**Bab:** Introduction to Transformer

> [!abstract] Tujuan Pembelajaran
> Setelah mempelajari materi ini, pembaca diharapkan mampu:
> 1. Menjelaskan masalah *sequence-to-sequence* dan alasan Transformer diperkenalkan.
> 2. Menguraikan aliran data pada *encoder* dan *decoder* beserta dimensi tensornya.
> 3. Menghitung *scaled dot-product attention*, *causal masking*, dan *cross-attention* secara manual.
> 4. Membedakan proses *training* dan *inference*.

**Peta materi:** [[#1. Pengetahuan Prasyarat dan Fundamental]] · [[#2. Rumusan Masalah dan Motivasi]] · [[#3. Definisi dan Konsep Inti]] · [[#4. Penjelasan Teknis Terperinci]] · [[#5. Formulasi Matematis]] · [[#6. Diagram dan Penjelasan Visual]] · [[#7. Contoh Numerik]] · [[#8. Ringkasan]] · [[#9. Cheatsheet]] · [[#10. Asesmen]] · [[#11. Jawaban dan Pembahasan]]

---

## 1. Pengetahuan Prasyarat dan Fundamental

### 1.1 Data sekuensial dan token

**Data sekuensial** adalah data yang urutannya bermakna, seperti kalimat, sinyal audio, atau deret waktu. "Anjing menggigit orang" berbeda makna dengan "orang menggigit anjing", walaupun katanya sama.

Teks dipecah menjadi **token**, yaitu satuan diskret berupa kata, potongan kata (*subword*), atau karakter. *Subword tokenization* seperti BPE menangani kata langka dengan menyusunnya dari unit yang lebih kecil.[^sennrich2015] Kumpulan seluruh token yang dikenal model disebut **vocabulary** berukuran $V$.

Token khusus yang umum dipakai:

| Token | Fungsi |
|---|---|
| `<bos>` | *Beginning of sequence*, pemicu awal *decoder* |
| `<eos>` | *End of sequence*, tanda keluaran selesai |
| `<pad>` | Pengisi agar panjang sekuens dalam satu *batch* seragam |

### 1.2 Embedding

Token ID hanyalah nomor tanpa makna geometris. **Embedding** memetakan setiap ID ke vektor padat berdimensi $d_{model}$ melalui tabel parameter $E \in \mathbb{R}^{V \times d_{model}}$. Vektor ini dipelajari, sehingga token yang berperilaku mirip cenderung memiliki representasi yang berdekatan.

**Kaitan dengan topik:** *embedding* adalah masukan pertama bagi *encoder* maupun *decoder*.

### 1.3 Aljabar linear

- **Vektor baris** $x \in \mathbb{R}^{1 \times d}$ mewakili satu token.
- **Matriks** $X \in \mathbb{R}^{T \times d}$ mewakili satu sekuens dengan $T$ token.
- **Dot product** $a \cdot b = \sum_i a_i b_i$ mengukur kecocokan arah dan besar dua vektor. Nilainya dipengaruhi norma vektor, sehingga tidak sama dengan *cosine similarity*.
- **Perkalian matriks** $(m \times n)(n \times p) = (m \times p)$. Aturan dimensi ini adalah alat utama untuk memeriksa arsitektur.

Materi ini memakai konvensi **vektor baris**: proyeksi ditulis $XW$.

### 1.4 Softmax dan probabilitas

$$
\mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{n} e^{z_j}}
$$

Simbol: $z \in \mathbb{R}^n$ adalah vektor skor (*logits*), $i$ indeks elemen, dan $n$ jumlah elemen. Dibaca: "softmax elemen ke-i sama dengan eksponensial z-i dibagi jumlah seluruh eksponensial". Hasilnya positif dan berjumlah 1. Fungsi ini dipakai dua kali: untuk bobot *attention* dan untuk distribusi token keluaran.

### 1.5 Dasar neural network

- **Linear layer:** $y = xW + b$, dengan $W$ bobot dan $b$ bias.
- **Aktivasi ReLU:** $\mathrm{ReLU}(z) = \max(0, z)$, memberi sifat non-linear.
- **Loss function:** ukuran kesalahan prediksi.
- **Gradient descent dan backpropagation:** cara memperbarui parameter berdasarkan turunan *loss*.

---

## 2. Rumusan Masalah dan Motivasi

### 2.1 Masalah sequence-to-sequence

Banyak tugas memetakan sekuens masukan $x = (x_1, \dots, x_{T_x})$ ke sekuens keluaran $y = (y_1, \dots, y_{T_y})$, dengan $T_x$ dan $T_y$ yang boleh berbeda. Contohnya penerjemahan, peringkasan, dan *speech recognition*. Secara probabilistik, tujuannya memodelkan $P(y \mid x)$.

Kesulitannya: panjang bervariasi, urutan kata antarbahasa tidak selalu sejajar, dan satu kata keluaran dapat bergantung pada kata yang jauh di masukan.

### 2.2 Pendekatan sebelumnya dan keterbatasannya

1. **Statistical Machine Translation** menggabungkan beberapa komponen terpisah (misalnya *translation model* dan *language model*) dan bergantung pada rekayasa fitur.
2. **RNN Encoder-Decoder** membaca sekuens token demi token. *Encoder* merangkumnya menjadi vektor berukuran tetap, lalu *decoder* membangkitkan keluaran.[^cho2014][^sutskever2014] Vektor tetap ini menjadi *information bottleneck* untuk kalimat panjang.
3. **RNN dengan attention** mengizinkan *decoder* melihat seluruh *hidden state* encoder pada setiap langkah, sehingga mengurangi *bottleneck*.[^bahdanau2014] Namun komputasi RNN tetap berurutan sepanjang waktu.
4. **Convolutional seq2seq** dapat diparalelkan, tetapi satu lapisan hanya melihat jendela lokal, sehingga relasi jarak jauh memerlukan banyak lapisan.

### 2.3 Solusi Transformer

Transformer menghapus rekurensi dan konvolusi, lalu bertumpu pada mekanisme *attention*.[^vaswani2017]

| Aspek | RNN | Transformer |
|---|---|---|
| Komputasi antarposisi saat *training* | Berurutan | Paralel |
| Jalur antara dua token berjarak $n$ | $O(n)$ langkah | $O(1)$ lapisan *attention* |
| Informasi urutan | Implisit dari rekurensi | Harus ditambahkan (*positional encoding*) |
| Biaya per lapisan terhadap panjang $n$ | $O(n d^2)$ | $O(n^2 d)$ untuk *attention* |

> [!warning] Bukan keunggulan tanpa biaya
> *Attention* bersifat kuadratik terhadap panjang sekuens. *Inference* pada *decoder* juga tetap berurutan token demi token.

### 2.4 Aplikasi nyata

Penerjemahan mesin, peringkasan dokumen, koreksi tata bahasa, *question answering* generatif, *speech-to-text* (misalnya keluarga Whisper), dan *image captioning* dengan *vision encoder*.

---

## 3. Definisi dan Konsep Inti

### 3.1 Definisi

**Encoder-Decoder Transformer** adalah arsitektur *neural network* yang terdiri atas (a) *encoder* yang mengubah sekuens masukan menjadi sekuens representasi kontekstual, dan (b) *decoder* yang membangkitkan sekuens keluaran secara *autoregressive*, dengan mengondisikan diri pada token keluaran sebelumnya (*masked self-attention*) dan pada representasi encoder (*cross-attention*).[^vaswani2017]

### 3.2 Istilah penting

| Istilah | Arti |
|---|---|
| **Attention** | Penjumlahan berbobot atas *values*, bobotnya ditentukan kecocokan *query* dan *key* |
| **Self-attention** | $Q$, $K$, $V$ berasal dari sekuens yang sama |
| **Cross-attention** | $Q$ dari *decoder*, $K$ dan $V$ dari keluaran *encoder* |
| **Causal mask** | Larangan melihat posisi masa depan |
| **Padding mask** | Larangan memberi perhatian pada `<pad>` |
| **Multi-head attention** | Beberapa *attention* paralel pada proyeksi berbeda |
| **FFN** | Jaringan dua lapis yang diterapkan per posisi |
| **Residual connection** | Menambahkan masukan ke keluaran sublapisan |
| **LayerNorm** | Normalisasi sepanjang dimensi fitur tiap token |
| **Autoregressive** | Keluaran sebelumnya menjadi masukan langkah berikutnya |

### 3.3 Analogi intuitif

*Encoder* seperti penerjemah yang membaca seluruh kalimat sumber dan membuat catatan untuk tiap kata beserta konteksnya. *Decoder* seperti penulis yang menyusun terjemahan kata demi kata. Sebelum menulis, ia melihat apa yang sudah ditulisnya, lalu membuka kembali catatan encoder pada bagian yang relevan.

*Query* adalah "apa yang saya cari", *key* adalah "label tiap catatan", dan *value* adalah "isi catatan". Analogi ini hanya alat bantu; ketiganya sebenarnya proyeksi linear yang dipelajari.

### 3.4 Konsep yang sering tertukar

| Pasangan | Perbedaan |
|---|---|
| *Encoder-decoder* vs *decoder-only* | *Decoder-only* (keluarga GPT) tidak punya encoder terpisah dan *cross-attention*; masukan dan keluaran berada dalam satu sekuens |
| *Encoder-decoder* vs *encoder-only* | *Encoder-only* (BERT) menghasilkan representasi, bukan dirancang untuk generasi *autoregressive* |
| *Masked attention* vs *masked language modeling* | Yang pertama membatasi arah pandang; yang kedua tugas *pre-training* menebak token yang disembunyikan |
| *Teacher forcing* vs *inference* | Saat *training* decoder menerima token target yang benar; saat *inference* menerima prediksinya sendiri |
| *LayerNorm* vs *BatchNorm* | *LayerNorm* tidak bergantung pada statistik antarsampel dalam *batch* |
| Bobot *attention* vs penjelasan model | Bobot tinggi tidak otomatis membuktikan alasan kausal keputusan model[^jain2019] |

---

## 4. Penjelasan Teknis Terperinci

### 4.1 Gambaran besar

Alurnya terdiri atas lima tahap:

1. Token sumber diubah menjadi *embedding* dan ditambah informasi posisi.
2. Sebanyak $N$ lapisan *encoder* menghasilkan $H \in \mathbb{R}^{T_x \times d_{model}}$, sering disebut *memory*.
3. Token target (digeser ke kanan) diubah menjadi *embedding* berposisi.
4. Sebanyak $N$ lapisan *decoder* memproses target sambil membaca $H$.
5. *Linear layer* dan *softmax* menghasilkan distribusi atas *vocabulary*.

Konfigurasi dasar paper asli: $N=6$, $d_{model}=512$, $h=8$, $d_k=d_v=64$, $d_{ff}=2048$, *dropout* 0.1.[^vaswani2017] Angka-angka ini adalah pilihan desain, bukan syarat teoretis.

### 4.2 Input representation

Masukan lapisan pertama:

$$
X^{(0)}_{pos} = \sqrt{d_{model}}\; E[x_{pos}] + PE_{pos}
$$

Penskalaan $\sqrt{d_{model}}$ pada *embedding* dipakai dalam paper asli.[^vaswani2017] Tanpa $PE$, *self-attention* bersifat *permutation-equivariant*: menukar urutan token hanya menukar urutan keluaran, sehingga model tidak mengenal urutan.

### 4.3 Scaled dot-product attention

Langkahnya:

1. Bentuk $Q$, $K$, $V$ melalui proyeksi linear.
2. Hitung skor $QK^\top$; elemen $(i,j)$ adalah kecocokan query $i$ dengan key $j$.
3. Bagi dengan $\sqrt{d_k}$.
4. Tambahkan *mask* bila perlu.
5. Terapkan *softmax* per baris.
6. Kalikan dengan $V$.

### 4.4 Multi-head attention

Alih-alih satu *attention* berdimensi $d_{model}$, model memakai $h$ *head* berdimensi $d_k = d_{model}/h$. Tiap *head* memiliki proyeksi sendiri sehingga **dapat** mempelajari jenis relasi berbeda. Hasilnya digabung (*concatenate*) lalu diproyeksikan dengan $W^O$. Spesialisasi tiap *head* tidak dijamin; sebagian *head* dapat bersifat redundan.

### 4.5 Position-wise feed-forward network

*Attention* mencampur informasi **antarposisi**. FFN mengolah fitur **di dalam tiap posisi** secara non-linear. Parameter FFN sama untuk semua posisi dalam satu lapisan, tetapi berbeda antarlapisan.

### 4.6 Residual connection dan Layer Normalization

Setiap sublapisan dibungkus *residual connection*[^he2015] dan *layer normalization*.[^ba2016] Ada dua varian:

- **Post-LN** (paper asli): $\mathrm{LN}(x + \mathrm{Sublayer}(x))$.
- **Pre-LN**: $x + \mathrm{Sublayer}(\mathrm{LN}(x))$. Varian ini umumnya lebih stabil dilatih pada model dalam dan mengurangi ketergantungan pada *learning rate warmup*.[^xiong2020]

*Dropout* diterapkan pada keluaran sublapisan sebelum penjumlahan *residual*.

### 4.7 Encoder layer

Dua sublapisan:

1. **Multi-head self-attention** tanpa *causal mask* (hanya *padding mask*), sehingga tiap token melihat konteks kiri dan kanan.
2. **FFN**.

### 4.8 Decoder layer

Tiga sublapisan:

1. **Masked multi-head self-attention** atas token target.
2. **Cross-attention**: $Q$ dari keluaran sublapisan 1, sedangkan $K$ dan $V$ dari $H$.
3. **FFN**.

Dimensi *cross-attention* untuk satu *head*:

| Tensor | Dimensi |
|---|---|
| $Q$ | $T_y \times d_k$ |
| $K$ | $T_x \times d_k$ |
| $V$ | $T_x \times d_v$ |
| Bobot $A$ | $T_y \times T_x$ |
| Keluaran | $T_y \times d_v$ |

Semua lapisan *decoder* membaca $H$ yang sama, yaitu keluaran lapisan *encoder* **terakhir**.

### 4.9 Output layer

Keluaran *decoder* diproyeksikan ke ukuran $V$. Paper asli berbagi matriks bobot antara kedua *embedding* dan proyeksi *pre-softmax* (*weight tying*).[^vaswani2017][^press2016] Ini mensyaratkan *vocabulary* bersama jika kedua sisi *embedding* ikut dibagi.

### 4.10 Training

- **Right shift:** jika target adalah `I eat rice <eos>`, masukan decoder adalah `<bos> I eat rice`.
- **Teacher forcing:** token benar diberikan sebagai riwayat, sehingga semua posisi dihitung paralel.
- ***Causal mask*** memastikan posisi $i$ hanya melihat posisi $\le i$. Tanpa *mask*, model dapat menyalin jawaban dari masa depan.
- **Loss:** *cross-entropy* per token, posisi `<pad>` diabaikan.
- **Optimisasi:** paper asli memakai Adam dengan jadwal *warmup* serta *label smoothing* 0.1.[^vaswani2017]

```text
ALGORITMA: satu langkah training
Input: x (sumber), y (target dengan <eos>)
1. y_in  <- [<bos>] + y[:-1]
2. H     <- Encoder(x, pad_mask_x)
3. S     <- Decoder(y_in, H, causal_mask AND pad_mask_y, pad_mask_x)
4. P     <- softmax(S W_out + b)
5. L     <- rata-rata cross_entropy(P, y) pada posisi non-pad
6. backpropagation, lalu update parameter
```

### 4.11 Inference

*Encoder* dijalankan **satu kali**. *Decoder* dijalankan berulang.

```text
ALGORITMA: greedy decoding
H <- Encoder(x)
y <- [<bos>]
ulangi sampai L_max:
    p <- Decoder(y, H) pada posisi terakhir
    t <- argmax(p)
    tambahkan t ke y
    jika t == <eos>: berhenti
kembalikan y
```

| Strategi | Cara kerja | Catatan |
|---|---|---|
| *Greedy* | Ambil probabilitas tertinggi | Cepat, bisa suboptimal secara global |
| *Beam search* | Simpan $B$ kandidat terbaik | Umum untuk translasi; tetap heuristik |
| *Sampling* (temperature, top-k, top-p) | Ambil acak dari distribusi | Lebih beragam, kurang deterministik |

**KV cache:** pada *self-attention* decoder, $K$ dan $V$ token lama disimpan agar tidak dihitung ulang. Pada *cross-attention*, $K$ dan $V$ dari $H$ cukup dihitung sekali per lapisan.

### 4.12 Kompleksitas

Untuk dimensi model $d$, per lapisan (orde dominan *attention*, di luar proyeksi):

| Bagian | Biaya waktu |
|---|---|
| *Encoder self-attention* | $O(T_x^2 d)$ |
| *Decoder self-attention* (*training*) | $O(T_y^2 d)$ |
| *Cross-attention* | $O(T_y T_x d)$ |
| FFN | $O((T_x + T_y)\, d\, d_{ff})$ |

### 4.13 Asumsi, kelebihan, dan keterbatasan

**Asumsi**
- Data latih berpasangan (atau dibentuk berpasangan lewat tujuan *pre-training*) mewakili distribusi penggunaan.
- Informasi masukan yang relevan dapat direpresentasikan dalam $H$.

**Kelebihan**
- Pemisahan jelas antara memahami masukan dan membangkitkan keluaran.
- *Encoder* memakai konteks dua arah.
- Keluaran *encoder* dapat dipakai ulang di setiap langkah *decoding*.
- Modalitas masukan dan keluaran boleh berbeda.

**Keterbatasan**
- Biaya kuadratik terhadap panjang sekuens.
- Generasi berurutan sehingga latensi tumbuh seiring panjang keluaran.
- Membutuhkan data dan komputasi besar.
- Dapat menghasilkan *hallucination*, yaitu keluaran lancar yang tidak didukung masukan.
- Kesalahan awal saat *inference* dapat merambat (*exposure bias*).

### 4.14 Varian dan penggunaan

- **T5** merumuskan beragam tugas NLP sebagai *text-to-text* dengan arsitektur encoder-decoder.[^raffel2019]
- **BART** memakai *denoising pre-training*: masukan dirusak lalu direkonstruksi.[^lewis2019]

Keduanya memodifikasi detail arsitektur asli, sehingga tidak boleh dianggap identik dengan konfigurasi 2017.

---

## 5. Formulasi Matematis

### 5.1 Tabel simbol utama

| Simbol | Arti |
|---|---|
| $T_x, T_y$ | Panjang sekuens sumber dan target |
| $V$ (teks) | Ukuran *vocabulary* |
| $d_{model}$ | Dimensi representasi model |
| $h$ | Jumlah *head* |
| $d_k, d_v$ | Dimensi *key/query* dan *value* |
| $d_{ff}$ | Dimensi tersembunyi FFN |
| $N$ | Jumlah lapisan per stack |
| $Q, K, V$ | Matriks *query*, *key*, *value* |
| $H$ | Keluaran *encoder* |
| $M$ | Matriks *mask* |
| $\theta$ | Seluruh parameter yang dipelajari |

Catatan notasi: huruf $V$ dipakai untuk matriks *value* di dalam rumus *attention*, dan untuk ukuran *vocabulary* di tempat lain, mengikuti kelaziman literatur.

### 5.2 Faktorisasi autoregressive

$$
P_\theta(y \mid x) = \prod_{t=1}^{T_y} P_\theta(y_t \mid y_{<t}, x)
$$

- **Simbol:** $y_t$ token target ke-$t$; $y_{<t}$ semua token sebelumnya (termasuk `<bos>`); $x$ sumber.
- **Dibaca:** "probabilitas y diberikan x sama dengan hasil kali probabilitas tiap token diberikan token sebelumnya dan x".
- **Intuisi dan hubungan:** kalimat dibangkitkan satu keputusan pada satu waktu.
- **Validitas:** ini *chain rule* probabilitas, berlaku eksak. Pendekatannya ada pada pemodelan tiap faktor oleh $\theta$.
- **Peran:** dasar *training* dan *inference*.

### 5.3 Positional encoding sinusoidal

$$
PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{model}}}\right), \qquad
PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

- **Simbol:** $pos$ posisi token mulai dari 0; $i$ indeks pasangan dimensi, $0 \le i < d_{model}/2$; 10000 konstanta basis.
- **Dibaca:** "dimensi genap memakai sinus, dimensi ganjil memakai cosinus, dengan frekuensi yang mengecil seiring i membesar".
- **Intuisi:** seperti jarum jam berkecepatan berbeda; kombinasinya menandai posisi.
- **Hubungan:** untuk offset tetap $k$, $PE_{pos+k}$ adalah transformasi linear (rotasi) dari $PE_{pos}$.
- **Validitas:** $d_{model}$ genap. Ini bukan satu-satunya pilihan; *learned positional embedding* juga lazim.[^vaswani2017]
- **Peran:** memberi informasi urutan.

### 5.4 Proyeksi Q, K, V

$$
Q = X_q W^Q, \qquad K = X_{kv} W^K, \qquad V = X_{kv} W^V
$$

- **Simbol:** $X_q \in \mathbb{R}^{T_q \times d_{model}}$ sumber query; $X_{kv} \in \mathbb{R}^{T_{kv} \times d_{model}}$ sumber key dan value; $W^Q, W^K \in \mathbb{R}^{d_{model} \times d_k}$; $W^V \in \mathbb{R}^{d_{model} \times d_v}$.
- **Dibaca:** "Q sama dengan X-q dikali W-Q", dan seterusnya.
- **Intuisi:** satu token diberi tiga peran berbeda.
- **Kondisi:** *self-attention* jika $X_q = X_{kv}$; *cross-attention* jika $X_q$ dari decoder dan $X_{kv} = H$.

### 5.5 Scaled dot-product attention

$$
\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V
$$

- **Simbol:** $K^\top$ transpos $K$; $M \in \mathbb{R}^{T_q \times T_{kv}}$ *mask* aditif; *softmax* diterapkan per baris.
- **Dibaca:** "softmax dari Q K-transpos per akar d-k ditambah M, lalu dikalikan V".
- **Intuisi:** tiap query mengambil rata-rata berbobot dari seluruh value.
- **Hubungan:** skor lebih tinggi menaikkan bobot relatif; bobot satu baris berjumlah 1.
- **Validitas:** dimensi query dan key harus sama; tiap baris harus memiliki minimal satu posisi yang tidak di-*mask*.
- **Peran:** mekanisme pertukaran informasi antartoken.

**Mengapa dibagi $\sqrt{d_k}$?** Dengan asumsi ilustratif bahwa komponen $q_m$ dan $k_m$ independen, bermean 0 dan bervariansi 1:

$$
\mathrm{Var}(q \cdot k) = \sum_{m=1}^{d_k} \mathrm{Var}(q_m k_m) = d_k
$$

Di sini $m$ indeks komponen. Dibaca: "variansi dot product sama dengan d-k". Skor berskala besar mendorong *softmax* ke daerah jenuh dengan gradien sangat kecil.[^vaswani2017] Pembagian dengan $\sqrt{d_k}$ mengembalikan variansi ke sekitar 1. Pada model terlatih, asumsi independensi tidak berlaku persis.

### 5.6 Causal mask

$$
M_{ij} = \begin{cases} 0, & j \le i \\ -\infty, & j > i \end{cases}
$$

- **Simbol:** $i$ posisi query, $j$ posisi key.
- **Dibaca:** "M-i-j bernilai nol jika j tidak melebihi i, dan negatif tak hingga jika j di masa depan".
- **Intuisi:** $e^{-\infty} = 0$, sehingga token masa depan berbobot nol.
- **Validitas:** untuk *decoder self-attention*; implementasi memakai $-\infty$ atau bilangan negatif sangat besar sesuai presisi numerik.

### 5.7 Multi-head attention

$$
\mathrm{head}_r = \mathrm{Attention}(X_q W_r^Q,\; X_{kv} W_r^K,\; X_{kv} W_r^V)
$$

$$
\mathrm{MHA}(X_q, X_{kv}) = \mathrm{Concat}(\mathrm{head}_1, \dots, \mathrm{head}_h)\, W^O
$$

- **Simbol:** $r$ indeks *head* dari 1 sampai $h$; $W^O \in \mathbb{R}^{h d_v \times d_{model}}$.
- **Dibaca:** "MHA adalah gabungan seluruh head yang diproyeksikan oleh W-O".
- **Intuisi:** beberapa sudut pandang paralel.
- **Kondisi:** umumnya $d_k = d_v = d_{model}/h$, sehingga $d_{model}$ habis dibagi $h$.

### 5.8 Feed-forward network

$$
\mathrm{FFN}(x) = \max(0,\; x W_1 + b_1)\, W_2 + b_2
$$

- **Simbol:** $W_1 \in \mathbb{R}^{d_{model} \times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff} \times d_{model}}$, $b_1, b_2$ bias.
- **Dibaca:** "proyeksi pertama, ReLU, lalu proyeksi kedua".
- **Intuisi:** memperluas ruang fitur, memilih aktivasi, lalu memampatkannya.
- **Kondisi:** bentuk paper asli; model lain dapat memakai GELU atau SwiGLU.[^vaswani2017]

### 5.9 Layer normalization

$$
\mathrm{LN}(z) = \gamma \odot \frac{z - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta, \quad
\mu = \frac{1}{d}\sum_{m=1}^{d} z_m, \quad
\sigma^2 = \frac{1}{d}\sum_{m=1}^{d} (z_m - \mu)^2
$$

- **Simbol:** $z$ vektor satu token; $d = d_{model}$; $\mu$ rerata; $\sigma^2$ variansi; $\epsilon$ konstanta kecil; $\gamma, \beta$ skala dan geser yang dipelajari; $\odot$ perkalian per elemen.
- **Dibaca:** "kurangi rerata, bagi simpangan baku, lalu skalakan dan geser".
- **Intuisi:** menjaga skala aktivasi tetap terkendali.
- **Kondisi:** dihitung per token, tidak antar-*batch*.[^ba2016]

### 5.10 Encoder dan decoder layer (Post-LN)

Encoder:

$$
\tilde{X} = \mathrm{LN}(X + \mathrm{MHA}(X, X)), \qquad X' = \mathrm{LN}(\tilde{X} + \mathrm{FFN}(\tilde{X}))
$$

Decoder:

$$
S_1 = \mathrm{LN}(Y + \mathrm{MHA}_{mask}(Y, Y))
$$
$$
S_2 = \mathrm{LN}(S_1 + \mathrm{MHA}(S_1, H))
$$
$$
Y' = \mathrm{LN}(S_2 + \mathrm{FFN}(S_2))
$$

- **Simbol:** $X, X'$ masukan dan keluaran lapisan encoder; $Y, Y'$ untuk decoder; $\tilde{X}, S_1, S_2$ keadaan antara. Argumen pertama MHA adalah sumber query, argumen kedua sumber key dan value.
- **Dibaca:** "tiap tahap menambahkan hasil sublapisan ke masukannya lalu menormalkan".
- **Kondisi:** semua sublapisan menghasilkan dimensi $d_{model}$ agar penjumlahan *residual* valid.

### 5.11 Output dan loss

$$
P_t = \mathrm{softmax}(s_t W_{out} + b_{out}), \qquad
\mathcal{L} = -\frac{1}{T_y}\sum_{t=1}^{T_y} \log P_t[y_t]
$$

- **Simbol:** $s_t$ keluaran decoder posisi $t$; $W_{out} \in \mathbb{R}^{d_{model} \times V}$; $b_{out}$ bias (opsional; dihilangkan pada sebagian implementasi); $P_t[y_t]$ probabilitas token yang benar.
- **Dibaca:** "loss adalah rerata negatif log probabilitas token benar".
- **Intuisi:** keyakinan tinggi pada jawaban salah dihukum berat.
- **Kondisi:** tanpa *padding* dan tanpa *label smoothing*.

Dengan *label smoothing* bergaya distribusi seragam:

$$
q_t(c) = (1-\varepsilon_{ls})\,\mathbb{1}[c = y_t] + \frac{\varepsilon_{ls}}{V}, \qquad
\mathcal{L}_{ls} = -\frac{1}{T_y}\sum_{t}\sum_{c=1}^{V} q_t(c)\log P_t[c]
$$

Simbol: $c$ indeks token; $\varepsilon_{ls}$ kadar *smoothing*; $\mathbb{1}[\cdot]$ fungsi indikator. Dibaca: "target tidak sepenuhnya one-hot". Tujuannya mengurangi keyakinan berlebih.

### 5.12 Jadwal learning rate paper asli

$$
\eta = d_{model}^{-0.5} \cdot \min\!\left(s^{-0.5},\; s \cdot w^{-1.5}\right)
$$

Simbol: $\eta$ *learning rate*; $s$ nomor langkah ($s \ge 1$); $w$ *warmup steps* (4000). Dibaca: "naik linear selama warmup, lalu turun sebanding invers akar langkah".[^vaswani2017] Jadwal ini adalah pilihan eksperimen, bukan hukum umum.

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Arsitektur keseluruhan

```mermaid
flowchart TB
    subgraph ENC["Encoder"]
        A["Source tokens"] --> B["Embedding + Positional Encoding"]
        B --> C["Self-Attention + Add and Norm"]
        C --> D["FFN + Add and Norm"]
    end
    subgraph DEC["Decoder"]
        E["Target tokens, shifted right"] --> F["Embedding + Positional Encoding"]
        F --> G["Masked Self-Attention + Add and Norm"]
        G --> I["Cross-Attention + Add and Norm"]
        I --> J["FFN + Add and Norm"]
    end
    D -->|"H sebagai K dan V"| I
    J --> L["Linear"]
    L --> M["Softmax"]
    M --> O["Distribusi token berikutnya"]
```

**Penjelasan:** blok *self-attention* dan FFN diulang $N$ kali pada encoder; tiga sublapisan diulang $N$ kali pada decoder. Panah $H$ adalah satu-satunya jalur informasi sumber ke decoder, dan diterima oleh setiap lapisan decoder.

### 6.2 Alur scaled dot-product attention

```mermaid
flowchart LR
    Q["Q"] --> MM["MatMul"]
    K["K"] --> MM
    MM --> SC["Bagi akar d_k"]
    SC --> MK["Tambah mask"]
    MK --> SM["Softmax per baris"]
    SM --> OUT["MatMul dengan V"]
    V["V"] --> OUT
```

### 6.3 Pola causal mask

Contoh $T_y = 4$. Tanda ✓ berarti boleh dilihat.

| Query \ Key | `<bos>` | I | eat | rice |
|---|---|---|---|---|
| `<bos>` | ✓ | ✗ | ✗ | ✗ |
| I | ✓ | ✓ | ✗ | ✗ |
| eat | ✓ | ✓ | ✓ | ✗ |
| rice | ✓ | ✓ | ✓ | ✓ |

### 6.4 Urutan proses inference

```mermaid
sequenceDiagram
    participant U as Pengguna
    participant E as Encoder
    participant D as Decoder
    participant O as Output Layer
    U->>E: Kalimat sumber
    E->>D: Memory H, dihitung sekali
    loop Sampai EOS atau panjang maksimum
        D->>O: State posisi terakhir
        O->>D: Token terpilih
    end
    D->>U: Kalimat keluaran
```

**Penjelasan:** *encoder* berada di luar *loop*, sedangkan *decoder* dan *output layer* berada di dalamnya.

---

## 7. Contoh Numerik

> [!note] Sifat contoh
> Semua angka berikut adalah **ilustrasi** berdimensi kecil agar dapat dihitung manual. Matriks proyeksi dan *logits* dipilih sendiri, bukan hasil model terlatih. Tiap contoh berdiri sendiri. Pembulatan 3 desimal dapat menimbulkan selisih kecil.

### 7.1 Positional encoding

Ambil $d_{model}=4$. Pembagi untuk $i=0$ adalah 1, dan untuk $i=1$ adalah $10000^{2/4}=100$. Jadi:

$$PE_{pos} = [\sin(pos),\ \cos(pos),\ \sin(pos/100),\ \cos(pos/100)]$$

| $pos$ | dim 0 | dim 1 | dim 2 | dim 3 |
|---|---|---|---|---|
| 0 | 0.000 | 1.000 | 0.000 | 1.000 |
| 1 | 0.841 | 0.540 | 0.010 | 1.000 |
| 2 | 0.909 | -0.416 | 0.020 | 1.000 |

Sudut dalam **radian**. Dimensi awal berubah cepat, dimensi akhir berubah lambat.

### 7.2 Masked self-attention pada decoder

Tiga token target `<bos>`, `I`, `eat`, dengan $d_k = 2$ dan, untuk penyederhanaan, $Q=K=V$:

$$X = \begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}$$

**Langkah 1: skor.**

$$XX^\top = \begin{bmatrix}1&0&1\\0&1&1\\1&1&2\end{bmatrix}$$

**Langkah 2: skala** dengan $\sqrt{2}=1.414$ dan terapkan *mask*:

$$\begin{bmatrix}0.707&-\infty&-\infty\\0&0.707&-\infty\\0.707&0.707&1.414\end{bmatrix}$$

**Langkah 3: softmax per baris.**
- Baris 1: $[1,\ 0,\ 0]$
- Baris 2: $e^0=1$, $e^{0.707}=2.028$, jumlah 3.028, sehingga $[0.330,\ 0.670,\ 0]$
- Baris 3: $[2.028,\ 2.028,\ 4.113]/8.169 = [0.248,\ 0.248,\ 0.503]$

**Langkah 4: kalikan dengan $V$.**

| Token | Perhitungan | Keluaran |
|---|---|---|
| `<bos>` | $1\cdot[1,0]$ | $[1.000,\ 0.000]$ |
| I | $0.330[1,0]+0.670[0,1]$ | $[0.330,\ 0.670]$ |
| eat | $0.248[1,0]+0.248[0,1]+0.503[1,1]$ | $[0.752,\ 0.752]$ |

**Interpretasi:** keluaran `<bos>` tidak dipengaruhi token sesudahnya, sesuai sifat kausal.

### 7.3 Cross-attention

Sumber `saya makan nasi` ($T_x=3$). Decoder sedang memprediksi kata setelah `I`. Misalkan:

$$q = [1,\ 2], \quad K = \begin{bmatrix}1&0\\0&2\\1&1\end{bmatrix}, \quad V = \begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}$$

**Skor:** $qK^\top = [1,\ 4,\ 3]$.
**Skala:** dibagi 1.414 menjadi $[0.707,\ 2.828,\ 2.121]$.
**Eksponensial:** $[2.028,\ 16.919,\ 8.342]$, jumlah $27.289$.
**Bobot:** $[0.074,\ 0.620,\ 0.306]$.
**Konteks:**

$$c = 0.074[1,0] + 0.620[0,1] + 0.306[1,1] = [0.380,\ 0.926]$$

**Interpretasi:** bobot terbesar jatuh pada token sumber kedua, `makan`, sejalan dengan prediksi `eat` dalam skenario ini.

### 7.4 Residual dan LayerNorm

Misalkan $x=[1,\ 2,\ 0,\ 1]$ dan keluaran sublapisan $[0.5,\ 0.5,\ 1,\ -1]$, dengan $\gamma=1$, $\beta=0$, $\epsilon\approx 0$.

1. $z = x + \text{sublayer} = [1.5,\ 2.5,\ 1.0,\ 0.0]$
2. $\mu = 5/4 = 1.25$
3. Deviasi: $[0.25,\ 1.25,\ -0.25,\ -1.25]$
4. $\sigma^2 = (0.0625+1.5625+0.0625+1.5625)/4 = 0.8125$, $\sigma = 0.901$
5. $\mathrm{LN}(z) = [0.277,\ 1.387,\ -0.277,\ -1.387]$

Hasilnya bermean 0 dan bervariansi 1 sebelum transformasi $\gamma, \beta$.

### 7.5 Feed-forward network

Ambil $x=[1,\ -1]$, $d_{ff}=3$, bias nol:

$$W_1=\begin{bmatrix}1&0&1\\0&1&1\end{bmatrix}, \qquad W_2=\begin{bmatrix}2&1\\1&1\\0&3\end{bmatrix}$$

1. $xW_1 = [1,\ -1,\ 0]$
2. $\mathrm{ReLU} = [1,\ 0,\ 0]$
3. $[1,0,0]\,W_2 = [2,\ 1]$

ReLU mematikan aktivasi negatif sebelum proyeksi kedua.

### 7.6 Softmax keluaran dan loss

*Vocabulary* mini `[I, eat, rice, <eos>]`, *logits* $[0.5,\ 1.0,\ 3.0,\ 0.5]$, target `rice`.

1. Eksponensial: $[1.649,\ 2.718,\ 20.086,\ 1.649]$, jumlah $26.101$
2. Probabilitas: $[0.063,\ 0.104,\ 0.770,\ 0.063]$
3. $\mathcal{L} = -\ln(0.7695) = 0.262$
4. Dengan $\varepsilon_{ls}=0.1$: $q=[0.025,\ 0.025,\ 0.925,\ 0.025]$, sehingga $\mathcal{L}_{ls}=0.437$

*Loss* dengan *smoothing* lebih besar karena target menyisihkan sebagian massa probabilitas untuk token lain.

### 7.7 Greedy vs beam search

Misalkan langkah pertama $P(A)=0.6$, $P(B)=0.4$. Token terbaik setelah A berprobabilitas 0.5, sedangkan setelah B 0.9.

- *Greedy* memilih A, skor total $0.6 \times 0.5 = 0.30$.
- *Beam search* ($B=2$) mempertahankan B, lalu menemukan $0.4 \times 0.9 = 0.36$.

### 7.8 Menghitung jumlah parameter

Konfigurasi dasar, proyeksi *attention* tanpa bias, FFN dengan bias, *vocabulary* bersama $V \approx 37\,000$.

| Komponen | Rumus | Jumlah |
|---|---|---|
| Satu MHA | $4d_{model}^2$ | 1,048,576 |
| Satu FFN | $2 d_{model} d_{ff} + d_{ff} + d_{model}$ | 2,099,712 |
| Satu LayerNorm | $2d_{model}$ | 1,024 |
| Satu encoder layer | MHA + FFN + 2 LN | 3,150,336 |
| Satu decoder layer | 2 MHA + FFN + 3 LN | 4,199,936 |
| 6 encoder + 6 decoder | | 44,101,632 |
| Embedding bersama | $37\,000 \times 512$ | 18,944,000 |
| **Total** | | **63,045,632** |

Nilai ini dekat dengan sekitar 65 juta yang dilaporkan untuk model dasar.[^vaswani2017] Selisihnya bergantung pada ukuran *vocabulary* dan rincian implementasi.

### 7.9 Reproduksi dengan kode

```python
import numpy as np

def attention(Q, K, V, mask=None):
    S = Q @ K.T / np.sqrt(K.shape[-1])
    if mask is not None:
        S = np.where(mask, S, -np.inf)
    S = S - S.max(axis=-1, keepdims=True)   # stabilitas numerik
    A = np.exp(S)
    A /= A.sum(axis=-1, keepdims=True)
    return A @ V, A

X = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
print(attention(X, X, X, np.tril(np.ones((3, 3), dtype=bool)))[0])

q = np.array([[1, 2]], dtype=float)
K = np.array([[1, 0], [0, 2], [1, 1]], dtype=float)
print(attention(q, K, X))
```

---

## 8. Ringkasan

> [!summary] Inti materi
> *Encoder* memahami seluruh masukan. *Decoder* membangkitkan keluaran satu token demi satu token. *Cross-attention* menghubungkan keduanya.

Hubungan antarkonsep:

- *Embedding* dan *positional encoding* memberi representasi makna serta urutan.
- *Attention* mencampur informasi antarposisi; FFN mengolah tiap posisi.
- *Residual connection* dan *LayerNorm* memungkinkan penumpukan banyak lapisan.
- *Causal mask* dan *right shift* menjaga sifat *autoregressive* sambil memungkinkan *training* paralel.
- *Softmax* keluaran dan *cross-entropy* menghubungkan arsitektur dengan tujuan belajar $P(y \mid x)$.

```mermaid
flowchart LR
    P["Masalah seq2seq"] --> A["Attention"]
    A --> E["Encoder: konteks dua arah"]
    A --> D["Decoder: kausal"]
    E --> C["Cross-Attention"]
    D --> C
    C --> Y["Keluaran autoregressive"]
```

---

## 9. Cheatsheet

### Definisi dan komponen

| Komponen | Fungsi | Sumber Q / K, V | Mask |
|---|---|---|---|
| Encoder self-attention | Konteks masukan | Encoder / encoder | Padding |
| Decoder self-attention | Riwayat keluaran | Decoder / decoder | Causal + padding |
| Cross-attention | Membaca masukan | Decoder / $H$ | Padding sumber |
| FFN | Transformasi per posisi | | |
| Add and Norm | Stabilitas *training* | | |

### Rumus kunci

$$P(y\mid x)=\prod_t P(y_t\mid y_{<t},x)$$
$$\mathrm{Attn}=\mathrm{softmax}\!\left(\tfrac{QK^\top}{\sqrt{d_k}}+M\right)V$$
$$\mathrm{MHA}=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)W^O$$
$$\mathrm{FFN}(x)=\max(0,xW_1+b_1)W_2+b_2$$
$$\mathcal{L}=-\tfrac{1}{T_y}\sum_t\log P_t[y_t]$$

### Simbol dan parameter dasar

| Simbol | Fungsi | Nilai paper asli |
|---|---|---|
| $N$ | Kedalaman tiap stack | 6 |
| $d_{model}$ | Lebar representasi | 512 |
| $h$ | Jumlah head | 8 |
| $d_k = d_v$ | Dimensi per head | 64 |
| $d_{ff}$ | Lebar FFN | 2048 |
| $P_{drop}$ | Regularisasi | 0.1 |
| $\varepsilon_{ls}$ | Label smoothing | 0.1 |
| $w$ | Warmup steps | 4000 |

### Proses

- **Training:** right shift → encoder → decoder (teacher forcing) → cross-entropy → update.
- **Inference:** encoder sekali → decoder berulang → pilih token → berhenti pada `<eos>`.

### Prinsip yang harus diingat

1. $K$ dan $V$ pada *cross-attention* berasal dari **encoder**; $Q$ dari **decoder**.
2. Bobot *cross-attention* berdimensi $T_y \times T_x$.
3. *Training* decoder paralel; *generation* berurutan.
4. Tanpa informasi posisi, model tidak mengenal urutan.

---

## 10. Asesmen

**Soal 1 (Konseptual).** Mengapa masukan decoder digeser ke kanan **dan** tetap memerlukan *causal mask*? Apa yang terjadi jika salah satunya dihilangkan saat *training*?

**Soal 2 (Analisis dimensi).** Model memiliki $d_{model}=512$, $h=8$, sumber $T_x=7$ token, dan masukan decoder $T_y=5$ token. Tentukan dimensi $Q$, $K$, $V$, dan bobot *attention* untuk satu *head* pada *cross-attention*, serta dimensi keluaran MHA.

**Soal 3 (Numerik).** Diberikan $q=[2,\ 0]$, $K=\begin{bmatrix}1&0\\0&1\end{bmatrix}$, $V=\begin{bmatrix}4&0\\0&4\end{bmatrix}$, $d_k=2$. Hitung bobot *attention* dan vektor konteks.

**Soal 4 (Analisis inference).** Sistem menerjemahkan 100 token sumber menjadi 50 token target secara *greedy*. Berapa kali *encoder* dijalankan, berapa langkah *decoder* (termasuk prediksi `<eos>` sebagai bagian dari 50 token), dan $K,V$ mana yang dapat di-*cache*?

**Soal 5 (Analisis desain).** Sebuah tim ingin membuat sistem peringkasan dokumen. Bandingkan *encoder-decoder* dengan *decoder-only* dari sisi aliran informasi, dan sebutkan satu kondisi yang membuat *encoder-decoder* menarik.

---

## 11. Jawaban dan Pembahasan

### Jawaban 1

*Right shift* membuat posisi $t$ menerima $y_{t-1}$ sebagai masukan untuk memprediksi $y_t$. *Causal mask* mencegah posisi $t$ melihat masukan pada posisi $>t$, yang memuat $y_t$ dan seterusnya.

- **Tanpa mask:** posisi $t$ dapat melihat posisi $t+1$ yang berisi $y_t$, yaitu jawabannya. *Loss* training tampak sangat rendah, tetapi *inference* buruk.
- **Tanpa shift:** posisi $t$ menerima $y_t$ sebagai masukannya sendiri (diagonal *mask* terbuka), sehingga cukup belajar menyalin.

### Jawaban 2

$d_k=d_v=512/8=64$.

| Tensor | Dimensi |
|---|---|
| $Q$ | $5 \times 64$ |
| $K$ | $7 \times 64$ |
| $V$ | $7 \times 64$ |
| Bobot | $5 \times 7$ |
| Keluaran MHA | $5 \times 512$ |

Jumlah baris keluaran mengikuti *query* (decoder), sedangkan jumlah kolom bobot mengikuti *key* (encoder).

### Jawaban 3

1. Skor: $qK^\top=[2,\ 0]$
2. Skala: $[1.414,\ 0]$
3. Eksponensial: $[4.113,\ 1]$, jumlah $5.113$
4. Bobot: $[0.804,\ 0.196]$
5. Konteks: $0.804[4,0]+0.196[0,4]=[3.218,\ 0.782]$

Query lebih cocok dengan key pertama, sehingga value pertama mendominasi. Kontribusi value kedua tidak nol karena *softmax* selalu positif.

### Jawaban 4

- *Encoder*: **1 kali**.
- *Decoder*: **50 langkah**.
- *Cross-attention*: $K,V$ dari $H$ berpanjang 100 dihitung sekali per lapisan dan per *head*, lalu dipakai pada semua langkah.
- *Decoder self-attention*: $K,V$ lama di-*cache* dan bertambah satu posisi tiap langkah.

$Q$ baru tetap dihitung pada setiap langkah.

### Jawaban 5

Pada *encoder-decoder*, dokumen diproses dua arah oleh *encoder*, lalu *decoder* membacanya lewat *cross-attention*. Pada *decoder-only*, dokumen dan ringkasan berada dalam satu sekuens dengan *attention* kausal, sehingga representasi token dokumen tidak melihat token dokumen sesudahnya.

*Encoder-decoder* menarik ketika masukan dan keluaran berbeda jelas (misalnya audio ke teks), ketika konteks dua arah atas masukan penting, atau ketika keluaran *encoder* ingin dipakai ulang. Ini bukan berarti ia selalu lebih unggul; model *decoder-only* besar juga banyak dipakai untuk peringkasan. Pilihan akhir perlu diuji secara empiris pada data dan anggaran komputasi tim.

---

## Catatan Kepatuhan Format

- Dokumen ini adalah *concept document* OKF v0.3: memiliki frontmatter YAML dengan `type`, atribusi klaim melalui `sources` dan *footnote*, serta `status: draft`.
- Tidak ada entri `verified`, karena isi belum ditinjau oleh manusia atau proses independen.
- LaTeX, Mermaid, *callout*, dan `[[#heading]]` adalah ekstensi Obsidian di luar CommonMark/GFM. Spesifikasi OKF menyarankan (SHOULD) agar tidak bergantung pada ekstensi lain, sehingga ini merupakan penyimpangan yang disengaja demi kebutuhan belajar.
- `[[#heading]]` hanya untuk navigasi dalam dokumen dan **bukan** link OKF. Tautan antar-file memakai link Markdown standar.

Kembali ke [indeks bab](index.md).

## Referensi

Rincian sumber ada pada frontmatter `sources`. Bacaan tambahan:

- Jurafsky, D. dan Martin, J. H. *Speech and Language Processing* (draf edisi ke-3): <https://web.stanford.edu/~jurafsky/slp3/>
- Prince, S. J. D. *Understanding Deep Learning*, MIT Press: <https://udlbook.github.io/udlbook/>
- Goodfellow, I., Bengio, Y., dan Courville, A. *Deep Learning*, MIT Press: <https://www.deeplearningbook.org/>
- Spesifikasi OKF: <https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md>

[^vaswani2017]: [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
[^sutskever2014]: [Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215)
[^cho2014]: [RNN Encoder-Decoder](https://arxiv.org/abs/1406.1078)
[^bahdanau2014]: [Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)
[^he2015]: [Deep Residual Learning](https://arxiv.org/abs/1512.03385)
[^ba2016]: [Layer Normalization](https://arxiv.org/abs/1607.06450)
[^xiong2020]: [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)
[^press2016]: [Using the Output Embedding](https://arxiv.org/abs/1608.05859)
[^sennrich2015]: [Subword Units](https://arxiv.org/abs/1508.07909)
[^raffel2019]: [T5](https://arxiv.org/abs/1910.10683)
[^lewis2019]: [BART](https://arxiv.org/abs/1910.13461)
[^jain2019]: [Attention is not Explanation](https://arxiv.org/abs/1902.10186)