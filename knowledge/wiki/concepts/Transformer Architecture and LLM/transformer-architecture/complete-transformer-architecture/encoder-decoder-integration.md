---
id: okf:concept:transformer-llm:transformer-architecture:complete-transformer-architecture:encoder-decoder-integration
title: "Encoder-Decoder Integration"
description: "Materi pembelajaran akademik tentang cara encoder dan decoder Transformer terintegrasi melalui **cross-attention** (cross-attention), dari prasyarat hingga formulasi matematis, contoh numerik, dan evaluasi."
type: "Learning Material"
status: draft
confidence: 0.5
tags: [transformer, encoder-decoder, cross-attention, attention, deep-learning, nlp]
generated:
  by: "claude/sonnet-5.5"
  at: "2026-12-20T00:00:00Z"
x-claude-language: "id"
sources:
  - id: vaswani-2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Attention Is All You Need"
  - id: bahdanau-2014
    resource: https://arxiv.org/abs/1409.0473
    title: "Neural Machine Translation by Jointly Learning to Align and Translate"
  - id: sutskever-2014
    resource: https://arxiv.org/abs/1409.3215
    title: "Sequence to Sequence Learning with Neural Networks"
  - id: cho-2014
    resource: https://arxiv.org/abs/1406.1078
    title: "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation"
  - id: luong-2015
    resource: https://arxiv.org/abs/1508.04025
    title: "Effective Approaches to Attention-based Neural Machine Translation"
  - id: ba-2016
    resource: https://arxiv.org/abs/1607.06450
    title: "Layer Normalization"
  - id: he-2015
    resource: https://arxiv.org/abs/1512.03385
    title: "Deep Residual Learning for Image Recognition"
  - id: xiong-2020
    resource: https://arxiv.org/abs/2002.04745
    title: "On Layer Normalization in the Transformer Architecture"
  - id: raffel-2019
    resource: https://arxiv.org/abs/1910.10683
    title: "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer"
  - id: lewis-2019
    resource: https://arxiv.org/abs/1910.13461
    title: "BART: Denoising Sequence-to-Sequence Pre-training"
  - id: radford-2022
    resource: https://arxiv.org/abs/2212.04356
    title: "Robust Speech Recognition via Large-Scale Weak Supervision"
  - id: shazeer-2019
    resource: https://arxiv.org/abs/1911.02150
    title: "Fast Transformer Decoding: One Write-Head is All You Need"

---

# Integrasi Encoder-Decoder pada Arsitektur Transformer Lengkap

> [!info] Status dokumen
> Dokumen ini dihasilkan oleh model AI dan **belum ditinjau manusia** (tidak ada entri `verified` pada frontmatter). Persamaan dan angka numerik dihitung ulang secara terprogram, tetapi pembaca tetap disarankan memeriksa klaim penting terhadap makalah asli. Catatan kepatuhan OKF dan keterbatasannya ada pada Lampiran A di akhir dokumen.

**Tujuan pembelajaran.** Setelah mempelajari materi ini, pembaca mampu:

1. menjelaskan mengapa arsitektur encoder-decoder membutuhkan mekanisme penghubung antara dua tumpukan lapisan;
2. menurunkan dan menghitung **cross-attention** (*cross-attention*) beserta bentuk (*shape*) semua tensor;
3. menjelaskan peran tiga sub-lapisan decoder dan dua jenis masker (kausal dan *padding*);
4. membedakan fase pelatihan (paralel, *teacher forcing*) dari fase inferensi (autoregresif, *KV cache*);
5. menghitung jumlah parameter dan biaya komputasi komponen integrasi.

---

## 1. Knowledge Prerequisites and Fundamentals

### 1.1 Notasi dan konvensi

Sepanjang dokumen ini digunakan notasi berikut. Matriks ditulis huruf tebal kapital, dan setiap baris matriks mewakili satu posisi (token).

| Simbol | Arti | Ukuran / Nilai pada model dasar |
| --- | --- | --- |
| $x = (x_1,\dots,x_S)$ | urutan token sumber | panjang $S$ |
| $y = (y_1,\dots,y_T)$ | urutan token target | panjang $T$ |
| $d_{\text{model}}$ | dimensi representasi tersembunyi | 512 |
| $h$ | jumlah kepala atensi | 8 |
| $d_k, d_v$ | dimensi kunci dan nilai per kepala | 64 ($=d_{\text{model}}/h$) |
| $d_{ff}$ | dimensi lapisan dalam jaringan umpan-maju | 2048 |
| $N$ | jumlah lapisan encoder (dan decoder) | 6 |
| $\mathbf{M}$ | memori: keluaran lapisan encoder terakhir | $S \times d_{\text{model}}$ |
| $\mathbf{Y}$ | keadaan tersembunyi decoder | $T \times d_{\text{model}}$ |
| $V$ | ukuran kosakata | bergantung tokenizer |

### 1.2 Token dan *embedding*

Model tidak memproses teks mentah, melainkan **token** (potongan kata/subkata) yang dipetakan ke bilangan bulat. Matriks *embedding* $\mathbf{E} \in \mathbb{R}^{V \times d_{\text{model}}}$ memetakan setiap indeks token ke vektor berdimensi $d_{\text{model}}$. Dengan demikian kalimat sepanjang $S$ token menjadi matriks $S \times d_{\text{model}}$.

### 1.3 Aljabar linear yang dibutuhkan

- **Perkalian matriks.** Jika $\mathbf{A} \in \mathbb{R}^{a \times b}$ dan $\mathbf{B} \in \mathbb{R}^{b \times c}$, maka $\mathbf{A}\mathbf{B} \in \mathbb{R}^{a \times c}$. Dimensi dalam $b$ harus sama.
- **Perkalian titik (*dot product*).** $\mathbf{q}\cdot\mathbf{k}=\sum_i q_i k_i$ mengukur kesejajaran dua vektor; nilai besar berarti kedua vektor searah dan berukuran besar.
- **Transpos.** $\mathbf{K}^{\top}$ menukar baris dan kolom, sehingga $\mathbf{Q}\mathbf{K}^{\top}$ memuat perkalian titik antara *setiap* baris $\mathbf{Q}$ dan *setiap* baris $\mathbf{K}$.

### 1.4 Fungsi softmax

Untuk vektor $\mathbf{z}\in\mathbb{R}^n$, softmax mengubahnya menjadi distribusi probabilitas:

$$
\text{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^{n} e^{z_j}}
$$

Semua keluaran positif dan berjumlah 1. Nilai $z_i=-\infty$ menghasilkan bobot tepat 0, sifat yang dipakai oleh **masker**.

### 1.5 Pemodelan probabilistik urutan

Tugas *sequence-to-sequence* memodelkan probabilitas urutan target $y$ yang bersyarat pada urutan sumber $x$. Dengan aturan rantai probabilitas:

$$
P(y \mid x) = \prod_{t=1}^{T} P\left(y_t \mid y_{<t},\, x\right)
$$

Faktorisasi ini disebut **autoregresif**: token ke-$t$ diprediksi dari token target sebelumnya $y_{<t}$ **dan** seluruh sumber $x$. Perhatikan bahwa persamaan ini sudah memuat inti topik: ada dua sumber informasi (target parsial dan sumber), dan integrasi encoder-decoder adalah cara model menyatukan keduanya.

### 1.6 Intuisi atensi: pencarian lunak (*soft lookup*)

Bayangkan sebuah kamus. Ada **kunci** (kata yang dicari), **nilai** (arti kata), dan **kueri** (kata yang Anda tanyakan). Pada kamus biasa, kueri dicocokkan dengan satu kunci persis. Pada atensi, kueri dicocokkan dengan *semua* kunci secara berbobot, dan hasilnya adalah rata-rata berbobot dari semua nilai. Bobot yang tinggi berarti "kunci ini relevan dengan kueri".

### 1.7 Komponen pendukung

| Komponen | Fungsi | Mengapa penting bagi integrasi |
| --- | --- | --- |
| Koneksi residual (*residual connection*)[^he-2015] | $\mathbf{x}+\text{Sublayer}(\mathbf{x})$: menambahkan masukan ke keluaran | Menjaga aliran gradien pada tumpukan dalam; setiap sub-lapisan, termasuk **cross-attention**, dibungkus residual |
| Normalisasi lapisan (*layer normalization*)[^ba-2016] | Menormalkan tiap vektor posisi agar rerata 0 dan varians 1, lalu menskalakan ulang | Menstabilkan pelatihan |
| Jaringan umpan-maju (*feed-forward network*, FFN) | Transformasi non-linear per posisi | Memproses hasil campuran atensi |
| Pengodean posisi (*positional encoding*) | Menyuntikkan informasi urutan | Atensi tidak peka urutan; tanpa posisi, "anjing gigit manusia" sama dengan "manusia gigit anjing" |

### 1.7a Hubungan prasyarat dengan topik utama

Atensi diri (*self-attention*) membuat setiap posisi menyerap informasi dari posisi lain dalam urutan **yang sama**. **cross-attention** memakai mekanisme matematis yang **identik**, tetapi kueri berasal dari satu urutan (target) sedangkan kunci dan nilai berasal dari urutan lain (sumber). Jadi, jika Anda memahami $\text{softmax}(\mathbf{Q}\mathbf{K}^{\top}/\sqrt{d_k})\mathbf{V}$, Anda sudah menguasai 90% mekanisme integrasi; sisanya adalah soal *dari mana* $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$ berasal dan *masker* apa yang dipakai.

---

## 2. Problem Statement dan Motivasi

### 2.1 Masalah yang diselesaikan

Banyak tugas mengubah satu urutan menjadi urutan lain yang **panjang dan strukturnya berbeda**: terjemahan mesin, peringkasan teks, pengenalan ucapan (audio ke teks), dan penjawaban pertanyaan generatif. Tantangannya:

1. panjang sumber $S$ dan target $T$ umumnya tidak sama;
2. urutan kata dapat berubah antar bahasa (reordering);
3. setiap token target mungkin bergantung pada bagian sumber yang berbeda.

### 2.2 Keterbatasan pendekatan sebelumnya

**Encoder-decoder berbasis RNN tanpa atensi.** Pada model awal,[^sutskever-2014][^cho-2014] encoder RNN merangkum seluruh kalimat sumber menjadi **satu vektor berukuran tetap**, lalu decoder RNN menghasilkan target dari vektor itu. Bahdanau dkk. menduga vektor berukuran tetap ini menjadi *bottleneck*, terutama untuk kalimat panjang.[^bahdanau-2014]

**RNN dengan atensi.** Atensi Bahdanau[^bahdanau-2014] dan Luong[^luong-2015] memungkinkan decoder "menengok" semua keadaan tersembunyi encoder pada setiap langkah, sehingga bottleneck berkurang. Namun encoder dan decoder tetap RNN: perhitungan harus berjalan **berurutan** sepanjang waktu, sehingga sulit diparalelkan, dan jalur informasi antar posisi yang berjauhan bisa panjang.

**Transformer.**[^vaswani-2017] Menghilangkan rekurensi dan hanya memakai atensi (ditambah FFN, residual, normalisasi). Seluruh posisi dalam satu urutan diproses paralel pada saat pelatihan, dan jalur antar dua posisi mana pun berpanjang konstan (satu langkah atensi).

### 2.3 Mengapa *integrasi* encoder-decoder menjadi pokok bahasan

Memiliki dua tumpukan lapisan saja tidak cukup. Harus ada **titik pertemuan** yang:

- memberi decoder akses ke **seluruh** representasi sumber (bukan ringkasan tunggal);
- bersifat **selektif**: tiap token target memilih bagian sumber yang relevan;
- dapat **dilatih ujung-ke-ujung** dengan gradien yang mengalir ke encoder;
- tidak membocorkan informasi masa depan target saat pelatihan.

Jawaban Transformer adalah sub-lapisan ****cross-attention**** (disebut *encoder-decoder attention* pada makalah asli) pada setiap lapisan decoder.

### 2.4 Signifikansi praktis

| Domain | Contoh model/arsitektur | Bentuk integrasi |
| --- | --- | --- |
| Terjemahan mesin | Transformer asli[^vaswani-2017] | **cross-attention** pada tiap lapisan decoder |
| Teks-ke-teks umum | T5[^raffel-2019] | Encoder-decoder dengan **cross-attention** |
| Denoising dan generasi | BART[^lewis-2019] | Encoder dua arah, decoder autoregresif dengan **cross-attention** |
| Pengenalan ucapan | Whisper[^radford-2022] | Encoder memproses audio, decoder menghasilkan teks dengan **cross-attention** |

---

## 3. Definisi dan Konsep Inti

### 3.1 Definisi

| Istilah | Definisi |
| --- | --- |
| **Encoder** (pengenkode) | Tumpukan $N$ lapisan yang memetakan urutan sumber $x$ menjadi urutan representasi kontekstual $\mathbf{M}\in\mathbb{R}^{S\times d_{\text{model}}}$. Memakai atensi diri **dua arah** tanpa masker kausal. |
| **Decoder** (pendekode) | Tumpukan $N$ lapisan yang menghasilkan distribusi token target secara autoregresif. Tiap lapisan punya tiga sub-lapisan: atensi diri bertopeng, **cross-attention**, dan FFN. |
| **Memori** $\mathbf{M}$ | Keluaran lapisan encoder terakhir; menjadi sumber kunci dan nilai untuk **cross-attention**. |
| **Atensi diri** (*self-attention*) | Atensi di mana $\mathbf{Q},\mathbf{K},\mathbf{V}$ berasal dari urutan yang sama. |
| **Atensi diri bertopeng** (*masked self-attention*) | Atensi diri decoder dengan masker kausal agar posisi $t$ tidak melihat posisi $>t$. |
| ****cross-attention**** (*cross-attention*) | Atensi di mana $\mathbf{Q}$ dari decoder, sedangkan $\mathbf{K},\mathbf{V}$ dari memori encoder. Titik integrasi encoder-decoder. |
| **Masker kausal** (*causal mask*) | Matriks aditif segitiga yang memberi $-\infty$ pada pasangan (kueri $i$, kunci $j$) dengan $j>i$. |
| **Masker *padding*** | Masker yang menutup posisi *padding* agar tidak diberi bobot atensi. |
| **Teacher forcing** | Saat pelatihan, decoder diberi token target *sebenarnya* (digeser satu posisi) sebagai masukan, bukan prediksinya sendiri. |
| **KV cache** | Penyimpanan kunci dan nilai yang sudah dihitung agar tidak dihitung ulang pada langkah inferensi berikutnya. |

### 3.2 Hubungan antar konsep

```mermaid
flowchart LR
    A["Atensi berskala titik-produk"] --> B["Atensi diri"]
    A --> C["**cross-attention**"]
    B --> D["Encoder: dua arah"]
    B --> E["Decoder: bertopeng kausal"]
    C --> F["Integrasi encoder-decoder"]
    D --> G["Memori M"]
    G --> F
    E --> F
```

Satu operasi dasar (atensi berskala) melahirkan dua varian yang dibedakan **hanya** oleh asal $\mathbf{Q},\mathbf{K},\mathbf{V}$ dan jenis masker.

### 3.3 Kesalahpahaman umum

| Kesalahpahaman | Klarifikasi |
| --- | --- |
| "**cross-attention** adalah operasi yang berbeda dari atensi diri." | Rumusnya sama. Yang berbeda adalah asal masukan: kueri dari target, kunci dan nilai dari sumber. |
| "Decoder hanya melihat vektor ringkasan encoder." | Decoder melihat **seluruh** $S$ vektor posisi pada $\mathbf{M}$, dan memilih secara berbobot. |
| "**cross-attention** perlu masker kausal." | Tidak. Seluruh sumber sudah diketahui; tidak ada kebocoran masa depan. Hanya masker *padding* yang diperlukan. |
| "Tiap lapisan decoder melihat lapisan encoder yang bersesuaian." | Pada Transformer asli, semua lapisan decoder melihat **keluaran lapisan encoder terakhir** yang sama. |
| "Semua lapisan decoder berbagi bobot proyeksi $K,V$ silang." | Tidak. Setiap lapisan punya $\mathbf{W}^K,\mathbf{W}^V$ silang sendiri; hanya $\mathbf{M}$ yang sama. |
| "Encoder-decoder, encoder-saja, dan decoder-saja itu sama." | Berbeda: BERT (encoder-saja), GPT (decoder-saja, tanpa **cross-attention**), T5/BART (encoder-decoder). |
| "Bobot **cross-attention** = penjelasan model." | Bobot atensi adalah *kuantitas internal*; menafsirkannya sebagai penjelasan kausal perlu kehati-hatian. |

---

## 4. Penjelasan Teknis Terperinci

### 4.1 Arsitektur tingkat tinggi

Transformer asli[^vaswani-2017] terdiri atas encoder dan decoder masing-masing $N=6$ lapisan identik secara struktur (parameter berbeda per lapisan).

```mermaid
flowchart LR
    subgraph ENC["Sisi encoder"]
        XS["Token sumber x"] --> XE["Embedding + PE"]
        XE --> EN["Tumpukan N lapisan encoder"]
    end
    EN --> MEM["Memori M berukuran S x d_model"]
    subgraph DEC["Sisi decoder"]
        YS["Token target bergeser ke kanan"] --> YE["Embedding + PE"]
        YE --> DN["Tumpukan N lapisan decoder"]
        DN --> LIN["Linear + Softmax"]
    end
    MEM -.->|"K dan V di setiap lapisan decoder"| DN
    LIN --> OUT["Distribusi token berikutnya"]
```

**Penjelasan diagram.** Jalur kiri mengubah sumber menjadi memori $\mathbf{M}$ satu kali. Jalur kanan mengonsumsi target yang digeser ke kanan (diawali token awal-urutan). Garis putus-putus adalah titik integrasi: $\mathbf{M}$ masuk ke **setiap** lapisan decoder sebagai kunci dan nilai.

### 4.2 Lapisan encoder

Setiap lapisan encoder memiliki dua sub-lapisan:

1. atensi diri multi-head dua arah;
2. FFN per posisi.

Masing-masing dibungkus residual dan normalisasi lapisan. Karena tidak ada masker kausal, token sumber ke-$i$ dapat memperhatikan token sumber mana pun (kecuali *padding*). Hasil setelah $N$ lapisan adalah $\mathbf{M}$: setiap barisnya adalah representasi token sumber yang sudah "kontekstual".

### 4.3 Lapisan decoder dan tiga sub-lapisan

```mermaid
flowchart TB
    IN["Y dari lapisan sebelumnya"] --> SA["1. Masked multi-head self-attention"]
    IN --> ADD1["Add"]
    SA --> ADD1
    ADD1 --> LN1["LayerNorm"]
    LN1 -->|"Q"| CA["2. Multi-head cross-attention"]
    MEM["Memori M dari encoder"] -->|"K dan V"| CA
    LN1 --> ADD2["Add"]
    CA --> ADD2
    ADD2 --> LN2["LayerNorm"]
    LN2 --> FFN["3. Feed-forward network"]
    LN2 --> ADD3["Add"]
    FFN --> ADD3
    ADD3 --> LN3["LayerNorm"]
    LN3 --> OUT["Y keluaran lapisan"]
```

**Penjelasan diagram.**

1. **Atensi diri bertopeng** memberi tiap posisi target konteks dari target sebelumnya, tanpa melihat masa depan.
2. ****cross-attention**** (inti topik): kueri berasal dari keluaran sub-lapisan 1 yang sudah dinormalkan; kunci dan nilai berasal dari $\mathbf{M}$. Di sinilah informasi sumber masuk ke decoder.
3. **FFN** mengolah hasil campuran secara non-linear untuk setiap posisi secara independen.

Urutan ini bermakna: decoder lebih dulu "memahami apa yang sudah ditulis", baru "menengok sumber untuk memutuskan kelanjutan".

### 4.4 Mekanisme **cross-attention** secara rinci

```mermaid
flowchart LR
    Y["Y : T x d_model"] --> WQ["Proyeksi W^Q"]
    M["M : S x d_model"] --> WK["Proyeksi W^K"]
    M --> WV["Proyeksi W^V"]
    WQ --> Q["Q : T x d_k"]
    WK --> K["K : S x d_k"]
    WV --> V["V : S x d_v"]
    Q --> SC["Skor QK transpos dibagi akar d_k : T x S"]
    K --> SC
    SC --> MSK["Tambah masker padding sumber"]
    MSK --> SM["Softmax per baris : T x S"]
    SM --> AV["Kalikan dengan V"]
    V --> AV
    AV --> O["Keluaran : T x d_v"]
```

Alur bentuk tensor (satu kepala):

| Langkah | Operasi | Bentuk hasil |
| --- | --- | --- |
| 1 | $\mathbf{Q}=\mathbf{Y}\mathbf{W}^Q$ | $T\times d_k$ |
| 2 | $\mathbf{K}=\mathbf{M}\mathbf{W}^K$ | $S\times d_k$ |
| 3 | $\mathbf{V}=\mathbf{M}\mathbf{W}^V$ | $S\times d_v$ |
| 4 | $\mathbf{Q}\mathbf{K}^{\top}/\sqrt{d_k}$ | $T\times S$ |
| 5 | softmax per baris | $T\times S$ (tiap baris berjumlah 1) |
| 6 | dikali $\mathbf{V}$ | $T\times d_v$ |

**Kunci pemahaman:** *jumlah baris keluaran mengikuti kueri* ($T$), sedangkan *kolom matriks atensi mengikuti kunci* ($S$). Itulah sebabnya keluaran **cross-attention** dapat ditambahkan ke $\mathbf{Y}$ melalui residual: kedua matriks berukuran $T\times d_{\text{model}}$ (setelah penggabungan kepala).

### 4.5 Dua jenis masker

1. **Masker kausal** hanya pada atensi diri decoder: posisi $i$ tidak boleh melihat $j>i$.
2. **Masker *padding*** pada atensi diri encoder (menutup kolom padding sumber) dan **cross-attention** (menutup kolom padding sumber pada $\mathbf{M}$). Pada atensi diri decoder, padding target ditutup melalui gabungan masker.

Tidak ada masker kausal pada **cross-attention** karena tidak ada informasi target masa depan di $\mathbf{K},\mathbf{V}$ (semuanya berasal dari sumber).

### 4.6 Pelatihan: paralel dengan teacher forcing

Misalkan target sebenarnya $y^*=(y_1^*,\dots,y_T^*)$. Masukan decoder adalah $(\langle\text{bos}\rangle,y_1^*,\dots,y_{T-1}^*)$ dan label adalah $(y_1^*,\dots,y_T^*)$. Berkat masker kausal, **semua $T$ posisi dihitung sekaligus** dalam satu *forward pass* tanpa kebocoran. Fungsi kerugian adalah entropi silang atas seluruh posisi.

### 4.7 Inferensi: autoregresif dengan *KV cache*

```mermaid
sequenceDiagram
    autonumber
    participant U as Pengguna
    participant E as Encoder
    participant C as Cache K V silang
    participant D as Decoder
    U->>E: kalimat sumber x
    E->>E: hitung memori M satu kali
    E->>C: simpan K dan V silang tiap lapisan
    loop sampai token EOS atau panjang maksimum
        D->>C: baca K dan V silang
        D->>D: atensi diri dengan cache prefiks
        D->>D: **cross-attention** lalu FFN
        D-->>U: distribusi token berikutnya
    end
```

**Penjelasan.** Pada inferensi, token dihasilkan satu per satu. Memori $\mathbf{M}$ tidak berubah selama dekoding, sehingga $\mathbf{K}$ dan $\mathbf{V}$ silang di setiap lapisan **cukup dihitung sekali** lalu dipakai ulang. Kunci dan nilai atensi diri decoder juga di-*cache*, tetapi bertambah satu baris tiap langkah. Strategi pemilihan token berikutnya antara lain *greedy*, *sampling*, atau *beam search* (makalah asli memakai beam search berukuran 4 dengan penalti panjang 0,6 untuk terjemahan).[^vaswani-2017]

### 4.8 Varian pos-LN dan pra-LN

Makalah asli memakai **post-LN**: $\text{LayerNorm}(\mathbf{x}+\text{Sublayer}(\mathbf{x}))$. Banyak implementasi modern memakai **pra-LN** (normalisasi sebelum sub-lapisan) karena pelatihan lebih stabil dan kebutuhan *warm-up* berkurang.[^xiong-2020] Integrasi **cross-attention** tidak berubah secara konseptual; hanya letak normalisasi yang berbeda.

### 4.9 Asumsi, kelebihan, dan keterbatasan

| Aspek | Uraian |
| --- | --- |
| **Kelebihan** | Pelatihan paralel; akses langsung ke seluruh sumber; jalur panjang-konstan antar posisi; **cross-attention** selektif per token target. |
| **Kelebihan** | Encoder dua arah memberi representasi sumber yang kaya; cocok untuk tugas dengan masukan lengkap diketahui di awal. |
| **Keterbatasan** | Biaya atensi kuadratik: $O(S^2)$, $O(T^2)$, dan $O(T\cdot S)$ terhadap panjang urutan. |
| **Keterbatasan** | Dekoding autoregresif bersifat berurutan sehingga latensi inferensi tumbuh seiring panjang keluaran. |
| **Keterbatasan** | *Exposure bias*: saat pelatihan decoder melihat token benar, saat inferensi melihat prediksinya sendiri. |
| **Keterbatasan** | Membutuhkan data berpasangan (sumber, target) untuk pelatihan terawasi. |
| **Asumsi** | Sumber diketahui lengkap sebelum dekoding dimulai; kalau tidak (mis. *streaming*), diperlukan modifikasi. |

### 4.10 Tabel kompleksitas

| Komponen | Waktu per lapisan | Memori atensi |
| --- | --- | --- |
| Atensi diri encoder | $O(S^2\, d)$ | $O(S^2)$ |
| Atensi diri decoder | $O(T^2\, d)$ | $O(T^2)$ |
| **cross-attention** | $O(T\,S\,d)$ | $O(T\,S)$ |
| Proyeksi linear dan FFN | $O(n\, d^2)$ dan $O(n\, d\, d_{ff})$ | n/a |

Pada inferensi dengan *KV cache*, **cross-attention** untuk **satu** token baru berbiaya $O(S\,d)$ (setelah proyeksi $\mathbf{K},\mathbf{V}$ di-cache).

### 4.11 Variasi dalam praktik

- **T5**[^raffel-2019]: kerangka teks-ke-teks dengan encoder-decoder.
- **BART**[^lewis-2019]: encoder dua arah, decoder autoregresif; pra-latih dengan merusak teks lalu merekonstruksinya.
- **Whisper**[^radford-2022]: encoder membaca fitur audio, decoder menghasilkan transkripsi dengan **cross-attention**.
- **Efisiensi decoding**: berbagi kunci/nilai antar kepala (*multi-query attention*)[^shazeer-2019] mengurangi ukuran cache.

---

## 5. Formulasi Matematis dan Persamaan

### 5.1 Ringkasan simbol tambahan

| Simbol | Arti |
| --- | --- |
| $\mathbf{Q},\mathbf{K},\mathbf{V}$ | matriks kueri, kunci, nilai |
| $\mathbf{W}^Q_i,\mathbf{W}^K_i,\mathbf{W}^V_i$ | proyeksi kepala ke-$i$, ukuran $d_{\text{model}}\times d_k$ (atau $d_v$) |
| $\mathbf{W}^O$ | proyeksi keluaran, ukuran $hd_v\times d_{\text{model}}$ |
| $\mathbf{B}$ | masker aditif (isinya $0$ atau $-\infty$) |
| $\mathbf{A}$ | matriks bobot atensi, ukuran $T\times S$ pada **cross-attention** |
| $\gamma,\beta$ | parameter skala dan geser *LayerNorm* |
| $\mathbf{PE}$ | matriks pengodean posisi |
| $\mathbf{W}_1,\mathbf{b}_1,\mathbf{W}_2,\mathbf{b}_2$ | parameter FFN |

### 5.2 Embedding dan pengodean posisi sinusoidal

$$
\mathbf{X}^{(0)}=\sqrt{d_{\text{model}}}\;\mathbf{E}[x]+\mathbf{PE}
$$

$$
\mathbf{PE}_{(pos,2i)}=\sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right),\qquad
\mathbf{PE}_{(pos,2i+1)}=\cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
$$

- **Simbol.** $pos$ adalah indeks posisi, $i$ indeks pasangan dimensi, $\mathbf{E}[x]$ baris-baris embedding token.
- **Cara membaca.** "Vektor masukan adalah embedding token yang diskalakan dengan akar $d_{\text{model}}$, ditambah vektor posisi sinus-kosinus."
- **Intuisi.** Tiap dimensi berosilasi dengan panjang gelombang berbeda (dari $2\pi$ hingga $10000\cdot 2\pi$), sehingga setiap posisi memiliki "sidik jari" unik dan offset relatif dapat dinyatakan sebagai fungsi linear.[^vaswani-2017]
- **Asumsi.** Panjang urutan tidak melebihi rentang yang dapat dibedakan; implementasi lain memakai posisi yang dipelajari atau relatif.
- **Peran.** Memberi informasi urutan ke encoder dan decoder, karena atensi sendiri tidak peka urutan. Pada **cross-attention**, **posisi sumber sudah tertanam di $\mathbf{M}$**, dan posisi target tertanam di $\mathbf{Y}$.

### 5.3 Atensi berskala titik-produk

$$
\text{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V})=\text{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^{\top}}{\sqrt{d_k}}+\mathbf{B}\right)\mathbf{V}
$$

- **Simbol.** $\mathbf{Q}\in\mathbb{R}^{n_q\times d_k}$, $\mathbf{K}\in\mathbb{R}^{n_k\times d_k}$, $\mathbf{V}\in\mathbb{R}^{n_k\times d_v}$, $\mathbf{B}\in\mathbb{R}^{n_q\times n_k}$.
- **Cara membaca.** "Hitung kemiripan tiap kueri dengan tiap kunci, skalakan, tambah masker, ubah tiap baris menjadi distribusi, lalu ambil rata-rata berbobot dari nilai."
- **Intuisi.** Baris ke-$i$ dari $\mathbf{A}=\text{softmax}(\cdot)$ adalah distribusi "perhatian" kueri $i$ atas semua kunci. Keluaran baris ke-$i$ adalah kombinasi konveks (bobot non-negatif berjumlah 1) dari baris-baris $\mathbf{V}$.
- **Mengapa dibagi $\sqrt{d_k}$.** Jika komponen $\mathbf{q}$ dan $\mathbf{k}$ independen dengan rerata 0 dan varians 1, maka $\mathbf{q}\cdot\mathbf{k}$ memiliki varians $d_k$. Tanpa pembagian, untuk $d_k$ besar skor mudah sangat besar, softmax menjadi sangat tajam, dan gradien mengecil.[^vaswani-2017]
- **Asumsi dan kondisi.** Kueri dan kunci berdimensi sama ($d_k$); nilai bisa berdimensi $d_v$. Setiap baris $\mathbf{B}$ harus menyisakan minimal satu posisi dengan $0$, jika tidak seluruh baris menjadi $-\infty$ dan softmax tak terdefinisi.
- **Peran.** Operasi inti untuk atensi diri **dan** **cross-attention**.

### 5.4 Atensi multi-head

$$
\text{head}_i=\text{Attention}(\mathbf{Q}\mathbf{W}^Q_i,\;\mathbf{K}\mathbf{W}^K_i,\;\mathbf{V}\mathbf{W}^V_i),\qquad
\text{MHA}(\mathbf{Q},\mathbf{K},\mathbf{V})=\text{Concat}(\text{head}_1,\dots,\text{head}_h)\,\mathbf{W}^O
$$

- **Simbol.** $i=1,\dots,h$; $d_k=d_v=d_{\text{model}}/h$ pada model dasar.
- **Cara membaca.** "Proyeksikan masukan ke $h$ subruang, jalankan atensi di tiap subruang, gabungkan hasilnya, lalu proyeksikan kembali ke $d_{\text{model}}$."
- **Intuisi.** Tiap kepala dapat menyoroti jenis relasi berbeda (mis. relasi sintaktik atau penjajaran kata). Karena $d_k$ diperkecil, total biaya mirip satu kepala berdimensi penuh.[^vaswani-2017]
- **Asumsi.** $d_{\text{model}}$ habis dibagi $h$ (jika memakai konfigurasi standar).
- **Peran.** Setiap sub-lapisan atensi (diri maupun silang) adalah MHA.

### 5.5 Masker

$$
B^{\text{kausal}}_{ij}=\begin{cases}0 & j\le i\\ -\infty & j>i\end{cases}
\qquad
B^{\text{pad}}_{ij}=\begin{cases}0 & \text{kunci } j \text{ bukan padding}\\ -\infty & \text{kunci } j \text{ adalah padding}\end{cases}
$$

- **Cara membaca.** "Masker kausal melarang kueri $i$ melihat kunci di sebelah kanannya; masker padding melarang semua kueri melihat kunci yang hanya pengisi."
- **Intuisi.** Penambahan $-\infty$ sebelum softmax membuat bobot tepat 0 tanpa mengubah normalisasi sisa bobot.
- **Asumsi.** Implementasi nyata memakai angka negatif sangat besar (mis. $-10^9$) sebagai pengganti $-\infty$ demi stabilitas numerik.
- **Peran.** Kausal: atensi diri decoder. Padding: semua atensi yang kuncinya berasal dari urutan ber-padding, **termasuk **cross-attention**** (kunci dari $\mathbf{M}$).

### 5.6 **cross-attention**

$$
\text{CrossAttn}(\mathbf{Y},\mathbf{M})=\text{MHA}\big(\underbrace{\mathbf{Y}}_{\mathbf{Q}},\;\underbrace{\mathbf{M}}_{\mathbf{K}},\;\underbrace{\mathbf{M}}_{\mathbf{V}}\big)\quad\text{dengan}\quad
\mathbf{A}_i=\text{softmax}\!\left(\frac{(\mathbf{Y}\mathbf{W}^Q_i)(\mathbf{M}\mathbf{W}^K_i)^{\top}}{\sqrt{d_k}}+\mathbf{B}^{\text{pad}}\right)\in\mathbb{R}^{T\times S}
$$

- **Simbol.** $\mathbf{Y}\in\mathbb{R}^{T\times d_{\text{model}}}$ dari decoder; $\mathbf{M}\in\mathbb{R}^{S\times d_{\text{model}}}$ dari encoder; $\mathbf{A}_i$ bobot atensi kepala ke-$i$.
- **Cara membaca.** "Setiap posisi target bertanya ke semua posisi sumber, 'bagian sumber mana yang paling relevan bagiku sekarang?', lalu mengambil campuran berbobot informasi sumber."
- **Intuisi.** $\mathbf{A}_i[t,s]$ adalah seberapa besar token target $t$ bersandar pada token sumber $s$. Pada terjemahan, ini menyerupai penjajaran kata (*alignment*) yang dipelajari secara lunak, ide yang diperkenalkan oleh Bahdanau dkk.[^bahdanau-2014]
- **Asumsi.** $\mathbf{M}$ tetap (tidak bergantung $t$) sehingga $\mathbf{K}$, $\mathbf{V}$ dapat di-*cache*; tidak ada masker kausal.
- **Peran.** Satu-satunya jalur langsung bagi informasi sumber untuk masuk ke decoder. Tanpanya decoder hanya menjadi model bahasa tanpa syarat pada $x$.

### 5.7 Jaringan umpan-maju dan normalisasi lapisan

$$
\text{FFN}(\mathbf{x})=\max(0,\;\mathbf{x}\mathbf{W}_1+\mathbf{b}_1)\mathbf{W}_2+\mathbf{b}_2,\qquad
\text{LN}(\mathbf{x})=\gamma\odot\frac{\mathbf{x}-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta
$$

- **Simbol.** $\mathbf{W}_1\in\mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $\mathbf{W}_2\in\mathbb{R}^{d_{ff}\times d_{\text{model}}}$; $\mu,\sigma^2$ rerata dan varians elemen-elemen vektor $\mathbf{x}$ (per posisi); $\epsilon$ konstanta kecil.
- **Cara membaca.** "FFN: naikkan dimensi, terapkan ReLU, turunkan lagi. LN: kurangi rerata, bagi simpangan baku, lalu skala dan geser."
- **Intuisi.** FFN memberi kapasitas non-linear per posisi; LN menjaga skala aktivasi tetap stabil.[^ba-2016]
- **Asumsi.** FFN dan LN bekerja **per posisi**, tidak mencampur posisi. Pencampuran antar posisi hanya terjadi di atensi.
- **Peran.** Bersama atensi membentuk blok dasar Transformer.

### 5.8 Lapisan encoder dan decoder (post-LN, makalah asli)

$$
\begin{aligned}
\mathbf{H}&=\text{LN}\big(\mathbf{X}+\text{MHA}(\mathbf{X},\mathbf{X},\mathbf{X};\,\mathbf{B}^{\text{pad}})\big)\\
\mathbf{X}'&=\text{LN}\big(\mathbf{H}+\text{FFN}(\mathbf{H})\big)
\end{aligned}
\qquad\text{(lapisan encoder)}
$$

$$
\begin{aligned}
\mathbf{Y}_1&=\text{LN}\big(\mathbf{Y}+\text{MHA}(\mathbf{Y},\mathbf{Y},\mathbf{Y};\,\mathbf{B}^{\text{kausal}})\big)\\
\mathbf{Y}_2&=\text{LN}\big(\mathbf{Y}_1+\text{MHA}(\mathbf{Y}_1,\mathbf{M},\mathbf{M};\,\mathbf{B}^{\text{pad}})\big)\\
\mathbf{Y}'&=\text{LN}\big(\mathbf{Y}_2+\text{FFN}(\mathbf{Y}_2)\big)
\end{aligned}
\qquad\text{(lapisan decoder)}
$$

- **Cara membaca.** "Setiap sub-lapisan mengambil masukannya, menjalankan transformasi, menambahkan kembali masukan (residual), lalu menormalkan."
- **Intuisi.** Residual memungkinkan lapisan belajar *perubahan* kecil dari representasi sebelumnya.[^he-2015] Pada decoder, dua kali pencampuran informasi (target lalu sumber) berurutan.
- **Asumsi.** Semua keluaran sub-lapisan berdimensi $d_{\text{model}}$ agar residual valid.
- **Peran.** $\mathbf{M}$ adalah keluaran $\mathbf{X}'$ dari lapisan encoder ke-$N$, dan **masuk ke setiap lapisan decoder** pada baris $\mathbf{Y}_2$.

### 5.9 Distribusi keluaran dan fungsi kerugian

$$
P\left(y_t\mid y_{<t},x\right)=\text{softmax}\big(\mathbf{Y}^{(N)}_{t}\,\mathbf{W}_{\text{out}}+\mathbf{b}\big),\qquad
\mathcal{L}=-\frac{1}{T}\sum_{t=1}^{T}\log P\left(y^*_t\mid y^*_{<t},x\right)
$$

- **Simbol.** $\mathbf{Y}^{(N)}_t$ keadaan decoder terakhir pada posisi $t$; $\mathbf{W}_{\text{out}}\in\mathbb{R}^{d_{\text{model}}\times V}$; $y^*$ token target sebenarnya.
- **Cara membaca.** "Probabilitas token ke-$t$ adalah softmax atas kosakata dari keadaan decoder; kerugian adalah rerata log-kemungkinan negatif token yang benar."
- **Intuisi.** Meminimalkan $\mathcal{L}$ sama dengan memaksimalkan kemungkinan data pada faktorisasi autoregresif di Bagian 1.5. Makalah asli juga membagi bobot antara embedding dan lapisan linear sebelum softmax serta memakai *label smoothing* 0,1.[^vaswani-2017]
- **Asumsi.** *Teacher forcing* saat pelatihan.
- **Peran.** Gradien kerugian mengalir balik melalui **cross-attention** ke encoder, sehingga encoder belajar representasi yang berguna bagi decoder.

### 5.10 Jumlah parameter komponen utama (tanpa bias dan LayerNorm)

$$
P_{\text{MHA}}=4\,d_{\text{model}}^{2},\qquad P_{\text{FFN}}=2\,d_{\text{model}}\,d_{ff}
$$

- **Cara membaca.** "Empat matriks $d\times d$ (Q, K, V, O) untuk atensi; dua matriks untuk FFN."
- **Asumsi.** $hd_k=d_{\text{model}}$; bias, $\gamma,\beta$, dan embedding dikecualikan.
- **Peran.** Dasar perhitungan ukuran model dan biaya. Lapisan decoder memuat **dua** MHA (diri dan silang) sehingga lebih besar daripada lapisan encoder.

---

## 6. Diagram dan Penjelasan Visual

Diagram utama sudah disajikan berdekatan dengan penjelasan teknisnya agar mudah dibaca bersama teks:

| Diagram | Lokasi | Fungsi |
| --- | --- | --- |
| Hubungan antar konsep | Bagian 3.2 | Menunjukkan bahwa atensi diri dan silang berasal dari operasi yang sama |
| Arsitektur tingkat tinggi | Bagian 4.1 | Menunjukkan posisi $\mathbf{M}$ di antara encoder dan decoder |
| Lapisan decoder | Bagian 4.3 | Menunjukkan tiga sub-lapisan dan titik masuk $\mathbf{M}$ |
| Aliran tensor **cross-attention** | Bagian 4.4 | Menunjukkan asal $\mathbf{Q},\mathbf{K},\mathbf{V}$ dan bentuk setiap tensor |
| Urutan inferensi | Bagian 4.7 | Menunjukkan peran *KV cache* pada dekoding autoregresif |

Satu diagram tambahan: ilustrasi pola masker.

```text
Masker kausal (atensi diri decoder, T = 4)       Masker padding sumber (**cross-attention**, S = 4, posisi 4 = padding)
kueri\kunci   1    2    3    4                     kueri\kunci   1    2    3    4
    1         0   -inf -inf -inf                       1         0    0    0   -inf
    2         0    0   -inf -inf                       2         0    0    0   -inf
    3         0    0    0   -inf                       3         0    0    0   -inf
    4         0    0    0    0                        4         0    0    0   -inf
```

**Cara membaca.** Matriks kiri berbentuk segitiga bawah (tiap token hanya melihat dirinya dan sebelumnya). Matriks kanan mempunyai **kolom** yang tertutup: semua kueri target sama-sama dilarang melihat posisi sumber yang hanya *padding*. Perhatikan perbedaan bentuknya: kiri bersegi ($T\times T$), kanan berbentuk $T\times S$.

---

## 7. Contoh Numerik dan Ilustrasi Praktis

### 7.1 Contoh **cross-attention** satu kepala (dihitung langkah demi langkah)

**Setelan.** $d_{\text{model}}=4$, $d_k=d_v=2$, panjang sumber $S=3$, panjang target $T=2$, satu kepala. Angka sengaja dibuat kecil agar dapat dihitung manual.

Memori encoder (baris = token sumber) dan keadaan decoder (baris = posisi target):

$$
\mathbf{M}=\begin{bmatrix}1&0&1&0\\0&1&0&1\\1&1&0&0\end{bmatrix},\qquad
\mathbf{Y}=\begin{bmatrix}1&0&0&1\\0&1&1&1\end{bmatrix}
$$

Matriks proyeksi (ukuran $4\times2$):

$$
\mathbf{W}^Q=\begin{bmatrix}1&0\\0&1\\1&0\\0&1\end{bmatrix},\quad
\mathbf{W}^K=\begin{bmatrix}1&0\\0&1\\0&0\\0&0\end{bmatrix},\quad
\mathbf{W}^V=\begin{bmatrix}1&0\\0&1\\1&1\\0&0\end{bmatrix}
$$

**Langkah 1: kueri.** $\mathbf{Q}=\mathbf{Y}\mathbf{W}^Q$. Karena $\mathbf{W}^Q$ menjumlahkan kolom 1 dengan 3 dan kolom 2 dengan 4:

- baris 1: $[1+0,\;0+1]=[1,1]$
- baris 2: $[0+1,\;1+1]=[1,2]$

$$
\mathbf{Q}=\begin{bmatrix}1&1\\1&2\end{bmatrix}
$$

**Langkah 2: kunci.** $\mathbf{W}^K$ hanya mengambil dua kolom pertama, jadi $\mathbf{K}=\mathbf{M}[:, 1{:}2]$:

$$
\mathbf{K}=\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}
$$

**Langkah 3: nilai.** $\mathbf{V}=\mathbf{M}\mathbf{W}^V=[\,m_1+m_3,\;m_2+m_3\,]$ per baris:

- baris 1: $[1+1,\;0+1]=[2,1]$
- baris 2: $[0+0,\;1+0]=[0,1]$
- baris 3: $[1+0,\;1+0]=[1,1]$

$$
\mathbf{V}=\begin{bmatrix}2&1\\0&1\\1&1\end{bmatrix}
$$

**Langkah 4: skor mentah** $\mathbf{Q}\mathbf{K}^{\top}$:

| | kunci 1 $[1,0]$ | kunci 2 $[0,1]$ | kunci 3 $[1,1]$ |
| --- | --- | --- | --- |
| kueri 1 $[1,1]$ | $1$ | $1$ | $2$ |
| kueri 2 $[1,2]$ | $1$ | $2$ | $3$ |

**Langkah 5: skala** dengan $\sqrt{d_k}=\sqrt2\approx1{,}4142$:

$$
\frac{\mathbf{Q}\mathbf{K}^{\top}}{\sqrt2}\approx\begin{bmatrix}0{,}7071&0{,}7071&1{,}4142\\0{,}7071&1{,}4142&2{,}1213\end{bmatrix}
$$

**Langkah 6: softmax per baris.**

Baris 1: $e^{0{,}7071}\approx2{,}0281$ dan $e^{1{,}4142}\approx4{,}1133$. Jumlah $=2{,}0281+2{,}0281+4{,}1133=8{,}1695$.

$$
\mathbf{A}_{1}\approx[0{,}2483,\;0{,}2483,\;0{,}5035]
$$

Baris 2: $e^{2{,}1213}\approx8{,}3421$. Jumlah $=2{,}0281+4{,}1133+8{,}3421=14{,}4835$.

$$
\mathbf{A}_{2}\approx[0{,}1400,\;0{,}2840,\;0{,}5760]
$$

Setiap baris berjumlah 1 (dibulatkan).

**Langkah 7: keluaran** $\mathbf{O}=\mathbf{A}\mathbf{V}$.

Baris 1: $0{,}2483[2,1]+0{,}2483[0,1]+0{,}5035[1,1]=[0{,}4966+0+0{,}5035,\;0{,}2483+0{,}2483+0{,}5035]\approx[1{,}00,\;1{,}00]$

Baris 2: $0{,}1400[2,1]+0{,}2840[0,1]+0{,}5760[1,1]=[0{,}2800+0+0{,}5760,\;0{,}1400+0{,}2840+0{,}5760]=[0{,}856,\;1{,}000]$

$$
\mathbf{O}\approx\begin{bmatrix}1{,}000&1{,}000\\0{,}856&1{,}000\end{bmatrix}
$$

**Interpretasi.** Kedua token target memberi bobot terbesar pada token sumber ke-3, karena kuncinya $[1,1]$ paling sejajar dengan kueri. Kueri 2 lebih tajam ($0{,}576$ pada token 3) daripada kueri 1 ($0{,}5035$) karena norma kuerinya lebih besar. Keluaran $\mathbf{O}$ berukuran $T\times d_v=2\times2$: **satu vektor konteks sumber untuk setiap posisi target**.

### 7.2 Pengaruh masker *padding*

Misalkan token sumber ke-3 ternyata *padding*. Skor kolom 3 menjadi $-\infty$ sehingga bobotnya 0, dan softmax hanya dihitung atas dua kunci pertama.

- Baris 1: skor $[0{,}7071,\,0{,}7071]$ menghasilkan bobot $[0{,}5,\,0{,}5]$ dan keluaran $0{,}5[2,1]+0{,}5[0,1]=[1{,}000,\,1{,}000]$.
- Baris 2: skor $[0{,}7071,\,1{,}4142]$ menghasilkan bobot $[0{,}3302,\,0{,}6698]$ dan keluaran $0{,}3302[2,1]+0{,}6698[0,1]\approx[0{,}660,\,1{,}000]$.

Tanpa masker, bobot token *padding* ikut menyumbang. Dengan masker, bobot terdistribusi ulang hanya pada token nyata.

### 7.3 Residual dan normalisasi lapisan pada satu vektor

Misalkan keluaran sub-lapisan setelah residual untuk satu posisi adalah $\mathbf{x}=[1,2,3,4]$ (dan $\gamma=1,\beta=0$, $\epsilon$ diabaikan).

- Rerata $\mu=(1+2+3+4)/4=2{,}5$.
- Varians $\sigma^2=\frac{(-1{,}5)^2+(-0{,}5)^2+(0{,}5)^2+(1{,}5)^2}{4}=\frac{5}{4}=1{,}25$, simpangan baku $\approx1{,}1180$.
- $\text{LN}(\mathbf{x})=\frac{[-1{,}5,\,-0{,}5,\,0{,}5,\,1{,}5]}{1{,}1180}\approx[-1{,}3416,\,-0{,}4472,\,0{,}4472,\,1{,}3416]$.

Rerata keluaran 0 dan variansnya 1, sesuai definisi.

### 7.4 Pelacakan bentuk tensor pada model dasar

Misalkan $S=10$ token sumber, $T=7$ token target, $d_{\text{model}}=512$, $h=8$, $d_k=64$.

| Tensor | Bentuk |
| --- | --- |
| $\mathbf{M}$ | $10\times512$ |
| $\mathbf{Y}_1$ (masukan **cross-attention**) | $7\times512$ |
| $\mathbf{Q}$ (semua kepala) | $7\times512$, per kepala $7\times64$ |
| $\mathbf{K}, \mathbf{V}$ (semua kepala) | $10\times512$, per kepala $10\times64$ |
| Skor per kepala | $7\times10$ |
| Keluaran per kepala | $7\times64$ |
| Setelah *concat* ($8\times64$) | $7\times512$ |
| Setelah $\mathbf{W}^O$ | $7\times512$ (cocok untuk residual dengan $\mathbf{Y}_1$) |

### 7.5 Ilustrasi konseptual: terjemahan "Saya suka kopi" menjadi "I like coffee"

> [!warning] Ilustrasi, bukan hasil pengukuran
> Bobot di bawah adalah ilustrasi untuk membangun intuisi, bukan keluaran model nyata.

| Langkah dekoding | Masukan decoder | Token sumber yang kira-kira diperhatikan | Token keluaran |
| --- | --- | --- | --- |
| 1 | awal-urutan | "Saya" (tinggi) | "I" |
| 2 | awal-urutan, "I" | "suka" (tinggi) | "like" |
| 3 | awal-urutan, "I", "like" | "kopi" (tinggi) | "coffee" |
| 4 | ... "coffee" | semua rendah / akhir kalimat | akhir-urutan |

Atensi diri decoder memastikan "like" tahu bahwa "I" sudah ditulis; **cross-attention** memastikan "coffee" diambil dari "kopi".

### 7.6 Contoh biaya: manfaat *KV cache* silang

Lihat Soal 5 pada Bagian 10 untuk perhitungan penuh.

---

## 8. Ringkasan dan Poin Kunci

1. Tugas *sequence-to-sequence* memodelkan $P(y\mid x)=\prod_t P(y_t\mid y_{<t},x)$. Decoder perlu **dua** sumber informasi: target parsial dan sumber.
2. Encoder (dua arah) mengubah $x$ menjadi memori $\mathbf{M}\in\mathbb{R}^{S\times d_{\text{model}}}$ **satu kali**.
3. Decoder terdiri atas tiga sub-lapisan: atensi diri bertopeng, ****cross-attention****, dan FFN, masing-masing dengan residual dan normalisasi.
4. **Integrasi** terjadi pada **cross-attention**: $\mathbf{Q}$ dari decoder, $\mathbf{K},\mathbf{V}$ dari $\mathbf{M}$. Rumusnya sama dengan atensi diri, hanya asal masukan dan jenis masker yang berbeda.
5. Bentuk: **cross-attention** menghasilkan $\mathbf{A}\in\mathbb{R}^{T\times S}$ dan keluaran $T\times d_{\text{model}}$; baris mengikuti kueri.
6. Masker kausal hanya untuk atensi diri decoder; **cross-attention** hanya perlu masker *padding*.
7. Pelatihan paralel dengan *teacher forcing*; inferensi autoregresif dengan *KV cache*, termasuk $\mathbf{K},\mathbf{V}$ silang yang cukup dihitung sekali.
8. Semua lapisan decoder membaca $\mathbf{M}$ yang sama, tetapi memakai proyeksi $\mathbf{W}^K,\mathbf{W}^V$ silang yang berbeda.

**Keterkaitan konsep.** Atensi berskala melahirkan atensi diri dan **cross-attention**. Atensi diri membangun konteks dalam satu urutan, **cross-attention** menjembatani dua urutan. Masker, residual, dan normalisasi membuat jembatan ini valid secara kausal dan stabil secara numerik.

---

## 9. Kartu Referensi Cepat (Cheatsheet)

### Definisi kunci

| Istilah | Singkatnya |
| --- | --- |
| Encoder | $x\to\mathbf{M}$, atensi dua arah, $N$ lapisan |
| Decoder | $(\mathbf{Y},\mathbf{M})\to P(y_t\mid\cdot)$, 3 sub-lapisan per lapisan |
| **Cross-attention** | $\mathbf{Q}$ dari decoder, $\mathbf{K},\mathbf{V}$ dari $\mathbf{M}$ |
| Masker kausal | segitiga bawah, hanya atensi diri decoder |
| Masker padding | menutup kolom *padding* sumber/target |
| Teacher forcing | masukan decoder = target sebenarnya digeser |
| KV cache | simpan $\mathbf{K},\mathbf{V}$ agar tidak dihitung ulang |

### Persamaan penting

$$
\text{Attention}=\text{softmax}\!\left(\tfrac{\mathbf{Q}\mathbf{K}^{\top}}{\sqrt{d_k}}+\mathbf{B}\right)\mathbf{V}
$$

$$
\text{MHA}=\text{Concat}(\text{head}_1..\text{head}_h)\mathbf{W}^O
$$

$$
\mathbf{Y}_2=\text{LN}\big(\mathbf{Y}_1+\text{MHA}(\mathbf{Y}_1,\mathbf{M},\mathbf{M})\big)
$$

$$
P(y\mid x)=\prod_t P(y_t\mid y_{<t},x),\qquad P_{\text{MHA}}=4d^2,\;P_{\text{FFN}}=2d\,d_{ff}
$$

### Bentuk tensor **cross-attention**

| Tensor | Bentuk |
| --- | --- |
| $\mathbf{Y},\mathbf{M}$ | $T\times d$ ; $S\times d$ |
| $\mathbf{Q},\mathbf{K},\mathbf{V}$ per kepala | $T\times d_k$ ; $S\times d_k$ ; $S\times d_v$ |
| $\mathbf{A}$ | $T\times S$ |
| Keluaran | $T\times d$ |

### Proses

- **Pelatihan:** embed sumber dan target (digeser) lalu encoder lalu decoder (paralel) lalu softmax lalu entropi silang.
- **Inferensi:** encoder sekali, cache $\mathbf{K},\mathbf{V}$ silang, lalu loop dekoding token demi token.

### Parameter model dasar[^vaswani-2017]

| Parameter | Nilai | Fungsi |
| --- | --- | --- |
| $N$ | 6 | jumlah lapisan encoder/decoder |
| $d_{\text{model}}$ | 512 | lebar representasi |
| $h$ | 8 | kepala atensi |
| $d_k=d_v$ | 64 | dimensi per kepala |
| $d_{ff}$ | 2048 | lebar FFN |
| dropout | 0,1 | regularisasi |
| label smoothing | 0,1 | regularisasi target |

### Prinsip dasar

1. Baris keluaran atensi mengikuti kueri; kolom bobot mengikuti kunci.
2. **cross-attention** bebas masker kausal; wajib masker padding.
3. Semua lapisan decoder membaca $\mathbf{M}$ lapisan encoder terakhir.
4. Residual dan normalisasi membungkus setiap sub-lapisan.

---

## 10. Penilaian Pengetahuan

Kerjakan tanpa melihat bagian sebelumnya terlebih dahulu. Jawaban tersedia di Bagian 11.

**Soal 1 (Konseptual dan analitis).** Pada **cross-attention** Transformer, dari mana $\mathbf{Q}$, $\mathbf{K}$, dan $\mathbf{V}$ berasal? Misalkan seorang mahasiswa membalik peran: $\mathbf{Q}$ dari memori encoder ($S\times d_{\text{model}}$), sedangkan $\mathbf{K}$ dan $\mathbf{V}$ dari keadaan decoder ($T\times d_{\text{model}}$). Berapa bentuk keluarannya, dan mengapa hal ini bermasalah untuk pembangkitan target?

**Soal 2 (Analitis).** Jelaskan mengapa **cross-attention** tidak memerlukan masker kausal, tetapi tetap membutuhkan masker *padding*. Apa konsekuensinya jika masker *padding* sumber dihilangkan?

**Soal 3 (Numerik).** Pada satu kepala **cross-attention** dengan $d_k=4$, sebuah kueri memiliki skor mentah $\mathbf{q}\cdot\mathbf{k}_1=2$ dan $\mathbf{q}\cdot\mathbf{k}_2=0$ terhadap dua kunci. Nilai $\mathbf{v}_1=[4,0]$ dan $\mathbf{v}_2=[0,4]$. Hitung bobot atensi dan keluaran. Bandingkan dengan bobot jika skor **tidak** diskalakan.

**Soal 4 (Numerik).** Hitung jumlah parameter (tanpa bias, *LayerNorm*, dan embedding) untuk: (a) satu lapisan encoder, (b) satu lapisan decoder, dan (c) seluruh tumpukan encoder dan decoder model dasar ($N=6$, $d_{\text{model}}=512$, $d_{ff}=2048$).

**Soal 5 (Numerik dan analitis).** Sebuah decoder 6 lapisan menghasilkan 20 token dari sumber berpanjang 100 token, dengan $d_{\text{model}}=512$. Bandingkan banyaknya proyeksi token-per-lapisan untuk $\mathbf{K}$ dan $\mathbf{V}$ silang **tanpa** dan **dengan** *cache* pada memori, serta perkiraan FLOP proyeksi tersebut (anggap satu perkalian-tambah $=2$ FLOP). Abaikan komputasi ulang prefiks decoder.

---

## 11. Jawaban dan Penjelasan Penilaian

### Jawaban Soal 1

**Asal masukan.** $\mathbf{Q}$ dihitung dari keadaan decoder $\mathbf{Y}_1$ (yang sudah memuat konteks target), sedangkan $\mathbf{K}$ dan $\mathbf{V}$ dihitung dari memori encoder $\mathbf{M}$:

$$
\mathbf{Q}=\mathbf{Y}_1\mathbf{W}^Q,\quad \mathbf{K}=\mathbf{M}\mathbf{W}^K,\quad \mathbf{V}=\mathbf{M}\mathbf{W}^V
$$

**Jika dibalik.** Skor menjadi $S\times T$ dan keluaran menjadi $S\times d_v$ (jumlah baris mengikuti kueri). Keluaran berpanjang $S$ tidak dapat ditambahkan lewat residual ke $\mathbf{Y}_1$ yang berbentuk $T\times d_{\text{model}}$ (kecuali $S=T$ secara kebetulan). Lebih mendasar lagi, yang diperbarui adalah **posisi sumber**, bukan posisi target, padahal decoder perlu memperbarui representasi *target*. Jadi peran kueri harus dipegang oleh sisi yang representasinya sedang diperkaya, yaitu decoder.

### Jawaban Soal 2

Seluruh sumber $x$ sudah diketahui sebelum dekoding dimulai, dan $\mathbf{K},\mathbf{V}$ hanya berasal dari sumber. Tidak ada token target masa depan yang bocor melalui $\mathbf{M}$, sehingga posisi target ke-$t$ boleh melihat semua posisi sumber. Masker kausal hanya diperlukan untuk atensi diri decoder, karena di sanalah kunci/nilai berasal dari target yang pada saat pelatihan terisi penuh (dengan *teacher forcing*).

Masker *padding* tetap diperlukan karena batch berisi kalimat berpanjang berbeda yang diisi hingga seragam. Posisi *padding* tidak punya makna, tetapi tanpa masker mereka mendapat bobot softmax $>0$, sehingga: (i) bobot atensi terbagi ke posisi kosong dan mengencerkan informasi nyata; (ii) keluaran bergantung pada panjang *padding*, yaitu hasil kalimat yang sama berbeda tergantung kalimat lain dalam batch.

### Jawaban Soal 3

**Dengan skala.** Skor $=[2,0]/\sqrt4=[1,0]$.

$$
a_1=\frac{e^{1}}{e^{1}+e^{0}}=\frac{2{,}71828}{3{,}71828}\approx0{,}7311,\qquad a_2\approx0{,}2689
$$

$$
\mathbf{o}=0{,}7311[4,0]+0{,}2689[0,4]\approx[2{,}924,\;1{,}076]
$$

**Tanpa skala.** Skor $=[2,0]$:

$$
a_1=\frac{e^{2}}{e^{2}+1}=\frac{7{,}389}{8{,}389}\approx0{,}8808,\qquad a_2\approx0{,}1192
$$

**Interpretasi.** Skala $\sqrt{d_k}$ melunakkan distribusi (0,731 vs 0,881). Untuk $d_k$ besar, selisih skor mentah dapat sangat besar sehingga tanpa penskalaan softmax menjadi hampir *one-hot* dan gradien kecil.[^vaswani-2017]

### Jawaban Soal 4

Gunakan $P_{\text{MHA}}=4d_{\text{model}}^2$ dan $P_{\text{FFN}}=2\,d_{\text{model}}\,d_{ff}$.

- $P_{\text{MHA}}=4\times512^2=4\times262{,}144=1{,}048{,}576$.
- $P_{\text{FFN}}=2\times512\times2048=2{,}097{,}152$.

**(a) Lapisan encoder** (1 MHA + 1 FFN): $1{,}048{,}576+2{,}097{,}152=\mathbf{3{,}145{,}728}$.

**(b) Lapisan decoder** (2 MHA + 1 FFN, yaitu diri dan silang): $2\times1{,}048{,}576+2{,}097{,}152=\mathbf{4{,}194{,}304}$.

**(c) Tumpukan penuh:** encoder $6\times3{,}145{,}728=18{,}874{,}368$; decoder $6\times4{,}194{,}304=25{,}165{,}824$; total $\mathbf{44{,}040{,}192}$ parameter (sekitar 44 juta).

**Catatan.** Angka ini tidak mencakup bias, parameter LayerNorm, dan matriks embedding, sehingga **bukan** jumlah parameter total resmi suatu model. Hasil ini menunjukkan bahwa **cross-attention** menambah $1{,}048{,}576$ parameter per lapisan decoder, atau sekitar 25% dari ukuran lapisan decoder.

### Jawaban Soal 5

**Tanpa *cache*.** Pada tiap dari 20 langkah, tiap dari 6 lapisan menghitung ulang $\mathbf{K}$ dan $\mathbf{V}$ untuk 100 token memori:

$$
20\times6\times100=12{,}000\ \text{proyeksi token-per-lapisan}
$$

**Dengan *cache*.** Dihitung sekali untuk tiap lapisan:

$$
6\times100=600
$$

Rasio $12{,}000/600=\mathbf{20}$ kali, sama dengan jumlah langkah dekoding.

**FLOP.** Satu proyeksi token untuk $\mathbf{K}$ dan $\mathbf{V}$ sekaligus memerlukan dua perkalian vektor-matriks $d\times d$, yaitu $2\times(2\,d^2)=4\cdot512^2=1{,}048{,}576$ FLOP.

- Tanpa *cache*: $12{,}000\times1{,}048{,}576\approx1{,}26\times10^{10}$ FLOP.
- Dengan *cache*: $600\times1{,}048{,}576\approx6{,}29\times10^{8}$ FLOP.

Penghematan sekitar $1{,}2\times10^{10}$ FLOP. **Makna:** karena memori tetap selama dekoding, *cache* $\mathbf{K},\mathbf{V}$ silang menghapus pekerjaan berulang secara proporsional dengan panjang keluaran. Harga yang dibayar adalah memori untuk menyimpan $\mathbf{K},\mathbf{V}$ per lapisan.

---

## Referensi

1. Vaswani, A. dkk. (2017). *Attention Is All You Need*. https://arxiv.org/abs/1706.03762
2. Bahdanau, D., Cho, K., Bengio, Y. (2014). *Neural Machine Translation by Jointly Learning to Align and Translate*. https://arxiv.org/abs/1409.0473
3. Sutskever, I., Vinyals, O., Le, Q. V. (2014). *Sequence to Sequence Learning with Neural Networks*. https://arxiv.org/abs/1409.3215
4. Cho, K. dkk. (2014). *Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation*. https://arxiv.org/abs/1406.1078
5. Luong, M.-T., Pham, H., Manning, C. D. (2015). *Effective Approaches to Attention-based Neural Machine Translation*. https://arxiv.org/abs/1508.04025
6. Ba, J. L., Kiros, J. R., Hinton, G. E. (2016). *Layer Normalization*. https://arxiv.org/abs/1607.06450
7. He, K. dkk. (2015). *Deep Residual Learning for Image Recognition*. https://arxiv.org/abs/1512.03385
8. Xiong, R. dkk. (2020). *On Layer Normalization in the Transformer Architecture*. https://arxiv.org/abs/2002.04745
9. Raffel, C. dkk. (2019). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*. https://arxiv.org/abs/1910.10683
10. Lewis, M. dkk. (2019). *BART: Denoising Sequence-to-Sequence Pre-training*. https://arxiv.org/abs/1910.13461
11. Radford, A. dkk. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision*. https://arxiv.org/abs/2212.04356
12. Shazeer, N. (2019). *Fast Transformer Decoding: One Write-Head is All You Need*. https://arxiv.org/abs/1911.02150
13. Open Knowledge Format project. Spesifikasi dan alat rujukan. https://github.com/open-knowledge-format/open-knowledge-format

---

## Lampiran A: Catatan Kepatuhan OKF dan Keterbatasan

> [!success] Hasil validasi
> Bundel ini diperiksa dengan validator referensi resmi (`skills/okf-generate/scripts/validate.py`) dari repositori `open-knowledge-format/open-knowledge-format`, yang menetapkan **OKF versi 0.3**. Hasil: **0 galat, 0 peringatan, bundel konformant** (satu catatan informasi tentang kunci ekstensi telah diperbaiki dengan mengganti nama menjadi `x-claude-language`). Validator hanya memeriksa struktur dan metadata, bukan kebenaran isi.

**Yang diterapkan berdasarkan `SPEC.md`:**

| Ketentuan | Penerapan |
| --- | --- |
| Bundel adalah direktori berkas Markdown dengan frontmatter YAML | `okf-bundle/` berisi `index.md` dan `encoder-decoder-integration.md` |
| `index.md` akar mendeklarasikan `okf_version` (string bertanda kutip) | `okf_version: "0.3"` |
| Konsep wajib memiliki `type`; selebihnya bebas | `type: "Learning Material"`, plus `title`, `description`, `tags` |
| Atribusi lewat catatan kaki yang labelnya sama dengan `sources[].id`, bukan daftar sitasi di badan | 12 entri `sources`, dirujuk dengan `[^id]` |
| `generated.by` dan `generated.at` | `claude/sonnet-5.5`, datetime penuh |
| Tanpa `verified` berarti belum diverifikasi | Tidak ada `verified`; status ditandai di awal dokumen |
| Kunci ekstensi sebaiknya berawalan `x-<produsen>-` | `x-claude-language` |

**Konflik dengan permintaan 1: WikiLinks.** `SPEC.md` menyatakan bahwa hanya tautan `[teks](target)` (dan gaya referensi) yang dianggap tautan di OKF; sintaks seperti `[[wikilinks]]` **bukan tautan** menurut OKF. Karena itu dokumen ini tidak memakai `[[WikiLinks]]`, meskipun diminta untuk Obsidian. Tautan Markdown standar tetap bekerja di Obsidian. Menambahkan WikiLinks di salinan lokal tidak melanggar validasi, tetapi tautan tersebut tidak akan terbaca sebagai relasi oleh konsumen OKF.

**Konflik dengan permintaan 2: ekstensi Markdown.** `SPEC.md` menetapkan badan dokumen sebagai CommonMark dengan tabel GFM dan catatan kaki `[^label]`, dan menyarankan produsen **tidak bergantung pada ekstensi lain**. Callout Obsidian, diagram Mermaid, dan LaTeX yang Anda minta adalah ekstensi seperti itu. Ini hanya anjuran (SHOULD NOT), dan validator tidak menandainya; di alat non-Obsidian elemen tersebut tampil sebagai teks atau blok kode biasa. Seluruh isi tetap terbaca karena penjelasan tertulis menyertai setiap diagram dan persamaan.

**Batas klaim.** Kebenaran konten ilmiah tidak dijamin oleh validator. Angka numerik pada Bagian 7, 10, dan 11 dihitung ulang dengan skrip, sedangkan klaim tentang makalah dirujuk ke sumber yang tercantum dan sebaiknya diperiksa langsung.

[^vaswani-2017]: Attention Is All You Need.
[^bahdanau-2014]: Neural Machine Translation by Jointly Learning to Align and Translate.
[^sutskever-2014]: Sequence to Sequence Learning with Neural Networks.
[^cho-2014]: Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation.
[^luong-2015]: Effective Approaches to Attention-based Neural Machine Translation.
[^ba-2016]: Layer Normalization.
[^he-2015]: Deep Residual Learning for Image Recognition.
[^xiong-2020]: On Layer Normalization in the Transformer Architecture.
[^raffel-2019]: Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer.
[^lewis-2019]: BART: Denoising Sequence-to-Sequence Pre-training.
[^radford-2022]: Robust Speech Recognition via Large-Scale Weak Supervision.
[^shazeer-2019]: Fast Transformer Decoding: One Write-Head is All You Need.
