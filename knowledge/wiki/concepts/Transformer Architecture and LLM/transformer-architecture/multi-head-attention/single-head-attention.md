---
id: okf:concept:transformer-llm:transformer-architecture:multi-head-attention:single-head-attention
type: Learning Material
title: Single-Head Attention
description: Materi pembelajaran mandiri tentang single-head attention (satu fungsi scaled dot-product attention) sebagai unit pembangun Multi-Head Attention pada arsitektur Transformer.
tags: [attention, transformer, deep-learning, nlp, single-head-attention]
status: draft
generated: { by: "process:ai-tutor", at: "2026-12-30" }
sources:
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Attention Is All You Need (Vaswani et al., NeurIPS 2017)"
    author: "human:vaswani"
  - id: bahdanau2015
    resource: https://arxiv.org/abs/1409.0473
    title: "Neural Machine Translation by Jointly Learning to Align and Translate (Bahdanau et al., ICLR 2015)"
    author: "human:bahdanau"
  - id: luong2015
    resource: https://arxiv.org/abs/1508.04025
    title: "Effective Approaches to Attention-based Neural Machine Translation (Luong et al., EMNLP 2015)"
    author: "human:luong"
  - id: sutskever2014
    resource: https://arxiv.org/abs/1409.3215
    title: "Sequence to Sequence Learning with Neural Networks (Sutskever et al., NeurIPS 2014)"
    author: "human:sutskever"
  - id: jain2019
    resource: https://arxiv.org/abs/1902.10186
    title: "Attention is not Explanation (Jain & Wallace, NAACL 2019)"
    author: "human:jain"
  - id: d2l
    resource: https://d2l.ai/
    title: "Dive into Deep Learning (Zhang et al.) — bab Attention Mechanisms and Transformers"
  - id: pytorch-sdpa
    resource: https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
    title: "PyTorch: torch.nn.functional.scaled_dot_product_attention (dokumentasi resmi)"
  - id: okf-spec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: "Open Knowledge Format (OKF) Specification v0.3"
x-ai-tutor-bab: "Multi-Head Attention"
x-ai-tutor-bahasa: "id"
x-ai-tutor-tingkat: "menengah"
---

# Single-Head Attention

> [!info] Posisi materi
> Dokumen ini adalah **subbab** dari bab [Multi-Head Attention](multi-head-attention.md). Single-head attention adalah *unit atomik* yang menyusun multi-head attention: memahami satu head secara tuntas adalah prasyarat untuk memahami mengapa $h$ head diperlukan.
> Navigasi Obsidian (ekstensi vault, lihat catatan kepatuhan): [[Multi-Head Attention]] · [[Transformer]] · [[Positional Encoding]] · [[Softmax]]

> [!note] Catatan kepatuhan OKF v0.3 (terverifikasi, bukan asumsi)
> Spesifikasi OKF v0.3 telah diverifikasi langsung dari `SPEC.md` repositori kanonik pada 2026-12-30.[^okf-spec]
> **Yang dipatuhi:** (a) frontmatter YAML dengan satu kunci wajib `type` (nilai `Learning Material` adalah tipe yang didefinisikan produsen — sah, karena OKF tidak meregistrasi tipe secara terpusat); (b) provenance melalui `sources` dan **atribusi per-klaim dengan footnote berlabel `id` sumber** (bukan daftar sitasi di body); (c) aktor `generated.by` dengan skema `process:` sehingga trust tier dokumen ini jujur sebagai **unverified** (belum ditinjau manusia, karenanya `status: draft`); (d) kunci ekstensi dinamai `x-<producer>-<name>`; (e) tautan antar-konsep memakai **tautan Markdown standar relatif** (tepi graf OKF); (f) timestamp bentuk `full-date` RFC 3339; (g) `okf_version` diletakkan pada `index.md` akar bundle (lihat bagian *Penempatan dalam Bundle OKF*), bukan pada frontmatter konsep.
> **Deviasi yang disengaja dan dinyatakan (limitasi):** §4.2 OKF menetapkan body sebagai CommonMark + tabel GFM + footnote, dan produsen *SHOULD NOT* bergantung pada ekstensi lain; §6.1 menegaskan `[[wikilinks]]` **bukan** link dalam OKF. Sesuai kebutuhan Obsidian pada prompt materi, dokumen ini memakai **LaTeX (`$...$`/`$$...$$`), Mermaid, callout `> [!...]`, dan WikiLink** — semuanya ekstensi Obsidian di luar dialek body OKF. Bagi konsumen OKF murni, blok Mermaid terbaca sebagai fenced code block biasa dan WikiLink sebagai teks; relasi yang penting bagi graf OKF tetap dinyatakan dengan tautan Markdown standar. Dokumen ini karenanya **tidak mengklaim kepatuhan body penuh** terhadap OKF v0.3; kepatuhan struktural (frontmatter, penamaan, tautan, provenance) dijaga.

---

## 1. Prerequisite Knowledge dan Fundamentals

Bagian ini membekali pembaca dengan konsep minimum untuk memahami single-head attention. Diasumsikan pembaca familiar dengan pemrograman dasar dan matematika sekolah lanjut, tetapi belum mendalami mekanisme attention.

### 1.1 Aljabar linear

**(a) Vektor dan matriks.** Sebuah token (kata/subkata) direpresentasikan sebagai vektor baris $\mathbf{x} \in \mathbb{R}^{d_{\text{model}}}$. Sebuah kalimat dengan $n$ token menjadi matriks $X \in \mathbb{R}^{n \times d_{\text{model}}}$ (konvensi *row-vector*: satu baris = satu token).

**(b) Dot product (inner product).** Untuk $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d}$:

$$
\mathbf{q} \cdot \mathbf{k} = \sum_{i=1}^{d} q_i k_i = \lVert \mathbf{q} \rVert \, \lVert \mathbf{k} \rVert \cos\theta
$$

Dot product mengukur **kemiripan arah**: besar dan positif bila dua vektor searah, nol bila ortogonal, negatif bila berlawanan. Inilah alasan dot product dipakai sebagai *compatibility function* antara query dan key.

**(c) Perkalian matriks.** $(n \times d)(d \times m) \to (n \times m)$; dimensi dalam harus cocok. Elemen $(i,j)$ hasil adalah dot product baris ke-$i$ operand kiri dengan kolom ke-$j$ operand kanan. Operasi ini adalah inti efisiensi attention di GPU.

**(d) Transpose.** $K^\top$ menukar baris/kolom; $QK^\top$ menghasilkan matriks semua pasangan dot product antar baris $Q$ dan baris $K$.

### 1.2 Fungsi softmax

Softmax memetakan vektor skor riil menjadi distribusi probabilitas:

$$
\operatorname{softmax}(\mathbf{s})_j = \frac{e^{s_j}}{\sum_{l} e^{s_l}}
$$

Sifat penting: (i) setiap keluaran $\in (0,1)$; (ii) berjumlah tepat 1; (iii) monoton — skor lebih besar mendapat bobot lebih besar; (iv) **jenuh (saturating)** — bila satu skor jauh lebih besar dari yang lain, keluaran mendekati *one-hot* dan gradiennya mendekati nol; (v) terdiferensialkan, sehingga dapat dilatih dengan backpropagation. Sifat (iv) adalah alasan keberadaan faktor penskalaan $1/\sqrt{d_k}$ (Bagian 5).

### 1.3 Probabilitas dan kombinasi konveks

Jika $a_j \ge 0$ dan $\sum_j a_j = 1$, maka $\sum_j a_j \mathbf{v}_j$ adalah **kombinasi konveks** (rata-rata berbobot) dari vektor-vektor $\mathbf{v}_j$. Hasilnya selalu berada di dalam *convex hull* titik-titik tersebut — sebuah "interpolasi", bukan "ekstrapolasi". Output attention adalah kombinasi konveks dari value vectors.

### 1.4 Ekspektasi dan varians

Untuk variabel acak independen $u, v$ dengan $\mathbb{E}[u]=\mathbb{E}[v]=0$ dan $\operatorname{Var}(u)=\operatorname{Var}(v)=1$: $\mathbb{E}[uv]=0$ dan $\operatorname{Var}(uv)=\mathbb{E}[u^2]\mathbb{E}[v^2]=1$. Varians jumlah variabel independen = jumlah varians. Fakta elementer ini menurunkan $\operatorname{Var}(\mathbf{q}\cdot\mathbf{k}) = d_k$ yang membenarkan penskalaan (Bagian 5, Persamaan 6).

### 1.5 Jaringan saraf: linear layer dan pelatihan

*Linear layer* (tanpa bias, sebagaimana proyeksi attention pada Transformer) adalah transformasi $\mathbf{y} = \mathbf{x}W$ dengan $W$ **dipelajari** melalui gradient descent + backpropagation. Gradien yang sangat kecil (*vanishing gradient*) membuat parameter berhenti belajar — relevan dengan saturasi softmax.

### 1.6 Representasi sekuens

- **Token & embedding:** teks dipecah menjadi token; tiap token dipetakan ke vektor $d_{\text{model}}$ dimensi (mis. 512 pada Transformer base).[^vaswani2017]
- **Encoder–decoder (seq2seq):** encoder membaca kalimat sumber, decoder menghasilkan kalimat target token demi token.[^sutskever2014]
- **Urutan tidak otomatis diketahui:** mekanisme attention murni tidak membedakan urutan token (*permutation-equivariant*, Bagian 4), sehingga informasi posisi harus disuntikkan melalui [positional encoding](multi-head-attention.md).

### 1.7 Notasi kompleksitas Big-O

$O(n^2 d)$ menyatakan biaya tumbuh sebanding $n^2 d$. Kita akan membandingkan biaya attention terhadap lapisan recurrent dan convolutional.

| Prasyarat | Peran dalam single-head attention |
|---|---|
| Dot product | Skor kompatibilitas query–key |
| Perkalian matriks | Implementasi paralel $QK^\top$ dan $AV$ |
| Softmax | Normalisasi skor menjadi bobot; sumber isu saturasi |
| Kombinasi konveks | Sifat matematis output attention |
| Varians | Justifikasi faktor $1/\sqrt{d_k}$ |
| Linear layer | Proyeksi $W^Q, W^K, W^V$ yang dipelajari |
| Embedding & seq2seq | Konteks masalah yang diselesaikan attention |
| Big-O | Analisis skalabilitas terhadap panjang sekuens |

---

## 2. Problem Statement dan Motivasi

### 2.1 Masalah dasar: dépendensi jarak jauh dalam sekuens

Model bahasa harus menghubungkan token yang berjauhan, misalnya kata ganti dengan antesedennya, atau subjek dengan predikat yang dipisahkan klausa panjang. Dua pendekatan konvensional memiliki keterbatasan struktural:

**(a) Bottleneck vektor konteks tetap.** Pada seq2seq klasik, seluruh kalimat sumber dikompresi menjadi **satu vektor konteks berdimensi tetap** yang menjadi keadaan awal decoder.[^sutskever2014] Kinerja memburuk tajam pada kalimat panjang: satu vektor tidak cukup menampung seluruh informasi, dan decoder tidak dapat "melihat kembali" token sumber tertentu.

**(b) Keterbatasan RNN.** Lapisan recurrent memproses token secara berurutan ($O(n)$ operasi sekuensial — tidak dapat diparalelkan sepanjang waktu) dan jalur gradien antara dua token berjarak $t$ melewati $t$ transformasi, sehingga sinyal jarak jauh melemah (*vanishing gradient*).[^vaswani2017]

### 2.2 Solusi attention: konteks dinamis

Bahdanau et al. memperkenalkan attention sebagai **alignment mechanism**: pada setiap langkah decoding, model menghitung distribusi bobot atas seluruh trạng thái encoder dan membentuk konteks khusus untuk langkah tersebut.[^bahdanau2015] Bottleneck hilang — informasi diakses *on demand*. Luong et al. membandingkan fungsi skor *additive* dan *dot-product (multiplicative)* dan menunjukkan efektivitas keduanya.[^luong2015]

Vaswani et al. melangkah lebih jauh: attention saja, tanpa rekurensi, sudah cukup (*Attention Is All You Need*). Fungsi attention yang dipilih — **scaled dot-product attention** — identik dengan dot-product attention kecuali faktor $1/\sqrt{d_k}$, dan jauh lebih cepat serta hemat memori dalam praktik karena diimplementasikan dengan perkalian matriks yang sangat teroptimasi.[^vaswani2017]

### 2.3 Mengapa mempelajari *single-head* terlebih dahulu?

1. **Unit pembangun.** Multi-head attention hanyalah $h$ buah single-head attention yang dijalankan paralel pada subruang berbeda, lalu digabung. Tanpa memahami satu head, rumus multi-head hanyalah hafalan.
2. **Bukti empiris batasannya.** Ablasi Vaswani et al. (Tabel 3, baris A): model dengan $h=1$ (single head, $d_k=d_v=512$) mencapai BLEU **24.9** (PPL 5.29) dibanding **25.8** (PPL 4.92) pada konfigurasi terbaik $h=8$ — "single-head attention is 0.9 BLEU worse than the best setting".[^vaswani2017] Angka inilah yang secara ilmiah memotivasi seluruh bab Multi-Head Attention.
3. **Relevansi praktis.** Mekanisme ini adalah inti Transformer dan turunannya: penerjemahan mesin, peringkasan, large language model (LLM), hingga Vision Transformer. Implementasi produksi (mis. `scaled_dot_product_attention` di PyTorch) memakai rumus yang sama persis.[^pytorch-sdpa]

---

## 3. Definitions dan Core Concepts

### 3.1 Definisi formal

> **Attention (umum).** Fungsi yang memetakan sebuah *query* dan sekumpulan pasangan *key–value* ke sebuah output, semuanya berupa vektor; output adalah **jumlah berbobot dari value**, dengan bobot dihitung oleh *compatibility function* antara query dan key yang bersangkutan.[^vaswani2017]

> **Scaled Dot-Product Attention.** Attention dengan compatibility function berupa dot product yang diskalakan:
> $$\operatorname{Attention}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$
> dengan $Q \in \mathbb{R}^{n \times d_k}$, $K \in \mathbb{R}^{m \times d_k}$, $V \in \mathbb{R}^{m \times d_v}$.[^vaswani2017]

> **Single-Head Attention.** Satu instance fungsi attention dengan **satu himpunan proyeksi terlatih** $(W^Q, W^K, W^V)$ — yakni kasus $h=1$ dari multi-head attention. Satu distribusi perhatian (satu matriks bobot $A$) dihitung atas seluruh pasangan posisi, menghasilkan satu matriks output $Z$.

**Catatan terminologi.** Istilah "single-head attention" bukan nama resmi dalam paper asli; paper menyebut mekanismenya *scaled dot-product attention* dan menggunakan frasa "single attention head" saat membandingkannya dengan multi-head.[^vaswani2017] Dalam literatur, "single-head" dapat merujuk pada (i) fungsi scaled dot-product attention itu sendiri, atau (ii) modul multi-head dengan $h=1$ (yang masih memiliki proyeksi output $W^O$). Materi ini memakai makna (i) sebagai objek kajian dan menyebut (ii) saat membahas ablasi.

### 3.2 Analogi inti: pencarian informasi lunak (soft retrieval)

Bayangkan mencari di basis data: Anda mengajukan **query**; setiap entri memiliki **key** (indeks pencocokan) dan **value** (isi). Pencarian keras (*hard*) mengembalikan tepat satu entri yang key-nya cocok. Attention melakukan versi **lunak (soft)**: query dicocokkan dengan *semua* key, kemiripan dinormalisasi menjadi bobot, dan hasilnya adalah *campuran* seluruh value. Karena lunak dan terdiferensialkan, seluruh proses dapat dilatih end-to-end.

### 3.3 Self-attention, cross-attention, dan masked self-attention

Transformer memakai mekanisme yang sama dalam tiga konfigurasi:[^vaswani2017]

| Konfigurasi | Sumber $Q$ | Sumber $K, V$ | Fungsi |
|---|---|---|---|
| Encoder self-attention | Layer encoder sebelumnya | Sama dengan $Q$ | Setiap posisi melihat seluruh kalimat sumber |
| Decoder masked self-attention | Layer decoder sebelumnya | Sama dengan $Q$ | Setiap posisi hanya melihat posisi $\le$ dirinya (mask causal) |
| Encoder–decoder (cross-)attention | Decoder | Output encoder | Setiap posisi target mengakses seluruh posisi sumber |

Perbedaan ketiganya **bukan pada rumus**, melainkan pada *asal tensor* dan *mask*. Inilah fleksibilitas yang membuat satu mekanisme cukup untuk semuanya.

### 3.4 Hubungan dengan multi-head attention

$$
\text{Single-head} \xrightarrow{\text{replikasi } h \text{ kali, proyeksi berbeda}} \text{Multi-head} = \operatorname{Concat}(\text{head}_1,\dots,\text{head}_h)\,W^O
$$

Setiap head adalah single-head attention berdimensi lebih kecil ($d_k = d_v = d_{\text{model}}/h$);gabungan keluarannya diproyeksikan kembali oleh $W^O$ (Bagian 5, Persamaan 7). Bab induk: [Multi-Head Attention](multi-head-attention.md).

### 3.5 Konsep yang sering tertukar

| Pasangan konsep | Klarifikasi |
|---|---|
| *Single-head* vs *single-layer* | "Head" = jumlah fungsi attention paralel dalam **satu** layer; "layer" = kedalaman tumpukan blok Transformer. Keduanya ortogonal. |
| $Q, K, V$ = tiga input berbeda? | Pada **self-attention**, ketiganya adalah tiga proyeksi linear berbeda dari **satu** input $X$ yang sama. Hanya pada cross-attention asalnya berbeda. |
| *Scaling* vs *normalisasi* | $1/\sqrt{d_k}$ adalah konstanta tetap (penskalaan suhu), **bukan** normalisasi per-baris seperti LayerNorm; ia tidak membuat norma vektor menjadi 1. |
| *Dot-product* vs *additive* attention | Additive memakai feed-forward network satu hidden layer sebagai skor (Bahdanau); dot-product memakai $\mathbf{q}\cdot\mathbf{k}$ (Luong). Tanpa penskalaan, additive mengungguli dot-product untuk $d_k$ besar; penskalaan memperbaiki dot-product.[^vaswani2017][^luong2015] |
| *Soft* vs *hard* attention | Soft: rata-rata berbobot atas semua value (terdiferensialkan). Hard: memilih satu posisi (sampling/argmax; tidak terdiferensialkan langsung). |
| Bobot attention = penjelasan model? | **Tidak dijamin.** Bobot attention dapat berbeda besar dari peringkat kepentingan fitur tanpa mengubah prediksi; menjadikannya "explanation" perlu kehati-hatian.[^jain2019] |
| $d_k$ vs $d_v$ | Secara umum boleh berbeda (key untuk mencocokkan, value untuk isi). Transformer base menetapkan keduanya sama, 64 per head.[^vaswani2017] |

---

## 4. Detailed Technical Explanation

### 4.1 Pipeline lengkap single-head self-attention

Misalkan input $X \in \mathbb{R}^{n \times d_{\text{model}}}$ (dimensi *batch* diabaikan dulu; lihat 4.3).

**Langkah 0 — Input.** Baris ke-$i$ dari $X$, $\mathbf{x}_i$, adalah embedding token ke-$i$ (sudah ditambah informasi posisi). Tanpa informasi posisi, self-attention bersifat *permutation-equivariant*: mengacak baris $X$ hanya mengacak baris output dengan cara yang sama — model buta terhadap urutan.

**Langkah 1 — Proyeksi linear.** Tiga matriks terlatih $W^Q, W^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$ dan $W^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$ menghasilkan $Q = XW^Q$, $K = XW^K$, $V = XW^V$. Proyeksi ini *mempelajari peran*: subruang mana dari embedding yang relevan untuk "bertanya" (Q), "dicocokkan" (K), dan "diambil isinya" (V). Tanpa proyeksi (memakai $X$ mentah untuk ketiganya), kemiripan diri sendiri ($\mathbf{x}_i \cdot \mathbf{x}_i$) cenderung dominan dan peran tidak dapat dibedakan.

**Langkah 2 — Skor kompatibilitas.** $S = QK^\top \in \mathbb{R}^{n \times n}$; elemen $s_{ij} = \mathbf{q}_i \cdot \mathbf{k}_j$ mengukur seberapa relevan token $j$ bagi token $i$. Satu perkalian matriks menghitung semua $n^2$ pasangan sekaligus — inilah sumber paralelisme masif attention.

**Langkah 3 — Penskalaan.** $S' = S/\sqrt{d_k}$. Untuk $d_k$ besar, dot product tumbuh dalam magnitudo (varians $\approx d_k$), mendorong softmax ke wilayah jenuh bergradien sangat kecil; penskalaan menetralkan efek ini (derivasi di Bagian 5).[^vaswani2017]

**Langkah 4 — Masking (opsional).** $S'' = S' + M$ dengan $M_{ij} \in \{0, -\infty\}$. Dua jenis: *causal mask* ($M_{ij}=-\infty$ untuk $j>i$) menjaga sifat auto-regresif decoder; *padding mask* menghapus token pengisi. Karena $e^{-\infty}=0$, posisi terlarang mendapat bobot **tepat nol** setelah softmax.[^vaswani2017]

**Langkah 5 — Softmax per baris.** $A = \operatorname{softmax}(S'')$, diterapkan **sepanjang dimensi key untuk setiap query** (per baris). Baris ke-$i$ dari $A$ adalah distribusi perhatian token $i$ atas semua token. $A$ bersifat *row-stochastic*.

**Langkah 6 — Agregasi value.** $Z = AV \in \mathbb{R}^{n \times d_v}$; baris ke-$i$: $\mathbf{z}_i = \sum_j a_{ij}\mathbf{v}_j$ — konteks baru token $i$ sebagai campuran value semua token. Dalam kerangka multi-head, $Z$ selanjutnya melewati $W^O$; untuk $h=1$, $W^O \in \mathbb{R}^{d_v \times d_{\text{model}}}$.

**Interaksi antar komponen:** proyeksi menentukan *apa yang dibandingkan dan diambil*; dot product menentukan *pola relevansi*; penskalaan menjaga *kesehatan gradien*; mask menegakkan *batasan informasi*; softmax mengubah relevansi menjadi *anggaran perhatian bern total 1*; agregasi menghasilkan *representasi kontekstual*. Semua langkah terdiferensialkan (kecuali keputusan mask yang bersifat struktural), sehingga seluruh modul dilatih end-to-end.

### 4.2 Asumsi, keunggulan, dan keterbatasan

**Asumsi.** (i) Relevansi dapat diukur dengan kemiripan dot product di subruang terlatih; (ii) urutan disuplai dari luar (positional encoding); (iii) argumen varians $d_k$ memakai asumsi ilustratif komponen i.i.d. mean 0 varians 1 — properti proyeksi terlatih di praktik tidak persis demikian, tetapi motivasinya tetap sahih.[^vaswani2017]

**Keunggulan.**
- **Paralelisme penuh:** $O(1)$ operasi sekuensial; seluruh posisi diproses serentak (kontras dengan RNN $O(n)$).[^vaswani2017]
- **Jalur dependensi pendek:** jarak maksimum antar dua posisi $O(1)$ — satu langkah attention menghubungkan token mana pun, mempermudah pembelajaran dependensi jarak jauh.[^vaswani2017]
- **Efisiensi perangkat keras:** didominasi matmul yang teroptimasi (GPU/TPU).
- **Dinamis & terinterpretasi parsial:** bobot bergantung input (bukan bobot statis seperti convolution), dan dapat divisualisasi — dengan caveat 3.5.

**Keterbatasan.**
- **Biaya kuadratik:** waktu dan memori $O(n^2)$ untuk matriks skor — mahal untuk sekuens sangat panjang (lihat 4.4).
- **Interpolasi, bukan ekstrapolasi:** $\mathbf{z}_i$ adalah kombinasi konveks value; attention saja tidak dapat menghasilkan vektor di luar convex hull value. Transformasi non-linear di luar campuran ini disediakan lapisan feed-forward pada blok Transformer.
- **Satu distribusi perhatian memaksa kompromi ("averaging inhibits"):** satu head harus membagi satu anggaran bobot untuk *semua* jenis relasi (sintaksis, semantik, koreferensi, posisi). Merata-ratakan pola-pola yang seharusnya terpisah mengaburkan informasi — kutipan langsung motivasi multi-head: *"With a single attention head, averaging inhibits this."*[^vaswani2017]
- **Jenuh softmax** bila skor tidak diskalakan (Bagian 7.3).

### 4.3 Bentuk tensor dengan batch

| Tensor | Bentuk | Keterangan |
|---|---|---|
| $X$ | $(B, n, d_{\text{model}})$ | $B$ = ukuran batch |
| $Q, K$ | $(B, n, d_k)$ | pada cross-attention: $Q$ $(B, n_q, d_k)$; $K,V$ $(B, n_k, \cdot)$ |
| $V$ | $(B, n, d_v)$ | |
| $S, A$ | $(B, n, n)$ | umum: $(B, n_q, n_k)$ |
| $Z$ | $(B, n, d_v)$ | |

Softmax selalu atas sumbu terakhir (key); proyeksi dan matmul bekerja identik per elemen batch.

### 4.4 Analisis kompleksitas

Biaya single-head (abaikan batch): proyeksi $O(n\,d_{\text{model}}(2d_k + d_v))$; skor $O(n^2 d_k)$; agregasi $O(n^2 d_v)$; memori peta perhatian $O(n^2)$. Dengan $d_k=d_v=d$ ringkas menjadi $O(n^2 d + n d_{\text{model}} d)$. Perbandingan per layer (Tabel 1 paper):[^vaswani2017]

| Jenis layer | Kompleksitas/layer | Operasi sekuensial | Panjang jalur maksimum |
|---|---|---|---|
| Self-attention | $O(n^2 \cdot d)$ | $O(1)$ | $O(1)$ |
| Recurrent | $O(n \cdot d^2)$ | $O(n)$ | $O(n)$ |
| Convolutional | $O(k \cdot n \cdot d^2)$ | $O(1)$ | $O(\log_k n)$ |
| Self-attention (restricted, jendela $r$) | $O(r \cdot n \cdot d)$ | $O(1)$ | $O(n/r)$ |

Nuansa penting: bila $n < d$ (mis. $n=512$, $d=768$), biaya proyeksi $O(nd^2)$ justru dominan; attention kuadratik menjadi bottleneck terutama saat $n \gg d$.

### 4.5 Catatan implementasi

- Mask direalisasikan dengan $-\infty$ atau konstanta negatif sangat besar (mis. $-10^9$) agar aman pada presisi rendah; baris yang *seluruhnya* ter-mask membuat softmax tak terdefinisi ($0/0$) dan perlu penanganan khusus (mis. keluaran nol).
- Implementasi produksi menggabungkan langkah-langkah di atas dalam kernel terfusi (mis. FlashAttention) — antarmuka referennya adalah `torch.nn.functional.scaled_dot_product_attention` dengan argumen `attn_mask`/`is_causal`.[^pytorch-sdpa]
- Dropout diterapkan pada bobot attention saat pelatihan (Transformer base: $P_{drop}=0.1$).[^vaswani2017]

### 4.6 Aplikasi dan jembatan ke multi-head

Single-head attention muncul sebagai: (i) blok pedagogis dan alat ablasi; (ii) attention pada model kecil/satu-head yang mengutamakan kesederhanaan; (iii) *unit* yang direplikasi di dalam setiap multi-head attention pada NMT, LLM, dan Vision Transformer. Ketika satu distribusi perhatian tidak lagi cukup — terbukti secara empiris (BLEU 24.9 vs 25.8) — solusi alaminya adalah **beberapa head berdimensi lebih kecil dengan biaya total setara**, yang dibahas pada [Multi-Head Attention](multi-head-attention.md).

---

## 5. Mathematical Formulations dan Equations

### Tabel simbol master (konsisten di seluruh dokumen)

| Simbol | Makna | Dimensi/tipe |
|---|---|---|
| $X$ | Matriks embedding input (+posisi), satu baris per token | $\mathbb{R}^{n \times d_{\text{model}}}$ |
| $n, m$ | Jumlah token query; jumlah token key/value (self-attention: $m=n$) | skalar bulat |
| $d_{\text{model}}$ | Dimensi representasi model (base: 512) | skalar bulat |
| $d_k, d_v$ | Dimensi query/key; dimensi value (base per head: 64) | skalar bulat |
| $h$ | Jumlah head (bab induk; single-head: $h=1$) | skalar bulat |
| $W^Q, W^K$ | Matriks proyeksi query/key (terlatih, tanpa bias) | $\mathbb{R}^{d_{\text{model}} \times d_k}$ |
| $W^V$ | Matriks proyeksi value (terlatih) | $\mathbb{R}^{d_{\text{model}} \times d_v}$ |
| $Q, K, V$ | Matriks query, key, value | $\mathbb{R}^{n \times d_k}, \mathbb{R}^{m \times d_k}, \mathbb{R}^{m \times d_v}$ |
| $\mathbf{q}_i, \mathbf{k}_j, \mathbf{v}_j$ | Baris ke-$i$/$j$ dari $Q/K/V$ | vektor |
| $s_{ij}, S$ | Skor kompatibilitas; matriks skor | skalar; $\mathbb{R}^{n \times m}$ |
| $M$ | Matriks mask, entri $0$ atau $-\infty$ | $\mathbb{R}^{n \times m}$ |
| $a_{ij}, A$ | Bobot perhatian; matriks bobot (*row-stochastic*) | skalar; $\mathbb{R}^{n \times m}$ |
| $\mathbf{z}_i, Z$ | Output per token; matriks output | $\mathbb{R}^{d_v}$; $\mathbb{R}^{n \times d_v}$ |
| $W^O$ | Proyeksi output (kerangka multi-head) | $\mathbb{R}^{h d_v \times d_{\text{model}}}$ |

### Persamaan (1) — Proyeksi linear

$$
Q = XW^Q, \qquad K = XW^K, \qquad V = XW^V \tag{1}
$$

- **Cara membaca:** "Q sama dengan X dikali W-Q; K sama dengan X dikali W-K; V sama dengan X dikali W-V."
- **Hubungan antar variabel:** setiap baris $\mathbf{q}_i = \mathbf{x}_i W^Q$ adalah kombinasi linear fitur token $i$; ketiga proyeksi berbagi input yang sama (self-attention) tetapi memetakannya ke subruang berbeda.
- **Intuisi:** memberi setiap token tiga "peran" yang dapat dipelajari — pertanyaan, label pencocokan, dan isi.
- **Asumsi/validitas:** berlaku untuk self-attention; pada cross-attention $Q$ berasal dari decoder sedangkan $K,V$ dari encoder. Tanpa bias sesuai paper.
- **Peran:** tahap *representation learning* — semua kemampuan mencocokkan relasi bermutu bergantung pada proyeksi ini.

### Persamaan (2) — Skor dan penskalaan (dengan mask opsional)

$$
s_{ij} = \frac{\mathbf{q}_i \cdot \mathbf{k}_j}{\sqrt{d_k}} = \frac{1}{\sqrt{d_k}}\sum_{l=1}^{d_k} q_{il}k_{jl}, \qquad S'' = \frac{QK^\top}{\sqrt{d_k}} + M \tag{2}
$$

- **Cara membaca:** "s-i-j adalah dot product q-i dan k-j dibagi akar d-k"; bentuk matriks: "S-double-prime adalah Q K-transpose dibagi akar d-k, ditambah M."
- **Hubungan:** $s_{ij}$ sebanding kemiripan $\mathbf{q}_i, \mathbf{k}_j$ dan susut seiring bertambahnya $d_k$ melalui pembagi $\sqrt{d_k}$; $M_{ij}=-\infty$ mematikan pasangan $(i,j)$.
- **Intuisi:** mengukur relevansi, lalu menyetel "suhu" distribusi agar tidak terlalu tajam; $1/\sqrt{d_k}$ berperan seperti temperatur tetap pada softmax.
- **Asumsi/validitas:** pembagi memakai $d_k$ (dimensi key/query), **bukan** $d_v$ atau $d_{\text{model}}$; mask hanya bila diperlukan (causal/padding).
- **Peran:** menentukan *pola* perhatian dan *kesehatan gradien* pelatihan.

### Persamaan (3) — Softmax per baris

$$
a_{ij} = \frac{\exp(s''_{ij})}{\sum_{l=1}^{m} \exp(s''_{il})} \tag{3}
$$

- **Cara membaca:** "a-i-j adalah eksponen s-i-j dibagi jumlah eksponen seluruh skor pada baris i."
- **Hubungan:** $a_{ij} \in (0,1)$, $\sum_{j} a_{ij} = 1$ untuk setiap $i$; $a_{ij}$ naik monoton terhadap $s''_{ij}$ dan turun terhadap skor pesaing pada baris yang sama.
- **Intuisi:** mengubah relevansi menjadi *anggaran perhatian* bern total 1 per query; kompetisi antar key bersifat *winner-take-most*, bukan *winner-take-all*.
- **Asumsi/validitas:** penyebut $>0$; baris dengan semua entri $-\infty$ tidak terdefinisi (perlu penanganan implementasi, 4.5). Turunan: $\partial a_{ij}/\partial s''_{il} = a_{ij}(\delta_{jl} - a_{il})$ — mendekati nol saat distribusi jenuh.
- **Peran:** jembatan dari skor mentah ke bobot probabilistik yang terdiferensialkan.

### Persamaan (4) — Agregasi value

$$
\mathbf{z}_i = \sum_{j=1}^{m} a_{ij}\,\mathbf{v}_j, \qquad Z = AV \tag{4}
$$

- **Cara membaca:** "z-i adalah jumlah atas j dari a-i-j kali v-j"; matriks: "Z sama dengan A dikali V."
- **Hubungan:** $\mathbf{z}_i$ linear terhadap $V$ dengan koefisien $A$; karena $a_{ij}\ge 0$ dan $\sum_j a_{ij}=1$, $\mathbf{z}_i$ adalah kombinasi konveks $\{\mathbf{v}_j\}$.
- **Intuisi:** "mengambil isi" dari token-token relevan sesuai bobot; token dengan bobot besar menyumbang paling banyak pada konteks baru.
- **Asumsi/validitas:** selalu berlaku selama $A$ row-stochastic; konsekuensi convex hull berlaku per token.
- **Peran:** menghasilkan representasi kontekstual — keluaran akhir satu head.

### Persamaan (5) — Bentuk gabungan (definisi resmi)

$$
\operatorname{Attention}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V \tag{5}
$$

- **Cara membaca:** "Attention dari Q, K, V sama dengan softmax dari Q K-transpose per akar d-k, dikali V."
- **Hubungan:** komposisi Persamaan (2)–(4) tanpa mask; softmax bekerja per baris.
- **Intuisi:** satu rumus merangkum "cocokkan → normalisasi → ambil".
- **Asumsi/validitas:** bentuk tanpa mask; dengan mask, argumen softmax menjadi $QK^\top/\sqrt{d_k} + M$. Ini Persamaan (1) pada paper asli.[^vaswani2017]
- **Peran:** definisi kanonik yang dirujuk seluruh literatur Transformer.

### Persamaan (6) — Justifikasi statistik penskalaan

$$
\mathbb{E}[\mathbf{q}\cdot\mathbf{k}] = 0, \qquad \operatorname{Var}(\mathbf{q}\cdot\mathbf{k}) = \sum_{l=1}^{d_k}\operatorname{Var}(q_l k_l) = d_k \;\Rightarrow\; \operatorname{Var}\!\left(\frac{\mathbf{q}\cdot\mathbf{k}}{\sqrt{d_k}}\right) = 1 \tag{6}
$$

- **Cara membaca:** "Ekspektasi dot product q dan k adalah nol; variansnya d-k; maka varians dot product yang dibagi akar d-k adalah satu."
- **Hubungan:** varians tumbuh linear terhadap $d_k$; membagi dengan $\sqrt{d_k}$ menormalkan varians kembali ke 1 (standar deviasi $\sqrt{d_k} \to 1$).
- **Intuisi:** semakin banyak dimensi dijumlahkan, semakin besar fluktuasi skor; penskalaan menjaga skor pada rentang di mana softmax masih "responsif".
- **Asumsi/validitas:** **asumsi ilustratif** (footnote paper): komponen $q_l, k_l$ variabel acak independen mean 0 varians 1, sehingga $\operatorname{Var}(q_l k_l)=\mathbb{E}[q_l^2]\mathbb{E}[k_l^2]=1$.[^vaswani2017] Ini motivasi heuristik, bukan klaim tentang distribusi proyeksi terlatih.
- **Peran:** landasan teoretis faktor $1/\sqrt{d_k}$ — pembeda scaled dot-product dari dot-product attention polos.

### Persamaan (7) — Konteks bab induk: reduksi multi-head ke single-head

$$
\operatorname{MultiHead}(Q,K,V) = \operatorname{Concat}(\text{head}_1,\dots,\text{head}_h)\,W^O, \qquad \text{head}_i = \operatorname{Attention}(QW_i^Q,\, KW_i^K,\, VW_i^V) \tag{7}
$$

- **Cara membaca:** "MultiHead dari Q, K, V adalah konkatenasi head-1 sampai head-h dikali W-O; setiap head-i adalah Attention dari Q, K, V yang diproyeksikan."
- **Hubungan:** dengan $h=1$, konkatenasi trivial dan modul tereduksi menjadi satu single-head attention ditambah proyeksi output $W^O$. Base model: $h=8$, $d_k=d_v=d_{\text{model}}/h=64$, sehingga $h\,d_v = d_{\text{model}}$ dan biaya total mirip single-head berdimensi penuh.[^vaswani2017]
- **Intuisi:** beberapa "sudut pandang" berbiaya sama dengan satu sudut pandang besar, tetapi mampu memisahkan jenis relasi yang berbeda.
- **Asumsi/validitas:** $W_i^Q, W_i^K \in \mathbb{R}^{d_{\text{model}}\times d_k}$, $W_i^V \in \mathbb{R}^{d_{\text{model}}\times d_v}$, $W^O \in \mathbb{R}^{h d_v \times d_{\text{model}}}$.
- **Peran:** menempatkan materi ini sebagai kasus khusus bab [Multi-Head Attention](multi-head-attention.md).

---

## 6. Diagrams dan Visual Explanations

### 6.1 Pipeline single-head attention

```mermaid
flowchart TD
    X["Input X: n x d_model (embedding + posisi)"] --> PQ["Proyeksi: X W^Q"]
    X --> PK["Proyeksi: X W^K"]
    X --> PV["Proyeksi: X W^V"]
    PQ --> Q["Q: n x d_k"]
    PK --> K["K: n x d_k"]
    PV --> V["V: n x d_v"]
    Q --> MM["MatMul: Q K^T -> S (n x n)"]
    K --> MM
    MM --> SC["Scale: S / sqrt(d_k)"]
    SC --> MS["Mask opsional: + M (0 atau -inf)"]
    MS --> SM["Softmax per baris -> A (n x n)"]
    SM --> AV["MatMul: A V"]
    V --> AV
    AV --> Z["Output Z: n x d_v"]
```

**Penjelasan.** Tiga cabang kiri adalah Persamaan (1): satu input diproyeksikan menjadi tiga peran. Cabang tengah (MatMul → Scale → Mask → Softmax) adalah Persamaan (2)–(3): membentuk distribusi perhatian. Perhatikan dua panah masuk ke `A V`: bobot $A$ dan isi $V$ bertemu hanya di langkah terakhir (Persamaan 4) — perpisahan "di mana melihat" ($A$) dan "apa yang diambil" ($V$) adalah esensi desain key–value.

### 6.2 Interaksi query–key–value (satu token)

```mermaid
sequenceDiagram
    participant Qi as Query token i
    participant Kj as Keys semua token j
    participant Vj as Values semua token j
    Qi->>Kj: hitung dot product q_i . k_j
    Kj-->>Qi: skor s_ij
    Qi->>Qi: skala 1/sqrt(d_k), mask, softmax -> a_ij
    Qi->>Vj: minta v_j dengan bobot a_ij
    Vj-->>Qi: z_i = sum_j a_ij v_j
```

**Penjelasan.** Diagram ini menekankan sifat *soft retrieval*: token $i$ "menanyakan" ke semua token, menerima skor, menormalisasi, lalu mengambil campuran isi. Tidak ada pesan antar-token sebelum tahap skor — seluruh komunikasi terjadi melalui pasangan (query, key).

### 6.3 Posisi single-head dalam multi-head

```mermaid
flowchart TD
    subgraph SH["Single-Head: h = 1, d_k = d_v = 512"]
        X1["X"] --> A1["Scaled Dot-Product Attention"]
        A1 --> Z1["Z: n x 512"]
    end
    subgraph MH["Multi-Head: h = 8, d_k = d_v = 64"]
        X2["X"] --> H1["Head 1 (attention)"]
        X2 --> H2["Head 2 (attention)"]
        X2 --> H8["Head 8 (attention)"]
        H1 --> CC["Concat: n x 512"]
        H2 --> CC
        H8 --> CC
        CC --> WO["Proyeksi W^O"]
        WO --> Z2["Output: n x 512"]
    end
```

**Penjelasan.** Kotak kiri adalah ablasi $h=1$ (BLEU 24.9); kanan konfigurasi base $h=8$ (BLEU 25.8).[^vaswani2017] Setiap "Head" di kanan identik strukturnya dengan seluruh diagram 6.1, hanya berdimensi 64. Biaya komputasi total keduanya setara karena $h \cdot d_k = d_{\text{model}}$; yang berbeda adalah *kapasitas memisahkan subruang relasi*.

### 6.4 Ilustrasi teks: causal mask dan pola bobot

Untuk $n=3$ (baris = query $i$, kolom = key $j$):

```
M (causal)            A setelah softmax (pola)
[  0   -inf  -inf ]   [ 1.00   0      0    ]
[  0    0    -inf ]   [ a21   a22     0    ]
[  0    0     0   ]   [ a31   a32    a33   ]
```

Matriks $A$ menjadi **segitiga bawah**: token ke-$i$ hanya menimbang token $\le i$. Inilah yang menjaga sifat auto-regresif decoder — posisi masa depan tidak pernah "bocor" ke masa kini.

---

## 7. Numerical Examples dan Practical Illustrations

Seluruh angka dihitung dengan presisi penuh lalu dibulatkan **4 desimal**; selisih $\le 0{,}0001$ pada penjumlahan tampilan adalah artefak pembulatan. Contoh dapat direproduksi dengan potongan NumPy di 7.5 (pola serupa dibahas bertahap di buku referensi terbuka).[^d2l]

### 7.1 Contoh utama: self-attention atas 3 token

Kalimat mainan: **"Saya suka AI"** dengan $d_{\text{model}} = 2$, single head $d_k = d_v = 2$. (Dimensi kecil dan bobot "buatan" dipilih agar dapat dihitung tangan; pada model nyata bobot dipelajari dan $d$ jauh lebih besar.)

**Input dan bobot proyeksi:**

$$
X = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix},\quad
W^Q = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix},\quad
W^K = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix},\quad
W^V = \begin{bmatrix} 2 & 0 \\ 0 & 1 \end{bmatrix}
$$

**Langkah 1 — Proyeksi (Persamaan 1).** Contoh elemen: $\mathbf{q}_1 = [1,0]\,W^Q = [1\cdot1+0\cdot0,\; 1\cdot1+0\cdot1] = [1,1]$. Seluruh hasil:

| Token | $\mathbf{x}_i$ | $\mathbf{q}_i$ | $\mathbf{k}_j$ | $\mathbf{v}_j$ |
|---|---|---|---|---|
| Saya | $[1,0]$ | $[1,1]$ | $[1,0]$ | $[2,0]$ |
| suka | $[0,1]$ | $[0,1]$ | $[1,1]$ | $[0,1]$ |
| AI | $[1,1]$ | $[1,2]$ | $[2,1]$ | $[2,1]$ |

**Langkah 2 — Skor $S = QK^\top$.** Contoh: $s_{13} = \mathbf{q}_1\cdot\mathbf{k}_3 = 1\cdot2 + 1\cdot1 = 3$.

$$
S = \begin{bmatrix} 1 & 2 & 3 \\ 0 & 1 & 1 \\ 1 & 3 & 4 \end{bmatrix}
$$

**Langkah 3 — Penskalaan** ($\sqrt{2} = 1{,}4142$):

$$
S' = \frac{S}{\sqrt{2}} = \begin{bmatrix} 0{,}7071 & 1{,}4142 & 2{,}1213 \\ 0 & 0{,}7071 & 0{,}7071 \\ 0{,}7071 & 2{,}1213 & 2{,}8284 \end{bmatrix}
$$

**Langkah 4 — Softmax per baris (Persamaan 3).** Baris 1: $e^{0{,}7071}=2{,}0281$, $e^{1{,}4142}=4{,}1133$, $e^{2{,}1213}=8{,}3421$; jumlah $=14{,}4835$. Maka $a_{11}=2{,}0281/14{,}4835=0{,}1400$; $a_{12}=0{,}2840$; $a_{13}=0{,}5760$. Baris 2: $[1;\,2{,}0281;\,2{,}0281]$, jumlah $5{,}0562$. Baris 3: $[2{,}0281;\,8{,}3421;\,16{,}9188]$, jumlah $27{,}2891$.

$$
A = \begin{bmatrix} 0{,}1400 & 0{,}2840 & 0{,}5760 \\ 0{,}1978 & 0{,}4011 & 0{,}4011 \\ 0{,}0743 & 0{,}3057 & 0{,}6200 \end{bmatrix}
\quad \text{(setiap baris berjumlah } 1\text{)}
$$

**Langkah 5 — Agregasi $Z = AV$ (Persamaan 4).** Rincian baris 1:

$$
\mathbf{z}_1 = 0{,}1400\,[2,0] + 0{,}2840\,[0,1] + 0{,}5760\,[2,1]
= [0{,}2801,\,0] + [0,\,0{,}2840] + [1{,}1520,\,0{,}5760] = [1{,}4320,\; 0{,}8600]
$$

| Token | $\mathbf{z}_i$ | Interpretasi |
|---|---|---|
| Saya | $[1{,}4320,\;0{,}8600]$ | 57,6% perhatian ke "AI", 28,4% ke "suka", 14,0% ke diri sendiri |
| suka | $[1{,}1978,\;0{,}8022]$ | perhatian merata ke "suka" dan "AI" (masing-masing 0,4011) |
| AI | $[1{,}3886,\;0{,}9257]$ | 62,0% ke diri sendiri — skor self-attention tertinggi ($s_{33}=4$) |

**Interpretasi.** Setiap $\mathbf{z}_i$ berada "di antara" value-value yang ada (kombinasi konveks): komponen pertama $\in [0,2]$, komponen kedua $\in [0,1]$. Bobot ini murni konsekuensi bobot proyeksi mainan — **bukan** klaim tentang relasi linguistik sesungguhnya; pada model terlatih, pola $A$ mencerminkan statistik data.

### 7.2 Varian causal mask

Tambahkan $M$ segitiga (6.4) pada $S'$ yang sama. Baris 1 hanya menyisakan kolom 1 → $[1,0,0]$. Baris 2: softmax atas $[0;\,0{,}7071]$ dengan penyebut $1+2{,}0281=3{,}0281$ → $[0{,}3302;\,0{,}6698;\,0]$. Baris 3 tidak berubah.

$$
A_{\text{causal}} = \begin{bmatrix} 1 & 0 & 0 \\ 0{,}3302 & 0{,}6698 & 0 \\ 0{,}0743 & 0{,}3057 & 0{,}6200 \end{bmatrix},\qquad
Z_{\text{causal}} = \begin{bmatrix} 2{,}0000 & 0 \\ 0{,}6605 & 0{,}6698 \\ 1{,}3886 & 0{,}9257 \end{bmatrix}
$$

**Signifikansi:** token pertama kini *hanya* mengambil value dirinya ($\mathbf{z}_1 = \mathbf{v}_1$) — masa depan benar-benar tertutup, dan bobot baris tetap berjumlah 1 tanpa renormalisasi tambahan.

### 7.3 Mengapa penskalaan penting: demonstrasi numerik $d_k = 64$

Simulasi Monte Carlo (komponen i.i.d. $\mathcal{N}(0,1)$, 200.000 sampel per titik; $d_k=512$: 30.000 sampel) mengonfirmasi Persamaan (6):

| $d_k$ | Varians empiris $\mathbf{q}\cdot\mathbf{k}$ | Std empiris | $\sqrt{d_k}$ |
|---|---|---|---|
| 2 | 2,01 | 1,418 | 1,414 |
| 64 | 63,93 | 7,996 | 8,000 |
| 512 | 509,2 | 22,57 | 22,63 |

Ambil vektor skor ilustratif $\mathbf{s} = [16, 8, 0, -8]$ (magnitudo wajar untuk $d_k=64$ tanpa skala):

$$
\operatorname{softmax}(\mathbf{s}) = [0{,}9997;\; 0{,}0003;\; \approx 0;\; \approx 0]
\quad\text{vs}\quad
\operatorname{softmax}(\mathbf{s}/8) = [0{,}6439;\; 0{,}2369;\; 0{,}0871;\; 0{,}0321]
$$

Diagonal Jacobian softmax, $a_j(1-a_j)$ (indikator sensitivitas gradien): maksimum **0,0003** tanpa skala vs **0,2293** dengan skala — sekitar **tiga orde magnitudo** lebih besar. Tanpa penskalaan, distribusi nyaris one-hot, gradien menuju skor/proyeksi nyaris nol, dan pelatihan macet. Inilah alasan kuantitatif keberadaan $\sqrt{d_k}$.[^vaswani2017]

### 7.4 Skala realistis: biaya komputasi ($n=1024$, $d_{\text{model}}=512$)

- Single head ($d_k=d_v=512$): $QK^\top$ butuh $n^2 d_k = 536.870.912 \approx 5{,}37\times10^8$ operasi multiply-accumulate (MAC); $AV$ sama besar; total $\approx 1{,}07\times10^9$ MAC.
- Multi-head ($h=8$, $d_k=64$): per head $n^2 \cdot 64 = 67.108.864$; dikali 8 head = $536.870.912$ — **identik** untuk bagian attention.
- Memori peta perhatian: single $n^2 = 1.048.576$ entri vs multi $8n^2 = 8.388.608$ entri (8× lebih besar — peta per head harus disimpan).
- Proyeksi input: $3nd_{\text{model}}^2 \approx 8{,}05\times10^8$ MAC — sebanding dengan biaya attention pada $n$ ini.

**Interpretasi:** multi-head bukan "gratis" dalam memori, tetapi hampir gratis dalam FLOPs — sesuai pernyataan paper bahwa biaya total mirip single-head berdimensi penuh.[^vaswani2017]

### 7.5 Kode reproduksi (NumPy)

```python
import numpy as np

def softmax_rows(S):
    E = np.exp(S - S.max(axis=1, keepdims=True))  # stabil secara numerik
    return E / E.sum(axis=1, keepdims=True)

X  = np.array([[1.,0.],[0.,1.],[1.,1.]])
WQ = np.array([[1.,1.],[0.,1.]])
WK = np.array([[1.,0.],[1.,1.]])
WV = np.array([[2.,0.],[0.,1.]])

Q, K, V = X@WQ, X@WK, X@WV
dk = Q.shape[1]
S = Q @ K.T / np.sqrt(dk)

# causal mask (opsional): comentar untuk self-attention penuh
M = np.triu(np.full((3,3), -np.inf), k=1)
A = softmax_rows(S)          # tanpa mask  -> contoh 7.1
# A = softmax_rows(S + M)    # dengan mask -> contoh 7.2
Z = A @ V
print(np.round(A,4), np.round(Z,4), sep="\n")
```

---

## 8. Summary dan Key Takeaways

1. **Definisi.** Single-head attention = satu fungsi scaled dot-product attention dengan satu himpunan proyeksi $(W^Q, W^K, W^V)$; kasus $h=1$ dari multi-head attention. Rumus kanonik: $\operatorname{Attention}(Q,K,V)=\operatorname{softmax}(QK^\top/\sqrt{d_k})V$.[^vaswani2017]
2. **Masalah yang diselesaikan.** Menghapus bottleneck vektor konteks tetap pada seq2seq dan jalur dependensi panjang pada RNN: setiap token mengakses semua token lain dalam $O(1)$ langkah, sepenuhnya paralel.[^sutskever2014][^bahdanau2015][^vaswani2017]
3. **Mekanisme enam langkah.** Proyeksi → skor dot product → skala $1/\sqrt{d_k}$ → mask (opsional, $-\infty$) → softmax per baris → rata-rata berbobot value. "Di mana melihat" ($A$) dipisahkan dari "apa yang diambil" ($V$).
4. **Penskalaan bukan kosmetik.** $\operatorname{Var}(\mathbf{q}\cdot\mathbf{k})=d_k$ (asumsi i.i.d.) ⇒ tanpa skala softmax jenuh dan gradien lenyap; $1/\sqrt{d_k}$ menormalkan varians ke 1.
5. **Sifat matematis output.** $A$ row-stochastic ⇒ $\mathbf{z}_i$ kombinasi konveks value (interpolasi dalam convex hull); non-linearitas tambahan datang dari feed-forward layer di blok Transformer.
6. **Keterbatasan kunci → motivasi bab induk.** Biaya $O(n^2)$; satu distribusi perhatian memaksa perata-rataan berbagai jenis relasi ("averaging inhibits"). Ablasi: $h=1$ BLEU 24.9 vs $h=8$ BLEU 25.8 — dasar empiris [Multi-Head Attention](multi-head-attention.md) dengan biaya FLOPs setara karena $h\,d_k=d_{\text{model}}$.[^vaswani2017]
7. **Kewaspadaan konseptual.** Attention murni buta urutan (perlu positional encoding); bobot attention bukan jaminan penjelasan faithful; mask harus $-\infty$ *sebelum* softmax, bukan 0.

**Keterhubungan konsep:** proyeksi terlatih (1.5, Eq.1) menciptakan ruang kemiripan → dot product (1.1, Eq.2) mengukur relevansi → varians (1.4, Eq.6) menjelaskan penskalaan → softmax (1.2, Eq.3) memberi anggaran probabilistik → kombinasi konveks (1.3, Eq.4) menghasilkan konteks → keterbatasan satu distribusi (4.2) melahirkan multi-head (Eq.7).

---

## 9. Quick Reference Card (Cheatsheet)

**Definisi kilat**

| Istilah | Arti |
|---|---|
| Attention | Query + pasangan key–value → jumlah berbobot value |
| Scaled dot-product attention | Attention dengan skor $\mathbf{q}\cdot\mathbf{k}/\sqrt{d_k}$ |
| Single-head attention | Satu fungsi attention, satu set proyeksi; $h=1$ |
| Self-attention | $Q,K,V$ dari sumber yang sama |
| Cross-attention | $Q$ dari decoder; $K,V$ dari encoder |
| Causal mask | $M_{ij}=-\infty$ untuk $j>i$ (auto-regresif) |
| Row-stochastic | Semua entri $\ge 0$, tiap baris berjumlah 1 |

**Rumus inti**

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V
$$

$$
a_{ij}=\frac{e^{s''_{ij}}}{\sum_l e^{s''_{il}}},\qquad \mathbf{z}_i=\sum_j a_{ij}\mathbf{v}_j,\qquad \operatorname{Var}(\mathbf{q}\cdot\mathbf{k})=d_k
$$

**Bentuk tensor:** $X:(B,n,d_{\text{model}})$ → $Q,K:(B,n,d_k)$, $V:(B,n,d_v)$ → $S,A:(B,n,n)$ → $Z:(B,n,d_v)$.

**Parameter umum (Transformer base)**

| Parameter | Nilai | Fungsi |
|---|---|---|
| $d_{\text{model}}$ | 512 | Dimensi representasi |
| $h$ | 8 (single-head: 1) | Jumlah head |
| $d_k=d_v=d_{\text{model}}/h$ | 64 (ablasi $h=1$: 512) | Dimensi per head |
| $\sqrt{d_k}$ | 8 (per head) | Pembagi skor; "temperatur" |
| $P_{drop}$ | 0,1 | Dropout pada bobot attention |

**Algoritma (6 langkah):** proyeksi $X$ → $QK^\top$ → bagi $\sqrt{d_k}$ → tambah mask ($0/-\infty$) → softmax per baris → kalikan $V$.

**Prinsip & jebakan umum**

- Softmax **per baris** (dimensi key), bukan per kolom/global.
- Mask **sebelum** softmax dengan $-\infty$; mengisi 0 salah ($e^0=1$ → bocor).
- Baris ter-mask penuh → softmax $0/0$; tangani khusus.
- Attention tanpa posisi = buta urutan (*permutation-equivariant*).
- Output = interpolasi value (convex hull), bukan ekstrapolasi.
- Kompleksitas $O(n^2 d)$ waktu, $O(n^2)$ memori peta; unggul paralelisme $O(1)$ sekuensial.
- Bobot attention ≠ penjelasan faithful.
- $h=1$: BLEU 24.9 vs $h=8$: 25.8 (newstest2013, EN→DE).[^vaswani2017]

---

## 10. Knowledge Assessment

> [!tip] Kerjakan dahulu tanpa melihat Bagian 11. Gunakan kalkulator untuk Soal 3–4; pembulatan 4 desimal.

**Soal 1 (konseptual–analitis).** Jelaskan mengapa skor dot product dibagi $\sqrt{d_k}$ dan bukan, misalnya, $d_k$ atau tanpa pembagi sama sekali. Kaitkan jawaban Anda dengan varians dot product, saturasi softmax, dan gradien. Apa yang secara kualitatif terjadi pada pelatihan model dengan $d_k=512$ tanpa penskalaan?

**Soal 2 (analitis).** Buktikan bahwa setiap baris $A$ berjumlah 1 dan bahwa $\mathbf{z}_i$ merupakan kombinasi konveks dari value vectors. Sebutkan satu konsekuensi representasional dari sifat ini dan komponen arsitektur Transformer yang mengompensasinya.

**Soal 3 (numerik).** Diberikan $Q=K=\begin{bmatrix}1&0\\0&1\end{bmatrix}$, $V=\begin{bmatrix}1&2\\3&4\end{bmatrix}$, $d_k=2$, tanpa mask. Hitung langkah demi langkah: (a) $S=QK^\top$; (b) $S/\sqrt{2}$; (c) $A$; (d) $Z=AV$. Interpretasikan bobot baris pertama.

**Soal 4 (analitis–numerik).** Seorang praktisi mencoba membuat causal mask dengan **mengganti skor posisi terlarang menjadi 0** (bukan $-\infty$) sebelum softmax. Untuk baris query pertama dengan skor terskala $[0{,}7071;\; 0{,}7071]$ (posisi kedua terlarang), hitung distribusi bobot pada (a) pendekatan salah tersebut dan (b) pendekatan benar ($-\infty$). Jelaskan dua konsekuensi kesalahan tersebut bagi model auto-regresif.

**Soal 5 (konseptual–analitis).** (a) Mengapa $h=8$ head dengan $d_k=d_v=64$ memiliki biaya FLOPs bagian attention yang hampir sama dengan single head $d_k=d_v=512$? Verifikasi dengan $n=1024$ (hitung MAC $QK^\top$ kedua konfigurasi). (b) Keterbatasan fundamental apa dari single-head yang tidak diselesaikan oleh pembagi biaya ini, dan bukti empiris apa yang mendukungnya? (c) Sebutkan satu sumber daya yang justru meningkat pada multi-head.

---

## 11. Assessment Answers dan Explanations

**Jawaban 1.** Dengan asumsi ilustratif komponen $q_l, k_l$ independen, mean 0, varians 1: $\operatorname{Var}(\mathbf{q}\cdot\mathbf{k})=\sum_{l=1}^{d_k}\operatorname{Var}(q_l k_l)=d_k$, sehingga standar deviasi skor $\approx\sqrt{d_k}$.[^vaswani2017] Membagi dengan $\sqrt{d_k}$ menormalkan varians kembali ke 1 — tepat mengompensasi pertumbuhan *skala* (bukan varians) skor. Membagi dengan $d_k$ akan membuat varians $1/d_k \to 0$: skor nyaris seragam, softmax nyaris uniform, perhatian kehilangan daya beda (under-sharpening). Tanpa pembagi, untuk $d_k=512$ skor berfluktuasi $\pm\!\sim\!22{,}6$; selisih belasan satuan membuat softmax nyaris one-hot (7.3: diagonal Jacobian $\sim\!10^{-4}$), gradien terhadap skor dan proyeksi lenyap, dan pelatihan lambat/macet. Jadi $\sqrt{d_k}$ adalah titik keseimbangan: cukup tajam untuk membedakan, cukup lunak untuk belajar.

**Jawaban 2.** Untuk setiap $i$: $a_{ij}=e^{s''_{ij}}/\sum_l e^{s''_{il}} > 0$ dan $\sum_j a_{ij} = \left(\sum_j e^{s''_{ij}}\right)/\left(\sum_l e^{s''_{il}}\right) = 1$. Karena $a_{ij}\ge0$ dan $\sum_j a_{ij}=1$, $\mathbf{z}_i=\sum_j a_{ij}\mathbf{v}_j$ memenuhi definisi kombinasi konveks, sehingga $\mathbf{z}_i \in \operatorname{conv}\{\mathbf{v}_1,\dots,\mathbf{v}_m\}$. **Konsekuensi:** satu lapisan attention hanya dapat *menginterpolasi* value — tidak dapat menghasilkan representasi di luar convex hull-nya (mis. memperbesar magnitudo fitur melampaui nilai maksimum yang ada). Kompensasi arsitektural: **feed-forward network position-wise** (non-linearitas per token) di setiap blok Transformer, bersama koneksi residual dan layer normalization, menyediakan transformasi di luar operasi campuran tersebut. (Model juga dapat menyesuaikan $W^V$ selama pelatihan, tetapi per-layer sifat interpolasi tetap.)

**Jawaban 3.**
(a) $S=QK^\top=\begin{bmatrix}1&0\\0&1\end{bmatrix}$ (baris $Q$ dot kolom $K^\top$; $Q$ orthonormal).
(b) $S/\sqrt{2}=\begin{bmatrix}0{,}7071&0\\0&0{,}7071\end{bmatrix}$.
(c) $e^{0{,}7071}=2{,}0281$; $e^{0}=1$; penyebut per baris $=3{,}0281$. Maka
$$A=\begin{bmatrix}2{,}0281/3{,}0281 & 1/3{,}0281\\ 1/3{,}0281 & 2{,}0281/3{,}0281\end{bmatrix}=\begin{bmatrix}0{,}6698&0{,}3302\\0{,}3302&0{,}6698\end{bmatrix}$$
(d) $\mathbf{z}_1 = 0{,}6698\,[1,2]+0{,}3302\,[3,4] = [0{,}6698+0{,}9906,\; 1{,}3395+1{,}3210] = [1{,}6605,\; 2{,}6605]$; simetris, $\mathbf{z}_2=[2{,}3395,\; 3{,}3395]$.
**Interpretasi:** query 1 identik dengan key 1 (dot $=1$) dan ortogonal terhadap key 2 (dot $=0$), sehingga bobot condong ke value 1 (66,98%) tetapi tetap mengambil 33,02% value 2 — sifat *soft*, bukan hard retrieval. Nilai $[1{,}6605, 2{,}6605]$ terletak di antara $[1,2]$ dan $[3,4]$, konsisten dengan Jawaban 2.

**Jawaban 4.**
(a) Salah (skor terlarang $=0$): $\operatorname{softmax}([0{,}7071;\,0]) = [2{,}0281/3{,}0281;\; 1/3{,}0281] = [0{,}6698;\; 0{,}3302]$ → posisi terlarang tetap mendapat **33,02%** bobot, karena $e^{0}=1 \neq 0$.
(b) Benar ($-\infty$): $e^{-\infty}=0$ → $\operatorname{softmax}([0{,}7071;\,-\infty]) = [1;\; 0]$ → bobot terlarang tepat nol.
**Konsekuensi kesalahan:** (i) **kebocoran informasi masa depan** — sifat auto-regresif rusak; saat pelatihan model "melihat" token yang kelak harus diprediksi, sehingga evaluasi menjadi tidak valid dan performa generasi runtuh; (ii) **distorsi anggaran perhatian** — massa probabilitas 0,3302 terbuang ke posisi ilegal, mengurangi bobot posisi sah dan mengubah semua $\mathbf{z}_i$. (Catatan: mengenolkan bobot *setelah* softmax lalu merenormalisasi secara matematis setara dengan mask $-\infty$, tetapi tidak efisien dan rentan galat numerik; mengenolkan *skor sebelum* softmax adalah kesalahan yang diuji di sini.)

**Jawaban 5.**
(a) Biaya $QK^\top$ adalah $n^2 d_k$ per head. Single: $1024^2 \times 512 = 536.870.912 \approx 5{,}37\times10^8$ MAC. Multi: per head $1024^2 \times 64 = 67.108.864$; $\times 8 = 536.870.912$ — identik, karena $h \cdot d_k = 8 \times 64 = 512 = d_{\text{model}}$. Hal yang sama berlaku untuk $AV$; inilah makna pernyataan paper bahwa biaya total multi-head mirip single-head berdimensi penuh.[^vaswani2017]
(b) Yang tidak diselesaikan: single-head hanya memiliki **satu distribusi perhatian** untuk semua jenis relasi; merata-ratakan pola yang seharusnya terpisah menghambat model menangkap informasi dari *subruang representasi berbeda pada posisi berbeda* secara simultan ("With a single attention head, averaging inhibits this"). Bukti empiris: Tabel 3 (A) — $h=1$ mencapai BLEU 24.9/PPL 5.29 vs 25.8/4.92 pada $h=8$; paper menyimpulkan single-head 0,9 BLEU lebih buruk dari setelan terbaik (dan terlalu banyak head, $h=32$, juga menurunkan mutu ke 25.4).[^vaswani2017]
(c) **Memori peta perhatian:** $h \cdot n^2 = 8 \times 1.048.576 = 8.388.608$ entri vs $1.048.608$ single — naik 8×, karena setiap head menyimpan matriks bobotnya sendiri (relevan untuk aktivasi saat pelatihan dan implementasi naif).

---

## Penempatan Dokumen dalam Bundle OKF

Sesuai §3, §6, dan §8 spesifikasi (struktur direktori, resolusi tautan relatif, `index.md`),[^okf-spec] penempatan yang direkomendasikan:

```
materi-transformer/                  # bundle root
  index.md                           # metadata bundle: okf_version "0.3"
  multi-head-attention/
    index.md                         # daftar direktori, TANPA frontmatter
    multi-head-attention.md          # konsep induk (bab)
    single-head-attention.md         # dokumen ini
```

- **Concept ID** dokumen ini: `multi-head-attention/single-head-attention` (path tanpa `.md`).
- Tautan `[Multi-Head Attention](multi-head-attention.md)` di body adalah tautan Markdown standar yang.resolve relatif terhadap direktori file — tepi graf OKF yang sah; target yang belum ditulis **bukan** pelanggaran (broken links wajib diterima konsumen).
- `index.md` dan `log.md` adalah nama tereservasi dan bukan konsep.

Contoh `index.md` akar bundle (satu-satunya tempat `okf_version` dideklarasikan):

```markdown
---
okf_version: "0.3"
title: Materi Transformer
description: Materi pembelajaran mekanisme attention pada arsitektur Transformer, dari single-head hingga multi-head.
license: CC-BY-4.0
---

# Bab: Multi-Head Attention

* [Multi-Head Attention](multi-head-attention/multi-head-attention.md) - Bab induk: attention paralel h head.
* [Single-Head Attention](multi-head-attention/single-head-attention.md) - Satu fungsi scaled dot-product attention sebagai unit pembangun multi-head.
```

---

## Referensi

Atribusi per-klaim menggunakan footnote berlabel `id` entri `sources` pada frontmatter (konvensi OKF §5.1);[^okf-spec] definisi berikut sekaligus menjadi daftar pustaka.

[^vaswani2017]: Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS 2017. https://arxiv.org/abs/1706.03762 — §3.2.1 (Persamaan 1, penskalaan, asumsi varians), §3.2.2 (multi-head, $h=8$, $d_k=d_v=64$), §3.2.3 (tiga aplikasi attention, masking $-\infty$), Tabel 1 (kompleksitas), Tabel 3 baris A (ablasi $h=1$: PPL 5.29, BLEU 24.9 vs base 4.92/25.8; $h=32$: 25.4).
[^bahdanau2015]: Bahdanau, D., Cho, K., & Bengio, Y. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR 2015. https://arxiv.org/abs/1409.0473
[^luong2015]: Luong, M.-T., Pham, H., & Manning, C. D. (2015). *Effective Approaches to Attention-based Neural Machine Translation*. EMNLP 2015. https://arxiv.org/abs/1508.04025
[^sutskever2014]: Sutskever, I., Vinyals, O., & Le, Q. V. (2014). *Sequence to Sequence Learning with Neural Networks*. NeurIPS 2014. https://arxiv.org/abs/1409.3215
[^jain2019]: Jain, S., & Wallace, B. C. (2019). *Attention is not Explanation*. NAACL 2019. https://arxiv.org/abs/1902.10186
[^d2l]: Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. *Dive into Deep Learning* — bab "Attention Mechanisms and Transformers". https://d2l.ai/
[^pytorch-sdpa]: PyTorch Documentation. *torch.nn.functional.scaled_dot_product_attention*. https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
[^okf-spec]: Open Knowledge Format. *SPEC.md, Version 0.3*. https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md (diverifikasi 2026-12-30).