---
id: okf:concept:transformer-llm:transformer-architecture:complete-transformer-architecture:linear-output-layer
title: "Linear Output Layer"
description: "Materi pembelajaran komprehensif tentang linear output layer (LM head) pada arsitektur Transformer: prasyarat, motivasi, definisi, matematika, weight tying, biaya komputasi, contoh numerik, cheatsheet, dan asesmen."
type: Learning Material
tags: [transformer, deep-learning, nlp, linear-output-layer, lm-head, softmax, weight-tying, materi-pembelajaran]
status: stable
generated: { by: assistant/claude, at: "2026-12-20T00:00:00Z" }
x-sme-language: "id"
x-sme-topic: "Linear Output Layer"
x-sme-context: "Complete Transformer Architecture"
x-sme-level: "menengah hingga lanjut"
x-sme-prerequisites: [aljabar-linear, probabilitas, dasar-neural-network, dasar-transformer]
sources:
  - id: okf-spec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: "Open Knowledge Format (OKF) v0.3 Specification"
  - id: vaswani-2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Attention Is All You Need (Vaswani et al., 2017)"
  - id: press-wolf-2017
    resource: https://arxiv.org/abs/1608.05859
    title: "Using the Output Embedding to Improve Language Models (Press & Wolf, 2017)"
  - id: inan-2016
    resource: https://arxiv.org/abs/1611.01462
    title: "Tying Word Vectors and Word Classifiers (Inan et al., 2016)"
  - id: yang-2018
    resource: https://arxiv.org/abs/1711.03953
    title: "Breaking the Softmax Bottleneck: A High-Rank RNN Language Model (Yang et al., 2018)"
  - id: grave-2017
    resource: https://arxiv.org/abs/1609.04309
    title: "Efficient softmax approximation for GPUs (Grave et al., 2017)"
  - id: jean-2015
    resource: https://arxiv.org/abs/1412.2007
    title: "On Using Very Large Target Vocabulary for Neural Machine Translation (Jean et al., 2015)"
  - id: morin-bengio-2005
    resource: https://proceedings.mlr.press/r5/morin05a.html
    title: "Hierarchical Probabilistic Neural Network Language Model (Morin & Bengio, 2005)"
  - id: goodfellow-2016
    resource: https://www.deeplearningbook.org/
    title: "Deep Learning (Goodfellow, Bengio & Courville, 2016)"
  - id: radford-2019
    resource: https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
    title: "Language Models are Unsupervised Multitask Learners (Radford et al., 2019)"
  - id: gpt2-code
    resource: https://github.com/openai/gpt-2/blob/master/src/model.py
    title: "Kode resmi GPT-2 (openai/gpt-2), src/model.py"
  - id: brown-2020
    resource: https://arxiv.org/abs/2005.14165
    title: "Language Models are Few-Shot Learners (Brown et al., 2020)"
  - id: devlin-2019
    resource: https://arxiv.org/abs/1810.04805
    title: "BERT: Pre-training of Deep Bidirectional Transformers (Devlin et al., 2019)"
  - id: annotated-transformer
    resource: https://nlp.seas.harvard.edu/annotated-transformer/
    title: "The Annotated Transformer (Harvard NLP)"
  - id: pytorch-linear
    resource: https://pytorch.org/docs/stable/generated/torch.nn.Linear.html
    title: "Dokumentasi resmi torch.nn.Linear"
  - id: pytorch-cross-entropy
    resource: https://pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html
    title: "Dokumentasi resmi torch.nn.functional.cross_entropy"
  - id: shoeybi-2019
    resource: https://arxiv.org/abs/1909.08053
    title: "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism (Shoeybi et al., 2019)"
  - id: llama3-2024
    resource: https://arxiv.org/abs/2407.21783
    title: "The Llama 3 Herd of Models (Meta, 2024)"
  - id: hf-gpt2
    resource: https://huggingface.co/openai-community/gpt2
    title: "Model card GPT-2 (Hugging Face, openai-community/gpt2)"
  - id: hf-llama3-config
    resource: https://huggingface.co/NousResearch/Meta-Llama-3-8B/blob/main/config.json
    title: "config.json Meta-Llama-3-8B (mirror publik NousResearch)"
  - id: holtzman-2019
    resource: https://arxiv.org/abs/1904.09751
    title: "The Curious Case of Neural Text Degeneration (Holtzman et al., 2019)"
  - id: xiong-2020
    resource: https://arxiv.org/abs/2002.04745
    title: "On Layer Normalization in the Transformer Architecture (Xiong et al., 2020)"
  - id: liger-2024
    resource: https://arxiv.org/abs/2410.10989
    title: "Liger Kernel: Efficient Triton Kernels for LLM Training (Hsu et al., 2024)"
  - id: logit-lens-2020
    resource: https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens
    title: "interpreting GPT: the logit lens (nostalgebraist, 2020)"
  - id: jurafsky-martin
    resource: https://web.stanford.edu/~jurafsky/slp3/
    title: "Speech and Language Processing, edisi ke-3 (Jurafsky & Martin)"
relations: []
---

# Linear Output Layer dalam Arsitektur Transformer Lengkap

> [!info] Catatan Kepatuhan OKF dan Obsidian (transparansi standar)
> Dokumen ini disusun mengikuti **Open Knowledge Format (OKF) v0.3** yang telah diverifikasi langsung dari spesifikasi resminya.[^okf-spec]
> - **Frontmatter**: kunci wajib `type` tersedia; keluarga provenance (`sources`), trust (`generated`), dan lifecycle (`status`) diisi sesuai §4–§5 spesifikasi. Kunci扩展 mengikuti konvensi `x-<producer>-<name>`.
> - **Trust tier jujur**: tidak ada peristiwa `verified` yang dicatat, sehingga menurut §5.3 dokumen ini berstatus **unverified** (ditulis oleh AI, belum direview manusia). `stale_after` sengaja **tidak diisi** karena §5.5 melarang mengarang tanggal review.
> - **Sitasi**: atribusi klaim menggunakan footnote berlabel `sources[].id` (§5.1), bukan daftar `# Citations` gaya v0.1. Definisi footnote berada di bagian akhir dokumen.
> - **Deviasi terkendali terhadap §4.2**: dialek body OKF adalah CommonMark + tabel GFM + footnote. LaTeX (MathJax), Mermaid, callout, dan `[[WikiLinks]]` adalah ekstensi Obsidian di luar dialek tersebut (larangan tingkat *SHOULD*, bukan *MUST*). Mitigasinya: setiap persamaan selalu disertai bacaan verbal dan setiap diagram disertai penjelasan prosa, sehingga makna tidak bergantung pada rendering; `[[WikiLinks]]` hanya untuk navigasi Obsidian dan **bukan** link OKF (§6.1) — semua link semantik OKF memakai Markdown standar.
> - Dokumen ini adalah **satu concept**; Lampiran A menunjukkan cara menempatkannya dalam bundle OKF yang konforman (dengan `index.md` ber-`okf_version: "0.3"`).

> [!note] Catatan terkait (khusus navigasi Obsidian, opsional)
> [[Arsitektur Transformer]] · [[Self-Attention]] · [[Layer Normalization]] · [[Token Embedding]] · [[Cross-Entropy Loss]]
> Tautan ini adalah placeholder untuk catatan pribadi Anda; tidak termasuk graf link OKF.

**Tujuan pembelajaran.** Setelah mempelajari materi ini, Anda diharapkan mampu:
1. Menjelaskan posisi dan peran linear output layer dalam arsitektur Transformer lengkap (encoder–decoder maupun decoder-only).
2. Menurunkan dan menghitung forward pass, softmax, cross-entropy, dan gradien pada lapisan ini secara manual.
3. Menjelaskan weight tying, trade-off-nya, serta konvensi penskalaan pada paper asli.
4. Mengestimasi biaya parameter, FLOPs, dan memori logits pada skala model nyata.
5. Menghubungkan lapisan ini dengan decoding (temperature, top-k, top-p) dan optimasi training modern.

---

## 1. Prasyarat dan Pengetahuan Fundamental

### 1.1 Aljabar linear
- **Vektor dan matriks.** Representasi internal Transformer adalah vektor $h \in \mathbb{R}^{d_{\text{model}}}$. Bobot lapisan linear adalah matriks $W_U \in \mathbb{R}^{V \times d_{\text{model}}}$.
- **Perkalian matriks dan dot product.** Logit untuk token ke-$i$ adalah dot product $z_i = w_i^\top h$. Secara geometris, $w_i^\top h = \lVert w_i \rVert \, \lVert h \rVert \cos\theta$: makin searah baris bobot dengan vektor hidden, makin besar logitnya. Intuisi "kesamaan arah" ini adalah jantung lapisan keluaran.
- **Transformasi affine.** Pemetaan $h \mapsto W_U h + b$ memetakan ruang berdimensi $d_{\text{model}}$ ke ruang berdimensi $V$.

### 1.2 Probabilitas dan teori informasi
- **Distribusi diskret**: $p_i \ge 0$ dan $\sum_i p_i = 1$ atas vocabulary.
- **Softmax**: fungsi yang mengubah vektor bilangan real apa pun menjadi distribusi probabilitas (lihat §5, Persamaan 3).[^goodfellow-2016]
- **Cross-entropy dan maximum likelihood**: melatih language model = memaksimalkan probabilitas token yang benar; setara dengan meminimalkan $-\log p_{\text{target}}$.
- **Logaritma dan stabilitas numerik**: $\log \sum \exp(\cdot)$ dihitung dengan trik pengurangan maksimum (§4.3).

### 1.3 Dasar neural network
- **Parameter, forward pass, backpropagation, chain rule.** Gradien mengalir dari fungsi loss di ujung jaringan kembali ke seluruh blok; linear output layer adalah "pintu pertama" gradien tersebut.
- **Gradient descent**: pembaruan $W \leftarrow W - \eta \, \partial L / \partial W$.

### 1.4 Dasar NLP dan Transformer
- **Tokenisasi dan vocabulary ($\mathcal{V}$)**: teks dipecah menjadi token dari kamus berukuran $V$ (mis. 50257 pada GPT-2[^hf-gpt2], 128256 pada Llama 3[^hf-llama3-config]).
- **Token embedding**: matriks $E \in \mathbb{R}^{V \times d_{\text{model}}}$; baris ke-$i$ adalah vektor input token $i$.
- **Autoregressive language modeling**: $P(x_1,\dots,x_T) = \prod_{t} P(x_t \mid x_{<t})$; model memprediksi token berikutnya dari konteks.[^jurafsky-martin]
- **Blok Transformer**: masked self-attention + feed-forward network (FFN), residual connection, dan normalisasi. Tumpukan $N$ blok menghasilkan *hidden state* kontekstual $h_t \in \mathbb{R}^{d_{\text{model}}}$ untuk setiap posisi $t$.[^vaswani-2017]

### 1.5 Relevansi prasyarat terhadap topik

| Prasyarat | Perannya pada linear output layer |
|---|---|
| Dot product / perkalian matriks | Menghitung logit $z = W_U h + b$ |
| Distribusi diskret + softmax | Mengubah logit menjadi probabilitas token |
| Cross-entropy + chain rule | Loss dan gradien $p - y$ yang melatih seluruh model |
| Vocabulary & embedding | Menentukan dimensi keluaran $V$ dan weight tying |
| Arsitektur Transformer | Menentukan dari mana $h_t$ berasal (setelah final norm) |

---

## 2. Rumusan Masalah dan Motivasi

### 2.1 Masalah inti: kesenjangan representasi → keputusan
Seluruh tumpukan Transformer bekerja di ruang kontinu berdimensi $d_{\text{model}}$ (mis. 512–12288). Namun tugas akhirnya adalah **diskret**: memilih satu token dari $V$ kandidat, atau menghasilkan distribusi probabilitas atasnya untuk training dan sampling. Harus ada mekanisme yang:
1. memetakan $h_t \in \mathbb{R}^{d_{\text{model}}}$ ke skor untuk **setiap** token di vocabulary,
2. dapat diturunkan (differentiable) agar seluruh jaringan dapat dilatih end-to-end,
3. menghasilkan distribusi yang ternormalisasi untuk sampling dan evaluasi.

Linear output layer + softmax adalah solusi standar: sederhana, murah secara relatif, dan terbukti efektif secara empiris sejak paper Transformer asli, yang menyebutnya *pre-softmax linear transformation*.[^vaswani-2017]

### 2.2 Mengapa masalah ini sulit pada skala nyata
- **Ukuran vocabulary besar.** $V$ berkisar puluhan hingga ratusan ribu. Matriks $W_U$ berukuran $V \times d_{\text{model}}$ sering menjadi **satu matriks parameter terbesar** dalam model: pada GPT-2 small, lapisan ini menampung ±31% dari total ±124M parameter.[^hf-gpt2][^gpt2-code]
- **Biaya komputasi dan memori.** Softmax penuh menuntut perkalian dengan seluruh $V$ baris untuk setiap posisi; tensor logits berukuran $B \times T \times V$ dapat mendominasi memori aktivasi saat training (§7.4).
- **Keterbatasan pendekatan sebelumnya.**
  - *Hierarchical softmax* mengganti satu softmax besar dengan pohon keputusan biner $O(\log V)$, tetapi struktur pohonnya kaku dan kurang ramah GPU.[^morin-bengio-2005]
  - *Sampled softmax / importance sampling* hanya memakai subset kelas negatif saat training — mempercepat training, tetapi merupakan aproksimasi biased dan tidak menyelesaikan biaya inference.[^jean-2015]
  - *Adaptive softmax* mengelompokkan token berdasarkan frekuensi; efisien, tetapi menambah kompleksitas arsitektur dan tetap merupakan aproksimasi.[^grave-2017]
  - Secara teoretis, softmax tunggal atas representasi berdimensi $d$ memiliki **softmax bottleneck**: matriks log-probabilitas yang dapat direpresentasikan berperingkat rendah (§4.8).[^yang-2018]

### 2.3 Signifikansi praktis
Setiap token yang dihasilkan ChatGPT-style assistant, sistem terjemahan mesin, code completion, atau chatbot melewati lapisan ini **tepat satu kali per token**. Kualitas kalibrasi probabilitasnya menentukan kualitas sampling; kecepatannya menentukan latensi per token; footprint memorinya menentukan besar batch training yang muat di GPU. Memahami lapisan ini adalah prasyarat untuk memahami optimasi LLM modern (fused cross-entropy, vocabulary parallelism, weight tying).

---

## 3. Definisi dan Konsep Inti

### 3.1 Definisi formal

> **Linear output layer** (dalam konteks Transformer generatif) adalah transformasi affine terparameterisasi yang memetakan hidden state akhir setiap posisi, $h_t \in \mathbb{R}^{d_{\text{model}}}$, menjadi vektor **logits** $z_t \in \mathbb{R}^{V}$ atas seluruh vocabulary: $z_t = W_U h_t + b_U$, dengan $W_U \in \mathbb{R}^{V \times d_{\text{model}}}$ dan (opsional) $b_U \in \mathbb{R}^{V}$.

- **Logits**: skor real tak terbatas (boleh negatif, tidak ternormalisasi) sebelum softmax. Logit hanya bermakna **relatif** antar token pada posisi yang sama (§5, Persamaan 3–4).
- **LM head / language modeling head**: nama umum linear output layer ketika tugasnya memprediksi token berikutnya. Istilah lain: *output projection*, *unembedding matrix* ($W_U$, dalam literatur interpretability)[^logit-lens-2020], *pre-softmax linear transformation* (paper asli)[^vaswani-2017], kelas `Generator` (The Annotated Transformer)[^annotated-transformer], dan atribut `lm_head` (Hugging Face).
- **Softmax**: aktivasi **tanpa parameter** yang menormalisasi logits menjadi distribusi. Softmax **bukan bagian** dari linear layer; keduanya adalah tahap terpisah (§3.3).
- **Weight tying (parameter sharing)**: praktik mengikat $W_U = E$, yaitu memakai matriks yang sama sebagai input embedding dan output projection.[^press-wolf-2017][^inan-2016]
- **Temperature ($\tau$)**: hiperparameter *decoding* yang membagi logits sebelum softmax untuk mengatur ketajaman distribusi (§5, Persamaan 8).
- **Cross-entropy loss**: $L_t = -\log p_{t, y_t}$ untuk token target $y_t$; **perplexity**: $\exp(\text{rata-rata } L)$.

### 3.2 Peta posisi dalam arsitektur (ilustrasi tekstual)

```text
token IDs → embedding (+posisi) → N × blok Transformer → final norm
          → [LINEAR OUTPUT LAYER: d_model → V] → softmax → loss / decoding
```

### 3.3 Konsep yang sering tertukar

| Pasangan | Pembeda yang benar |
|---|---|
| Linear layer vs softmax | Linear = affine terparameterisasi ($W_U, b_U$); softmax = normalisasi tanpa parameter. `nn.Linear` tidak mengandung softmax.[^pytorch-linear] |
| Logits vs probabilitas | Logits real tak terbatas & tidak unik (invarian pergeseran); probabilitas $\in [0,1]$ dan berjumlah 1. |
| "Linear" matematis vs affine | Dalam deep learning, "linear layer" lazimnya affine (boleh ber-bias). LM head modern umumnya `bias=False`.[^gpt2-code][^hf-llama3-config] |
| LM head vs linear di FFN | FFN bekerja di dimensi internal ($d_{\text{model}} \to d_{ff} \to d_{\text{model}}$); LM head memetakan ke ruang vocabulary ($d_{\text{model}} \to V$). |
| Weight tying vs berbagi bobot antar-layer | Tying = berbagi antara **embedding input dan proyeksi output**; bukan berbagi antar blok Transformer. |
| Embedding vs unembedding | Embedding: lookup baris $E$ (input). Unembedding: dot product dengan baris yang sama/transpos (output). Arah informasinya berlawanan. |
| Temperature vs parameter model | $\tau$ dipakai saat inference, bukan bobot yang dilatih (training standar memakai $\tau = 1$). |

---

## 4. Penjelasan Teknis Mendalam

### 4.1 Posisi arsitektural
- **Encoder–decoder (Transformer asli, terjemahan mesin).** Head dipasang di atas keluaran **decoder**; encoder tidak memiliki LM head — ia hanya menyediakan representasi yang di-cross-attend oleh decoder.[^vaswani-2017]
- **Decoder-only (GPT/Llama).** Hidden state dari blok terakhir melewati **satu normalisasi final** (LayerNorm/RMSNorm pada arsitektur pre-LN modern — `ln_f` pada GPT-2, `model.norm` pada Llama) lalu masuk head.[^xiong-2020][^gpt2-code][^hf-llama3-config]
- **Per-posisi, bobot berbagi.** Head yang sama diterapkan secara independen pada setiap posisi $t$; tidak ada interaksi antar posisi di lapisan ini (interaksi sudah selesai di attention). Ini setara "klasifier $V$-kelas yang digeser sepanjang sekuens".

### 4.2 Mekanisme forward
Untuk setiap posisi: $z_t = W_U h_t + b_U$ (Persamaan 1). Secara batch, ini satu perkalian matriks besar (Persamaan 2). Konvensi PyTorch: `nn.Linear(d_model, V)` menyimpan `weight` berbentuk $(V, d_{\text{model}})$ dan menghitung $x W^\top + b$.[^pytorch-linear]

```python
import torch, torch.nn as nn, torch.nn.functional as F

d_model, V = 512, 37000
head = nn.Linear(d_model, V, bias=False)   # weight: (V, d_model)
h = torch.randn(8, 16, d_model)            # (B, T, d_model) hidden state akhir
logits = head(h)                           # (B, T, V) — masih logits, bukan probabilitas
targets = torch.randint(0, V, (8, 16))     # token target (label sudah di-shift)
loss = F.cross_entropy(logits.view(-1, V), targets.view(-1))  # log-softmax + NLL fused
```

**Bias opsional.** GPT-2 dan Llama memakai `bias=False`[^gpt2-code][^hf-llama3-config]; BERT (MLM) memakai bias per token. Bias dapat menangkap prior frekuensi unigram, tetapi komponen bias yang **seragam** untuk semua token tidak berpengaruh sama sekali (invarian pergeseran softmax, §5 Persamaan 4) — sehingga hanya $V-1$ derajat kebebasan bias yang efektif.

### 4.3 Dari logits ke probabilitas dan loss
- **Training**: jangan pernah menghitung softmax lalu memasukkannya ke cross-entropy. `F.cross_entropy` menerima **logits mentah** dan melakukan `log_softmax + NLL` secara fused dan stabil numerik.[^pytorch-cross-entropy] Bentuk stabilnya: $L_t = \operatorname{logsumexp}(z_t) - z_{t, y_t}$ (Persamaan 4–5).
- **Stabilitas numerik**: $\exp(z)$ meluap (overflow) untuk $z \gtrsim 88{,}72$ pada float32 dan $z \gtrsim 11{,}09$ pada float16. Mengurangi maksimum per baris ($z - \max_j z_j$) tidak mengubah hasil (invarian pergeseran) dan menjaga semua eksponen $\le 1$. Pada mixed precision, logits/softmax umumnya di-upcast ke float32.
- **Label smoothing** (opsional, dipakai $\varepsilon = 0{,}1$ pada Transformer asli): target one-hot dicampur distribusi seragam; memperbaiki BLEU walau memperburuk perplexity.[^vaswani-2017]

### 4.4 Training dan aliran gradien
Dengan target one-hot $y_t$, gradien terhadap logits adalah $\partial L_t / \partial z_t = p_t - y_t$ (Persamaan 6): **selisih distribusi prediksi dan target**. Konsekuensinya:
- baris $W_U$ token target didorong **mendekati** arah $h_t$ (logitnya naik),
- baris token lain didorong menjauh (logitnya turun),
- gradien $\partial L_t / \partial h_t = W_U^\top (p_t - y_t)$ mengalir balik ke **seluruh** blok Transformer — head adalah pintu masuk sinyal belajar ke seluruh jaringan.
- Dengan **weight tying**, baris $E$ menerima gradien dari **dua peran** sekaligus (sebagai classifier output dan sebagai embedding input di posisi tempat token itu muncul); kedua kontribusi dijumlahkan oleh autograd.

### 4.5 Weight tying
Paper asli membagikan **satu matriks** untuk embedding encoder, embedding decoder, dan pre-softmax linear, dengan konvensi: bobot embedding dikalikan $\sqrt{d_{\text{model}}}$ saat dipakai sebagai input.[^vaswani-2017] Press & Wolf menunjukkan tying menurunkan perplexity sekaligus memangkas parameter secara drastis[^press-wolf-2017]; Inan et al. memberi justifikasi teoretis melalui kesamaan ruang representasi input–output.[^inan-2016] GPT-2 mengimplementasikannya secara literal: `logits = tf.matmul(h_flat, wte, transpose_b=True)`.[^gpt2-code]

**Trade-off (interpretasi yang didukung literatur):** tying menghemat $V \cdot d_{\text{model}}$ parameter dan bertindak sebagai regularizer berbasis kesamaan semantik; namun ia memaksa satu vektor menjalankan dua peran berbeda (mewakili token sebagai *input* vs sebagai *prediksi*), yang dapat membatasi fleksibilitas. Praktik modern bervariasi: GPT-2 tying[^gpt2-code], Llama-3-8B **tidak** tying (`tie_word_embeddings: false`).[^hf-llama3-config]

### 4.6 Biaya komputasi, memori, dan optimasi engineering
- **Parameter**: $V \cdot d_{\text{model}}$ (+$V$ jika bias) — Persamaan 9.
- **FLOPs forward**: $\approx 2 B T V d_{\text{model}}$ (satu multiply-add per elemen).
- **Memori logits**: tensor $(B, T, V)$ sering **lebih besar dari aktivasi seluruh blok** pada vocabulary besar; gradien terhadap logits berukuran sama (§7.4).
- **Optimasi training**: (i) *fused/chunked linear cross-entropy* menghitung loss per potongan tanpa mematerialisasi logits penuh (mis. Liger Kernel)[^liger-2024]; (ii) *vocabulary-parallel output layer* pada Megatron-LM memecah $W_U$ sepanjang dimensi $V$ antar GPU dan hanya meng-all-reduce statistik softmax (maksimum dan jumlah eksponen), bukan logits penuh.[^shoeybi-2019]
- **Optimasi inference**: saat decoding autoregresif dengan KV cache, hanya hidden state **posisi terakhir** yang perlu diproyeksikan; pustaka modern menyediakan opsi membatasi perhitungan logits ke posisi yang dibutuhkan. Tetap, pembacaan bobot head ($V \cdot d_{\text{model}}$) per token menjadi lalu lintas memori yang signifikan pada batch kecil (§7.4).

### 4.7 Alternatif untuk vocabulary sangat besar (konteks historis)
Hierarchical softmax[^morin-bengio-2005], sampled softmax[^jean-2015], dan adaptive softmax[^grave-2017] menurunkan biaya dari $O(V)$ menjadi sub-linear, dengan konsekuensi aproksimasi/struktur tambahan. Pada era GPU modern, **full softmax + rekayasa sistem** (§4.6) umumnya lebih disukai karena akurat, sederhana, dan efisien secara hardware; alternatif di atas tetap relevan sebagai latar sejarah dan untuk kasus sumber daya ekstrem.

### 4.8 Batas ekspresivitas: softmax bottleneck
Tanpa bias, matriks logits atas $N$ konteks adalah $Z = H W_U^\top$ dengan $\operatorname{rank}(Z) \le d_{\text{model}}$; setelah normalisasi per baris, matriks log-probabilitas berperingkat $\le d_{\text{model}} + 1$ (Persamaan 11). Yang et al. berargumen bahwa log-probabilitas bahasa alami dapat berperingkat jauh lebih tinggi, sehingga softmax tunggal menjadi "bottleneck"; solusi yang diusulkan adalah *Mixture of Softmaxes*.[^yang-2018] **Status pengetahuan**: ini argumen teoretis tentang ekspresivitas; dampak praktisnya diperdebatkan, dan LLM skala besar tetap memakai softmax tunggal dengan sukses empiris.

### 4.9 Interaksi dengan decoding
Pipeline inference tipikal: logits posisi terakhir → skala temperature ($z/\tau$) → filter top-k / top-p (nucleus)[^holtzman-2019] → softmax → sampling atau argmax. Urutan pasti bervariasi antar implementasi. Greedy decoding = argmax logits (softmax tidak perlu dihitung). Semua knob ini bekerja **di atas logits yang diproduksi head**, bukan di dalam head.

### 4.10 Varian dan aplikasi lain
- **BERT (masked LM)**: head berupa transformasi dense + aktivasi + LayerNorm, lalu linear yang diikat ke word embedding plus bias per token — menunjukkan pola "linear + softmax" yang sama pada arsitektur encoder.[^devlin-2019]
- **Klasifikasi kalimat**: linear output layer yang sama, tetapi $V$ diganti jumlah kelas dan inputnya representasi ter-pool (mis. token `[CLS]`).[^devlin-2019]
- **Interpretability (logit lens)**: menerapkan final norm + $W_U$ pada hidden state *layer tengah* untuk membaca "prediksi sementara" model — mungkin justru karena head bersifat linear sederhana.[^logit-lens-2020]
- **Knowledge distillation**: logits head adalah sinyal lunak (soft targets) yang ditransfer dari model guru ke murid.

### 4.11 Kelebihan dan kekurangan

| Aspek | Kelebihan | Kekurangan / batasan |
|---|---|---|
| Kesederhanaan | Satu matmul; mudah di-fuse, diparalelkan, dikuantisasi | Tetap $O(V)$ per posisi |
| Diferensiabilitas | Gradien bersih $p-y$; melatih seluruh jaringan | — |
| Parameter | Dapat dihemat via tying | Tanpa tying, matriks terbesar model |
| Ekspresivitas | Cukup untuk LLM skala besar secara empiris | Softmax bottleneck (argumen teoretis peringkat rendah)[^yang-2018] |
| Memori | — | Tensor logits $(B,T,V)$ dominan saat training; butuh fused/chunked CE |
| Interpretasi | Logit = kesamaan arah dengan embedding token | Logit tidak unik (invarian pergeseran); bukan probabilitas |

---

## 5. Formulasi Matematis

### Tabel simbol utama

| Simbol | Makna | Dimensi / satuan |
|---|---|---|
| $\mathcal{V}, V$ | Vocabulary dan ukurannya | $V$ integer (mis. 50257, 128256) |
| $d_{\text{model}}$ | Dimensi hidden state | integer (mis. 512, 768, 4096) |
| $B, T$ | Ukuran batch, panjang sekuens | integer |
| $N$ | Jumlah posisi valid (non-padding) dalam loss | integer |
| $h_t$ | Hidden state akhir posisi $t$ (setelah final norm) | $\mathbb{R}^{d_{\text{model}}}$ |
| $H$ | Kumpulan hidden state | $\mathbb{R}^{B \times T \times d_{\text{model}}}$ |
| $W_U$ | Matriks bobot output (unembedding / LM head) | $\mathbb{R}^{V \times d_{\text{model}}}$ |
| $b_U$ | Bias output (opsional) | $\mathbb{R}^{V}$ |
| $z_t, Z$ | Logits per posisi / batch | $\mathbb{R}^{V}$; $\mathbb{R}^{B \times T \times V}$ |
| $p_t$ | Distribusi probabilitas token posisi $t$ | $\mathbb{R}^{V}$, $\sum_i p_{t,i}=1$ |
| $y_t, y_{t,i}$ | Indeks token target; vektor one-hot | integer; $\{0,1\}^V$ |
| $E, e_i$ | Matriks embedding; baris ke-$i$ | $\mathbb{R}^{V \times d_{\text{model}}}$; $\mathbb{R}^{d_{\text{model}}}$ |
| $L_t, L$ | Loss per posisi; loss rata-rata | skalar $\ge 0$ |
| $\tau$ | Temperature decoding | skalar $> 0$ |
| $\varepsilon$ | Koefisien label smoothing | $[0,1)$ |
| $\eta$ | Learning rate | skalar $> 0$ |
| $\mathrm{PP}$ | Perplexity | skalar $\ge 1$ |

### Persamaan 1 — Transformasi affine per posisi
$$
z_t = W_U h_t + b_U \tag{1}
$$
- **Simbol**: $z_t$ vektor logits posisi $t$; $W_U$ matriks output; $h_t$ hidden state; $b_U$ bias (boleh nol).
- **Cara membaca**: "logit pada posisi t sama dengan W-U dikali h-t, ditambah b-U".
- **Intuisi**: setiap baris $w_i$ bertindak sebagai "detector arah" untuk token $i$; logit mengukur kesesuaian $h_t$ dengan arah tersebut.
- **Asumsi**: $h_t$ sudah merupakan keluaran akhir jaringan (setelah final norm pada arsitektur pre-LN); dimensi cocok.
- **Peran**: definisi inti topik; seluruh pembahasan lain dibangun di atasnya.

### Persamaan 2 — Bentuk batch
$$
Z = H W_U^{\top} + b_U \tag{2}
$$
- **Simbol**: $H \in \mathbb{R}^{B \times T \times d_{\text{model}}}$; $W_U^\top \in \mathbb{R}^{d_{\text{model}} \times V}$; bias di-broadcast ke semua posisi; $Z \in \mathbb{R}^{B \times T \times V}$.
- **Cara membaca**: "Z sama dengan H dikali W-U transpose, ditambah bias yang disiarkan".
- **Intuisi**: satu perkalian matriks besar menerapkan head identik ke semua posisi dan semua contoh sekaligus — inilah bentuk yang dieksekusi GPU dan `nn.Linear` ($y = xW^\top + b$).[^pytorch-linear]
- **Asumsi**: perkalian batched standar; bobot berbagi antar posisi.
- **Peran**: menjelaskan bentuk tensor dan biaya komputasi (§4.6).

### Persamaan 3 — Softmax
$$
p_{t,i} = \frac{\exp(z_{t,i})}{\sum_{j=1}^{V} \exp(z_{t,j})} \tag{3}
$$
- **Simbol**: $p_{t,i}$ probabilitas token $i$ pada posisi $t$; $z_{t,i}$ logit token $i$; penyebut menjumlah seluruh vocabulary.
- **Cara membaca**: "p-t-i sama dengan eksponen logit token i dibagi jumlah eksponen semua logit".
- **Intuisi**: eksponensiasi membuat semua skor positif dan menekankan selisih; normalisasi menjadikannya distribusi. Selisih logit menentukan rasio probabilitas: $p_i / p_j = \exp(z_i - z_j)$.
- **Asumsi**: logit real berhingga; tanpa parameter tambahan.
- **Peran**: jembatan dari ruang skor ke ruang probabilitas untuk loss dan sampling.[^goodfellow-2016]

### Persamaan 4 — Softmax stabil dan logsumexp
$$
p_{t,i} = \frac{\exp(z_{t,i} - m_t)}{\sum_j \exp(z_{t,j} - m_t)}, \quad m_t = \max_j z_{t,j}; \qquad
\operatorname{logsumexp}(z_t) = m_t + \log \sum_j \exp(z_{t,j} - m_t) \tag{4}
$$
- **Simbol**: $m_t$ maksimum logit posisi $t$; operator $\operatorname{logsumexp}$ = log dari jumlah eksponen, dihitung stabil.
- **Cara membaca**: "kurangi setiap logit dengan maksimumnya sebelum dieksponensiasi; logsumexp adalah maksimum ditambah log jumlah eksponen yang sudah digeser".
- **Intuisi**: softmax **invarian terhadap pergeseran konstanta** per baris ($z \to z + c\mathbf{1}$ tidak mengubah $p$); memilih $c = -m_t$ membuat eksponen terbesar tepat 1 sehingga tidak overflow.
- **Asumsi**: pergeseran seragam pada satu posisi; berlaku eksak, bukan aproksimasi.
- **Peran**: dasar implementasi numerik semua framework; juga menjelaskan mengapa logits tidak unik dan komponen bias seragam tidak teridentifikasi.[^pytorch-cross-entropy]

### Persamaan 5 — Cross-entropy per posisi dan per sekuens
$$
L_t = -\sum_{i=1}^{V} y_{t,i} \log p_{t,i} = -\log p_{t, y_t}
= \operatorname{logsumexp}(z_t) - z_{t, y_t}; \qquad
L = \frac{1}{N} \sum_{t \in \text{valid}} L_t \tag{5}
$$
- **Simbol**: $y_{t,i}$ one-hot target; $y_t$ indeks token benar; $N$ jumlah posisi valid (padding dikecualikan).
- **Cara membaca**: "loss posisi t adalah minus log probabilitas token target, setara logsumexp logits dikurangi logit target; loss total adalah rata-ratanya atas posisi valid".
- **Intuisi**: menghukum model sebesar "kejutan" melihat token benar; bentuk logsumexp menghitung loss **langsung dari logits** tanpa membentuk probabilitas secara terpisah (stabil dan hemat).
- **Asumsi**: target one-hot (atau distribusi halus bila label smoothing, Persamaan 12); posisi valid saja.
- **Peran**: objektif training yang menghasilkan gradien bersih pada Persamaan 6.[^pytorch-cross-entropy]

### Persamaan 6 — Gradien (hasil turunan chain rule)
$$
\frac{\partial L_t}{\partial z_t} = p_t - y_t; \qquad
\frac{\partial L_t}{\partial W_U} = (p_t - y_t)\, h_t^{\top}; \qquad
\frac{\partial L_t}{\partial b_U} = p_t - y_t; \qquad
\frac{\partial L_t}{\partial h_t} = W_U^{\top} (p_t - y_t) \tag{6}
$$
- **Simbol**: semua seperti tabel; $(p_t - y_t) h_t^\top$ adalah outer product berbentuk $V \times d_{\text{model}}$.
- **Cara membaca**: "gradien loss terhadap logits adalah probabilitas dikurangi target; terhadap bobot adalah outer product selisih itu dengan hidden state; terhadap hidden state adalah W-U transpose dikali selisih itu".
- **Intuisi**: sinyal belajar = "seberapa salah distribusi saya". Komponen target bernilai $p_{\text{target}} - 1 < 0$ (logit target dinaikkan), komponen lain $p_i > 0$ (diturunkan). Gradien terhadap $h_t$ meneruskan koreksi ke seluruh jaringan.
- **Asumsi**: $L_t$ dari Persamaan 5 dengan softmax standar; untuk loss sekuens, jumlahkan/rata-ratakan kontribusi antar posisi. Dengan tying, tambahkan gradien dari peran embedding (§4.4).
- **Peran**: menjelaskan *bagaimana* lapisan ini melatih seluruh Transformer; dipakai pada contoh numerik §7.1.

### Persamaan 7 — Weight tying
$$
W_U = E, \qquad z_{t,i} = e_i^{\top} h_t \; (+\, b_U); \qquad
\text{input embedding}_{\text{Vaswani}} = \sqrt{d_{\text{model}}} \; e_{x_t} \tag{7}
$$
- **Simbol**: $E$ matriks embedding; $e_i$ baris ke-$i$; $x_t$ token input posisi $t$.
- **Cara membaca**: "bobot output sama dengan matriks embedding; logit token i adalah dot product embedding token i dengan hidden state; pada konvensi paper asli, embedding input dikali akar d-model".
- **Intuisi**: token yang *diprediksi* seharusnya hidup di ruang semantik yang sama dengan token yang *dibaca*; prediksi = pencarian token yang embedding-nya paling searah dengan pikiran model ($h_t$).
- **Asumsi**: dimensi embedding = $d_{\text{model}}$; penskalaan $\sqrt{d_{\text{model}}}$ adalah konvensi paper asli untuk peran input, bukan keharuan matematis.[^vaswani-2017][^press-wolf-2017]
- **Peran**: dasar penghematan parameter dan interpretasi geometris head (§7.1 langkah 6).

### Persamaan 8 — Temperature
$$
p_i = \frac{\exp(z_i / \tau)}{\sum_j \exp(z_j / \tau)} \tag{8}
$$
- **Simbol**: $\tau > 0$ temperature; $z_i$ logits (posisi terakhir).
- **Cara membaca**: "bagi setiap logit dengan tau, lalu softmax".
- **Intuisi**: $\tau < 1$ mempertajam distribusi (mendekati argmax saat $\tau \to 0$); $\tau > 1$ meratakan (mendekati seragam saat $\tau \to \infty$); $\tau = 1$ distribusi asli model.
- **Asumsi**: diterapkan saat decoding; training standar memakai $\tau = 1$.
- **Peran**: knob utama kreativitas/keragaman generasi (§7.3).[^jurafsky-martin][^holtzman-2019]

### Persamaan 9 — Parameter dan FLOPs
$$
P_{\text{head}} = V \, d_{\text{model}} \; (+V \text{ jika bias}); \qquad
\text{FLOPs}_{\text{forward}} \approx 2 \, B \, T \, V \, d_{\text{model}} \tag{9}
$$
- **Simbol**: $P_{\text{head}}$ jumlah parameter head; faktor 2 = satu perkalian + satu penjumlahan per elemen.
- **Cara membaca**: "parameter head adalah V kali d-model; FLOPs forward kira-kira dua kali B kali T kali V kali d-model".
- **Intuisi**: biaya head tumbuh linear terhadap vocabulary — alasan ia menjadi hotspot pada vocab besar.
- **Asumsi**: mengabaikan biaya softmax (lebih kecil, $O(BTV)$) dan bias.
- **Peran**: dasar semua anggaran kapasitas di §7.4.

### Persamaan 10 — Perplexity
$$
\mathrm{PP} = \exp\!\left( \frac{1}{N} \sum_{t} L_t \right) \tag{10}
$$
- **Simbol**: $L_t$ cross-entropy per posisi (log natural).
- **Cara membaca**: "perplexity adalah eksponen dari rata-rata cross-entropy".
- **Intuisi**: "jumlah pilihan efektif" yang dirasakan model per token; untuk satu token, $\mathrm{PP} = 1/p_{\text{target}}$.
- **Asumsi**: log natural; posisi valid saja.
- **Peran**: metrik evaluasi standar language model.[^jurafsky-martin]

### Persamaan 11 — Batas peringkat (softmax bottleneck)
$$
\operatorname{rank}(H W_U^{\top}) \le d_{\text{model}}; \qquad
\operatorname{rank}(\log P) \le d_{\text{model}} + 1 \tag{11}
$$
- **Simbol**: $H \in \mathbb{R}^{N \times d_{\text{model}}}$ hidden state semua konteks; $\log P$ matriks log-probabilitas model ($\log P = Z - c\mathbf{1}^\top$, dengan $c$ vektor logsumexp per baris).
- **Cara membaca**: "peringkat matriks logits paling tinggi d-model; peringkat matriks log-probabilitas paling tinggi d-model tambah satu".
- **Intuisi**: normalisasi softmax hanya menambah satu arah peringkat (vektor konstan per baris); dengan $V \gg d_{\text{model}}$, ada distribusi bahasa yang secara teoretis tak dapat direpresentasikan persis oleh satu softmax.[^yang-2018]
- **Asumsi**: tanpa bias (kasus umum LM head); bias menambah paling banyak satu peringkat lagi. Ini batas ekspresivitas teoretis, bukan klaim kegagalan praktis.
- **Peran**: menandai batas konseptual desain "satu linear + satu softmax".

### Persamaan 12 — Label smoothing (varian training)
$$
\tilde{y}_{t,i} = (1 - \varepsilon)\, y_{t,i} + \frac{\varepsilon}{V}; \qquad
\frac{\partial L_t}{\partial z_t} = p_t - \tilde{y}_t \tag{12}
$$
- **Simbol**: $\tilde{y}_t$ target yang dihaluskan; $\varepsilon$ koefisien smoothing (0.1 pada Transformer asli).
- **Cara membaca**: "target halus adalah one-hot dikali satu minus epsilon, ditambah epsilon per V; gradiennya menjadi p dikurangi target halus".
- **Intuisi**: mencegah model terlalu percaya diri; semua token mendapat sedikit massa target.
- **Asumsi**: smoothing seragam; mengubah kalibrasi dan (biasanya) memperburuk perplexity meski dapat memperbaiki метrik tugas.[^vaswani-2017]
- **Peran**: menunjukkan bahwa "target" dalam Persamaan 5–6 dapat digeneralisasi.

---

## 6. Diagram dan Penjelasan Visual

### Diagram 6.1 — Posisi linear output layer dalam Transformer decoder-only lengkap

```mermaid
flowchart TD
    A["Input: token IDs<br/>shape (B, T)"] --> B["Token Embedding + informasi posisi<br/>shape (B, T, d_model)"]
    B --> C["Decoder Block 1<br/>Masked Self-Attention + FFN<br/>Residual + LayerNorm"]
    C --> D["Decoder Block 2 ... N<br/>struktur identik"]
    D --> E["Final LayerNorm / RMSNorm<br/>shape (B, T, d_model)"]
    E --> F["LINEAR OUTPUT LAYER - LM Head<br/>z = h W_U^T + b<br/>shape (B, T, V)"]
    F --> G["Softmax<br/>probabilitas (B, T, V)"]
    G --> H["Training: cross-entropy loss"]
    G --> I["Inference: decoding - greedy / sampling"]
    classDef fokus fill:#fff3bf,stroke:#e6a700,stroke-width:2px;
    class F fokus;
```

**Penjelasan.** Aliran berjalan atas-ke-bawah: token masuk sebagai indeks, diubah menjadi vektor, diproses $N$ blok (satu-satunya tempat antar-posisi berinteraksi), dinormalisasi, lalu **head (kotak kuning)** memproyeksikan setiap vektor $d_{\text{model}}$ menjadi $V$ logit. Perhatikan perubahan bentuk tensor: dimensi terakhir berubah dari $d_{\text{model}}$ ke $V$ hanya di head. Pada Transformer encoder–decoder asli, rantai yang sama berlaku di sisi decoder; encoder tidak memiliki head ini.

### Diagram 6.2 — Weight tying: satu matriks, dua peran

```mermaid
flowchart LR
    X["Token input x_t"] -->|"lookup baris ke-x_t"| E["E - matriks bersama<br/>V x d_model<br/>baris i = embedding token i"]
    E -->|"vektor input kali akar d_model"| T["Stack Transformer<br/>menghasilkan h_t"]
    T -->|"h_t"| Z["Logit token i:<br/>z_i = e_i . h_t"]
    E -->|"baris i = classifier token i"| Z
    classDef fokus fill:#fff3bf,stroke:#e6a700,stroke-width:2px;
    class E fokus;
```

**Penjelasan.** Matriks $E$ (kuning) dipakai dua kali: di awal sebagai *lookup table* input, dan di akhir sebagai *bank classifier* — logit token $i$ adalah dot product baris $E[i]$ dengan $h_t$. Gradien dari kedua penggunaan diakumulasi ke matriks yang sama. Hemat parameter: tidak ada $W_U$ terpisah.

### Diagram 6.3 — Urutan operasi training (forward dan backward)

```mermaid
sequenceDiagram
    participant HS as Hidden States
    participant LH as Linear Head
    participant CE as LogSoftmax + NLL fused
    HS->>LH: h_t untuk semua posisi t
    LH->>CE: logits z_t berukuran B x T x V
    Note over CE: L_t = logsumexp(z_t) - z_target
    CE-->>LH: grad_z = p_t - y_t
    LH-->>HS: grad_h = W_U^T (p_t - y_t)
    Note over LH: grad_W = (p_t - y_t) h_t^T
```

**Penjelasan.** Garis penuh = forward, garis putus-putus = backward. Loss dihitung langsung dari logits secara fused (tanpa tensor probabilitas terpisah yang disimpan). Gradien $p - y$ kembali ke head, lalu diteruskan sebagai $W_U^\top(p-y)$ ke seluruh jaringan. Inilah alasan praktis mengapa framework meminta logits, bukan probabilitas.

### Diagram 6.4 — Pipeline decoding pada inference

```mermaid
flowchart LR
    A["h_last - posisi terakhir<br/>d_model"] --> B["Linear Head<br/>logits z berukuran V"]
    B --> C["Skala temperature<br/>z dibagi tau"]
    C --> D["Filter top-k / top-p"]
    D --> E["Softmax"]
    E --> F["Sampling atau argmax"]
    F --> G["Token berikutnya"]
    classDef fokus fill:#fff3bf,stroke:#e6a700,stroke-width:2px;
    class B fokus;
```

**Penjelasan.** Berbeda dari training (semua posisi), inference autoregresif hanya memproyeksikan hidden state **terakhir**. Knob decoding bekerja pada logits hasil head; urutan temperature/filter dapat bervariasi antar implementasi. Token hasil sampling diumpankan kembali ke model (loop autoregresif, tidak digambar demi kesederhanaan).

---

## 7. Contoh Numerik dan Ilustrasi Praktis

> [!example] Setup contoh utama
> Vocabulary mini $V = 4$: `["kucing", "tikus", "makan", "tidur"]`, $d_{\text{model}} = 3$. Konteks "kucing suka …" menghasilkan hidden state akhir (nilai ilustratif, bukan dari model nyata):
> $$h = \begin{bmatrix} 1.0 \\ 0.5 \\ -0.5 \end{bmatrix}, \qquad
> W_U = \begin{bmatrix} 0.2 & 0.1 & 0.4 \\ 0.1 & 0.3 & 0.2 \\ 0.5 & 0.4 & -0.2 \\ -0.3 & 0.2 & 0.5 \end{bmatrix}, \qquad b_U = 0.$$
> Token target: **"makan"** (indeks 2, zero-based). Semua angka di bawah telah diverifikasi dengan NumPy dan dapat direproduksi (§7.1 langkah 7). Tanda desimal memakai titik.

### 7.1 Contoh 1 — Forward, loss, gradien, dan satu langkah SGD

**Langkah 1: logits (Persamaan 1).** Hitung dot product tiap baris dengan $h$:
- $z_1 = 0.2(1.0) + 0.1(0.5) + 0.4(-0.5) = 0.20 + 0.05 - 0.20 = 0.05$
- $z_2 = 0.1(1.0) + 0.3(0.5) + 0.2(-0.5) = 0.10 + 0.15 - 0.10 = 0.15$
- $z_3 = 0.5(1.0) + 0.4(0.5) - 0.2(-0.5) = 0.50 + 0.20 + 0.10 = 0.80$
- $z_4 = -0.3(1.0) + 0.2(0.5) + 0.5(-0.5) = -0.30 + 0.10 - 0.25 = -0.45$

Jadi $z = [0.05,\ 0.15,\ 0.80,\ -0.45]$.

**Langkah 2: softmax stabil (Persamaan 4).** $m = 0.80$; $z - m = [-0.75, -0.65, 0, -1.25]$;
$\exp(z-m) = [0.4724, 0.5220, 1.0000, 0.2865]$; jumlah $= 2.2809$.

| Token | kucing | tikus | makan | tidur |
|---|---|---|---|---|
| $p_i$ | 0.2071 | 0.2289 | **0.4384** | 0.1256 |

Interpretasi: model condong ke "makan" tetapi belum yakin (43.8%).

**Langkah 3: cross-entropy (Persamaan 5).** $L = -\ln(0.4384) = 0.8246$.
Cek via logsumexp: $\operatorname{logsumexp}(z) = 0.80 + \ln(2.2809) = 1.6246$; $L = 1.6246 - 0.80 = 0.8246$. ✓
Perplexity satu token ini $= e^{0.8246} = 2.2809 = 1/p_{\text{target}}$ (Persamaan 10).

**Langkah 4: gradien (Persamaan 6).**
$$p - y = [0.2071,\ 0.2289,\ -0.5616,\ 0.1256]$$
Baris target negatif (logitnya akan dinaikkan), baris lain positif. Gradien bobot = outer product $(p-y)h^\top$; misalnya baris "makan":
$$\frac{\partial L}{\partial w_{\text{makan}}} = -0.5616 \cdot [1.0, 0.5, -0.5] = [-0.5616, -0.2808, 0.2808].$$
Gradien terhadap hidden state: $\partial L / \partial h = W_U^\top (p - y) = [-0.2542, -0.1101, 0.3037]$ — sinyal yang mengalir balik ke seluruh blok Transformer.

**Langkah 5: satu langkah SGD ($\eta = 0.1$).** $W_U \leftarrow W_U - 0.1 (p-y)h^\top$; baris "makan" menjadi $[0.5562, 0.4281, -0.2281]$. Logit baru $z' = [0.0189, 0.1157, 0.8842, -0.4688]$; probabilitas "makan" naik menjadi **0.4666** dan loss turun menjadi **0.7622**. Satu gradien kecil sudah menggerakkan model ke arah yang benar.

**Langkah 6: interpretasi weight tying (Persamaan 7).** Jika baris $W_U$ adalah embedding token, cosine similarity $\cos(e_i, h) = [0.089, 0.327, \mathbf{0.974}, -0.596]$: embedding "makan" hampir searah dengan $h$ — head memilih token yang "paling searah dengan pikiran model".

**Langkah 7: reproduksi mandiri.**

```python
import numpy as np
h = np.array([1.0, 0.5, -0.5])
W = np.array([[0.2,0.1,0.4],[0.1,0.3,0.2],[0.5,0.4,-0.2],[-0.3,0.2,0.5]])
z = W @ h                                # [0.05 0.15 0.8 -0.45]
e = np.exp(z - z.max()); p = e / e.sum() # softmax stabil
L = -np.log(p[2])                        # 0.8246
g = p.copy(); g[2] -= 1                  # p - y
grad_W = np.outer(g, h); grad_h = W.T @ g
W2 = W - 0.1 * grad_W                    # satu langkah SGD
```

### 7.2 Contoh 2 — Invarian pergeseran dan bahaya overflow
Tambahkan 100 ke semua logit: $z + 100 = [100.05, 100.15, 100.80, 99.55]$.
- **Naif**: $\exp(100.80) \approx 5.98 \times 10^{43}$, melebihi maksimum float32 ($\approx 3.4 \times 10^{38}$) → `inf` → `NaN`. Ambang overflow: $z > 88.72$ (fp32), $z > 11.09$ (fp16).
- **Stabil**: kurangi $m = 100.80$; selisihnya kembali $[-0.75, -0.65, 0, -1.25]$ → probabilitas **identik persis** dengan §7.1.
Implikasi: (i) logit bukan besaran unik — hanya selisihnya bermakna; (ii) komponen bias yang seragam tidak berpengaruh; (iii) pengurangan maksimum selalu aman dan wajib.

### 7.3 Contoh 3 — Efek temperature (Persamaan 8)
Dengan logits yang sama $z = [0.05, 0.15, 0.80, -0.45]$:

| $\tau$ | $z/\tau$ | kucing | tikus | makan | tidur |
|---|---|---|---|---|---|
| 0.5 | [0.10, 0.30, 1.60, −0.90] | 0.1414 | 0.1727 | **0.6338** | 0.0520 |
| 1.0 | [0.05, 0.15, 0.80, −0.45] | 0.2071 | 0.2289 | **0.4384** | 0.1256 |
| 2.0 | [0.025, 0.075, 0.40, −0.225] | 0.2334 | 0.2453 | **0.3396** | 0.1817 |

Interpretasi: $\tau = 0.5$ membuat model lebih "berani" memilih kandidat teratas (cocok untuk jawaban faktual); $\tau = 2$ meratakan peluang (lebih eksploratif, tetapi berisiko ngawur). Inilah trade-off yang diatur pengguna aplikasi LLM.

### 7.4 Contoh 4 — Anggaran skala nyata (parameter, memori, FLOPs)

**Parameter head** (Persamaan 9; konfigurasi dari sumber yang dikutip):

| Model | $V$ | $d_{\text{model}}$ | $V \times d_{\text{model}}$ | Tying? | Porsi terhadap total |
|---|---|---|---|---|---|
| Transformer base (2017) | 37000 | 512 | 18944000 | Ya — 3 matriks berbagi satu[^vaswani-2017] | ±29% dari 65M |
| GPT-2 small | 50257 | 768 | 38597376 | Ya[^gpt2-code][^hf-gpt2] | ±31% dari ±124M |
| GPT-3 175B | 50257 | 12288 | 617558016 | (tidak dibahas) | ±0.35% dari 175B[^brown-2020] |
| Llama-3-8B | 128256 | 4096 | 525336576 | **Tidak**[^hf-llama3-config] | head ±6.5%; embedding+head ±13.1% dari ±8.03B |

- **Penghematan tying pada Transformer base**: tanpa tying, tiga matriks $37000 \times 512$ butuh $3 \times 18944000 = 56832000$ parameter; dengan tying hanya 18944000 → hemat **37888000** parameter.
- **Llama-3-8B tanpa tying**: dua matriks terpisah → $2 \times 525336576 = 1050673152$ parameter (±1.05 miliar) hanya untuk embedding + head.

**Memori logits saat training** (Llama-3-8B, $B=8$, $T=2048$):
jumlah elemen $= 8 \times 2048 \times 128256 = 2101346304$.
- float32: $\times 4$ byte $= 8.41$ GB $= 7.83$ GiB; bf16: 3.91 GiB.
- Gradien terhadap logits berukuran sama → total fp32 ±15.7 GiB **hanya untuk logits + gradiennya**, belum termasuk aktivasi blok lain. Inilah motivasi fused/chunked cross-entropy[^liger-2024] dan vocabulary parallelism.[^shoeybi-2019]

**FLOPs** (Persamaan 9): per token $2 \times 4096 \times 128256 \approx 1.05$ GFLOP; satu batch $8 \times 2048$ token → ±17.2 TFLOP hanya untuk head. Dibandingkan aproksimasi forward seluruh model ($2N \approx 16.06$ GFLOP/token untuk $N = 8.03$B), head ≈ **6.5%** dari komputasi forward.

**Inference batch-1**: setiap token tetap harus membaca seluruh bobot head — 525336576 parameter bf16 ≈ **1.05 GB per token** dari memori GPU; pada decoding yang memory-bandwidth-bound ini kontribusi latensi yang nyata. Sebaliknya, tensor logits inference hanya $1 \times 1 \times 128256$ (≈0.5 MB fp32) — kecil; yang mahal adalah *membaca bobotnya*, bukan menyimpan logitsnya.

> [!warning] Jebakan implementasi yang umum
> 1. Memasukkan probabilitas (hasil softmax) ke `cross_entropy` → softmax ganda, gradien salah, training lambat/gagal.[^pytorch-cross-entropy]
> 2. Menghitung `exp(logits)` tanpa pengurangan maksimum → `NaN` pada logit besar.
> 3. Menghitung logits untuk **semua** posisi saat decoding autoregresif → pemborosan komputasi/memori faktor $T$.
> 4. Lupa bahwa arsitektur pre-LN memerlukan **final norm sebelum head** — melewati norm mengubah skala logits dan kalibrasi.
> 5. Menganggap logits sebagai probabilitas (logits bisa negatif dan tidak berjumlah 1).

---

## 8. Ringkasan dan Poin Kunci

1. **Definisi**: linear output layer adalah transformasi affine $z_t = W_U h_t + b_U$ yang memetakan hidden state akhir ($d_{\text{model}}$) ke logits atas vocabulary ($V$); ia adalah komponen terakhir yang terparameterisasi dalam Transformer generatif.
2. **Pemisahan tugas**: head menghasilkan *skor*; softmax menghasilkan *probabilitas*; cross-entropy menghasilkan *loss*. Ketiganya terpisah secara konseptual namun di-fuse secara implementatif demi stabilitas dan efisiensi.
3. **Gradien $p - y$**: sinyal belajar seluruh jaringan lahir di lapisan ini; baris bobot token target ditarik mendekati arah $h_t$, yang lain dijauhkan.
4. **Weight tying** ($W_U = E$) menyatukan ruang semantik input–output, memangkas $V \cdot d_{\text{model}}$ parameter, dan dipakai paper asli serta GPT-2; Llama-3-8B memilih tidak tying — sebuah trade-off, bukan aturan mutlak.
5. **Invarian pergeseran softmax** menjelaskan stabilitas numerik (pengurangan maksimum), ketidakunikan logits, dan ketidakberpengaruhannya bias seragam.
6. **Skala itu penting**: head adalah matriks terbesar pada model kecil (±31% GPT-2) dan hotspot memori logits pada training vocab besar; solusinya fused/chunked CE dan vocabulary parallelism.
7. **Training vs inference**: semua posisi diproyeksikan saat training (teacher forcing paralel); hanya posisi terakhir saat decoding — asimetri yang penting untuk efisiensi.
8. **Batas teoretis**: softmax bottleneck membatasi peringkat log-probabilitas ke $d_{\text{model}}+1$; ini argumen ekspresivitas, bukan bukti kegagalan praktis.
9. **Koneksi ke decoding**: temperature, top-k, top-p semuanya memanipulasi logits produksi head — memahami head berarti memahami dari mana semua knob generasi bekerja.

---

## 9. Quick Reference Card (Cheatsheet)

**Definisi kilat**
- Linear output layer / LM head / unembedding: affine $d_{\text{model}} \to V$ di ujung Transformer.
- Logits: skor real tak terbatas, invarian pergeseran seragam; bukan probabilitas.
- Weight tying: $W_U = E$ (embedding input = classifier output).

**Persamaan kunci**

| Nama | Rumus |
|---|---|
| Forward | $z_t = W_U h_t + b_U$; batch: $Z = H W_U^\top + b_U$ |
| Softmax | $p_i = \exp(z_i)/\sum_j \exp(z_j)$ |
| Stabil | kurangi $m=\max_j z_j$ dulu; $\operatorname{logsumexp}(z) = m + \log\sum_j e^{z_j-m}$ |
| Loss | $L_t = -\log p_{\text{target}} = \operatorname{logsumexp}(z_t) - z_{t,\text{target}}$ |
| Gradien | $\partial L/\partial z = p - y$; $\partial L/\partial W = (p-y)h^\top$; $\partial L/\partial h = W^\top(p-y)$ |
| Tying | $z_i = e_i^\top h$; input embedding $\times\sqrt{d_{\text{model}}}$ (konvensi Vaswani) |
| Temperature | $p = \operatorname{softmax}(z/\tau)$ |
| Biaya | $P = V d_{\text{model}} (+V)$; FLOPs $\approx 2BTVd_{\text{model}}$; memori logits $= BTV \times \text{bytes}$ |
| Perplexity | $\mathrm{PP} = \exp(\bar{L})$ |
| Batas peringkat | $\operatorname{rank}(\log P) \le d_{\text{model}} + 1$ (tanpa bias) |

**Simbol**: $V$ = ukuran vocabulary; $d_{\text{model}}$ = dimensi hidden; $B, T$ = batch, panjang sekuens; $h_t$ = hidden state akhir; $W_U, b_U$ = bobot & bias head; $z, p, y$ = logits, probabilitas, target one-hot; $\tau$ = temperature; $\eta$ = learning rate.

**Parameter konfigurasi umum**

| Parameter | Fungsi | Contoh nilai |
|---|---|---|
| `vocab_size` ($V$) | Dimensi keluaran head | 50257 (GPT-2), 128256 (Llama 3) |
| `hidden_size` / `n_embd` ($d_{\text{model}}$) | Dimensi masukan head | 768 (GPT-2), 4096 (Llama-3-8B) |
| `bias` | Bias per token (opsional) | `False` pada GPT-2/Llama |
| `tie_word_embeddings` | Ikat head ke embedding | `true` GPT-2; `false` Llama-3-8B |
| `temperature`, `top_k`, `top_p` | Knob decoding di atas logits | 0.7–1.0; 50; 0.9 |

**Checklist proses**
- Training: hidden semua posisi → head → logits → `cross_entropy(logits, labels)` (fused, stabil) → backward $p-y$.
- Inference: hidden posisi terakhir → head → (temperature → top-k/p) → softmax → sample/argmax.
- Selalu: logits fp32 untuk softmax; jangan softmax sebelum `cross_entropy`; final norm sebelum head.

---

## 10. Knowledge Assessment (Soal Evaluasi)

**Q1 (konseptual).** Mengapa softmax *bukan* bagian dari linear output layer, dan mengapa `F.cross_entropy` dirancang menerima logits mentah alih-alih probabilitas? Kaitkan jawaban Anda dengan stabilitas numerik dan efisiensi memori.

**Q2 (numerik).** Diberikan $h = [0.5, -1.0, 2.0]^\top$, $b_U = 0$, dan
$$W_U = \begin{bmatrix} 0.3 & 0.2 & 0.1 \\ -0.1 & 0.5 & 0.4 \\ 0.6 & -0.3 & 0.5 \\ 0.0 & 0.1 & -0.2 \end{bmatrix}$$
untuk vocabulary `["a", "b", "c", "d"]` dengan target **"c"** (indeks 2). Hitung: (a) logits $z$; (b) probabilitas softmax dengan pengurangan maksimum (tampilkan hasil antara); (c) cross-entropy $L$; (d) gradien $\partial L / \partial z$.

**Q3 (analitis–numerik).** Sebuah model memiliki $V = 64000$, $d_{\text{model}} = 2048$. (a) Berapa parameter head tanpa bias? Dengan bias? (b) Berapa parameter yang dihemat jika weight tying diaktifkan (dibandingkan head terpisah tanpa bias)? (c) Berapa memori tensor logits untuk $B = 4$, $T = 1024$ dalam float32 (nyatakan dalam GB dan GiB)? (d) Jelaskan satu teknik yang mengurangi kebutuhan memori ini tanpa mengubah hasil matematis loss.

**Q4 (analitis).** Buktikan bahwa $\operatorname{softmax}(z + c\mathbf{1}) = \operatorname{softmax}(z)$ untuk setiap konstanta $c$ (di mana $\mathbf{1}$ vektor semua-satu). Sebutkan dua implikasi praktisnya untuk desain/implementasi linear output layer.

**Q5 (konseptual).** (a) Mengapa saat training logits dihitung untuk **semua** posisi, tetapi saat decoding autoregresif cukup posisi **terakhir**? Jelaskan konsekuensi komputasi/memorinya. (b) Sebutkan satu keuntungan dan satu risiko weight tying, dan berikan satu contoh model nyata yang tying serta satu yang tidak.

---

## 11. Jawaban dan Pembahasan

**A1.** Linear layer adalah transformasi affine **terparameterisasi** ($W_U, b_U$); softmax adalah normalisasi **tanpa parameter**. Memisahkannya membuat head dapat dipakai ulang untuk keperluan lain (greedy = argmax tanpa softmax; top-k/p memfilter logits sebelum softmax). `F.cross_entropy` menerima logits karena ia menghitung `log_softmax + NLL` secara fused: (i) **stabil** — memakai trik pengurangan maksimum dan bentuk $L = \operatorname{logsumexp}(z) - z_{\text{target}}$, menghindari $\log(0)$ dan overflow $\exp$; (ii) **hemat memori** — tidak perlu menyimpan tensor probabilitas dan log-probabilitas terpisah untuk backward; gradiennya cukup $p - y$. Memasukkan probabilitas ke fungsi ini akan menerapkan softmax dua kali, merusak gradien dan memperlambat konvergensi.[^pytorch-cross-entropy]

**A2.**
(a) Logits (dot product per baris):
- $z_a = 0.3(0.5) + 0.2(-1.0) + 0.1(2.0) = 0.15 - 0.20 + 0.20 = 0.15$
- $z_b = -0.1(0.5) + 0.5(-1.0) + 0.4(2.0) = -0.05 - 0.50 + 0.80 = 0.25$
- $z_c = 0.6(0.5) - 0.3(-1.0) + 0.5(2.0) = 0.30 + 0.30 + 1.00 = 1.60$
- $z_d = 0.0(0.5) + 0.1(-1.0) - 0.2(2.0) = -0.10 - 0.40 = -0.50$

$z = [0.15,\ 0.25,\ 1.60,\ -0.50]$.
(b) $m = 1.60$; $z - m = [-1.45, -1.35, 0, -2.10]$; $\exp(z-m) = [0.23457, 0.25924, 1.00000, 0.12246]$; jumlah $= 1.61627$. Maka
$$p = [0.1451,\ 0.1604,\ 0.6187,\ 0.0758].$$
(c) $L = -\ln(0.6187) = 0.4801$. (Cek: $\operatorname{logsumexp} = 1.60 + \ln 1.61627 = 2.0801$; $L = 2.0801 - 1.60 = 0.4801$. ✓)
(d) $\partial L/\partial z = p - y = [0.1451,\ 0.1604,\ -0.3813,\ 0.0758]$. Komponen target negatif karena $0.6187 - 1 = -0.3813$: langkah gradien akan menaikkan logit "c" dan menurunkan yang lain.

**A3.**
(a) Tanpa bias: $64000 \times 2048 = 131072000$ parameter (±131.07 juta). Dengan bias: $+64000 = 131136000$.
(b) Tying menggantikan head terpisah dengan matriks embedding yang sudah ada → hemat **131072000** parameter (embedding tetap ada; head menjadi "gratis").
(c) Elemen logits $= 4 \times 1024 \times 64000 = 262144000$; float32 → $\times 4$ byte $= 1048576000$ byte $= 1.049$ GB $= 0.977$ GiB (1 GiB $= 2^{30}$ byte). Gradien logits akan menambah ukuran yang sama saat backward.
(d) *Fused/chunked linear cross-entropy* (mis. Liger Kernel): hitung logits per potongan posisi, langsung akumulasi loss dan gradiennya, lalu buang potongan itu — logits penuh $(B,T,V)$ tidak pernah dimaterialisasi sekaligus, tetapi hasil loss/gradien **identik secara matematis**.[^liger-2024] (Alternatif benar: vocabulary-parallel CE ala Megatron-LM.[^shoeybi-2019])

**A4.** Bukti:
$$\operatorname{softmax}(z + c\mathbf{1})_i = \frac{e^{z_i + c}}{\sum_j e^{z_j + c}} = \frac{e^{c} e^{z_i}}{e^{c} \sum_j e^{z_j}} = \frac{e^{z_i}}{\sum_j e^{z_j}} = \operatorname{softmax}(z)_i.$$
Faktor $e^c$ cancels karena muncul di pembilang dan penyebut. Implikasi (pilih dua): (i) **stabilitas numerik** — menggeser logits dengan $-\max_j z_j$ aman dan mencegah overflow; (ii) **logits tidak unik** — hanya selisih antar logit yang bermakna, sehingga komponen bias seragam tidak teridentifikasi (efektif hanya $V-1$ derajat kebebasan); (iii) dalam analisis peringkat, normalisasi per baris hanya menambah satu arah peringkat (dasar Persamaan 11).

**A5.**
(a) Training memakai *teacher forcing*: seluruh sekuens target diketahui, dan causal masking membuat prediksi setiap posisi hanya melihat masa lalu — sehingga semua $T$ posisi dapat diproses **paralel** dalam satu forward, memberi $T$ sinyal loss per sekuens. Inference bersifat autoregresif: token berikutnya belum ada, dan dengan KV cache hanya hidden state posisi terakhir yang baru; memproyeksikan posisi lama hanya menghasilkan logits yang sudah diketahui — pemborosan komputasi dan memori hingga faktor $T$ pada tensor $(B,T,V)$.
(b) Keuntungan tying: hemat $V \cdot d_{\text{model}}$ parameter dan regularisasi/penyelarasan semantik input–output yang terbukti memperbaiki perplexity.[^press-wolf-2017] Risikonya: satu vektor dipaksa menjalankan dua peran berbeda (representasi input vs prediksi output), yang dapat membatasi fleksibilitas model. Contoh nyata: **GPT-2 tying** (`logits = h @ wte^T`)[^gpt2-code]; **Llama-3-8B tidak tying** (`tie_word_embeddings: false`).[^hf-llama3-config]

---

## Referensi

Definisi footnote di bawah ini adalah mekanisme atribusi OKF v0.3: label footnote merupakan kunci penghubung ke entri `sources[].id` pada frontmatter (§5.1), bukan daftar sitasi gaya v0.1.

[^okf-spec]: Open Knowledge Format (OKF) v0.3 — SPEC.md, repositori resmi. https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
[^vaswani-2017]: Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS 2017. https://arxiv.org/abs/1706.03762
[^press-wolf-2017]: Press, O., & Wolf, L. (2017). *Using the Output Embedding to Improve Language Models*. EACL 2017. https://arxiv.org/abs/1608.05859
[^inan-2016]: Inan, H., Khosravi, K., & Socher, R. (2016). *Tying Word Vectors and Word Classifiers: A Loss Framework for Language Modeling*. ICLR 2017. https://arxiv.org/abs/1611.01462
[^yang-2018]: Yang, Z., Dai, Z., Salakhutdinov, R., & Cohen, W. W. (2018). *Breaking the Softmax Bottleneck: A High-Rank RNN Language Model*. ICLR 2018. https://arxiv.org/abs/1711.03953
[^grave-2017]: Grave, E., Joulin, A., Cissé, M., Grangier, D., & Jégou, H. (2017). *Efficient softmax approximation for GPUs*. ICML 2017. https://arxiv.org/abs/1609.04309
[^jean-2015]: Jean, S., Cho, K., Memisevic, R., & Bengio, Y. (2015). *On Using Very Large Target Vocabulary for Neural Machine Translation*. ACL 2015. https://arxiv.org/abs/1412.2007
[^morin-bengio-2005]: Morin, F., & Bengio, Y. (2005). *Hierarchical Probabilistic Neural Network Language Model*. AISTATS 2005, PMLR r5. https://proceedings.mlr.press/r5/morin05a.html
[^goodfellow-2016]: Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press. https://www.deeplearningbook.org/
[^radford-2019]: Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language Models are Unsupervised Multitask Learners*. OpenAI. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
[^gpt2-code]: OpenAI. Kode resmi GPT-2, `src/model.py` — memperlihatkan `logits = tf.matmul(h_flat, wte, transpose_b=True)` setelah `ln_f` (weight tying, tanpa bias). https://github.com/openai/gpt-2/blob/master/src/model.py
[^brown-2020]: Brown, T. B., et al. (2020). *Language Models are Few-Shot Learners* (GPT-3; Tabel 2.1: $d_{\text{model}} = 12288$ untuk 175B). NeurIPS 2020. https://arxiv.org/abs/2005.14165
[^devlin-2019]: Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL 2019. https://arxiv.org/abs/1810.04805
[^annotated-transformer]: Rush, A., et al. *The Annotated Transformer*. Harvard NLP. https://nlp.seas.harvard.edu/annotated-transformer/
[^pytorch-linear]: PyTorch. Dokumentasi `torch.nn.Linear` (bobot berbentuk $(\text{out}, \text{in})$; $y = xW^\top + b$). https://pytorch.org/docs/stable/generated/torch.nn.Linear.html
[^pytorch-cross-entropy]: PyTorch. Dokumentasi `torch.nn.functional.cross_entropy` (menerima logits mentah; menggabungkan `log_softmax` + `nll_loss`). https://pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html
[^shoeybi-2019]: Shoeybi, M., et al. (2019). *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*. https://arxiv.org/abs/1909.08053
[^llama3-2024]: Meta AI (2024). *The Llama 3 Herd of Models* (tokenizer 128K vocabulary). https://arxiv.org/abs/2407.21783
[^hf-gpt2]: Hugging Face. Model card `openai-community/gpt2` — versi terkecil 124M parameter; vocabulary BPE 50257. https://huggingface.co/openai-community/gpt2
[^hf-llama3-config]: Konfigurasi publik Meta-Llama-3-8B (mirror NousResearch): `vocab_size: 128256`, `hidden_size: 4096`, `tie_word_embeddings: false`, `num_hidden_layers: 32`. https://huggingface.co/NousResearch/Meta-Llama-3-8B/blob/main/config.json
[^holtzman-2019]: Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2019). *The Curious Case of Neural Text Degeneration* (nucleus/top-p sampling). ICLR 2020. https://arxiv.org/abs/1904.09751
[^xiong-2020]: Xiong, R., et al. (2020). *On Layer Normalization in the Transformer Architecture* (pre-LN). ICML 2020. https://arxiv.org/abs/2002.04745
[^liger-2024]: Hsu, P.-L., et al. (2024). *Liger Kernel: Efficient Triton Kernels for LLM Training* (termasuk fused linear cross-entropy). https://arxiv.org/abs/2410.10989
[^logit-lens-2020]: nostalgebraist (2020). *interpreting GPT: the logit lens*. LessWrong (sumber teknis non-peer-review, ditandai sebagai such). https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens
[^jurafsky-martin]: Jurafsky, D., & Martin, J. H. *Speech and Language Processing*, edisi ke-3 (draf). https://web.stanford.edu/~jurafsky/slp3/

---

## Lampiran A — Menempatkan Dokumen Ini dalam Bundle OKF

OKF mendistribusikan pengetahuan sebagai *bundle* (direktori berkas Markdown). Dokumen ini adalah satu **concept** dengan ID `linear-output-layer` (nama berkas tanpa `.md`). Penempatan minimal yang konforman:[^okf-spec]

```text
bundles/linear-output-layer/
  index.md                  <- metadata bundle + daftar isi (bukan concept)
  linear-output-layer.md    <- dokumen ini (concept, type: Learning Material)
  log.md                    <- opsional: riwayat perubahan (tanpa frontmatter)
```

Isi `index.md` yang disarankan (frontmatter bundle-root boleh memuat `okf_version`, `title`, `description`, `license` — §8.1):

```markdown
---
okf_version: "0.3"
title: Linear Output Layer (Transformer)
description: Materi pembelajaran tentang linear output layer pada arsitektur Transformer lengkap; gunakan untuk belajar LM head, softmax, weight tying, dan biaya komputasinya.
---

# Concepts

* [Linear Output Layer](linear-output-layer.md) - Materi pembelajaran komprehensif tentang linear output layer (LM head) pada Transformer.
```

Contoh `log.md` (heading tanggal ISO 8601, tanpa frontmatter — §9):

```markdown
# Directory Update Log

## 2026-12-20
* **Creation**: Menambahkan concept linear-output-layer.md sebagai materi pembelajaran.
```

Catatan konformasi: (1) `type` adalah satu-satunya kunci wajib pada concept; nilai `Learning Material` sah karena OKF tidak meregistrasi tipe secara terpusat. (2) Link antar-concept memakai Markdown standar dan resolusi relatif terhadap direktori berkas (§6). (3)trust tier dokumen ini **unverified** sampai ada peristiwa `verified` oleh aktor `human:<id>` dengan timestamp $\ge$ `generated.at` (§5.3) — jangan menambahkan klaim verifikasi yang tidak terjadi.