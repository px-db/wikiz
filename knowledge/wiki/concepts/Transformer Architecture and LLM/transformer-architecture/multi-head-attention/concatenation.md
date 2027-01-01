---
id: okf:concept:transformer-llm:transformer-architecture:multi-head-attention:concatenation
type: Learning Material
title: Concatenation
description: Materi akademik tentang penggabungan output attention head, dari intuisi, formulasi matematis, implementasi tensor, hingga asesmen.
tags: [artificial-intelligence, deep-learning, transformer, multi-head-attention, concatenation]
status: draft
generated: { by: anthropic-claude/sonnet-5.6, at: "2027-01-01" }
sources:
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Vaswani et al. (2017), Attention Is All You Need"
  - id: d2l
    resource: https://d2l.ai/chapter_attention-mechanisms-and-transformers/multihead-attention.html
    title: "Zhang et al., Dive into Deep Learning, Multi-Head Attention"
  - id: michel2019
    resource: https://arxiv.org/abs/1905.10650
    title: "Michel, Levy, Neubig (2019), Are Sixteen Heads Really Better than One?"
  - id: shazeer2019
    resource: https://arxiv.org/abs/1911.02150
    title: "Shazeer (2019), Fast Transformer Decoding: One Write-Head is All You Need"
  - id: ainslie2023
    resource: https://arxiv.org/abs/2305.13245
    title: "Ainslie et al. (2023), GQA"
  - id: torch-cat
    resource: https://pytorch.org/docs/stable/generated/torch.cat.html
    title: PyTorch documentation, torch.cat
  - id: okf-spec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: Open Knowledge Format Specification v0.3
---

Bagian dari bab [Multi-Head Attention](./multi-head-attention.md). Navigasi Obsidian: [[multi-head-attention]]

> [!note] Catatan kepatuhan format
> - Dokumen ini adalah satu *concept* OKF v0.3 dengan frontmatter `type`, di dalam bundle yang memiliki `index.md`.[^okf-spec]
> - OKF hanya mengakui link Markdown standar. `[[WikiLinks]]` di sini hanya alat bantu navigasi Obsidian.
> - LaTeX, callout, dan Mermaid didukung Obsidian, tetapi body OKF hanya menjamin CommonMark, tabel GFM, dan footnote. *Consumer* OKF lain mungkin menampilkannya sebagai teks atau code block biasa.
> - Link ke `multi-head-attention.md` menunjuk materi bab yang belum ditulis. OKF memperbolehkan link seperti ini.

# 1. Pengetahuan Prasyarat dan Fundamental

## 1.1 Vektor, matriks, dan tensor

- **Vektor** adalah deretan bilangan, misalnya $x \in \mathbb{R}^{4}$.
- **Matriks** adalah susunan dua dimensi, misalnya $X \in \mathbb{R}^{n \times d}$ berisi $n$ token dengan $d$ fitur.
- **Tensor** adalah array multidimensi. Dalam Transformer, bentuk umumnya `(batch, sequence, feature)`.
- **Axis** (atau *dimension*) adalah arah pada tensor. Memahami axis mana yang digabungkan adalah inti materi ini.

## 1.2 Concatenation secara umum

Concatenation (penggabungan berurutan) menyambung beberapa array sepanjang satu axis tanpa mengubah nilainya.

$$
[1, 2] \,\Vert\, [3, 4] = [1, 2, 3, 4]
$$

Semua axis selain axis penggabungan harus berukuran sama.[^torch-cat]

## 1.3 Matrix multiplication dan linear projection

Jika $A \in \mathbb{R}^{n \times p}$ dan $W \in \mathbb{R}^{p \times q}$, maka $AW \in \mathbb{R}^{n \times q}$. Setiap fitur output adalah kombinasi linear dari seluruh fitur input. Materi ini memakai konvensi **row vector**: setiap baris mewakili satu token.

## 1.4 Scaled Dot-Product Attention

Setiap token menghasilkan **query**, **key**, dan **value**. Attention menghitung bobot dari kecocokan query dan key, lalu memakai bobot itu untuk merata-ratakan value.[^vaswani2017]

$$
\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
$$

Dibaca: "softmax dari Q kali K transpose, dibagi akar d-k, lalu dikalikan V". Output-nya berukuran $n \times d_v$. Concatenation bekerja pada output ini.

# 2. Permasalahan dan Motivasi

## 2.1 Mengapa ada banyak head

Satu attention head menghasilkan satu pola bobot per token. Bahasa memiliki banyak jenis hubungan sekaligus, misalnya sintaksis, rujukan kata ganti, dan posisi. Satu rata-rata berbobot dapat mencampur semuanya. Multi-Head Attention menjalankan $h$ attention secara paralel pada proyeksi yang berbeda, sehingga model dapat memperhatikan informasi dari beberapa *representation subspace*.[^vaswani2017]

> [!warning] Interpretasi, bukan jaminan
> Pembagian peran seperti "head sintaksis" tidak dipaksakan oleh arsitektur. Sebagian head bisa redundan dan dapat dipangkas setelah training.[^michel2019]

## 2.2 Masalah yang diselesaikan Concatenation

Setelah $h$ head bekerja, ada $h$ matriks terpisah. Layer berikutnya dan *residual connection* membutuhkan **satu** matriks berukuran $n \times d_{model}$. Hasil-hasil itu harus disatukan.

| Metode penggabungan | Ukuran hasil | Identitas head | Keterbatasan |
|---|---|---|---|
| Sum | $n \times d_v$ | Hilang | Nilai antar head dapat saling meniadakan |
| Average | $n \times d_v$ | Hilang | Sama dengan sum, hanya diskalakan |
| Concatenation | $n \times h d_v$ | Terjaga | Dimensi tumbuh seiring $h$ |

Concatenation menunda keputusan cara mencampur informasi. Keputusan itu diserahkan kepada matriks $W^O$ yang **dipelajari** saat training.

## 2.3 Signifikansi praktis

Pola ini dipakai pada Transformer untuk machine translation, Large Language Model, Vision Transformer, dan model speech. Sebagai pembanding, Graph Attention Network juga umum menggabungkan head dengan concatenation di hidden layer.

# 3. Definisi dan Konsep Inti

> [!info] Definisi
> **Concatenation dalam Multi-Head Attention** adalah operasi yang menyusun output $H_1, \dots, H_h \in \mathbb{R}^{n \times d_v}$ secara berdampingan sepanjang **feature axis**, menghasilkan $C \in \mathbb{R}^{n \times h d_v}$.

| Istilah | Arti |
|---|---|
| Attention head | Satu jalur attention dengan proyeksi Q, K, V sendiri |
| Head dimension ($d_v$) | Banyak fitur output tiap head |
| Model dimension ($d_{model}$) | Lebar representasi token di Transformer |
| Output projection ($W^O$) | Linear layer setelah concatenation |
| Feature axis | Axis terakhir tensor |

## 3.1 Konsep yang sering tertukar

| Pasangan | Perbedaan |
|---|---|
| Concatenation vs addition | Concatenation memperpanjang vektor; addition menjumlah elemen pada posisi yang sama |
| Concatenation vs linear projection | Concatenation tidak memiliki parameter; projection memiliki parameter |
| Feature axis vs sequence axis | Yang digabung adalah fitur, bukan token. Panjang $n$ tetap |
| Concatenation vs split | Split memecah dimensi menjadi head; concatenation (sering disebut *merge heads*) menyatukannya kembali |
| Concatenation vs reshape | Reshape hanya cara implementasi, dan baru benar jika urutan axis sudah tepat |

# 4. Penjelasan Teknis Mendalam

## 4.1 Posisi dalam arsitektur

```mermaid
flowchart TD
    X["Input X : n x d_model"] --> H1["Head 1<br/>attention"]
    X --> H2["Head 2<br/>attention"]
    X --> Hh["Head h<br/>attention"]
    H1 -->|"n x d_v"| C["Concat pada feature axis"]
    H2 -->|"n x d_v"| C
    Hh -->|"n x d_v"| C
    C -->|"n x h·d_v"| O["Linear projection W_O"]
    O -->|"n x d_model"| Y["Output MHA"]
```

Diagram menunjukkan tiga tahap: setiap head bekerja independen, Concat menyatukan hasil, lalu $W^O$ mencampurnya. Diagram ini menggambarkan self-attention, yaitu Q, K, dan V berasal dari $X$ yang sama.

## 4.2 Mekanisme langkah demi langkah

1. Head ke-$i$ menghitung $H_i$ berukuran $n \times d_v$.
2. Untuk setiap token $t$, baris ke-$t$ dari semua head disambung: $C_{t,:} = [H_{1,t,:} \Vert \dots \Vert H_{h,t,:}]$.
3. Urutan head dibuat tetap. Kolom ke-$(i-1)d_v+1$ sampai $i d_v$ selalu milik head $i$.
4. $C$ dikalikan $W^O$.

Concatenation **tidak** membuat token saling bertukar informasi. Pertukaran antar token sudah terjadi di dalam attention. Pencampuran antar head baru terjadi pada $W^O$.

## 4.3 Implementasi tensor

Implementasi efisien tidak memanggil $h$ attention terpisah. Semua head disimpan dalam satu tensor, lalu concatenation dilakukan dengan transpose dan reshape.

```mermaid
flowchart LR
    A["B, h, n, d_v"] -->|"transpose axis 1 dan 2"| D["B, n, h, d_v"]
    D -->|"reshape"| E["B, n, h·d_v"]
    E -->|"linear W_O"| F["B, n, d_model"]
```

`B` adalah batch size. Transpose mendekatkan axis head dan axis fitur, sehingga reshape dapat meleburnya.

```python
# PyTorch; heads: (B, h, n, d_v)
B, h, n, d_v = heads.shape
concat = heads.transpose(1, 2).contiguous().view(B, n, h * d_v)
output = W_o(concat)          # nn.Linear(h * d_v, d_model)

# Bentuk eksplisit yang ekuivalen
concat2 = torch.cat([heads[:, i] for i in range(h)], dim=-1)
```

`contiguous()` diperlukan karena `transpose` mengubah cara membaca memori (*strides*) tanpa memindahkan data, sedangkan `view` mensyaratkan layout yang kompatibel.

> [!danger] Bug yang tidak memunculkan error
> `heads.reshape(B, n, h * d_v)` tanpa transpose menghasilkan shape yang benar tetapi isinya tercampur antar token. Contoh angkanya ada di bagian 7.3.

## 4.4 Aliran gradient

Concatenation tidak memiliki parameter. Pada backpropagation, gradient terhadap $C$ cukup **dipotong** (*split*) menjadi $h$ blok dan dikembalikan ke head masing-masing.

## 4.5 Asumsi, kelebihan, dan keterbatasan

**Asumsi:** semua head memiliki $n$, batch size, dan urutan token yang sama. Nilai $d_v$ boleh berbeda antar head secara matematis, tetapi implementasi tensor tunggal mengharuskannya sama.

**Kelebihan:**
- Tidak menghilangkan nilai apa pun dari output head.
- Tidak menambah parameter pada operasinya sendiri.
- Memungkinkan $W^O$ memberi bobot berbeda untuk tiap fitur tiap head.

**Keterbatasan:**
- Lebar hasil $h d_v$ menambah biaya $W^O$ jika $d_v$ tidak diperkecil saat $h$ bertambah.
- Tidak menyaring head yang redundan dengan sendirinya.
- Reshape dan transpose dapat menimbulkan biaya penyalinan memori.

Paper asli memilih $d_k = d_v = d_{model}/h$, sehingga biaya totalnya serupa dengan single-head attention berdimensi penuh.[^vaswani2017] Pilihan $h d_v = d_{model}$ ini adalah desain, bukan keharusan matematis.

## 4.6 Kaitan dengan varian modern

Multi-Query Attention membagi satu pasang key dan value ke semua query head.[^shazeer2019] Grouped-Query Attention membaginya per kelompok.[^ainslie2023] Keduanya menghemat memori key-value, tetapi jumlah output head tetap mengikuti jumlah query head, sehingga tahap concatenation tetap sama.

# 5. Formulasi Matematis

## 5.1 Multi-Head Attention

$$
\text{head}_i = H_i = \text{Attention}(QW_i^{Q},\, KW_i^{K},\, VW_i^{V})
$$

$$
\text{MultiHead}(Q,K,V) = \text{Concat}(H_1, \dots, H_h)\, W^{O}
$$

**Cara membaca:** "MultiHead dari Q, K, V sama dengan concatenation head satu sampai head h, dikalikan W-O."[^vaswani2017]

**Intuisi:** kumpulkan semua sudut pandang, lalu pelajari cara meringkasnya.

**Syarat berlaku:** setiap $H_i$ memiliki jumlah baris sama, dan jumlah kolom $C$ sama dengan jumlah baris $W^O$.

| Simbol | Makna | Ukuran |
|---|---|---|
| $Q, K, V$ | Input query, key, value | $n \times d_{model}$ pada self-attention |
| $W_i^Q, W_i^K$ | Proyeksi query dan key head $i$ | $d_{model} \times d_k$ |
| $W_i^V$ | Proyeksi value head $i$ | $d_{model} \times d_v$ |
| $H_i$ | Output head $i$ | $n \times d_v$ |
| $C$ | Hasil concatenation | $n \times h d_v$ |
| $W^O$ | Output projection | $h d_v \times d_{model}$ |
| $h$ | Jumlah head | skalar |
| $n$ | Panjang sequence | skalar |

Pada cross-attention, jumlah baris $K$ dan $V$ boleh berbeda dari $Q$. Jumlah baris $H_i$ mengikuti $Q$.

## 5.2 Definisi per elemen

$$
C_{t,\,(i-1)d_v + j} = (H_i)_{t,j}
$$

**Cara membaca:** "elemen C pada baris t, kolom i-minus-satu kali d-v plus j, sama dengan elemen H-i pada baris t kolom j."

Di sini $t \in \{1..n\}$ adalah indeks token, $i \in \{1..h\}$ indeks head, dan $j \in \{1..d_v\}$ indeks fitur. Rumus ini berlaku jika semua head memiliki $d_v$ yang sama. Maknanya: concatenation hanya memindahkan alamat, bukan mengubah nilai.

## 5.3 Bentuk blok

$$
C = \begin{bmatrix} H_1 & H_2 & \cdots & H_h \end{bmatrix}, \qquad
W^O = \begin{bmatrix} W^O_1 \\ W^O_2 \\ \vdots \\ W^O_h \end{bmatrix}
$$

$$
C\,W^O = \sum_{i=1}^{h} H_i\, W^O_i, \qquad W^O_i \in \mathbb{R}^{d_v \times d_{model}}
$$

**Cara membaca:** "C kali W-O sama dengan jumlah untuk i dari satu sampai h dari H-i kali W-O-i."

**Intuisi dan peran:** *concatenate lalu project* ekuivalen dengan *project tiap head dengan matriksnya sendiri lalu jumlahkan*. Karena setiap head punya $W^O_i$ berbeda, ini **bukan** sum biasa. Identitas ini mengikuti aturan perkalian matriks blok. Bias, jika dipakai, ditambahkan satu kali setelah penjumlahan.

## 5.4 Concatenation sebagai operasi linear

$$
C = \sum_{i=1}^{h} H_i E_i, \qquad E_i = [\,0 \cdots I_{d_v} \cdots 0\,] \in \mathbb{R}^{d_v \times h d_v}
$$

$I_{d_v}$ adalah identity matrix pada blok ke-$i$, dan $0$ adalah blok nol. Dibaca: "C adalah jumlah H-i kali E-i". $E_i$ menempatkan head $i$ pada slot kolomnya sendiri.

## 5.5 Pelestarian norm

$$
\lVert C \rVert_F^2 = \sum_{i=1}^{h} \lVert H_i \rVert_F^2
$$

$\lVert \cdot \rVert_F$ adalah Frobenius norm, yaitu akar jumlah kuadrat semua elemen. Dibaca: "norm kuadrat C sama dengan jumlah norm kuadrat semua H-i". Persamaan berlaku karena setiap elemen muncul tepat satu kali di $C$.

## 5.6 Gradient

Misalkan $L$ adalah loss, $O = CW^O$, dan $G = \partial L / \partial O \in \mathbb{R}^{n \times d_{model}}$.

$$
\frac{\partial L}{\partial C} = G\,(W^O)^{\top}, \qquad
\frac{\partial L}{\partial H_i} = G\,(W^O_i)^{\top}
$$

**Cara membaca:** "turunan L terhadap H-i sama dengan G kali W-O-i transpose". Setiap head menerima sinyal belajar melalui blok bobotnya sendiri. Berlaku untuk projection linear seperti di atas.

## 5.7 Parameter dan komputasi

$$
P_O = h d_v \cdot d_{model} + b \cdot d_{model}, \qquad M_O = n \cdot h d_v \cdot d_{model}
$$

| Simbol | Makna |
|---|---|
| $P_O$ | Jumlah parameter output projection |
| $b$ | 1 jika memakai bias, 0 jika tidak |
| $M_O$ | Jumlah multiply-accumulate (MAC) per sequence |

Dibaca: "P-O sama dengan h d-v kali d-model, ditambah b kali d-model". Rumus berlaku untuk projection dense. Parameter concatenation sendiri selalu nol.

# 6. Visualisasi Tambahan

## 6.1 Susunan blok

```mermaid
flowchart TB
    subgraph S["Satu token t"]
        A["Head 1<br/>1, 2"]
        B["Head 2<br/>3, -1"]
    end
    A --> C["Concat<br/>slot 1-2 : 1, 2<br/>slot 3-4 : 3, -1"]
    B --> C
    C --> D["W_O mencampur keempat slot"]
```

Nilai tiap head masuk ke slot tetap. Pencampuran baru terjadi di $W^O$.

## 6.2 Urutan operasi

```mermaid
sequenceDiagram
    participant A as Attention Heads
    participant M as Merge Heads
    participant P as Projection W_O
    participant R as Add and Norm
    A->>M: tensor B, h, n, d_v
    M->>M: transpose lalu reshape
    M->>P: tensor B, n, h·d_v
    P->>R: tensor B, n, d_model
```

Diagram ini mengikuti urutan pada Transformer asli, yaitu residual connection dan layer normalization setelah sub-layer.[^vaswani2017] Banyak model modern menempatkan normalization sebelum attention (*pre-norm*).

# 7. Contoh Numerik dan Ilustrasi

Gunakan $n=2$ token, $h=2$, $d_v=2$, dan $d_{model}=4$. Angka ini ilustratif, bukan hasil training.

## 7.1 Concatenation

$$
H_1 = \begin{bmatrix} 1 & 2 \\ 0 & 1 \end{bmatrix}, \quad
H_2 = \begin{bmatrix} 3 & -1 \\ 2 & 4 \end{bmatrix}
\;\Rightarrow\;
C = \begin{bmatrix} 1 & 2 & 3 & -1 \\ 0 & 1 & 2 & 4 \end{bmatrix}
$$

Cek norm: $\lVert H_1\rVert_F^2 = 1+4+0+1 = 6$, $\lVert H_2\rVert_F^2 = 9+1+4+16 = 30$, dan $\lVert C\rVert_F^2 = 36$.

## 7.2 Output projection

$$
W^O = \begin{bmatrix} 1 & 0 & 0.5 & 0 \\ 0 & 1 & 0 & 0 \\ 0.5 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}
$$

Untuk token 1, $c = [1, 2, 3, -1]$. Kalikan dengan tiap kolom $W^O$:

| Fitur output | Perhitungan | Hasil |
|---|---|---|
| 1 | $1(1) + 2(0) + 3(0.5) + (-1)(0)$ | 2.5 |
| 2 | $1(0) + 2(1) + 3(0) + (-1)(0)$ | 2 |
| 3 | $1(0.5) + 2(0) + 3(1) + (-1)(0)$ | 3.5 |
| 4 | $1(0) + 2(0) + 3(0) + (-1)(1)$ | -1 |

Dengan cara yang sama untuk token 2:

$$
O = \begin{bmatrix} 2.5 & 2 & 3.5 & -1 \\ 1 & 1 & 2 & 4 \end{bmatrix}
$$

**Interpretasi:** fitur output 1 dan 3 memadukan informasi dari kedua head. Fitur 2 hanya dari head 1, dan fitur 4 hanya dari head 2.

**Verifikasi dengan bentuk blok.** $W^O_1$ adalah dua baris pertama $W^O$, dan $W^O_2$ dua baris terakhir.

$$
H_1W^O_1 = \begin{bmatrix} 1 & 2 & 0.5 & 0 \\ 0 & 1 & 0 & 0 \end{bmatrix}, \quad
H_2W^O_2 = \begin{bmatrix} 1.5 & 0 & 3 & -1 \\ 1 & 0 & 2 & 4 \end{bmatrix}
$$

Jumlah keduanya sama persis dengan $O$.

## 7.3 Reshape yang salah

Tensor berbentuk `(h, n, d_v)` tersimpan berurutan sebagai `1, 2, 0, 1, 3, -1, 2, 4`.

| Cara | Baris 1 | Baris 2 |
|---|---|---|
| Reshape langsung (salah) | 1, 2, 0, 1 | 3, -1, 2, 4 |
| Transpose lalu reshape (benar) | 1, 2, 3, -1 | 0, 1, 2, 4 |

Pada cara salah, baris 1 berisi dua token milik head 1.

Kode berikut mereproduksi bagian 7.1 sampai 7.3:

```python
import numpy as np

heads = np.array([[[1, 2], [0, 1]],
                  [[3, -1], [2, 4]]])            # (h, n, d_v)
W = np.array([[1, 0, .5, 0], [0, 1, 0, 0],
              [.5, 0, 1, 0], [0, 0, 0, 1]])

C = heads.transpose(1, 0, 2).reshape(2, 4)
print(C)
print(C @ W)
print(heads.reshape(2, 4))                       # salah
```

## 7.4 Mengapa sum dapat menghilangkan informasi

| Kasus | Head A | Head B | Sum | Concat |
|---|---|---|---|---|
| 1 | 1, 0 | 0, 1 | 1, 1 | 1, 0, 0, 1 |
| 2 | 0, 1 | 1, 0 | 1, 1 | 0, 1, 1, 0 |

Sum tidak dapat membedakan kedua kasus, sedangkan concatenation dapat. Setelah $W^O$, informasi masih dapat hilang jika matriksnya tidak injektif. Bedanya, apa yang dipertahankan ditentukan oleh training.

## 7.5 Skala Transformer asli

Parameter: $d_{model}=512$, $h=8$, $d_v=64$, tanpa bias.[^vaswani2017] Nilai $B=32$ dan $n=100$ adalah ilustrasi.

1. Lebar concatenation: $8 \times 64 = 512$.
2. Shape: `(32, 8, 100, 64)` menjadi `(32, 100, 512)`.
3. Jumlah elemen: $32 \times 100 \times 512 = 1{,}638{,}400$.
4. Memori float32: $1{,}638{,}400 \times 4 = 6{,}553{,}600$ byte, atau 6.25 MiB.
5. $P_O = 512 \times 512 = 262{,}144$ parameter.
6. $M_O = 100 \times 512 \times 512 = 26{,}214{,}400$ MAC per sequence.

## 7.6 Analogi

Beberapa penilai menulis catatan pada kolom formulir masing-masing. Concatenation menyatukan kolom-kolom itu dalam satu lembar tanpa menghapus apa pun. $W^O$ adalah pengambil keputusan yang membaca seluruh lembar. Analogi ini terbatas: head tidak memiliki peran yang ditetapkan sebelumnya.

# 8. Ringkasan dan Poin Kunci

- Concatenation menyatukan output $h$ head pada **feature axis**. Panjang sequence tidak berubah.
- Operasinya linear, tanpa parameter, dan tidak mengubah nilai.
- Pencampuran antar head dilakukan oleh $W^O$.
- $CW^O = \sum_i H_i W^O_i$.
- Implementasi: transpose dahulu, baru reshape.
- $h d_v = d_{model}$ adalah pilihan desain yang umum, bukan syarat wajib.

Alurnya: banyak head memberi beberapa representasi, concatenation menjaganya tetap terpisah, dan output projection mengubahnya menjadi satu representasi berukuran $d_{model}$.

# 9. Quick Reference Card

> [!tip] Definisi
> Menyusun $H_1..H_h$ berdampingan pada feature axis.

| Item | Rumus atau nilai |
|---|---|
| Head output | $H_i \in \mathbb{R}^{n \times d_v}$ |
| Concatenation | $C \in \mathbb{R}^{n \times h d_v}$ |
| Per elemen | $C_{t,(i-1)d_v+j} = (H_i)_{t,j}$ |
| Output | $O = CW^O \in \mathbb{R}^{n \times d_{model}}$ |
| Bentuk blok | $CW^O = \sum_i H_i W^O_i$ |
| Norm | $\lVert C\rVert_F^2 = \sum_i \lVert H_i\rVert_F^2$ |
| Gradient | $\partial L/\partial H_i = G(W^O_i)^{\top}$ |
| Parameter Concat | 0 |
| Parameter $W^O$ | $h d_v d_{model} + b\,d_{model}$ |

| Parameter | Fungsi |
|---|---|
| $h$ | Jumlah head |
| $d_v$ | Lebar output tiap head |
| $d_{model}$ | Lebar representasi model |
| $n$ | Panjang sequence |
| $B$ | Batch size |
| $G$ | Gradient loss terhadap output $O$ |

**Algoritma:**
1. Ambil tensor `(B, h, n, d_v)`.
2. Transpose menjadi `(B, n, h, d_v)`.
3. Reshape menjadi `(B, n, h*d_v)`.
4. Kalikan dengan $W^O$.

**Prinsip:** concatenate untuk *mengumpulkan*, project untuk *mencampur*.

# 10. Asesmen Pengetahuan

**Soal 1 (konseptual).** Mengapa Transformer menggabungkan head dengan concatenation lalu projection, bukan menjumlahkan output head secara langsung?

**Soal 2 (numerik).** Diketahui $B=16$, $n=50$, $d_{model}=768$, $h=12$, $d_v = d_{model}/h$, dan $W^O$ memakai bias. Tentukan shape sebelum concatenation, shape sesudahnya, dan jumlah parameter $W^O$.

**Soal 3 (numerik).** Untuk satu token, $H_1=[2,1]$, $H_2=[-1,3]$, dan

$$
W^O = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \\ 0 & 2 \end{bmatrix}
$$

Hitung $C$ dan $O$.

**Soal 4 (analitis).** Sebuah kode menjalankan `heads.reshape(B, n, h*d_v)` pada tensor `(B, h, n, d_v)`. Tidak ada error. Apa yang salah, dan bagaimana mengujinya?

**Soal 5 (analitis).** Urutan head pada concatenation ditukar pada model yang sudah dilatih. Apakah output berubah? Bagaimana agar output tetap identik?

# 11. Jawaban dan Pembahasan

## Jawaban 1
Sum memaksa semua head berbagi koordinat yang sama sebelum model sempat membedakannya, sehingga kombinasi berbeda dapat menghasilkan jumlah yang sama (bagian 7.4). Concatenation memberi tiap head slot sendiri, lalu $W^O$ mempelajari cara mencampurnya. Secara aljabar hasilnya adalah $\sum_i H_iW^O_i$, yaitu penjumlahan **setelah** transformasi khusus per head.

## Jawaban 2
- $d_v = 768/12 = 64$.
- Sebelum: `(16, 12, 50, 64)`.
- Sesudah: `(16, 50, 768)`.
- Parameter: $768 \times 768 + 768 = 589{,}824 + 768 = 590{,}592$.

## Jawaban 3
$C = [2, 1, -1, 3]$.

- $O_1 = 2(1) + 1(0) + (-1)(1) + 3(0) = 1$
- $O_2 = 2(0) + 1(1) + (-1)(1) + 3(2) = 6$

Jadi $O = [1, 6]$.

## Jawaban 4
Reshape membaca elemen menurut urutan logis `(B, h, n, d_v)`, sehingga fitur dari token berbeda masuk ke satu baris. Shape tetap sah karena jumlah elemen sama. Perbaikannya adalah `heads.transpose(1, 2).reshape(B, n, h*d_v)`. Uji dengan membandingkan terhadap `torch.cat([heads[:, i] for i in range(h)], dim=-1)` memakai data acak, dengan $h>1$ dan $n>1$.

## Jawaban 5
Output pada umumnya berubah jika $W^O$ dibiarkan, karena head masuk ke blok bobot yang salah. Jika blok baris $W^O_i$ dipermutasi dengan urutan yang sama, output identik sebab penjumlahan bersifat komutatif:

$$
\sum_{i=1}^{h} H_{\pi(i)} W^O_{\pi(i)} = \sum_{i=1}^{h} H_i W^O_i
$$

$\pi$ adalah permutasi indeks head. Jadi urutan head bersifat arbitrer, tetapi harus konsisten dengan bobotnya.

# Referensi

Dokumen spesifikasi OKF diperiksa saat penyusunan. Referensi lain dicantumkan dari pengetahuan penyusun dan belum dibuka ulang, sehingga dokumen ini berstatus `draft` dan belum memiliki `verified`.

[^vaswani2017]: Vaswani, A. et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
[^d2l]: Zhang, A. et al. [Dive into Deep Learning: Multi-Head Attention](https://d2l.ai/chapter_attention-mechanisms-and-transformers/multihead-attention.html).
[^michel2019]: Michel, P., Levy, O., Neubig, G. (2019). [Are Sixteen Heads Really Better than One?](https://arxiv.org/abs/1905.10650)
[^shazeer2019]: Shazeer, N. (2019). [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150).
[^ainslie2023]: Ainslie, J. et al. (2023). [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245).
[^torch-cat]: PyTorch. [torch.cat](https://pytorch.org/docs/stable/generated/torch.cat.html).
[^okf-spec]: [Open Knowledge Format Specification v0.3](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md).

Bacaan lanjutan: penjelasan dan implementasi alternatif tersedia pada Dive into Deep Learning.[^d2l]