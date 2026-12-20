---
id: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:implementasi-attention-menggunakan-numpy
title: "Implementasi Attention Menggunakan NumPy"
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - attention-mechanism
  - numpy
  - python
  - implementation
created_at: "2026-12-13T00:00:00Z"
updated_at: "2026-12-20T20:35:09Z"
sources:
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
  - path: raw/papers/arXiv-1706.03762v7/model_architecture.tex
    title: Transformer Model Architecture (Scaled Dot-Product & Multi-Head Attention)
    credibility: high
relations:
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:scaled-dot-product-attention
    type: implements
    note: Mengimplementasikan persamaan Scaled Dot-Product Attention secara langsung menggunakan operasi array NumPy
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:query-key-dan-value
    type: depends_on
    note: Menggunakan proyeksi matriks Q, K, dan V sebagai masukan fungsi attention
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:masking-mechanism
    type: depends_on
    note: Mengimplementasikan causal mask segitiga atas menggunakan np.triu dan -np.inf
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:softmax-function
    type: depends_on
    note: Mengimplementasikan safe softmax numerik dengan keepdims=True pada sumbu terakhir
generated:
  by: gemini:hydrogen
  at: "2026-12-20T00:00:00+07:00"
---

# Implementasi Attention Menggunakan NumPy

> [!ABSTRACT] Ringkasan Singkat
> **Implementasi Attention Menggunakan NumPy** menerjemahkan formulasi matematis [[scaled-dot-product-attention|Scaled Dot-Product Attention]] dan *Multi-Head Attention* ke dalam kode Python murni berbasis operasi matriks vektorisasi (**NumPy**) tanpa bergantung pada kerangka *deep learning* seperti PyTorch atau TensorFlow. Pendekatan *from scratch* ini membongkar detail rekayasa numerik yang sering tersembunyi di balik API tingkat tinggi—seperti *axis broadcasting*, `keepdims=True`, stabilitas *Safe Softmax*, manipulasi dimensi *multi-head* (`reshape` & `transpose`), serta penerapan *causal mask* dengan `-np.inf`.

---

## 1. Prasyarat Pengetahuan dan Dasar-Dasar

Untuk memahami dan mengimplementasikan **Attention Menggunakan NumPy**, pembaca perlu menguasai konsep dasar berikut:

1. **Dasar Array NumPy (*Shape*, *Axis*, dan *Broadcasting*)**
   - Pemahaman dimensi tensor: 2D `(n, d)` untuk satu sampel, 3D `(B, n, d)` untuk *batch*, dan 4D `(B, h, n, d_k)` untuk *Multi-Head Attention*.
   - **Broadcasting:** Kemampuan NumPy menyesuaikan dimensi ukuran `1` secara otomatis saat melakukan operasi aritmetika (misalnya menambahkan masker `(1, 1, n, n)` ke skor `(B, h, n, n)`).

2. **Operasi Aljabar Linear di NumPy**
   - `np.matmul(A, B)` atau operator `@`: Mendukung perkalian *batched* pada dua sumbu terakhir (`(..., a, b) @ (..., b, c) -> (..., a, c)`).
   - `np.swapaxes(K, -2, -1)` (atau `K.transpose(0, 1, 3, 2)`): Menukar dua sumbu terakhir agar `K` berdimensi `(..., n_k, d_k)` menjadi `(..., d_k, n_k)`. Jangan gunakan `K.T` pada tensor $\ge 3$ dimensi karena `K.T` membalik **semua** urutan sumbu!

3. **Teori [[scaled-dot-product-attention|Scaled Dot-Product Attention]] & [[masking-mechanism|Masking]]**
   - Pemahaman terhadap urutan operasi: $Q K^\top \to \text{scale} \to \text{mask} \to \text{softmax} \to \cdot V$.

---

## 2. Pernyataan Masalah dan Motivasi

### Masalah Utama yang Diselesaikan
Pada pustaka modern seperti PyTorch (`nn.MultiheadAttention` atau `F.scaled_dot_product_attention`), seluruh mekanisme *attention* dibungkus dalam satu pemanggilan fungsi terkompilasi. Akibatnya, pelajar dan insinyur sering kali hanya menghafal API tanpa memahami secara presisi:
- Mengapa `Q @ K.T` gagal pada input 3D (*batched*)?
- Mengapa tanpa `keepdims=True`, fungsi *softmax* menghasilkan pembagian yang salah secara diam-diam (*silent broadcasting bug*)?
- Bagaimana dimensi $(B, n, d_{\text{model}})$ dipecah menjadi $(B, h, n, d_k)$ lalu digabungkan kembali?

### Mengapa Implementasi NumPy *From Scratch* Penting
- **Transparansi Penuh:** Setiap baris kode berkorespondensi 1-ke-1 dengan persamaan matematika.
- **Debugging & Verifikasi (*Golden Reference*):** Implementasi NumPy sering digunakan sebagai pembanding (*unit test reference*) untuk memverifikasi kebenaran *kernel* kustom CUDA, Triton, atau PyTorch.
- **Portabilitas:** Hanya membutuhkan satu pustaka ringan (`numpy`) tanpa dependensi GPU.

---

## 3. Definisi dan Konsep Inti

Implementasi *Attention* di NumPy terdiri atas empat blok fungsi modular:
1. **`safe_softmax(x, axis=-1)`:** Menghitung eksponensial ternormalisasi sepanjang sumbu terakhir dengan pengurangan nilai maksimum baris (`np.max(x, axis=axis, keepdims=True)`) untuk mencegah *overflow*.
2. **`create_causal_mask(seq_len)`:** Membangun matriks segitiga atas berisi `-np.inf` (di atas diagonal utama) dan `0.0` (pada dan di bawah diagonal utama) menggunakan `np.triu`.
3. **`scaled_dot_product_attention(Q, K, V, mask=None)`:** Mengeksekusi persamaan inti Transformer untuk input 2D, 3D, maupun 4D secara seragam.
4. **`multi_head_attention(X, W_q, W_k, W_v, W_o, num_heads, mask=None)`:** Memproyeksikan $X$, memecah dimensi fitur menjadi `num_heads`, menjalankan *attention* paralel, lalu menggabungkan (*concatenate*) kembali.

### Klarifikasi Miskonsepsi Umum dalam Pengkodean NumPy
- **Miskonsepsi 1:** *"Menggunakan `K.T` sama dengan transpose dua dimensi terakhir."*  
  **Fakta:** Salah untuk tensor berdimensi $\ge 3$! Pada `K` ber-shape `(B, n, d_k)`, `K.T` menghasilkan `(d_k, n, B)` yang merusak perkalian matriks. Gunakan **`np.swapaxes(K, -2, -1)`** yang selalu menghasilkan `(B, d_k, n)`.
- **Miskonsepsi 2:** *"Lupa `keepdims=True` saat `np.max` atau `np.sum` pada `softmax` tidak masalah."*  
  **Fakta:** Berbahaya! Tanpa `keepdims=True`, `np.sum(exp_x, axis=-1)` pada matriks `(n, n)` menghasilkan vektor 1D ber-shape `(n,)`. Saat dibagi (`exp_x / sum_x`), NumPy melakukan *broadcasting* sepanjang **baris**, bukan **kolom**, sehingga hasilnya salah total tanpa memunculkan pesan error!

---

## 4. Penjelasan Teknis Mendalam

### 4.1 Implementasi Lengkap dan Modular (Python + NumPy)

```python
import numpy as np


def safe_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Menghitung softmax secara stabil secara numerik sepanjang sumbu tertentu."""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    sum_exp = np.sum(exp_x, axis=axis, keepdims=True)
    return exp_x / sum_exp


def create_causal_mask(seq_len: int) -> np.ndarray:
    """Membuat matriks causal mask (seq_len, seq_len): 0.0 untuk valid, -inf untuk masa depan."""
    mask = np.triu(np.full((seq_len, seq_len), -np.inf), k=1)
    return mask


def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Menghitung Scaled Dot-Product Attention untuk tensor 2D, 3D, atau 4D.
    Shape Q: (..., n_q, d_k), K: (..., n_k, d_k), V: (..., n_k, d_v)
    Mengembalikan: (output Z, attention_weights A)
    """
    d_k = Q.shape[-1]
    # 1. Hitung skor mentah Q @ K^T -> shape: (..., n_q, n_k)
    K_T = np.swapaxes(K, -2, -1)
    scores = np.matmul(Q, K_T) / np.sqrt(d_k)

    # 2. Terapkan mask aditif jika ada
    if mask is not None:
        scores = scores + mask

    # 3. Normalisasi per baris menjadi Attention Matrix A
    attention_weights = safe_softmax(scores, axis=-1)

    # 4. Agregasi Value: Z = A @ V -> shape: (..., n_q, d_v)
    output = np.matmul(attention_weights, V)
    return output, attention_weights


def multi_head_attention(
    X: np.ndarray,
    W_q: np.ndarray,
    W_k: np.ndarray,
    W_v: np.ndarray,
    W_o: np.ndarray,
    num_heads: int,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Multi-Head Self-Attention untuk input X ber-shape (batch_size, seq_len, d_model).
    """
    batch_size, seq_len, d_model = X.shape
    assert d_model % num_heads == 0, "d_model harus habis dibagi num_heads"
    d_k = d_model // num_heads

    # 1. Proyeksi linear: (B, n, d_model)
    Q = X @ W_q
    K = X @ W_k
    V = X @ W_v

    # 2. Pecah d_model menjadi (num_heads, d_k) dan tukar sumbu ke (B, num_heads, n, d_k)
    Q = Q.reshape(batch_size, seq_len, num_heads, d_k).transpose(0, 2, 1, 3)
    K = K.reshape(batch_size, seq_len, num_heads, d_k).transpose(0, 2, 1, 3)
    V = V.reshape(batch_size, seq_len, num_heads, d_k).transpose(0, 2, 1, 3)

    # 3. Jalankan Scaled Dot-Product Attention paralel untuk semua head
    attn_out, attn_weights = scaled_dot_product_attention(Q, K, V, mask=mask)

    # 4. Gabungkan kembali (concatenate): (B, h, n, d_k) -> (B, n, d_model)
    concat_out = attn_out.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, d_model)

    # 5. Proyeksi output akhir
    output = concat_out @ W_o
    return output, attn_weights
```

### 4.2 Mengapa Urutan `reshape` $\to$ `transpose` Tidak Boleh Terbalik?
Dalam `multi_head_attention`, kita mengubah `(B, n, d_model)` menjadi `(B, n, h, d_k)` terlebih dahulu, **baru** melakukan `.transpose(0, 2, 1, 3)` menjadi `(B, h, n, d_k)`. Jika langsung melakukan `.reshape(B, h, n, d_k)`, memori elemen token yang berbeda akan tercampur lintas *head* karena penyusunan baris memori (*row-major C-order*) NumPy mengisi dimensi terakhir terlebih dahulu!

### 4.3 Keterbatasan Implementasi NumPy
- **Tidak Ada *Autograd* (Turunan Otomatis):** NumPy hanya menjalankan *forward pass*; untuk melatih parameter $W^Q, W^K, W^V$, pengembang harus menulis *backward pass* secara manual atau beralih ke PyTorch/JAX.
- **Eksekusi CPU Tunggal:** NumPy berjalan di CPU dan mematerialisasi seluruh matriks $n \times n$ di RAM, sehingga tidak cocok untuk melatih LLM skala besar.

---

## 5. Pemetaan Operasi Matematis ke Fungsi NumPy

Setiap suku dalam persamaan $\text{Attention}(Q, K, V, M) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$ dipetakan langsung ke operasi NumPy:

| Operasi Matematika | Ekspresi NumPy | Perubahan *Shape* (untuk 4D) |
| :--- | :--- | :--- |
| $K^\top$ (dua sumbu akhir) | `np.swapaxes(K, -2, -1)` | `(B, h, n_k, d_k) -> (B, h, d_k, n_k)` |
| $Q K^\top$ | `np.matmul(Q, K_T)` atau `Q @ K_T` | `(B, h, n_q, d_k) @ (B, h, d_k, n_k) -> (B, h, n_q, n_k)` |
| $\frac{1}{\sqrt{d_k}}$ | `/ np.sqrt(Q.shape[-1])` | Tetap `(B, h, n_q, n_k)` |
| $+ M$ | `scores + mask` | *Broadcast* `(1, 1, n_q, n_k)` ke `(B, h, n_q, n_k)` |
| $\text{softmax}_{\text{row}}(\cdot)$ | `safe_softmax(scores, axis=-1)` | Tetap `(B, h, n_q, n_k)` |
| $A V$ | `np.matmul(A, V)` atau `A @ V` | `(B, h, n_q, n_k) @ (B, h, n_k, d_v) -> (B, h, n_q, d_v)` |

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Transformasi *Shape* Tensor pada *Multi-Head Attention* NumPy

```mermaid
flowchart TD
    X["Input X: (B, n, d_model)"] --> Proj["Proyeksi W_q, W_k, W_v: (B, n, d_model)"]
    Proj --> Resh["reshape(B, n, h, d_k)"]
    Resh --> Trans1["transpose(0, 2, 1, 3) -> (B, h, n, d_k)"]
    Trans1 --> SDPA["scaled_dot_product_attention -> (B, h, n, d_k)"]
    SDPA --> Trans2["transpose(0, 2, 1, 3) -> (B, n, h, d_k)"]
    Trans2 --> Concat["reshape(B, n, d_model)"]
    Concat --> OutProj["Proyeksi W_o -> Output (B, n, d_model)"]
```

**Penjelasan Diagram 6.1:**
Diagram ini melacak perubahan *shape* tensor di sepanjang fungsi `multi_head_attention`. Pola simetris `reshape -> transpose` di awal dan `transpose -> reshape` di akhir memastikan pemisahan fitur ke $h$ *head* dilakukan tanpa merusak urutan token.

---

## 7. Contoh Numerik dan Verifikasi Eksekusi Kode

Misalkan kita menguji fungsi `scaled_dot_product_attention` di atas dengan input 2D berukuran $n = 3$, $d_{\text{model}} = 3$, dan $d_k = d_v = 2$:

```python
X = np.array([[1.0, 0.0, 1.0],
              [0.0, 1.0, 1.0],
              [1.0, 1.0, 0.0]])

W_q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
W_k = np.array([[1.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
W_v = np.array([[1.0, 0.0], [0.0, 2.0], [2.0, 1.0]])

Q, K, V = X @ W_q, X @ W_k, X @ W_v
Z_unmasked, A_unmasked = scaled_dot_product_attention(Q, K, V)
Z_causal, A_causal = scaled_dot_product_attention(Q, K, V, mask=create_causal_mask(3))
```

### Hasil Antara (*Intermediate Results*)
1. **Proyeksi $Q, K, V$:**
   $$Q = \begin{bmatrix} 2 & 0 \\ 1 & 1 \\ 1 & 1 \end{bmatrix}, \quad K = \begin{bmatrix} 1 & 1 \\ 0 & 1 \\ 1 & 2 \end{bmatrix}, \quad V = \begin{bmatrix} 3 & 1 \\ 2 & 3 \\ 1 & 2 \end{bmatrix}$$
2. **Skor Terskala ($\frac{Q K^\top}{\sqrt{2}}$):**
   $$S \approx \begin{bmatrix} 1{,}4142 & 0{,}0000 & 1{,}4142 \\ 1{,}4142 & 0{,}7071 & 2{,}1213 \\ 1{,}4142 & 0{,}7071 & 2{,}1213 \end{bmatrix}$$
3. **Keluaran Tanpa *Mask* (`Z_unmasked`, `A_unmasked`):**
   $$A_{\text{unmasked}} \approx \begin{bmatrix} 0{,}4458 & 0{,}1084 & 0{,}4458 \\ 0{,}2840 & 0{,}1400 & 0{,}5760 \\ 0{,}2840 & 0{,}1400 & 0{,}5760 \end{bmatrix}, \quad Z_{\text{unmasked}} \approx \begin{bmatrix} 2{,}0000 & 1{,}6626 \\ 1{,}7080 & 1{,}8560 \\ 1{,}7080 & 1{,}8560 \end{bmatrix}$$
4. **Keluaran Dengan *Causal Mask* (`Z_causal`, `A_causal`):**
   $$A_{\text{causal}} \approx \begin{bmatrix} 1{,}0000 & 0{,}0000 & 0{,}0000 \\ 0{,}6698 & 0{,}3302 & 0{,}0000 \\ 0{,}2840 & 0{,}1400 & 0{,}5760 \end{bmatrix}, \quad Z_{\text{causal}} \approx \begin{bmatrix} 3{,}0000 & 1{,}0000 \\ 2{,}6698 & 1{,}6605 \\ 1{,}7080 & 1{,}8560 \end{bmatrix}$$

---

## 8. Ringkasan dan Poin-Poin Penting

1. **Vektorisasi Matriks:** Seluruh mekanisme *Scaled Dot-Product Attention* dan *Multi-Head Attention* dapat diimplementasikan dalam kurang dari 50 baris kode NumPy yang bersih dan tervektorisasi.
2. **Kehati-hatian Sumbu (*Axis Discipline*):** Selalu gunakan `np.swapaxes(K, -2, -1)` (bukan `K.T`) dan `keepdims=True` pada `np.max`/`np.sum` di dalam `safe_softmax`.
3. **Pemecahan *Multi-Head*:** Wajib menggunakan urutan `reshape(B, n, h, d_k)` lalu `transpose(0, 2, 1, 3)` agar elemen antar-token tidak tertukar.
4. **Masking Aditif:** `np.triu(np.full((n, n), -np.inf), k=1)` secara otomatis ter-*broadcast* ke tensor 4D `(B, h, n, n)`.

---

## 9. Kartu Referensi Cepat (*Cheatsheet*)

- **Transpose 2 sumbu akhir:** `np.swapaxes(K, -2, -1)`
- **Safe Softmax:** `e = np.exp(x - np.max(x, axis=-1, keepdims=True)); e / np.sum(e, axis=-1, keepdims=True)`
- **Causal Mask:** `np.triu(np.full((n, n), -np.inf), k=1)`
- **Split Heads:** `X.reshape(B, n, h, d_k).transpose(0, 2, 1, 3)`
- **Merge Heads:** `out.transpose(0, 2, 1, 3).reshape(B, n, h * d_k)`

---

## 10. Evaluasi Pemahaman (*Knowledge Assessment*)

1. **(Debugging)** Seorang mahasiswa menulis `scores = Q @ K.T / np.sqrt(d_k)` untuk tensor `Q` dan `K` ber-shape `(4, 8, 64)` (*batch_size=4, seq_len=8, d_k=64*). Error apa yang terjadi, dan bagaimana memperbaikinya?
2. **(Debugging - Silent Bug)** Apa yang terjadi jika kita menghapus argumen `keepdims=True` pada `sum_exp = np.sum(exp_x, axis=-1)` di dalam `safe_softmax` ketika memproses matriks skor 2D berukuran `(3, 3)`?
3. **(Analitis - Memory Layout)** Mengapa `X_proj.reshape(B, h, n, d_k)` secara langsung (tanpa langkah perantara `(B, n, h, d_k)` dan `transpose`) menghasilkan tensor *Multi-Head* yang salah secara matematis?
4. **(Kode - Padding Mask)** Bagaimana cara membuat *padding mask* aditif di NumPy dari array boolean `pad_tokens` ber-shape `(B, n_k)` di mana `True` menandakan token `<PAD>`, agar dapat dijumlahkan langsung (*broadcast*) ke matriks skor ber-shape `(B, h, n_q, n_k)`?
5. **(Numerik / Tracing)** Jika `seq_len = 3`, tuliskan isi matriks 2D hasil pemanggilan `np.triu(np.full((3, 3), -np.inf), k=1)`!

---

## 11. Kunci Jawaban dan Penjelasan

1. **Jawaban Soal 1:**
   `K.T` membalik **seluruh** sumbu dari `(4, 8, 64)` menjadi `(64, 8, 4)`. Akibatnya, `Q @ K.T` mencoba mengalikan `(4, 8, 64)` dengan `(64, 8, 4)`, yang gagal dengan `ValueError` karena dimensi *batch* (`4` vs `64`) dan dimensi dalam (`64` vs `8`) tidak cocok. Perbaikannya adalah mengganti `K.T` dengan **`np.swapaxes(K, -2, -1)`** sehingga ber-shape `(4, 64, 8)`.

2. **Jawaban Soal 2:**
   Tanpa `keepdims=True`, `sum_exp` ber-shape `(3,)` alih-alih `(3, 1)`. Saat `exp_x / sum_exp` dijalankan, NumPy menyelaraskan `(3,)` dengan sumbu terakhir dari `(3, 3)`—artinya **tiap kolom** dibagi oleh penjumlahan baris yang salah, sehingga jumlah setiap baris tidak lagi sama dengan $1$.

3. **Jawaban Soal 3:**
   Pada `X_proj` ber-shape `(B, n, d_model)`, dimensi fitur `d_model` milik satu token tersimpan bersebelahan di memori. `reshape(B, n, h, d_k)` memecah dimensi terakhir (`d_model`) tiap token menjadi `h` potongan `d_k` secara benar, lalu `transpose` menukar sumbu token dan *head*. Sebaliknya, langsung melakukan `reshape(B, h, n, d_k)` akan membagi **sumbu token $n$** ke dalam beberapa *head* dan menggabungkan fitur dari token yang berbeda!

4. **Jawaban Soal 4:**
   ```python
   # pad_tokens shape: (B, n_k), True = <PAD>
   pad_mask = np.where(pad_tokens, -np.inf, 0.0)
   # Tambah 2 dimensi untuk (h, n_q) -> shape: (B, 1, 1, n_k)
   pad_mask = pad_mask[:, np.newaxis, np.newaxis, :]
   ```
   Dengan shape `(B, 1, 1, n_k)`, NumPy otomatis melakukan *broadcasting* ke `(B, h, n_q, n_k)`.

5. **Jawaban Soal 5:**
   Parameter `k=1` berarti elemen di atas diagonal utama (indeks kolom $>$ indeks baris) diisi `-np.inf`, sedangkan diagonal utama dan di bawahnya diisi `0.0`:
   $$\begin{bmatrix} 0{,}0 & -\infty & -\infty \\ 0{,}0 & 0{,}0 & -\infty \\ 0{,}0 & 0{,}0 & 0{,}0 \end{bmatrix}$$

---

## 12. Referensi

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS, 30. Sumber lokal: `raw/papers/arXiv-1706.03762v7/ms.tex`.
2. Harris, C. R., et al. (2020). *Array programming with NumPy*. Nature, 585(7825), 357–362.
3. NumPy Documentation: *Broadcasting, `numpy.matmul`, dan `numpy.triu`*. https://numpy.org/doc/stable/
