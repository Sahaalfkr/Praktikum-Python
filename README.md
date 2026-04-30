# 📸 Template Matching Project - Dokumentasi Kode Python

Dokumentasi lengkap untuk project **Template Matching** yang mencari kecocokan pola gambar dalam gambar yang lebih besar.

---

## 📋 Daftar Isi
1. [Import Libraries](#1-import-libraries)
2. [Konfigurasi Logging](#2-konfigurasi-logging)
3. [Fungsi load_image()](#3-fungsi-load_image)
4. [Fungsi perform_template_matching()](#4-fungsi-perform_template_matching)
5. [Fungsi draw_matches()](#5-fungsi-draw_matches)
6. [Fungsi visualize_results()](#6-fungsi-visualize_results)
7. [Fungsi main()](#7-fungsi-main)
8. [Eksekusi Program](#8-eksekusi-program)
9. [File Input](#9-file-input)

---

## 1. Import Libraries

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
import logging
import sys
from typing import Tuple, Optional
```

**📝 Penjelasan:**
- **`cv2`** : Library OpenCV untuk pemrosesan gambar (membaca, menulis, dan manipulasi gambar)
- **`numpy`** : Library untuk operasi array dan matematika numerik
- **`matplotlib.pyplot`** : Library untuk visualisasi data dan menampilkan gambar
- **`logging`** : Library untuk mencatat pesan log (info, error, warning)
- **`sys`** : Library untuk fungsi sistem (exit program, argv, dll)
- **`typing`** : Library untuk type hints (Tuple, Optional) agar kode lebih readable

---

## 2. Konfigurasi Logging

```python
# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
```

**📝 Penjelasan:**
- **`logging.basicConfig()`** : Mengatur konfigurasi dasar untuk sistem logging
  - `level=logging.INFO` : Menampilkan pesan INFO ke atas (INFO, WARNING, ERROR)
  - `format` : Format pesan log dengan timestamp, level (INFO/ERROR), dan pesan
- **`logger = logging.getLogger(__name__)`** : Membuat objek logger untuk mencatat pesan di seluruh program

**Contoh output:**
```
2026-04-30 18:01:31,420 - INFO - Berhasil membaca gambar: images.png | Shape: (279, 181, 3)
```

---

## 3. Fungsi load_image()

```python
def load_image(image_path: str, grayscale: bool = False) -> Optional[np.ndarray]:
    """
    Load image dari file dengan error handling.
    
    Args:
        image_path: Path ke file gambar
        grayscale: Jika True, load sebagai grayscale
    
    Returns:
        Image array atau None jika gagal
    """
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR)
        if img is None:
            logger.error(f"Gagal membaca gambar: {image_path}")
            return None
        logger.info(f"Berhasil membaca gambar: {image_path} | Shape: {img.shape}")
        return img
    except Exception as e:
        logger.error(f"Error membaca gambar {image_path}: {str(e)}")
        return None
```

**📝 Penjelasan:**

| Parameter | Tipe | Penjelasan |
|-----------|------|-----------|
| `image_path` | `str` | Path/lokasi file gambar (contoh: `"images.png"`) |
| `grayscale` | `bool` | Jika `True`, gambar dibaca dalam format hitam-putih; jika `False`, baca dalam format warna (BGR) |

**Logika kerja:**
1. **`cv2.imread()`** : Membaca gambar dari file
   - Jika `grayscale=True` → gunakan `cv2.IMREAD_GRAYSCALE` (mode hitam-putih)
   - Jika `grayscale=False` → gunakan `cv2.IMREAD_COLOR` (mode warna BGR)

2. **Error Handling** : Jika file tidak ditemukan atau tidak bisa dibaca, return `None` dan log error

3. **Return** : Mengembalikan array numpy berisi pixel gambar

**Contoh penggunaan:**
```python
img = load_image("images.png", grayscale=False)  # Load warna
template = load_image("images.jpg", grayscale=True)  # Load hitam-putih
```

---

## 4. Fungsi perform_template_matching()

```python
def perform_template_matching(
    img: np.ndarray,
    template: np.ndarray,
    threshold: float = 0.8
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Lakukan template matching pada gambar.
    
    Args:
        img: Gambar utama (grayscale)
        template: Template gambar (grayscale)
        threshold: Threshold untuk pencocokan (0.0-1.0)
    
    Returns:
        Tuple berisi (matching_result, locations)
    """
    if img.shape[0] < template.shape[0] or img.shape[1] < template.shape[1]:
        logger.warning("Template lebih besar dari gambar utama!")
        return None, None
    
    res = cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED)
    loc = np.where(res >= threshold)
    
    match_count = len(loc[0])
    logger.info(f"Ditemukan {match_count} match(es) dengan threshold {threshold}")
    
    return res, loc
```

**📝 Penjelasan:**

**Parameter:**
| Parameter | Tipe | Penjelasan |
|-----------|------|-----------|
| `img` | `np.ndarray` | Gambar utama (grayscale) |
| `template` | `np.ndarray` | Pola/template gambar yang dicari |
| `threshold` | `float` | Batas kesamaan (0.0-1.0). Nilai lebih tinggi = lebih ketat |

**Logika kerja:**

1. **Validasi ukuran** :
   ```python
   if img.shape[0] < template.shape[0] or img.shape[1] < template.shape[1]:
   ```
   - Cek apakah template lebih besar dari gambar utama
   - Jika ya, return `None` (template tidak bisa lebih besar dari gambar utama)

2. **Template Matching** :
   ```python
   res = cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED)
   ```
   - Mencari template dalam gambar menggunakan metode `TM_CCOEFF_NORMED` (Normalized Cross-Correlation)
   - Menghasilkan peta kesamaan untuk setiap posisi

3. **Threshold Filtering** :
   ```python
   loc = np.where(res >= threshold)
   ```
   - Mengambil lokasi di mana nilai kesamaan ≥ threshold (0.8 = 80% kesamaan)

4. **Return** : Mengembalikan hasil matching dan lokasi-lokasi yang cocok

**Visualisasi proses:**

| Template (68×68) | Gambar Utama (279×181) |
|---|---|
| ![Template](images.jpg) | ![Gambar Utama](images.png) |

**Penjelasan:**
- Template (kiri) : Bagian kecil yang dicari (kepala Jack ♣)
- Gambar Utama (kanan) : Gambar penuh di mana template akan dicari
- Hasil : Program menemukan **1 match** dengan threshold 0.8 ✓

---

## 5. Fungsi draw_matches()

```python
def draw_matches(
    img: np.ndarray,
    locations: np.ndarray,
    template_shape: Tuple[int, int],
    color: Tuple[int, int, int] = (0, 255, 255),
    thickness: int = 2
) -> np.ndarray:
    """
    Gambar kotak pada lokasi matching.
    
    Args:
        img: Gambar asli
        locations: Lokasi matching hasil dari np.where
        template_shape: Shape dari template (height, width)
        color: BGR color untuk kotak
        thickness: Ketebalan garis
    
    Returns:
        Gambar dengan kotak matching
    """
    img_result = img.copy()
    h, w = template_shape
    
    for pt in zip(*locations[::-1]):
        cv2.rectangle(
            img_result,
            pt,
            (pt[0] + w, pt[1] + h),
            color,
            thickness
        )
    
    return img_result
```

**📝 Penjelasan:**

**Parameter:**
| Parameter | Tipe | Default | Penjelasan |
|-----------|------|---------|-----------|
| `img` | `np.ndarray` | - | Gambar asli (BGR) |
| `locations` | `np.ndarray` | - | Lokasi match dari `np.where()` |
| `template_shape` | `Tuple[int, int]` | - | Ukuran template (height, width) |
| `color` | `Tuple[int, int, int]` | `(0, 255, 255)` | Warna BGR (default = kuning) |
| `thickness` | `int` | `2` | Ketebalan garis kotak |

**Logika kerja:**

1. **Copy gambar** : `img_result = img.copy()` → Buat copy agar gambar asli tidak berubah

2. **Loop lokasi match** :
   ```python
   for pt in zip(*locations[::-1]):
   ```
   - `locations[::-1]` : Reverse tuple (ubah dari (y,x) menjadi (x,y))
   - `zip()` : Menggabungkan koordinat x dan y
   - Loop setiap titik yang cocok

3. **Gambar kotak** :
   ```python
   cv2.rectangle(img_result, pt, (pt[0] + w, pt[1] + h), color, thickness)
   ```
   - Menggambar kotak dari `pt` (top-left) ke `(pt[0] + w, pt[1] + h)` (bottom-right)
   - Menggunakan warna dan ketebalan yang ditentukan

4. **Return** : Mengembalikan gambar dengan kotak-kotak match

**Contoh:**
```
Sebelum:              Sesudah draw_matches():
┌──────────┐         ┌──────────┐
│ ███░░░░░ │         │ ███░░░░░ │
│ ███░░░░░ │         │███▭▭░░░░ │  ← Kotak kuning
│ ░░░░░░░░ │         │███▭▭░░░░ │
└──────────┘         └──────────┘
```

**Warna BGR yang tersedia:**
- `(0, 255, 255)` = Kuning (default)
- `(255, 0, 0)` = Biru
- `(0, 255, 0)` = Hijau
- `(0, 0, 255)` = Merah

---

## 6. Fungsi visualize_results()

```python
def visualize_results(
    original_img: np.ndarray,
    template: np.ndarray,
    result_img: np.ndarray,
    match_count: int
) -> None:
    """
    Visualisasi hasil template matching dengan matplotlib.
    
    Args:
        original_img: Gambar utama (BGR)
        template: Template gambar (grayscale)
        result_img: Gambar hasil matching (BGR)
        match_count: Jumlah match yang ditemukan
    """
    fig = plt.figure(figsize=(15, 5))
    
    # Plot 1: Gambar Utama
    plt.subplot(1, 3, 1)
    plt.title("Gambar Utama")
    plt.imshow(cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    
    # Plot 2: Template
    plt.subplot(1, 3, 2)
    plt.title("Template")
    plt.imshow(template, cmap="gray")
    plt.axis("off")
    
    # Plot 3: Hasil Matching
    plt.subplot(1, 3, 3)
    plt.title(f"Hasil Matching (Found: {match_count} matches)")
    plt.imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    
    plt.tight_layout()
    plt.show()
```

**📝 Penjelasan:**

**Parameter:**
| Parameter | Tipe | Penjelasan |
|-----------|------|-----------|
| `original_img` | `np.ndarray` | Gambar utama (BGR) |
| `template` | `np.ndarray` | Template gambar (grayscale) |
| `result_img` | `np.ndarray` | Gambar hasil matching dengan kotak (BGR) |
| `match_count` | `int` | Jumlah match yang ditemukan |

**Logika kerja:**

1. **Buat figure** :
   ```python
   fig = plt.figure(figsize=(15, 5))
   ```
   - Membuat window matplotlib ukuran 15×5 inch

2. **Subplot 1 - Gambar Utama** :
   ```python
   plt.subplot(1, 3, 1)  # 1 baris, 3 kolom, posisi 1
   plt.imshow(cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB))
   ```
   - `cv2.cvtColor()` : Konversi dari BGR (OpenCV) ke RGB (Matplotlib)
   - `plt.axis("off")` : Sembunyikan axis/grid

3. **Subplot 2 - Template** :
   ```python
   plt.subplot(1, 3, 2)
   plt.imshow(template, cmap="gray")
   ```
   - `cmap="gray"` : Gunakan colormap grayscale

4. **Subplot 3 - Hasil Matching** :
   ```python
   plt.subplot(1, 3, 3)
   plt.title(f"Hasil Matching (Found: {match_count} matches)")
   ```
   - Menampilkan jumlah match di judul

5. **Tampilkan** :
   ```python
   plt.tight_layout()  # Otomatis atur spacing
   plt.show()  # Buka window matplotlib
   ```

**Output visual:**
```
┌─────────────────────────────────────────────────────────┐
│  Gambar Utama  │    Template    │  Hasil Matching      │
│                │                │  (Found: 1 matches)  │
│  [Gambar RGB]  │  [Grayscale]   │  [Gambar + Kotak]    │
└─────────────────────────────────────────────────────────┘
```

---

## 7. Fungsi main()

```python
def main(
    image_path: str = "images.png",
    template_path: str = "images.jpg",
    threshold: float = 0.8
) -> None:
    """
    Main function untuk template matching.
    
    Args:
        image_path: Path ke gambar utama
        template_path: Path ke template gambar
        threshold: Threshold untuk pencocokan
    """
    logger.info("=== Template Matching Start ===")
    
    # Load gambar
    img = load_image(image_path, grayscale=False)
    if img is None:
        logger.error("Gagal memulai, gambar utama tidak ditemukan")
        sys.exit(1)
    
    # Load template
    template = load_image(template_path, grayscale=True)
    if template is None:
        logger.error("Gagal memulai, template gambar tidak ditemukan")
        sys.exit(1)
    
    # Convert ke grayscale
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Template matching
    res, loc = perform_template_matching(gray_img, template, threshold)
    if res is None or loc is None:
        logger.error("Gagal melakukan template matching")
        sys.exit(1)
    
    # Draw matches
    h, w = template.shape
    img_result = draw_matches(img, loc, (h, w))
    match_count = len(loc[0])
    
    # Visualisasi
    visualize_results(img, template, img_result, match_count)
    
    logger.info("=== Template Matching Complete ===")
```

**📝 Penjelasan:**

**Parameter:**
| Parameter | Tipe | Default | Penjelasan |
|-----------|------|---------|-----------|
| `image_path` | `str` | `"images.png"` | Path gambar utama |
| `template_path` | `str` | `"images.jpg"` | Path template gambar |
| `threshold` | `float` | `0.8` | Threshold kesamaan (0.0-1.0) |

**Alur eksekusi step-by-step:**

```
Start Main Function
        ↓
[Step 1] Log: "=== Template Matching Start ==="
        ↓
[Step 2] Load gambar utama (BGR)
    └─→ Jika gagal: exit dengan error
        ↓
[Step 3] Load template (Grayscale)
    └─→ Jika gagal: exit dengan error
        ↓
[Step 4] Konversi gambar utama ke Grayscale
        ↓
[Step 5] Perform template matching dengan threshold
    └─→ Jika gagal: exit dengan error
        ↓
[Step 6] Draw kotak pada lokasi match
        ↓
[Step 7] Hitung jumlah match
        ↓
[Step 8] Visualisasi hasil (tampilkan 3 gambar)
        ↓
[Step 9] Log: "=== Template Matching Complete ==="
        ↓
      End
```

**Error Handling:**
- Jika file gambar tidak ditemukan → exit dengan code 1
- Jika template matching gagal → exit dengan code 1

---

## 8. Eksekusi Program

```python
if __name__ == "__main__":
    main()
```

**📝 Penjelasan:**

- **`if __name__ == "__main__":`** : Cek apakah file dijalankan langsung (bukan diimport)
  - Jika dijalankan langsung → jalankan `main()`
  - Jika diimport sebagai module → tidak jalankan `main()`

**Cara menjalankan:**

```bash
# Terminal/Command Prompt
python Pcd.py

# Atau dengan Python 3 spesifik
python3 Pcd.py

# Atau dengan path lengkap
"/Users/chronicle/Downloads/pcd copy/.venv/bin/python" Pcd.py
```

**Output expected:**
```
2026-04-30 18:01:31,418 - INFO - === Template Matching Start ===
2026-04-30 18:01:31,420 - INFO - Berhasil membaca gambar: images.png | Shape: (279, 181, 3)
2026-04-30 18:01:31,421 - INFO - Berhasil membaca gambar: images.jpg | Shape: (68, 68)
2026-04-30 18:01:31,424 - INFO - Ditemukan 1 match(es) dengan threshold 0.8
2026-04-30 18:02:15,232 - INFO - === Template Matching Complete ===
```

---

## 9. File Input

Proyek ini menggunakan 2 file gambar dari folder ini:

### 📷 Gambar Utama (images.png)
**Ukuran:** 279×181 pixels (3 channel RGB)
**Fungsi:** Gambar besar di mana kita mencari template

![Gambar Utama](images.png)

---

### 📷 Template Gambar (images.jpg)
**Ukuran:** 68×68 pixels
**Fungsi:** Pola kecil yang dicari dalam gambar utama

![Template](images.jpg)

---

## 🎯 Ringkasan Alur Program

```
START
  ↓
[1] Import libraries (cv2, numpy, matplotlib, logging)
  ↓
[2] Setup logging system
  ↓
[3] Definisi fungsi-fungsi:
    - load_image() : Baca gambar
    - perform_template_matching() : Cari kecocokan
    - draw_matches() : Gambar kotak hasil
    - visualize_results() : Tampilkan visualisasi
    - main() : Koordinator utama
  ↓
[4] Eksekusi main() :
    a. Load images.png (gambar utama)
    b. Load images.jpg (template)
    c. Konversi ke grayscale
    d. Template matching dengan threshold 0.8
    e. Gambar kotak pada lokasi match
    f. Tampilkan hasil dalam 3 subplot
  ↓
[5] Window matplotlib terbuka dengan hasil
  ↓
END
```

---

## 💡 Tips & Trick

### Mengubah Threshold
```python
# Lebih ketat (hanya match yang sangat mirip)
main(threshold=0.95)

# Lebih lentur (match yang agak mirip juga diterima)
main(threshold=0.65)
```

### Mengubah File Gambar
```python
# Gunakan gambar lain
main(
    image_path="gambar_saya.jpg",
    template_path="template_saya.png",
    threshold=0.8
)
```

### Mengubah Warna Kotak
Edit di fungsi `main()` saat memanggil `draw_matches()`:
```python
# Sebelum:
img_result = draw_matches(img, loc, (h, w))

# Sesudah (ubah warna ke merah):
img_result = draw_matches(img, loc, (h, w), color=(0, 0, 255))
```

---

## 📚 Requirement/Dependencies

```
opencv-python >= 4.5.0
numpy >= 1.19.0
matplotlib >= 3.3.0
```

Install dengan:
```bash
pip install opencv-python numpy matplotlib
```

---

**Dibuat:** April 30, 2026  
**Versi:** 1.0  
**Status:** Selesai ✅
