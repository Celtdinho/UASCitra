# Implementasi Teknik Pengolahan Citra Digital
## Dataset Chequered - UAS Pengolahan Citra Digital

---

## 📋 Deskripsi Proyek

Proyek ini adalah implementasi teknik-teknik pengolahan citra digital menggunakan Python untuk UAS mata kuliah Pengolahan Citra Digital. Proyek ini menggunakan dataset **Chequered** yang berisi 120 gambar dengan format JPG.

### Tema Proyek
**"Implementasi Teknik Pengolahan Citra untuk Peningkatan Kualitas dan Analisis Citra pada Dataset Chequered"**

---

## 🎯 Tujuan Proyek

1. Memahami konsep dasar pengolahan citra digital
2. Mengimplementasikan preprocessing citra
3. Melakukan filtering dan peningkatan kualitas gambar
4. Melakukan deteksi tepi dan segmentasi citra
5. Menampilkan hasil pengolahan secara visual
6. Menyusun proyek yang siap digunakan untuk laporan dan presentasi UAS

---

## 📂 Struktur Proyek

```
project/
│
├── dataset/
│   └── chequered/          # Dataset berisi 25 gambar JPG
│
├── output/                 # Folder untuk menyimpan hasil pengolahan
│
├── src/                    # Source code modul-modul utama
│   ├── __init__.py         # Inisialisasi package
│   ├── preprocessing.py    # Modul preprocessing citra
│   ├── enhancement.py      # Modul peningkatan kualitas citra
│   ├── filtering.py        # Modul filtering dan noise reduction
│   ├── edge_detection.py   # Modul deteksi tepi
│   ├── segmentation.py     # Modul segmentasi citra
│   └── utils.py            # Utility functions dan helper
│
├── main.py                 # Program utama
├── requirements.txt        # Dependencies Python
└── README.md               # Dokumentasi proyek (file ini)
```

---

## 🔧 Instalasi dan Setup

### 1. Prerequisites
- Python 3.8 atau lebih tinggi
- pip (Python package installer)

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Verifikasi Instalasi

```bash
python -c "import cv2; import numpy; import matplotlib; print('Setup berhasil!')"
```

---

## 📦 Dependencies

Library yang digunakan dalam proyek ini:

- **opencv-python** (4.8.1.78) - Library utama untuk pengolahan citra
- **numpy** (1.24.3) - Library untuk operasi array dan matriks
- **matplotlib** (3.7.2) - Library untuk visualisasi dan plotting
- **scikit-image** (0.21.0) - Library tambahan untuk pengolahan citra
- **pillow** (10.0.0) - Library untuk manipulasi gambar

---

## 🚀 Cara Menggunakan

### Menjalankan Program Utama

```bash
python main.py
```

### Import Modul dalam Script Python

```python
from src.preprocessing import rgb_to_grayscale, rgb_to_binary
from src.enhancement import histogram_equalization, brightness_adjustment
from src.filtering import mean_filter, median_filter, gaussian_filter
from src.edge_detection import sobel_edge_detection, canny_edge_detection
from src.segmentation import kmeans_segmentation, threshold_segmentation
from src.utils import load_image, save_image, get_image_files
```

---

## 📚 Metode yang Diimplementasikan

### 1. Preprocessing Citra
- ✅ Konversi RGB ke Grayscale
- ✅ Konversi RGB ke Binary (Thresholding)
- ✅ Resize dan Normalisasi

### 2. Enhancement (Peningkatan Kualitas)
- ✅ Histogram Equalization
- ✅ Brightness Adjustment
- ✅ Contrast Adjustment
- ✅ Sharpening

### 3. Filtering (Noise Reduction)
- ✅ Mean Filter
- ✅ Median Filter
- ✅ Gaussian Filter
- ✅ Bilateral Filter

### 4. Edge Detection (Deteksi Tepi)
- ✅ Sobel Edge Detection
- ✅ Canny Edge Detection
- ✅ Laplacian Edge Detection
- ✅ Prewitt Edge Detection

### 5. Segmentation
- ✅ Threshold Segmentation
- ✅ Otsu's Thresholding
- ✅ K-Means Segmentation
- ✅ Watershed Segmentation

---

## 📊 Dataset

- **Nama**: Chequered Dataset
- **Lokasi**: `dataset/chequered/`
- **Jumlah Gambar**: 120 gambar
- **Format**: JPG
- **Deskripsi**: Dataset berisi gambar-gambar dengan pola chequered (papan catur)

---

## 💾 Output

Semua hasil pengolahan citra akan disimpan di folder `output/` dengan struktur:
```
output/
├── preprocessing/
├── enhancement/
├── filtering/
├── edge_detection/
└── segmentation/
```

---

## 📝 Catatan Penting

1. **Modular Design**: Setiap modul dirancang independen dan mudah dipahami
2. **PEP8 Compliance**: Kode mengikuti standar Python PEP8
3. **Dokumentasi**: Setiap fungsi memiliki docstring yang jelas
4. **Path Handling**: Menggunakan `pathlib` untuk kompatibilitas cross-platform
5. **Error Handling**: Dilengkapi dengan error handling yang memadai

---

## 🎓 Informasi Akademik

- **Mata Kuliah**: Pengolahan Citra Digital
- **Tingkat**: Sarjana Teknik Informatika
- **Jenis**: Proyek Akhir Semester (UAS)
- **Tahun**: 2026

---

## 📞 Kontributor

Mahasiswa Teknik Informatika

---

## 📄 Lisensi

Proyek ini dibuat untuk keperluan akademik.

---

## 🔄 Status Proyek

✅ Setup Struktur Proyek - Selesai  
⏳ Implementasi Modul - Dalam Pengerjaan  
⏳ Testing dan Debugging - Menunggu  
⏳ Dokumentasi Lengkap - Menunggu  
⏳ Laporan UAS - Menunggu

---

**Last Updated**: Juni 2026