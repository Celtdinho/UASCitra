"""
Modul Filtering - Noise Reduction dan Smoothing
Implementasi: Mean Filter, Median Filter, Gaussian Filter
"""

from pathlib import Path
from typing import Tuple, Optional
import cv2
import numpy as np

# Import fungsi dari utils
import sys
sys.path.insert(0, str(Path(__file__).parent))
from utils import get_image_paths, load_image, save_image


def mean_filter(image: np.ndarray, kernel_size: Tuple[int, int] = (5, 5)) -> np.ndarray:
    """
    Menerapkan Mean Filter untuk noise reduction dan smoothing.
    
    Mean filter bekerja dengan mengganti setiap pixel dengan rata-rata
    nilai pixel di sekitarnya dalam kernel. Efektif untuk mengurangi
    Gaussian noise dan salt-and-pepper noise.
    
    Args:
        image: Citra input dalam format RGB
               Tipe: np.ndarray
        kernel_size: Ukuran kernel untuk filtering
                    Tuple (width, height), keduanya harus ganjil
                    Tipe: Tuple[int, int]
                    Default: (5, 5)
    
    Returns:
        np.ndarray: Citra hasil mean filtering dengan noise yang berkurang
    
    Example:
        >>> image = load_image(Path("image.jpg"))
        >>> filtered = mean_filter(image, kernel_size=(5, 5))
        >>> # Output lebih smooth dengan noise berkurang
    """
    try:
        # Validasi kernel size (harus ganjil)
        if kernel_size[0] % 2 == 0 or kernel_size[1] % 2 == 0:
            print(f"⚠️  Warning: kernel size harus ganjil, adjusting...")
            kernel_size = (kernel_size[0] | 1, kernel_size[1] | 1)
        
        # Terapkan mean filter menggunakan cv2.blur
        filtered_image = cv2.blur(image, kernel_size)
        
        return filtered_image
    
    except Exception as e:
        print(f"❌ Error saat mean filter: {e}")
        return None


def median_filter(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Menerapkan Median Filter untuk noise reduction.
    
    Median filter mengganti setiap pixel dengan nilai median dari pixel
    di sekitarnya. Sangat efektif untuk menghilangkan salt-and-pepper noise
    sambil mempertahankan tepi (edge-preserving).
    
    Args:
        image: Citra input dalam format RGB
               Tipe: np.ndarray
        kernel_size: Ukuran kernel (integer, harus ganjil)
                    Tipe: int
                    Default: 5
    
    Returns:
        np.ndarray: Citra hasil median filtering dengan noise yang berkurang
                   dan tepi yang terjaga
    
    Example:
        >>> image = load_image(Path("noisy_image.jpg"))
        >>> filtered = median_filter(image, kernel_size=5)
        >>> # Salt-and-pepper noise dihilangkan, tepi tetap tajam
    """
    try:
        # Validasi kernel size (harus ganjil dan positif)
        if kernel_size % 2 == 0:
            print(f"⚠️  Warning: kernel size harus ganjil, adjusting...")
            kernel_size = kernel_size | 1
        
        if kernel_size < 1:
            kernel_size = 1
        
        # Terapkan median filter menggunakan cv2.medianBlur
        filtered_image = cv2.medianBlur(image, kernel_size)
        
        return filtered_image
    
    except Exception as e:
        print(f"❌ Error saat median filter: {e}")
        return None


def gaussian_filter(
    image: np.ndarray,
    kernel_size: Tuple[int, int] = (5, 5),
    sigma: float = 0
) -> np.ndarray:
    """
    Menerapkan Gaussian Filter untuk noise reduction dan smoothing.
    
    Gaussian filter menggunakan distribusi Gaussian untuk memberikan bobot
    yang lebih besar pada pixel yang lebih dekat dengan center pixel.
    Menghasilkan smoothing yang lebih natural dibanding mean filter.
    
    Args:
        image: Citra input dalam format RGB
               Tipe: np.ndarray
        kernel_size: Ukuran kernel untuk filtering
                    Tuple (width, height), keduanya harus ganjil
                    Tipe: Tuple[int, int]
                    Default: (5, 5)
        sigma: Standard deviation untuk Gaussian kernel
              Jika 0, dihitung otomatis dari kernel_size
              Tipe: float
              Default: 0 (auto-calculate)
    
    Returns:
        np.ndarray: Citra hasil Gaussian filtering dengan smoothing natural
    
    Example:
        >>> image = load_image(Path("image.jpg"))
        >>> filtered = gaussian_filter(image, kernel_size=(5, 5), sigma=0)
        >>> # Output smooth dengan distribusi Gaussian
    """
    try:
        # Validasi kernel size (harus ganjil)
        if kernel_size[0] % 2 == 0 or kernel_size[1] % 2 == 0:
            print(f"⚠️  Warning: kernel size harus ganjil, adjusting...")
            kernel_size = (kernel_size[0] | 1, kernel_size[1] | 1)
        
        # Terapkan Gaussian filter menggunakan cv2.GaussianBlur
        # Jika sigma=0, OpenCV menghitung otomatis dari kernel_size
        filtered_image = cv2.GaussianBlur(image, kernel_size, sigma)
        
        return filtered_image
    
    except Exception as e:
        print(f"❌ Error saat Gaussian filter: {e}")
        return None


def process_dataset_filtering() -> None:
    """
    Memproses seluruh gambar dataset dengan filtering techniques.
    
    Fungsi ini:
    1. Membaca semua gambar dari dataset/chequered/
    2. Menerapkan tiga filtering techniques:
       - Mean Filter (5x5 kernel)
       - Median Filter (5x5 kernel)
       - Gaussian Filter (5x5 kernel)
    3. Menyimpan hasil ke folder output dengan struktur:
       - output/mean_filter/
       - output/median_filter/
       - output/gaussian_filter/
    
    Output Directory Structure:
        output/
        ├── mean_filter/
        │   ├── chequered_0017_mean.jpg
        │   └── ...
        ├── median_filter/
        │   ├── chequered_0017_median.jpg
        │   └── ...
        └── gaussian_filter/
            ├── chequered_0017_gaussian.jpg
            └── ...
    
    Returns:
        None
    
    Example:
        >>> process_dataset_filtering()
        >>> # Files disimpan di 3 subfolder berbeda
    """
    try:
        # Ambil semua path gambar dari dataset
        image_paths = get_image_paths()
        total_images = len(image_paths)
        
        print(f"\n{'='*70}")
        print(f"MEMPROSES DATASET FILTERING")
        print(f"Total gambar: {total_images}")
        print(f"Kernel size: 5x5 untuk semua filter")
        print(f"{'='*70}\n")
        
        successful = 0
        failed = 0
        
        for idx, image_path in enumerate(image_paths, 1):
            try:
                # Cetak progress
                filename = image_path.stem
                print(f"[{idx}/{total_images}] Memproses: {image_path.name}...", end=" ")
                
                # Load image dalam format RGB
                image_rgb = load_image(image_path)
                if image_rgb is None:
                    print("❌ Gagal membaca")
                    failed += 1
                    continue
                
                # 1. Mean Filter
                mean_filtered = mean_filter(image_rgb, kernel_size=(5, 5))
                if mean_filtered is None:
                    print("❌ Gagal mean filter")
                    failed += 1
                    continue
                
                # 2. Median Filter
                median_filtered = median_filter(image_rgb, kernel_size=5)
                if median_filtered is None:
                    print("❌ Gagal median filter")
                    failed += 1
                    continue
                
                # 3. Gaussian Filter
                gaussian_filtered = gaussian_filter(image_rgb, kernel_size=(5, 5))
                if gaussian_filtered is None:
                    print("❌ Gagal gaussian filter")
                    failed += 1
                    continue
                
                # Simpan hasil mean filter
                mean_filename = f"{filename}_mean.jpg"
                mean_success = save_image(
                    mean_filtered,
                    mean_filename,
                    subfolder="mean_filter"
                )
                
                # Simpan hasil median filter
                median_filename = f"{filename}_median.jpg"
                median_success = save_image(
                    median_filtered,
                    median_filename,
                    subfolder="median_filter"
                )
                
                # Simpan hasil gaussian filter
                gaussian_filename = f"{filename}_gaussian.jpg"
                gaussian_success = save_image(
                    gaussian_filtered,
                    gaussian_filename,
                    subfolder="gaussian_filter"
                )
                
                if mean_success and median_success and gaussian_success:
                    print("✅ Berhasil")
                    successful += 1
                else:
                    print("❌ Gagal menyimpan")
                    failed += 1
            
            except Exception as e:
                print(f"❌ Error: {e}")
                failed += 1
                continue
        
        # Cetak ringkasan
        print(f"\n{'='*70}")
        print(f"RINGKASAN FILTERING")
        print(f"Berhasil: {successful}/{total_images}")
        print(f"Gagal: {failed}/{total_images}")
        print(f"Output disimpan ke:")
        print(f"  • output/mean_filter/")
        print(f"  • output/median_filter/")
        print(f"  • output/gaussian_filter/")
        print(f"{'='*70}\n")
    
    except Exception as e:
        print(f"❌ Error saat memproses dataset: {e}")


# Placeholder functions (untuk kompatibilitas)
def bilateral_filter(image, d=9, sigma_color=75, sigma_space=75):
    """Placeholder untuk bilateral_filter."""
    pass


def morphological_operations(image, operation="erode", kernel_size=5, iterations=1):
    """Placeholder untuk morphological_operations."""
    pass