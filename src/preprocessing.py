"""
Modul Preprocessing - Konversi dan Persiapan Citra
Implementasi: RGB to Grayscale, RGB to Binary (Thresholding)
"""

from pathlib import Path
from typing import Optional
import cv2
import numpy as np

# Import fungsi dari utils
import sys
sys.path.insert(0, str(Path(__file__).parent))
from utils import get_image_paths, load_image, save_image


def rgb_to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Mengkonversi citra RGB ke Grayscale.
    
    Menggunakan OpenCV cvtColor untuk konversi RGB ke grayscale
    dengan standar PAL/NTSC weights untuk luminance.
    
    Args:
        image: Citra input dalam format RGB (dari utils.load_image)
               Tipe: np.ndarray
    
    Returns:
        np.ndarray: Citra grayscale dengan shape (height, width)
    
    Example:
        >>> image = load_image(Path("image.jpg"))  # RGB format
        >>> gray = rgb_to_grayscale(image)
        >>> print(gray.shape)  # (480, 640)
    """
    try:
        # Konversi RGB ke Grayscale menggunakan OpenCV
        grayscale_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return grayscale_image
    except Exception as e:
        print(f"❌ Error saat konversi ke grayscale: {e}")
        return None


def rgb_to_binary(image: np.ndarray, threshold: int = 127) -> np.ndarray:
    """
    Mengkonversi citra RGB ke Binary (Thresholding).
    
    Proses:
    1. Konversi RGB ke Grayscale terlebih dahulu
    2. Terapkan threshold biner (0 atau 255)
    
    Args:
        image: Citra input dalam format RGB
               Tipe: np.ndarray
        threshold: Nilai threshold untuk membedakan warna (0-255)
                  Tipe: int
                  Default: 127
    
    Returns:
        np.ndarray: Citra binary dengan nilai 0 atau 255
                   Shape: (height, width)
    
    Example:
        >>> image = load_image(Path("image.jpg"))
        >>> binary = rgb_to_binary(image, threshold=127)
        >>> print(binary.shape)  # (480, 640)
        >>> print(np.unique(binary))  # [0 255]
    """
    try:
        # Konversi ke grayscale terlebih dahulu
        grayscale = rgb_to_grayscale(image)
        
        if grayscale is None:
            raise ValueError("Gagal mengkonversi ke grayscale")
        
        # Terapkan threshold biner
        _, binary_image = cv2.threshold(
            grayscale,
            threshold,
            255,
            cv2.THRESH_BINARY
        )
        
        return binary_image
    except Exception as e:
        print(f"❌ Error saat konversi ke binary: {e}")
        return None


def process_dataset_preprocessing() -> None:
    """
    Memproses seluruh gambar dari dataset dan menyimpan hasil preprocessing.
    
    Fungsi ini:
    1. Membaca semua gambar dari dataset/chequered/
    2. Mengkonversi ke grayscale dan binary
    3. Menyimpan hasil ke folder output dengan struktur:
       - output/grayscale/ untuk hasil grayscale
       - output/binary/ untuk hasil binary
    
    Output Directory Structure:
        output/
        ├── grayscale/
        │   ├── chequered_0017_gray.jpg
        │   ├── chequered_0042_gray.jpg
        │   └── ...
        └── binary/
            ├── chequered_0017_binary.jpg
            ├── chequered_0042_binary.jpg
            └── ...
    
    Returns:
        None
    
    Example:
        >>> process_dataset_preprocessing()
        >>> # Files akan disimpan di output/grayscale/ dan output/binary/
    """
    try:
        # Ambil semua path gambar dari dataset
        image_paths = get_image_paths()
        total_images = len(image_paths)
        
        print(f"\n{'='*70}")
        print(f"MEMPROSES DATASET PREPROCESSING")
        print(f"Total gambar: {total_images}")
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
                
                # Konversi ke grayscale
                grayscale = rgb_to_grayscale(image_rgb)
                if grayscale is None:
                    print("❌ Gagal grayscale")
                    failed += 1
                    continue
                
                # Konversi ke binary
                binary = rgb_to_binary(image_rgb, threshold=127)
                if binary is None:
                    print("❌ Gagal binary")
                    failed += 1
                    continue
                
                # Simpan hasil grayscale
                gray_filename = f"{filename}_gray.jpg"
                gray_success = save_image(
                    grayscale,
                    gray_filename,
                    subfolder="grayscale"
                )
                
                # Simpan hasil binary
                binary_filename = f"{filename}_binary.jpg"
                binary_success = save_image(
                    binary,
                    binary_filename,
                    subfolder="binary"
                )
                
                if gray_success and binary_success:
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
        print(f"RINGKASAN PREPROCESSING")
        print(f"Berhasil: {successful}/{total_images}")
        print(f"Gagal: {failed}/{total_images}")
        print(f"Output disimpan ke:")
        print(f"  • output/grayscale/")
        print(f"  • output/binary/")
        print(f"{'='*70}\n")
    
    except Exception as e:
        print(f"❌ Error saat memproses dataset: {e}")


# Placeholder functions (untuk kompatibilitas)
def resize_image(image, width=None, height=None, scale=None):
    """Placeholder untuk resize_image."""
    pass


def normalize_image(image):
    """Placeholder untuk normalize_image."""
    pass
