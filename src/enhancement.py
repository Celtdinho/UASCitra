"""
Modul Enhancement - Perbaikan Kualitas Citra
Implementasi: Histogram Equalization, Brightness Adjustment, Sharpening
"""

from pathlib import Path
from typing import Optional
import cv2
import numpy as np

# Import fungsi dari utils dan preprocessing
import sys
sys.path.insert(0, str(Path(__file__).parent))
from utils import get_image_paths, load_image, save_image
from preprocessing import rgb_to_grayscale


def histogram_equalization(image: np.ndarray) -> np.ndarray:
    """
    Melakukan histogram equalization untuk peningkatan contrast.
    
    Histogram equalization mendistribusikan intensitas pixel secara merata
    untuk meningkatkan contrast citra, terutama berguna untuk citra yang
    terlalu gelap atau terlalu terang.
    
    Args:
        image: Citra input dalam format RGB
               Tipe: np.ndarray
    
    Returns:
        np.ndarray: Citra dengan histogram yang telah di-equalize
                   Output dalam format RGB dengan contrast yang ditingkatkan
    
    Example:
        >>> image = load_image(Path("image.jpg"))
        >>> equalized = histogram_equalization(image)
        >>> # Citra output memiliki distribusi intensitas yang lebih merata
    """
    try:
        # Konversi ke grayscale untuk histogram equalization
        gray = rgb_to_grayscale(image)
        
        if gray is None:
            raise ValueError("Gagal mengkonversi ke grayscale")
        
        # Terapkan histogram equalization menggunakan OpenCV
        equalized = cv2.equalizeHist(gray)
        
        # Konversi kembali ke RGB untuk konsistensi output
        equalized_rgb = cv2.cvtColor(equalized, cv2.COLOR_GRAY2RGB)
        
        return equalized_rgb
    
    except Exception as e:
        print(f"❌ Error saat histogram equalization: {e}")
        return None


def adjust_brightness(image: np.ndarray, value: int = 30) -> np.ndarray:
    """
    Menyesuaikan kecerahan (brightness) citra.
    
    Menggunakan cv2.convertScaleAbs untuk meningkatkan atau mengurangi
    brightness dengan menambahkan nilai constant ke setiap pixel.
    
    Args:
        image: Citra input dalam format RGB
               Tipe: np.ndarray
        value: Nilai penyesuaian brightness (-100 hingga 100)
              - Positif: Meningkatkan brightness (lebih terang)
              - Negatif: Mengurangi brightness (lebih gelap)
              Tipe: int
              Default: 30
    
    Returns:
        np.ndarray: Citra dengan brightness yang telah disesuaikan
    
    Example:
        >>> image = load_image(Path("image.jpg"))
        >>> brighter = adjust_brightness(image, value=50)  # Lebih terang
        >>> darker = adjust_brightness(image, value=-30)   # Lebih gelap
    """
    try:
        # Validasi nilai brightness
        if value < -100 or value > 100:
            print(f"⚠️  Warning: brightness value {value} di luar range [-100, 100]")
            value = np.clip(value, -100, 100)
        
        # Adjust brightness menggunakan convertScaleAbs
        # alpha=1 (no contrast change), beta=value (brightness adjustment)
        adjusted = cv2.convertScaleAbs(image, alpha=1, beta=value)
        
        return adjusted
    
    except Exception as e:
        print(f"❌ Error saat adjust brightness: {e}")
        return None


def sharpen_image(image: np.ndarray) -> np.ndarray:
    """
    Melakukan sharpening pada citra untuk meningkatkan ketajaman tepi.
    
    Menggunakan kernel sharpening 3x3 yang menekankan perbedaan antara
    pixel center dengan pixel sekitarnya, sehingga tepi menjadi lebih tajam.
    
    Kernel yang digunakan:
    [[ 0, -1,  0],
     [-1,  5, -1],
     [ 0, -1,  0]]
    
    Args:
        image: Citra input dalam format RGB
               Tipe: np.ndarray
    
    Returns:
        np.ndarray: Citra yang telah di-sharpen dengan tepi yang lebih jelas
    
    Example:
        >>> image = load_image(Path("image.jpg"))
        >>> sharpened = sharpen_image(image)
        >>> # Output memiliki tepi yang lebih tajam dan detail yang lebih jelas
    """
    try:
        # Definisikan kernel sharpening 3x3
        # Center value = 5, surrounding values = -1
        kernel = np.array([
            [ 0, -1,  0],
            [-1,  5, -1],
            [ 0, -1,  0]
        ], dtype=np.float32)
        
        # Terapkan filter menggunakan cv2.filter2D
        sharpened = cv2.filter2D(image, -1, kernel)
        
        return sharpened
    
    except Exception as e:
        print(f"❌ Error saat sharpening: {e}")
        return None


def process_dataset_enhancement() -> None:
    """
    Memproses seluruh gambar dataset dengan enhancement techniques.
    
    Fungsi ini:
    1. Membaca semua gambar dari dataset/chequered/
    2. Menerapkan tiga enhancement techniques:
       - Histogram Equalization
       - Brightness Adjustment (+30)
       - Image Sharpening
    3. Menyimpan hasil ke folder output dengan struktur:
       - output/histogram_equalization/
       - output/brightness/
       - output/sharpening/
    
    Output Directory Structure:
        output/
        ├── histogram_equalization/
        │   ├── chequered_0017_histeq.jpg
        │   └── ...
        ├── brightness/
        │   ├── chequered_0017_bright.jpg
        │   └── ...
        └── sharpening/
            ├── chequered_0017_sharp.jpg
            └── ...
    
    Returns:
        None
    
    Example:
        >>> process_dataset_enhancement()
        >>> # Files disimpan di 3 subfolder berbeda
    """
    try:
        # Ambil semua path gambar dari dataset
        image_paths = get_image_paths()
        total_images = len(image_paths)
        
        print(f"\n{'='*70}")
        print(f"MEMPROSES DATASET ENHANCEMENT")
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
                
                # 1. Histogram Equalization
                hist_eq = histogram_equalization(image_rgb)
                if hist_eq is None:
                    print("❌ Gagal histogram equalization")
                    failed += 1
                    continue
                
                # 2. Brightness Adjustment
                brightness = adjust_brightness(image_rgb, value=30)
                if brightness is None:
                    print("❌ Gagal brightness adjustment")
                    failed += 1
                    continue
                
                # 3. Image Sharpening
                sharpened = sharpen_image(image_rgb)
                if sharpened is None:
                    print("❌ Gagal sharpening")
                    failed += 1
                    continue
                
                # Simpan hasil histogram equalization
                histeq_filename = f"{filename}_histeq.jpg"
                histeq_success = save_image(
                    hist_eq,
                    histeq_filename,
                    subfolder="histogram_equalization"
                )
                
                # Simpan hasil brightness adjustment
                brightness_filename = f"{filename}_bright.jpg"
                brightness_success = save_image(
                    brightness,
                    brightness_filename,
                    subfolder="brightness"
                )
                
                # Simpan hasil sharpening
                sharp_filename = f"{filename}_sharp.jpg"
                sharp_success = save_image(
                    sharpened,
                    sharp_filename,
                    subfolder="sharpening"
                )
                
                if histeq_success and brightness_success and sharp_success:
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
        print(f"RINGKASAN ENHANCEMENT")
        print(f"Berhasil: {successful}/{total_images}")
        print(f"Gagal: {failed}/{total_images}")
        print(f"Output disimpan ke:")
        print(f"  • output/histogram_equalization/")
        print(f"  • output/brightness/")
        print(f"  • output/sharpening/")
        print(f"{'='*70}\n")
    
    except Exception as e:
        print(f"❌ Error saat memproses dataset: {e}")


# Placeholder functions (untuk kompatibilitas)
def contrast_adjustment(image, contrast_value):
    """Placeholder untuk contrast_adjustment."""
    pass


def color_correction(image):
    """Placeholder untuk color_correction."""
    pass
