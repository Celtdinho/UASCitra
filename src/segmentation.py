"""
Modul Segmentation - Segmentasi Citra
Implementasi: Threshold Segmentation, K-Means Segmentation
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


def threshold_segmentation(image: np.ndarray) -> np.ndarray:
    """
    Melakukan segmentasi citra menggunakan Threshold Segmentation.
    
    Threshold segmentation memisahkan citra menjadi region berdasarkan
    nilai intensitas. Menggunakan Otsu's method untuk menentukan threshold
    otomatis yang optimal untuk memisahkan foreground dan background.
    
    Args:
        image: Citra input dalam format RGB
               Tipe: np.ndarray
    
    Returns:
        np.ndarray: Citra hasil segmentasi dengan nilai 0 atau 255
                   Foreground: putih (255), Background: hitam (0)
    
    Example:
        >>> image = load_image(Path("image.jpg"))
        >>> segmented = threshold_segmentation(image)
        >>> # Output menunjukkan segmentasi biner dengan Otsu's method
    """
    try:
        # Konversi ke grayscale terlebih dahulu
        gray = rgb_to_grayscale(image)
        
        if gray is None:
            raise ValueError("Gagal mengkonversi ke grayscale")
        
        # Terapkan threshold segmentation dengan Otsu's method
        # Otsu's method menentukan threshold value secara otomatis
        _, segmented = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        
        return segmented
    
    except Exception as e:
        print(f"❌ Error saat threshold segmentation: {e}")
        return None


def kmeans_segmentation(image: np.ndarray, k: int = 3) -> np.ndarray:
    """
    Melakukan segmentasi citra menggunakan K-Means Clustering.
    
    K-Means segmentation mengelompokkan pixel citra menjadi k cluster
    berdasarkan warna (RGB values). Setiap cluster direpresentasikan
    dengan warna representative (centroid).
    
    Args:
        image: Citra input dalam format RGB
               Tipe: np.ndarray
        k: Jumlah cluster/segmen yang diinginkan
           Tipe: int
           Default: 3
    
    Returns:
        np.ndarray: Citra hasil K-Means segmentation
                   Setiap pixel diganti dengan warna centroid clusternya
    
    Example:
        >>> image = load_image(Path("image.jpg"))
        >>> segmented = kmeans_segmentation(image, k=3)
        >>> # Output menunjukkan image dengan 3 warna utama
    """
    try:
        # Reshape citra menjadi array 2D (pixels x 3 channels)
        pixels = image.reshape((-1, 3))
        pixels = np.float32(pixels)
        
        # Tentukan kriteria dan parameter K-Means
        criteria = (
            cv2.KMEANS_RANDOM_CENTERS,
            100,
            0.2
        )
        
        # Terapkan K-Means clustering
        _, labels, centers = cv2.kmeans(
            pixels,
            k,
            None,
            criteria,
            attempts=10,
            flags=cv2.KMEANS_RANDOM_CENTERS
        )
        
        # Convert centers ke uint8
        centers = np.uint8(centers)
        
        # Map setiap pixel ke centroid warnanya
        segmented_pixels = centers[labels.flatten()]
        
        # Reshape kembali ke bentuk citra asli
        segmented_image = segmented_pixels.reshape(image.shape)
        
        return segmented_image
    
    except Exception as e:
        print(f"❌ Error saat K-Means segmentation: {e}")
        return None


def process_dataset_segmentation() -> None:
    """
    Memproses seluruh gambar dataset dengan segmentation techniques.
    
    Fungsi ini:
    1. Membaca semua gambar dari dataset/chequered/
    2. Menerapkan dua segmentation techniques:
       - Threshold Segmentation (biner)
       - K-Means Segmentation (3 cluster)
    3. Menyimpan hasil ke folder output dengan struktur:
       - output/threshold_segmentation/
       - output/kmeans_segmentation/
    
    Output Directory Structure:
        output/
        ├── threshold_segmentation/
        │   ├── chequered_0017_threshold.jpg
        │   └── ...
        └── kmeans_segmentation/
            ├── chequered_0017_kmeans.jpg
            └── ...
    
    Returns:
        None
    
    Example:
        >>> process_dataset_segmentation()
        >>> # Files disimpan ke 2 subfolder berbeda
    """
    try:
        # Ambil semua path gambar dari dataset
        image_paths = get_image_paths()
        total_images = len(image_paths)
        
        print(f"\n{'='*70}")
        print(f"MEMPROSES DATASET SEGMENTATION")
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
                
                # 1. Threshold Segmentation
                threshold_seg = threshold_segmentation(image_rgb)
                if threshold_seg is None:
                    print("❌ Gagal threshold segmentation")
                    failed += 1
                    continue
                
                # 2. K-Means Segmentation (k=3)
                kmeans_seg = kmeans_segmentation(image_rgb, k=3)
                if kmeans_seg is None:
                    print("❌ Gagal K-Means segmentation")
                    failed += 1
                    continue
                
                # Simpan hasil threshold segmentation
                threshold_filename = f"{filename}_threshold.jpg"
                threshold_success = save_image(
                    threshold_seg,
                    threshold_filename,
                    subfolder="threshold_segmentation"
                )
                
                # Simpan hasil K-Means segmentation
                kmeans_filename = f"{filename}_kmeans.jpg"
                kmeans_success = save_image(
                    kmeans_seg,
                    kmeans_filename,
                    subfolder="kmeans_segmentation"
                )
                
                if threshold_success and kmeans_success:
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
        print(f"RINGKASAN SEGMENTATION")
        print(f"Berhasil: {successful}/{total_images}")
        print(f"Gagal: {failed}/{total_images}")
        print(f"Output disimpan ke:")
        print(f"  • output/threshold_segmentation/")
        print(f"  • output/kmeans_segmentation/")
        print(f"{'='*70}\n")
    
    except Exception as e:
        print(f"❌ Error saat memproses dataset: {e}")