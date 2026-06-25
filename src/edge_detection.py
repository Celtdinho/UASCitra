"""
Modul Edge Detection - Deteksi Tepi pada Citra
Implementasi: Sobel Edge Detection, Canny Edge Detection
"""

from pathlib import Path
from typing import Tuple, Optional
import cv2
import numpy as np

# Import fungsi dari utils dan preprocessing
import sys
sys.path.insert(0, str(Path(__file__).parent))
from utils import get_image_paths, load_image, save_image
from preprocessing import rgb_to_grayscale


def sobel_edge(image: np.ndarray) -> np.ndarray:
    """
    Mendeteksi tepi citra menggunakan Sobel Edge Detection.
    
    Sobel detector menggunakan operator derivatif yang menghitung
    gradient intensity untuk mendeteksi tepi dalam citra.
    Efektif untuk mendeteksi tepi dengan arah horizontal dan vertikal.
    
    Args:
        image: Citra input dalam format RGB
               Tipe: np.ndarray
    
    Returns:
        np.ndarray: Citra edge detection dengan nilai 0-255
                   Tepi berwarna putih (255), background hitam (0)
    
    Example:
        >>> image = load_image(Path("image.jpg"))
        >>> edges = sobel_edge(image)
        >>> # Output menunjukkan tepi citra
    """
    try:
        # Konversi ke grayscale terlebih dahulu
        gray = rgb_to_grayscale(image)
        
        if gray is None:
            raise ValueError("Gagal mengkonversi ke grayscale")
        
        # Hitung gradient X menggunakan Sobel operator
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        
        # Hitung gradient Y menggunakan Sobel operator
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        # Hitung magnitude dari gradient
        sobel_magnitude = np.sqrt(sobelx**2 + sobely**2)
        
        # Normalisasi ke range 0-255
        sobel_normalized = (sobel_magnitude / sobel_magnitude.max() * 255).astype(np.uint8)
        
        return sobel_normalized
    
    except Exception as e:
        print(f"❌ Error saat Sobel edge detection: {e}")
        return None


def canny_edge(image: np.ndarray, threshold1: int = 100, threshold2: int = 200) -> np.ndarray:
    """
    Mendeteksi tepi citra menggunakan Canny Edge Detection.
    
    Canny detector adalah algoritma multi-stage yang menghasilkan
    tepi yang lebih akurat dan thin. Sangat populer untuk edge detection.
    
    Args:
        image: Citra input dalam format RGB
               Tipe: np.ndarray
        threshold1: Lower threshold untuk hysteresis
                   Tipe: int
                   Default: 100
        threshold2: Upper threshold untuk hysteresis
                   Tipe: int
                   Default: 200
    
    Returns:
        np.ndarray: Citra edge detection dengan nilai 0 atau 255
                   Tepi berwarna putih (255), background hitam (0)
    
    Example:
        >>> image = load_image(Path("image.jpg"))
        >>> edges = canny_edge(image, threshold1=100, threshold2=200)
        >>> # Output menunjukkan tepi yang thin dan jelas
    """
    try:
        # Konversi ke grayscale terlebih dahulu
        gray = rgb_to_grayscale(image)
        
        if gray is None:
            raise ValueError("Gagal mengkonversi ke grayscale")
        
        # Terapkan Canny edge detection
        canny_edges = cv2.Canny(gray, threshold1, threshold2)
        
        return canny_edges
    
    except Exception as e:
        print(f"❌ Error saat Canny edge detection: {e}")
        return None


def count_edge_pixels(image: np.ndarray) -> int:
    """
    Menghitung jumlah piksel putih (tepi) pada hasil edge detection.
    
    Fungsi ini menghitung berapa banyak piksel dengan nilai 255 (putih)
    yang menunjukkan tepi yang terdeteksi.
    
    Args:
        image: Citra edge detection (hasil dari sobel_edge atau canny_edge)
               Tipe: np.ndarray (grayscale, nilai 0-255)
    
    Returns:
        int: Jumlah piksel putih (tepi) dalam citra
    
    Example:
        >>> edges = canny_edge(image)
        >>> edge_count = count_edge_pixels(edges)
        >>> print(f"Jumlah edge pixels: {edge_count}")
    """
    try:
        if image is None:
            return 0
        
        # Hitung jumlah piksel dengan nilai 255 (putih/tepi)
        edge_pixels = np.count_nonzero(image == 255)
        
        return edge_pixels
    
    except Exception as e:
        print(f"❌ Error saat menghitung edge pixels: {e}")
        return 0


def process_dataset_edges() -> None:
    """
    Memproses seluruh gambar dataset dengan edge detection techniques.
    
    Fungsi ini:
    1. Membaca semua gambar dari dataset/chequered/
    2. Menerapkan dua edge detection techniques:
       - Sobel Edge Detection
       - Canny Edge Detection
    3. Menyimpan hasil ke folder output dengan struktur:
       - output/sobel/
       - output/canny/
    4. Menampilkan statistik dalam format tabel:
       Nama File | Edge Pixels (Sobel) | Persentase Sobel | Edge Pixels (Canny) | Persentase Canny
    
    Output Directory Structure:
        output/
        ├── sobel/
        │   ├── chequered_0017_sobel.jpg
        │   └── ...
        └── canny/
            ├── chequered_0017_canny.jpg
            └── ...
    
    Returns:
        None
    
    Example:
        >>> process_dataset_edges()
        >>> # Files disimpan dan statistik ditampilkan
    """
    try:
        # Ambil semua path gambar dari dataset
        image_paths = get_image_paths()
        total_images = len(image_paths)
        
        print(f"\n{'='*100}")
        print(f"MEMPROSES DATASET EDGE DETECTION")
        print(f"Total gambar: {total_images}")
        print(f"{'='*100}\n")
        
        successful = 0
        failed = 0
        stats_data = []
        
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
                
                # Hitung total piksel
                total_pixels = image_rgb.shape[0] * image_rgb.shape[1]
                
                # 1. Sobel Edge Detection
                sobel_edges = sobel_edge(image_rgb)
                if sobel_edges is None:
                    print("❌ Gagal Sobel")
                    failed += 1
                    continue
                
                # 2. Canny Edge Detection
                canny_edges = canny_edge(image_rgb)
                if canny_edges is None:
                    print("❌ Gagal Canny")
                    failed += 1
                    continue
                
                # Hitung edge pixels
                sobel_count = count_edge_pixels(sobel_edges)
                canny_count = count_edge_pixels(canny_edges)
                
                # Hitung persentase
                sobel_percentage = (sobel_count / total_pixels) * 100
                canny_percentage = (canny_count / total_pixels) * 100
                
                # Simpan data statistik
                stats_data.append({
                    'filename': image_path.name,
                    'sobel_count': sobel_count,
                    'sobel_percentage': sobel_percentage,
                    'canny_count': canny_count,
                    'canny_percentage': canny_percentage
                })
                
                # Simpan hasil Sobel
                sobel_filename = f"{filename}_sobel.jpg"
                sobel_success = save_image(
                    sobel_edges,
                    sobel_filename,
                    subfolder="sobel"
                )
                
                # Simpan hasil Canny
                canny_filename = f"{filename}_canny.jpg"
                canny_success = save_image(
                    canny_edges,
                    canny_filename,
                    subfolder="canny"
                )
                
                if sobel_success and canny_success:
                    print("✅ Berhasil")
                    successful += 1
                else:
                    print("❌ Gagal menyimpan")
                    failed += 1
            
            except Exception as e:
                print(f"❌ Error: {e}")
                failed += 1
                continue
        
        # Cetak tabel statistik
        print(f"\n{'='*120}")
        print(f"STATISTIK EDGE DETECTION")
        print(f"{'='*120}")
        print(f"{'Nama File':<30} | {'Sobel Edges':<12} | {'Sobel %':<10} | {'Canny Edges':<12} | {'Canny %':<10}")
        print(f"{'-'*120}")
        
        for stat in stats_data:
            print(f"{stat['filename']:<30} | {stat['sobel_count']:<12} | {stat['sobel_percentage']:<10.2f} | {stat['canny_count']:<12} | {stat['canny_percentage']:<10.2f}")
        
        # Cetak ringkasan
        print(f"\n{'='*100}")
        print(f"RINGKASAN EDGE DETECTION")
        print(f"Berhasil: {successful}/{total_images}")
        print(f"Gagal: {failed}/{total_images}")
        print(f"Output disimpan ke:")
        print(f"  • output/sobel/")
        print(f"  • output/canny/")
        print(f"{'='*100}\n")
    
    except Exception as e:
        print(f"❌ Error saat memproses dataset: {e}")