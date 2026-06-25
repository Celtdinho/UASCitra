"""
Modul Utility - Fungsi Pembantu dan Konfigurasi Umum
Implementasi untuk Pengolahan Citra Digital UAS
"""

from pathlib import Path
from typing import List, Optional, Tuple, Dict
import cv2
import numpy as np
import matplotlib.pyplot as plt


# Konfigurasi Path
PROJECT_ROOT = Path(__file__).parent.parent
DATASET_PATH = PROJECT_ROOT / "dataset" / "chequered"
OUTPUT_PATH = PROJECT_ROOT / "output"


def get_image_paths(dataset_dir: Optional[Path] = None) -> List[Path]:
    """
    Mengambil seluruh path file gambar (jpg, jpeg, png) dari folder dataset.
    
    Menggunakan pathlib untuk cross-platform compatibility dan untuk
    mendapatkan semua format gambar yang didukung.
    
    Args:
        dataset_dir: Path ke direktori dataset. Jika None, menggunakan DATASET_PATH.
                    Tipe: Optional[Path]
    
    Returns:
        List[Path]: List berisi path ke semua file gambar yang ditemukan,
                   diurutkan secara alfabetis.
    
    Raises:
        FileNotFoundError: Jika direktori dataset tidak ditemukan.
    
    Example:
        >>> image_paths = get_image_paths()
        >>> print(len(image_paths))  # Jumlah gambar
        120
    """
    if dataset_dir is None:
        dataset_dir = DATASET_PATH
    
    dataset_path = Path(dataset_dir)
    
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset directory tidak ditemukan: {dataset_path}"
        )
    
    # Mencari file dengan ekstensi jpg, jpeg, dan png
    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(dataset_path.glob(ext))
    
    # Menghapus duplikat dan mengurutkan
    image_files = sorted(set(image_files))
    
    if not image_files:
        raise FileNotFoundError(
            f"Tidak ada gambar ditemukan di: {dataset_path}"
        )
    
    return image_files


def load_image(image_path: Path) -> Optional[np.ndarray]:
    """
    Membaca gambar dari file menggunakan OpenCV dan mengkonversi BGR ke RGB.
    
    OpenCV membaca gambar dalam format BGR, fungsi ini mengkonversi ke RGB
    agar kompatibel dengan matplotlib dan analisis visual yang umum.
    
    Args:
        image_path: Path ke file gambar yang akan dibaca.
                   Tipe: Path (dari pathlib)
    
    Returns:
        Optional[np.ndarray]: Array gambar dalam format RGB dengan shape (height, width, 3).
                             Mengembalikan None jika terjadi error saat membaca file.
    
    Example:
        >>> image = load_image(Path("dataset/chequered/image.jpg"))
        >>> print(image.shape)  # (480, 640, 3)
    """
    try:
        # Membaca gambar dalam format BGR
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        
        # Cek apakah gambar berhasil dibaca
        if image_bgr is None:
            raise ValueError(f"Tidak dapat membaca gambar: {image_path}")
        
        # Konversi BGR ke RGB
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        
        return image_rgb
    
    except FileNotFoundError:
        print(f"❌ File tidak ditemukan: {image_path}")
        return None
    except ValueError as e:
        print(f"❌ Error pembacaan gambar: {e}")
        return None
    except Exception as e:
        print(f"❌ Error tidak terduga saat membaca {image_path}: {e}")
        return None


def save_image(
    image: np.ndarray,
    output_filename: str,
    output_dir: Optional[Path] = None,
    subfolder: Optional[str] = None
) -> bool:
    """
    Menyimpan gambar hasil pengolahan ke folder output.
    
    Fungsi secara otomatis membuat folder output dan subfolder jika belum ada.
    Gambar disimpan dalam format BGR (asli OpenCV) untuk konsistensi.
    
    Args:
        image: Array gambar yang akan disimpan.
              Tipe: np.ndarray
        output_filename: Nama file output (dengan ekstensi, misal: "result.jpg").
                        Tipe: str
        output_dir: Path ke direktori output. Jika None, menggunakan OUTPUT_PATH.
                   Tipe: Optional[Path]
        subfolder: Subfolder di dalam output_dir (misal: "preprocessing").
                  Jika None, gambar disimpan langsung di output_dir.
                  Tipe: Optional[str]
    
    Returns:
        bool: True jika penyimpanan berhasil, False jika gagal.
    
    Example:
        >>> image = cv2.imread("input.jpg")
        >>> success = save_image(image, "processed.jpg", subfolder="enhancement")
        >>> print(success)  # True
    """
    try:
        if output_dir is None:
            output_dir = OUTPUT_PATH
        
        output_path = Path(output_dir)
        
        # Tambahkan subfolder jika diberikan
        if subfolder:
            output_path = output_path / subfolder
        
        # Buat folder jika belum ada
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Tentukan path lengkap file
        file_path = output_path / output_filename
        
        # Jika gambar RGB, konversi kembali ke BGR untuk penyimpanan OpenCV
        if len(image.shape) == 3 and image.shape[2] == 3:
            # Cek apakah masih RGB (range 0-255 biasanya)
            image_to_save = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            image_to_save = image
        
        # Simpan gambar
        success = cv2.imwrite(str(file_path), image_to_save)
        
        if success:
            print(f"✅ Gambar disimpan: {file_path}")
            return True
        else:
            print(f"❌ Gagal menyimpan gambar: {file_path}")
            return False
    
    except Exception as e:
        print(f"❌ Error saat menyimpan gambar: {e}")
        return False


def show_comparison(
    original: np.ndarray,
    processed: np.ndarray,
    title: str = "Perbandingan: Original vs Hasil Pengolahan",
    figsize: Tuple[int, int] = (12, 5)
) -> None:
    """
    Menampilkan perbandingan gambar original dan hasil pengolahan secara side-by-side.
    
    Menggunakan matplotlib untuk menampilkan dua gambar dalam satu figure
    dengan layout horizontal agar mudah dibandingkan.
    
    Args:
        original: Gambar original dalam format RGB.
                 Tipe: np.ndarray
        processed: Gambar hasil pengolahan (bisa RGB atau grayscale).
                  Tipe: np.ndarray
        title: Judul figure yang akan ditampilkan.
              Tipe: str
              Default: "Perbandingan: Original vs Hasil Pengolahan"
        figsize: Ukuran figure dalam format (width, height) dalam inch.
                Tipe: Tuple[int, int]
                Default: (12, 5)
    
    Returns:
        None: Fungsi menampilkan gambar secara langsung.
    
    Example:
        >>> original_img = load_image(Path("image.jpg"))
        >>> processed_img = cv2.cvtColor(original_img, cv2.COLOR_RGB2GRAY)
        >>> show_comparison(original_img, processed_img, "Grayscale Conversion")
    """
    try:
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Tampilkan gambar original
        axes[0].imshow(original)
        axes[0].set_title("Original", fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # Tampilkan gambar hasil pengolahan
        # Jika grayscale, gunakan colormap 'gray'
        if len(processed.shape) == 2:
            axes[1].imshow(processed, cmap='gray')
        else:
            axes[1].imshow(processed)
        axes[1].set_title("Hasil Pengolahan", fontsize=12, fontweight='bold')
        axes[1].axis('off')
        
        fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.show()
    
    except Exception as e:
        print(f"❌ Error saat menampilkan perbandingan gambar: {e}")


def get_image_info(image: np.ndarray) -> Dict[str, any]:
    """
    Mendapatkan informasi detail tentang gambar.
    
    Args:
        image: Array gambar yang akan dianalisis.
              Tipe: np.ndarray
    
    Returns:
        Dict[str, any]: Dictionary berisi informasi gambar:
                       - shape: Dimensi gambar
                       - dtype: Tipe data pixel
                       - height: Tinggi gambar (pixel)
                       - width: Lebar gambar (pixel)
                       - channels: Jumlah channel (1 untuk grayscale, 3 untuk RGB)
                       - size_bytes: Ukuran memory gambar
    
    Example:
        >>> info = get_image_info(image)
        >>> print(info['width'], info['height'])
    """
    info = {
        "shape": image.shape,
        "dtype": str(image.dtype),
        "height": image.shape[0],
        "width": image.shape[1],
        "channels": image.shape[2] if len(image.shape) > 2 else 1,
        "size_bytes": image.nbytes,
    }
    return info


# Backward compatibility functions untuk main.py
def get_image_files(dataset_dir: Optional[Path] = None, extension: str = ".jpg") -> List[Path]:
    """
    Fungsi backward compatibility untuk main.py.
    Wrapper untuk get_image_paths().
    
    Args:
        dataset_dir: Path ke direktori dataset
        extension: Parameter ini diabaikan, semua format gambar akan diambil
    
    Returns:
        List[Path]: List path gambar
    """
    return get_image_paths(dataset_dir)


def ensure_output_directory() -> None:
    """
    Memastikan folder output ada.
    Fungsi backward compatibility untuk main.py.
    """
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
