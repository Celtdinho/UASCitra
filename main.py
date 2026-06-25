"""
Main Script - Orchestrator untuk Pengolahan Citra Digital
Menjalankan seluruh pipeline: preprocessing, enhancement, filtering, edge detection, segmentation
"""

import sys
import time
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

# Import semua process functions
from preprocessing import process_dataset_preprocessing
from enhancement import process_dataset_enhancement
from filtering import process_dataset_filtering
from edge_detection import process_dataset_edges
from segmentation import process_dataset_segmentation
from utils import get_image_paths


def count_output_files() -> int:
    """
    Menghitung total file output di folder output/.
    
    Returns:
        int: Jumlah total file output
    """
    try:
        output_dir = Path('output')
        if not output_dir.exists():
            return 0
        
        # Count all jpg files recursively
        total_files = len(list(output_dir.rglob('*.jpg')))
        return total_files
    
    except Exception as e:
        print(f"❌ Error counting output files: {e}")
        return 0


def get_dataset_info() -> dict:
    """
    Mengambil informasi dataset.
    
    Returns:
        dict: Informasi dataset (jumlah gambar, format, etc)
    """
    try:
        image_paths = get_image_paths()
        
        if not image_paths:
            return {
                'total_images': 0,
                'format': 'N/A'
            }
        
        # Get format dari file pertama
        first_file = image_paths[0]
        file_format = first_file.suffix.upper()
        
        return {
            'total_images': len(image_paths),
            'format': file_format
        }
    
    except Exception as e:
        print(f"❌ Error getting dataset info: {e}")
        return {'total_images': 0, 'format': 'N/A'}


def main():
    """
    Main orchestrator function untuk seluruh pipeline pengolahan citra.
    
    Menjalankan:
    1. Preprocessing (Grayscale, Binary)
    2. Enhancement (Histogram, Brightness, Sharpening)
    3. Filtering (Mean, Median, Gaussian)
    4. Edge Detection (Sobel, Canny)
    5. Segmentation (Threshold, K-Means)
    
    Menampilkan progress, waktu eksekusi, dan ringkasan hasil.
    """
    print("\n" + "="*80)
    print("PENGOLAHAN CITRA DIGITAL - PIPELINE LENGKAP")
    print("="*80)
    
    # Get dataset info
    print("\n📊 INFORMASI DATASET")
    print("-" * 80)
    dataset_info = get_dataset_info()
    total_images = dataset_info['total_images']
    
    if total_images == 0:
        print("❌ Error: Dataset tidak ditemukan atau kosong!")
        return
    
    print(f"Total gambar: {total_images}")
    print(f"Format: {dataset_info['format']}")
    
    # Track timing
    start_time = time.time()
    initial_output_count = count_output_files()
    
    # Define processing steps
    steps = [
        {
            'name': 'Preprocessing',
            'function': process_dataset_preprocessing,
            'description': 'Konversi Grayscale & Binary'
        },
        {
            'name': 'Enhancement',
            'function': process_dataset_enhancement,
            'description': 'Histogram, Brightness, Sharpening'
        },
        {
            'name': 'Filtering',
            'function': process_dataset_filtering,
            'description': 'Mean, Median, Gaussian Filter'
        },
        {
            'name': 'Edge Detection',
            'function': process_dataset_edges,
            'description': 'Sobel & Canny Edge Detection'
        },
        {
            'name': 'Segmentation',
            'function': process_dataset_segmentation,
            'description': 'Threshold & K-Means Segmentation'
        }
    ]
    
    # Run all processing steps
    print("\n" + "="*80)
    print("MENJALANKAN PIPELINE")
    print("="*80 + "\n")
    
    successful_steps = 0
    failed_steps = []
    
    for idx, step in enumerate(steps, 1):
        try:
            print(f"[{idx}/5] {step['name']}...")
            print(f"    ➜ {step['description']}")
            
            # Execute step
            step['function']()
            
            successful_steps += 1
            print(f"    ✅ Selesai\n")
        
        except Exception as e:
            failed_steps.append({
                'name': step['name'],
                'error': str(e)
            })
            print(f"    ❌ Error: {e}\n")
    
    # Calculate execution time
    end_time = time.time()
    execution_time = end_time - start_time
    
    # Count final output files
    final_output_count = count_output_files()
    new_files = final_output_count - initial_output_count
    
    # Display summary
    print("="*80)
    print("RINGKASAN HASIL")
    print("="*80)
    print(f"\n📈 STATISTIK EKSEKUSI:")
    print(f"  • Total proses: 5")
    print(f"  • Berhasil: {successful_steps}/5")
    print(f"  • Gagal: {len(failed_steps)}/5")
    
    if failed_steps:
        print(f"\n  ⚠️  Proses yang gagal:")
        for fail in failed_steps:
            print(f"    - {fail['name']}: {fail['error']}")
    
    print(f"\n⏱️  WAKTU EKSEKUSI:")
    print(f"  • Total waktu: {execution_time:.2f} detik")
    print(f"  • Rata-rata per gambar: {execution_time / total_images:.2f} detik")
    
    print(f"\n🖼️  DATA GAMBAR:")
    print(f"  • Gambar input: {total_images} file")
    print(f"  • File output awal: {initial_output_count}")
    print(f"  • File output akhir: {final_output_count}")
    print(f"  • File baru: {new_files}")
    
    # Expected file calculation
    if successful_steps == 5:
        expected_files = total_images * 11  # 11 techniques total
        print(f"  • File yang diharapkan: {expected_files}")
    
    print(f"\n📁 FOLDER OUTPUT:")
    output_dir = Path('output')
    if output_dir.exists():
        subfolders = [d.name for d in output_dir.iterdir() if d.is_dir()]
        for subfolder in sorted(subfolders):
            file_count = len(list((output_dir / subfolder).glob('*.jpg')))
            print(f"  • {subfolder}: {file_count} file")
    
    # Final status
    print(f"\n{'='*80}")
    if successful_steps == 5 and len(failed_steps) == 0:
        print("✅ PIPELINE SELESAI DENGAN SUKSES!")
    elif successful_steps > 0:
        print(f"⚠️  PIPELINE SELESAI DENGAN SEBAGIAN KESALAHAN ({successful_steps}/5 berhasil)")
    else:
        print("❌ PIPELINE GAGAL - TIDAK ADA PROSES YANG BERHASIL")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ Program dihentikan oleh user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)