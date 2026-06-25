"""
GUI Module - Tkinter Interface untuk Pengolahan Citra Digital
Menyediakan interface visual untuk memilih gambar, memilih metode, dan melihat hasil
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk
from pathlib import Path
import sys
import numpy as np
import cv2

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

# Import processing functions
from utils import get_image_paths, load_image, save_image
from preprocessing import rgb_to_grayscale, rgb_to_binary
from enhancement import histogram_equalization, adjust_brightness, sharpen_image
from filtering import mean_filter, median_filter, gaussian_filter
from edge_detection import sobel_edge, canny_edge
from segmentation import threshold_segmentation, kmeans_segmentation


class ImageProcessor:
    """Processor untuk mengeksekusi berbagai metode pengolahan citra."""
    
    def __init__(self):
        """Initialize ImageProcessor."""
        self.methods = {
            'Grayscale': self.process_grayscale,
            'Binary': self.process_binary,
            'Histogram Equalization': self.process_histogram,
            'Brightness': self.process_brightness,
            'Sharpening': self.process_sharpening,
            'Mean Filter': self.process_mean_filter,
            'Median Filter': self.process_median_filter,
            'Gaussian Filter': self.process_gaussian_filter,
            'Sobel': self.process_sobel,
            'Canny': self.process_canny,
            'Threshold Segmentation': self.process_threshold,
            'K-Means Segmentation': self.process_kmeans
        }
    
    def process(self, image: np.ndarray, method: str) -> np.ndarray:
        """
        Proses gambar dengan metode yang dipilih.
        
        Args:
            image: Input image (RGB)
            method: Nama metode yang digunakan
        
        Returns:
            Processed image atau None jika gagal
        """
        if method not in self.methods:
            return None
        
        try:
            return self.methods[method](image)
        except Exception as e:
            print(f"Error processing {method}: {e}")
            return None
    
    @staticmethod
    def process_grayscale(image: np.ndarray) -> np.ndarray:
        """Grayscale conversion."""
        return rgb_to_grayscale(image)
    
    @staticmethod
    def process_binary(image: np.ndarray) -> np.ndarray:
        """Binary thresholding."""
        return rgb_to_binary(image)
    
    @staticmethod
    def process_histogram(image: np.ndarray) -> np.ndarray:
        """Histogram equalization."""
        return histogram_equalization(image)
    
    @staticmethod
    def process_brightness(image: np.ndarray) -> np.ndarray:
        """Brightness adjustment."""
        return adjust_brightness(image, value=30)
    
    @staticmethod
    def process_sharpening(image: np.ndarray) -> np.ndarray:
        """Image sharpening."""
        return sharpen_image(image)
    
    @staticmethod
    def process_mean_filter(image: np.ndarray) -> np.ndarray:
        """Mean filter."""
        return mean_filter(image, kernel_size=(5, 5))
    
    @staticmethod
    def process_median_filter(image: np.ndarray) -> np.ndarray:
        """Median filter."""
        return median_filter(image, kernel_size=5)
    
    @staticmethod
    def process_gaussian_filter(image: np.ndarray) -> np.ndarray:
        """Gaussian filter."""
        return gaussian_filter(image, kernel_size=(5, 5))
    
    @staticmethod
    def process_sobel(image: np.ndarray) -> np.ndarray:
        """Sobel edge detection."""
        return sobel_edge(image)
    
    @staticmethod
    def process_canny(image: np.ndarray) -> np.ndarray:
        """Canny edge detection."""
        return canny_edge(image)
    
    @staticmethod
    def process_threshold(image: np.ndarray) -> np.ndarray:
        """Threshold segmentation."""
        return threshold_segmentation(image)
    
    @staticmethod
    def process_kmeans(image: np.ndarray) -> np.ndarray:
        """K-Means segmentation."""
        return kmeans_segmentation(image, k=3)


class ImageDisplayer:
    """Helper class untuk menampilkan gambar di Tkinter Label."""
    
    @staticmethod
    def cv_to_pil(cv_image: np.ndarray) -> Image.Image:
        """
        Convert OpenCV image to PIL Image.
        
        Args:
            cv_image: OpenCV image (BGR atau Grayscale)
        
        Returns:
            PIL Image
        """
        if cv_image is None:
            return None
        
        # Handle grayscale
        if len(cv_image.shape) == 2:
            pil_image = Image.fromarray(cv_image, mode='L')
        else:
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_image)
        
        return pil_image
    
    @staticmethod
    def resize_image(image: Image.Image, max_width: int = 300, max_height: int = 300) -> Image.Image:
        """
        Resize image untuk display.
        
        Args:
            image: PIL Image
            max_width: Maximum width
            max_height: Maximum height
        
        Returns:
            Resized PIL Image
        """
        image.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
        return image


class ImageProcessingGUI:
    """Tkinter GUI untuk pengolahan citra digital."""
    
    def __init__(self, root):
        """
        Initialize GUI.
        
        Args:
            root: Tkinter root window
        """
        self.root = root
        self.root.title("Pengolahan Citra Digital - Chequered Dataset")
        self.root.geometry("1000x700")
        self.root.resizable(True, True)
        
        # Initialize processor
        self.processor = ImageProcessor()
        self.displayer = ImageDisplayer()
        
        # Get image paths
        self.image_paths = get_image_paths()
        if not self.image_paths:
            messagebox.showerror("Error", "Dataset tidak ditemukan!")
            self.root.destroy()
            return
        
        # Current state
        self.current_image = None
        self.processed_image = None
        self.current_method = None
        
        # Create GUI
        self.create_widgets()
    
    def create_widgets(self):
        """Create all GUI widgets."""
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)
        
        # Control Panel
        control_frame = ttk.LabelFrame(main_frame, text="Kontrol", padding="10")
        control_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        
        # Image Selection
        ttk.Label(control_frame, text="Pilih Gambar:").grid(row=0, column=0, sticky=tk.W, padx=5)
        image_names = [p.name for p in self.image_paths]
        self.image_combo = ttk.Combobox(control_frame, values=image_names, state="readonly", width=30)
        self.image_combo.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=5)
        self.image_combo.current(0)
        self.image_combo.bind("<<ComboboxSelected>>", self.on_image_selected)
        
        # Method Selection
        ttk.Label(control_frame, text="Pilih Metode:").grid(row=0, column=2, sticky=tk.W, padx=5)
        methods = list(self.processor.methods.keys())
        self.method_combo = ttk.Combobox(control_frame, values=methods, state="readonly", width=25)
        self.method_combo.grid(row=0, column=3, sticky=(tk.W, tk.E), padx=5)
        self.method_combo.current(0)
        
        # Buttons Frame
        button_frame = ttk.Frame(main_frame, padding="10")
        button_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E))
        
        # Process Button
        self.process_btn = ttk.Button(button_frame, text="Process", command=self.process_image)
        self.process_btn.pack(side=tk.LEFT, padx=5)
        
        # Save Result Button
        self.save_btn = ttk.Button(button_frame, text="Save Result", command=self.save_result)
        self.save_btn.pack(side=tk.LEFT, padx=5)
        
        # Reset Button
        self.reset_btn = ttk.Button(button_frame, text="Reset", command=self.reset_all)
        self.reset_btn.pack(side=tk.LEFT, padx=5)
        
        # Status Label
        self.status_label = ttk.Label(button_frame, text="Status: Ready", foreground="blue")
        self.status_label.pack(side=tk.RIGHT, padx=5)
        
        # Images Display Frame
        images_frame = ttk.LabelFrame(main_frame, text="Tampilan Gambar", padding="10")
        images_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=10)
        
        # Original Image
        original_frame = ttk.LabelFrame(images_frame, text="Gambar Asli", padding="5")
        original_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        
        self.original_label = tk.Label(original_frame, bg="gray", width=300, height=300)
        self.original_label.pack()
        
        # Processed Image
        processed_frame = ttk.LabelFrame(images_frame, text="Hasil Pemrosesan", padding="5")
        processed_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        
        self.processed_label = tk.Label(processed_frame, bg="gray", width=300, height=300)
        self.processed_label.pack()
        
        # Configure image frame grid weights
        images_frame.columnconfigure(0, weight=1)
        images_frame.columnconfigure(1, weight=1)
        images_frame.rowconfigure(0, weight=1)
        
        # Load initial image
        self.on_image_selected(None)
    
    def on_image_selected(self, event):
        """Handle image selection."""
        try:
            image_name = self.image_combo.get()
            if not image_name:
                return
            
            # Find and load image
            image_path = None
            for p in self.image_paths:
                if p.name == image_name:
                    image_path = p
                    break
            
            if image_path:
                self.current_image = load_image(image_path)
                self.processed_image = None
                self.display_images()
                self.status_label.config(text=f"Status: Gambar '{image_name}' dimuat", foreground="blue")
        
        except Exception as e:
            messagebox.showerror("Error", f"Gagal membaca gambar: {e}")
            self.status_label.config(text="Status: Error", foreground="red")
    
    def process_image(self):
        """Process current image with selected method."""
        if self.current_image is None:
            messagebox.showwarning("Warning", "Pilih gambar terlebih dahulu!")
            return
        
        try:
            method = self.method_combo.get()
            if not method:
                messagebox.showwarning("Warning", "Pilih metode terlebih dahulu!")
                return
            
            self.status_label.config(text=f"Status: Memproses dengan {method}...", foreground="orange")
            self.root.update()
            
            # Process image
            self.processed_image = self.processor.process(self.current_image, method)
            
            if self.processed_image is None:
                messagebox.showerror("Error", f"Gagal memproses dengan metode {method}")
                self.status_label.config(text="Status: Error", foreground="red")
            else:
                self.display_images()
                self.status_label.config(text=f"Status: Berhasil diproses dengan {method}", foreground="green")
        
        except Exception as e:
            messagebox.showerror("Error", f"Error: {e}")
            self.status_label.config(text="Status: Error", foreground="red")
    
    def display_images(self):
        """Display original and processed images."""
        try:
            # Display original
            if self.current_image is not None:
                pil_original = self.displayer.cv_to_pil(self.current_image)
                pil_original = self.displayer.resize_image(pil_original)
                photo_original = ImageTk.PhotoImage(pil_original)
                self.original_label.config(image=photo_original, bg="white")
                self.original_label.image = photo_original
            
            # Display processed
            if self.processed_image is not None:
                pil_processed = self.displayer.cv_to_pil(self.processed_image)
                pil_processed = self.displayer.resize_image(pil_processed)
                photo_processed = ImageTk.PhotoImage(pil_processed)
                self.processed_label.config(image=photo_processed, bg="white")
                self.processed_label.image = photo_processed
        
        except Exception as e:
            print(f"Error displaying images: {e}")
    
    def save_result(self):
        """Save processed image."""
        if self.processed_image is None:
            messagebox.showwarning("Warning", "Tidak ada gambar yang telah diproses!")
            return
        
        try:
            file_path = filedialog.asksaveasfilename(
                defaultextension=".jpg",
                filetypes=[("JPEG files", "*.jpg"), ("PNG files", "*.png"), ("All files", "*.*")]
            )
            
            if file_path:
                # Convert for saving
                if len(self.processed_image.shape) == 2:
                    # Grayscale
                    cv2.imwrite(file_path, self.processed_image)
                else:
                    # BGR
                    cv2.imwrite(file_path, cv2.cvtColor(self.processed_image, cv2.COLOR_RGB2BGR))
                
                messagebox.showinfo("Success", f"Gambar tersimpan: {file_path}")
                self.status_label.config(text="Status: Gambar tersimpan", foreground="green")
        
        except Exception as e:
            messagebox.showerror("Error", f"Gagal menyimpan: {e}")
            self.status_label.config(text="Status: Error", foreground="red")
    
    def reset_all(self):
        """Reset all to initial state."""
        self.current_image = None
        self.processed_image = None
        self.method_combo.current(0)
        self.original_label.config(image='', bg="gray")
        self.processed_label.config(image='', bg="gray")
        self.status_label.config(text="Status: Reset", foreground="blue")
        self.on_image_selected(None)


def main():
    """Main entry point untuk GUI."""
    root = tk.Tk()
    gui = ImageProcessingGUI(root)
    root.mainloop()


if __name__ == '__main__':
    main()