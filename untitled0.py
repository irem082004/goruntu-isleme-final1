import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

class FullImageProcessor:
    def __init__(self, root):
        self.root = root
        self.root.title("Görüntü İşleme Final Projesi - Manuel Implementasyon")
        self.root.geometry("1280x800")
        
        self.original_np = None
        self.processed_np = None
        self.second_img_np = None

        # Arayüz Düzeni
        self.sidebar = tk.Frame(root, width=250, bg="#2c3e50")
        self.sidebar.pack(side="left", fill="y")
        
        self.canvas_frame = tk.Frame(root, bg="#ecf0f1")
        self.canvas_frame.pack(side="right", expand=True, fill="both")
        
        self.img_label = tk.Label(self.canvas_frame, text="Resim Yükleyin", bg="#ecf0f1")
        self.img_label.pack(expand=True)

        # Butonlar
        self.add_btn("Resim Yükle", self.load_image, "#27ae60")
        self.add_btn("2. Resmi Yükle (Aritmetik)", self.load_second_image, "#27ae60")
        self.add_btn("Gri Dönüşüm", self.to_gray)
        self.add_btn("Binary Dönüşüm", self.to_binary)
        self.add_btn("Görüntü Döndür (90°)", self.rotate_manual)
        self.add_btn("Görüntü Kırp", self.crop_manual)
        self.add_btn("Zoom In (Yakınlaştır)", self.zoom_manual)
        self.add_btn("Histogram Germe", self.hist_stretch)
        self.add_btn("Kontrast Azalt", self.reduce_contrast)
        self.add_btn("Çarpma İşlemi", self.arithmetic_mul)
        self.add_btn("Çıkarma İşlemi", self.arithmetic_sub)
        self.add_btn("Çift Eşikleme", self.double_threshold)
        self.add_btn("Kenar Bulma (Manuel Sobel)", self.sobel_manual)
        self.add_btn("Salt&Pepper Gürültü", self.add_salt_pepper)
        self.add_btn("Mean Filtre", self.mean_filter)
        self.add_btn("Median Filtre", self.median_filter)
        self.add_btn("Motion Blur (Manuel)", self.motion_blur_manual)
        self.add_btn("Aşınma (Erosion)", self.erosion_manual)
        self.add_btn("Genişleme (Dilation)", self.dilation_manual)
        self.add_btn("Sıfırla", self.reset, "#c0392b")

    def add_btn(self, text, cmd, color="#34495e"):
        tk.Button(self.sidebar, text=text, command=cmd, bg=color, fg="white", width=25).pack(pady=2, padx=10)

    # --- MANUEL BOYUTLANDIRMA (RESIZE YERİNE) ---
    def manual_resize(self, img, target_h, target_w):
        h, w, c = img.shape
        new_img = np.zeros((target_h, target_w, c), dtype=np.uint8)
        for i in range(target_h):
            for j in range(target_w):
                # En yakın komşu mantığıyla boyutlandırma
                new_img[i, j] = img[int(i * h / target_h), int(j * w / target_w)]
        return new_img

    def load_image(self):
        path = filedialog.askopenfilename()
        if path:
            # imread serbest
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            # cvtColor YASAK -> Manuel BGR to RGB
            self.original_np = img[:, :, ::-1].copy()
            self.processed_np = self.original_np.copy()
            self.show()

    def load_second_image(self):
        path = filedialog.askopenfilename()
        if path:
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            # Manuel BGR to RGB
            self.second_img_np = img[:, :, ::-1].copy()
            messagebox.showinfo("Başarılı", "2. Resim yüklendi.")

    def show(self):
        img_pil = Image.fromarray(self.processed_np.astype(np.uint8))
        img_pil.thumbnail((800, 600))
        self.tk_img = ImageTk.PhotoImage(img_pil)
        self.img_label.config(image=self.tk_img, text="")

    def reset(self):
        self.processed_np = self.original_np.copy()
        self.show()

    # --- ALGORİTMALAR (TAMAMEN MANUEL) ---

    def to_gray(self):
        # Renk uzay dönüşümü manuel
        r, g, b = self.processed_np[:,:,0], self.processed_np[:,:,1], self.processed_np[:,:,2]
        gray = (0.299 * r + 0.587 * g + 0.114 * b).astype(np.uint8)
        self.processed_np = np.stack([gray]*3, axis=-1)
        self.show()

    def to_binary(self):
        self.to_gray()
        # threshold yasak -> Manuel numpy ile
        gray_chan = self.processed_np[:,:,0]
        binary = np.where(gray_chan > 127, 255, 0).astype(np.uint8)
        self.processed_np = np.stack([binary]*3, axis=-1)
        self.show()

    def rotate_manual(self):
        # rotate yasak -> Transpoz ve sütun çevirme manuel
        h, w, c = self.processed_np.shape
        new_img = np.zeros((w, h, c), dtype=np.uint8)
        for i in range(h):
            for j in range(w):
                new_img[j, h-1-i] = self.processed_np[i, j]
        self.processed_np = new_img
        self.show()

    def zoom_manual(self):
        h, w, c = self.processed_np.shape
        self.processed_np = self.manual_resize(self.processed_np, h*2, w*2)
        self.show()

    def arithmetic_sub(self):
        if self.second_img_np is not None:
            h, w = self.processed_np.shape[:2]
            # resize yasak -> Manuel resize kullanıldı
            res2 = self.manual_resize(self.second_img_np, h, w)
            self.processed_np = np.clip(self.processed_np.astype(int) - res2.astype(int), 0, 255).astype(np.uint8)
            self.show()

    def arithmetic_mul(self):
        if self.second_img_np is not None:
            h, w = self.processed_np.shape[:2]
            res2 = self.manual_resize(self.second_img_np, h, w)
            self.processed_np = ((self.processed_np / 255.0) * (res2 / 255.0) * 255).astype(np.uint8)
            self.show()

    def sobel_manual(self):
        # Sobel/Canny yasak -> Manuel maske uygulaması
        self.to_gray()
        img = self.processed_np[:,:,0].astype(float)
        h, w = img.shape
        out = np.zeros((h, w))
        
        # Sobel Çekirdekleri
        Kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        Ky = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]])
        
        for i in range(1, h-1):
            for j in range(1, w-1):
                region = img[i-1:i+2, j-1:j+2]
                gx = np.sum(region * Kx)
                gy = np.sum(region * Ky)
                out[i,j] = np.sqrt(gx**2 + gy**2)
        
        out = np.clip(out, 0, 255).astype(np.uint8)
        self.processed_np = np.stack([out]*3, axis=-1)
        self.show()

    def motion_blur_manual(self):
        # filter2D yasak -> Manuel konvolüsyon
        h, w, c = self.processed_np.shape
        size = 9
        out = self.processed_np.copy().astype(float)
        
        for i in range(size, h):
            for j in range(size, w):
                # Çapraz hareket bulanıklığı (Diagonal sum)
                pixel_sum = 0
                for k in range(size):
                    pixel_sum += self.processed_np[i-k, j-k]
                out[i,j] = pixel_sum / size
                
        self.processed_np = out.astype(np.uint8)
        self.show()

    def mean_filter(self):
        img = self.processed_np.astype(float)
        h, w, c = img.shape
        out = np.zeros_like(img)
        for i in range(1, h-1):
            for j in range(1, w-1):
                out[i,j] = np.mean(img[i-1:i+2, j-1:j+2], axis=(0,1))
        self.processed_np = out.astype(np.uint8)
        self.show()

    def erosion_manual(self):
        self.to_binary()
        img = self.processed_np[:,:,0]
        h, w = img.shape
        out = np.zeros_like(img)
        for i in range(1, h-1):
            for j in range(1, w-1):
                out[i,j] = np.min(img[i-1:i+2, j-1:j+2])
        self.processed_np = np.stack([out]*3, axis=-1)
        self.show()

    def dilation_manual(self):
        self.to_binary()
        img = self.processed_np[:,:,0]
        h, w = img.shape
        out = np.zeros_like(img)
        for i in range(1, h-1):
            for j in range(1, w-1):
                out[i,j] = np.max(img[i-1:i+2, j-1:j+2])
        self.processed_np = np.stack([out]*3, axis=-1)
        self.show()
    
    # ... (Diğer manuel fonksiyonlar: hist_stretch, double_threshold vb. zaten manueldi)
    def hist_stretch(self):
        img = self.processed_np.astype(float)
        for c in range(3):
            min_val, max_val = np.min(img[:,:,c]), np.max(img[:,:,c])
            if max_val - min_val > 0:
                img[:,:,c] = (img[:,:,c] - min_val) * (255 / (max_val - min_val))
        self.processed_np = img.astype(np.uint8)
        self.show()

    def double_threshold(self):
        self.to_gray()
        low, high = 50, 200
        img = self.processed_np[:,:,0]
        out = np.zeros_like(img)
        out[img > high] = 255
        out[(img >= low) & (img <= high)] = 127
        self.processed_np = np.stack([out]*3, axis=-1)
        self.show()

    def add_salt_pepper(self):
        prob = 0.05
        rnd = np.random.random(self.processed_np.shape[:2])
        self.processed_np[rnd < (prob/2)] = 0
        self.processed_np[rnd > (1 - prob/2)] = 255
        self.show()

    def median_filter(self):
        img = self.processed_np.copy()
        h, w, c = img.shape
        out = np.zeros_like(img)
        for i in range(1, h-1):
            for j in range(1, w-1):
                for k in range(c):
                    out[i,j,k] = np.sort(img[i-1:i+2, j-1:j+2, k].flatten())[4]
        self.processed_np = out
        self.show()

    def reduce_contrast(self):
        self.processed_np = (self.processed_np.astype(float) * 0.5).astype(np.uint8)
        self.show()

    def crop_manual(self):
        h, w = self.processed_np.shape[:2]
        self.processed_np = self.processed_np[h//4:3*h//4, w//4:3*w//4]
        self.show()

if __name__ == "__main__":
    root = tk.Tk()
    app = FullImageProcessor(root)
    root.mainloop()