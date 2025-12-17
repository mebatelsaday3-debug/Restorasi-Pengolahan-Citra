import cv2
import numpy as np
import os

# ================================================================
#            FUNGSI MIN FILTER MANUAL 3x3 (GRAYSCALE)
# ================================================================
def min_filter_manual_gray(image):
    h, w = image.shape
    k = 3
    pad = k // 2

    # Padding
    padded = np.zeros((h + 2*pad, w + 2*pad), dtype=np.uint8)
    padded[pad:pad+h, pad:pad+w] = image

    filtered = np.zeros_like(image)

    for i in range(h):
        for j in range(w):
            window = padded[i:i+k, j:j+k]

            # Inisialisasi nilai minimum
            nilai_min = 255

            for a in range(k):
                for b in range(k):
                    if window[a, b] < nilai_min:
                        nilai_min = window[a, b]

            filtered[i, j] = nilai_min

    return filtered


# ================================================================
#            FUNGSI MIN FILTER MANUAL 3x3 (RGB)
# ================================================================
def min_filter_manual_rgb(image):
    h, w, c = image.shape
    k = 3
    pad = k // 2

    padded = np.zeros((h + 2*pad, w + 2*pad, c), dtype=np.uint8)
    padded[pad:pad+h, pad:pad+w, :] = image

    filtered = np.zeros_like(image)

    for i in range(h):
        for j in range(w):
            window = padded[i:i+k, j:j+k]

            min_r = 255
            min_g = 255
            min_b = 255

            for a in range(k):
                for b in range(k):
                    pixel = window[a, b]  # [B, G, R]

                    if pixel[2] < min_r:
                        min_r = pixel[2]
                    if pixel[1] < min_g:
                        min_g = pixel[1]
                    if pixel[0] < min_b:
                        min_b = pixel[0]

            filtered[i, j] = [min_b, min_g, min_r]

    return filtered


# ================================================================
#                DAFTAR PATH GAMBAR
# ================================================================
image_paths = [
    r"C:\kulliah\pencit\citra_rusak\Potrait_grayscale_Salt&Papper_Level1.jpeg",
    r"C:\kulliah\pencit\citra_rusak\Potrait_grayscale_Salt&Papper_Level2.jpeg",
    r"C:\kulliah\pencit\citra_rusak\Potrait_Salt&Papper_Level1.jpeg",
    r"C:\kulliah\pencit\citra_rusak\Potrait_Salt&Papper_Level2.jpeg",
    r"C:\kulliah\pencit\citra_rusak\Landscape_Gaussian_Level1.jpeg",
    r"C:\kulliah\pencit\citra_rusak\Landscape_Gaussian_Level2.jpeg",
    r"C:\kulliah\pencit\citra_rusak\Landscape_grayscale_Gaussian_Level1.jpeg",
    r"C:\kulliah\pencit\citra_rusak\Landscape_grayscale_Gaussian_Level2.jpeg",
    r"C:\kulliah\pencit\citra_rusak\Landscape_grayscale_Salt&Pepper_Level1.jpeg",
    r"C:\kulliah\pencit\citra_rusak\Landscape_grayscale_Salt&Pepper_Level2.jpeg",
    r"C:\kulliah\pencit\citra_rusak\Landscape_Salt&Pepper_Level1.jpeg",
    r"C:\kulliah\pencit\citra_rusak\Landscape_Salt&Pepper_Level2.jpeg",
    r"C:\kulliah\pencit\citra_rusak\Landscape_SaltandPepper_level1[1].jpg",
    r"C:\kulliah\pencit\citra_rusak\Landscape_SaltandPepper_level2[1].jpg",
    r"C:\kulliah\pencit\citra_rusak\Potrait_Gaussian_Level1.jpeg",
    r"C:\kulliah\pencit\citra_rusak\Potrait_Gaussian_Level2.jpeg",
    r"C:\kulliah\pencit\citra_rusak\Potrait_grayscale_Gaussian_Level1.jpeg",
    r"C:\kulliah\pencit\citra_rusak\Potrait_grayscale_Gaussian_Level2.jpeg"
]

# Folder output
output_dir = r"C:\kulliah\pencit\hasil_min"
os.makedirs(output_dir, exist_ok=True)


# ================================================================
#                    PROSES SEMUA GAMBAR
# ================================================================
for path in image_paths:
    img = cv2.imread(path)

    if img is None:
        print("Gagal membaca:", path)
        continue

    filename = os.path.basename(path)
    name, ext = os.path.splitext(filename)

    # Cek grayscale atau RGB
    if len(img.shape) == 2:
        result = min_filter_manual_gray(img)
    else:
        result = min_filter_manual_rgb(img)

    save_path = os.path.join(output_dir, f"{name}_min_manual_3x3{ext}")
    cv2.imwrite(save_path, result)

    print("Saved:", save_path)
