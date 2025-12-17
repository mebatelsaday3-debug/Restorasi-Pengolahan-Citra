import cv2
import numpy as np
import os

# ================================================================
#      MEAN FILTER MANUAL 3x3 (GRAYSCALE)
# ================================================================
def mean_filter_manual_gray(image):
    h, w = image.shape
    k = 3
    pad = k // 2

    padded = np.zeros((h + 2*pad, w + 2*pad), dtype=np.uint8)
    padded[pad:pad+h, pad:pad+w] = image

    filtered = np.zeros_like(image)

    for i in range(h):
        for j in range(w):
            window = padded[i:i+k, j:j+k]

            total = 0
            count = 0

            for a in range(k):
                for b in range(k):
                    total += int(window[a, b])
                    count += 1

            filtered[i, j] = total // count   # rata-rata manual

    return filtered


# ================================================================
#      MEAN FILTER MANUAL 3x3 (RGB)
# ================================================================
def mean_filter_manual_rgb(image):
    h, w, c = image.shape
    k = 3
    pad = k // 2

    padded = np.zeros((h + 2*pad, w + 2*pad, c), dtype=np.uint8)
    padded[pad:pad+h, pad:pad+w, :] = image

    filtered = np.zeros_like(image)

    for i in range(h):
        for j in range(w):
            window = padded[i:i+k, j:j+k]

            sum_r = 0
            sum_g = 0
            sum_b = 0
            count = 0

            for a in range(k):
                for b in range(k):
                    pixel = window[a, b]  # [B, G, R]
                    sum_b += int(pixel[0])
                    sum_g += int(pixel[1])
                    sum_r += int(pixel[2])
                    count += 1

            filtered[i, j] = [
                sum_b // count,
                sum_g // count,
                sum_r // count
            ]

    return filtered


# ================================================================
#            DAFTAR PATH GAMBAR (INPUT)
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


# ================================================================
#            FOLDER OUTPUT
# ================================================================
output_dir = r"C:\kulliah\pencit\hasil_mean"
os.makedirs(output_dir, exist_ok=True)


# ================================================================
#                 PROSES SEMUA GAMBAR
# ================================================================
for path in image_paths:
    img = cv2.imread(path)

    if img is None:
        print("Gagal membaca:", path)
        continue

    filename = os.path.basename(path)
    name, ext = os.path.splitext(filename)

    # Deteksi grayscale / RGB
    if len(img.shape) == 2:
        result = mean_filter_manual_gray(img)
        mode = "Grayscale"
    else:
        result = mean_filter_manual_rgb(img)
        mode = "RGB"

    save_path = os.path.join(
        output_dir,
        f"{name}_mean_manual_3x3{ext}"
    )

    cv2.imwrite(save_path, result)
    print(f"Saved ({mode}):", save_path)
