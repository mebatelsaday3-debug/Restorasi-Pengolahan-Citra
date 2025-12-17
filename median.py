import cv2
import numpy as np
import os

# ================================================================
#      MEDIAN FILTER MANUAL 3x3 (GRAYSCALE)
# ================================================================
def median_filter_manual_gray(image):
    h, w = image.shape
    k = 3
    pad = k // 2

    padded = np.zeros((h + 2*pad, w + 2*pad), dtype=np.uint8)
    padded[pad:pad+h, pad:pad+w] = image

    filtered = np.zeros_like(image)

    for i in range(h):
        for j in range(w):
            window = padded[i:i+k, j:j+k]

            # Simpan 9 nilai ke list
            values = []
            for a in range(k):
                for b in range(k):
                    values.append(int(window[a, b]))

            # ===============================
            #  SORTING MANUAL (BUBBLE SORT)
            # ===============================
            for x in range(len(values)):
                for y in range(0, len(values)-x-1):
                    if values[y] > values[y+1]:
                        values[y], values[y+1] = values[y+1], values[y]

            # Median (nilai ke-5 dari 9)
            filtered[i, j] = values[4]

    return filtered


# ================================================================
#      MEDIAN FILTER MANUAL 3x3 (RGB)
# ================================================================
def median_filter_manual_rgb(image):
    h, w, c = image.shape
    k = 3
    pad = k // 2

    padded = np.zeros((h + 2*pad, w + 2*pad, c), dtype=np.uint8)
    padded[pad:pad+h, pad:pad+w, :] = image

    filtered = np.zeros_like(image)

    for i in range(h):
        for j in range(w):
            window = padded[i:i+k, j:j+k]

            median_bgr = []

            for ch in range(3):  # B, G, R
                values = []
                for a in range(k):
                    for b in range(k):
                        values.append(int(window[a, b, ch]))

                # Bubble sort manual
                for x in range(len(values)):
                    for y in range(0, len(values)-x-1):
                        if values[y] > values[y+1]:
                            values[y], values[y+1] = values[y+1], values[y]

                median_bgr.append(values[4])

            filtered[i, j] = median_bgr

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
output_dir = r"C:\kulliah\pencit\hasil_median"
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
        result = median_filter_manual_gray(img)
        mode = "Grayscale"
    else:
        result = median_filter_manual_rgb(img)
        mode = "RGB"

    save_path = os.path.join(
        output_dir,
        f"{name}_median_manual_3x3{ext}"
    )

    cv2.imwrite(save_path, result)
    print(f"Saved ({mode}):", save_path)
