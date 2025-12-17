import cv2
import numpy as np

def add_gaussian_noise_manual(image, mean, sigma):
    
    noise = np.random.normal(mean, sigma, image.shape)

    # Add noise to image manually
    noisy = image.astype(np.float32) + noise

    # Clamp to valid range
    noisy = np.clip(noisy, 0, 255)

    return noisy.astype(np.uint8)


# ================================================================
#                     PROGRAM UTAMA
# ================================================================

# Path input (samakan format dengan program salt & pepper sebelumnya)
input_path = r"D:\Pengcit\folder\Potrait_grayscale.jpeg"      # ubah sesuai kebutuhan
output_lvl1 = r"D:\Pengcit\folder\Potrait_grayscale_Gaussian_Level1.jpeg"
output_lvl2 = r"D:\Pengcit\folder\Potrait_grayscale_Gaussian_Level2.jpeg"

# Load image (RGB atau grayscale otomatis)
image = cv2.imread(input_path)
if image is None:
    raise ValueError("Gambar tidak ditemukan, cek kembali path-nya!")

# Gaussian noise parameters (LEVEL 1)
mean_1 = 0
sigma_1 = 15  # Level 1 (standar ringan)

# Gaussian noise parameters (LEVEL 2)
mean_2 = 0
sigma_2 = 30  # Level 2 (lebih berat → sekitar 2× level 1)


# ============================
# Generate NOISE LEVEL 1
# ============================
noisy_lvl1 = add_gaussian_noise_manual(image, mean_1, sigma_1)
cv2.imwrite(output_lvl1, noisy_lvl1)

# ============================
# Generate NOISE LEVEL 2
# ============================
noisy_lvl2 = add_gaussian_noise_manual(image, mean_2, sigma_2)
cv2.imwrite(output_lvl2, noisy_lvl2)

print("Gaussian noise (dua level) berhasil dibuat!")
print("Saved as:")
print("-", output_lvl1)
print("-", output_lvl2)
