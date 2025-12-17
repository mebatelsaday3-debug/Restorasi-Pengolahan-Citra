import cv2
import numpy as np

def salt_and_pepper_noise(image, intensity):
    noisy = image.copy()
    rows, cols = image.shape[:2]

    total_pixels = rows * cols
    # 50% salt, 50% pepper
    num_salt = int(total_pixels * intensity / 2)
    num_pepper = int(total_pixels * intensity / 2)
    
    # ---------------------- SALT ----------------------
    for _ in range(num_salt):
        y = np.random.randint(0, rows)
        x = np.random.randint(0, cols)

        if image.ndim == 2:  # grayscale
            noisy[y, x] = 255
        else:  # RGB
            channel = np.random.randint(0, 3)  # pilih channel 0=R, 1=G, 2=B
            salt_pixel = [0, 0, 0]
            salt_pixel[channel] = 255
            noisy[y, x] = salt_pixel

    # ---------------------- PEPPER ----------------------
    for _ in range(num_pepper):
        y = np.random.randint(0, rows)
        x = np.random.randint(0, cols)

        if image.ndim == 2:
            noisy[y, x] = 0
        else:
            noisy[y, x] = [0, 0, 0]  # hitam

    return noisy


# ------------------- MAIN PROGRAM -------------------

input_path = r"D:\Pengcit\folder\Landscape.jpeg"

img = cv2.imread(input_path)

# Level 1 → 2%
intensity_level1 = 0.02

# Level 2 → 10%
intensity_level2 = 0.10

noisy_lvl1 = salt_and_pepper_noise(img, intensity_level1)
noisy_lvl2 = salt_and_pepper_noise(img, intensity_level2)

# Tampilkan
cv2.imshow("Original", img)
cv2.imshow("Salt & Pepper Level 1 (2%)", noisy_lvl1)
cv2.imshow("Salt & Pepper Level 2 (10%)", noisy_lvl2)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Simpan output
output1 = r"D:\Pengcit\folder\Landscape_SaltandPepper_level1.jpeg"
output2 = r"D:\Pengcit\folder\Landscape_SaltandPepper_level2.jpeg"

cv2.imwrite(output1, noisy_lvl1)
cv2.imwrite(output2, noisy_lvl2)

print("Level 1 saved to:", output1)
print("Level 2 saved to:", output2)
