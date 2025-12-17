import cv2
import matplotlib.pyplot as plt

# ===== Fungsi MSE manual ===== #
def mse_manual(img1, img2):
    M, N = img1.shape[0], img1.shape[1]
    total_error = 0.0

    # Grayscale
    if len(img1.shape) == 2:
        for x in range(M):
            for y in range(N):
                total_error += (int(img1[x, y]) - int(img2[x, y])) ** 2
        return total_error / (M * N)

    # RGB
    else:
        total_channels = 3
        for x in range(M):
            for y in range(N):
                for c in range(total_channels):
                    total_error += (int(img1[x, y, c]) - int(img2[x, y, c])) ** 2
        return total_error / (M * N * total_channels)

# ===== Path Input ===== #
input_path  = r"D:\Pengcit\folder\Potrait.jpeg"
output_path = r"D:\Pengcit\folder\cobaon.jpeg"

# ===== Membaca Citra ===== #
img_asli = cv2.imread(input_path)
img_filter = cv2.imread(output_path)

# ===== Hitung MSE ===== #
nilai_mse = mse_manual(img_asli, img_filter)

# ===== Konversi BGR → RGB (agar benar saat ditampilkan) ===== #
img_asli_rgb = cv2.cvtColor(img_asli, cv2.COLOR_BGR2RGB)
img_filter_rgb = cv2.cvtColor(img_filter, cv2.COLOR_BGR2RGB)

# ===== Menampilkan Figur Rapi ===== #
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(img_asli_rgb)
plt.title("Citra Asli")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(img_filter_rgb)
plt.title(f"Citra Filter\nMSE = {nilai_mse:.2f}")
plt.axis("off")

plt.tight_layout()
plt.show()
