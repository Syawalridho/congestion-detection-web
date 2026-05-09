import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

img_path = "ref_frame.png"      
csv_path = "detections.csv" 
cell_size = 20                 # Ukuran grid heatmap (piksel)
alpha = 0.6                    # Transparansi overlay

img = cv2.imread(img_path)
if img is None:
    raise SystemExit("Gambar tidak ditemukan!")
H, W = img.shape[:2]
df = pd.read_csv(csv_path)

cols = W // cell_size
rows = H // cell_size
heatmap = np.zeros((rows, cols), dtype=np.float32)

# Masukkan titik deteksi ke grid
for _, row in df.iterrows():
    x, y = int(row['x_center']), int(row['y_center'])
    if 0 <= x < W and 0 <= y < H:
        cx = x // cell_size
        cy = y // cell_size
        heatmap[cy, cx] += 1

heatmap = heatmap / np.max(heatmap)

heatmap_resized = cv2.resize(heatmap, (W, H))
heatmap_color = cv2.applyColorMap(
    (255 * (1 - heatmap_resized)).astype(np.uint8), cv2.COLORMAP_JET
)

overlay = cv2.addWeighted(img, 1 - alpha, heatmap_color, alpha, 0)

plt.figure(figsize=(10, 8))
plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
plt.title("Heatmap Kepadatan Kendaraan")
plt.axis("off")
plt.show()
