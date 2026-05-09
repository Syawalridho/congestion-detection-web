import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==== SETUP ====
img_path = "ref_frame.png"      
csv_path = "detections.csv"
cell_size = 20
alpha = 0.6

# ROI: isi dengan koordinat poligon ruas jalan (searah jarum jam)
ROI_POINTS = [
    (4760, 830), (1960, 830), (1960, 1620), (4760, 1620)
]

# ==== LOAD DATA ====
img = cv2.imread(img_path)
if img is None:
    raise SystemExit("Gambar tidak ditemukan!")
H, W = img.shape[:2]
df = pd.read_csv(csv_path)

# ==== BUAT MASK ROI ====
mask = np.zeros((H, W), dtype=np.uint8)
cv2.fillPoly(mask, [np.array(ROI_POINTS, np.int32)], 255)

# ==== BUAT GRID HEATMAP ====
cols = W // cell_size
rows = H // cell_size
heatmap = np.zeros((rows, cols), dtype=np.float32)

for _, row in df.iterrows():
    x, y = int(row['x_center']), int(row['y_center'])
    if 0 <= x < W and 0 <= y < H:
        # hanya titik di dalam ROI
        if mask[y, x] > 0:
            cx = x // cell_size
            cy = y // cell_size
            heatmap[cy, cx] += 1

if np.max(heatmap) > 0:
    heatmap = heatmap / np.max(heatmap)

# ==== KONSTRUKSI HEATMAP ====
heatmap_resized = cv2.resize(heatmap, (W, H))
heatmap_color = cv2.applyColorMap(
    (255 * (1 - heatmap_resized)).astype(np.uint8), cv2.COLORMAP_JET
)

# ==== APLIKASIKAN HANYA DI ROI ====
# Buat mask 3 channel untuk blending
mask_3ch = cv2.merge([mask, mask, mask])
overlay = img.copy()
overlay = np.where(mask_3ch == 0, img, cv2.addWeighted(img, 1 - alpha, heatmap_color, alpha, 0))

# ==== TAMPILKAN ====
cv2.polylines(overlay, [np.array(ROI_POINTS, np.int32)], True, (255, 255, 255), 2)
plt.figure(figsize=(10, 8))
plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
plt.title("Heatmap Kepadatan Kendaraan (dalam ROI)")
plt.axis("off")
plt.show()
