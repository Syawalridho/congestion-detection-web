import cv2
import numpy as np
from ultralytics import YOLO

# =========================
# KONFIGURASI
# =========================
VIDEO_PATH = "../../testing2.mp4"
MODEL_PATH = "../../models/vehicle/car-best.pt"

RESIZE_WIDTH = 960
GRID_ROWS = 216
GRID_COLS = 384
CONF_THRES = 0.4

VEHICLE_CLASSES = {0, 1}

OUTPUT_HEATMAP = "heatmap_only.png"
OUTPUT_MASK = "heatmap_mask.png"

# =========================
# LOAD MODEL & VIDEO
# =========================
model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(f"Gagal membuka video: {VIDEO_PATH}")

ret, first_frame = cap.read()
if not ret:
    raise RuntimeError("Gagal membaca frame pertama.")

orig_h, orig_w = first_frame.shape[:2]
scale = RESIZE_WIDTH / orig_w
W = RESIZE_WIDTH
H = int(orig_h * scale)

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

# heatmap grid
heat = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)

cell_w = W / GRID_COLS
cell_h = H / GRID_ROWS

frame_idx = 0

# =========================
# LOOP VIDEO
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_idx += 1
    frame = cv2.resize(frame, (W, H))

    results = model(frame, verbose=False)

    if len(results) > 0 and results[0].boxes is not None:
        boxes = results[0].boxes

        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())

            if cls_id not in VEHICLE_CLASSES:
                continue
            if conf < CONF_THRES:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            # clamp bbox
            x1 = max(0, min(x1, W - 1))
            y1 = max(0, min(y1, H - 1))
            x2 = max(0, min(x2, W - 1))
            y2 = max(0, min(y2, H - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            # bbox -> area grid
            gx1 = max(0, min(int(x1 / cell_w), GRID_COLS - 1))
            gy1 = max(0, min(int(y1 / cell_h), GRID_ROWS - 1))
            gx2 = max(0, min(int(x2 / cell_w), GRID_COLS - 1))
            gy2 = max(0, min(int(y2 / cell_h), GRID_ROWS - 1))

            heat[gy1:gy2 + 1, gx1:gx2 + 1] += 1

    if frame_idx % 50 == 0:
        print(f"Processed frame: {frame_idx}")

cap.release()

# =========================
# BUAT HEATMAP SAJA
# =========================
heat_norm = heat.copy()
if heat_norm.max() > 0:
    heat_norm = heat_norm / heat_norm.max()

# mask area yang pernah terisi
mask_small = (heat_norm > 0).astype(np.uint8) * 255
mask = cv2.resize(mask_small, (W, H), interpolation=cv2.INTER_NEAREST)

# heatmap grayscale
heat_img = (heat_norm * 255).astype(np.uint8)
heat_img = cv2.resize(heat_img, (W, H), interpolation=cv2.INTER_CUBIC)
heat_img = cv2.GaussianBlur(heat_img, (0, 0), sigmaX=9, sigmaY=9)

# heatmap warna
heat_color = cv2.applyColorMap(heat_img, cv2.COLORMAP_JET)

# background hitam
black_bg = np.zeros((H, W, 3), dtype=np.uint8)

# hanya tampilkan area yang punya heat
mask_3ch = cv2.merge([mask, mask, mask])
heatmap_only = np.where(mask_3ch > 0, heat_color, black_bg)

# simpan hasil
cv2.imwrite(OUTPUT_HEATMAP, heatmap_only)
cv2.imwrite(OUTPUT_MASK, mask)

print(f"Heatmap disimpan ke: {OUTPUT_HEATMAP}")
print(f"Mask disimpan ke: {OUTPUT_MASK}")

# tampilkan hasil akhir
cv2.imshow("Heatmap Only", heatmap_only)
cv2.waitKey(0)
cv2.destroyAllWindows()