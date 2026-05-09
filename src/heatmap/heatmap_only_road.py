import cv2
import numpy as np
from ultralytics import YOLO

# =========================
# KONFIGURASI
# =========================
VIDEO_PATH = "../../testing2.mp4"
MODEL_PATH = "../../models/vehicle/car-best.pt"

RESIZE_WIDTH = 960
GRID_ROWS = 216  # ganti 108 atau 36
GRID_COLS = 384  # ganti 192 atau 64
ALPHA = 0.55
CONF_THRES = 0.4

VEHICLE_CLASSES = {0, 1}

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

# =========================
# LOOP VIDEO
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (W, H))
    vis = frame.copy()

    # =========================
    # DETEKSI
    # =========================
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

            # rapikan koordinat bbox
            x1 = max(0, min(x1, W - 1))
            y1 = max(0, min(y1, H - 1))
            x2 = max(0, min(x2, W - 1))
            y2 = max(0, min(y2, H - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            # =========================
            # MAPPING BBOX -> GRID AREA
            # =========================
            gx1 = max(0, min(int(x1 / cell_w), GRID_COLS - 1))
            gy1 = max(0, min(int(y1 / cell_h), GRID_ROWS - 1))
            gx2 = max(0, min(int(x2 / cell_w), GRID_COLS - 1))
            gy2 = max(0, min(int(y2 / cell_h), GRID_ROWS - 1))

            # tambah heat pada semua grid yang tertutup bbox
            heat[gy1:gy2 + 1, gx1:gx2 + 1] += 1

            # gambar bbox
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # =========================
    # HEATMAP
    # =========================
    heat_norm = heat.copy()
    if heat_norm.max() > 0:
        heat_norm = heat_norm / heat_norm.max()

    # mask dari grid yang pernah terisi
    mask_small = (heat_norm > 0).astype(np.uint8) * 255
    mask = cv2.resize(mask_small, (W, H), interpolation=cv2.INTER_NEAREST)

    # ubah heatmap ke citra
    heat_img = (heat_norm * 255).astype(np.uint8)
    heat_img = cv2.resize(heat_img, (W, H), interpolation=cv2.INTER_CUBIC)
    heat_img = cv2.GaussianBlur(heat_img, (0, 0), sigmaX=9, sigmaY=9)

    heat_color = cv2.applyColorMap(heat_img, cv2.COLORMAP_JET)

    # overlay hanya di area yang pernah terisi
    blended = cv2.addWeighted(vis, 1 - ALPHA, heat_color, ALPHA, 0)
    mask_3ch = cv2.merge([mask, mask, mask])
    overlay = np.where(mask_3ch > 0, blended, vis)

    cv2.imshow("Heatmap Kendaraan", overlay)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()