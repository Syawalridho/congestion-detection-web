# debug_jarak_bbox_1m.py
# pip install ultralytics opencv-python numpy

import cv2
import math
import numpy as np
from ultralytics import YOLO

# ================== KONFIGURASI ==================
VIDEO_PATH       = r"../../data/testing2.mp4"
MODEL_PATH       = r"../../models/vehicle/car-best.pt"

FOV_X_DEG        = 84.0        # FOV horizontal kamera
DRONE_HEIGHT_M   = 80.0        # tinggi drone (meter)
GAP_THRESHOLD_M  = 2.0         # JARAK ANTAR BBOX (meter) -> batas dekat
CONF_THRES       = 0.3
RESIZE_SCALE     = 0.5         # 0.5 = 50%, 1.0 = tanpa resize

# ================== MAPPING KELAS → ANGKA ==================
class_to_number = {
    "car": 0,
    "truck": 0,
    "bus": 0,
    "mobil": 0,
    "motorcycle": 1,
    "motor": 1,
    "bike": 1
}

# ================== FUNGSI BANTU ==================
def bbox_gap_pixels(a, b):
    """
    Jarak minimum antar dua bbox dalam pixel (edge-to-edge).
    a, b: [x1, y1, x2, y2]
    """
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    # jarak di sumbu X (0 kalau overlap)
    dx = max(0, max(ax1, bx1) - min(ax2, bx2))
    # jarak di sumbu Y (0 kalau overlap)
    dy = max(0, max(ay1, by1) - min(ay2, by2))

    return math.hypot(dx, dy)  # sqrt(dx^2 + dy^2)


# ================== PRE-KALKULASI ==================
# lebar area tanah yang tercakup secara horizontal (meter)
GROUND_WIDTH_M = 2.0 * DRONE_HEIGHT_M * math.tan(math.radians(FOV_X_DEG / 2.0))

# ================== LOAD MODEL & VIDEO ==================
model = YOLO(MODEL_PATH)
cap   = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("[ERROR] Gagal membuka video.")
    raise SystemExit

frame_idx = 0

print("[INFO] Mulai debug jarak antar bbox (<=1m). Tekan 'q' untuk keluar.")
print(f"[INFO] Resize scale = {RESIZE_SCALE}")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[INFO] Video selesai.")
        break

    frame_idx += 1

    # ========== RESIZE FRAME ==========
    if RESIZE_SCALE != 1.0:
        frame = cv2.resize(frame, None, fx=RESIZE_SCALE, fy=RESIZE_SCALE)

    h, w = frame.shape[:2]

    # meter per pixel pada resolusi SAAT INI (pakai lebar horizontal)
    meter_per_pixel = GROUND_WIDTH_M / float(w)

    # padding kotak "radius": 0.5 m per sisi (agar overlap ⇔ gap <= 1 m)
    pad_px = int((GAP_THRESHOLD_M / 2.0) / meter_per_pixel)

    # ========== DETEKSI YOLO ==========
    result = model(frame, conf=CONF_THRES)[0]
    annotated = frame.copy()

    if result.boxes is None or len(result.boxes) == 0:
        cv2.imshow("Debug Jarak BBox", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    boxes   = result.boxes.xyxy.cpu().numpy()          # [N,4]
    cls_ids = result.boxes.cls.cpu().numpy().astype(int)
    N       = len(boxes)

    # pusat bbox (kalau mau dipakai lagi nanti)
    centers = []
    for box in boxes:
        x1, y1, x2, y2 = box
        centers.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0))
    centers = np.array(centers)

    print(f"\n[Frame {frame_idx}] Kendaraan terdeteksi: {N}")

    # ========== HITUNG JARAK ANTAR BBOX (DALAM METER) ==========
    neighbor_counts = [0] * N

    for i in range(N):
        for j in range(N):
            if i == j:
                continue

            gap_px = bbox_gap_pixels(boxes[i], boxes[j])
            gap_m  = gap_px * meter_per_pixel

            if gap_m <= GAP_THRESHOLD_M:
                neighbor_counts[i] += 1

        class_name   = model.names[cls_ids[i]].lower()
        label_number = class_to_number.get(class_name, 9)
        print(f"  - Obj {i} kelas '{class_name}' (label {label_number}) "
              f"punya tetangga <= {GAP_THRESHOLD_M}m : {neighbor_counts[i]}")

    # ========== GAMBAR BBOX, LABEL, DAN KOTAK RADIUS 1M ==========
    for i, (box, cls_id) in enumerate(zip(boxes, cls_ids)):
        x1, y1, x2, y2 = map(int, box)
        class_name  = model.names[cls_id].lower()
        label_number = class_to_number.get(class_name, 9)

        # --- BBOX asli (hijau) ---
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0,255,0), 2)

        # LABEL ANGKA (kelas)
        cv2.putText(
            annotated,
            str(label_number),
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0,255,0),
            2,
            cv2.LINE_AA
        )

        # --- KOTAK "RADIUS" ±0.5 m per sisi (kuning) ---
        x1_pad = max(0, x1 - pad_px)
        y1_pad = max(0, y1 - pad_px)
        x2_pad = min(w - 1, x2 + pad_px)
        y2_pad = min(h - 1, y2 + pad_px)

        cv2.rectangle(
            annotated,
            (x1_pad, y1_pad),
            (x2_pad, y2_pad),
            (0,255,255),
            2,
            cv2.LINE_AA
        )

    # ========== INFO GLOBAL DI POJOK KIRI ATAS ==========
    vehicles_close = sum(1 for c in neighbor_counts if c > 0)
    info_text = f"Jarak<= {GAP_THRESHOLD_M}m: {vehicles_close}/{N}"

    # shadow hitam
    cv2.putText(
        annotated,
        info_text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0,0,0),
        3,
        cv2.LINE_AA
    )
    # teks kuning
    cv2.putText(
        annotated,
        info_text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0,255,255),
        2,
        cv2.LINE_AA
    )

    # ========== TAMPILKAN ==========
    cv2.imshow("Debug Jarak BBox", annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
