import cv2
import math
import numpy as np
from ultralytics import YOLO

# ================== KONFIGURASI ==================
VIDEO_PATH      = r"../../data/testing2.mp4"
MODEL_PATH      = r"../../models/vehicle/car-best.pt"

FOV_X_DEG       = 84.0
DRONE_HEIGHT_M  = 80.0
RADIUS_METERS   = 2.0
CONF_THRES      = 0.3

RESIZE_SCALE    = 0.5 

class_to_number = {
    "car": 0,
    "truck": 0,
    "bus": 0,
    "mobil": 0,
    "motorcycle": 1,
    "motor": 1,
    "bike": 1
}


# ================== FUNGSI KONVERSI ==================
def meter_to_pixel_radius(frame_width, fov_x_deg, height_m, radius_m):
    ground_width_m = 2.0 * height_m * math.tan(math.radians(fov_x_deg / 2.0))
    pixel_size_m   = ground_width_m / frame_width
    radius_px      = radius_m / pixel_size_m
    return radius_px  # kembalikan float, baru skalakan setelah resize


# ================== LOAD MODEL & VIDEO ==================
model = YOLO(MODEL_PATH)
cap   = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("[ERROR] Gagal membuka video.")
    exit()

frame_idx = 0
radius_px_original = None   # dihitung dari resolusi asli video

print("[INFO] Mulai debug radius kemacetan (dengan resize). Tekan 'q' untuk keluar.")
print(f"[INFO] Resize scale = {RESIZE_SCALE}")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[INFO] Video selesai.")
        break

    frame_idx += 1
    h_ori, w_ori = frame.shape[:2]

    # Hitung radius pixel berdasarkan resolusi asli vid
    if radius_px_original is None:
        radius_px_original = meter_to_pixel_radius(
            frame_width=w_ori,
            fov_x_deg=FOV_X_DEG,
            height_m=DRONE_HEIGHT_M,
            radius_m=RADIUS_METERS
        )
        print(f"[INFO] Radius {RADIUS_METERS} m = {radius_px_original:.2f} px (pada resolusi asli)")

    # ================== RESIZE FRAME ==================
    if RESIZE_SCALE != 1.0:
        frame = cv2.resize(frame, None, fx=RESIZE_SCALE, fy=RESIZE_SCALE)

    h, w = frame.shape[:2]

    # Radius harus diskalakan sesuai resize
    radius_px = int(radius_px_original * RESIZE_SCALE)

    # ================== DETEKSI YOLO ==================
    result = model(frame, conf=CONF_THRES)[0]
    annotated = frame.copy()

    if result.boxes is None or len(result.boxes) == 0:
        cv2.imshow("Debug Radius", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    boxes = result.boxes.xyxy.cpu().numpy()
    cls_ids = result.boxes.cls.cpu().numpy().astype(int)

    # hitung pusat bbox
    centers = []
    for box in boxes:
        x1, y1, x2, y2 = box
        centers.append(((x1 + x2) / 2, (y1 + y2) / 2))
    centers = np.array(centers)

    N = len(centers)
    print(f"\n[Frame {frame_idx}] Kendaraan terdeteksi: {N}")

    # ================== HITUNG TETANGGA ==================
    radius_sq = radius_px ** 2

    for i, (box, cls_id, (cx, cy)) in enumerate(zip(boxes, cls_ids, centers)):

        # nama kelas YOLO
        class_name = model.names[cls_id].lower()

        # angka label berdasarkan kelas
        label_number = class_to_number.get(class_name, 9)

        # hitung tetangga di radius
        dx = centers[:, 0] - cx
        dy = centers[:, 1] - cy
        dist_sq = dx * dx + dy * dy
        neighbor_mask = (dist_sq <= radius_sq) & (dist_sq > 0)
        neighbor_count = int(neighbor_mask.sum())

        # Debug ke terminal saja
        print(f"  - Kelas '{class_name}' (label {label_number}) → tetangga = {neighbor_count}")

        # ===== Gambar BBOX =====
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0,255,0), 2)

        # ===== Label angka sesuai kelas =====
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

        # ===== Lingkaran radius =====
        cv2.circle(
            annotated,
            (int(cx), int(cy)),
            radius_px,
            (0,255,255),
            2,
            cv2.LINE_AA
        )

    # ================== TAMPILKAN ==================
    cv2.imshow("Debug Radius", annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
