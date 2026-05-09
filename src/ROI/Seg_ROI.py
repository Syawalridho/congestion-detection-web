# pip install ultralytics opencv-python
import cv2
import numpy as np
from ultralytics import YOLO

# =============== KONFIGURASI ===============
VIDEO_PATH      = r"../../data/testing2.mp4"

MODEL_SEG_PATH  = r"../../models/road/road-best.pt"   # model SEGMENTASI jalan
MODEL_DET_PATH  = r"../../models/vehicle/car-best.pt"     # model DETEKSI kendaraan

RESIZE = (960, 540)   # (W, H) atau None
ALPHA  = 0.5
COLOR  = (0, 255, 0)  # warna overlay jalan (BGR)

CONF_SEG = 0.1        # threshold segmentasi
CONF_DET = 0.1        # threshold deteksi kendaraan

# Kalau mau filter hanya kelas tertentu (pakai index class YOLO deteksi)
# Misal: {2:"car", 5:"bus", 7:"truck"} tergantung label di model kamu
CLASS_FILTER = None
# CLASS_FILTER = {2: "car", 3:"motorcycle", 5:"bus", 7:"truck"}

# =============== LOAD MODEL ===============
seg_model = YOLO(MODEL_SEG_PATH)   # segmentasi jalan
det_model = YOLO(MODEL_DET_PATH)   # deteksi kendaraan

# OPTIONAL: kalau mau paksa GPU
# seg_model.to("cuda")
# det_model.to("cuda")

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise SystemExit("⚠️ Gagal membuka video!")

print("Mulai segmentasi + deteksi dalam ROI... Tekan 'q' untuk keluar.")


while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ==== RESIZE FRAME ====
    if RESIZE is not None:
        frame = cv2.resize(frame, RESIZE, interpolation=cv2.INTER_LINEAR)

    H, W = frame.shape[:2]

    # ================== 1. SEGMENTASI JALAN ==================
    seg_res = seg_model.predict(frame, conf=CONF_SEG, imgsz=640, verbose=False)[0]

    # Default: tidak ada ROI
    mask = np.zeros((H, W), dtype=np.uint8)

    if seg_res.masks is not None:
        # seg_res.masks.data: (N, h, w) -> union semua mask jadi 1 area jalan
        data = seg_res.masks.data.cpu().numpy()  # (N, h, w)
        union = (np.sum(data, axis=0) > 0.5).astype(np.uint8)

        # resize mask ke ukuran frame
        mask = cv2.resize(union, (W, H), interpolation=cv2.INTER_NEAREST)

        # ==== OVERLAY MASK KE FRAME ====
        color_layer = np.zeros_like(frame)
        color_layer[:] = COLOR
        blended = cv2.addWeighted(frame, 1.0, color_layer, ALPHA, 0.0)
        frame[mask == 1] = blended[mask == 1]

        cv2.imshow("Mask Jalan (Biner)", (mask * 255).astype(np.uint8))
    else:
        # kalau tidak ada mask, ya nggak ada ROI (mask semua 0)
        cv2.imshow("Mask Jalan (Biner)", (mask * 255).astype(np.uint8))

    # ================== 2. BUAT FRAME ROI UNTUK DETEKSI ==================
    # Di sini kita nol-kan pixel di luar jalan, supaya YOLO lebih fokus ke area jalan
    roi_frame = frame.copy()
    roi_frame[mask == 0] = 0   # luar mask jadi hitam

    # ================== 3. DETEKSI KENDARAAN DI DALAM ROI ==================
    det_res = det_model.predict(roi_frame, conf=CONF_DET, imgsz=640, verbose=False)[0]

    if det_res.boxes is not None and len(det_res.boxes) > 0:
        xyxy = det_res.boxes.xyxy.cpu().numpy()   # (N, 4)
        conf = det_res.boxes.conf.cpu().numpy()   # (N,)
        cls  = det_res.boxes.cls.cpu().numpy()    # (N,)

        for box, c, cl in zip(xyxy, conf, cls):
            cls_int = int(cl)

            # kalau pakai CLASS_FILTER, skip kelas lain
            if CLASS_FILTER is not None and cls_int not in CLASS_FILTER:
                continue

            x1, y1, x2, y2 = box.astype(int)

            # hitung titik tengah bbox
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            # CEK: apakah center bbox berada di dalam ROI (jalan)?
            # kalau mask[cy, cx] == 1, artinya di area jalan
            if cy < 0 or cy >= H or cx < 0 or cx >= W:
                continue  # safety check, di luar frame
            if mask[cy, cx] == 0:
                continue  # center tidak di jalan -> skip

            # gambar bbox + label di frame utama (yang sudah di-overlay jalan)
            label = f"{cls_int}:{c:.2f}"
            if CLASS_FILTER is not None:
                label = f"{CLASS_FILTER.get(cls_int, cls_int)} {c:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.circle(frame, (cx, cy), 3, (255, 255, 255), -1)
            cv2.putText(frame, label, (x1, max(0, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # ================== 4. TAMPILKAN HASIL ==================
    cv2.imshow("Segmentasi Jalan + Deteksi Dalam ROI", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
