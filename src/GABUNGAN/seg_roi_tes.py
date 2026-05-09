import cv2
import numpy as np
from ultralytics import YOLO

VIDEO_PATH      = r"../../data/testing2.mp4"

MODEL_SEG_PATH  = r"../../models/road/road-best.pt"   
MODEL_DET_PATH  = r"../../models/vehicle/car-best.pt"   

RESIZE = (960, 540) 
ALPHA  = 0.3
COLOR  = (0, 255, 0)  

CONF_SEG = 0.3        
CONF_DET = 0.4      

CLASS_FILTER = None

seg_model = YOLO(MODEL_SEG_PATH) 
det_model = YOLO(MODEL_DET_PATH)

seg_model.to("cuda")
det_model.to("cuda")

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

    # Simpan dua versi:
    # - frame_det : buat deteksi (apa adanya)
    # - frame_vis : buat tampilan (overlay + bbox)
    frame_det = frame.copy()
    frame_vis = frame.copy()

    # ================== 1. SEGMENTASI JALAN ==================
    seg_res = seg_model.predict(frame_det, conf=CONF_SEG, imgsz=640, verbose=False)[0]

    # Default: tidak ada ROI
    mask = np.zeros((H, W), dtype=np.uint8)

    if seg_res.masks is not None:
        data = seg_res.masks.data.cpu().numpy()  # (N, h, w)
        union = (np.sum(data, axis=0) > 0.5).astype(np.uint8)

        # resize mask ke ukuran frame
        mask = cv2.resize(union, (W, H), interpolation=cv2.INTER_NEAREST)

    # Tampilkan mask biner (buat cek ROI)
    cv2.imshow("Mask Jalan (Biner)", (mask * 255).astype(np.uint8))

    # ================== 2. OVERLAY MASK KE FRAME_VIS ==================
    if np.any(mask == 1):
        color_layer = np.zeros_like(frame_vis)
        color_layer[:] = COLOR
        blended = cv2.addWeighted(frame_vis, 1.0, color_layer, ALPHA, 0.0)
        frame_vis[mask == 1] = blended[mask == 1]

    # ================== 3. DETEKSI KENDARAAN (TANPA DI-ROI-KAN) ==================
    det_res = det_model.predict(frame_det, conf=CONF_DET, imgsz=640, verbose=False)[0]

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

            # titik tengah bbox
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            # safety check coordinate
            if cx < 0 or cx >= W or cy < 0 or cy >= H:
                continue

            # ====== FILTER PAKAI ROI (MASK) ======
            # hanya gambar kalau center bbox berada di area jalan
            if mask[cy, cx] == 0:
                continue

            # gambar bbox + label di frame_vis
            if CLASS_FILTER is not None:
                class_name = CLASS_FILTER.get(cls_int, cls_int)
                label = f"{class_name} {c:.2f}"
            else:
                label = f"{cls_int}:{c:.2f}"

            cv2.rectangle(frame_vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.circle(frame_vis, (cx, cy), 3, (255, 255, 255), -1)
            cv2.putText(frame_vis, label, (x1, max(0, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # ================== 4. TAMPILKAN HASIL ==================
    cv2.imshow("Segmentasi Jalan + Deteksi Dalam ROI", frame_vis)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
