# pip install ultralytics opencv-python
import cv2
import numpy as np
from ultralytics import YOLO

VIDEO_PATH = r"../../data/testing2.mp4"
MODEL_PATH = r"../../models/road/road-best.pt"

RESIZE = (960, 540) 
ALPHA = 0.5       
COLOR = (0, 255, 0)  

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise SystemExit("⚠️ Gagal membuka video!")

print("Mulai segmentasi... Tekan 'q' untuk keluar.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ==== RESIZE FRAME ====
    if RESIZE is not None:
        frame = cv2.resize(frame, RESIZE, interpolation=cv2.INTER_LINEAR)

    H, W = frame.shape[:2]

    # ==== SEGMENTASI ====
    res = model.predict(frame, conf=0.3, imgsz=640, verbose=False)[0]

    if res.masks is not None:
        data = res.masks.data.cpu().numpy()  # (N, h, w)
        union = (np.sum(data, axis=0) > 0.5).astype(np.uint8)
        mask = cv2.resize(union, (W, H), interpolation=cv2.INTER_NEAREST)

        # ==== OVERLAY MASK ====
        color_layer = np.zeros_like(frame)
        color_layer[:] = COLOR
        blended = cv2.addWeighted(frame, 1.0, color_layer, ALPHA, 0.0)
        frame[mask == 1] = blended[mask == 1]

        cv2.imshow("Mask Jalan (Biner)", (mask * 255).astype(np.uint8))

    cv2.imshow("Segmentasi Jalan (Overlay)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
