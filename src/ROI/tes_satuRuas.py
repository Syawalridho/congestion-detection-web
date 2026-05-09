import cv2
import numpy as np
from ultralytics import YOLO

VIDEO_PATH = r"../../data/testing2.mp4"
MODEL_PATH = r"../../models/vehicle/car-best.pt"

ROI_POINTS = [
    (60, 330), (1560, 330), (1560, 620), (60, 620) #Atas kiri, Atas kanan, Bawah kanan, Bawah Kiri
]

CONF_THRES = 0.35
SHOW_WINDOW = True

RESIZE_SCALE = 0.4 
FIXED_SIZE = None      #(1280, 720)

model = YOLO(MODEL_PATH)

alias_map = {
    "car": "mobil", "mobil": "mobil", "sedan": "mobil", "truck": "mobil", "bus": "mobil",
    "motorcycle": "motor", "motor": "motor", "bike": "motor", "moped": "motor", "scooter": "motor"
}
def to_label(name: str):
    name = name.lower().strip()
    return alias_map.get(name, None)

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise SystemExit("Gagal membuka video")

ret, frame = cap.read()
if not ret:
    raise SystemExit("Tidak bisa membaca frame pertama")

if FIXED_SIZE is not None:
    frame = cv2.resize(frame, FIXED_SIZE)
elif RESIZE_SCALE != 1.0:
    frame = cv2.resize(frame, None, fx=RESIZE_SCALE, fy=RESIZE_SCALE)

roi_poly = np.array(ROI_POINTS, np.int32)
roi_poly_cv = roi_poly.reshape((-1, 1, 2))

def in_roi(x, y):
    return cv2.pointPolygonTest(roi_poly.astype(np.float32), (float(x), float(y)), False) >= 0

frame_idx = 0
last_print_counts = (-1, -1, -1)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if FIXED_SIZE is not None:
        frame = cv2.resize(frame, FIXED_SIZE)
    elif RESIZE_SCALE != 1.0:
        frame = cv2.resize(frame, None, fx=RESIZE_SCALE, fy=RESIZE_SCALE)

    results = model.predict(source=frame, verbose=False, conf=CONF_THRES)[0]

    count_mobil = 0
    count_motor = 0

    if results.boxes is not None and len(results.boxes) > 0:
        boxes = results.boxes.xyxy.cpu().numpy()
        clss  = results.boxes.cls.cpu().numpy().astype(int)
        confs = results.boxes.conf.cpu().numpy()

        for (x1, y1, x2, y2), ci, cf in zip(boxes, clss, confs):
            cls_name = model.names[int(ci)]
            label = to_label(cls_name)
            if label is None:
                continue

            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            if not in_roi(cx, cy):
                continue

            if label == "mobil":
                count_mobil += 1
                color = (0, 165, 255)
            else:
                count_motor += 1
                color = (255, 0, 0)

            if SHOW_WINDOW:
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.circle(frame, (int(cx), int(cy)), 3, color, -1)
                cv2.putText(frame, f"{label} {cf:.2f}", (int(x1), int(y1)-6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    total = count_mobil + count_motor

    if SHOW_WINDOW:
        overlay = frame.copy()
        cv2.polylines(overlay, [roi_poly_cv], True, (0, 255, 0), 2)
        cv2.putText(overlay, "ROI", (ROI_POINTS[0][0], ROI_POINTS[0][1]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.rectangle(overlay, (10, 10), (320, 100), (0, 0, 0), -1)
        cv2.putText(overlay, f"Jumlah: {total}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(overlay, f"Mobil : {count_mobil}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        cv2.putText(overlay, f"Motor : {count_motor}", (170, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        cv2.imshow("Deteksi & Hitung di ROI", overlay)

    counts_tuple = (total, count_mobil, count_motor)
    if counts_tuple != last_print_counts:
        print(f"Jumlah kendaraan: {total} | Mobil: {count_mobil} | Motor: {count_motor}")
        last_print_counts = counts_tuple

    frame_idx += 1
    if SHOW_WINDOW:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

cap.release()
if SHOW_WINDOW:
    cv2.destroyAllWindows()

print("\n=== Ringkasan frame terakhir di ROI ===")
print(f"Jumlah kendaraan : {last_print_counts[0]}")
print(f"Mobil            : {last_print_counts[1]}")
print(f"Motor            : {last_print_counts[2]}")
