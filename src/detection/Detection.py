import cv2
from ultralytics import YOLO

try:
    # Mode package (python -m src.xxx)
    from src.config import VIDEO_PATH, MODEL_DET_PATH, RESIZE, CONF_DET, CLASS_FILTER
except ImportError:
    # Mode dev (cd detection && python detection.py)
    import sys, os
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from config import VIDEO_PATH, MODEL_DET_PATH, RESIZE, CONF_DET, CLASS_FILTER


class VehicleDetector:
    def __init__(self):
        self.model = YOLO(MODEL_DET_PATH)

    def run_on_frame(self, frame):
        vis = frame.copy()

        det_res = self.model.predict(
            frame,
            conf=CONF_DET,
            imgsz=640,
            verbose=False
        )[0]

        if det_res.boxes is None or len(det_res.boxes) == 0:
            return vis

        xyxy = det_res.boxes.xyxy.cpu().numpy()
        conf = det_res.boxes.conf.cpu().numpy()
        cls = det_res.boxes.cls.cpu().numpy()

        for box, score, cl in zip(xyxy, conf, cls):
            cls_int = int(cl)
            if CLASS_FILTER is not None and cls_int not in CLASS_FILTER:
                continue

            x1, y1, x2, y2 = box.astype(int)
            label = f"{cls_int}:{score:.2f}"

            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                vis,
                label,
                (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

        return vis


def run_detection_only():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video: {VIDEO_PATH}")

    detector = VehicleDetector()

    print("[INFO] Menampilkan deteksi saja. Tekan q untuk keluar.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if RESIZE is not None:
            frame = cv2.resize(frame, RESIZE, interpolation=cv2.INTER_LINEAR)

        vis = detector.run_on_frame(frame)

        cv2.imshow("Detection Only", vis)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_detection_only()