# tracking_bytetrack_resize.py

from ultralytics import YOLO
import cv2

# ================== KONFIGURASI ==================
VIDEO_PATH = r"D:/Car-detection/data/90m.mp4"
MODEL_PATH = r"D:/Car-detection/models/vehicle/car-best.pt"

CONF_THRES = 0.4
TRACKER_CFG = "bytetrack.yaml"

DISPLAY_W = 960
DISPLAY_H = 540

BOX_THICKNESS = 2
FONT_SCALE = 1
FONT_THICK = 2

CLASS_FILTER = None  # contoh: {2:"car", 5:"bus", 7:"truck"}

def main():
    model = YOLO(MODEL_PATH)

    track_generator = model.track(
        source=VIDEO_PATH,
        tracker=TRACKER_CFG,
        conf=CONF_THRES,
        stream=True,
        verbose=False
    )

    for result in track_generator:
        frame = result.orig_img.copy()

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            resized = cv2.resize(frame, (DISPLAY_W, DISPLAY_H))
            cv2.imshow("ByteTrack", resized)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        if boxes.id is None:
            resized = cv2.resize(frame, (DISPLAY_W, DISPLAY_H))
            cv2.imshow("ByteTrack", resized)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        ids  = boxes.id.cpu().numpy()
        xyxy = boxes.xyxy.cpu().numpy()
        cls  = boxes.cls.cpu().numpy()

        # ================= DRAW BBOX =================
        for (box, obj_id, cl) in zip(xyxy, ids, cls):
            cls_int = int(cl)
            if CLASS_FILTER is not None and cls_int not in CLASS_FILTER:
                continue

            x1, y1, x2, y2 = map(int, box)

            # bbox tipis
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 255),
                BOX_THICKNESS
            )

            # label: ID saja
            cv2.putText(
                frame,
                str(int(obj_id)),
                (x1, max(0, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                FONT_SCALE,
                (0, 255, 255),
                FONT_THICK
            )

        # ================= RESIZE TAMPILAN =================
        frame_resized = cv2.resize(
            frame,
            (DISPLAY_W, DISPLAY_H),
            interpolation=cv2.INTER_LINEAR
        )

        cv2.imshow("ByteTrack", frame_resized)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
