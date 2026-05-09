import cv2
from ultralytics import YOLO

try:
    from src.config import (
        VIDEO_PATH,
        MODEL_DET_PATH,
        RESIZE,
        CONF_DET,
        TRACKER_CFG,
        CLASS_FILTER,
    )
    from src.segmentasi.seg import SegROI
except ImportError:
    import sys
    import os
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from config import (
        VIDEO_PATH,
        MODEL_DET_PATH,
        RESIZE,
        CONF_DET,
        TRACKER_CFG,
        CLASS_FILTER,
    )
    from segmentasi.seg import SegROI


class VehicleTracker:
    """
    Tracking kendaraan dengan ByteTrack.
    Bisa dipakai dari main.py atau dijalankan sendiri.
    """

    def __init__(self):
        self.model = YOLO(MODEL_DET_PATH)

    def run_on_frame(self, frame, roi_mask, seg_roi):
        """
        Tracking 1 frame, lalu filter hasil track berdasarkan ROI mask.
        """
        if seg_roi is not None and roi_mask is not None:
            vis = seg_roi.apply_overlay(frame, roi_mask)
        else:
            vis = frame.copy()

        result = self.model.track(
            frame,
            persist=True,
            tracker=TRACKER_CFG,
            conf=CONF_DET,
            verbose=False,
        )[0]

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return vis

        if boxes.id is None:
            return vis

        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.cpu().numpy()
        ids = boxes.id.cpu().numpy()

        tracked_objects = []

        for box, obj_id, cl in zip(xyxy, ids, cls):
            cls_int = int(cl)

            if CLASS_FILTER is not None and cls_int not in CLASS_FILTER:
                continue

            x1, y1, x2, y2 = box.astype(int)
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            if seg_roi is not None and roi_mask is not None:
                if not seg_roi.point_in_mask(roi_mask, cx, cy):
                    continue

            label = f"ID {int(obj_id)}"

            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.circle(vis, (cx, cy), 3, (255, 255, 255), -1)

            tracked_objects.append({
                "bbox": [x1, y1, x2, y2],
                "center": (cx, cy),
                "track_id": int(obj_id),
                "cls_id": cls_int
            })

        return vis, tracked_objects


def run_tracking_only():
    """
    Jalankan tracking secara mandiri.
    ROI dibuat sekali di awal dari seg_roi.
    """
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video: {VIDEO_PATH}")

    seg_roi = SegROI()
    tracker = VehicleTracker()

    roi_mask = seg_roi.build_static_roi_mask(cap)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    print("[INFO] Menampilkan tracking + ROI. Tekan q untuk keluar.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = seg_roi.resize_frame(frame, RESIZE)
        vis = tracker.run_on_frame(frame, roi_mask, seg_roi)

        cv2.imshow("ROI Mask (Frozen)", (roi_mask * 255).astype("uint8"))
        cv2.imshow("Tracking Preview", vis)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_tracking_only()