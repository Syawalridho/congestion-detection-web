import cv2
import math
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
    MAX_LOST_FRAMES = 45
    BASE_REASSOC_DIST = 80.0
    SPEED_DIST_GAIN = 1.5
    IOU_MIN = 0.05
    MAX_TRACKS_MEMORY = 300

    def __init__(self):
        self.model = YOLO(MODEL_DET_PATH)
        self.next_stable_id = 1
        self.raw_to_stable = {}
        self.tracks = {}
        self.frame_idx = 0

    @staticmethod
    def _center_of_bbox(bbox):
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @staticmethod
    def _distance(p1, p2):
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

    @staticmethod
    def _iou(boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        inter_w = max(0, xB - xA)
        inter_h = max(0, yB - yA)
        inter = inter_w * inter_h

        if inter <= 0:
            return 0.0

        areaA = max(1, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
        areaB = max(1, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))
        union = areaA + areaB - inter
        return inter / max(union, 1e-6)

    def _create_track(self, det):
        stable_id = self.next_stable_id
        self.next_stable_id += 1

        cx, cy = det["center"]
        self.tracks[stable_id] = {
            "stable_id": stable_id,
            "raw_id": det["raw_id"],
            "bbox": det["bbox"],
            "center": (float(cx), float(cy)),
            "prev_center": (float(cx), float(cy)),
            "velocity": (0.0, 0.0),
            "last_seen_frame": self.frame_idx,
            "lost_frames": 0,
            "state": "active",
            "cls_id": det["cls_id"],
            "hits": 1,
        }

        self.raw_to_stable[det["raw_id"]] = stable_id
        return stable_id

    def _update_track(self, stable_id, det):
        track = self.tracks[stable_id]

        old_center = track["center"]
        new_center = (float(det["center"][0]), float(det["center"][1]))

        vx = new_center[0] - old_center[0]
        vy = new_center[1] - old_center[1]

        track["prev_center"] = old_center
        track["center"] = new_center
        track["velocity"] = (vx, vy)
        track["bbox"] = det["bbox"]
        track["raw_id"] = det["raw_id"]
        track["last_seen_frame"] = self.frame_idx
        track["lost_frames"] = 0
        track["state"] = "active"
        track["cls_id"] = det["cls_id"]
        track["hits"] += 1

        self.raw_to_stable[det["raw_id"]] = stable_id

    def _predict_center(self, track):
        cx, cy = track["center"]
        vx, vy = track["velocity"]
        dt = max(1, track["lost_frames"])
        return (cx + vx * dt, cy + vy * dt)

    def _find_best_lost_match(self, det):
        best_id = None
        best_score = 1e18

        det_center = det["center"]
        det_bbox = det["bbox"]

        for stable_id, track in self.tracks.items():
            if track["state"] != "lost":
                continue

            if track["lost_frames"] > self.MAX_LOST_FRAMES:
                continue

            if track["cls_id"] != det["cls_id"]:
                continue

            pred_center = self._predict_center(track)
            dist = self._distance(pred_center, det_center)

            vx, vy = track["velocity"]
            speed_px = math.hypot(vx, vy)
            allowed_dist = self.BASE_REASSOC_DIST + self.SPEED_DIST_GAIN * speed_px * max(1, track["lost_frames"])

            iou_score = self._iou(track["bbox"], det_bbox)

            if dist <= allowed_dist or iou_score >= self.IOU_MIN:
                score = dist - (20.0 * iou_score)
                if score < best_score:
                    best_score = score
                    best_id = stable_id

        return best_id

    def _mark_unseen_tracks_as_lost(self, seen_stable_ids):
        to_delete = []

        for stable_id, track in self.tracks.items():
            if stable_id in seen_stable_ids:
                continue

            gap = self.frame_idx - track["last_seen_frame"]
            track["lost_frames"] = gap

            if gap <= self.MAX_LOST_FRAMES:
                track["state"] = "lost"
            else:
                track["state"] = "dead"
                to_delete.append(stable_id)

        for stable_id in to_delete:
            raw_id = self.tracks[stable_id].get("raw_id", None)

            if raw_id in self.raw_to_stable and self.raw_to_stable[raw_id] == stable_id:
                del self.raw_to_stable[raw_id]

            del self.tracks[stable_id]

        if len(self.tracks) > self.MAX_TRACKS_MEMORY:
            dead_ids = [sid for sid, t in self.tracks.items() if t["state"] == "dead"]
            for sid in dead_ids:
                self.tracks.pop(sid, None)

    def _draw_track(self, vis, bbox):
        x1, y1, x2, y2 = bbox
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.circle(vis, (cx, cy), 3, (255, 255, 255), -1)

    def run_on_frame(self, frame, roi_mask, seg_roi):
        self.frame_idx += 1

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

        detections = []
        boxes = result.boxes

        if boxes is not None and len(boxes) > 0 and boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy()
            ids = boxes.id.cpu().numpy()

            for box, raw_id, cl in zip(xyxy, ids, cls):
                cls_int = int(cl)

                if CLASS_FILTER is not None and cls_int not in CLASS_FILTER:
                    continue

                x1, y1, x2, y2 = box.astype(int)
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                if seg_roi is not None and roi_mask is not None:
                    if not seg_roi.point_in_mask(roi_mask, cx, cy):
                        continue

                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "center": (cx, cy),
                    "raw_id": int(raw_id),
                    "cls_id": cls_int,
                })

        tracked_objects = []
        seen_stable_ids = set()

        for det in detections:
            raw_id = det["raw_id"]

            if raw_id in self.raw_to_stable:
                stable_id = self.raw_to_stable[raw_id]
                if stable_id in self.tracks:
                    self._update_track(stable_id, det)
                    seen_stable_ids.add(stable_id)
                    continue

            det["stable_id"] = None

        for det in detections:
            raw_id = det["raw_id"]

            if raw_id in self.raw_to_stable:
                stable_id = self.raw_to_stable[raw_id]
                if stable_id in seen_stable_ids:
                    continue

            stable_id = self._find_best_lost_match(det)

            if stable_id is not None and stable_id not in seen_stable_ids:
                self._update_track(stable_id, det)
                seen_stable_ids.add(stable_id)
            else:
                stable_id = self._create_track(det)
                seen_stable_ids.add(stable_id)

        self._mark_unseen_tracks_as_lost(seen_stable_ids)

        for stable_id in seen_stable_ids:
            track = self.tracks[stable_id]
            bbox = track["bbox"]
            center = (int(track["center"][0]), int(track["center"][1]))

            self._draw_track(vis, bbox)

            tracked_objects.append({
                "bbox": bbox,
                "center": center,
                "track_id": int(stable_id),
                "cls_id": int(track["cls_id"]),
                "hits": int(track.get("hits", 1)),
                "lost_frames": int(track.get("lost_frames", 0)),
            })

        return vis, tracked_objects


def run_tracking_only():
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
        vis, _ = tracker.run_on_frame(frame, roi_mask, seg_roi)

        cv2.imshow("ROI Mask (Frozen)", (roi_mask * 255).astype("uint8"))
        cv2.imshow("Tracking Preview", vis)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_tracking_only()