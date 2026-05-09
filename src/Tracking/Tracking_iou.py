from ultralytics import YOLO
import cv2
import numpy as np

# ================== KONFIGURASI ==================
VIDEO_PATH = r"../../data/testing2.mp4"
MODEL_PATH = r"../../models/vehicle/car-best.pt"

CONF_THRES = 0.01
IOU_THRESH = 0.01  # threshold IoU untuk dianggap kendaraan yang sama
MAX_LOST   = 10       # berapa frame boleh hilang sebelum track dihapus

CLASS_FILTER = None  


# ================== FUNGSI IoU ==================
def iou(boxA, boxB):
    """
    box = [x1, y1, x2, y2]
    """
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH

    if interArea <= 0:
        return 0.0

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    return interArea / float(boxAArea + boxBArea - interArea)


# ================== STATE TRACKING ==================
next_id = 0
tracks = []  # list of dict: {id, bbox, last_seen, matched}


def update_tracks(detections):
    """
    detections: list of [x1, y1, x2, y2, conf, cls]
    return: list of {id, bbox, conf, cls}
    """
    global next_id, tracks

    # tandai semua track belum match di frame ini
    for t in tracks:
        t["matched"] = False

    outputs = []

    for det in detections:
        box = det[:4]
        conf = det[4]
        cls  = det[5]

        best_iou = 0.0
        best_track = None

        # cari track dengan IoU terbesar
        for t in tracks:
            i = iou(box, t["bbox"])
            if i > best_iou:
                best_iou = i
                best_track = t

        if best_iou > IOU_THRESH and best_track is not None:
            # pakai track yang sama
            best_track["bbox"] = box
            best_track["last_seen"] = 0
            best_track["matched"] = True
            outputs.append({
                "id": best_track["id"],
                "bbox": box,
                "conf": conf,
                "cls": cls
            })
        else:
            # buat track baru
            new_track = {
                "id": next_id,
                "bbox": box,
                "last_seen": 0,
                "matched": True
            }
            tracks.append(new_track)
            outputs.append({
                "id": next_id,
                "bbox": box,
                "conf": conf,
                "cls": cls
            })
            next_id += 1

    # update last_seen & hapus track yang lama banget hilang
    alive_tracks = []
    for t in tracks:
        if not t["matched"]:
            t["last_seen"] += 1
        if t["last_seen"] <= MAX_LOST:
            alive_tracks.append(t)

    tracks = alive_tracks

    return outputs


# ================== MAIN ==================
def main():
    # load model
    model = YOLO(MODEL_PATH)

    # OPTIONAL: paksa pakai GPU kalau ada
    # model.to("cuda")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("Gagal membuka video:", VIDEO_PATH)
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # deteksi
        results = model(frame, conf=CONF_THRES, verbose=False)[0]

        dets = []
        if results.boxes is not None and len(results.boxes) > 0:
            xyxy = results.boxes.xyxy.cpu().numpy()
            conf = results.boxes.conf.cpu().numpy()
            cls  = results.boxes.cls.cpu().numpy()

            for box, c, cl in zip(xyxy, conf, cls):
                cl_int = int(cl)
                if CLASS_FILTER is not None and cl_int not in CLASS_FILTER:
                    continue
                dets.append([
                    float(box[0]), float(box[1]),
                    float(box[2]), float(box[3]),
                    float(c), cl_int
                ])

        # update tracking
        tracked = update_tracks(dets)

        # gambar bounding box + ID
        for t in tracked:
            x1, y1, x2, y2 = map(int, t["bbox"])
            obj_id = t["id"]
            cls_id = t["cls"]
            conf   = t["conf"]

            label = f"ID {obj_id}"
            if CLASS_FILTER is not None:
                label += f" {CLASS_FILTER.get(cls_id, cls_id)}"
            else:
                label += f" cls:{cls_id}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, max(0, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("Tracking IoU", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
