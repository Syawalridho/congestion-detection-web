import cv2
import math
import numpy as np
from ultralytics import YOLO

VIDEO_PATH       = r"../../data/testing2.mp4"
MODEL_PATH       = r"../../models/vehicle/car-best.pt"

FOV_X_DEG        = 84.0       
DRONE_HEIGHT_M   = 80.0      
GAP_THRESHOLD_M  = 2.0       
CONF_THRES       = 0.3
RESIZE_SCALE     = 0.5      

TRACKER_CFG      = "bytetrack.yaml"  

CLASS_FILTER = None 

class_to_number = {
    "car": 0,
    "truck": 0,
    "bus": 0,
    "mobil": 0,
    "motorcycle": 1,
    "motor": 1,
    "bike": 1
}

def bbox_gap_pixels(a, b):
    """
    Jarak minimum antar dua bbox dalam pixel (edge-to-edge).
    a, b: [x1, y1, x2, y2]
    """
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    # jarak di sumbu X (0 kalau overlap)
    dx = max(0, max(ax1, bx1) - min(ax2, bx2))
    # jarak di sumbu Y (0 kalau overlap)
    dy = max(0, max(ay1, by1) - min(ay2, by2))

    return math.hypot(dx, dy)  # sqrt(dx^2 + dy^2)

# ================== PRE-KALKULASI ==================
# lebar area tanah yang tercakup secara horizontal (meter)
GROUND_WIDTH_M = 2.0 * DRONE_HEIGHT_M * math.tan(math.radians(FOV_X_DEG / 2.0))


def main():
    model = YOLO(MODEL_PATH)

    # OPTIONAL: paksa pakai GPU kalau ada
    # model.to("cuda")

    # model.track akan handle baca video sendiri
    # stream=True supaya kita bisa proses frame satu per satu
    track_generator = model.track(
        source=VIDEO_PATH,
        tracker=TRACKER_CFG,
        conf=CONF_THRES,
        stream=True,
        verbose=False,
        persist=True  # supaya ID tracking konsisten
    )

    frame_idx = 0
    print("[INFO] Mulai ByteTrack + kalkulasi radius.")
    print(f"[INFO] GAP_THRESHOLD_M = {GAP_THRESHOLD_M} m, RESIZE_SCALE = {RESIZE_SCALE}")

    for result in track_generator:
        frame_idx += 1

        frame = result.orig_img  # frame asli (BGR)
        if frame is None:
            continue

        # ========== RESIZE FRAME UNTUK DISPLAY ==========
        if RESIZE_SCALE != 1.0:
            annotated = cv2.resize(frame, None, fx=RESIZE_SCALE, fy=RESIZE_SCALE)
            scale = RESIZE_SCALE
        else:
            annotated = frame.copy()
            scale = 1.0

        h, w = annotated.shape[:2]

        # meter per pixel pada resolusi SAAT INI (pakai lebar horizontal)
        meter_per_pixel = GROUND_WIDTH_M / float(w)

        # padding kotak "radius": 0.5 * GAP_THRESHOLD_M per sisi
        pad_px = int((GAP_THRESHOLD_M / 2.0) / meter_per_pixel)

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            cv2.imshow("ByteTrack + Radius", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        # Ambil data dari result.boxes
        xyxy = boxes.xyxy.cpu().numpy() * scale  # skala kalau frame di-resize
        cls  = boxes.cls.cpu().numpy().astype(int)
        conf = boxes.conf.cpu().numpy()
        ids_t = boxes.id

        if ids_t is None:
            # kalau ByteTrack belum assign ID, isi -1
            ids = np.array([-1] * len(xyxy), dtype=int)
        else:
            ids = ids_t.cpu().numpy().astype(int)

        # ========= OPSIONAL: FILTER KELAS =========
        indices = list(range(len(xyxy)))
        if CLASS_FILTER is not None:
            indices = [i for i in indices if cls[i] in CLASS_FILTER]

        if len(indices) == 0:
            cv2.imshow("ByteTrack + Radius", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        xyxy = xyxy[indices]
        cls  = cls[indices]
        conf = conf[indices]
        ids  = ids[indices]

        N = len(xyxy)
        neighbor_counts = [0] * N

        print(f"\n[Frame {frame_idx}] Kendaraan terdeteksi (setelah filter): {N}")

        # ========= HITUNG JARAK ANTAR BBOX DALAM METER =========
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue

                gap_px = bbox_gap_pixels(xyxy[i], xyxy[j])
                gap_m  = gap_px * meter_per_pixel

                if gap_m <= GAP_THRESHOLD_M:
                    neighbor_counts[i] += 1

        # ========= GAMBAR BBOX + LABEL + KOTAK RADIUS =========
        for i in range(N):
            x1, y1, x2, y2 = map(int, xyxy[i])
            obj_id   = ids[i]
            cls_int  = cls[i]
            conf_i   = conf[i]

            class_name = model.names[cls_int].lower()
            label_number = class_to_number.get(class_name, 9)

            # Nama kelas untuk label (kalau pakai CLASS_FILTER, pakai nama di sana)
            if CLASS_FILTER is not None and cls_int in CLASS_FILTER:
                cls_text = CLASS_FILTER[cls_int]
            else:
                cls_text = class_name

            # --- BBOX asli (hijau) ---
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Teks: HANYA ID di atas kendaraan
            text = f"ID {obj_id if obj_id >= 0 else '-'}"
            cv2.putText(
                annotated,
                text,
                (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,          # boleh dibesarin dikit biar jelas
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )


            # --- KOTAK "RADIUS" di sekitar kendaraan (kuning) ---
            x1_pad = max(0, x1 - pad_px)
            y1_pad = max(0, y1 - pad_px)
            x2_pad = min(w - 1, x2 + pad_px)
            y2_pad = min(h - 1, y2 + pad_px)

            cv2.rectangle(
                annotated,
                (x1_pad, y1_pad),
                (x2_pad, y2_pad),
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )

            # Debug ke terminal
            print(
                f"  - ID {obj_id if obj_id >= 0 else '-'} | cls '{class_name}'({label_number}) "
                f"| conf={conf_i:.2f} | tetangga<= {GAP_THRESHOLD_M}m: {neighbor_counts[i]}"
            )

        # ========= INFO GLOBAL DI POJOK KIRI ATAS =========
        vehicles_close = sum(1 for c in neighbor_counts if c > 0)
        info_text = f"Radius<= {GAP_THRESHOLD_M}m: {vehicles_close}/{N}"

        # shadow hitam
        cv2.putText(
            annotated,
            info_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 0),
            3,
            cv2.LINE_AA
        )
        # teks kuning
        cv2.putText(
            annotated,
            info_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

        # ========= TAMPILKAN =========
        cv2.imshow("ByteTrack + Radius", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
