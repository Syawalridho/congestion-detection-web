import cv2
import numpy as np
from math import sin, cos, radians, tan
from ultralytics import YOLO

VIDEO_PATH = r"../../data/testing2.mp4"
MODEL_PATH = r"../../models/vehicle/car-best.pt"

H_CAMERA   = 80.0    
YAW_DEG    = 0.0     
ROLL_DEG   = 0.0    
FOV_X_DEG  = 84.0    

CONF_THRES = 0.4
TRACKER_CFG = "bytetrack.yaml"  
MODE       = "NADIR"  
TEXT_CLR   = (0, 255, 255)

CLASS_FILTER = None

def estimate_K_from_fov(width, height, fov_x_deg=84.0):
    fx = width / (2.0 * tan(radians(fov_x_deg) / 2.0))
    fy = fx  # asumsi pixel aspect ~ 1
    cx = width / 2.0
    cy = height / 2.0
    return np.array([[fx, 0,  cx],
                     [0,  fy, cy],
                     [0,  0,  1 ]], dtype=np.float64)

# ================== ROTASI ==================
def Rx(deg):
    r = radians(deg)
    return np.array([[1, 0,        0       ],
                     [0, cos(r),  -sin(r)],
                     [0, sin(r),   cos(r)]], dtype=np.float64)

def Rz(deg):
    r = radians(deg)
    return np.array([[ cos(r), -sin(r), 0],
                     [ sin(r),  cos(r), 0],
                     [ 0,        0,     1]], dtype=np.float64)

def rotation_nadir_with_yaw(yaw_deg=0.0, roll_deg=0.0):
    # Membalik sumbu +Z kamera menjadi -Z dunia (kamera menghadap ke bawah) pakai Rx(180°),
    # lalu tambah yaw (rotasi sekitar Z dunia) dan roll jika ada.
    return Rz(yaw_deg) @ Rx(180.0 + roll_deg)

# ================== METODE 1: NADIR LINEAR ==================
def pixel_to_ground_nadir(u, v, H, K):
    fx, fy = K[0,0], K[1,1]
    cx, cy = K[0,2], K[1,2]
    x_norm = (u - cx) / fx
    y_norm = (v - cy) / fy
    X = H * x_norm
    Y = H * y_norm
    return float(X), float(Y)

# ================== METODE 2: RAY–PLANE UMUM ==================
def undistort_to_ray(u, v, K, distCoeffs):
    pts = np.array([[[u, v]]], dtype=np.float64)
    und = cv2.undistortPoints(pts, K, distCoeffs, P=None)  # normalized coords
    x, y = und[0,0,0], und[0,0,1]
    d_cam = np.array([x, y, 1.0], dtype=np.float64)
    d_cam /= np.linalg.norm(d_cam)
    return d_cam

def pixel_to_ground_general(u, v, H, K, distCoeffs, yaw_deg=0.0, roll_deg=0.0):
    d_cam = undistort_to_ray(u, v, K, distCoeffs)
    R_wc  = rotation_nadir_with_yaw(yaw_deg=yaw_deg, roll_deg=roll_deg)
    d_w   = R_wc @ d_cam
    Cw    = np.array([0.0, 0.0, H], dtype=np.float64)  # posisi kamera di dunia

    dz = d_w[2]
    if abs(dz) < 1e-9:
        return None  # hampir sejajar bidang
    t = (0.0 - Cw[2]) / dz
    if t <= 0:
        return None  # di belakang kamera
    Pw = Cw + t * d_w
    return float(Pw[0]), float(Pw[1])


# ================== MAIN ==================
def main():
    global MODE

    # --- Ambil ukuran video untuk bikin K ---
    cap0 = cv2.VideoCapture(VIDEO_PATH)
    if not cap0.isOpened():
        raise RuntimeError(f"Gagal membuka video: {VIDEO_PATH}")
    W = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH))  or 1920
    Hh= int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    cap0.release()

    # --- load kalibrasi ---
    try:
        data = np.load("calib.npz", allow_pickle=True)
        K = data["K"]; dist = data["distCoeffs"]
        print("[i] Loaded calib.npz")
    except Exception as e:
        print("[!] calib.npz tidak ditemukan → pakai estimasi FOV:", e)
        K = estimate_K_from_fov(W, Hh, fov_x_deg=FOV_X_DEG)
        dist = np.zeros((1,5), dtype=np.float64)

    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    print(f"[K] fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")
    print(f"[Info] Mode awal: {MODE}")
    print(f"[Info] H_CAMERA={H_CAMERA} m, YAW={YAW_DEG}°, ROLL={ROLL_DEG}°")

    # --- Load model YOLO untuk tracking ---
    model = YOLO(MODEL_PATH)
    # OPTIONAL: paksa pakai GPU
    # model.to("cuda")

    # --- Jalankan tracking dengan stream=True ---
    track_generator = model.track(
        source=VIDEO_PATH,
        tracker=TRACKER_CFG,
        conf=CONF_THRES,
        stream=True,
        verbose=False
    )

    cv2.namedWindow("Tracking + Triangulasi", cv2.WINDOW_NORMAL)

    for result in track_generator:
        # result: ultralytics.engine.results.Results
        frame = result.orig_img  # frame asli (BGR)
        h, w = frame.shape[:2]

        # Info text
        cv2.putText(frame, f"Mode: {MODE} (press 'm' to toggle)", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT_CLR, 2)

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            cv2.imshow("Tracking + Triangulasi", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):  # ESC / q
                break
            elif key == ord('m'):
                MODE = "GENERAL" if MODE == "NADIR" else "NADIR"
            continue

        ids  = boxes.id      # tensor (N,) atau None
        xyxy = boxes.xyxy    # (N,4)
        cls  = boxes.cls     # (N,)
        conf = boxes.conf    # (N,)

        if ids is None:
            # belum ada ID (awal-awal tracker)
            cv2.imshow("Tracking + Triangulasi", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):
                break
            elif key == ord('m'):
                MODE = "GENERAL" if MODE == "NADIR" else "NADIR"
            continue

        ids  = ids.cpu().numpy()
        xyxy = xyxy.cpu().numpy()
        cls  = cls.cpu().numpy()
        conf = conf.cpu().numpy()

        # ============== Proses tiap kendaraan ==============
        for (box, obj_id, c, cl) in zip(xyxy, ids, conf, cls):
            cls_int = int(cl)
            if CLASS_FILTER is not None and cls_int not in CLASS_FILTER:
                continue

            x1, y1, x2, y2 = map(int, box)

            # ---- Pilih titik referensi pixel (u, v) ----
            # Di sini aku pakai titik TENGAH bbox.
            # Kalau mau, kamu bisa ganti ke bottom-center: u = (x1+x2)/2, v = y2
            u = (x1 + x2) / 2.0
            v = (y1 + y2) / 2.0

            # ---- Triangulasi: pixel -> ground (X, Y) meter ----
            if MODE == "NADIR":
                XY = pixel_to_ground_nadir(u, v, H_CAMERA, K)
            else:
                XY = pixel_to_ground_general(u, v, H_CAMERA, K, dist,
                                             yaw_deg=YAW_DEG, roll_deg=ROLL_DEG)

            # gambar bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

            if XY is not None:
                X_m, Y_m = XY
                # label: ID + koordinat meter
                label = f"ID {int(obj_id)} ({X_m:.1f}, {Y_m:.1f}) m"
                # Tampilkan text di atas bbox
                cv2.putText(frame, label, (x1, max(0, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                # Opsional: print ke terminal
                # print(f"ID {int(obj_id)}: X={X_m:.3f} m, Y={Y_m:.3f} m")
            else:
                # kalau ray tidak ketemu plane (harusnya jarang di top-down)
                label = f"ID {int(obj_id)} (no hit)"
                cv2.putText(frame, label, (x1, max(0, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 100, 255), 2)

        # ============== Tampilkan frame ==============
        cv2.imshow("Tracking + Triangulasi", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):  # ESC / q
            break
        elif key == ord('m'):
            MODE = "GENERAL" if MODE == "NADIR" else "NADIR"

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
