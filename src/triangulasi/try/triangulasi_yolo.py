# yolo_triangulasi.py
# Deteksi kendaraan (YOLOv8) + triangulasi titik bawah bbox -> (X,Y) meter.
# Hotkeys:
#   + / - : perbesar/perkecil tampilan
#   q / Esc : keluar

import cv2
import numpy as np
from ultralytics import YOLO
from math import radians, tan, cos, sin

# ======== KONFIGURASI ========
VIDEO_PATH   = r"../../data/testing2.mp4"
YOLO_WEIGHTS = "../best.pt"   # ganti ke best.pt jika ada model custom
CONF_THRES   = 0.25
H_CAMERA     = 80.0
YAW_DEG      = 0.0
ROLL_DEG     = 0.0
FOV_X_DEG    = 84.0           # dipakai jika tidak ada calib.npz
SCALE        = 0.6
SAVE_CSV     = True
CSV_PATH     = "yolo_triangulasi_log.csv"

VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "motorbike"}

# ======== Intrinsik & Rotasi ========
def estimate_K_from_fov(width, height, fov_x_deg=84.0):
    fx = width / (2.0 * tan(radians(fov_x_deg)/2.0))
    fy = fx
    cx, cy = width/2.0, height/2.0
    return np.array([[fx,0,cx],[0,fy,cy],[0,0,1]], dtype=np.float64)

def Rx(deg):
    r = radians(deg)
    return np.array([[1,0,0],[0,cos(r),-sin(r)],[0,sin(r),cos(r)]], dtype=np.float64)
def Rz(deg):
    r = radians(deg)
    return np.array([[cos(r),-sin(r),0],[sin(r),cos(r),0],[0,0,1]], dtype=np.float64)
def rotation_nadir_with_yaw(yaw_deg=0.0, roll_deg=0.0):
    return Rz(yaw_deg) @ Rx(180.0 + roll_deg)

# NADIR linear (stabil)
def pixel_to_ground_nadir(u, v, H, K):
    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    x_norm = (u - cx) / fx
    y_norm = (v - cy) / fy
    return float(H * x_norm), float(H * y_norm)

# GENERAL (ray–plane)
def undistort_to_ray(u, v, K, distCoeffs):
    pts = np.array([[[u, v]]], dtype=np.float64)
    und = cv2.undistortPoints(pts, K, distCoeffs, P=None)
    x, y = und[0,0,0], und[0,0,1]
    d = np.array([x,y,1.0], dtype=np.float64)
    return d / np.linalg.norm(d)

def pixel_to_ground_general(u, v, H, K, distCoeffs, yaw_deg=0.0, roll_deg=0.0):
    d_cam = undistort_to_ray(u, v, K, distCoeffs)
    R_wc  = rotation_nadir_with_yaw(yaw_deg, roll_deg)
    d_w   = R_wc @ d_cam
    Cw    = np.array([0.0,0.0,H], dtype=np.float64)
    dz = d_w[2]
    if abs(dz) < 1e-9: return None
    t = (0.0 - Cw[2]) / dz
    if t <= 0: return None
    Pw = Cw + t * d_w
    return float(Pw[0]), float(Pw[1])

def bbox_bottom_center(x1,y1,x2,y2):
    return ( (x1+x2)/2.0, y2 )

def main():
    global SCALE
    cap0 = cv2.VideoCapture(VIDEO_PATH)
    if not cap0.isOpened():
        raise RuntimeError(f"Gagal buka video: {VIDEO_PATH}")
    W = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH))  or 1920
    Hh= int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    cap0.release()

    # Load K
    try:
        data = np.load("calib.npz", allow_pickle=True)
        K = data["K"]; dist = data["distCoeffs"]
        print("[i] Loaded calib.npz")
    except Exception as e:
        print("[!] calib.npz tidak ditemukan → pakai estimasi FOV:", e)
        K = estimate_K_from_fov(W, Hh, FOV_X_DEG)
        dist = np.zeros((1,5), dtype=np.float64)

    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    print(f"[K] fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}")

    model = YOLO(YOLO_WEIGHTS)
    cap = cv2.VideoCapture(VIDEO_PATH)

    # CSV optional
    csvf, writer = (None, None)
    if SAVE_CSV:
        import csv
        csvf = open(CSV_PATH, "w", newline="", encoding="utf-8")
        writer = csv.writer(csvf)
        writer.writerow(["frame","cls","conf","u","v","X_m","Y_m"])

    cv2.namedWindow("YOLO + Triangulasi")

    while True:
        ret, frame = cap.read()
        if not ret: break
        disp = cv2.resize(frame, None, fx=SCALE, fy=SCALE)

        # YOLO predict
        results = model.predict(frame, conf=CONF_THRES, verbose=False)
        for r in results:
            if r.boxes is None: continue
            names = r.names
            for b in r.boxes:
                cls_id = int(b.cls[0])
                name = names.get(cls_id, "obj")
                if name not in VEHICLE_CLASSES:
                    continue
                conf = float(b.conf[0]) if hasattr(b, "conf") else 0.0
                x1,y1,x2,y2 = b.xyxy[0].cpu().numpy().tolist()
                u,v = bbox_bottom_center(x1,y1,x2,y2)

                # Triangulasi (pilih salah satu: NADIR linear atau GENERAL)
                # NADIR lebih stabil untuk top-down:
                XY = pixel_to_ground_nadir(u, v, H_CAMERA, K)
                # Jika perlu yaw/roll -> gunakan GENERAL:
                # XY = pixel_to_ground_general(u, v, H_CAMERA, K, dist, yaw_deg=YAW_DEG, roll_deg=ROLL_DEG)

                # Gambar
                x1s,y1s,x2s,y2s = int(x1*SCALE), int(y1*SCALE), int(x2*SCALE), int(y2*SCALE)
                us, vs = int(u*SCALE), int(v*SCALE)
                cv2.rectangle(disp, (x1s,y1s), (x2s,y2s), (0,255,0), 2)
                cv2.circle(disp, (us,vs), 4, (0,0,255), -1)
                cv2.putText(disp, f"{name} {conf:.2f}", (x1s, max(0,y1s-8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,0), 2)

                if XY is not None:
                    x_m, y_m = XY
                    cv2.putText(disp, f"XY=({x_m:.1f},{y_m:.1f})m", (x1s, min(disp.shape[0]-5, y2s+16)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,0), 2)
                    if writer:
                        writer.writerow([int(cap.get(cv2.CAP_PROP_POS_FRAMES)), name, f"{conf:.4f}",
                                         f"{u:.2f}", f"{v:.2f}", f"{x_m:.3f}", f"{y_m:.3f}"])
                else:
                    if writer:
                        writer.writerow([int(cap.get(cv2.CAP_PROP_POS_FRAMES)), name, f"{conf:.4f}",
                                         f"{u:.2f}", f"{v:.2f}", "", ""])

        # info
        cv2.putText(disp, f"Scale ~ {H_CAMERA/fx:.3f} m/px", (10,24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
        cv2.imshow("YOLO + Triangulasi", disp)

        k = cv2.waitKey(1) & 0xFF
        if k in (27, ord('q')): break
        elif k in (ord('+'), ord('=')): SCALE = min(2.0, round(SCALE+0.1,2))
        elif k in (ord('-'), ord('_')): SCALE = max(0.2, round(SCALE-0.1,2))

    cap.release()
    if csvf: csvf.close()
    cv2.destroyAllWindows()
    if SAVE_CSV:
        print(f"[i] CSV disimpan ke: {CSV_PATH}")

if __name__ == "__main__":
    main()
