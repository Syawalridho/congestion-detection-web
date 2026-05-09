# triangulasi_viewer.py
# Uji triangulasi dari video dengan dua mode:
#  - NADIR (linear): cukup H + K, stabil untuk kamera top-down
#  - GENERAL (ray–plane): pakai rotasi yang benar untuk nadir + yaw/roll kecil
#
# Hotkeys:
#   m : toggle mode (NADIR ↔ GENERAL)
#   + : SCALE ↑
#   - : SCALE ↓
#   q / Esc : quit

import cv2
import numpy as np
from math import sin, cos, radians, tan

# ================== KONFIGURASI ==================
VIDEO_PATH = r"../../data/testing2.mp4"  # ganti sesuai video kamu
H_CAMERA   = 80.0     # tinggi kamera terhadap tanah (meter)
YAW_DEG    = 0.0      # rotasi sekitar Z dunia (kompas), 0=utara arbitrer
ROLL_DEG   = 0.0      # roll kecil jika ada (derajat)
FOV_X_DEG  = 84.0     # dipakai jika tidak ada calib.npz
SCALE      = 0.6      # skala tampilan awal (0.5 = 50%)
MODE       = "NADIR"  # "NADIR" atau "GENERAL"
TEXT_CLR   = (0, 255, 255)

# ================== UTIL: Intrinsik dari FOV ==================
def estimate_K_from_fov(width, height, fov_x_deg=84.0):
    fx = width / (2.0 * tan(radians(fov_x_deg) / 2.0))
    fy = fx  # asumsi pixel aspect ~ 1
    cx = width / 2.0
    cy = height / 2.0
    return np.array([[fx, 0,  cx],
                     [0,  fy, cy],
                     [0,  0,  1 ]], dtype=np.float64)

# ================== ROTASI YANG BENAR UNTUK NADIR ==================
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

# ================== METODE 1: NADIR LINEAR (stabil & sederhana) ==================
def pixel_to_ground_nadir(u, v, H, K):
    fx, fy = K[0,0], K[1,1]
    cx, cy = K[0,2], K[1,2]
    x_norm = (u - cx) / fx
    y_norm = (v - cy) / fy
    X = H * x_norm
    Y = H * y_norm
    return float(X), float(Y)

# ================== METODE 2: RAY–PLANE UMUM (pakai rotasi) ==================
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
    Cw    = np.array([0.0, 0.0, H], dtype=np.float64)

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
    global SCALE, MODE

    # --- open video (untuk ambil ukuran)
    cap0 = cv2.VideoCapture(VIDEO_PATH)
    if not cap0.isOpened():
        raise RuntimeError(f"Gagal membuka video: {VIDEO_PATH}")
    W = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH))  or 1920
    Hh= int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    cap0.release()

    # --- load kalibrasi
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
    print(f"[Info] Mode awal: {MODE} | SCALE={SCALE}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    cv2.namedWindow("Triangulasi")

    clicked_full_uv = None  # simpan koordinat klik dalam ukuran FULL (bukan yang di-resize)

    def on_mouse(event, x, y, flags, param):
        nonlocal clicked_full_uv
        if event == cv2.EVENT_LBUTTONDOWN:
            # konversi klik dari tampilan (scaled) ke koordinat asli frame
            u_full = int(x / SCALE)
            v_full = int(y / SCALE)
            clicked_full_uv = (u_full, v_full)

    cv2.setMouseCallback("Triangulasi", on_mouse)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        disp = cv2.resize(frame, None, fx=SCALE, fy=SCALE)
        h_disp, w_disp = disp.shape[:2]

        # overlay info K & mode
        cv2.putText(disp, f"Mode: {MODE} (press 'm' to toggle)", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT_CLR, 2)
        cv2.putText(disp, f"fx={fx:.0f} fy={fy:.0f} cx={cx:.0f} cy={cy:.0f}", (10, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

        if clicked_full_uv is not None:
            u, v = clicked_full_uv
            # hitung XY dengan mode aktif
            if MODE == "NADIR":
                XY = pixel_to_ground_nadir(u, v, H_CAMERA, K)
            else:
                XY = pixel_to_ground_general(u, v, H_CAMERA, K, dist, yaw_deg=YAW_DEG, roll_deg=ROLL_DEG)

            # gambar marker di tampilan scaled
            u_s, v_s = int(u * SCALE), int(v * SCALE)
            cv2.drawMarker(disp, (u_s, v_s), (0,0,255), markerType=cv2.MARKER_CROSS, thickness=2)

            if XY is not None:
                x_m, y_m = XY
                txt = f"XY=({x_m:.2f}, {y_m:.2f}) m"
                cv2.putText(disp, txt, (min(u_s+10, w_disp-280), max(v_s-10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,255), 2)
                print(f"Klik ({u},{v}) -> {MODE}: ({x_m:.3f}, {y_m:.3f}) m")
            else:
                cv2.putText(disp, "no plane hit", (min(u_s+10, w_disp-200), max(v_s-10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,100,255), 2)
                print(f"Klik ({u},{v}) -> {MODE}: no plane hit")

            clicked_full_uv = None

        cv2.imshow("Triangulasi", disp)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):  # Esc / q
            break
        elif key == ord('m'):
            MODE = "GENERAL" if MODE == "NADIR" else "NADIR"
        elif key == ord('+') or key == ord('='):
            SCALE = min(2.0, round(SCALE + 0.1, 2))
        elif key == ord('-') or key == ord('_'):
            SCALE = max(0.2, round(SCALE - 0.1, 2))

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
