# triangulasi_sederhana.py
# pip install opencv-python numpy
import numpy as np
import cv2
from math import sin, cos, radians, tan

# ================== OPSI: kalau belum punya K, bisa estimasi dari FOV ==================
def estimate_K_from_fov(width, height, fov_x_deg=84.0):
    fx = width / (2.0 * tan(radians(fov_x_deg) / 2.0))
    fy = fx  # asumsi pixel aspect ~ 1
    cx = width / 2.0
    cy = height / 2.0
    return np.array([[fx, 0,  cx],
                     [0,  fy, cy],
                     [0,  0,  1 ]], dtype=np.float64)

# ================== ROTASI (yaw, pitch, roll) ==================
def rotation_matrix_ypr(yaw_deg, pitch_deg, roll_deg):
    y = radians(yaw_deg); p = radians(pitch_deg); r = radians(roll_deg)
    Rz = np.array([[ cos(y), -sin(y), 0],
                   [ sin(y),  cos(y), 0],
                   [ 0,            0,  1]], dtype=np.float64)
    Ry = np.array([[ cos(p), 0, sin(p)],
                   [ 0,      1, 0     ],
                   [-sin(p), 0, cos(p)]], dtype=np.float64)
    Rx = np.array([[1, 0,       0      ],
                   [0, cos(r), -sin(r)],
                   [0, sin(r),  cos(r)]], dtype=np.float64)
    return Rz @ Ry @ Rx  # urutan: yaw(Z) -> pitch(Y) -> roll(X)

# ================== INTI: piksel -> (X,Y) meter di z=0 ==================
def pixel_to_ground(u, v, H, K, distCoeffs, yaw_deg, pitch_deg, roll_deg):
    """
    u,v           : koordinat piksel (float)
    H             : tinggi kamera (meter) di atas bidang tanah z=0
    K, distCoeffs : hasil kalibrasi kamera (OpenCV)
    yaw/pitch/roll: orientasi kamera (derajat). Pitch -90 artinya kamera menghadap ke bawah (nadir).
    return        : (X, Y) meter pada bidang z=0 (origin di bawah kamera), atau None jika tidak memotong bidang
    """
    # 1) piksel -> ray terdistorsi-normalized (koordinat kamera)
    pts = np.array([[[u, v]]], dtype=np.float64)
    und = cv2.undistortPoints(pts, K, distCoeffs, P=None)  # hasil (x,y) normalized
    x, y = und[0,0,0], und[0,0,1]
    d_cam = np.array([x, y, 1.0], dtype=np.float64)
    d_cam /= np.linalg.norm(d_cam)

    # 2) rotasi ke dunia + pusat kamera
    R_wc = rotation_matrix_ypr(yaw_deg, pitch_deg, roll_deg)  # kamera -> dunia
    Cw   = np.array([0.0, 0.0, H], dtype=np.float64)          # kamera di (0,0,H)
    d_w  = R_wc @ d_cam

    # 3) potong dengan bidang tanah z=0
    if abs(d_w[2]) < 1e-9:
        return None  # sejajar bidang
    t = (0.0 - Cw[2]) / d_w[2]
    if t <= 0:
        return None  # perpotongan di belakang kamera
    Pw = Cw + t * d_w
    return float(Pw[0]), float(Pw[1])  # (X,Y) meter

# ================== HELPER: titik bawah tengah bbox ==================
def bbox_bottom_center(x1, y1, x2, y2):
    return ( (x1 + x2) / 2.0, y2 )

# ================== CONTOH PAKAI ==================
if __name__ == "__main__":
    # --- 1) Muat kalibrasi (disarankan): file .npz berisi K & distCoeffs
    # np.savez('calib.npz', K=K, distCoeffs=dist)
    try:
        data = np.load("calib.npz", allow_pickle=True)
        K = data["K"]; dist = data["distCoeffs"]
        print("Loaded calib.npz")
    except Exception as e:
        print("Tidak menemukan calib.npz, pakai estimasi FOV (hasil kasar).", e)
        FRAME_W, FRAME_H = 1920, 1080
        K = estimate_K_from_fov(FRAME_W, FRAME_H, fov_x_deg=84.0)
        dist = np.zeros((1,5), dtype=np.float64)

    # --- 2) Set tinggi & orientasi kamera (nadir = pitch -90)
    H = 80.0
    yaw, pitch, roll = 0.0, -90.0, 0.0

    # --- 3A) Triangulasi 1 titik piksel (misal hasil klik atau titik fitur)
    u, v = 960.0, 1000.0  # contoh
    XY = pixel_to_ground(u, v, H, K, dist, yaw, pitch, roll)
    print("Piksel (u,v) -> Ground (X,Y) meter:", (u,v), "->", XY)

    # --- 3B) Triangulasi titik bawah-tengah bbox (contoh dari YOLO)
    # misal YOLO memberi bbox [x1,y1,x2,y2]:
    x1, y1, x2, y2 = 800, 700, 1000, 900
    u_b, v_b = bbox_bottom_center(x1, y1, x2, y2)
    XY_b = pixel_to_ground(u_b, v_b, H, K, dist, yaw, pitch, roll)
    print("BBox bottom-center -> Ground (X,Y) meter:", (u_b, v_b), "->", XY_b)
