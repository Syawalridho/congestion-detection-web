import cv2
import numpy as np
from math import sin, cos, radians, tan

try:
    from src.config import (
    H_CAMERA,
    YAW_DEG,
    PITCH_DEG,
    ROLL_DEG,
    CALIB_PATH,
)
except ImportError:
    from config import (
        H_CAMERA,
        YAW_DEG,
        PITCH_DEG,
        ROLL_DEG,
        CALIB_PATH,
    )

class Triangulator:
    """
    Triangulator untuk:
    - mode NADIR (linear)
    - mode GENERAL / ray-plane (sudah disiapkan untuk nanti)
    """

    def __init__(self):
        self.mode = TRIANG_MODE
        self.H = H_CAMERA
        self.yaw_deg = YAW_DEG
        self.roll_deg = ROLL_DEG

        self.K = None
        self.dist = None

    # =========================================================
    # UTIL
    # =========================================================
    @staticmethod
    def estimate_K_from_fov(width, height, fov_x_deg=84.0):
        fx = width / (2.0 * tan(radians(fov_x_deg) / 2.0))
        fy = fx
        cx = width / 2.0
        cy = height / 2.0

        return np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=np.float64)

    @staticmethod
    def Rx(deg):
        r = radians(deg)
        return np.array([
            [1, 0, 0],
            [0, cos(r), -sin(r)],
            [0, sin(r),  cos(r)]
        ], dtype=np.float64)

    @staticmethod
    def Rz(deg):
        r = radians(deg)
        return np.array([
            [cos(r), -sin(r), 0],
            [sin(r),  cos(r), 0],
            [0, 0, 1]
        ], dtype=np.float64)

    def rotation_nadir_with_yaw(self, yaw_deg=0.0, roll_deg=0.0):
        return self.Rz(yaw_deg) @ self.Rx(180.0 + roll_deg)

    # =========================================================
    # SETUP KALIBRASI
    # =========================================================
    def setup(self, frame_width, frame_height):
        """
        Siapkan K dan dist.
        Dipanggil sekali di awal, setelah ukuran frame proses diketahui.
        """
        try:
            data = np.load(CALIB_PATH, allow_pickle=True)
            K_raw = data["K"]
            dist = data["distCoeffs"]

            # kalau video diproses dalam ukuran RESIZE,
            # skala K mengikuti ukuran frame yang dipakai sekarang
            # asumsi kalibrasi awal untuk resolusi asli, jadi
            # kalau tak tahu ukuran asli, fallback nanti bisa pakai FOV saja
            self.K = K_raw.copy()
            self.dist = dist

            print(f"[INFO] Loaded calibration from: {CALIB_PATH}")

        except Exception as e:
            print(f"[WARN] Gagal load calib, pakai estimasi FOV. Detail: {e}")
            self.K = self.estimate_K_from_fov(
                frame_width, frame_height, fov_x_deg=FOV_X_DEG
            )
            self.dist = np.zeros((1, 5), dtype=np.float64)

        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]
        print(f"[INFO] Triangulator siap | mode={self.mode}")
        print(f"[INFO] K: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")

    # =========================================================
    # METODE NADIR
    # =========================================================
    def pixel_to_ground_nadir(self, u, v):
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]

        x_norm = (u - cx) / fx
        y_norm = (v - cy) / fy

        X = self.H * x_norm
        Y = self.H * y_norm

        return float(X), float(Y)

    # =========================================================
    # METODE GENERAL / RAY-PLANE
    # =========================================================
    def undistort_to_ray(self, u, v):
        pts = np.array([[[u, v]]], dtype=np.float64)
        und = cv2.undistortPoints(pts, self.K, self.dist, P=None)
        x, y = und[0, 0, 0], und[0, 0, 1]

        d_cam = np.array([x, y, 1.0], dtype=np.float64)
        d_cam /= np.linalg.norm(d_cam)

        return d_cam

    def pixel_to_ground_general(self, u, v):
        d_cam = self.undistort_to_ray(u, v)
        R_wc = self.rotation_nadir_with_yaw(
            yaw_deg=self.yaw_deg,
            roll_deg=self.roll_deg
        )
        d_w = R_wc @ d_cam
        Cw = np.array([0.0, 0.0, self.H], dtype=np.float64)

        dz = d_w[2]
        if abs(dz) < 1e-9:
            return None

        t = (0.0 - Cw[2]) / dz
        if t <= 0:
            return None

        Pw = Cw + t * d_w
        return float(Pw[0]), float(Pw[1])

    # =========================================================
    # API UTAMA
    # =========================================================
    def pixel_to_ground(self, u, v):
        if self.K is None:
            raise RuntimeError("Triangulator belum disetup. Panggil setup() dulu.")

        if self.mode == "NADIR":
            return self.pixel_to_ground_nadir(u, v)

        if self.mode == "GENERAL":
            return self.pixel_to_ground_general(u, v)

        raise ValueError("TRIANG_MODE harus 'NADIR' atau 'GENERAL'")

    def add_world_coordinates(self, objects):
        """
        Tambahkan koordinat meter ke setiap object.
        Format object yang diharapkan:
        {
            "bbox": [x1, y1, x2, y2],
            "center": (cx, cy),
            "track_id": optional,
            "cls_id": optional,
            ...
        }
        """
        results = []

        for obj in objects:
            cx, cy = obj["center"]
            XY = self.pixel_to_ground(cx, cy)

            new_obj = obj.copy()
            new_obj["world"] = XY
            results.append(new_obj)

        return results

    def draw_world_labels(self, vis, objects):
        """
        Tulis koordinat meter di frame visualisasi.
        """
        out = vis.copy()

        for obj in objects:
            x1, y1, x2, y2 = obj["bbox"]
            cx, cy = obj["center"]
            XY = obj.get("world", None)

            if XY is None:
                continue

            X_m, Y_m = XY

            if "track_id" in obj and obj["track_id"] is not None:
                label = f"ID {obj['track_id']} ({X_m:.1f},{Y_m:.1f})m"
            else:
                label = f"({X_m:.1f},{Y_m:.1f})m"

            cv2.putText(
                out,
                label,
                (x1, min(out.shape[0] - 10, y2 + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                2
            )

        return out