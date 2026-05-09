import cv2
import numpy as np
from math import sin, cos, radians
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
    Triangulator khusus ray-plane intersection.

    Asumsi:
    - dunia/ground plane = z = 0
    - kamera berada di Cw = [0, 0, H_CAMERA]
    - koordinat dunia:
        X = kanan
        Y = depan
        Z = atas
    - kamera default menghadap ke bawah (nadir), lalu diberi yaw/pitch/roll
    """

    def __init__(self):
        self.H = float(H_CAMERA)

        # derajat
        self.yaw_deg = float(YAW_DEG)
        self.pitch_deg = float(PITCH_DEG)
        self.roll_deg = float(ROLL_DEG)

        self.K = None
        self.dist = None

        self.frame_width = None
        self.frame_height = None

    # =========================================================
    # ROTASI
    # =========================================================
    @staticmethod
    def Rx(deg):
        r = radians(deg)
        return np.array([
            [1, 0, 0],
            [0, cos(r), -sin(r)],
            [0, sin(r),  cos(r)]
        ], dtype=np.float64)

    @staticmethod
    def Ry(deg):
        r = radians(deg)
        return np.array([
            [ cos(r), 0, sin(r)],
            [ 0,      1, 0     ],
            [-sin(r), 0, cos(r)]
        ], dtype=np.float64)

    @staticmethod
    def Rz(deg):
        r = radians(deg)
        return np.array([
            [cos(r), -sin(r), 0],
            [sin(r),  cos(r), 0],
            [0, 0, 1]
        ], dtype=np.float64)

    def get_rotation_world_from_camera(self):
        """
        Basis kamera OpenCV:
        x_cam = kanan
        y_cam = bawah
        z_cam = maju

        Untuk nadir sempurna:
        - x_cam -> +X_world
        - y_cam -> -Y_world
        - z_cam -> -Z_world
        sehingga:
            R_nadir = diag(1, -1, -1)

        Lalu ditambah yaw/pitch/roll sebagai koreksi orientasi kamera.
        """
        R_nadir = np.array([
            [1,  0,  0],
            [0, -1,  0],
            [0,  0, -1]
        ], dtype=np.float64)

        # urutan koreksi: yaw -> pitch -> roll
        R_corr = self.Rz(self.yaw_deg) @ self.Ry(self.pitch_deg) @ self.Rx(self.roll_deg)

        # kamera ke dunia
        R_wc = R_corr @ R_nadir
        return R_wc

    # =========================================================
    # SETUP
    # =========================================================
    def setup(self, frame_width, frame_height):
        """
        Load kalibrasi, lalu scale K ke ukuran frame proses saat ini.
        """
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)

        data = np.load(CALIB_PATH, allow_pickle=True)
        K_raw = data["K"].astype(np.float64)
        dist_raw = data["distCoeffs"].astype(np.float64)

        # Infer ukuran kalibrasi dari principal point
        # Karena cx ~ W/2 dan cy ~ H/2
        calib_width = int(round(K_raw[0, 2] * 2.0))
        calib_height = int(round(K_raw[1, 2] * 2.0))

        if calib_width <= 0 or calib_height <= 0:
            raise ValueError("Ukuran kalibrasi tidak valid dari matrix K.")

        sx = self.frame_width / calib_width
        sy = self.frame_height / calib_height

        K_scaled = K_raw.copy()
        K_scaled[0, 0] *= sx   # fx
        K_scaled[1, 1] *= sy   # fy
        K_scaled[0, 2] *= sx   # cx
        K_scaled[1, 2] *= sy   # cy

        self.K = K_scaled
        self.dist = dist_raw.reshape(1, -1)

        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]

        print(f"[INFO] Loaded calibration from: {CALIB_PATH}")
        print(f"[INFO] Frame process: {self.frame_width}x{self.frame_height}")
        print(f"[INFO] Scaled K: fx={fx:.3f}, fy={fy:.3f}, cx={cx:.3f}, cy={cy:.3f}")
        print(f"[INFO] Pose(deg): yaw={self.yaw_deg}, pitch={self.pitch_deg}, roll={self.roll_deg}")

    # =========================================================
    # RAY-PLANE
    # =========================================================
    def undistort_to_ray(self, u, v):
        """
        Ubah pixel -> ray direction di koordinat kamera.
        Hasil ray dalam bentuk [x, y, 1] yang sudah di-undistort.
        """
        pts = np.array([[[float(u), float(v)]]], dtype=np.float64)
        und = cv2.undistortPoints(pts, self.K, self.dist, P=None)

        x = und[0, 0, 0]
        y = und[0, 0, 1]

        d_cam = np.array([x, y, 1.0], dtype=np.float64)
        d_cam /= np.linalg.norm(d_cam)
        return d_cam

    def pixel_to_ground(self, u, v):
        """
        Interseksi ray kamera dengan ground plane z=0.
        Return: (X, Y) dalam meter.
        """
        if self.K is None:
            raise RuntimeError("Triangulator belum disetup. Panggil setup() dulu.")

        d_cam = self.undistort_to_ray(u, v)

        R_wc = self.get_rotation_world_from_camera()
        d_world = R_wc @ d_cam

        # posisi kamera di dunia
        Cw = np.array([0.0, 0.0, self.H], dtype=np.float64)

        dz = d_world[2]

        # ray sejajar tanah / tidak menuju tanah
        if abs(dz) < 1e-9:
            return None

        t = -Cw[2] / dz

        # titik ada di belakang kamera / arah ray salah
        if t <= 0:
            return None

        Pw = Cw + t * d_world
        return float(Pw[0]), float(Pw[1])

    # =========================================================
    # API
    # =========================================================
    def add_world_coordinates(self, objects):
        results = []

        for obj in objects:
            new_obj = obj.copy()
            cx, cy = obj["center"]

            XY = self.pixel_to_ground(cx, cy)
            new_obj["world"] = XY

            results.append(new_obj)

        return results

    def draw_world_labels(self, vis, objects):
        out = vis.copy()

        for obj in objects:
            bbox = obj.get("bbox", None)
            world = obj.get("world", None)

            if bbox is None or world is None:
                continue

            x1, y1, x2, y2 = bbox
            X_m, Y_m = world

            track_id = obj.get("track_id", None)
            if track_id is not None:
                label = f"ID {track_id} ({X_m:.1f},{Y_m:.1f}) m"
            else:
                label = f"({X_m:.1f},{Y_m:.1f}) m"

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