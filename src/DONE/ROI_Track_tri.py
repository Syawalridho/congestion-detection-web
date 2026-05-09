import cv2
import numpy as np
from ultralytics import YOLO
from math import sin, cos, radians, tan

VIDEO_PATH      = r"../../data/testing2.mp4"

MODEL_SEG_PATH  = r"../../models/road/road-best.pt"     
MODEL_DET_PATH  = r"../../models/vehicle/car-best.pt"  

RESIZE = (960, 540) 

ALPHA  = 0.3
COLOR  = (0, 255, 0) 

CONF_SEG = 0.3       
CONF_DET = 0.4  

CLASS_FILTER = None

H_CAMERA   = 80.0     
FOV_X_DEG  = 84.0   
YAW_DEG    = 0.0   
ROLL_DEG   = 0.0  
TRIANG_MODE = "NADIR" 

def estimate_K_from_fov(width, height, fov_x_deg=84.0):
    """
    Estimasi matriks intrinsik K hanya dari FOV horizontal dan ukuran frame.
    """
    fx = width / (2.0 * tan(radians(fov_x_deg) / 2.0))
    fy = fx  # asumsi pixel aspect ratio ~ 1
    cx = width / 2.0
    cy = height / 2.0
    return np.array([[fx, 0,  cx],
                     [0,  fy, cy],
                     [0,  0,  1]], dtype=np.float64)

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
    """
    Rotasi dari kamera ke dunia untuk kamera yang menghadap ke bawah (top-down),
    ditambah yaw & roll.
    """
    return Rz(yaw_deg) @ Rx(180.0 + roll_deg)

def pixel_to_ground_nadir(u, v, H, K):
    """
    Mode NADIR (kamera benar-benar top-down).
    Mapping linear sederhana dari pixel ke koordinat tanah (X,Y) dalam meter.
    """
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    x_norm = (u - cx) / fx
    y_norm = (v - cy) / fy

    X = H * x_norm
    Y = H * y_norm
    return float(X), float(Y)

def undistort_to_ray(u, v, K, distCoeffs):
    pts = np.array([[[u, v]]], dtype=np.float64)
    und = cv2.undistortPoints(pts, K, distCoeffs, P=None)  # normalized coords
    x, y = und[0, 0, 0], und[0, 0, 1]
    d_cam = np.array([x, y, 1.0], dtype=np.float64)
    d_cam /= np.linalg.norm(d_cam)
    return d_cam

def pixel_to_ground_general(u, v, H, K, distCoeffs, yaw_deg=0.0, roll_deg=0.0):
    """
    Mode GENERAL (kamera bisa agak miring, pakai ray–plane intersection).
    """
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

# =======================================
#                 MAIN
# =======================================
def main():
    # ------ BUKA VIDEO UNTUK AMBIL UKURAN ------
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise SystemExit("⚠️ Gagal membuka video!")

    src_W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  or 1920
    src_H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080

    if RESIZE is not None:
        W, H = RESIZE
        scale_w = W / src_W
        scale_h = H / src_H
        # diasumsikan aspect ratio sama, jadi scale_w ≈ scale_h
    else:
        W, H = src_W, src_H
        scale_w = scale_h = 1.0

    # ------ LOAD KALIBRASI / FOV ------
    try:
        data = np.load("calib.npz", allow_pickle=True)
        K_raw  = data["K"]
        dist   = data["distCoeffs"]
        print("[i] Loaded calib.npz")

        # sesuaikan K kalau frame di-resize
        K = K_raw.copy()
        K[0, 0] *= scale_w  # fx
        K[1, 1] *= scale_h  # fy
        K[0, 2] *= scale_w  # cx
        K[1, 2] *= scale_h  # cy

    except Exception as e:
        print("[!] calib.npz tidak ditemukan → pakai estimasi FOV:", e)
        K    = estimate_K_from_fov(W, H, fov_x_deg=FOV_X_DEG)
        dist = np.zeros((1, 5), dtype=np.float64)

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    print(f"[K] fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")
    print(f"[Info] TRIANG_MODE={TRIANG_MODE}, H_CAMERA={H_CAMERA} m")
    print("Mulai segmentasi + deteksi + triangulasi... Tekan 'q' untuk keluar.")

    # ------ LOAD MODEL YOLO ------
    seg_model = YOLO(MODEL_SEG_PATH)  # segmentasi jalan
    det_model = YOLO(MODEL_DET_PATH)  # deteksi kendaraan

    # OPTIONAL: paksa GPU
    seg_model.to("cuda")
    det_model.to("cuda")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ==== RESIZE FRAME (JIKA PERLU) ====
        if RESIZE is not None:
            frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_LINEAR)

        # Simpan dua versi:
        # - frame_det : buat deteksi (apa adanya)
        # - frame_vis : buat tampilan (overlay + bbox + XY)
        frame_det = frame.copy()
        frame_vis = frame.copy()

        # ================== 1. SEGMENTASI JALAN ==================
        seg_res = seg_model.predict(
            frame_det,
            conf=CONF_SEG,
            imgsz=640,
            verbose=False
        )[0]

        # Default: tidak ada ROI (mask semua 0)
        mask = np.zeros((H, W), dtype=np.uint8)

        if seg_res.masks is not None:
            data = seg_res.masks.data.cpu().numpy()  # (N, h, w)
            union = (np.sum(data, axis=0) > 0.5).astype(np.uint8)

            # resize mask ke ukuran frame proses
            mask = cv2.resize(union, (W, H), interpolation=cv2.INTER_NEAREST)

        # Tampilkan mask biner (buat cek ROI)
        cv2.imshow("Mask Jalan (Biner)", (mask * 255).astype(np.uint8))

        # ================== 2. OVERLAY MASK KE FRAME_VIS ==================
        if np.any(mask == 1):
            color_layer = np.zeros_like(frame_vis)
            color_layer[:] = COLOR
            blended = cv2.addWeighted(frame_vis, 1.0, color_layer, ALPHA, 0.0)
            frame_vis[mask == 1] = blended[mask == 1]

        # ================== 3. DETEKSI KENDARAAN ==================
        det_res = det_model.predict(
            frame_det,
            conf=CONF_DET,
            imgsz=640,
            verbose=False
        )[0]

        if det_res.boxes is not None and len(det_res.boxes) > 0:
            xyxy = det_res.boxes.xyxy.cpu().numpy()   # (N, 4)
            conf = det_res.boxes.conf.cpu().numpy()   # (N,)
            cls  = det_res.boxes.cls.cpu().numpy()    # (N,)

            for idx, (box, c, cl) in enumerate(zip(xyxy, conf, cls)):
                cls_int = int(cl)

                # Filter kelas kalau CLASS_FILTER dipakai
                if CLASS_FILTER is not None and cls_int not in CLASS_FILTER:
                    continue

                x1, y1, x2, y2 = box.astype(int)

                # titik tengah bbox
                cx_pix = int((x1 + x2) / 2)
                cy_pix = int((y1 + y2) / 2)

                # safety check coordinate
                if not (0 <= cx_pix < W and 0 <= cy_pix < H):
                    continue

                # ====== FILTER PAKAI ROI (MASK) ======
                # hanya gambar & triangulasi kalau center bbox berada di area jalan
                if mask[cy_pix, cx_pix] == 0:
                    continue

                # ================== 4. TRIANGULASI ==================
                if TRIANG_MODE == "NADIR":
                    XY = pixel_to_ground_nadir(cx_pix, cy_pix, H_CAMERA, K)
                else:
                    XY = pixel_to_ground_general(
                        cx_pix, cy_pix,
                        H_CAMERA, K, dist,
                        yaw_deg=YAW_DEG, roll_deg=ROLL_DEG
                    )

                x_m, y_m = (None, None)
                if XY is not None:
                    x_m, y_m = XY
                    # Print ke terminal
                    print(
                        f"Obj {idx} (cls={cls_int}, conf={c:.2f}) "
                        f"center=({cx_pix},{cy_pix}) -> XY=({x_m:.2f}, {y_m:.2f}) m"
                    )

                # ================== 5. GAMBAR BBOX + INFO DI FRAME_VIS ==================
                # Label kelas (kalau ada mapping)
                if CLASS_FILTER is not None:
                    class_name = CLASS_FILTER.get(cls_int, f"{cls_int}")
                else:
                    class_name = f"{cls_int}"

                # BBOX merah
                cv2.rectangle(frame_vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
                # Titik tengah putih
                cv2.circle(frame_vis, (cx_pix, cy_pix), 3, (255, 255, 255), -1)

                # Text: kelas + XY (kalau ada)
                if x_m is not None:
                    label = f"{class_name} ({x_m:.1f},{y_m:.1f})m"
                else:
                    label = f"{class_name}"

                cv2.putText(
                    frame_vis,
                    label,
                    (x1, max(0, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2
                )

        # ================== 6. TAMPILKAN HASIL ==================
        cv2.imshow("Segmentasi + Deteksi + Triangulasi", frame_vis)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
