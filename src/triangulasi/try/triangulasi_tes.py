import cv2
import numpy as np
from src.triangulasi.triangulasi_sederhana import pixel_to_ground, estimate_K_from_fov

# ========= KONFIGURASI =========
VIDEO_PATH = r"../../data/testing.mp4"  # <--- path video
H = 80.0                                   # tinggi drone (meter)
yaw, pitch, roll = 0.0, -90.0, 0.0         # orientasi kamera
SCALE = 0.5                                # <--- skala tampilan (0.5 = 50% ukuran asli)

# --- load kalibrasi (atau estimasi)
try:
    data = np.load("calib.npz", allow_pickle=True)
    K = data["K"]; dist = data["distCoeffs"]
    print("Loaded calib.npz")
except:
    cap = cv2.VideoCapture(VIDEO_PATH)
    FRAME_W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    FRAME_H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    K = estimate_K_from_fov(FRAME_W, FRAME_H, fov_x_deg=84.0)
    dist = np.zeros((1,5))

# ========= MAIN =========
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("Gagal membuka video:", VIDEO_PATH)
    exit()

clicked = None
def mouse_click(event, x, y, flags, param):
    global clicked
    if event == cv2.EVENT_LBUTTONDOWN:
        # koordinat dikonversi balik ke ukuran asli sebelum dihitung
        u_full = int(x / SCALE)
        v_full = int(y / SCALE)
        clicked = (u_full, v_full)

cv2.namedWindow("Video")
cv2.setMouseCallback("Video", mouse_click)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # perbesar/ perkecil video untuk tampilan
    frame_resized = cv2.resize(frame, None, fx=SCALE, fy=SCALE)

    if clicked is not None:
        u,v = clicked
        XY = pixel_to_ground(u, v, H, K, dist, yaw, pitch, roll)
        if XY is not None:
            # konversi kembali ke ukuran tampilan
            x_disp, y_disp = int(u * SCALE), int(v * SCALE)
            x_m, y_m = XY
            cv2.circle(frame_resized, (x_disp, y_disp), 6, (0,0,255), -1)
            text = f"X={x_m:.2f}m, Y={y_m:.2f}m"
            cv2.putText(frame_resized, text, (x_disp+10, y_disp-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
            print(f"Klik ({u},{v}) -> ({x_m:.2f}, {y_m:.2f}) m")
        clicked = None

    cv2.imshow("Video", frame_resized)
    key = cv2.waitKey(30) & 0xFF
    if key == 27 or key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
