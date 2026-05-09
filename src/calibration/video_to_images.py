# video_to_calib_frames.py
import cv2
import os

# ====== KONFIGURASI ======
VIDEO_PATH = r"D:/Semester 7/TA/Car-detection/calibration/calibration.mp4"
OUT_DIR = "calib_images"          # folder output gambar
FRAME_STEP = 8                   # ambil tiap N frame (mis. 10)
MAX_IMAGES = 200                   # batas maksimal gambar disimpan (None untuk tanpa batas)
DETECT_CHESSBOARD = True          # True: simpan hanya jika chessboard terdeteksi
CHESSBOARD = (8, 5)               # inner corners (kolom, baris) -> 9x6 umum
PREVIEW = True                    # tampilkan preview
JPEG_QUALITY = 100                 # kualitas simpan jpg (0-100)

def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"⚠️ Gagal membuka video: {VIDEO_PATH}")
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    saved = 0
    idx = 0

    print("▶️ Memulai ekstraksi frame...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if idx % FRAME_STEP == 0:
            do_save = True
            draw = frame.copy()

            if DETECT_CHESSBOARD:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                found, corners = cv2.findChessboardCorners(gray, CHESSBOARD, None)
                if found:
                    # refine
                    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                    corners2 = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
                    cv2.drawChessboardCorners(draw, CHESSBOARD, corners2, found)
                    do_save = True
                else:
                    do_save = False  # skip frame kalau chessboard tidak terdeteksi

            if do_save:
                out_path = os.path.join(OUT_DIR, f"frame_{idx:06d}.jpg")
                cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                saved += 1
                print(f"💾 Simpan: {out_path} (total: {saved})")

            if PREVIEW:
                cv2.imshow("preview", draw if DETECT_CHESSBOARD else frame)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC
                    break

            if (MAX_IMAGES is not None) and (saved >= MAX_IMAGES):
                print("✅ Capai batas MAX_IMAGES, berhenti.")
                break

        idx += 1

    cap.release()
    if PREVIEW:
        cv2.destroyAllWindows()

    print(f"✅ Selesai. Total gambar disimpan: {saved}")
    print(f"➡️ Gambar ada di folder: {OUT_DIR} (siap dipakai oleh calibrate_camera.py kamu).")

if __name__ == "__main__":
    main()
