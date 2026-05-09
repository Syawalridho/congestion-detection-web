# calibrate.py (robust, anti-stuck)
import cv2, glob, os, time
import numpy as np

# --- Konfigurasi ---
CHESSBOARD   = (8, 5)            # inner corners (cols, rows)
SQUARE_SIZE  = 0.03              # meter
IMAGES_GLOB  = "calib_images/*.jpg"
OUT_FILE     = "calib.npz"

PREVIEW      = False             # set True kalau mau lihat jendela
RESIZE_MAX_W = 1600              # deteksi di resolusi diperkecil -> cepat & stabil
PER_IMAGE_SOFT_TIMEOUT = 3.0     # deteksi per gambar dibatasi ~3 dtk (soft, via fallback)
LOG_EVERY    = 1

def collect_object_points(board_size, square_size):
    objp = np.zeros((board_size[0]*board_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:board_size[0], 0:board_size[1]].T.reshape(-1, 2)
    objp *= square_size
    return objp

def detect_corners_fast_then_full(img_gray_small, pattern):
    """Tahap 1: FAST_CHECK di gambar kecil. Kalau ketemu -> lanjut tahap 2 di gambar asli."""
    flags_fast = cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    return cv2.findChessboardCorners(img_gray_small, pattern, flags_fast)

def detect_corners_full(img_gray_small, pattern):
    """Tahap 2: mode penuh di gambar kecil (lebih akurat)."""
    flags_full = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_EXHAUSTIVE
    return cv2.findChessboardCorners(img_gray_small, pattern, flags_full)

def refine_on_fullres(gray_full, corners_fullres_init):
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
    return cv2.cornerSubPix(gray_full, corners_fullres_init, (11,11), (-1,-1), crit)

def main():
    images = sorted(glob.glob(IMAGES_GLOB))
    if not images:
        print("⚠️ Tidak menemukan gambar di 'calib_images'.")
        return

    objpoints, imgpoints, used = [], [], []
    objp = collect_object_points(CHESSBOARD, SQUARE_SIZE)

    start_all = time.time()
    for i, fname in enumerate(images):
        img = cv2.imread(fname)
        if img is None:
            print(f"⚠️ Gagal load: {fname}")
            continue

        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # downscale buat deteksi awal
        scale = 1.0
        if w > RESIZE_MAX_W:
            scale = RESIZE_MAX_W / float(w)
            small = cv2.resize(gray, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
        else:
            small = gray

        t0 = time.time()
        found = False; corners = None

        # Tahap cepat (FAST_CHECK)
        fast_ok, fast_corners = detect_corners_fast_then_full(small, CHESSBOARD)
        if fast_ok:
            # Tahap penuh (lebih akurat) di ukuran kecil
            full_ok, full_corners = detect_corners_full(small, CHESSBOARD)
            if full_ok:
                # skala ke resolusi asli
                corners_fullres_init = full_corners / scale
                # refine di resolusi asli
                corners_refined = refine_on_fullres(gray, corners_fullres_init)
                found, corners = True, corners_refined

        # Soft timeout fallback: kalau belum ketemu dan sudah > timeout, lanjut ke gambar berikutnya
        if (not found) and (time.time() - t0 > PER_IMAGE_SOFT_TIMEOUT):
            print(f"⏭️  Skip (timeout ~{PER_IMAGE_SOFT_TIMEOUT}s): {os.path.basename(fname)}")
        elif not found:
            # Satu usaha lagi: langsung coba full di resolusi kecil (tanpa fast)
            full_ok2, full_corners2 = detect_corners_full(small, CHESSBOARD)
            if full_ok2:
                corners_fullres_init = full_corners2 / scale
                corners_refined = refine_on_fullres(gray, corners_fullres_init)
                found, corners = True, corners_refined

        if found:
            objpoints.append(objp.copy())
            imgpoints.append(corners)
            used.append(fname)

            if PREVIEW:
                dbg = img.copy()
                cv2.drawChessboardCorners(dbg, CHESSBOARD, corners, True)
                cv2.imshow("found", dbg)
                # non-blocking; ESC untuk batal batch
                if (cv2.waitKey(1) & 0xFF) == 27:
                    break

            if (i % LOG_EVERY) == 0:
                print(f"✅ {i+1}/{len(images)} found: {os.path.basename(fname)}")
        else:
            print(f"⚠️  {i+1}/{len(images)} not found: {os.path.basename(fname)}")

    if PREVIEW:
        cv2.destroyAllWindows()

    if not objpoints:
        print("❌ Tidak ada pasangan titik. Cek CHESSBOARD / kualitas gambar.")
        return

    img_size = (gray.shape[1], gray.shape[0])
    print(f"\nMulai calibrateCamera() dengan {len(objpoints)} gambar...")
    rms, K, distCoeffs, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, img_size, None, None)

    print("\n===== HASIL KALIBRASI =====")
    print("RMS re-projection error:", rms)
    print("K (camera matrix):\n", K)
    print("distCoeffs:\n", distCoeffs.ravel())

    np.savez(OUT_FILE, K=K, distCoeffs=distCoeffs, rvecs=rvecs, tvecs=tvecs, image_files=np.array(used))
    print(f"✅ Disimpan: {OUT_FILE}")
    print(f"⏱️  Total waktu: {time.time() - start_all:.2f}s | Gambar dipakai: {len(used)}/{len(images)}")

if __name__ == "__main__":
    main()
