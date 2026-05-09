import os, glob
import cv2
import numpy as np
import matplotlib.pyplot as plt

CALIB_FILE   = "calib.npz"
IMAGES_GLOB  = "calib_images/*.jpg"
CHESSBOARD   = (8, 5)   # sama seperti calibrate.py
OUT_DIR      = "calib_viz"
N_SAMPLES    = 6        # berapa foto contoh yang ditampilkan di montage

os.makedirs(OUT_DIR, exist_ok=True)

def draw_corners_and_save_montage(image_files, K, dist):
    # pilih beberapa gambar pertama yang ada di calib.npz (atau dari folder)
    picks = image_files[:N_SAMPLES] if len(image_files) else sorted(glob.glob(IMAGES_GLOB))[:N_SAMPLES]
    tiles = []

    for f in picks:
        img = cv2.imread(f)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        ok, corners = cv2.findChessboardCorners(gray, CHESSBOARD, flags)
        dbg = img.copy()
        if ok:
            cv2.cornerSubPix(gray, corners, (11,11), (-1,-1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3))
            cv2.drawChessboardCorners(dbg, CHESSBOARD, corners, ok)
            cv2.putText(dbg, "FOUND", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
        else:
            cv2.putText(dbg, "NOT FOUND", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)

        dbg = cv2.resize(dbg, (0,0), fx=0.5, fy=0.5)
        tiles.append(dbg)

    if not tiles:
        print("No tiles generated (maybe images not found).")
        return

    # buat grid montage sederhana
    cols = min(3, len(tiles))
    rows = int(np.ceil(len(tiles) / cols))
    h, w = tiles[0].shape[:2]
    canvas = np.zeros((rows*h, cols*w, 3), dtype=np.uint8)

    for idx, t in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        canvas[r*h:(r+1)*h, c*w:(c+1)*w] = t

    outpath = os.path.join(OUT_DIR, "01_corners_montage.png")
    cv2.imwrite(outpath, canvas)
    print("Saved:", outpath)

def undistort_before_after(image_files, K, dist):
    if len(image_files) == 0:
        image_files = sorted(glob.glob(IMAGES_GLOB))
    if len(image_files) == 0:
        return

    img = cv2.imread(image_files[0])
    if img is None:
        return

    h, w = img.shape[:2]
    newK, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w,h), alpha=0)  # alpha=0 crop maksimal
    und = cv2.undistort(img, K, dist, None, newK)

    # tambah grid biar distorsi keliatan
    def add_grid(im, step=60):
        im2 = im.copy()
        for x in range(0, im2.shape[1], step):
            cv2.line(im2, (x,0), (x,im2.shape[0]), (255,255,255), 1)
        for y in range(0, im2.shape[0], step):
            cv2.line(im2, (0,y), (im2.shape[1],y), (255,255,255), 1)
        return im2

    before = add_grid(img)
    after  = add_grid(und)

    # gabung side-by-side
    before = cv2.resize(before, (0,0), fx=0.6, fy=0.6)
    after  = cv2.resize(after,  (before.shape[1], before.shape[0]))
    combo  = np.hstack([before, after])

    outpath = os.path.join(OUT_DIR, "02_undistort_before_after.png")
    cv2.imwrite(outpath, combo)
    print("Saved:", outpath)

def compute_reprojection_errors(objpoints, imgpoints, rvecs, tvecs, K, dist):
    per_img = []
    for i in range(len(objpoints)):
        proj, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, dist)
        proj = proj.reshape(-1,2)
        gt   = imgpoints[i].reshape(-1,2)
        err  = np.sqrt(np.mean(np.sum((gt - proj)**2, axis=1)))  # RMSE pixel
        per_img.append(err)
    return np.array(per_img)

def plot_errors(per_img_err, image_files):
    plt.figure()
    x = np.arange(len(per_img_err))
    plt.bar(x, per_img_err)
    plt.axhline(per_img_err.mean(), linestyle='--')
    plt.title("Reprojection Error per Image (px)")
    plt.xlabel("Image index")
    plt.ylabel("RMSE (pixel)")
    plt.tight_layout()
    outpath = os.path.join(OUT_DIR, "03_reprojection_error_bar.png")
    plt.savefig(outpath, dpi=200)
    plt.close()
    print("Saved:", outpath)

    # simpan ringkasannya jadi txt (buat slide angka)
    summary = os.path.join(OUT_DIR, "calib_summary.txt")
    with open(summary, "w", encoding="utf-8") as f:
        f.write(f"Mean reprojection RMSE (px): {per_img_err.mean():.4f}\n")
        f.write(f"Std  reprojection RMSE (px): {per_img_err.std():.4f}\n")
        f.write(f"Min  reprojection RMSE (px): {per_img_err.min():.4f}\n")
        f.write(f"Max  reprojection RMSE (px): {per_img_err.max():.4f}\n")
        f.write(f"Images used: {len(image_files)}\n")
    print("Saved:", summary)

def main():
    data = np.load(CALIB_FILE, allow_pickle=True)
    K = data["K"]
    dist = data["distCoeffs"]
    rvecs = data["rvecs"]
    tvecs = data["tvecs"]
    image_files = data["image_files"].tolist() if "image_files" in data else []

    print("K:\n", K)
    print("dist:", dist.ravel())

    # reconstruct objpoints/imgpoints from stored chessboard corners?
    # Catatan: calib.npz dari script kamu belum menyimpan objpoints/imgpoints.
    # Jadi untuk plot reprojection error kita deteksi ulang corners pada image_files.

    objpoints, imgpoints = [], []
    objp = np.zeros((CHESSBOARD[0]*CHESSBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHESSBOARD[0], 0:CHESSBOARD[1]].T.reshape(-1, 2)

    for f in image_files:
        img = cv2.imread(f)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCorners(gray, CHESSBOARD,
                    cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            continue
        cv2.cornerSubPix(gray, corners, (11,11), (-1,-1),
                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3))
        objpoints.append(objp.copy())
        imgpoints.append(corners.copy())

    # A) corners montage
    draw_corners_and_save_montage(image_files, K, dist)

    # B) undistort before/after
    undistort_before_after(image_files, K, dist)

    # C) reprojection error plot (kalau jumlah rvec/tvec cocok)
    if len(objpoints) == len(rvecs) == len(tvecs):
        errs = compute_reprojection_errors(objpoints, imgpoints, rvecs, tvecs, K, dist)
        plot_errors(errs, image_files)
    else:
        print("Skip reprojection plot: jumlah objpoints/imgpoints tidak sama dengan rvecs/tvecs.")
        print("Biasanya terjadi jika ada gambar yang dulu dipakai kalibrasi tapi sekarang gagal dideteksi ulang.")

if __name__ == "__main__":
    main()
