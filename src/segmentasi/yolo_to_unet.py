import os, glob, cv2, numpy as np

IM_DIR = "images"          # folder gambar
LBL_DIR = "labels"          # folder .txt YOLOv8-seg
OUT_MASK_DIR = "masks"      # folder output mask
os.makedirs(OUT_MASK_DIR, exist_ok=True)

def read_label_txt(txt_path):
    polys = []  # list of (class_id, [(x1,y1),...])
    with open(txt_path, "r") as f:
        for line in f:
            vals = line.strip().split()
            if len(vals) < 6:  # butuh minimal class + bbox + 2 titik poligon
                continue
            cls = int(float(vals[0]))
            # bbox: xc,yc,w,h = vals[1:5] -> tidak dipakai untuk mask
            coords = list(map(float, vals[5:]))  # x1 y1 x2 y2 ... (normalized)
            pts = [(coords[i], coords[i+1]) for i in range(0, len(coords), 2)]
            polys.append((cls, pts))
    return polys

img_paths = sorted(glob.glob(os.path.join(IM_DIR, "*.*")))
for ip in img_paths:
    name = os.path.splitext(os.path.basename(ip))[0]
    txt = os.path.join(LBL_DIR, name + ".txt")

    img = cv2.imread(ip)
    if img is None:
        print("Skip (cannot read):", ip); continue
    H, W = img.shape[:2]

    mask = np.zeros((H, W), dtype=np.uint8)  # 0 = background
    if os.path.isfile(txt):
        for cls, pts_norm in read_label_txt(txt):
            # denormalisasi
            pts_pix = np.array([[int(round(x*W)), int(round(y*H))] for x,y in pts_norm], dtype=np.int32)
            cv2.fillPoly(mask, [pts_pix], color=cls if cls > 0 else 1)  # jika hanya 1 kelas, pakai 1
            # Jika multi-class: 'color=cls' sudah benar (0 disimpan untuk background).
    else:
        # tidak ada label -> biarkan mask = 0
        pass

    out_path = os.path.join(OUT_MASK_DIR, name + ".png")
    cv2.imwrite(out_path, mask)

print("Done. Masks saved to:", OUT_MASK_DIR)
