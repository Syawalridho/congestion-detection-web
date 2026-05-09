import cv2
import math
import numpy as np
from ultralytics import YOLO

try:
    from src.config import (
        VIDEO_PATH,
        MODEL_SEG_PATH,
        RESIZE,
        CONF_SEG,
        ROI_INIT_FRAMES,
        ROI_VOTE_RATIO,
        ROI_MORPH_KERNEL,
        ROI_MIN_AREA,
        ROI_COLOR,
        ALPHA_ROI,
    )
except ImportError:
    import sys
    import os
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from config import (
        VIDEO_PATH,
        MODEL_SEG_PATH,
        RESIZE,
        CONF_SEG,
        ROI_INIT_FRAMES,
        ROI_VOTE_RATIO,
        ROI_MORPH_KERNEL,
        ROI_MIN_AREA,
        ROI_COLOR,
        ALPHA_ROI,
    )


class SegROI:
    """
    Modul gabungan segmentasi jalan + pembentukan ROI statis.
    Cocok untuk tahap awal jika ROI memang berasal dari hasil segmentasi.
    """

    def __init__(self):
        self.model = YOLO(MODEL_SEG_PATH)

    @staticmethod
    def resize_frame(frame, size):
        if size is None:
            return frame
        return cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def clean_mask(mask, kernel_size=7, min_area=5000):
        """
        Rapikan mask:
        - tutup lubang kecil
        - buang noise kecil
        - hapus blob kecil
        """
        mask_u8 = (mask > 0).astype(np.uint8) * 255

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )

        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask_u8, connectivity=8
        )

        cleaned = np.zeros_like(mask_u8)

        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= min_area:
                cleaned[labels == i] = 255

        return (cleaned > 0).astype(np.uint8)

    @staticmethod
    def overlay_mask(frame, mask, color=(0, 255, 0), alpha=0.3):
        """
        Tampilkan overlay warna hanya di area mask.
        """
        out = frame.copy()

        if np.any(mask == 1):
            color_layer = np.zeros_like(out)
            color_layer[:] = color
            blended = cv2.addWeighted(out, 1.0, color_layer, alpha, 0.0)
            out[mask == 1] = blended[mask == 1]

        return out

    @staticmethod
    def point_in_mask(mask, x, y):
        """
        Cek apakah titik (x, y) ada di dalam ROI mask.
        """
        h, w = mask.shape[:2]
        if x < 0 or x >= w or y < 0 or y >= h:
            return False
        return mask[y, x] == 1

    def segment_single_frame(self, frame):
        """
        Segmentasi 1 frame -> hasil mask jalan biner.
        """
        frame = self.resize_frame(frame, RESIZE)
        h, w = frame.shape[:2]

        result = self.model.predict(
            frame,
            conf=CONF_SEG,
            imgsz=640,
            verbose=False
        )[0]

        mask = np.zeros((h, w), dtype=np.uint8)

        if result.masks is not None:
            data = result.masks.data.cpu().numpy()  # (N, h', w')
            union = (np.sum(data, axis=0) > 0.5).astype(np.uint8)
            mask = cv2.resize(union, (w, h), interpolation=cv2.INTER_NEAREST)

        return mask

    def build_static_roi_mask(self, cap):
        """
        Bangun ROI statis dari beberapa frame awal video.
        ROI ini lalu dipakai terus sampai video selesai.
        """
        collected_masks = []
        used_frames = 0

        print(f"[INFO] Membangun ROI awal dari {ROI_INIT_FRAMES} frame...")

        for i in range(ROI_INIT_FRAMES):
            ret, frame = cap.read()
            if not ret:
                break

            mask = self.segment_single_frame(frame)
            collected_masks.append(mask)
            used_frames += 1

            print(f"[INFO] Segmentasi frame awal {i + 1}/{ROI_INIT_FRAMES}")

        if used_frames == 0:
            raise RuntimeError("Gagal membangun ROI awal: frame awal tidak terbaca.")

        stack = np.stack(collected_masks, axis=0)
        votes = np.sum(stack, axis=0)

        min_votes = max(1, math.ceil(used_frames * ROI_VOTE_RATIO))
        roi_mask = (votes >= min_votes).astype(np.uint8)

        roi_mask = self.clean_mask(
            roi_mask,
            kernel_size=ROI_MORPH_KERNEL,
            min_area=ROI_MIN_AREA
        )

        print("[INFO] ROI awal selesai dibuat.")
        return roi_mask

    def apply_overlay(self, frame, roi_mask):
        return self.overlay_mask(
            frame,
            roi_mask,
            color=ROI_COLOR,
            alpha=ALPHA_ROI
        )


def run_seg_roi_only():
    """
    Jalankan file ini secara mandiri untuk preview ROI hasil segmentasi.
    """
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video: {VIDEO_PATH}")

    seg_roi = SegROI()

    # Bangun ROI sekali di awal
    roi_mask = seg_roi.build_static_roi_mask(cap)

    # Reset ke awal video
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    print("[INFO] Menampilkan ROI hasil segmentasi. Tekan q untuk keluar.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = seg_roi.resize_frame(frame, RESIZE)
        vis = seg_roi.apply_overlay(frame, roi_mask)

        cv2.imshow("ROI Mask (Frozen)", (roi_mask * 255).astype(np.uint8))
        cv2.imshow("Seg ROI Preview", vis)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_seg_roi_only()