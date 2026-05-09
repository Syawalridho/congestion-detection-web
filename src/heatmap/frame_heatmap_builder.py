import cv2
import numpy as np


class FrameHeatmapBuilder:
    def __init__(
        self,
        frame_size,
        slow_speed_kmh=12.0,
        alpha=0.50,
        blur_sigma=7,
        roi_mask=None,
        use_bbox_area=True,
        min_speed_for_freeflow=25.0,
    ):
        self.frame_w, self.frame_h = frame_size
        self.slow_speed_kmh = float(slow_speed_kmh)
        self.min_speed_for_freeflow = float(min_speed_for_freeflow)
        self.alpha = float(alpha)
        self.blur_sigma = blur_sigma
        self.use_bbox_area = use_bbox_area

        self.slow_heat = np.zeros((self.frame_h, self.frame_w), dtype=np.float32)
        self.dwell_heat = np.zeros((self.frame_h, self.frame_w), dtype=np.float32)

        self.speed_sum = np.zeros((self.frame_h, self.frame_w), dtype=np.float32)
        self.speed_count = np.zeros((self.frame_h, self.frame_w), dtype=np.float32)

        self.roi_mask = None
        if roi_mask is not None:
            self.set_roi_mask(roi_mask)

    def set_roi_mask(self, roi_mask):
        if roi_mask is None:
            self.roi_mask = None
            return

        if roi_mask.shape[:2] != (self.frame_h, self.frame_w):
            roi_mask = cv2.resize(
                roi_mask.astype(np.uint8),
                (self.frame_w, self.frame_h),
                interpolation=cv2.INTER_NEAREST,
            )

        self.roi_mask = (roi_mask > 0).astype(np.uint8)

    def _clip_bbox(self, bbox):
        x1, y1, x2, y2 = bbox

        x1 = max(0, min(int(x1), self.frame_w - 1))
        y1 = max(0, min(int(y1), self.frame_h - 1))
        x2 = max(0, min(int(x2), self.frame_w - 1))
        y2 = max(0, min(int(y2), self.frame_h - 1))

        if x2 <= x1 or y2 <= y1:
            return None

        return x1, y1, x2, y2

    def _add_bbox_heat(self, heatmap, bbox, value):
        bbox = self._clip_bbox(bbox)
        if bbox is None:
            return

        x1, y1, x2, y2 = bbox

        if self.roi_mask is None:
            heatmap[y1:y2 + 1, x1:x2 + 1] += float(value)
            return

        roi_crop = self.roi_mask[y1:y2 + 1, x1:x2 + 1]
        crop = heatmap[y1:y2 + 1, x1:x2 + 1]
        crop[roi_crop > 0] += float(value)

    def _add_center_heat(self, heatmap, center, value):
        cx, cy = center
        cx, cy = int(cx), int(cy)

        if cx < 0 or cy < 0 or cx >= self.frame_w or cy >= self.frame_h:
            return

        if self.roi_mask is not None and self.roi_mask[cy, cx] == 0:
            return

        heatmap[cy, cx] += float(value)

    def update(self, obj, dt):
        bbox = obj.get("bbox", None)
        center = obj.get("center", None)
        speed_kmh = obj.get("speed_kmh", None)

        if bbox is None and center is None:
            return

        # dwell = lokasi kendaraan pernah berada
        if self.use_bbox_area and bbox is not None:
            self._add_bbox_heat(self.dwell_heat, bbox, dt)
        elif center is not None:
            self._add_center_heat(self.dwell_heat, center, dt)

        if speed_kmh is None:
            return

        speed_kmh = float(speed_kmh)

        hits = obj.get("hits", 0)
        lost_frames = obj.get("lost_frames", 0)

        # speed awal tracking sering 0 / belum stabil
        if hits < 15:
            return

        # kalau baru muncul lagi setelah sempat hilang, jangan langsung dihitung
        if lost_frames > 0:
            return

        # abaikan speed sangat kecil yang biasanya noise awal
        if speed_kmh <= 1.0:
            return

        # ini kunci penting:
        # kendaraan lancar tidak menambah congestion heat
        if speed_kmh >= self.slow_speed_kmh:
            slow_factor = 0.0
        else:
            slow_factor = (self.slow_speed_kmh - speed_kmh) / max(self.slow_speed_kmh, 1e-6)
            slow_factor = np.clip(slow_factor, 0.0, 1.0)

        slow_value = dt * slow_factor

        if slow_value > 0:
            if self.use_bbox_area and bbox is not None:
                self._add_bbox_heat(self.slow_heat, bbox, slow_value)
            elif center is not None:
                self._add_center_heat(self.slow_heat, center, slow_value)

        # speed map hanya untuk visual speed distribution
        if self.use_bbox_area and bbox is not None:
            self._add_bbox_heat(self.speed_sum, bbox, speed_kmh)
            self._add_bbox_heat(self.speed_count, bbox, 1.0)
        elif center is not None:
            self._add_center_heat(self.speed_sum, center, speed_kmh)
            self._add_center_heat(self.speed_count, center, 1.0)

    def get_avg_speed(self):
        avg = np.zeros_like(self.speed_sum, dtype=np.float32)
        mask = self.speed_count > 0
        avg[mask] = self.speed_sum[mask] / self.speed_count[mask]
        return avg

    def _normalize_percentile(self, heat, percentile=98):
        if self.roi_mask is not None:
            valid = heat[self.roi_mask > 0]
        else:
            valid = heat.reshape(-1)

        valid = valid[valid > 0]

        if len(valid) == 0:
            return np.zeros_like(heat, dtype=np.uint8)

        vmax = np.percentile(valid, percentile)
        vmax = max(vmax, 1e-6)

        norm = np.clip(heat / vmax, 0.0, 1.0)
        return (norm * 255).astype(np.uint8)

    def make_overlay(self, base_frame, mode="slow"):
        if mode == "slow":
            heat = self.slow_heat.copy()

            # base tipis supaya ROI jalan tidak kosong-kosong
            if self.roi_mask is not None:
                base_value = 0.09 # BACKGROUND AREA 
                heat[self.roi_mask > 0] += base_value

        elif mode == "dwell":
            heat = self.dwell_heat.copy()

            if self.roi_mask is not None:
                base_value = 0.08
                heat[self.roi_mask > 0] += base_value

        elif mode == "speed":
            avg_speed = self.get_avg_speed()
            heat = np.zeros_like(avg_speed, dtype=np.float32)

            mask = self.speed_count > 0
            heat[mask] = 1.0 - np.clip(
                avg_speed[mask] / max(self.min_speed_for_freeflow, 1e-6),
                0.0,
                1.0,
            )

            # area ROI yang belum ada data diberi nilai dasar kecil
            if self.roi_mask is not None:
                heat[self.roi_mask > 0] = np.maximum(heat[self.roi_mask > 0], 0.10)

        else:
            raise ValueError("mode harus 'slow', 'dwell', atau 'speed'")

        if self.roi_mask is not None:
            heat[self.roi_mask == 0] = 0

        norm = self._normalize_percentile(heat, percentile=98)

        if self.blur_sigma and self.blur_sigma > 0:
            norm = cv2.GaussianBlur(
                norm,
                (0, 0),
                sigmaX=self.blur_sigma,
                sigmaY=self.blur_sigma,
            )

        if self.roi_mask is not None:
            norm[self.roi_mask == 0] = 0

        heat_color = cv2.applyColorMap(norm, cv2.COLORMAP_JET)

        blended = cv2.addWeighted(
            base_frame,
            1.0 - self.alpha,
            heat_color,
            self.alpha,
            0,
        )

        result = base_frame.copy()

        # overlay semua ROI, bukan hanya titik yang ada kendaraan
        if self.roi_mask is not None:
            mask_overlay = self.roi_mask > 0
        else:
            mask_overlay = norm > 8

        result[mask_overlay] = blended[mask_overlay]

        return result

    def save_overlay(self, base_frame, output_path, mode="slow"):
        overlay = self.make_overlay(base_frame, mode=mode)
        cv2.imwrite(output_path, overlay)