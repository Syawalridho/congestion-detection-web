import math
import cv2
import numpy as np


class HeatmapBuilder:
    def __init__(self, world_bounds, grid_size_m=1.5, slow_speed_kmh=15.0):
        self.min_x, self.max_x, self.min_y, self.max_y = world_bounds
        self.grid_size_m = grid_size_m
        self.slow_speed_kmh = slow_speed_kmh

        self.grid_w = max(1, int(math.ceil((self.max_x - self.min_x) / grid_size_m)))
        self.grid_h = max(1, int(math.ceil((self.max_y - self.min_y) / grid_size_m)))

        self.dwell_heat = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.slow_heat = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)

        self.speed_sum = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.speed_count = np.zeros((self.grid_h, self.grid_w), dtype=np.int32)

    def world_to_grid(self, x, y):
        if not (self.min_x <= x <= self.max_x and self.min_y <= y <= self.max_y):
            return None

        gx = int((x - self.min_x) / self.grid_size_m)
        gy = int((y - self.min_y) / self.grid_size_m)

        gx = np.clip(gx, 0, self.grid_w - 1)
        gy = np.clip(gy, 0, self.grid_h - 1)

        return gx, gy

    def update(self, x, y, speed_kmh, dt):
        grid = self.world_to_grid(x, y)
        if grid is None:
            return

        gx, gy = grid

        self.dwell_heat[gy, gx] += dt

        if speed_kmh is not None:
            slow_factor = (self.slow_speed_kmh - speed_kmh) / max(self.slow_speed_kmh, 1e-6)
            slow_factor = np.clip(slow_factor, 0.0, 1.0)

            self.slow_heat[gy, gx] += dt * slow_factor
            self.speed_sum[gy, gx] += speed_kmh
            self.speed_count[gy, gx] += 1

    def get_average_speed_grid(self):
        avg = np.zeros_like(self.speed_sum, dtype=np.float32)
        mask = self.speed_count > 0
        avg[mask] = self.speed_sum[mask] / self.speed_count[mask]
        return avg

    def save_heatmap_image(self, output_path, mode="slow"):
        if mode == "slow":
            heat = self.slow_heat
        elif mode == "dwell":
            heat = self.dwell_heat
        elif mode == "speed":
            avg_speed = self.get_average_speed_grid()
            heat = np.zeros_like(avg_speed, dtype=np.float32)
            mask = self.speed_count > 0
            max_speed = max(40.0, float(np.max(avg_speed)))
            heat[mask] = 1.0 - np.clip(avg_speed[mask] / max_speed, 0.0, 1.0)
        else:
            raise ValueError("mode harus slow, dwell, atau speed")

        if np.max(heat) <= 0:
            norm = np.zeros_like(heat, dtype=np.uint8)
        else:
            norm = (255 * heat / (np.max(heat) + 1e-12)).astype(np.uint8)

        heat_color = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        cv2.imwrite(output_path, heat_color)