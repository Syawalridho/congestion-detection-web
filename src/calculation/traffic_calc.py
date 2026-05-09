# src/analytics/traffic_analytics.py

from __future__ import annotations

import os
import json
import math
from pathlib import Path
from dataclasses import dataclass, field
from collections import defaultdict, deque
from typing import Dict, List, Tuple, Optional, Set, Any

import cv2
import numpy as np
import matplotlib.pyplot as plt


def point_in_polygon(point: Tuple[float, float], polygon: np.ndarray) -> bool:
    """Ray casting algorithm."""
    x, y = point
    inside = False
    j = len(polygon) - 1

    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]

        intersect = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi
        )
        if intersect:
            inside = not inside
        j = i

    return inside


def polygon_centroid(polygon: np.ndarray) -> Tuple[float, float]:
    return float(np.mean(polygon[:, 0])), float(np.mean(polygon[:, 1]))


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def nested_defaultdict_int():
    return defaultdict(int)


def to_builtin(obj):
    """Supaya bisa di-json-kan."""
    if isinstance(obj, defaultdict):
        return {k: to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, dict):
        return {k: to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, set):
        return list(obj)
    return obj


@dataclass
class VehicleState:
    last_pos: Optional[Tuple[float, float]] = None
    last_time: Optional[float] = None
    current_inside_zones: Set[str] = field(default_factory=set)
    visited_count_zones: Set[str] = field(default_factory=set)
    entry_zone: Optional[str] = None
    exit_zone: Optional[str] = None
    turn_counted: bool = False
    last_speed_sample_time_by_zone: Dict[str, float] = field(default_factory=dict)
    history: deque = field(default_factory=lambda: deque(maxlen=1200))


class TrafficAnalytics:
    def __init__(
        self,
        fps: float,
        world_bounds: Tuple[float, float, float, float],
        zones: Dict[str, List[Tuple[float, float]]],
        entry_zones: Set[str],
        exit_zones: Set[str],
        count_zones: Optional[Set[str]] = None,
        grid_size_m: float = 1.5,
        slow_speed_kmh: float = 15.0,
        sample_speed_every_sec: float = 1.0,
        output_dir: str = "output/analytics",
    ):
        self.fps = float(fps)
        self.min_x, self.max_x, self.min_y, self.max_y = world_bounds
        self.grid_size_m = float(grid_size_m)
        self.slow_speed_kmh = float(slow_speed_kmh)
        self.sample_speed_every_sec = float(sample_speed_every_sec)
        self.output_dir = Path(output_dir)

        ensure_dir(self.output_dir)

        self.zones = {name: np.array(poly, dtype=np.float32) for name, poly in zones.items()}
        self.entry_zones = set(entry_zones)
        self.exit_zones = set(exit_zones)
        self.count_zones = set(count_zones) if count_zones is not None else set(self.zones.keys())

        self.grid_w = max(1, int(math.ceil((self.max_x - self.min_x) / self.grid_size_m)))
        self.grid_h = max(1, int(math.ceil((self.max_y - self.min_y) / self.grid_size_m)))

        # Heatmap arrays
        self.dwell_heat = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.slow_heat = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.speed_sum = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.speed_count = np.zeros((self.grid_h, self.grid_w), dtype=np.int32)

        # Per-zone stats
        self.zone_total_counts = defaultdict(int)  # unique vehicle count masuk ke zona
        self.zone_counts_by_minute = defaultdict(lambda: defaultdict(int))

        self.zone_speed_samples = defaultdict(list)
        self.zone_speed_samples_by_minute = defaultdict(lambda: defaultdict(list))

        # Turning movement
        self.turn_counts = defaultdict(lambda: defaultdict(int))

        # Vehicle states
        self.vehicles: Dict[int, VehicleState] = {}

    # =========================================================
    # Utility getters
    # =========================================================
    def _extract_track_id(self, obj: Dict[str, Any]) -> Optional[int]:
        for key in ("id", "track_id", "tracker_id"):
            if key in obj:
                try:
                    return int(obj[key])
                except Exception:
                    return None
        return None

    def _extract_point(self, obj: Dict[str, Any]) -> Optional[Tuple[float, float]]:
        # world coordinate dulu
        if "world_point" in obj and obj["world_point"] is not None:
            p = obj["world_point"]
            return float(p[0]), float(p[1])

        if "world_xy" in obj and obj["world_xy"] is not None:
            p = obj["world_xy"]
            return float(p[0]), float(p[1])

        if "center_world" in obj and obj["center_world"] is not None:
            p = obj["center_world"]
            return float(p[0]), float(p[1])

        if "world_x" in obj and "world_y" in obj:
            return float(obj["world_x"]), float(obj["world_y"])

        if "metric_x" in obj and "metric_y" in obj:
            return float(obj["metric_x"]), float(obj["metric_y"])

        # fallback pixel
        if "center" in obj and obj["center"] is not None:
            p = obj["center"]
            return float(p[0]), float(p[1])

        if "cx" in obj and "cy" in obj:
            return float(obj["cx"]), float(obj["cy"])

        return None

    def _extract_speed_kmh(self, obj: Dict[str, Any]) -> Optional[float]:
        if "speed_kmh" in obj and obj["speed_kmh"] is not None:
            return float(obj["speed_kmh"])
        if "kmh" in obj and obj["kmh"] is not None:
            return float(obj["kmh"])
        if "speed_ms" in obj and obj["speed_ms"] is not None:
            return float(obj["speed_ms"]) * 3.6
        return None

    def _world_to_grid(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        if not (self.min_x <= x <= self.max_x and self.min_y <= y <= self.max_y):
            return None

        gx = int((x - self.min_x) / self.grid_size_m)
        gy = int((y - self.min_y) / self.grid_size_m)

        gx = np.clip(gx, 0, self.grid_w - 1)
        gy = np.clip(gy, 0, self.grid_h - 1)

        return gx, gy

    def _world_to_canvas(
        self, x: float, y: float, canvas_w: int, canvas_h: int
    ) -> Tuple[int, int]:
        nx = (x - self.min_x) / (self.max_x - self.min_x + 1e-12)
        ny = (y - self.min_y) / (self.max_y - self.min_y + 1e-12)

        px = int(nx * (canvas_w - 1))
        py = int((1.0 - ny) * (canvas_h - 1))
        return px, py

    def _arm_name(self, zone_name: str) -> str:
        return zone_name.split("_")[0]

    def _minute_bucket(self, time_sec: float) -> int:
        return int(time_sec // 60)

    # =========================================================
    # Main update
    # =========================================================
    def update(self, objects: List[Dict[str, Any]], frame_idx: int) -> None:
        time_sec = frame_idx / self.fps

        for obj in objects:
            track_id = self._extract_track_id(obj)
            point = self._extract_point(obj)
            speed_kmh = self._extract_speed_kmh(obj)

            if track_id is None or point is None:
                continue

            x, y = point
            state = self.vehicles.setdefault(track_id, VehicleState())

            # dt
            if state.last_time is None:
                dt = 1.0 / self.fps
            else:
                dt = max(1.0 / self.fps, time_sec - state.last_time)

            # ---------- Heatmap ----------
            grid = self._world_to_grid(x, y)
            if grid is not None:
                gx, gy = grid
                self.dwell_heat[gy, gx] += dt

                if speed_kmh is not None:
                    # Bobot kemacetan lokal: makin lambat makin besar
                    slow_factor = np.clip(
                        (self.slow_speed_kmh - speed_kmh) / max(self.slow_speed_kmh, 1e-6),
                        0.0,
                        1.0,
                    )
                    self.slow_heat[gy, gx] += dt * slow_factor
                    self.speed_sum[gy, gx] += speed_kmh
                    self.speed_count[gy, gx] += 1

            # ---------- Zone membership ----------
            inside_now = set()
            for zone_name, poly in self.zones.items():
                if point_in_polygon((x, y), poly):
                    inside_now.add(zone_name)

            entered_zones = inside_now - state.current_inside_zones
            state.current_inside_zones = inside_now

            # ---------- Count kendaraan per ruas ----------
            minute_bucket = self._minute_bucket(time_sec)
            for zone_name in entered_zones:
                if zone_name in self.count_zones and zone_name not in state.visited_count_zones:
                    self.zone_total_counts[zone_name] += 1
                    self.zone_counts_by_minute[zone_name][minute_bucket] += 1
                    state.visited_count_zones.add(zone_name)

            # ---------- Entry / Exit untuk turning movement ----------
            for zone_name in entered_zones:
                if zone_name in self.entry_zones and state.entry_zone is None:
                    state.entry_zone = zone_name

            for zone_name in entered_zones:
                if (
                    zone_name in self.exit_zones
                    and state.entry_zone is not None
                    and not state.turn_counted
                ):
                    # jangan hitung kalau arm-nya sama (misal noise / u-turn yang tidak ingin dihitung)
                    if self._arm_name(zone_name) != self._arm_name(state.entry_zone):
                        self.turn_counts[state.entry_zone][zone_name] += 1
                        state.exit_zone = zone_name
                        state.turn_counted = True

            # ---------- Speed samples per zone ----------
            if speed_kmh is not None:
                for zone_name in inside_now:
                    if zone_name not in self.count_zones:
                        continue

                    last_sample = state.last_speed_sample_time_by_zone.get(zone_name, -1e9)
                    if (time_sec - last_sample) >= self.sample_speed_every_sec:
                        self.zone_speed_samples[zone_name].append(speed_kmh)
                        self.zone_speed_samples_by_minute[zone_name][minute_bucket].append(speed_kmh)
                        state.last_speed_sample_time_by_zone[zone_name] = time_sec

            # ---------- History per kendaraan ----------
            state.history.append({
                "time_sec": time_sec,
                "x": x,
                "y": y,
                "speed_kmh": speed_kmh
            })

            state.last_pos = (x, y)
            state.last_time = time_sec

    # =========================================================
    # Heatmap
    # =========================================================
    def get_average_speed_grid(self) -> np.ndarray:
        avg = np.zeros_like(self.speed_sum, dtype=np.float32)
        mask = self.speed_count > 0
        avg[mask] = self.speed_sum[mask] / self.speed_count[mask]
        return avg

    def _make_base_canvas(self, canvas_w=900, canvas_h=900) -> np.ndarray:
        img = np.full((canvas_h, canvas_w, 3), 235, dtype=np.uint8)

        # draw zones
        for zone_name, poly in self.zones.items():
            pts = np.array(
                [self._world_to_canvas(x, y, canvas_w, canvas_h) for x, y in poly],
                dtype=np.int32
            )
            cv2.polylines(img, [pts], isClosed=True, color=(60, 60, 60), thickness=2)

            cx, cy = polygon_centroid(poly)
            px, py = self._world_to_canvas(cx, cy, canvas_w, canvas_h)
            cv2.putText(
                img, zone_name, (px - 30, py),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1, cv2.LINE_AA
            )

        return img

    def save_heatmap(
        self,
        filename: str = "heatmap_congestion.png",
        mode: str = "slow",
        canvas_w: int = 900,
        canvas_h: int = 900,
    ) -> str:
        """
        mode:
            - 'slow' : heatmap kemacetan (disarankan)
            - 'dwell': lama kendaraan berada di lokasi
            - 'speed': kecepatan rata-rata spasial
        """
        base = self._make_base_canvas(canvas_w, canvas_h)

        if mode == "slow":
            heat = self.slow_heat.copy()
            title = "Congestion Heatmap (slow-time)"
        elif mode == "dwell":
            heat = self.dwell_heat.copy()
            title = "Dwell Time Heatmap"
        elif mode == "speed":
            avg_speed = self.get_average_speed_grid()
            # dibalik, supaya makin lambat makin merah
            max_sp = max(40.0, float(np.max(avg_speed)) if np.max(avg_speed) > 0 else 40.0)
            heat = np.zeros_like(avg_speed, dtype=np.float32)
            mask = self.speed_count > 0
            heat[mask] = 1.0 - np.clip(avg_speed[mask] / max_sp, 0.0, 1.0)
            title = "Average Speed Spatial Distribution"
        else:
            raise ValueError("mode harus 'slow', 'dwell', atau 'speed'")

        if np.max(heat) <= 0:
            norm = np.zeros_like(heat, dtype=np.uint8)
        else:
            norm = (255.0 * heat / (np.max(heat) + 1e-12)).astype(np.uint8)

        heat_color = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        heat_color = cv2.resize(heat_color, (canvas_w, canvas_h), interpolation=cv2.INTER_NEAREST)

        overlay = cv2.addWeighted(base, 0.35, heat_color, 0.65, 0)

        cv2.putText(
            overlay, title, (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA
        )

        out_path = str(self.output_dir / filename)
        cv2.imwrite(out_path, overlay)
        return out_path

    # =========================================================
    # Chart: count per segment
    # =========================================================
    def save_zone_count_bar_chart(self, filename: str = "zone_counts.png") -> str:
        zone_names = sorted(self.zone_total_counts.keys())
        counts = [self.zone_total_counts[z] for z in zone_names]

        plt.figure(figsize=(10, 5))
        plt.bar(zone_names, counts)
        plt.title("Jumlah Kendaraan per Ruas/Zona")
        plt.xlabel("Zona")
        plt.ylabel("Jumlah Kendaraan (ID unik)")
        plt.xticks(rotation=45)
        plt.tight_layout()

        out_path = str(self.output_dir / filename)
        plt.savefig(out_path, dpi=200)
        plt.close()
        return out_path

    def save_zone_count_timeseries(self, filename: str = "zone_counts_timeseries.png") -> str:
        plt.figure(figsize=(12, 6))

        all_minutes = set()
        for z in self.zone_counts_by_minute:
            all_minutes.update(self.zone_counts_by_minute[z].keys())

        if not all_minutes:
            all_minutes = {0}

        minutes_sorted = sorted(all_minutes)

        for zone_name in sorted(self.zone_counts_by_minute.keys()):
            vals = [self.zone_counts_by_minute[zone_name].get(m, 0) for m in minutes_sorted]
            plt.plot(minutes_sorted, vals, marker="o", label=zone_name)

        plt.title("Flow Kendaraan per Menit")
        plt.xlabel("Menit ke-")
        plt.ylabel("Jumlah kendaraan masuk zona")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        out_path = str(self.output_dir / filename)
        plt.savefig(out_path, dpi=200)
        plt.close()
        return out_path

    # =========================================================
    # Chart: speed distribution
    # =========================================================
    def save_speed_histogram(
        self,
        zone_name: str,
        filename: Optional[str] = None,
        max_speed: int = 80,
        bin_size: int = 10,
    ) -> Optional[str]:
        samples = self.zone_speed_samples.get(zone_name, [])
        if len(samples) == 0:
            return None

        bins = np.arange(0, max_speed + bin_size, bin_size)

        plt.figure(figsize=(8, 5))
        plt.hist(samples, bins=bins)
        plt.title(f"Distribusi Kecepatan - {zone_name}")
        plt.xlabel("Kecepatan (km/jam)")
        plt.ylabel("Frekuensi")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()

        if filename is None:
            filename = f"speed_hist_{zone_name}.png"

        out_path = str(self.output_dir / filename)
        plt.savefig(out_path, dpi=200)
        plt.close()
        return out_path

    # =========================================================
    # Chart: profile kendaraan tertentu
    # =========================================================
    def save_vehicle_speed_profile(self, track_id: int, filename: Optional[str] = None) -> Optional[str]:
        state = self.vehicles.get(track_id)
        if state is None or len(state.history) < 2:
            return None

        times = [p["time_sec"] for p in state.history]
        speeds = [p["speed_kmh"] if p["speed_kmh"] is not None else np.nan for p in state.history]

        # cumulative distance
        dists = [0.0]
        for i in range(1, len(state.history)):
            dx = state.history[i]["x"] - state.history[i - 1]["x"]
            dy = state.history[i]["y"] - state.history[i - 1]["y"]
            dists.append(dists[-1] + math.hypot(dx, dy))

        fig, axes = plt.subplots(2, 1, figsize=(9, 7))

        axes[0].plot(times, speeds)
        axes[0].set_title(f"Vehicle {track_id} - Speed vs Time")
        axes[0].set_xlabel("Time (s)")
        axes[0].set_ylabel("Speed (km/h)")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(dists, speeds)
        axes[1].set_title(f"Vehicle {track_id} - Speed vs Distance")
        axes[1].set_xlabel("Distance along path (m)")
        axes[1].set_ylabel("Speed (km/h)")
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        if filename is None:
            filename = f"vehicle_profile_{track_id}.png"

        out_path = str(self.output_dir / filename)
        plt.savefig(out_path, dpi=200)
        plt.close()
        return out_path

    # =========================================================
    # Turning movement map
    # =========================================================
    def _quadratic_bezier(self, p0, p1, p2, n=40):
        t = np.linspace(0, 1, n)[:, None]
        pts = ((1 - t) ** 2) * p0 + 2 * (1 - t) * t * p1 + (t ** 2) * p2
        return pts.astype(np.int32)

    def save_turning_map(
        self,
        filename: str = "turning_map.png",
        canvas_w: int = 900,
        canvas_h: int = 900,
    ) -> str:
        img = self._make_base_canvas(canvas_w, canvas_h)

        # pusat perkiraan simpang = rata-rata centroid semua zona
        all_centroids = np.array([polygon_centroid(poly) for poly in self.zones.values()], dtype=np.float32)
        cx_world = float(np.mean(all_centroids[:, 0]))
        cy_world = float(np.mean(all_centroids[:, 1]))
        center_px = np.array(self._world_to_canvas(cx_world, cy_world, canvas_w, canvas_h), dtype=np.float32)

        for entry_zone, exit_dict in self.turn_counts.items():
            if entry_zone not in self.zones:
                continue

            p0_world = polygon_centroid(self.zones[entry_zone])
            p0 = np.array(self._world_to_canvas(p0_world[0], p0_world[1], canvas_w, canvas_h), dtype=np.float32)

            for exit_zone, count in exit_dict.items():
                if count <= 0 or exit_zone not in self.zones:
                    continue

                p2_world = polygon_centroid(self.zones[exit_zone])
                p2 = np.array(self._world_to_canvas(p2_world[0], p2_world[1], canvas_w, canvas_h), dtype=np.float32)

                # control point dekat center, biar melengkung
                v = p2 - p0
                if np.linalg.norm(v) < 1e-6:
                    continue

                # geser sedikit ke arah tegak lurus supaya kurva tidak numpuk total
                perp = np.array([-v[1], v[0]], dtype=np.float32)
                perp_norm = np.linalg.norm(perp)
                if perp_norm > 1e-6:
                    perp = perp / perp_norm
                control = center_px + 40.0 * perp

                curve = self._quadratic_bezier(p0, control, p2, n=50)
                cv2.polylines(img, [curve], isClosed=False, color=(30, 30, 30), thickness=2)

                # panah di ujung
                cv2.arrowedLine(
                    img,
                    tuple(curve[-2]),
                    tuple(curve[-1]),
                    (30, 30, 30),
                    2,
                    tipLength=0.25
                )

                # teks count di tengah kurva
                mid = curve[len(curve) // 2]
                label = str(count)
                cv2.rectangle(
                    img,
                    (mid[0] - 18, mid[1] - 12),
                    (mid[0] + 18, mid[1] + 12),
                    (255, 255, 255),
                    -1
                )
                cv2.rectangle(
                    img,
                    (mid[0] - 18, mid[1] - 12),
                    (mid[0] + 18, mid[1] + 12),
                    (0, 0, 0),
                    1
                )
                cv2.putText(
                    img, label, (mid[0] - 10, mid[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA
                )

        cv2.putText(
            img, "Turning Movement Map", (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA
        )

        out_path = str(self.output_dir / filename)
        cv2.imwrite(out_path, img)
        return out_path

    # =========================================================
    # JSON export untuk web
    # =========================================================
    def export_summary_json(self, filename: str = "summary.json") -> str:
        avg_speed_grid = self.get_average_speed_grid()

        payload = {
            "world_bounds": [self.min_x, self.max_x, self.min_y, self.max_y],
            "grid_size_m": self.grid_size_m,
            "slow_speed_kmh": self.slow_speed_kmh,
            "zone_total_counts": to_builtin(self.zone_total_counts),
            "zone_counts_by_minute": to_builtin(self.zone_counts_by_minute),
            "turn_counts": to_builtin(self.turn_counts),
            "zone_speed_samples_count": {k: len(v) for k, v in self.zone_speed_samples.items()},
            "dwell_heat": self.dwell_heat.tolist(),
            "slow_heat": self.slow_heat.tolist(),
            "avg_speed_grid": avg_speed_grid.tolist(),
        }

        out_path = str(self.output_dir / filename)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        return out_path

    def save_all_default_outputs(self) -> Dict[str, Optional[str]]:
        outputs = {}
        outputs["heatmap_congestion"] = self.save_heatmap("heatmap_congestion.png", mode="slow")
        outputs["heatmap_dwell"] = self.save_heatmap("heatmap_dwell.png", mode="dwell")
        outputs["heatmap_speed"] = self.save_heatmap("heatmap_speed.png", mode="speed")
        outputs["zone_counts_bar"] = self.save_zone_count_bar_chart("zone_counts.png")
        outputs["zone_counts_timeseries"] = self.save_zone_count_timeseries("zone_counts_timeseries.png")
        outputs["turning_map"] = self.save_turning_map("turning_map.png")
        outputs["summary_json"] = self.export_summary_json("summary.json")

        for zone_name in sorted(self.zone_speed_samples.keys()):
            outputs[f"speed_hist_{zone_name}"] = self.save_speed_histogram(zone_name)

        return outputs